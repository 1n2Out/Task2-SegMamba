"""Frozen BraTS2021 validation only. Run from SegMamba, one visible GPU."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from evaluate_brats2020 import sha256
from train_brats2020 import (CachedVolumes, check_cache, configure_cpu_threads,
                             make_inferer, predict_volume, save_prediction, write_json)
from brats2021 import data
from model_segmamba.experiment import resolve_evaluation_config, load_evaluation_model
import monai
from monai.inferers import SlidingWindowInferer
from monai.inferers.utils import _get_scan_interval, dense_patch_slices

ROOT = Path('results/brats2021')
ORIGINAL = ROOT/'analysis/2026-12-08-boundary-pilot/segmamba-baseline-val'
CHECKPOINT = ROOT/'segmamba-baseline/best.pth'
SHA = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
DEVICE = torch.device('cuda:0')


def crop_box(image):
    # CPU float32 [1,C,Z,X,Y]. With Z fully covered, reduce over C and Z.
    support = (image[0].numpy() != 0).any(axis=(0, 1))
    if not support.any():
        raise ValueError('Empty MRI, stop before scoring')
    x, y = np.nonzero(support)
    return [min(24, int(x.min())), max(216, int(x.max())+1),
            min(24, int(y.min())), max(216, int(y.max())+1)]


def run_one(image, model, inferer, name):
    if name == 'E2':
        box = crop_box(image)
        x, u, y, v = box
        cropped = predict_volume(model, image[:, :, :, x:u, y:v], inferer)
        pred = np.zeros((240, 240, 155), np.uint8)
        pred[x:u, y:v] = cropped
    else:
        box = [0, 240, 0, 240]
        pred = predict_volume(model, image, inferer)
    return pred, box


def starts(box, inferer):
    x, u, y, v = box
    shape = (155, u-x, v-y)
    roi = inferer.roi_size
    step = _get_scan_interval(shape, roi, 3, (inferer.overlap,)*3)
    slices = dense_patch_slices(shape, roi, step)
    return [[int(s.start + offset) for s, offset in zip(window, (0, x, y))] for window in slices]


def snapshot():
    return subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-compute-apps=pid,used_memory','--format=csv,noheader'], text=True).strip()


@torch.inference_mode()
def main(out):
    assert torch.cuda.device_count() == 1
    assert not snapshot(), 'GPU already in use'
    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory, DEVICE)
    assert sha256(CHECKPOINT) == SHA
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    config = resolve_evaluation_config(ckpt['config'])
    assert ckpt['epoch'] == 100 and not any(config['modules'].values())
    assert config['patch_size'] == [128]*3 and not config['smoke']
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256'] == config['manifest_sha256']
    cases = manifest['splits']['val']
    assert len(cases) == len(set(cases)) == 187
    meta = {c: check_cache(data.DEFAULT_CACHE_DIR, manifest['cases'][c], data.DEFAULT_DATA_ROOT) for c in cases}
    assert all(meta[c]['shape_xyz'] == [240, 240, 155] for c in cases)
    volumes = CachedVolumes(data.DEFAULT_CACHE_DIR, cases, meta)
    model, surgery = load_evaluation_model(ckpt['model'], ckpt['config'], config)
    assert surgery is None and sum(p.numel() for p in model.parameters()) == 67416196
    del ckpt
    model.eval().to(DEVICE)
    ref = make_inferer(config, DEVICE)
    eight = SlidingWindowInferer(roi_size=config['patch_size'], sw_batch_size=1, overlap=0.125,
        mode='gaussian', sw_device=DEVICE, device='cpu', cache_roi_weight_map=True)
    assert torch.equal(ref.roi_weight_map, eight.roi_weight_map)
    engines = {'orig':ref, 'E1':eight, 'E2':eight}
    orders = list(itertools.permutations(engines))
    protocol = dict(epoch=100, checkpoint_sha256=SHA, manifest_sha256=manifest['sha256'],
        split='val', cases=cases, gpu=props.name, uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        pid=os.getpid(), torch=torch.__version__, cuda=torch.version.cuda, monai=monai.__file__,
        source_sha256=sha256(Path(__file__)), cpu_threads=torch.get_num_threads(),
        timed_cases=cases[::8], warmup=1, config=config, scope='CPU image to full XYZ labels, synchronized')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('E1', 'E2'):
        (out/name).mkdir()
    write_json(out/'protocol.json', protocol)
    print('Validated checkpoint, split and caches', props.name, snapshot(), flush=True)
    for i, case in enumerate(cases):
        image = torch.from_numpy(np.ascontiguousarray(volumes.read_volume(case)[0], dtype=np.float32))[None]
        if i == 0:
            for name, engine in engines.items():
                pred, _ = run_one(image, model, engine, name)
                if name == 'orig':
                    historical = np.asarray(nib.load(ORIGINAL/'predictions'/f'{case}.nii.gz').dataobj)
                    assert np.array_equal(pred, historical), 'First replay differs from reference'
                print('Warmup OK:', name, flush=True)
        order = orders[(i//8)%6] if i%8 == 0 else (('E1','E2') if (i+i//8)%2 else ('E2','E1'))
        rows = {}
        for name in order:
            engine = engines[name]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            pred, box = run_one(image, model, engine, name)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            grid = starts(box, engine)
            assert len(grid) == (18 if name == 'orig' else 8)
            rows[name] = dict(seconds=elapsed, box=box, grid=grid, allocated=torch.cuda.max_memory_allocated(),
                              reserved=torch.cuda.max_memory_reserved())
            if name == 'orig':
                historical = np.asarray(nib.load(ORIGINAL/'predictions'/f'{case}.nii.gz').dataobj)
                assert np.array_equal(pred, historical), f'Baseline mismatch: {case}'
            else:
                save_prediction(pred, meta[case], out/name/f'{case}.nii.gz')
        row = dict(case=case, order=order, runs=rows, processes=snapshot())
        write_json(out/f'{case}.json', row)
        print(i+1, case, ' '.join(f"{k} {r['seconds']:.3f}s" for k,r in rows.items()), row['processes'], flush=True)
    print('Complete', flush=True)


if __name__ == '__main__':
    with configure_cpu_threads(4):
        main(Path(sys.argv[1]))
