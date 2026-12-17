"""Frozen E2 and R2 export for BraTS2020 validation only. Run from SegMamba."""
import csv
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SIBLING = HERE.parents[1] / 'brats2021' / '2026-12-15-BraTS2021固定预算滑窗验证'
sys.path.insert(0, str(SIBLING))
import infer as prev
from train_brats2020 import predict_logits, logits_to_prediction
from brats2020 import data

ROOT = Path('results/brats2020')
BASE = ROOT / 'analysis/2026-12-02-small-et-val/baseline'
CHECKPOINT = ROOT / 'segmamba-baseline/best.pth'
SHA = 'c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d'
CUTOFF = 0.5354811841486439


def freeze_selection(out, rows):
    k = sum(r['trigger'] for r in rows)
    for signal, sign in [('R1', 1), ('R2', -1)]:
        for rank, row in enumerate(sorted(rows, key=lambda r: (sign*r[signal], r['case'])), 1):
            row[signal+'_rank'] = rank
            row[signal+'_main'] = int(rank <= k)
            row[signal+'_five'] = int(rank <= 5)
    assert all(r['R2_main'] == r['trigger'] for r in rows)
    with (out/'selection.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data.write_json(out/'locked.json', dict(n=len(rows), threshold=CUTOFF,
                    selection_sha256=prev.sha256(out/'selection.csv'), triggered=k))


@torch.inference_mode()
def main(out):
    assert torch.cuda.device_count() == 1 and not prev.snapshot()
    device = prev.DEVICE
    props = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory, device)
    reference = json.loads((BASE/'summary.json').read_text())
    assert reference['checkpoint']['sha256'] == prev.sha256(CHECKPOINT) == SHA
    assert reference['split'] == 'val' and reference['n_patients'] == 55
    ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    cfg = prev.resolve_evaluation_config(ck['config'])
    assert ck['epoch'] == reference['checkpoint']['epoch'] == 100
    assert cfg['patch_size'] == [128]*3 and not cfg['smoke'] and not any(cfg['modules'].values())
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert cfg['manifest_sha256'] == manifest['sha256'] == reference['manifest_sha256']
    ids = manifest['splits']['val']
    assert len(set(ids)) == len(ids) == 55 and ids == sorted(ids)
    model, surgery = prev.load_evaluation_model(ck['model'], ck['config'], cfg)
    assert surgery is None and sum(p.numel() for p in model.parameters()) == 67416196
    del ck
    model.eval().to(device)
    engine = prev.SlidingWindowInferer(roi_size=cfg['patch_size'], sw_batch_size=1, overlap=.125,
        mode='gaussian', sw_device=device, device='cpu', cache_roi_weight_map=True)
    ref = prev.make_inferer(cfg, device)
    assert torch.equal(engine.roi_weight_map, ref.roi_weight_map)
    protocol = dict(split='val', cases=ids, epoch=100, checkpoint=SHA, manifest=manifest['sha256'],
        config=cfg, threshold=CUTOFF, registration=prev.sha256(HERE/'registration.txt'),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=props.name, uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        source=prev.sha256(Path(__file__)), layout=prev.sha256(Path(prev.__file__)),
        baseline=str(BASE), baseline_csv=prev.sha256(BASE/'per_patient.csv'))
    (out/'E2').mkdir(parents=True, exist_ok=False)
    (out/'scores').mkdir()
    data.write_json(out/'protocol.json', protocol)
    print('Validated', props.name, flush=True)
    rows = []
    for i, case in enumerate(ids):
        meta = data.check_cache(data.DEFAULT_CACHE_DIR, manifest['cases'][case], data.DEFAULT_DATA_ROOT)
        assert meta['shape_xyz'] == [240, 240, 155] and meta['spacing_xyz_mm'] == [1., 1., 1.]
        img = np.load(data.DEFAULT_CACHE_DIR/case/'image.npy', mmap_mode='r')
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img, 1, 0), dtype=np.float32))[None]
        if i == 0:
            label = prev.predict_volume(model, image, ref)
            old = np.asarray(nib.load(BASE/'predictions'/f'{case}.nii.gz').dataobj)
            assert np.array_equal(label, old), 'Baseline replay mismatch'
            print('First baseline replay identical', flush=True)
        box = prev.crop_box(image)
        grid = prev.starts(box, engine)
        orig = prev.starts([0,240,0,240], ref)
        assert len(grid) == 8 and len(orig) == 18
        x, u, y, v = box
        logits = predict_logits(model, image[:,:,:,x:u,y:v], engine)
        labels = logits_to_prediction(logits)
        flat = np.flatnonzero(np.moveaxis(labels, -1, 0).ravel()).astype(np.int64)
        assert flat.size > 0
        logp = logits[0].to(device).float().log_softmax(dim=0)
        entropy = -(logp.exp()*logp).sum(0)
        per_voxel = entropy.flatten()[torch.from_numpy(flat).to(device)].cpu().numpy()
        risk = float(per_voxel.mean(dtype=np.float64))
        assert 0 <= risk <= np.log(4)
        pred = np.zeros((240,240,155), np.uint8)
        pred[x:u,y:v] = labels
        data.save_prediction(pred, meta, out/'E2'/f'{case}.nii.gz')
        row = dict(case=case, WT=int(flat.size), R1=int((labels==4).sum()), R2=risk,
                   trigger=int(risk>=CUTOFF), shared=sum(pos in orig for pos in grid))
        rows.append(row)
        data.write_json(out/'scores'/f'{case}.json', dict(**row, box=box, grid=grid))
        del image, logits, labels, logp, entropy
        print(i+1, case, 'OK', flush=True)
    freeze_selection(out, rows)
    print('Complete', flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
