"""Post hoc attribution only. Replay fixed central windows where E2 moved."""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
from infer import (CHECKPOINT, SHA, DEVICE, SlidingWindowInferer, configure_cpu_threads, data,
                   check_cache, crop_box, load_evaluation_model, predict_volume, save_prediction,
                   sha256, snapshot, write_json, CachedVolumes, resolve_evaluation_config)
from score import metrics, read
from summarize import compare, BASE, event_stats


@torch.inference_mode()
def main(out):
    assert not snapshot() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory, DEVICE)
    assert sha256(CHECKPOINT) == SHA
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    config = resolve_evaluation_config(ckpt['config'])
    assert ckpt['epoch'] == 100 and not any(config['modules'].values())
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256'] == config['manifest_sha256']
    ids = manifest['splits']['val']
    protocol = read(out/'protocol.json')
    assert ids == protocol['cases'] and protocol['checkpoint_sha256'] == SHA
    from os import environ
    assert protocol['uuid'] == environ['CUDA_VISIBLE_DEVICES']
    expanded = [c for c in ids if read(out/f'{c}.json')['runs']['E2']['box'] != [24,216,24,216]]
    assert len(expanded) == 45
    check = next(c for c in ids if c not in expanded)
    cases = [check] + expanded
    meta = {c:check_cache(data.DEFAULT_CACHE_DIR, manifest['cases'][c],data.DEFAULT_DATA_ROOT) for c in cases}
    volumes = CachedVolumes(data.DEFAULT_CACHE_DIR, cases, meta)
    model, surgery = load_evaluation_model(ckpt['model'], ckpt['config'], config)
    assert surgery is None
    del ckpt
    model.eval().to(DEVICE)
    engine = SlidingWindowInferer(roi_size=config['patch_size'], sw_batch_size=1, overlap=.125,
        mode='gaussian', sw_device=DEVICE, device='cpu', cache_roi_weight_map=True)
    target = out/'fixed'
    target.mkdir(exist_ok=False)
    e2 = {c:read(out/'scores'/f'{c}.json')['E2'] for c in ids}
    fixed = e2.copy()
    for i,c in enumerate(cases):
        arr, label = volumes.read_volume(c)
        image = torch.from_numpy(np.ascontiguousarray(arr,dtype=np.float32))[None]
        assert crop_box(image) == read(out/f'{c}.json')['runs']['E2']['box']
        pred = np.zeros((240,240,155),np.uint8)
        pred[24:216,24:216] = predict_volume(model,image[:,:,:,24:216,24:216],engine)
        gt = np.moveaxis(label,0,-1)
        assert np.count_nonzero(gt) == np.count_nonzero(gt[24:216,24:216])
        if c == check:
            assert np.array_equal(pred,np.asarray(nib.load(out/'E2'/f'{c}.nii.gz').dataobj))
        else:
            save_prediction(pred,meta[c],target/f'{c}.nii.gz')
            fixed[c] = metrics(pred,gt,meta[c]['spacing_xyz_mm'])
            write_json(target/f'{c}.json',fixed[c])
        print(i,c,snapshot(),flush=True)
    keys = BASE+['macro_dice','macro_hd95_mm']
    result = dict(check=check, changed=expanded, reused=len(ids)-len(expanded),
                  gpu_uuid=protocol['uuid'], checkpoint=SHA, source_sha256=sha256(Path(__file__)),
                  E2_minus_fixed={name:compare(fixed,e2,group,keys) for name,group in
                                  [('all',ids),('changed',expanded)]},
                  fixed_et=event_stats(fixed,'ET'))
    write_json(target/'summary.json',result)
    print(result['E2_minus_fixed'])


if __name__ == '__main__':
    with configure_cpu_threads(4):
        main(Path(sys.argv[1]))
