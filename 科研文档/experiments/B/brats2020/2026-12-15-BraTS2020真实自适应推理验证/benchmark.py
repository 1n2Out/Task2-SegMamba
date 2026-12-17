"""Paired end-to-end benchmark, BraTS2020 validation only. Run from SegMamba."""
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import FunctionType

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-15-BraTS2020预测熵跨年复核'))
import infer_transfer as previous
from infer_transfer import prev, data, predict_logits, logits_to_prediction, CUTOFF
from monai.inferers.utils import sliding_window_inference

OLD = previous.ROOT/'analysis/2026-12-15-entropy-transfer'
NAMES = ('orig','E2','F10','R2')
ORDERS = [(0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1)]


def ten_slices(image_size, roi_size, scan_interval, return_slice=True):
    corners = prev.dense_patch_slices(image_size, roi_size, scan_interval, return_slice=return_slice)
    assert return_slice and len(corners) == 8 and tuple(roi_size) == (128,)*3
    z,x,y = image_size
    for start in (0,z-128):
        pos = (start,(x-128)//2,(y-128)//2)
        corners.append(tuple(slice(a,a+128) for a in pos))
    assert len({tuple(s.start for s in sl) for sl in corners}) == 10
    return corners


def make_ten(engine):
    # Bind the alternative grid locally. All four arms use the same MONAI fusion code.
    fn = sliding_window_inference
    custom = FunctionType(fn.__code__, dict(fn.__globals__, dense_patch_slices=ten_slices),
                          fn.__name__, fn.__defaults__, fn.__closure__)
    def infer(inputs, net):
        return custom(inputs, engine.roi_size, engine.sw_batch_size, net, engine.overlap,
                      engine.mode, engine.sigma_scale, engine.padding_mode, engine.cval,
                      engine.sw_device, engine.device, engine.progress, engine.roi_weight_map)
    return infer


def risk_score(logits, labels):
    flat = np.flatnonzero(np.moveaxis(labels,-1,0).ravel()).astype(np.int64)
    if not len(flat):
        raise ValueError('Undefined mean entropy for empty predicted WT')
    logp = logits[0].to(prev.DEVICE).float().log_softmax(dim=0)
    entropy = -(logp.exp()*logp).sum(0)
    values = entropy.flatten()[torch.from_numpy(flat).to(prev.DEVICE)].cpu().numpy()
    return float(values.mean(dtype=np.float64))


def run(name, image, model, engines):
    count = 0
    def net(window):
        nonlocal count
        count += 1
        return model(window)
    risk = None
    trigger = False
    if name == 'orig':
        box = [0,240,0,240]
        pred = prev.predict_volume(net, image, engines['orig'])
    else:
        box = prev.crop_box(image)
        x,u,y,v = box
        logits = predict_logits(net, image[:,:,:,x:u,y:v], engines[name])
        labels = logits_to_prediction(logits)
        if name == 'R2':
            risk = risk_score(logits, labels)
            trigger = risk >= CUTOFF
        del logits
        if trigger:
            pred = prev.predict_volume(net, image, engines['orig'])
        else:
            pred = np.zeros((240,240,155), np.uint8)
            pred[x:u,y:v] = labels
    return pred, dict(box=box, windows=count, risk=risk, trigger=trigger)


def check(preds, records, case, engines, archived):
    ref = archived[case]
    baseline = np.asanyarray(nib.load(previous.BASE/'predictions'/f'{case}.nii.gz').dataobj)
    low = np.asanyarray(nib.load(OLD/'E2'/f'{case}.nii.gz').dataobj)
    expected = bool(int(ref['trigger']))
    assert np.array_equal(preds['orig'], baseline), case
    assert np.array_equal(preds['E2'], low), case
    assert np.array_equal(preds['R2'], baseline if expected else low), case
    assert records['R2']['trigger'] == expected
    assert abs(records['R2']['risk']-float(ref['R2'])) < 1e-7
    assert records['E2']['box'] == records['F10']['box'] == records['R2']['box']
    for name, r in records.items():
        grid = prev.starts(r['box'], engines['orig' if name=='orig' else 'E2'])
        if name == 'F10':
            x,u,y,v = r['box']
            grid += [[z,(u+x-128)//2,(v+y-128)//2] for z in (0,27)]
        if r['trigger']:
            grid += prev.starts([0,240,0,240], engines['orig'])
        assert len(grid) == r['windows'] == len(set(map(tuple,grid)))
        r['grid'] = grid


@torch.inference_mode()
def main(out):
    assert torch.cuda.device_count()==1 and not prev.snapshot(), 'GPU unavailable'
    device = prev.DEVICE
    props = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,device)
    ref = json.loads((OLD/'protocol.json').read_text())
    lock = json.loads((OLD/'locked.json').read_text())
    assert prev.sha256(previous.CHECKPOINT) == ref['checkpoint'] == previous.SHA
    assert prev.sha256(Path(prev.__file__)) == ref['layout']
    assert prev.sha256(Path(previous.__file__)) == ref['source']
    assert prev.sha256(OLD/'selection.csv') == lock['selection_sha256']
    assert CUTOFF == ref['threshold'] == lock['threshold'] == 0.5354811841486439
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    ids = manifest['splits']['val']
    assert ids == ref['cases'] and len(set(ids)) == len(ids) == 55
    with (OLD/'selection.csv').open() as f:
        archived = {r['case']:r for r in csv.DictReader(f)}
    assert list(archived) == ids
    ck = torch.load(previous.CHECKPOINT,map_location='cpu',weights_only=True)
    cfg = prev.resolve_evaluation_config(ck['config'])
    assert cfg == ref['config'] and ck['epoch'] == 100 and not any(cfg['modules'].values())
    assert manifest['sha256'] == ref['manifest'] == cfg['manifest_sha256']
    model, surgery = prev.load_evaluation_model(ck['model'], ck['config'], cfg)
    assert surgery is None and sum(p.numel() for p in model.parameters()) == 67416196
    del ck
    model.eval().to(device)
    eight = prev.SlidingWindowInferer(roi_size=cfg['patch_size'],sw_batch_size=1,overlap=.125,
        mode='gaussian',sw_device=device,device='cpu',cache_roi_weight_map=True)
    engines = dict(orig=prev.make_inferer(cfg,device), E2=eight, F10=make_ten(eight), R2=eight)
    assert torch.equal(eight.roi_weight_map,engines['orig'].roi_weight_map)
    meta = dict(split='val', cases=ids, threshold=CUTOFF, checkpoint=previous.SHA, epoch=100,
        config=cfg, uuid=os.environ['CUDA_VISIBLE_DEVICES'], gpu=props.name, pid=os.getpid(),
        torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
        orders=ORDERS, names=NAMES, source=prev.sha256(Path(__file__)),
        registered=prev.sha256(HERE/'registration.txt'), previous=prev.sha256(OLD/'protocol.json'),
        monai=prev.sha256(Path(sliding_window_inference.__code__.co_filename)))
    resume = '--resume' in sys.argv
    if not resume:
        (out/'runs').mkdir(parents=True)
        (out/'F10').mkdir()
        data.write_json(out/'protocol.json',meta)
    else:
        old = json.loads((out/'protocol.json').read_text())
        assert all(old[k]==v for k,v in json.loads(json.dumps(meta)).items() if k!='pid')
        data.write_json(out/f"resume-{meta['pid']}.json",meta)
    print('Validated', props.name, os.getpid(), flush=True)
    for i,case in enumerate(ids):
        path = out/'runs'/f'{case}.json'
        if resume and i and path.is_file():
            continue
        info = data.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][case],data.DEFAULT_DATA_ROOT)
        img = np.load(data.DEFAULT_CACHE_DIR/case/'image.npy',mmap_mode='r')
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
        if i==0:
            for name in NAMES:
                run(name,image,model,engines)
            torch.cuda.synchronize()
            print('Warmup OK',flush=True)
        if resume and path.is_file():
            continue
        order = [NAMES[j] for j in ORDERS[i%4]]
        records, preds = {}, {}
        before = prev.snapshot()
        for name in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            pred, r = run(name,image,model,engines)
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            r.update(seconds=elapsed, allocated=torch.cuda.max_memory_allocated(),
                     reserved=torch.cuda.max_memory_reserved())
            records[name] = r
            preds[name] = pred
        after = prev.snapshot()
        check(preds,records,case,engines,archived)
        data.save_prediction(preds['F10'],info,out/'F10'/f'{case}.nii.gz')
        data.write_json(path,dict(case=case,order=order,runs=records,before=before,after=after,
                                 pid=os.getpid(),verified=True))
        print(i+1,case,*(f"{k}={records[k]['seconds']:.3f}" for k in NAMES),
              'windows',records['R2']['windows'], after,flush=True)
        del preds, image
    print('Complete',flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
