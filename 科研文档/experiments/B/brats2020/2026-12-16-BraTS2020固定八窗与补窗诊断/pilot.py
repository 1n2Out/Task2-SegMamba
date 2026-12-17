"""Frozen four-way BraTS2020 pilot. Run from the SegMamba root."""
import csv
import json
import os
import subprocess
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-15-BraTS2020真实自适应推理验证'))
import benchmark as b
from benchmark import prev, data, previous

ROOT = previous.ROOT
DEVICE = prev.DEVICE
LIGHT_SHA = 'c03c160e63601d48fc3ec8a1aa36f7d7bd867a6daeab4578d540c30b92144176'


def init():
    assert torch.cuda.device_count() == 1
    initial = prev.snapshot()
    util = int(subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True))
    print('Preflight',initial,util,flush=True)
    assert util == 0 and sum(int(row.split(',')[1].split()[0]) for row in initial.splitlines()) < 1024
    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory, DEVICE)
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256'] == '947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7'
    ids = manifest['splits']['val']
    sel = b.OLD/'selection.csv'
    assert prev.sha256(sel) == json.loads((b.OLD/'locked.json').read_text())['selection_sha256']
    with sel.open() as f:
        rows = list(csv.DictReader(f))
    assert [r['case'] for r in rows] == ids == sorted(ids)
    meta = dict(initial=initial, util=util, val=ids, timed=ids[::7], trigger=[r['case'] for r in rows if int(r['trigger'])],
                control=[r['case'] for r in rows if not int(r['trigger'])][::7],
                train=manifest['splits']['train'][::22], manifest=manifest['sha256'],
                gpu=props.name, uuid=os.environ['CUDA_VISIBLE_DEVICES'], pid=os.getpid(),
                torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
                files={p.name:prev.sha256(p) for p in [HERE/'registration.txt', Path(__file__),
                    Path(b.__file__), Path(prev.__file__), Path(previous.__file__), sel,
                    Path('model_segmamba/segmamba.py'), Path('model_segmamba/experiment.py'),
                    Path('train_brats2020.py'),Path('monai/inferers/utils.py')]})
    assert [len(meta[k]) for k in ('val','timed','trigger','control','train')] == [55,8,7,7,12]
    return manifest, meta


def load(light, meta):
    path = ROOT/'segmamba-lightweight-decoder2/best.pth' if light else previous.CHECKPOINT
    sha = prev.sha256(path)
    assert sha == (LIGHT_SHA if light else previous.SHA)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = prev.resolve_evaluation_config(ck['config'])
    assert cfg['manifest_sha256'] == meta['manifest'] and cfg['patch_size'] == [128]*3
    assert not cfg['smoke'] and cfg['modules']['lightweight_decoder2'] == light
    assert sum(cfg['modules'].values()) == int(light)
    cfg['modules']['encoder5_projection_bypass'] = light
    model, surgery = prev.load_evaluation_model(ck['model'],ck['config'],cfg)
    assert (surgery is not None) == light
    count = sum(p.numel() for p in model.parameters())
    assert count == (43327300 if light else 67416196)
    meta['A' if light else 'original'] = dict(sha256=sha, epoch=ck['epoch'], config=cfg,
                                              parameters=count, surgery=surgery)
    return model.eval().to(DEVICE)


def get_image(case, manifest):
    assert case in manifest['splits']['train'] or case in manifest['splits']['val']
    info = data.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][case],data.DEFAULT_DATA_ROOT)
    assert info['shape_xyz'] == [240,240,155] and info['spacing_xyz_mm'] == [1.,1.,1.]
    img = np.load(data.DEFAULT_CACHE_DIR/case/'image.npy',mmap_mode='r')
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None],info


def engines(meta):
    eight = prev.SlidingWindowInferer(roi_size=[128]*3,sw_batch_size=1,overlap=.125,
        mode='gaussian',sw_device=DEVICE,device='cpu',cache_roi_weight_map=True)
    return dict(orig=prev.make_inferer(meta['original']['config'],DEVICE),E2=eight)


def profile(model, run, ref):
    blocks = {k:v for k,v in model.named_children() if k!='vit'}
    for k in ('downsample_layers','gscs','stages','mlps'):
        blocks.update({f'{k}.{i}':m for i,m in enumerate(getattr(model.vit,k))})
    blocks.update({f'norm{i}':getattr(model.vit,f'norm{i}') for i in range(4)})
    events = {k:[] for k in blocks}
    def mark(key):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events[key].append(e)
    handles = []
    for k,m in blocks.items():
        handles.append(m.register_forward_pre_hook(lambda m,x,key=k:mark(key)))
        handles.append(m.register_forward_hook(lambda m,x,y,key=k:mark(key)))
    try:
        pred, record = run()
        torch.cuda.synchronize()
        assert np.array_equal(pred,ref)
        assert all(len(val)==2*record['windows'] for val in events.values())
        return {k:[a.elapsed_time(z) for a,z in zip(v[::2],v[1::2])] for k,v in events.items()}
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def main(out):
    manifest, meta = init()
    models = [load(light,meta) for light in (False,True)]
    eng = engines(meta)
    ids = meta['timed']+[c for c in meta['val'] if c not in meta['timed']]
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    print('READY',meta['gpu'],meta['A']['epoch'],meta['timed'],flush=True)
    for i,case in enumerate(ids):
        image, info = get_image(case,manifest)
        def run(j):
            return b.run('orig' if j<2 else 'E2',image,models[j%2],eng)
        if not i:
            for j in range(4):
                run(j)
            torch.cuda.synchronize()
            print('Warmup done',flush=True)
        timed = i < len(meta['timed'])
        order = b.ORDERS[i%4] if timed else [3]
        records, preds = {}, {}
        before = prev.snapshot()
        for j in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = perf_counter()
            pred,r = run(j)
            torch.cuda.synchronize()
            sec = perf_counter()-t
            assert r['windows'] == (18 if j<2 else 8)
            r.update(seconds=sec,allocated=torch.cuda.max_memory_allocated(),
                     idle_bytes=sum(p.nbytes if hasattr(p,'nbytes') else p.numel()*p.element_size()
                                    for p in models[1-j%2].parameters()))
            records[f'G{j}'] = r
            preds[j] = pred
        after = prev.snapshot()
        for j in order:
            data.save_prediction(preds[j],info,out/f'G{j}'/f'{case}.nii.gz')
        data.write_json(out/'runs'/f'{case}.json',dict(case=case,order=order,runs=records,
                                                       before=before,after=after))
        print(i+1,case,[(k,round(v['seconds'],3)) for k,v in records.items()],flush=True)
        if not i:
            for j in range(4):
                times = profile(models[j%2],lambda:run(j),preds[j])
                data.write_json(out/f'profile-G{j}.json',times)
            print('Profile checked',flush=True)
    print('Complete',flush=True)


if __name__ == '__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
