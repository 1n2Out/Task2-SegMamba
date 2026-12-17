"""Supplement item 1: stage-0 features for the same 16 validation subjects as the original parent."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from infer_light import (HERE, REG_SHA, SPLIT_SHA, DEVICE, data, prev, now,
                         load_light, variants)

PLAN = HERE / 'supplement.txt'
PLAN_SHA = 'c836505189cd651bd0dc12efbd3d18f0b2664cd441752d9508b7dfdeea72e63a'
PRIOR_CSV_SHA = '5d062b12e066f4fd3cf8b7f50590ce3a48091da184b0a82630c340b3312ab482'


def distances(x, g, p, i):
    assert i is x
    x, g, p = (v.float() for v in (x, g, p))
    norm = torch.linalg.vector_norm
    update, error = norm(g-x), norm(p-g)
    return dict(update=update/norm(x), p_bias=error/norm(g),
                error_vs_update=error/update, i_bias=norm(x-g)/norm(g))


@torch.inference_mode()
def probe(root):
    assert not (root/'probe.csv').exists() and not (root/'probe.json').exists()
    protocol = json.loads((root/'protocol.json').read_text())
    done = json.loads((root/'complete.json').read_text())
    assert done['cases']==187 and done['timings']==812 and protocol['registration']==REG_SHA
    assert prev.sha256(PLAN)==PLAN_SHA
    assert all(prev.sha256(Path(p))==sha for p,sha in protocol['files'].items())
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==protocol['manifest']==SPLIT_SHA
    assert manifest['splits']['val']==protocol['cases'] and protocol['split']=='val'
    ids = protocol['cases'][::12]
    assert len(ids)==16 and protocol['grid']==[
        [z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    prior = root.parent/'2026-12-16-stage0-transfer'
    original = json.loads((prior/'protocol.json').read_text())
    assert all(original[k]==protocol[k] for k in ('cases','manifest','uuid','grid','original'))
    assert original['repeated']==ids and prev.sha256(prior/'probe.csv')==PRIOR_CSV_SHA
    with (prior/'probe.csv').open(newline='') as f:
        assert [(r['case'],r['parent'],int(r['window'])) for r in csv.DictReader(f)]==[
            (c,'O',j) for c in ids for j in range(18)]
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==protocol['uuid']
    initial = prev.snapshot()
    assert sum(int(r.split(',')[1].split()[0]) for r in initial.splitlines())<1024
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(DEVICE).total_memory,
                                               DEVICE)
    model,light = load_light()
    assert light==protocol['A']
    model.to(DEVICE)
    stages,counts = variants(model)
    assert counts=={k:protocol['variants'][k] for k in ('A','AB','AI')}
    rows = []
    for c in ids:
        volume = np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(volume,1,0),dtype=np.float32))[None]
        image = image.to(DEVICE)
        assert tuple(image.shape)==(1,4,155,240,240)
        for j,(z,a,b) in enumerate(protocol['grid']):
            patch = image[:,:,z:z+128,a:a+128,b:b+128].contiguous()
            with torch.autocast('cuda',dtype=torch.float16):
                x = model.vit.gscs[0](model.vit.downsample_layers[0](patch))
                assert x.shape==(1,48,64,64,64)
                g,p,i = [stages[k](x) for k in ('A','AB','AI')]
            props = distances(x,g,p,i)
            vals = {k:float(v.item()) for k,v in props.items()}
            assert np.isfinite(list(vals.values())).all()
            rows.append(dict(case=c,parent='A',window=j,**vals))
        print('Probed',c,flush=True)
    assert len(rows)==288
    with (root/'probe.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for k in props:
        patients = [float(np.median([r[k] for r in rows if r['case']==c])) for c in ids]
        stats[k] = dict(median=float(np.median(patients)),min=min(patients),max=max(patients),
                        patients=patients)
    paths = [Path(__file__), PLAN, HERE/'infer_light.py', Path(sys.modules['infer_2021'].__file__),
             Path(sys.modules['quarter'].__file__), root/'probe.csv', root/'protocol.json', root/'complete.json',
             prior/'protocol.json', prior/'probe.csv']
    data.write_json(root/'probe.json',dict(summary={'A':stats},patients=ids,windows=18,
        finished=now(),pid=os.getpid(),gpu=protocol['uuid'],initial=initial,checkpoint_sha256=light['sha256'],
        files={str(p):prev.sha256(p) for p in paths}))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        probe(Path(sys.argv[1]))
