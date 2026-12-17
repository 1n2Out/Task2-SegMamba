"""Exploratory stage-0 features, run only after the registered benchmark."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from infer_2021 import (HERE, BRATS20, prev, DEVICE, load_parent, stages, data,
                        SPLIT_SHA, REG_SHA, now)
sys.path.insert(0, str(BRATS20 / '2026-12-16-BraTS2020原版权重迁移与组合验证'))
from probe import distances

PLAN = HERE/'probe-plan.txt'
PLAN_SHA = '2f8768a12eca7ee9b9bd4c95fb692633562597aea7febef1015cda49e03f0f69'


@torch.inference_mode()
def probe(root):
    protocol = json.loads((root/'protocol.json').read_text())
    done = json.loads((root/'complete.json').read_text())
    assert done['cases']==187 and done['timings']==812 and protocol['registration']==REG_SHA
    assert prev.sha256(PLAN)==PLAN_SHA
    ids = protocol['repeated']
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==protocol['manifest']==SPLIT_SHA
    assert len(ids)==16 and ids==manifest['splits']['val'][::12]
    assert protocol['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==protocol['uuid']
    initial = prev.snapshot()
    assert sum(int(r.split(',')[1].split()[0]) for r in initial.splitlines())<1024
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(DEVICE).total_memory,
                                               DEVICE)
    model,original = load_parent()
    assert original==protocol['original']
    model.to(DEVICE)
    variants,counts = stages(model)
    assert counts==protocol['variants']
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
                g,p,d,i = [variants[k](x) for k in ('G','P4','D4','I')]
            assert i is x
            props = distances(x,g,p,d)
            props['i_bias'] = torch.linalg.vector_norm(i.float()-g.float())/torch.linalg.vector_norm(g.float())
            vals = {k:float(v.item()) for k,v in props.items()}
            assert np.isfinite(list(vals.values())).all()
            rows.append(dict(case=c,parent='O',window=j,**vals))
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
    paths = [Path(__file__), PLAN, HERE/'infer_2021.py', Path(sys.modules['probe'].__file__),
             Path(sys.modules['quarter'].__file__),root/'probe.csv',root/'protocol.json',root/'complete.json']
    data.write_json(root/'probe.json',dict(summary={'O':stats},patients=ids,windows=18,
        finished=now(),pid=os.getpid(),gpu=protocol['uuid'],initial=initial,checkpoint_sha256=original['sha256'],
        files={str(p):prev.sha256(p) for p in paths}))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        probe(Path(sys.argv[1]))
