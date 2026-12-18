"""Prepare and verify a CPU model set before any validation prediction."""
import copy
import hashlib
import json
import subprocess
import sys
import time

from study import ARMS, B, COUNTS, HEAD, HERE, REG, ROOT, V, read, sha, verify
import torch
import numpy as np
import compression as comp
from model_segmamba.projection import apply_encoder5_projection_bypass
import run_vscan as v


def model_sha(net):
    return hashlib.sha256(json.dumps(comp.hashes(net),sort_keys=True).encode()).hexdigest()


def prepare(y):
    prior = verify(y)
    head = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert head==HEAD and torch.get_num_threads()==4
    torch.manual_seed(42)
    np.random.seed(42)
    data,doc,ck,_ = v.years(y)
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==doc['manifest']==prior['manifest'] and manifest['seed']==42
    ids = manifest['splits']['val']
    assert ids==doc['cases']==prior['cases']
    train = manifest['splits']['train']
    assert len(train)==(259 if y==2020 else 877) and not set(ids)&set(train)
    cal = read(comp.A/str(y)/'protocol.json')['ids']
    assert cal==train[::33 if y==2020 else 110]
    info = {c:v.io.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][c],data.DEFAULT_DATA_ROOT)
            for c in ids}
    assert all(m['shape_xyz']==[240,240,155] and m['spacing_xyz_mm']==[1.,1.,1.] for m in info.values())
    assert sha(ck)==prior['original']['sha256']==read(B/str(y)/'protocol.json')['parent']
    cfg = prior['original']['config']
    assert cfg['seed']==42 and cfg['patch_size']==[128]*3 and cfg['batch_size']==1
    assert not cfg['smoke'] and not any(cfg['modules'].values())
    start = time.perf_counter()
    parent,grams = comp.load_parent(y)
    load_s = time.perf_counter()-start
    pre = model_sha(parent)
    plans = read(B/str(y)/'allocation.json')
    expected = read(B/str(y)/'hashes.json')
    pruning = read(B/str(y)/'pruning.json')['budgets']['30']
    models,variants = {},{}
    for k,count in zip(ARMS,COUNTS[y]):
        plan,key = None,None
        if k in ['W','P-L1','V-Fixed','V-Auto']:
            key = k if k=='V-Fixed' else k+'-30'
            plan = plans['fixed'] if k=='V-Fixed' else (pruning if k=='P-L1' else plans['budgets']['30'])
        start = time.perf_counter()
        if k=='O':
            net = parent
        elif k=='E':
            net = copy.deepcopy(parent)
            plan = apply_encoder5_projection_bypass(net)
            net.eval().requires_grad_(False)
        else:
            net,_ = comp.transform(parent,grams,k,plan)
        elapsed = time.perf_counter()-start
        if key:
            assert comp.hashes(net)==expected[key],key
        assert comp.count(net)==count and not net.training
        assert len(net.vit.stages[0])==2 and comp.count(net.vit.stages[0])==62976
        assert all(not p.requires_grad and not p.is_cuda for p in net.parameters())
        variants[k] = dict(**v.state(net),cpu_build_s=elapsed,tensors_sha256=model_sha(net),
                           locked_key=key,plan=plan)
        models[k] = net
        print(y,k,count,round(elapsed,4),variants[k]['tensors_sha256'],flush=True)
    assert model_sha(parent)==pre
    files = v.old.sources()
    for p in [V/'run_vscan.py',V/'design.py',B/'budget.py',B/'compression.py',B/'review.sha256',
              B/str(y)/'plans.sha256',V/str(y)/'protocol.json',V/str(y)/'paired.csv',
              HERE/'registration.txt',HERE/'study.py',HERE/'prepare.py']:
        files[str(p.relative_to(ROOT))] = sha(p)
    for name,digest in prior['files'].items():
        if name in files:
            assert digest==files[name], name
    meta = dict(year=y,head=head,registration=REG,split='val',manifest=manifest['sha256'],
                methods=ARMS,original=prior['original'],grid=prior['grid'],variants=variants,
                calibration=cal,cases=ids,repeated=prior['repeated'],files=files,load_parent_s=load_s,
                torch=torch.__version__,python=sys.version,monai=v.prev.monai.__version__,
                threads=torch.get_num_threads(),optimizer_steps=0)
    return data,info,models,meta


if __name__=='__main__':
    with v.prev.configure_cpu_threads(4):
        for year in [2020,2021]:
            _,_,models,meta = prepare(year)
            print('Verified',year,len(meta['cases']),len(meta['repeated']),meta['manifest'])
            del models
