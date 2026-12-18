"""Write both years' four immutable design points before checking model outputs."""
import argparse
import csv
from datetime import datetime, timezone
import json
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from budget import BUDGETS, TOTAL, KEYS, BLOCKS, FIXED, options, greedy, prune_plan, bounds, feasibility
from compression import A, HERE, ROOT, PILOT, REG, read, sha, load_parent


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def save_rows(path, rows):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_layers(year):
    folder = A/str(year)
    with (folder/'summary.csv').open() as f:
        shapes = {r['layer']:(int(r['cin']),int(r['cout'])) for r in csv.DictReader(f)}
    spectra = {k:[] for k in KEYS}
    with (folder/'spectra.csv').open() as f:
        for r in csv.DictReader(f):
            values = spectra[r['layer']]
            assert int(r['rank'])==1+len(values)
            values.append(float(r['eigenvalue']))
    assert set(shapes)==set(KEYS)
    return shapes,{k:options(*shapes[k],spectra[k]) for k in KEYS}


def allocate(year,net):
    shapes, opts = read_layers(year)
    limits = feasibility(opts, shapes)
    for k in KEYS:
        conv = net.get_submodule(k)
        assert (conv.in_channels,conv.out_channels)==shapes[k]
        assert conv.bias is None and conv.kernel_size==(3,3,3) and conv.groups==1
    orders = {}
    for block in BLOCKS:
        score = net.get_submodule(block).conv1.conv.weight.double().abs().sum((1,2,3,4)).tolist()
        orders[block] = sorted(range(len(score)), key=lambda i:(score[i],i))
    fixed_n = TOTAL-sum(int(opts[k][0][r]) for k,r in FIXED.items() if r is not None)
    assert fixed_n==47005828
    allocation = dict(year=year,original=TOTAL,limits=limits,fixed=dict(ranks=FIXED,parameters=fixed_n),budgets={})
    pruning = dict(year=year,original=TOTAL,budgets={})
    steps,summary = [],[]
    for budget in BUDGETS:
        lo,hi = bounds(budget)
        auto,trace = greedy(opts,lo,hi)
        cuts = prune_plan(shapes,orders,auto['saved'],lo,hi)
        auto['bounds'] = [lo,hi]
        auto['by_layer'] = {k:int(opts[k][0][r or 0]) for k,r in auto['ranks'].items()}
        auto['by_block'] = {b:sum(v for k,v in auto['by_layer'].items() if k.startswith(b+'.')) for b in BLOCKS}
        assert sum(auto['by_block'].values())==auto['saved']
        allocation['budgets'][str(budget)] = auto
        pruning['budgets'][str(budget)] = cuts
        steps.extend(dict(budget=budget,**step) for step in trace)
        summary.append(dict(year=year,budget=budget,auto_and_w=auto['parameters'],pruned=cuts['parameters'],
                            auto_pct=auto['reduction_pct'],pruned_pct=cuts['reduction_pct'],
                            gap_pp=100*cuts['gap_parameters']/TOTAL,
                            **{b.split('.')[0]+'_share':100*v/auto['saved'] for b,v in auto['by_block'].items()},
                            **{k:r or 'intact' for k,r in auto['ranks'].items()}))
    return allocation,pruning,steps,summary


def location(year,run):
    return ROOT/f'results/brats{year}/analysis'/run


def check_lock(out):
    for line in (out/'plans.sha256').read_text().splitlines():
        digest,name=line.split('  ')
        assert sha(out/name)==digest
    protocol=read(out/'protocol.json')
    assert protocol['registration']==REG
    for name,digest in protocol['sources'].items():
        assert sha(ROOT/name)==digest


def build(year,run):
    start=perf_counter()
    stamp=datetime.now(timezone.utc).isoformat()
    net,grams=load_parent(year)
    first=allocate(year,net)
    assert first==allocate(year,net)
    plans,pruning,steps,summary=first
    for k,g in grams.items():
        assert g.shape[0]==net.get_submodule(k).out_channels and torch.isfinite(g).all()
    out = location(year,run)
    out.mkdir(exist_ok=False)
    save(out/'allocation.json',plans)
    save(out/'pruning.json',pruning)
    save_rows(out/'trace.csv',steps)
    save_rows(out/'summary.csv',summary)
    prior=read(A/str(year)/'protocol.json')
    sources = [HERE/f for f in ['registration.txt','budget.py','compression.py','build_plans.py','test_budget.py']]
    sources.extend([PILOT,A/'review.sha256',A/str(year)/'outputs.sha256'])
    save(out/'protocol.json',dict(year=year,run=run,registration=REG,head=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(),parent=prior['parent'],manifest=prior['manifest'],
        moments=read(A/str(year)/'complete.json')['hashes']['moments.npz'],sources={
            str(p.relative_to(ROOT)):sha(p) for p in sources},python=sys.version,torch=torch.__version__,
        numpy=np.__version__,host=platform.node(),start=stamp,seconds=perf_counter()-start,
        threads=torch.get_num_threads(),seed=42,device='cpu',optimizer_updates=0,repeated_equal=True))
    targets = sorted(out.iterdir())
    with (out/'plans.sha256').open('x') as f:
        for path in targets:
            print(sha(path),path.name,sep='  ',file=f)
    check_lock(out)
    print('LOCKED',year,sha(out/'plans.sha256'),len(steps),'steps')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--retry',type=int,default=1)
    args=parser.parse_args()
    assert __debug__ and args.retry>=1
    torch.set_num_threads(4)
    torch.manual_seed(42)
    run='2026-12-18-p01b-allocation'+('' if args.retry==1 else '-r'+str(args.retry))
    assert all(not location(y,run).exists() for y in (2020,2021))
    for year in (2020,2021):
        build(year,run)
