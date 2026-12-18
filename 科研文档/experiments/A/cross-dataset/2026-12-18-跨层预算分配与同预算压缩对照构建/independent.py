"""Replay every allocation choice using a separate scalar search and NumPy scoring."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PRIOR = HERE.parent/'2026-12-18-高参数卷积响应谱与压缩上限审计'


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(y,run):
    path = ROOT/f'results/brats{y}/analysis'/run
    pin = sha256((path/'plans.sha256').read_bytes()).hexdigest()
    design = load(path/'allocation.json')
    pruned = load(path/'pruning.json')
    checks = load(path/'checks.json')
    assert pin==checks['lock']
    for line in (path/'plans.sha256').read_text().splitlines():
        h,file = line.split('  ')
        assert sha256((path/file).read_bytes()).hexdigest()==h
    prior = PRIOR/str(y)
    ck = ROOT/f'results/brats{y}/segmamba-baseline/best.pth'
    assert sha256(ck.read_bytes()).hexdigest()==load(prior/'protocol.json')['parent']
    state = torch.load(ck,map_location='cpu',weights_only=True)['model']
    total = sum(t.numel() for t in state.values())
    assert total==67416196
    spectra = rows(prior/'spectra.csv')
    keys = sorted({r['layer'] for r in spectra})
    blocks = sorted({k.rsplit('.',2)[0] for k in keys})
    assert len(keys)==8 and len(blocks)==4
    cost, removed, loss, rankings = {},{},{},{}
    for k in keys:
        w = state[k+'.weight']
        cost[k] = w.numel()
        per = w[0].numel()+len(w)
        vals = [max(0.,float(r['eigenvalue'])) for r in spectra if r['layer']==k]
        assert len(w)==len(vals)
        removed[k] = [0]+[cost[k]-per*r for r in range(1,len(w)+1) if per*r<cost[k]]
        loss[k] = [0.]+[math.fsum(vals[i:])/math.fsum(vals) for i in range(1,len(removed[k]))]
    for b in blocks:
        w = state[b+'.conv1.conv.weight'].numpy()
        score = np.abs(w).sum(axis=(1,2,3,4),dtype=np.float64)
        rankings[b] = np.argsort(score,kind='stable').tolist()
    trace = rows(path/'trace.csv')
    review = {}
    for percent in (20,30,40,50):
        b = str(percent)
        plan = design['budgets'][b]
        cut = pruned['budgets'][b]
        lo,hi = math.ceil(total*percent/100),math.floor(total*(percent+.5)/100)
        amount = 0
        positions = {k:0 for k in keys}
        route = [r for r in trace if r['budget']==b]
        for step,t in enumerate(route,1):
            assert int(t['step'])==step and amount<lo
            choices = []
            for k in keys:
                old = positions[k]
                limit = old or len(removed[k])
                # First rank step includes the cost of introducing the projection.
                # Subsequent singly removed directions have nondecreasing marginal loss.
                first = limit-1 if old else 1
                for r in range(first,limit):
                    delta = removed[k][r]-removed[k][old]
                    if amount+delta<=hi:
                        choices.append(((loss[k][r]-loss[k][old])/delta,k,-r))
            ratio,k,negative = min(choices)
            assert (k,-negative)==(t['layer'],int(t['proposed']))
            assert math.isclose(float(t['proposed_rate']),ratio,rel_tol=1e-9)
            old = positions[k]
            assert old==int(t['old'])
            amount -= removed[k][old]
            idx = -negative
            while idx+1<len(removed[k]) and amount+removed[k][idx+1]>=lo:
                idx+=1
            amount+=removed[k][idx]
            positions[k]=idx
            assert int(t['rank'])==idx and int(t['saved'])==amount
        assert {k:v or None for k,v in positions.items()}==plan['ranks']
        assert lo<=amount==plan['saved']<=hi
        savings = {k:removed[k][positions[k]] for k in keys}
        assert savings==plan['by_layer']
        assert {g:sum(v for k,v in savings.items() if k.startswith(g+'.')) for g in blocks}==plan['by_block']
        assert all(plan['parameters']==total-amount==checks['models'][a+'-'+b]['actual_parameters']
                   for a in ['V-Auto','W'])
        # Verify integer correction using an equivalent common-denominator objective.
        widths = [len(rankings[g]) for g in blocks]
        denom = sum(cost.values())
        units = [(cost[g+'.conv1.conv']+cost[g+'.conv2.conv'])//n for g,n in zip(blocks,widths)]
        candidates = []
        for nums in itertools.product(*[{n*amount//denom, (n*amount+denom-1)//denom} for n in widths]):
            s = sum(u*n for u,n in zip(units,nums))
            if lo<=s<=hi:
                penalty = sum(abs(n*denom-w*amount)*(max(widths)//w) for w,n in zip(widths,nums))
                candidates.append((abs(s-amount),penalty,nums,s))
        gap,_,nums,s = min(candidates)
        for g,n in zip(blocks,nums):
            assert cut['removed'][g]==n and sorted(rankings[g][n:])==cut['keep'][g]
        assert cut['parameters']==total-s==checks['models']['P-L1-'+b]['actual_parameters']
        assert gap==cut['gap_parameters']
        review[b]=dict(steps=len(route),saved=amount,pruned_saved=s,gap=gap,matched=True)
    assert sum(v['steps'] for v in review.values())==len(trace)
    print(y,review,flush=True)
    return dict(year=y,lock=pin,review=review)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    args=parser.parse_args()
    assert __debug__
    for y in (2020,2021):
        result = verify(y,args.run)
        with (ROOT/f'results/brats{y}/analysis'/args.run/'independent.json').open('x') as f:
            json.dump(result,f,indent=2)
