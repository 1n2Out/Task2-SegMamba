"""Post hoc optimization audit using only the fixed spectra and allocations.
No backtracking, no replacement ranks, no segmentation scores used.
"""
from functools import reduce
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

from spec_d import B,D,read,rows,sha
from aggregate import export,dump

A = D.parent/'2026-12-18-高参数卷积响应谱与压缩上限审计'
PARENT = 67_416_196
EPS = 1.e-12  # percentage points, eight-layer average


def options(architecture,spectra):
    """Independent reconstruction from the sorted spectrum, all legal positive ranks."""
    actions = {}
    for row in architecture:
        if row['candidate']!='1':
            continue
        name = row['layer']
        parts = [s for s in spectra if s['layer']==name]
        cin,cout = int(row['cin']),int(row['cout'])
        assert [int(s['rank']) for s in parts]==list(range(1,cout+1))
        values = [float(s['eigenvalue']) for s in parts]
        assert min(values)>=-1e-9*max(values) and values==sorted(values,reverse=True)
        values = [max(0.,v) for v in values]
        base = int(row['parameters'])
        assert base==27*cin*cout
        norm = math.fsum(values)
        choices = [(0,0.)]
        for r in range(1,cout+1):
            saving = base-r*(27*cin+cout)
            if saving<=0:
                break
            assert saving==int(parts[r-1]['saved_if_useful'])
            lost = math.fsum(values[r:])/norm if norm else 0.
            choices.append((saving,lost*100/8))
        assert choices[1][0]>0 and choices[-1][0]>0
        actions[name] = choices
    assert len(actions)==8
    return actions


def minima(groups,unit):
    """Merging a layer adds its cost and offsets the discrete saving index."""
    best = np.array([0.])
    for group in groups:
        now = np.full(len(best)+max(s for s,_ in group)//unit,np.inf)
        for s,c in group:
            assert s%unit==0
            j = s//unit
            block = now[j:j+len(best)]
            np.minimum(block,best+c,out=block)
        best = now
    return best


def bounds(a,b,low,high,limit):
    """Exact feasible extrema for (encoder5 savings / total savings).
    For each fixed block saving, extrema occur at the smallest and largest
    permitted saving in the six remaining layers. Costs are additive.
    """
    minimum,left,right = math.inf,math.inf,-math.inf
    assert high>=low>0
    for i in np.flatnonzero(np.isfinite(a)):
        start,stop = max(0,low-i),min(len(b),high-i+1)
        if stop<=start:
            continue
        section = b[start:stop]
        cost = a[i]+section.min()
        minimum = min(minimum,cost)
        if cost>limit+EPS:
            continue
        valid = np.flatnonzero(a[i]+section<=limit+EPS)+start
        left = min(left,100*i/(i+valid[-1]))
        right = max(right,100*i/(i+valid[0]))
    assert 0<=left<=right<=100 and 0<=minimum<=limit+EPS
    return float(minimum),float(left),float(right)


def test():
    # Exhaustive, deliberately non-monotone tiny examples with exact and zero ties.
    rng = np.random.default_rng(42)
    for _ in range(80):
        g = [[(0,0.)]+[(int(i),float(v)) for i,v in zip(rng.choice(np.arange(1,13),4,replace=False),
                      rng.integers(0,10,4))] for k in range(4)]
        choices = [(sum(s),sum(v),sum(s[:2])) for configs in product(*g) for s,v in [zip(*configs)]]
        s0,c0,_ = choices[int(rng.integers(1,len(choices)))]
        low,high = max(s0-2,1),s0+3
        got = bounds(minima(g[:2],1),minima(g[2:],1),low,high,c0)
        ratios = [100*five/s for s,c,five in choices if low<=s<=high and c<=c0]
        expected = min(c for s,c,five in choices if low<=s<=high),min(ratios),max(ratios)
        assert got==expected


def audit(y):
    data = read(B/str(y)/'allocation.json')
    assert data['original']==PARENT and data['year']==y
    arch = rows(A/str(y)/'layers.csv')
    choices = options(arch,rows(A/str(y)/'spectra.csv'))
    five = [k for k in choices if k.startswith('encoder5.')]
    rest = [k for k in choices if k not in five]
    assert len(five)==2 and len(rest)==6
    unit = reduce(math.gcd,(s for opts in choices.values() for s,_ in opts))
    assert unit==192
    a = minima([choices[k] for k in five],unit)
    b = minima([choices[k] for k in rest],unit)
    # Recompute all eight in a different order without splitting into two groups.
    full = minima(sorted(choices.values(),key=len),unit)
    cap = (len(a)-1)*unit
    removable = sum(int(p['parameters']) for p in arch if p['layer'] in five)
    assert cap==23_855_232 and removable==23_887_872
    assert (len(full)-1)*unit==data['limits']['max_lowrank']
    diagnostics = read(B/str(y)/'checks.json')['models']
    def observed(k):
        return 100*math.fsum(v['variance_error'] for v in diagnostics[k]['diagnostics'].values())/8
    records = []
    for target in [20,30,40,50]:
        plan = data['budgets'][str(target)]
        lo,hi = plan['bounds']
        assert lo==(PARENT*target+99)//100 and hi==(PARENT*(2*target+1))//200
        low,high = (lo+unit-1)//unit,hi//unit
        for k,r in plan['ranks'].items():
            saving,loss = choices[k][r or 0]
            assert saving==plan['by_layer'][k] and abs(loss-12.5*plan['loss'][k])<EPS
        greedy = math.fsum(choices[k][r or 0][1] for k,r in plan['ranks'].items())
        assert abs(greedy-observed('V-Auto-'+str(target)))<EPS
        optimum,left,right = bounds(a,b,low,high,greedy)
        assert abs(full[low:high+1].min()-optimum)<EPS
        actual = 100*plan['by_block']['encoder5.layer']/plan['saved']
        assert left-EPS<=actual<=right+EPS and lo<=plan['saved']<=hi
        single = a[low:high+1].min(initial=np.inf)
        # Check the restriction to the two encoder5 layers by direct enumeration too.
        assert single==min((v+w for s,v in choices[five[0]] for z,w in choices[five[1]]
                            if lo<=s+z<=hi),default=np.inf)
        assert math.isfinite(single)==(target<=30)
        if target==30:
            assert data['fixed']['parameters']==47_005_828
            assert lo<=PARENT-47_005_828<=hi and single<=observed('V-Fixed')+EPS
        records.append(dict(year=y,budget=target,unit=unit,lo=lo,hi=hi,
            encoder5_lowrank_cap=cap,encoder5_lowrank_cap_pct=100*cap/PARENT,
            encoder5_removed_cap_pct=100*removable/PARENT,
            required_other_savings=max(0,lo-cap),min_other_share_pct=100*max(0,lo-cap)/lo,
            calibration_auto_pct=greedy,minimum_loss_pct=optimum,gap_pp=greedy-optimum,
            calibration_weight_pct=observed('W-'+str(target)),
            encoder5_only_best_pct=float(single) if math.isfinite(single) else None,
            fixed_pct=observed('V-Fixed') if target==30 else None,
            share_auto_pct=actual,share_low_pct=left,share_high_pct=right))
    return records


def main(out):
    assert __debug__ and sha(A/'review.sha256') in (B/'registration.txt').read_text()
    assert sha(B/'review.sha256') in (D/'registration.txt').read_text()
    files = {}
    for p,keys in [(A,['layers.csv','spectra.csv']),(B,['allocation.json','checks.json'])]:
        hashes = {n:h for h,n in (t.split('  ',1) for t in (p/'review.sha256').read_text().splitlines())}
        for y in ['2020','2021']:
            for name in keys:
                f = p/y/name
                h = sha(f)
                assert hashes[y+'/'+name]==h
                files[str(f.relative_to(D.parent))]=h
    test()
    cases = audit(2020)+audit(2021)
    out.mkdir(exist_ok=True,parents=True)
    export(out/'capacity.csv',cases)
    dump(out/'capacity_audit.json',dict(inputs=files,code=sha(Path(__file__)),precision_pp=EPS,
        brute_force_examples=80,split_and_whole_dp_match=True,encoder5_enumeration_match=True,
        states='original or any positive rank with real savings',selected_new_models=0))
    for r in cases:
        print(r['year'],r['budget'],*[round(r[k],6) for k in ['calibration_auto_pct','minimum_loss_pct',
            'gap_pp','share_auto_pct','share_low_pct','share_high_pct']])


if __name__=='__main__':
    main(Path(sys.argv[1]))
