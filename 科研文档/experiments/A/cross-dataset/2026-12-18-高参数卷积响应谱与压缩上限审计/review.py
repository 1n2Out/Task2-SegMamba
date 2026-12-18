"""Recompute the rank thresholds, energy and deployment counts from saved tables."""
import csv
import math
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def read(folder,file):
    with (folder/file).open() as f:
        return list(csv.DictReader(f))


def review(year):
    base = HERE/str(year)
    stats = json.loads((base/'audit.json').read_text())
    run = ROOT/f'results/brats{year}/analysis'/stats['run']
    for line in (base/'outputs.sha256').read_text().splitlines():
        digest,name = line.split('  ')
        assert sha256((run/name).read_bytes()).hexdigest()==digest
        if name!='moments.npz':
            assert sha256((base/name).read_bytes()).hexdigest()==digest
    layers = read(base,'layers.csv')
    totals = {r['layer']:int(r['parameters']) for r in layers}
    assert len(totals)==len(layers) and sum(totals.values())==67416196
    curves = read(base,'spectra.csv')
    summary = read(base,'summary.csv')
    assert len(summary)==8 and {s['layer'] for s in summary}=={k['layer'] for k in layers if int(k['candidate'])}
    by_threshold = {p:dict(totals) for p in (90,95,99)}
    fixed = dict(totals)
    rank1 = dict(totals)
    with np.load(run/'moments.npz') as z:
        for s in summary:
            key = s['layer']
            x = z[key]
            # Singular values of PSD covariance equal the eigenvalues up to roundoff.
            d = np.linalg.svd(x,compute_uv=False)
            values = [r for r in curves if r['layer']==key]
            assert len(values)==len(d)
            energies = np.cumsum(d)/sum(d)
            assert np.allclose(energies,[float(r['energy']) for r in values],atol=1e-10,rtol=0)
            ratio = np.array([float(r['singular'])**2 for r in values])/int(s['positions'])
            assert np.max(abs(ratio-d))<=d[0]*1e-10
            # Count reduced kernels and 1x1 projections directly by tensor shape.
            def cost(r):
                return math.prod([r,int(s['cin']),3,3,3])+math.prod([int(s['cout']),r,1,1,1])
            rank1[key] = cost(1)
            for j,row in enumerate(values,1):
                assert int(row['rank'])==j and int(row['parameters'])==cost(j)
            for p,counts in by_threshold.items():
                r = next(j+1 for j,c in enumerate(energies) if c>=p/100)
                assert int(s[f'r{p}'])==r
                counts[key] = min(counts[key],cost(r))
            if key.startswith('encoder5.'):
                fixed[key] = cost(96 if '.conv1.' in key else 112)
    assert sum(fixed.values())==47005828
    for p,counts in by_threshold.items():
        assert abs(100*(1-sum(counts.values())/sum(totals.values()))-stats['savings_pct'][f'r{p}'])<1e-9
    result = dict(fixed=sum(fixed.values()),rank1=sum(rank1.values()),spectrum_rows=len(curves),
                  retained_parameters={p:sum(d.values()) for p,d in by_threshold.items()},svd_verified=True)
    print(year,result)
    return result


if __name__=='__main__':
    assert __debug__
    verified = {y:review(y) for y in [2020,2021]}
    assert (HERE/'2020/layers.csv').read_bytes()==(HERE/'2021/layers.csv').read_bytes()
    with (HERE/'review.json').open('x') as f:
        json.dump(verified,f,indent=2)
