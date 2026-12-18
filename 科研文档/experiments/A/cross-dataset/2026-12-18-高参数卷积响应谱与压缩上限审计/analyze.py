"""Tabulate the measured spectra and independently check against legacy moments."""
import argparse
import shutil
from collect import HERE, ROOT, VSCAN, REG, GRID, KEYS, sha, save, table
import csv
import json
import math
import numpy as np
import torch
import scipy.linalg as la


def analyze(year, run):
    src = ROOT/f'results/brats{year}/analysis'/run
    protocol,done = [json.loads((src/f).read_text()) for f in ('protocol.json','complete.json')]
    for k,v in done['hashes'].items():
        assert sha(src/k)==v
    for k,v in protocol['sources'].items():
        assert sha(ROOT/k)==v
    assert protocol['registration']==REG and protocol['year']==year and done['windows']==144
    old = json.loads((VSCAN/str(year)/'protocol.json').read_text())
    assert protocol['ids']==old['calibration'] and protocol['parent']==old['original']['sha256']
    legacy = ROOT/f'results/brats{year}/analysis'/('2026-12-17-vscan' if year==2020 else '2026-12-17-vscan-r2')/'moments.npz'
    assert sha(legacy)==old['moments_sha']
    with (src/'layers.csv').open() as f:
        layers = list(csv.DictReader(f))
    total = sum(int(r['parameters']) for r in layers)
    assert total==67416196 and all(r['output'] for r in layers)
    with (src/'windows.csv').open() as f:
        records = list(csv.DictReader(f))
    assert [(r['case'],[int(r[c]) for c in 'dhw']) for r in records]==[(c,x) for c in old['calibration'] for x in GRID]
    rows,curves,audit = [],[],{}
    fixed = total
    with np.load(src/'moments.npz') as z, np.load(legacy) as original:
        assert set(z.files)==set(KEYS)
        for key in KEYS:
            row = next(r for r in layers if r['layer']==key)
            i,o,n = (int(row[f]) for f in ('cin','cout','parameters'))
            assert 27*i*o==n and row['candidate']=='1'
            size = list(map(int,row['output'].split('x')))
            count = 144*math.prod(size[2:])
            assert count==done['counts'][key] and size[:2]==[1,o]
            x = z[key]
            assert x.shape==(o,o) and np.isfinite(x).all()
            trace = np.trace(x)
            energy_err = abs(math.fsum(float(r[key]) for r in records)/count/trace-1)
            symmetry = la.norm(x-x.T)/la.norm(x)
            values = torch.linalg.eigvalsh(torch.from_numpy(x)).flip(0).numpy()
            other = la.eigvalsh(x,driver='evr')[::-1]
            err = np.max(abs(values-other))/values[0]
            assert values[0]>0 and values[-1]>=-1e-9*values[0]
            assert max(err,symmetry,energy_err,abs(values.sum()/trace-1))<=1e-9
            cum = np.cumsum(values.clip(min=0))/trace
            assert (np.diff(cum)>=0).all() and abs(cum[-1]-1)<1e-9
            ranks = {f'r{p}':int(np.searchsorted(cum,p/100))+1 for p in (90,95,99)}
            c = 27*i+o
            rec = dict(layer=key,cin=i,cout=o,positions=count,parameters=n,per_rank=c,
                       max_reduction=n-c,largest_saving_rank=(n-1)//c,**ranks)
            for r,(e,a) in enumerate(zip(values,cum),1):
                curves.append(dict(layer=key,rank=r,eigenvalue=e,singular=math.sqrt(max(e,0)*count),
                                   energy=a,parameters=r*c,saved_if_useful=max(0,n-r*c)))
            check = dict(symmetry=symmetry,trace=trace,trace_rel_error=energy_err,
                         min_eigenvalue=values[-1],eigen_rel_error=err,terminal_energy=cum[-1])
            if key.startswith('encoder5.'):
                j = int(key.split('.')[2][-1])
                ref = original['conv'+str(j)]
                r = (96,112)[j-1]
                change = la.norm(x-ref)/la.norm(ref)
                delta = abs(cum[r-1]-old['fit'][j-1]['objective_retained'])
                print('regression',year,key,change,delta)
                assert change<=1e-4 and delta<=1e-5
                check.update(fixed_rank=r,retained=cum[r-1],legacy_error=change,retained_error=delta)
                fixed -= n-c*r
            audit[key] = check
            rows.append(rec)
    assert fixed==47005828
    caps = {t:100*sum(max(0,r['parameters']-r['per_rank']*r[t]) for r in rows)/total
            for t in ('r90','r95','r99')}
    stats = dict(year=year,run=run,total=total,n_modules=len(layers),fixed=fixed,
                 ceiling_pct=100*sum(r['max_reduction'] for r in rows)/total,
                 selected=sum(r['parameters'] for r in rows),savings_pct=caps,
                 legacy_sha=old['moments_sha'],layers=audit)
    print(year,stats['selected'],stats['ceiling_pct'],caps)
    for r in rows:
        print(r['layer'],r['r90'],r['r95'],r['r99'])
    table(src/'spectra.csv',curves)
    table(src/'summary.csv',rows)
    save(src/'audit.json',stats)
    files = sorted(p for p in src.iterdir() if p.is_file())
    with (src/'outputs.sha256').open('x') as f:
        for p in files:
            print(sha(p),p.name,sep='  ',file=f)
    dest = HERE/str(year)
    dest.mkdir(exist_ok=False)
    for p in files+[src/'outputs.sha256']:
        if p.suffix!='.npz':
            shutil.copyfile(p,dest/p.name)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('year',type=int,choices=(2020,2021))
    ap.add_argument('run')
    args = ap.parse_args()
    torch.set_num_threads(4)
    analyze(args.year,args.run)
