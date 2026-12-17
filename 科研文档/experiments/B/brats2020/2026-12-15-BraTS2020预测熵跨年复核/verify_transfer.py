"""Independent pooled surface-distance and patient resampling checks after scoring."""
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('../datasets/cache/BraTS2020')


def check(args):
    row, out = args
    case = row['case']
    pred = np.asanyarray(nib.load(out/'E2'/f'{case}.nii.gz').dataobj)
    truth = np.load(ROOT/case/'label.npy', mmap_mode='r').transpose(1,2,0)
    assert json.loads((ROOT/case/'metadata.json').read_text())['spacing_xyz_mm'] == [1,1,1]
    def surface(a):
        inner = a.copy()
        for axis in range(3):
            inner &= np.roll(a,1,axis) & np.roll(a,-1,axis)
            for i in (0,-1):
                inner.swapaxes(0,axis)[i] = False
        return np.argwhere(a & ~inner)
    for r, labels in [('WT', [1,2,4]), ('TC', [1,4]), ('ET',[4])]:
        a, b = [np.isin(x,labels) for x in (pred,truth)]
        s = int(a.sum()+b.sum())
        dice = 200*np.count_nonzero(a & b)/s if s else 100.
        if not s or not a.any() or not b.any():
            hd = np.linalg.norm(a.shape) if s else 0.
        else:
            x,y = surface(a),surface(b)
            hd = np.percentile(np.r_[cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]],95)
        assert abs(float(row['E2_'+r+'_dice'])-dice) < 1e-10, case
        assert abs(float(row['E2_'+r+'_hd95_mm'])-hd) < 1e-10, case
    return case


def run(out):
    summary = json.loads((out/'summary.json').read_text())
    with (out/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=3) as pool:
        verified = list(pool.map(check, [(row,out) for row in rows]))
    n = len(rows)
    assert n == 55 and len(set(verified)) == n
    def col(key):
        return np.array([float(r[key]) for r in rows])
    d, h = (np.mean([col('orig_'+r+'_'+m)-col('E2_'+r+'_'+m)
                     for r in ['WT','TC','ET']], axis=0) for m in ['dice','hd95_mm'])
    draws = np.random.default_rng(42).integers(0,n,(10000,n))
    def ci(a):
        return np.percentile(a,[2.5,97.5]).tolist()
    results = dict(checked=n, draws=len(draws), seed=42)
    for mode in ('main','five'):
        def simulate(ix):
            count = ((col('R2')[ix]>=0.5354811841486439).sum(axis=1) if mode=='main'
                     else np.full(len(ix),5))
            take = np.arange(n)[None,:] < count[:,None]
            def chosen(key):
                return np.take_along_axis(ix, np.argsort(col(key+'_rank')[ix],axis=1), axis=1)
            r1 = (d[chosen('R1')]*take).mean(axis=1)
            r2 = (d[chosen('R2')]*take).mean(axis=1)
            hd = (h[chosen('R2')]*take).mean(axis=1)
            return r2, hd, r2-r1, r2-count*d[ix].mean(axis=1)/n
        a,b,c,e = simulate(np.arange(n)[None,:])
        full = summary[mode]['full']
        assert abs(full['R2']['gain_pp']-a[0])<1e-10
        assert abs(full['R2']['hd_change_mm']-b[0])<1e-10
        assert abs(full['R1']['gain_pp']-(a-c)[0])<1e-10
        assert abs(full['R0_gain_pp']-(a-e)[0])<1e-10
        results[mode] = dict(zip(['gain_pp','hd_change_mm','vs_R1_pp','vs_R0_pp'],map(ci,simulate(draws))))
    (out/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Reproduced Dice/HD95 and selection gains',n)


if __name__=='__main__':
    run(Path(sys.argv[1]))
