"""Check all F10 patient scores via independent surfaces and nearest neighbors."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np

import nibabel as nib
from scipy.spatial import cKDTree

ROOT = Path('../datasets/cache/BraTS2020')


def check(args):
    row, out = args
    case = row['case']
    pred = np.asanyarray(nib.load(out/'F10'/f'{case}.nii.gz').dataobj)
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
        assert abs(float(row['F10_'+r+'_dice'])-dice) < 1e-10, case
        assert abs(float(row['F10_'+r+'_hd95_mm'])-hd) < 1e-10, case
    return case


def run(out):
    with (out/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    stats = json.loads((out/'summary.json').read_text())
    assert stats['n'] == len(rows) == len(set(r['case'] for r in rows)) == 55
    for r in rows:
        case = r['case']
        raw = json.loads((out/'runs'/f'{case}.json').read_text())['runs']
        assert int(r['trigger']) == int(float(r['risk'])>=0.5354811841486439)
        assert raw['R2']['windows'] == 8+18*int(r['trigger'])
        for name in stats['methods']:
            assert raw[name]['seconds'] == float(r[name+'_seconds'])
    for name,m in stats['methods'].items():
        latencies = [float(r[name+'_seconds']) for r in rows]
        reductions = [100*(1-s/float(r['orig_seconds'])) for r,s in zip(rows,latencies)]
        for k,v in [('median',statistics.median(latencies)),
                    ('p90',statistics.quantiles(latencies,n=10,method='inclusive')[8]),
                    ('median_paired_reduction',statistics.median(reductions)),
                    ('total',sum(latencies))]:
            assert abs(v-m['timing'][k]) < 1e-9
    with ProcessPoolExecutor(max_workers=3) as pool:
        checked = list(pool.map(check, [(r,out) for r in rows]))
    print('All timing and F10 mask checks passed',len(checked))


if __name__=='__main__':
    run(Path(sys.argv[1]))
