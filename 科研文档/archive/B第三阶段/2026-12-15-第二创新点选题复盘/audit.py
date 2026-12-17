"""Reproduce the option review on the fixed BraTS2021 validation split.
Run from SegMamba. Optional positional argument is a NEW per-case CSV path.
No training, inference, or test cases. Coordinates are in Z,X,Y order.
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("../common").resolve()))
from brats2021.data import DEFAULT_CACHE_DIR, DEFAULT_DATA_ROOT, load_manifest


def best_pair(counts):
    """Minimize sum of squared distances to the nearest centre, per axis."""
    n = len(counts)
    lo, hi = np.flatnonzero(counts)[[0, -1]]
    # Enumerate two distinct starts in [0, n-128], covering the entire extent.
    a, b = np.triu_indices(n - 127, k=1)
    keep = (a <= lo) & (b + 127 >= hi) & (b - a <= 128)
    a, b = a[keep], b[keep]
    # Positions below k go to the first centre. Drop the common quadratic
    # term and compute both remaining terms using prefix sums.
    k = (a + b + 127) // 2 + 1
    x = np.arange(n, dtype=float) - 63.5
    mass = np.r_[0, counts.cumsum()]
    moment = np.r_[0, (x * counts).cumsum()]
    score = (a*a*mass[k] - 2*a*moment[k]
             + b*b*(mass[-1]-mass[k]) - 2*b*(moment[-1]-moment[k]))
    i = score.argmin()
    return int(a[i]), int(b[i])


def covering_pair(counts, starts):
    """Move outer starts outward only as needed to retain all input support."""
    lo, hi = np.flatnonzero(counts)[[0, -1]]
    return min(starts[0], lo), max(starts[1], hi - 127)


def layouts(image):
    assert image.shape == (155, 4, 240, 240) and image.dtype == np.float16
    # Ignore the sign bit so both +0 and -0 count as background.
    mask = ((image.view('uint16') & 32767) != 0).any(axis=1)
    hist = [mask.sum(axis=axes) for axes in [(1, 2), (0, 2), (0, 1)]]
    z, full, coarse, mid = (0, 27), (0, 64, 112), (0, 112), (24, 88)
    fixed = (z, mid, mid)
    grids = {
        'original': (z, full, full),
        'coarse': (z, coarse, coarse),
        'fixed': fixed,
        'guarded': tuple(map(covering_pair, hist, fixed)),
        'fit': tuple(map(best_pair, hist)),
    }
    return hist, grids


def analyse(case):
    cache = DEFAULT_CACHE_DIR / case
    hist, grids = layouts(np.load(cache / 'image.npy', mmap_mode='r'))
    # Read labels only after all coordinates have been selected.
    label = np.load(cache / 'label.npy', mmap_mode='r')
    assert label.shape == (155, 240, 240)
    coords = np.nonzero(label)
    wt = label[coords]
    assert len(wt) and set(np.unique(wt)) <= {1, 2, 4}
    out = {'case': case}
    for name, grid in grids.items():
        assert all(0 <= p[0] < p[-1] <= len(h)-128 and max(np.diff(p)) <= 128
                   for h, p in zip(hist, grid))
        gaps = np.stack([np.minimum.reduce([np.abs(v-s-63.5) for s in starts])
                         for v, starts in zip(coords, grid)])
        worst = gaps.max(axis=0)
        dist = np.sqrt((gaps**2).sum(axis=0))
        outside = any(h[:p[0]].any() or h[p[-1]+128:].any() for h, p in zip(hist, grid))
        out[name+'_grid'] = str(grid)
        out[name+'_uncovered_input'] = int(outside)
        out[name+'_miss'] = int((worst > 63.5).sum())
        out[name+'_mean_dist'] = dist.mean()
        out[name+'_floor'] = 100*np.mean(dist >= 16*np.sqrt(2*np.log(1000)))
        for m in (8, 16, 32):
            out[name+'_edge'+str(m)] = 100*np.mean(worst > 63.5-m)
        out[name+'_et_edge16'] = 100*np.mean(worst[wt == 4] > 47.5) if np.any(wt == 4) else np.nan
    return out


def scores(ids):
    matrices = []
    for tag in ('baseline', 'complementary-scan', 'direction-gate'):
        path = Path('results/brats2021') / ('segmamba-'+tag) / 'validation/epoch_100/per_patient.csv'
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert [r['patient_id'] for r in rows] == ids
        volumes = np.array([int(r['ET_target_voxels']) for r in rows])
        if not matrices:
            ref_volumes = volumes
        assert np.array_equal(volumes, ref_volumes)
        pos = volumes > 0
        d = np.array([[float(r[c+'_dice']) for c in ('WT', 'TC', 'ET')] for r in rows])*100
        matrices.append(d)
        diff = d - matrices[0]
        print(tag, 'macro %.6f, delta %.6f, ET+ (%d) macro delta %.6f, ET- FP %d' %
              (d.mean(), diff.mean(), pos.sum(), diff[pos].mean(), (d[~pos, 2] == 0).sum()))
    values = np.stack([d.mean(axis=1) for d in matrices])
    gains = values.max(axis=0) - values[0]
    print('Oracle whole-case selection gain (pp): %.6f' % gains.mean())
    return values, gains


if __name__ == '__main__':
    ids = load_manifest(DEFAULT_DATA_ROOT / 'split_seed42.json')['splits']['val']
    assert len(ids) == len(set(ids)) == 187
    values, gains = scores(ids)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(analyse, ids))
    for col in rows[0]:
        if col != 'case' and not col.endswith('_grid'):
            x = np.array([r[col] for r in rows])
            print(col, 'mean %.5f median %.4f max %.4f nonzero %d' %
                  (np.nanmean(x), np.nanmedian(x), np.nanmax(x), (x > 0).sum()))
    if len(sys.argv) > 1:
        for i, row in enumerate(rows):
            row.update(zip(('baseline', 'B1', 'B2'), values[:, i]))
            row['oracle_gain_pp'] = gains[i]
        with open(sys.argv[1], 'x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
