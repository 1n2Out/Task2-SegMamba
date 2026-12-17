"""Post-hoc sensitivity only. No fitted threshold or policy selection."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def run(out):
    with (out / 'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    assert n == 187 and len({r['case'] for r in rows}) == n
    rare = [r['case'] for r in rows].index('BraTS2021_01435')
    dice = np.array([float(r['delta_dice_pp']) for r in rows])
    hd = np.array([float(r['delta_hd95_mm']) for r in rows])
    ranks = {k: np.array([int(r[k + '_rank']) for r in rows]) for k in ('R1', 'R2')}
    with (out / 'risks.csv').open() as f:
        risks = list(csv.DictReader(f))
    assert [r['case'] for r in risks] == [r['case'] for r in rows]
    entropy = np.array([float(r['R2']) for r in risks])
    result = {'descriptive_only': True, 'budgets': {}}
    for key, rank in ranks.items():
        result['budgets'][key] = {}
        for k in range(16, 21):
            mask = rank <= k
            result['budgets'][key][k] = dict(
                gain_pp=dice[mask].sum()/n, hd_change_mm=hd[mask].sum()/n,
                no_01435_hd_change_mm=hd[mask & (np.arange(n) != rare)].sum()/(n-1),
                new_case=rows[np.argmin(abs(rank-k))]['case'])
    experiments = []
    for seed in range(1000):
        flags = np.zeros(n, dtype=bool)
        for test in np.array_split(np.random.default_rng(seed).permutation(n), 5):
            other = np.delete(entropy, test)
            flags[test] = entropy[test] >= np.sort(other)[-(len(other)//10)]
        if seed == 42:
            assert np.array_equal(flags, [int(r['R2_trigger']) for r in rows])
        k = flags.sum()
        diff = (dice[flags].sum() - dice[ranks['R1'] <= k].sum())/n
        experiments.append([k, flags[rare], dice[flags].sum()/n, hd[flags].sum()/n, diff])
    a = np.array(experiments)
    result['fold_seeds_0_to_999'] = {}
    for name, mask in [('all', np.ones(len(a), bool)), ('hit', a[:,1]==1), ('miss', a[:,1]==0)]:
        group = a[mask]
        if len(group):
            result['fold_seeds_0_to_999'][name] = dict(
                count=len(group), beats_equal_n_rank_R1=int((group[:,4]>0).sum()),
                n_range=[int(group[:,0].min()), int(group[:,0].max())],
                median_gain_pp=np.median(group[:,2]), median_hd_change_mm=np.median(group[:,3]))
    (out / 'sensitivity.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
