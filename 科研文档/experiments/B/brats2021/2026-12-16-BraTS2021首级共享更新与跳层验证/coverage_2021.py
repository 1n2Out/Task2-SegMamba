"""Exploratory review of low ET coverage and influential cases. Uses the paired table."""
from pathlib import Path
import csv
import sys
import numpy as np
from groups import ARMS, PAIRS, HERE, digest, read, data
from analyze_2021 import export,describe


def main(root):
    with (root/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    groups = read(HERE/'groups.json')
    assert [r['case'] for r in rows]==groups['val']
    out = []
    for r in rows:
        c = r['case']
        target = int(r['G_ET_target'])
        assert (target>0)==(c in groups['positive'])
        row = dict(case=c,small=r['small'],target=target)
        for k in ARMS:
            assert int(r[k+'_ET_target'])==target
            row[k+'_tp'] = tp = int(r[k+'_ET_tp'])
            row[k+'_fp'] = int(r[k+'_ET_voxels'])-tp
            row[k+'_fn'] = target-tp
            row[k+'_recall'] = 100*tp/target if target else None
            row[k+'_dice'] = float(r[k+'_ET_dice'])
        out.append(row)
    export(root/'et_coverage.csv',out)
    report = dict(script=digest(Path(__file__)),table=digest(root/'paired.csv'))
    for group in ('positive','small'):
        ids = groups[group]
        cohort = [r for r in out if r['case'] in ids]
        v = {k:np.array([r[k+'_recall'] for r in cohort]) for k in ARMS}
        report[group] = dict(n=len(ids),levels={k:dict(
            mean=float(x.mean()),median=float(np.median(x)),
            below_10=[c for c,s in zip(ids,x) if s<10],below_1=[c for c,s in zip(ids,x) if s<1])
            for k,x in v.items()},pairs={a+'-'+b:describe(v[a]-v[b],ids,True) for a,b in PAIRS})
    for k in ARMS:
        pos = [r for r in out if r['target']]
        hits = np.array([r[k+'_tp'] for r in pos])
        fps = np.array([r[k+'_fp'] for r in pos])
        fns = np.array([r[k+'_fn'] for r in pos])
        assert np.all(hits+fps>0)
        report['positive']['levels'][k].update(
            tp=int(hits.sum()),fp=int(fps.sum()),fn=int(fns.sum()),
            precision_pct=float(100*np.mean(hits/(hits+fps))))
    report['negative'] = {r['case']:{k:r[k+'_fp'] for k in ARMS} for r in out if not r['target']}
    data.write_json(root/'et_coverage.json',report)


if __name__=='__main__':
    main(Path(sys.argv[1]))
