"""Post hoc comparison on existing 2020 validation scores only. No joint timing."""
import csv
from pathlib import Path
import sys

import numpy as np

from groups import HERE, data, digest, read
from analyze_2021 import describe, median_effect, FIELDS

BASE = HERE.parent.parent/'brats2020'
R = BASE/'2026-12-16-BraTS2020首级序列压缩与残差验证'
T = BASE/'2026-12-16-BraTS2020原版权重迁移与组合验证'
ROOT = Path('results/brats2020/analysis')


def main(out):
    sources = {}
    for src in [R,T]:
        checks = {name:sha for sha,name in (line.split('  ',1) for line in
                  (src/'review.sha256').read_text().splitlines())}
        for filename in ['paired.csv','changes.csv','protocol.json']:
            assert digest(src/filename)==checks[filename]
            sources[src.name+'/'+filename] = checks[filename]
    r,t = [read(d/'protocol.json') for d in (R,T)]
    for key in ('val','cases','manifest','uuid','grid','pilot'):
        assert r[key]==t[key]
    assert all(t['A'][k]==v for k,v in r['A'].items())
    ids = r['val']
    assert len(ids)==len(set(ids))==55 and ids==r['cases']

    def table(folder,name):
        with (folder/name).open() as f:
            rows = list(csv.DictReader(f))
        assert [x['case'] for x in rows]==ids
        return rows
    a,b = [table(d,'paired.csv') for d in (R,T)]
    ca,cb = [table(d,'changes.csv') for d in (R,T)]
    parents = {}
    for x,y,c in zip(a,b,ids):
        assert all(x[k]==y['A_'+k[2:]] for k in x if k.startswith('G_'))
        h = digest(ROOT/'2026-12-16-stage0-residual/G'/(c+'.nii.gz'))
        assert h==digest(ROOT/'2026-12-16-stage0-transfer/A'/(c+'.nii.gz'))
        parents[c] = h

    def analyze(idx):
        cases = [ids[i] for i in idx]
        def values(rows,key):
            return np.array([float(rows[j][key]) for j in idx])
        result = dict(n=len(idx))
        for label,pair in [('P4-A',((b,'AB'),(b,'A'))),('I-A',((a,'I'),(a,'G'))),
                           ('P4-I',((b,'AB'),(a,'I')))]:
            (rows1,x),(rows2,y) = pair
            diffs = {f:values(rows1,x+'_'+f)-values(rows2,y+'_'+f) for f in FIELDS}
            result[label] = {k:describe(v,cases,k.endswith('dice')) for k,v in diffs.items()}
            result[label]['drops'] = [c for c,d in zip(cases,diffs['macro_dice']) if d < -1]
        i,p = values(ca,'IG_changed'),values(cb,'AB-A_changed')
        result['changes_vs_A'] = dict(I=float(np.median(i)),P4=float(np.median(p)),
                                       saved_by_P4=median_effect(i-p))
        return result

    primary = analyze(list(range(len(ids))))
    skip = [j for j,c in enumerate(ids) if not c.endswith('_086')]
    assert len(skip)==54
    data.write_json(out/'prior_2020.json',dict(script=digest(Path(__file__)),sources=sources,
        same_A_masks=parents,epoch=r['A']['epoch'],checkpoint=r['A']['sha256'],
        all=primary,without_086=analyze(skip)))


if __name__=='__main__':
    main(Path(sys.argv[1]))
