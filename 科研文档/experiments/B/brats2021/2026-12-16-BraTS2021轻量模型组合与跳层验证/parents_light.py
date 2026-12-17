"""Paired diagnostics for the two parents, without comparing times across sessions."""
import csv
from pathlib import Path
import sys

import numpy as np
from groups import HERE, digest, read, data
from analyze_light import describe, median_effect, export, FIELDS

PRIOR = HERE.parent/'2026-12-16-BraTS2021首级共享更新与跳层验证'
FEATURES = ['update','p_bias','i_bias','error_vs_update']


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def compare_features(root,meta):
    series = []
    matched = meta['cases'][::12]
    assert len(matched)==16
    out = [dict(case=c) for c in matched]
    for folder,tag in [(PRIOR,'O'),(root,'A')]:
        probe = read(folder/'probe.json')
        expected = meta['A' if tag=='A' else 'original']['sha256']
        assert probe['patients']==matched and probe['gpu']==meta['uuid']
        assert probe['checkpoint_sha256']==expected and probe['windows']==18
        assert all(digest(Path(p))==h for p,h in probe['files'].items())
        raw = rows(folder/'probe.csv')
        assert [(r['case'],r['parent'],int(r['window'])) for r in raw]==[
            (c,tag,j) for c in matched for j in range(18)]
        batch = {}
        for f in FEATURES:
            x = np.array([float(r[f]) for r in raw]).reshape(16,18)
            assert np.isfinite(x).all() and np.all(x>=0)
            vals = np.median(x,axis=1)
            prior = probe['summary'][tag][f]
            np.testing.assert_allclose(vals,prior['patients'],atol=1.e-10,rtol=0)
            np.testing.assert_allclose([vals.min(),np.median(vals),vals.max()],
                                       [prior[k] for k in ['min','median','max']],atol=1.e-10,rtol=0)
            batch[f] = vals*100
            for i,val in enumerate(batch[f]):
                out[i][tag+'_'+f+'_pct'] = float(val)
        series.append(batch)
    export(root/'features.csv',out)
    result = {}
    for f in FEATURES:
        x,y = [s[f] for s in series]
        result[f] = dict(O=median_effect(x),A=median_effect(y),difference_pp=median_effect(y-x))
    return result


def compare_parents(root,ids):
    prior,current = rows(PRIOR/'paired.csv'),rows(root/'paired.csv')
    old_c,new_c = rows(PRIOR/'changes.csv'),rows(root/'changes.csv')
    assert all([r['case'] for r in table]==ids for table in (prior,current,old_c,new_c))
    for a,b in zip(prior,current):
        assert all(float(a[f])==float(b['O_'+f[2:]]) for f in a if f.startswith('G_'))
        assert all(a[f]==b[f] for f in ('small','low','overlap'))
    out = [dict(case=c) for c in ids]
    effects = {}
    for tag,scores,changes,base,ab,ai in [('O',prior,old_c,'G','P4','I'),('A',current,new_c,'A','AB','AI')]:
        effect = {}
        for k,b,kind in [(ab,base,'P4'),(ai,base,'skip'),(ab,ai,'P4_skip')]:
            res = {}
            for f in ['macro_dice','macro_hd95_mm','WT_hd95_mm']:
                x = np.array([float(r[k+'_'+f])-float(r[b+'_'+f]) for r in scores])
                res[f] = describe(x,ids,f.endswith('dice'))
                if f=='macro_dice':
                    res['drops'] = [c for c,d in zip(ids,x) if d < -1]
                for i,v in enumerate(x):
                    out[i][tag+'_'+kind+'_'+f] = v
            if b==base:
                counts = np.array([int(r[k+'-'+b+'_changed']) for r in changes])
                res['changed'] = median_effect(counts)
                for i,v in enumerate(counts):
                    out[i][tag+'_'+kind+'_changed'] = v
            effect[k+'-'+b] = res
        effects[tag] = effect
    contrasts = {}
    for f in ['macro_dice','macro_hd95_mm','WT_hd95_mm']:
        x = np.array([r['A_P4_skip_'+f]-r['O_P4_skip_'+f] for r in out])
        contrasts[f] = describe(x,ids,f.endswith('dice'))
        for i,v in enumerate(x):
            out[i]['difference_'+f] = v
    export(root/'parents.csv',out)
    return dict(parents=effects,interaction=contrasts)


def main(root):
    meta,old = [read(folder/'protocol.json') for folder in (root,PRIOR)]
    for f in ('cases','manifest','uuid','grid','original','torch','cuda','cudnn','gpu','driver','scope','monai'):
        assert meta[f]==old[f],f
    assert meta['cases']==read(HERE/'groups.json')['val']
    # Check the fingerprint list of the earlier validation-only session, without re-running it.
    for line in (PRIOR/'review.sha256').read_text().splitlines():
        h,name = line.split('  ',1)
        assert digest(PRIOR/name)==h
    sources = [HERE/'supplement.txt',PRIOR/'review.sha256',HERE/'analyze_light.py',Path(__file__)]
    for d in (PRIOR,root):
        sources.extend(d/k for k in ['protocol.json','probe.csv','probe.json','changes.csv','paired.csv'])
    summary = read(root/'summary.json')
    replay = summary['history']['O_changed']
    result = dict(sources={str(p):digest(p) for p in sources},replay_diff=replay,
                  features_pct=compare_features(root,meta))
    if not replay:
        result.update(compare_parents(root,meta['cases']))
    data.write_json(root/'parents.json',result)


if __name__=='__main__':
    main(Path(sys.argv[1]))
