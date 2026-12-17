"""Post-hoc exploration of inherited failures. Does not modify the registered screens."""
import csv
from pathlib import Path
import sys

import numpy as np

from analyze_light import EVENTS, FIELDS, REGIONS, export
from groups import ARMS, PAIRS, data, digest, read


def main(root):
    summary = read(root/'summary.json')['all']
    with (root/'paired.csv').open() as f:
        patients = list(csv.DictReader(f))
    ids = [r['case'] for r in patients]
    assert ids==read(root/'protocol.json')['val'] and len(ids)==len(set(ids))==187
    def col(arm,f):
        return np.array([float(r[arm+'_'+f]) for r in patients])
    def cases(mask):
        return [c for c,keep in zip(ids,mask) if keep]
    def stable(arms):
        return np.all([(col(k,r+'_voxels')>0)==(col(arms[0],r+'_voxels')>0)
                       for k in arms[1:] for r in REGIONS],axis=0)
    def transitions(a,b,f):
        alt,ref = (set(summary['levels'][k][f]) for k in (a,b))
        return dict(added=sorted(alt-ref),resolved=sorted(ref-alt))
    positive = col('O','ET_target')>0
    groups = dict(consistent_all=stable(ARMS),consistent_light=stable(ARMS[1:]),
                  et_positive=positive,et_negative=~positive)
    def cond(x,mask):
        return dict(n=int(mask.sum()),mean=float(x[mask].mean()) if mask.any() else None,
                    contribution=float(x[mask].sum()/len(x)))
    out = dict(sources={k:digest(root/k) for k in ['protocol.json','summary.json','paired.csv']},
               script=digest(Path(__file__)),negative=cases(~positive),
               occupancy_change=cases(~groups['consistent_all']),
               occupancy_change_light=cases(~groups['consistent_light']),pairs={})
    rows = [dict(case=c,et_negative=int(not positive[i]),occupancy_change=int(not groups['consistent_all'][i]),
                 occupancy_change_light=int(not groups['consistent_light'][i])) for i,c in enumerate(ids)]
    for a,b in PAIRS:
        key = a+'-'+b
        pair = summary['pairs'][key]
        masks = dict(groups,stable=stable([a,b]))
        masks['changed'] = ~masks['stable']
        d = out['pairs'][key] = dict(events={f:transitions(a,b,f) for f in EVENTS+('below10','below1')},
                                   occupancy_change=cases(masks['changed']))
        for f in FIELDS:
            x = col(a,f)-col(b,f)
            np.testing.assert_allclose(x.mean(),pair[f]['mean'],rtol=0,atol=1.e-10)
            item = d[f] = {m:cond(x,mask) for m,mask in masks.items()}
            item['largest_abs'] = [dict(case=ids[i],delta=float(x[i])) for i in np.argsort(-abs(x),kind='stable')[:5]]
            for u,v in [('stable','changed'),('et_positive','et_negative')]:
                assert abs(item[u]['contribution']+item[v]['contribution']-x.mean())<1.e-10
            if f.startswith('macro_'):
                for i,r in enumerate(rows):
                    r[key+'_'+f] = x[i]
        if a in ['AB','AI'] and b=='O':
            for group in ('drops','gains'):
                orig,now = (set(summary['pairs'][t][group]) for t in ['A-O',key])
                d[group] = dict(retained=sorted(orig&now),new=sorted(now-orig),resolved=sorted(orig-now))
    export(root/'patient_deltas.csv',rows)
    data.write_json(root/'diagnosis.json',out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
