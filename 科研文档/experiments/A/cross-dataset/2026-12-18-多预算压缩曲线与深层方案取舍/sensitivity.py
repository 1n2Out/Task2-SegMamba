"""从完整逐例表核查分组、逐一剔除和判空事件。结果不参与选模或过筛。"""
from pathlib import Path
import sys

import numpy as np

from spec_d import D,V,read,rows,sha
from aggregate import dump,export
from frontier import directory

OVERLAP=V.parents[1]/'brats2020'/'2026-12-15-BraTS2020预测熵跨年复核'/'overlap'/'summary.json'
REGIONS=('WT','TC','ET')
MEANS=[r+'_'+m for r in ('macro',)+REGIONS for m in ('dice','hd95_mm')]
EVENTS=['empty','nonempty_zero','fp_cases']


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0)


def scene(folder):
    report,review,meta,groups=[read(folder/f) for f in
        ['summary.json','audit.json','protocol.json','groups.json']]
    assert sha(folder/'summary.json')==review['summary']
    y,b=report['year'],report['budget']
    assert meta['year']==y and meta['split']=='val'
    q=report['quality']['all']
    data=rows(folder/'paired.csv')
    ids=np.array([r['case'] for r in data])
    n=len(ids)
    assert list(ids)==meta['cases']==groups['all'] and n==q['n']==(55 if y==2020 else 187)
    overlap=read(OVERLAP)
    assert overlap['manifests'][str(y)]['manifest_sha256']==meta['manifest']
    same_images={pair[y-2020] for pair in overlap['exact_cases']}
    assert len(same_images)==7 and same_images.issubset(ids)
    if y==2021:
        assert set(ids)-set(groups['without_overlap'])==same_images
        assert len(groups['without_pilot'])==165 and set(groups['without_pilot'])<=set(groups['positive'])
    def vector(method,metric):
        return np.array([float(r[method+'_'+metric]) for r in data])
    def col(method):
        d={f:vector(method,f) for f in MEANS}
        t,p,h=[vector(method,'ET_'+s) for s in ('target','voxels','tp')]
        assert np.array_equal(t,vector('O','ET_target'))
        d.update(empty=(t>0)&(p==0),nonempty_zero=(t>0)&(p>0)&(h==0),fp_cases=(t==0)&(p>0))
        return d
    results,diagnostic,changes=[],[],[]
    ref=col('O')
    for k in meta['methods'][1:]:
        alt=col(k)
        tag=dict(year=y,budget=b,mode=meta['mode'],method=k,n=n)
        gate=report['gates'][k]
        d=q['pairs'][k+'-O']
        failed=[]
        removed=[[] for c in ids]
        for f in MEANS+EVENTS:
            diff=alt[f].astype(float)-ref[f]
            higher=f.endswith('dice')
            threshold=(-.5 if higher else .25 if f.startswith('macro') else .5) if f in MEANS else 0.
            full=diff.mean() if f in MEANS else diff.sum()
            # Leave out each subject directly, independently of the stored sum formula.
            leave_one=np.array([np.delete(diff,i).mean() if f in MEANS else np.delete(diff,i).sum()
                                for i in range(n)])
            if f in MEANS:
                same(d[f]['mean'],full)
                same([leave_one.min(),leave_one.max()],d[f]['loo_range'])
                same(leave_one[list(ids).index(d[f]['influential'])],d[f]['without_influential'])
            else:
                for method,s in [(k,alt),('O',ref)]:
                    assert q['levels'][method][f]==list(ids[s[f]])
                for idx in np.flatnonzero(diff):
                    changes.append(dict(**tag,case=ids[idx],event=f,change=int(diff[idx]),
                        target=int(data[idx]['O_ET_target']),
                        original_voxels=int(data[idx]['O_ET_voxels']),candidate_voxels=int(data[idx][k+'_ET_voxels']),
                        original_hits=int(data[idx]['O_ET_tp']),candidate_hits=int(data[idx][k+'_ET_tp'])))
            def violates(value):
                return value<threshold if higher else value>threshold
            if violates(full):
                failed.append(f)
            for i in np.flatnonzero(violates(leave_one)):
                removed[i].append(f)
            assert gate['tests'][f]==(not violates(full))
            worst=diff.argmin() if higher else diff.argmax()
            results.append(dict(**tag,metric=f,threshold=threshold,full=full,
                omit_min=leave_one.min(),omit_max=leave_one.max(),omit_min_id=ids[leave_one.argmin()],
                omit_max_id=ids[leave_one.argmax()],n_violations_after_omission=sum(violates(leave_one)),
                worst_id=ids[worst] if diff[worst] else '',worst_delta=diff[worst],
                without_worst=leave_one[worst]))
        assert failed==[t for t in gate['failed'] if t in MEANS+EVENTS]
        assert (not failed)==gate['quality']
        changes_status=[ids[i] for i,v in enumerate(removed) if bool(v)!=bool(failed)]
        diagnostic.append(dict(**tag,quality_pass=not failed,exceeded='|'.join(failed),
            quality_pass_omit_one=sum(not z for z in removed),changes_status='|'.join(changes_status)))
    inputs={p:sha(folder/p) for p in ['summary.json','paired.csv','protocol.json','audit.json','groups.json']}
    return results,diagnostic,changes,inputs


def main(out,formal):
    observed=read(out/'observations.json')
    assert observed['formal']==formal
    effects,gates,events,inputs=[],[],[],{}
    for y in (2020,2021):
        for b in (30,40,50):
            a,h,t,s=scene(directory(y,b,formal))
            effects.extend(a)
            gates.extend(h)
            events.extend(t)
            key=f'{y}-{b}'
            for f,digest in observed['inputs'][key].items():
                if f in s:
                    assert s[f]==digest
            inputs[key]=s
    assert len(gates)==22 and len(effects)==242
    export(out/'omit_one.csv',effects)
    export(out/'omit_one_quality.csv',gates)
    files=['omit_one.csv','omit_one_quality.csv']
    if events:
        export(out/'et_event_changes.csv',events)
        files.append('et_event_changes.csv')
    dump(out/'sensitivity_audit.json',dict(only_quality=True,mode='formal' if formal else 'quality',
         scenes=inputs,script=sha(Path(__file__)),overlap=sha(OVERLAP),events=len(events),
         outputs={k:sha(out/k) for k in files}))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ['formal','quality']
    mode=sys.argv[1]=='formal'
    main(D if mode else D/'quality',mode)
