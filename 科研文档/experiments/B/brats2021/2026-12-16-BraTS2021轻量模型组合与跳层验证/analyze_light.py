"""Aggregate all four frozen arms, with the same patient as the resampling unit."""
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from groups import HERE, ARMS, PAIRS, data, get_groups, read, digest

REGIONS = ('WT','TC','ET')
FIELDS = [r+'_'+suffix for r in ('macro',)+REGIONS for suffix in ('dice','hd95_mm')]
EVENTS = ('empty','nonempty_zero','fp_cases')


def export(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=6)
def draws(n):
    return np.random.default_rng(42).integers(0,n,size=(10000,n))


def interval(x,func=np.mean):
    return np.percentile(func(x[draws(len(x))],axis=1),[2.5,97.5]).tolist()


def median_effect(x):
    return dict(median=float(np.median(x)),ci95=interval(x,np.median),
                positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))


def describe(x,ids,higher):
    assert len(ids)==len(x)>1 and np.isfinite(x).all()
    signed = x if higher else -x
    loo = (x.sum()-x)/(len(x)-1)
    i = np.argmax(abs(x-x.mean()))
    return dict(mean=float(x.mean()),median=float(np.median(x)),ci95=interval(x),
                better=int((signed>0).sum()),tied=int((signed==0).sum()),worse=int((signed<0).sum()),
                median_abs=float(np.median(abs(x))),worst=float(x[signed.argmin()]),
                worst_case=ids[signed.argmin()],best=float(x[signed.argmax()]),best_case=ids[signed.argmax()],
                loo_range=[float(loo.min()),float(loo.max())],influential=ids[i],without_influential=float(loo[i]))


def fidelity(records, ids):
    def col(k,f='changed'):
        return np.array([records[c]['changes'][k+'-A'][f] for c in ids])
    levels, savings = {},{}
    for k in ('AB','AI'):
        counts = col(k)
        a,b,e = (col(k,f) for f in ('corrected','damaged','both_wrong'))
        assert np.array_equal(counts,a+b+e)
        levels[k] = dict(changed_median=float(np.median(counts)),changed_total=int(counts.sum()),
                         corrected=int(a.sum()),damaged=int(b.sum()),both_wrong=int(e.sum()),
                         net_corrected=median_effect(a-b))
        if k=='AI':
            valid = counts>0
            rel = 100*(1-col('AB')[valid]/counts[valid])
            savings['AB-'+k] = dict(saved=median_effect(counts-col('AB')),denominator=len(rel),
                                    relative=median_effect(rel) if len(rel) else None)
    return dict(levels=levels,savings=savings)


def group(records,ids,full=False):
    def col(k,f):
        return np.array([records[c]['scores'][k][f] for c in ids])
    def who(keep):
        return [c for c,v in zip(ids,keep) if v]
    target = col('O','target')
    positive = target>0
    levels, comparisons = {}, {}
    for k in ARMS:
        assert np.array_equal(target,col(k,'ET_target'))
        n,tp = col(k,'ET_voxels'),col(k,'ET_tp')
        levels[k] = {f:float(col(k,f).mean()) for f in FIELDS}
        for r in REGIONS:
            assert np.array_equal(col(k,r+'_target'),col('O',r+'_target'))
        levels[k].update(empty=who(positive & (n==0)),nonempty_zero=who(positive & (n>0) & (tp==0)),
            fp_cases=who((~positive) & (n>0)), fp_voxels=int(n[~positive].sum()),
            below10=who(positive & (10*tp<target)),below1=who(positive & (100*tp<target)),
            false_negatives=int((target[positive]-tp[positive]).sum()),
            false_positives=int((n[positive]-tp[positive]).sum()),
            recall=float(100*np.mean(tp[positive]/target[positive])) if positive.any() else None)
    for a,b in PAIRS:
        change = {f:col(a,f)-col(b,f) for f in FIELDS}
        res = {f:describe(x,ids,f.endswith('_dice')) for f,x in change.items()}
        res['drops'] = who(change['macro_dice'] < -1)
        res['gains'] = who(change['macro_dice'] > 1)
        if full:
            res['common'] = {}
            for r in REGIONS:
                va,vb = col(a,r+'_voxels'),col(b,r+'_voxels')
                keep = (col(a,r+'_target')>0) & (va>0) & (vb>0)
                sub = who(keep)
                item = dict(n=len(sub),lost=who((vb>0)&(va==0)),new=who((vb==0)&(va>0)))
                for m in ('dice','hd95_mm'):
                    item[m] = describe(change[r+'_'+m][keep],sub,m=='dice')
                def surface(k):
                    return np.array([records[c]['surfaces'][k+'_'+r] for c in sub])
                item['surface2mm'] = describe(surface(a)-surface(b),sub,True)
                res['common'][r] = item
        comparisons[a+'-'+b] = res
    return dict(n=len(ids),positive=int(positive.sum()),levels=levels,pairs=comparisons)


def timing(root,meta,cohort):
    records,rows,snapshots,repeat = {},[],set(),{}
    for i,c in enumerate(meta['cases']):
        rec = records[c] = read(root/'runs'/(c+'.json'))
        first = [ARMS[(i+j)%4] for j in (0,1,3,2)]
        again = c in meta['repeated']
        assert rec['case']==c and rec['orders']==([first,first[::-1]] if again else [first])
        assert len(rec['runs'])==len(rec['orders'])
        assert set(rec['repeat_diff'])==(set(ARMS) if again else set())
        repeat.update({c+'_'+k:v for k,v in rec['repeat_diff'].items()})
        snapshots.update([rec['before'],rec['after']])
        for j,(trial,seq) in enumerate(zip(rec['runs'],rec['orders']),1):
            assert list(trial)==seq
            for pos,k in enumerate(seq,1):
                assert trial[k]['seconds']>0 and trial[k]['peak']>0
                rows.append(dict(case=c,round=j,method=k,position=pos,**trial[k]))
    assert len(rows)==812 and len(repeat)==64
    export(root/'timing.csv',rows)

    def trial(cases,rounds):
        def seconds(k):
            return np.array([np.mean([records[c]['runs'][j][k]['seconds'] for j in rounds]) for c in cases])
        values = {k:seconds(k) for k in ARMS}
        levels = {}
        for k,t in values.items():
            peak = max(records[c]['runs'][j][k]['peak'] for c in cases for j in rounds)
            levels[k] = dict(median=float(np.median(t)),p90=float(np.percentile(t,90)),
                             total=float(t.sum()),peak_gib=peak/2**30)
        effects = {}
        for a,b in PAIRS+[('AI','AB')]:
            x,y = values[a],values[b]
            effects[a+'-'+b] = dict(median_effect(100*(1-x/y)),total_gain=float(100*(1-x.sum()/y.sum())),
                                      seconds_saved=median_effect(y-x))
        return dict(n=len(cases),levels=levels,pairs=effects)
    repeated,ids = meta['repeated'],meta['cases']
    assert all(sum(c in ids[i::4] for c in repeated)==4 for i in range(4))
    return dict(first=trial(ids,[0]),distinct=trial(cohort['without_overlap'],[0]),
                by_first={k:trial(ids[i::4],[0]) for i,k in enumerate(ARMS)},
                repeat_first=trial(repeated,[0]),repeat_reverse=trial(repeated,[1]),
                repeated_mean=trial(repeated,[0,1]),snapshots=sorted(snapshots),
                repeated=len(repeat),repeat_diff={k:v for k,v in repeat.items() if v})


def safety(q,a,b):
    return {f:len(q['levels'][a][f])<=len(q['levels'][b][f]) for f in EVENTS}


def screen(q,t,k,ref,reduction):
    assert k in ('AB','AI') and ref in ('A','O')
    key = k+'-'+ref
    x,y = t['levels'][k],t['levels'][ref]
    d = q['pairs'][key]
    gates = dict(speed=t['pairs'][key]['median']>=(20 if ref=='O' else 10),
                 total=x['total']<y['total'],p90=x['p90']<=y['p90'],
                 peak=x['peak_gib']<=y['peak_gib']+.25)
    if ref=='O':
        gates['parameters'] = reduction>=30
    for r in ('macro',)+REGIONS:
        gates[r+'_dice'] = d[r+'_dice']['mean']>=-.5
        gates[r+'_hd95'] = d[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .50)
    gates.update(safety(q,k,ref))
    return dict(passed=all(gates.values()),gates=gates,old_hd95=d['macro_hd95_mm']['mean']<=0)


def decision(criteria,t):
    ab,ai = (criteria[k+'-A'] for k in ('AB','AI'))
    failed_quality = any(not val for key,val in ai['gates'].items()
                         if key.endswith(('_dice','_hd95')) or key in EVENTS)
    necessary = ab['passed'] and failed_quality
    prefer_AI = ai['passed'] and (not ab['passed'] or t['pairs']['AI-AB']['median']>0)
    return dict(necessary=necessary,prefer_AI=prefer_AI)


def advantage(diff,distinct,safe,changes):
    d,h = diff['macro_dice'],diff['macro_hd95_mm']
    dice = safe and d['ci95'][0]>0 and h['mean']<=0 and d['loo_range'][0]>=0 and distinct['macro_dice']['mean']>0
    hd = safe and h['ci95'][1]<0 and d['mean']>=0 and h['loo_range'][1]<=0 and distinct['macro_hd95_mm']['mean']<0
    return dict(dice_advantage=dice,hd95_advantage=hd,quality_advantage=dice or hd,
                fewer_changes=changes['saved']['ci95'][0]>0,et_safe=safe)


def main(root):
    meta,cohort = read(root/'protocol.json'),read(HERE/'groups.json')
    assert get_groups()==cohort
    ids = meta['cases']
    assert meta['split']=='val' and ids==meta['timed']==meta['val']==cohort['val']
    assert meta['methods']==ARMS and meta['repeated']==cohort['repeated']
    assert digest(HERE/'registration.txt')==meta['registration']
    assert all(digest(Path(k))==v for k,v in meta['files'].items())
    done = read(root/'complete.json')
    assert done['cases']==len(ids)==187 and done['timings']==812
    records,history,sd,coverage = {},[],[],[]
    for c in ids:
        rec = records[c] = read(root/'scores'/(c+'.json'))
        assert c==rec['case'] and rec['sources']==records[ids[0]]['sources']
        assert (rec['scores']['O']['target']>0)==(c in cohort['positive'])
        for k in ARMS:
            assert digest(root/k/(c+'.nii.gz'))==rec['masks_sha256'][k]
        sd.append(dict(case=c,max_error=rec['max_hd95_error'],**rec['surfaces']))
        row = dict(case=c,**{k:rec[k] for k in ['raw_gt_sha256','gt_sha256','cache_image_sha256']},
                   **rec['masks_sha256'])
        for k,h in rec['history'].items():
            row.update({k+'_'+f:v for f,v in h.items() if f!='delta'})
            row.update({k+'_'+f:v for f,v in h['delta'].items()})
        history.append(row)
        n = rec['scores']['O']['target']
        row = dict(case=c,small=int(c in cohort['small']),target=n)
        for k,d in rec['scores'].items():
            assert d['ET_target']==n and d['ET_tp']<=min(n,d['ET_voxels'])
            tp = d['ET_tp']
            for field,val in dict(tp=tp,fp=d['ET_voxels']-tp,fn=n-tp,
                                  recall=100*tp/n if n else None,dice=d['ET_dice']).items():
                row[k+'_'+field] = val
        coverage.append(row)

    sha = records[ids[0]]['sources']
    assert sha['protocol.json']==digest(root/'protocol.json')
    assert sha['score_light.py']==digest(HERE/'score_light.py')
    export(root/'paired.csv',[dict(case=c,**{g:int(c in cohort[g]) for g in ('small','low','overlap')},
        **{k+'_'+f:v for k in ARMS for f,v in records[c]['scores'][k].items()}) for c in ids])
    export(root/'changes.csv',[dict(case=c,**{k+'_'+f:v for k,obj in records[c]['changes'].items()
                                             for f,v in obj.items()}) for c in ids])
    export(root/'history.csv',history)
    export(root/'surfaces.csv',sd)
    export(root/'et_coverage.csv',coverage)
    result = {}
    for tag,g in [('all','val'),('distinct','without_overlap'),('small','small'),
                  ('low','low'),('positive','positive')]:
        result[tag] = group(records,cohort[g],tag in ('all','distinct'))
    result['time'] = timing(root,meta,cohort)
    reduction = 100*(1-meta['A']['parameters']/meta['original']['parameters'])
    result['parameter_reduction'] = reduction
    for tag,period,key,g in [('all','first','criteria','val'),('distinct','distinct','sensitivity','without_overlap')]:
        f = result['fidelity' if tag=='all' else 'fidelity_distinct'] = fidelity(records,cohort[g])
        q,t = result[tag],result['time'][period]
        checks = result[key] = {k+'-'+b:screen(q,t,k,b,reduction) for b in ('A','O') for k in ('AB','AI')}
        result[key+'_decision'] = decision(checks,t)
        if tag=='all':
            checks['AB-AI'] = advantage(q['pairs']['AB-AI'],result['distinct']['pairs']['AB-AI'],
                                       all(safety(q,'AB','AI').values()),f['savings']['AB-AI'])
    result['history'] = dict(
        O_changed=sum(x['O_changed'] for x in history),
        O_affected=sum(x['O_changed']>0 for x in history),
        A_ET_volume_differences=sum(x['A_ET_voxels_delta']!=0 for x in history),
        A_delta={f:describe(np.array([x['A_'+f] for x in history]),ids,f.endswith('dice')) for f in FIELDS})
    result['sources'] = dict(sha,analysis=digest(Path(__file__)),groups=digest(HERE/'groups.json'),
                             registration=meta['registration'],supplement=digest(HERE/'supplement.txt'))
    data.write_json(root/'summary.json',result)
    print(result['criteria'],result['criteria_decision'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
