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
        return np.array([records[c]['changes'][k+'-G'][f] for c in ids])
    levels, savings = {},{}
    for k in ARMS[1:]:
        counts = col(k)
        a,b,e = (col(k,f) for f in ('corrected','damaged','both_wrong'))
        assert np.array_equal(counts,a+b+e)
        levels[k] = dict(changed_median=float(np.median(counts)),changed_total=int(counts.sum()),
                         corrected=int(a.sum()),damaged=int(b.sum()),both_wrong=int(e.sum()),
                         net_corrected=median_effect(a-b))
        if k!='P4':
            valid = counts>0
            rel = 100*(1-col('P4')[valid]/counts[valid])
            savings['P4-'+k] = dict(saved=median_effect(counts-col('P4')),denominator=len(rel),
                                    relative=median_effect(rel) if len(rel) else None)
    return dict(levels=levels,savings=savings)


def group(records,ids,full=False):
    def col(k,f):
        return np.array([records[c]['scores'][k][f] for c in ids])
    def who(keep):
        return [c for c,v in zip(ids,keep) if v]
    target = col('G','target')
    positive = target>0
    levels, comparisons = {}, {}
    for k in ARMS:
        assert np.array_equal(target,col(k,'ET_target'))
        n,tp = col(k,'ET_voxels'),col(k,'ET_tp')
        levels[k] = {f:float(col(k,f).mean()) for f in FIELDS}
        levels[k].update(empty=who(positive & (n==0)),nonempty_zero=who(positive & (n>0) & (tp==0)),
            fp_cases=who((~positive) & (n>0)), fp_voxels=int(n[~positive].sum()),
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
        for a,b in PAIRS:
            x,y = values[a],values[b]
            effects[a+'-'+b] = dict(median_effect(100*(1-x/y)),total_gain=float(100*(1-x.sum()/y.sum())),
                                      seconds_saved=median_effect(y-x))
        return dict(n=len(cases),levels=levels,pairs=effects)
    repeated,ids = meta['repeated'],meta['cases']
    return dict(first=trial(ids,[0]),distinct=trial(cohort['without_overlap'],[0]),
                by_first={k:trial(ids[i::4],[0]) for i,k in enumerate(ARMS)},
                repeat_first=trial(repeated,[0]),repeat_reverse=trial(repeated,[1]),
                repeated_mean=trial(repeated,[0,1]),snapshots=sorted(snapshots),
                repeated=len(repeat),repeat_diff={k:v for k,v in repeat.items() if v})


def safety(q,a,b):
    return {f:len(q['levels'][a][f])<=len(q['levels'][b][f]) for f in EVENTS}


def screen(q,t,k):
    key = k+'-G'
    x,y = t['levels'][k],t['levels']['G']
    d = q['pairs'][key]
    gates = dict(speed=t['pairs'][key]['median']>=10,total=x['total']<y['total'],
                 p90=x['p90']<=y['p90'],peak=x['peak_gib']<=y['peak_gib']+.25)
    for r in ('macro',)+REGIONS:
        gates[r+'_dice'] = d[r+'_dice']['mean']>=-.5
        gates[r+'_hd95'] = d[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .50)
    gates.update(safety(q,k,'G'))
    return dict(passed=all(gates.values()),gates=gates,old_hd95=d['macro_hd95_mm']['mean']<=0)


def advantage(diff,distinct,safe,changes):
    d,h = diff['macro_dice'],diff['macro_hd95_mm']
    dice = safe and d['ci95'][0]>0 and h['mean']<=0 and d['loo_range'][0]>=0 and distinct['macro_dice']['mean']>0
    hd = safe and h['ci95'][1]<0 and d['mean']>=0 and h['loo_range'][1]<=0 and distinct['macro_hd95_mm']['mean']<0
    return dict(dice_advantage=dice,hd95_advantage=hd,quality_advantage=dice or hd,
                fewer_changes=changes['saved']['ci95'][0]>0,et_safe=safe)


def main(root):
    meta = read(root/'protocol.json')
    cohort = read(HERE/'groups.json')
    # Python 3.8 may use a relative __file__ on direct execution of groups.py
    # and an absolute one on import. Check both resolved paths and hashes.
    current = get_groups()
    for g in (cohort, current):
        normalized = {str(Path(p).resolve()):h for p,h in g['files'].items()}
        assert len(normalized) == len(g['files'])
        g['files'] = normalized
    assert cohort == current
    ids = meta['cases']
    assert meta['methods']==ARMS and ids==meta['val']==meta['timed']==cohort['val']
    assert meta['registration']==digest(HERE/'registration.txt') and meta['repeated']==cohort['repeated']
    assert read(root/'complete.json')['timings']==812
    records,sd,history,sha = {},[],[],{}
    for c in ids:
        r = records[c] = read(root/'scores'/(c+'.json'))
        if not sha:
            sha = r['sources']
        assert sha==r['sources'] and c==r['case']
        assert (r['scores']['G']['target']>0)==(c in cohort['positive'])
        for k in ARMS:
            assert digest(root/k/(c+'.nii.gz'))==r['masks_sha256'][k]
        sd.append(dict(case=c,max_error=r['max_hd95_error'],**r['surfaces']))
        prior = r['history']
        history.append(dict(case=c,**{k:v for k,v in prior.items() if k!='delta'},**prior['delta'],
                            **{f:r[f] for f in ('gt_sha256','raw_gt_sha256','cache_image_sha256')},**r['masks_sha256']))
    assert digest(HERE/'score_2021.py')==sha['score_2021.py'] and digest(root/'protocol.json')==sha['protocol.json']
    export(root/'paired.csv',[dict(case=c,**{g:int(c in cohort[g]) for g in ('small','low','overlap')},
        **{k+'_'+f:v for k in ARMS for f,v in records[c]['scores'][k].items()}) for c in ids])
    export(root/'changes.csv',[dict(case=c,**{k+'_'+f:v for k,obj in records[c]['changes'].items()
                                             for f,v in obj.items()}) for c in ids])
    export(root/'surfaces.csv',sd)
    export(root/'history.csv',history)
    ranges = {'all':ids,'distinct':cohort['without_overlap'],'small':cohort['small'],
              'low':cohort['low'],'positive':cohort['positive']}
    result = {tag:group(records,sub,tag in ('all','distinct')) for tag,sub in ranges.items()}
    result['time'] = timing(root,meta,cohort)
    result['fidelity'] = fidelity(records,ids)
    result['fidelity_distinct'] = fidelity(records,cohort['without_overlap'])
    q = result['all']
    for tag,period in [('criteria','first'),('sensitivity','distinct')]:
        result[tag] = {k+'-G':screen(q if tag=='criteria' else result['distinct'],result['time'][period],k)
                       for k in ARMS[1:]}
    for k in ('I','D4'):
        key = 'P4-'+k
        result['criteria'][key] = advantage(q['pairs'][key],result['distinct']['pairs'][key],
                              all(safety(q,'P4',k).values()),result['fidelity']['savings'][key])
    prior = np.array([v['changed'] for v in history])
    result['history'] = dict(total=int(prior.sum()),median=float(np.median(prior)),max=int(prior.max()),
        affected=int((prior>0).sum()),shared_with_P4=sum(r['shared_with_P4'] for r in history),
        delta={f:float(np.mean([r[f] for r in history])) for f in FIELDS})
    result['sources'] = dict(sha,analysis=digest(Path(__file__)),groups=digest(HERE/'groups.json'))
    data.write_json(root/'summary.json',result)
    print(result['criteria'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
