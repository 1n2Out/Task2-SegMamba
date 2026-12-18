"""Patient-level estimands. Each resample keeps the methods and regions together."""
from functools import lru_cache
import numpy as np

REGIONS = ('WT','TC','ET')
FIELDS = [r+'_'+m for r in ('macro',)+REGIONS for m in ('dice','hd95_mm')]
EVENTS = ('empty','nonempty_zero','fp_cases')


@lru_cache(maxsize=8)
def sample(n):
    return np.random.default_rng(42).integers(0,n,size=(10000,n))


def effect(x,ids,higher=True,median=False,adjust=False):
    x = np.asarray(x,dtype=np.float64)
    assert len(ids)==len(x)>0 and np.isfinite(x).all()
    signed = x if higher else -x
    values = x[sample(len(x))]
    estimates = (np.median if median else np.mean)(values,axis=1)
    result = dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),
                  ci95=np.percentile(estimates,[2.5,97.5]).tolist(),
                  better=int(np.sum(signed>0)),tied=int(np.sum(signed==0)),worse=int(np.sum(signed<0)),
                  worst_case=ids[signed.argmin()],worst=float(x[signed.argmin()]),
                  best_case=ids[signed.argmax()],best=float(x[signed.argmax()]))
    if adjust:
        family = 6 if adjust is True else int(adjust)
        result['ci_family'+str(family)] = np.quantile(estimates,[.025/family,1-.025/family]).tolist()
    if len(ids)>1 and not median:
        loo = (np.sum(x)-x)/(len(x)-1)
        j = int(np.argmax(abs(loo-x.mean())))
        result.update(loo_range=[float(loo.min()),float(loo.max())],
                      influential=ids[j],without_influential=float(loo[j]))
    return result


def compare(db,ids,arms,pairs,full=False,family=False):
    def column(k,f):
        return np.array([db[c][k][f] for c in ids])
    def who(mask):
        return [c for c,flag in zip(ids,mask) if flag]
    truth = column('O','ET_target')
    pos = truth>0
    levels,pairwise,recall = {},{},{}
    for k in arms:
        assert np.array_equal(truth,column(k,'ET_target'))
        n,h = column(k,'ET_voxels'),column(k,'ET_tp')
        recall[k] = 100.*h[pos]/truth[pos]
        levels[k] = {f:float(column(k,f).mean()) for f in FIELDS}
        levels[k].update(empty=who(pos & (n==0)),nonempty_zero=who(pos & (n>0) & (h==0)),
                         fp_cases=who(~pos & (n>0)),fp_voxels=int(n[~pos].sum()),
                         recall=float(recall[k].mean()) if pos.any() else None)
    for a,b in pairs:
        delta = {f:column(a,f)-column(b,f) for f in FIELDS}
        result = {f:effect(x,ids,f.endswith('dice'),adjust=family if a=='V-Auto' and b!='O' and f=='macro_dice' else False)
                  for f,x in delta.items()}
        result.update(drops=who(delta['macro_dice']< -1),gains=who(delta['macro_dice']>1))
        if pos.any():
            result['recall'] = effect(recall[a]-recall[b],who(pos))
        if full:
            result['common'] = {}
            for r in REGIONS:
                va,vb = column(a,r+'_voxels')>0,column(b,r+'_voxels')>0
                target = column(a,r+'_target')>0
                keep = target & va & vb
                sub = who(keep)
                entry = dict(n=len(sub),lost=who(vb&~va),new=who(va&~vb),negative_switch=who(~target&(va!=vb)))
                for m in ('dice','hd95_mm'):
                    f = r+'_'+m
                    if sub:
                        entry[m] = effect(delta[f][keep],sub,m=='dice')
                        entry[m].update(candidate=float(column(a,f)[keep].mean()),
                                        reference=float(column(b,f)[keep].mean()))
                    # Additive contribution to the full-cohort mean, by empty-mask status.
                    entry[m+'_contribution'] = dict(common=float(delta[f][keep].sum()/len(ids)),
                        switch=float(delta[f][va!=vb].sum()/len(ids)),
                        other=float(delta[f][~keep & (va==vb)].sum()/len(ids)))
                result['common'][r] = entry
        pairwise[a+'-'+b] = result
    return dict(n=len(ids),positive=int(pos.sum()),levels=levels,pairs=pairwise)


def timing_summary(runmap,ids,rounds,arms,pairs,formal):
    def trial(k):
        return [runmap[c]['runs'][i][k] for c in ids for i in rounds]
    levels = {k:dict(peak_gib=max(x['peak'] for x in trial(k))/2**30) for k in arms}
    effects = {}
    if formal:
        times = {}
        for k in arms:
            raw = [x['seconds'] for x in trial(k)]
            x = times[k] = np.asarray(raw).reshape(len(ids),len(rounds)).mean(axis=1)
            levels[k].update(median=float(np.median(x)),p90=float(np.percentile(x,90)),total=float(x.sum()))
        for a,b in pairs:
            x,y = times[a],times[b]
            effects[a+'-'+b] = dict(effect(100*(1-x/y),ids,median=True),
                total_gain=float(100*(1-x.sum()/y.sum())),seconds_saved=effect(y-x,ids,median=True))
    return dict(n=len(ids),levels=levels,pairs=effects)


def screen(all_cases,times,variants,arms,budget,formal):
    result = {}
    for k in arms:
        if k=='O':
            continue
        d = all_cases['pairs'][k+'-O']
        tests = {}
        for r in ('macro',)+REGIONS:
            tests[r+'_dice'] = d[r+'_dice']['mean']>=-.5
            tests[r+'_hd95_mm'] = d[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .5)
        for event in EVENTS:
            tests[event] = len(all_cases['levels'][k][event])<=len(all_cases['levels']['O'][event])
        quality = all(tests.values())
        tests['parameters'] = 100*variants[k]['parameters']<=(100-budget)*variants['O']['parameters']
        tests['peak_gib'] = times['levels'][k]['peak_gib']-times['levels']['O']['peak_gib']<=.25
        result[k] = dict(tests=tests,failed=[f for f in tests if not tests[f]],quality=quality,
                         passed=all(tests.values()) if formal else None)
    return result
