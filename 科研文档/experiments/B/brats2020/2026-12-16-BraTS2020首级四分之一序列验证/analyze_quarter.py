"""Paired analysis of time, prediction changes and quality on the same 55 cases."""
from pathlib import Path
import csv
import sys

import numpy as np
from score_quarter import HERE, PREV, ARMS, PAIRS, REGIONS, data, metrics, digest, read
from summarize_residual import export, describe, interval, FIELDS


def median_effect(x):
    return dict(median=float(np.median(x)),ci95=interval(x,np.median),
                positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))


def contrast(values):
    """Paired interaction. Values can be per-patient scores or vectors of counts."""
    return (values['P4']-values['D4']) - (values['P2']-values['D2'])


def fidelity(changes, ids):
    def col(k, f='changed'):
        return np.array([changes[c][k+'-G'][f] for c in ids])
    counts, relative, levels = {}, {}, {}
    for n in ('2','4'):
        p,d = col('P'+n), col('D'+n)
        counts[n] = d-p
        valid = d>0
        relative[n] = dict(n=int(valid.sum()),median_reduction_pct=(
            float(np.median(100*(1-p[valid]/d[valid]))) if valid.any() else None))
    for k in ARMS[1:]:
        changed = col(k)
        corrected, damaged, wrong = (col(k,z) for z in ('corrected','damaged','both_wrong'))
        assert np.array_equal(changed, corrected+damaged+wrong)
        levels[k] = dict(changed_median=float(np.median(changed)),changed_total=int(changed.sum()),
                         corrected_total=int(corrected.sum()),damaged_total=int(damaged.sum()),
                         wrong_to_wrong_total=int(wrong.sum()),net_corrected=median_effect(corrected-damaged))
    return dict(levels=levels,relative=relative,half=median_effect(counts['2']),
                quarter=median_effect(counts['4']),interaction=median_effect(counts['4']-counts['2']))


def group(db, changes, ids, full=False):
    def col(k,f):
        return np.array([db[c][k][f] for c in ids])
    target = col('G','target')
    positive = target>0
    levels, comparisons = {}, {}
    for k in ARMS:
        assert np.array_equal(target,col(k,'ET_target'))
        n,tp = col(k,'ET_voxels'),col(k,'ET_tp')
        levels[k] = {f:float(col(k,f).mean()) for f in FIELDS}
        levels[k].update(empty=int((positive & (n==0)).sum()),
                         nonempty_zero=int((positive & (n>0) & (tp==0)).sum()),
                         fp_cases=int(((~positive) & (n>0)).sum()),fp_voxels=int(n[~positive].sum()),
                         recall=float(100*np.mean(tp[positive]/target[positive])) if positive.any() else None)
    fields = FIELDS if full else ('macro_dice','macro_hd95_mm')
    for a,b in PAIRS:
        change = {f:col(a,f)-col(b,f) for f in fields}
        res = {f:describe(x,ids,f.endswith('_dice')) for f,x in change.items()}
        res['drops'] = [c for c,d in zip(ids,change['macro_dice']) if d < -1]
        res['gains'] = [c for c,d in zip(ids,change['macro_dice']) if d > 1]
        if full:
            res['common'] = {}
            for r in REGIONS:
                va,vb = col(a,r+'_voxels'),col(b,r+'_voxels')
                keep = (col(a,r+'_target')>0) & (va>0) & (vb>0)
                sub = [c for c,v in zip(ids,keep) if v]
                item = dict(n=len(sub),empty_changes=[c for c,v in zip(ids,(va>0)!=(vb>0)) if v])
                for m in ('dice','hd95_mm'):
                    if sub:
                        item[m] = describe(change[r+'_'+m][keep],sub,m=='dice')
                res['common'][r] = item
        comparisons[a+'-'+b] = res
    interaction = {}
    for f in fields:
        x = contrast({k:col(k,f) for k in ARMS[1:]})
        interaction[f] = describe(x,ids,f.endswith('_dice'))
    return dict(n=len(ids),positive=int(positive.sum()),levels=levels,pairs=comparisons,
                interaction=interaction,fidelity=fidelity(changes,ids))


def time_summary(meta,root):
    records, rows, snapshots, replay = {}, [], set(), {}
    for i,c in enumerate(meta['cases']):
        rec = records[c] = read(root/'runs'/(c+'.json'))
        n = i%len(ARMS)
        order = ARMS[n:] + ARMS[:n]
        assert rec['case']==c and rec['orders']==([order,order[::-1]] if c in meta['repeated'] else [order])
        assert len(rec['runs'])==len(rec['orders'])
        assert set(rec['replay'])=={'G','D2','P2'}
        replay.update({c+'_'+k:v for k,v in rec['replay'].items()})
        snapshots.update([rec['before'],rec['after']])
        for j,(trial,order) in enumerate(zip(rec['runs'],rec['orders']),1):
            assert list(trial)==order
            for pos,k in enumerate(order,1):
                assert trial[k]['seconds']>0
                rows.append(dict(case=c,round=j,method=k,position=pos,**trial[k]))
    assert len(rows)==315 and len(replay)==165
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
            effects[a+'-'+b] = dict(median_effect(100*(1-x/y)),total_gain=float(100*(1-x.sum()/y.sum())))
        return dict(n=len(cases),levels=levels,pairs=effects)
    repeated = meta['repeated']
    return dict(first=trial(meta['cases'],[0]),repeat_first=trial(repeated,[0]),
                repeat_reverse=trial(repeated,[1]),repeated_mean=trial(repeated,[0,1]),
                snapshots=sorted(snapshots),replayed=len(replay),replay_diff={k:v for k,v in replay.items() if v})


def assess(result):
    q,t = result['all'],result['time']['first']
    def check(ref,threshold):
        key = 'P4-'+ref
        p,b = t['levels']['P4'],t['levels'][ref]
        d = q['pairs'][key]
        gates = dict(speed=t['pairs'][key]['median']>=threshold,total=p['total']<b['total'],
                     p90=p['p90']<=b['p90'],peak=p['peak_gib']<=b['peak_gib']+.25)
        for r in ('macro',)+REGIONS:
            gates[r+'_dice'] = d[r+'_dice']['mean']>=-.5
            gates[r+'_hd95'] = d[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .50)
        for f in ('empty','nonempty_zero','fp_cases'):
            gates[f] = q['levels']['P4'][f]<=q['levels'][ref][f]
        return gates
    d = q['pairs']['P4-D4']
    return dict(P4_G=check('G',10), P4_P2=check('P2',5),
                strict_hd95=q['pairs']['P4-G']['macro_hd95_mm']['mean']<=0,
                P4_D4=dict(dice_ci=d['macro_dice']['ci95'][0]>0, hd95=d['macro_hd95_mm']['mean']<=0,
                    remaining_dice=result['remaining']['pairs']['P4-D4']['macro_dice']['mean']>0),
                larger_accuracy_effect=dict(dice_ci=q['interaction']['macro_dice']['ci95'][0]>0,
                    hd95=q['interaction']['macro_hd95_mm']['mean']<=0),
                fewer_changes=q['fidelity']['quarter']['ci95'][0]>0,
                larger_absolute_reduction=q['fidelity']['interaction']['ci95'][0]>0,
                note='Inspect influential cases and empty-mask changes separately.')


def main(root):
    meta = read(root/'protocol.json')
    old = read(PREV/'protocol.json')
    ids = meta['cases']
    assert meta['methods']==ARMS and ids==meta['val']==meta['timed']==old['cases']
    assert meta['registration']==digest(HERE/'registration.txt')
    assert meta['repeated']==ids[::7] and len(ids)==len(set(ids))==55
    for k in ('pilot','A','grid','manifest'):
        assert meta[k]==old[k]
    with (PREV/'paired.csv').open() as f:
        prev = {r['case']:r for r in csv.DictReader(f)}
    assert list(prev)==ids
    results,changes,sd,sha = {},{},{},{}
    for c in ids:
        rec = read(root/'scores'/(c+'.json'))
        if not sha:
            sha = rec['sources']
        assert sha==rec['sources'] and c==rec['case']
        results[c],changes[c] = rec['scores'],rec['changes']
        assert int(prev[c]['G_target'])==results[c]['G']['target']
        for k in ARMS:
            assert digest(root/k/(c+'.nii.gz'))==rec['masks_sha256'][k]
        sd[c] = dict(case=c,max_error=rec['max_hd95_error'],**rec['surfaces'])
    for p in [HERE/'score_quarter.py',PREV/'score_residual.py',PREV/'check_surfaces.py',
              Path(metrics.__file__),Path(data.__file__),root/'protocol.json']:
        assert sha[p.name]==digest(p)
    groups = {key:[c for c in ids if int(prev[c][key])] for key in ('pilot','low','small')}
    groups['remaining'] = [c for c in ids if c not in groups['pilot']]
    groups['positive'] = [c for c in ids if results[c]['G']['target']>0]
    assert list(map(len,groups.values()))==[16,11,25,39,50]
    export(root/'paired.csv',[dict(case=c,small=int(prev[c]['small']),low=int(prev[c]['low']),
        pilot=int(prev[c]['pilot']),**{k+'_'+f:v for k in ARMS for f,v in results[c][k].items()}) for c in ids])
    export(root/'changes.csv',[dict(case=c,**{k+'_'+f:v for k,obj in changes[c].items()
                                             for f,v in obj.items()}) for c in ids])
    export(root/'surfaces.csv',list(sd.values()))
    report = dict(all=group(results,changes,ids,True),time=time_summary(meta,root))
    for label,cases in groups.items():
        report[label] = group(results,changes,cases)
    report['criteria'] = assess(report)
    report['sources'] = dict(sha,script=digest(Path(__file__)),group_input=digest(PREV/'paired.csv'),
                             helpers=digest(PREV/'summarize_residual.py'))
    data.write_json(root/'summary.json',report)
    print(report['criteria'],report['time']['replay_diff'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
