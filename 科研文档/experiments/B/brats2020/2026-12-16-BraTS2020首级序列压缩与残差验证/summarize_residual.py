"""Aggregate paired results once all pre-registered predictions and scores exist."""
import csv
from pathlib import Path
import sys

import numpy as np
from score_residual import ARMS, REGIONS, data, digest, metrics, read

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / '2026-12-16-BraTS2020固定八窗与补窗诊断'
SEQUENCE = HERE.parent / '2026-12-16-BraTS2020跨窗共享冻结验证'
FIELDS = [r+'_'+m for r in ('macro',)+REGIONS for m in ('dice','hd95_mm')]
PAIRS = ('PG', 'PD', 'DG', 'NG', 'IG')


def export(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(x, func=np.mean):
    indices = np.random.default_rng(42).integers(0, len(x), (10000, len(x)))
    return np.percentile(func(x[indices], axis=1), [2.5,97.5]).tolist()


def describe(x, ids, dice):
    signed = x if dice else -x
    result = dict(mean=float(x.mean()), median=float(np.median(x)), ci95=interval(x),
                  better=int((signed>0).sum()), tied=int((signed==0).sum()), worse=int((signed<0).sum()),
                  median_abs=float(np.median(abs(x))), worst=float(x[signed.argmin()]),
                  worst_case=ids[signed.argmin()])
    if len(x) > 1:
        loo = (x.sum()-x)/(len(x)-1)
        i = np.argmax(abs(loo-x.mean()))
        result.update(loo_range=[float(loo.min()),float(loo.max())],
                      influential=ids[i], without_influential=float(loo[i]))
    return result


def summarize(db, ids, common=True):
    def col(arm, name):
        return np.array([db[c][arm][name] for c in ids])
    levels, pairs = {}, {}
    target = col('G', 'target')
    pos = target > 0
    for k in ARMS:
        assert np.array_equal(target, col(k,'ET_target'))
        pred = col(k,'ET_voxels')
        tp = col(k,'ET_tp')
        fp = (~pos) & (pred>0)
        levels[k] = {f:float(col(k,f).mean()) for f in FIELDS}
        levels[k].update(fp_cases=int(fp.sum()), fp_voxels=int(pred[fp].sum()),
                         empty=int((pos & (pred==0)).sum()),
                         nonempty_zero=int((pos & (pred>0) & (tp==0)).sum()),
                         et_recall_positive=float(100*np.mean(tp[pos]/target[pos])) if pos.any() else None)
    for pair in PAIRS:
        a, b = pair
        fields = FIELDS if common else ('macro_dice','macro_hd95_mm')
        change = {f:col(a,f)-col(b,f) for f in fields}
        result = {f:describe(x,ids,f.endswith('dice')) for f,x in change.items()}
        result['drops'] = [c for c,d in zip(ids, change['macro_dice']) if d < -1]
        result['gains'] = [c for c,d in zip(ids, change['macro_dice']) if d > 1]
        if common:
            result['common'] = {}
            for r in REGIONS:
                va, vb = col(a, r+'_voxels'), col(b, r+'_voxels')
                active = (va>0) & (vb>0) & (col(a, r+'_target')>0)
                sub = [c for c,v in zip(ids,active) if v]
                item = dict(n=len(sub), empty_changes=[c for c,v in zip(ids,(va>0)!=(vb>0)) if v])
                if sub:
                    for suffix in ('dice','hd95_mm'):
                        f = r+'_'+suffix
                        item[suffix] = describe(change[f][active], sub, suffix=='dice')
                result['common'][r] = item
        pairs[pair] = result
    return dict(n=len(ids), positive=int(pos.sum()), levels=levels, pairs=pairs)


def timing(records, meta, root):
    rows, replays, snapshots = [], {}, set()
    for i,c in enumerate(meta['cases']):
        rec = records[c]
        order = ARMS[i % 5:] + ARMS[:i % 5]
        assert rec['case']==c and rec['orders']==([order, order[::-1]] if c in meta['repeated'] else [order])
        assert len(rec['runs'])==len(rec['orders'])
        snapshots.update([rec['before'],rec['after']])
        assert set(rec['replay']) == (set('GINP') if c in meta['pilot'] else set())
        replays.update({c+'_'+k:v for k,v in rec['replay'].items()})
        for j,(trial,order) in enumerate(zip(rec['runs'],rec['orders']),1):
            assert list(trial)==list(order)
            for position,k in enumerate(order,1):
                assert trial[k]['seconds']>0
                rows.append(dict(case=c,round=j,method=k,position=position,**trial[k]))
    assert len(rows)==315 and len(replays)==64
    export(root/'timing.csv', rows)

    def stats(ids, rounds):
        def seconds(k):
            return np.array([np.mean([records[c]['runs'][j][k]['seconds'] for j in rounds]) for c in ids])
        base = seconds('G')
        summary = {}
        for k in ARMS:
            t = seconds(k)
            gain = 100*(1-t/base)
            summary[k] = dict(n=len(ids), median=float(np.median(t)), p90=float(np.percentile(t,90)),
                              total=float(t.sum()), median_gain=float(np.median(gain)),
                              ci95=interval(gain,np.median), total_gain=float(100*(1-t.sum()/base.sum())),
                              faster=int((gain>0).sum()),
                              peak_gib=max(records[c]['runs'][j][k]['peak'] for c in ids for j in rounds)/2**30)
        return summary

    repeat = meta['repeated']
    return dict(first=stats(meta['cases'],[0]), repeat_first=stats(repeat,[0]),
                repeat_reverse=stats(repeat,[1]), repeated_mean=stats(repeat,[0,1]),
                snapshots=sorted(snapshots),replayed=len(replays),replay_diff={k:v for k,v in replays.items() if v})


def assess(report):
    t = report['time']['first']
    g, p = t['G'], t['P']
    levels, pairs = report['all']['levels'], report['all']['pairs']
    pg, pd = pairs['PG'], pairs['PD']
    checks = dict(speed=p['median_gain']>=10, total=p['total']<g['total'], p90=p['p90']<=g['p90'],
                  peak=p['peak_gib']<=g['peak_gib']+0.25,
                  macro_dice=pg['macro_dice']['mean']>=-0.5, macro_hd95=pg['macro_hd95_mm']['mean']<=0.25)
    for r in REGIONS:
        checks[r+'_dice'] = pg[r+'_dice']['mean']>=-0.5
        checks[r+'_hd95'] = pg[r+'_hd95_mm']['mean']<=0.5
    for f in ('empty','nonempty_zero','fp_cases'):
        checks[f] = levels['P'][f] <= levels['G'][f]
    effect = dict(dice_ci_positive=pd['macro_dice']['ci95'][0]>0,
                  remaining_positive=report['remaining']['pairs']['PD']['macro_dice']['mean']>0,
                  no_hd_cost=pd['macro_hd95_mm']['mean']<=0)
    return dict(P_vs_G=checks, strict_hd95=pg['macro_hd95_mm']['mean']<=0,
                P_vs_D=effect, note='Inspect single-empty effects and individual losses before any decision.')


def main(root):
    meta = read(root/'protocol.json')
    ids = meta['cases']
    assert meta['methods']==ARMS and ids==meta['val']==meta['timed']
    assert meta['registration']==digest(HERE/'registration.txt')
    assert meta['repeated']==ids[::7] and len(ids)==55 and len(set(ids))==55
    old = read(SEQUENCE/'sequence-protocol.json')
    assert meta['pilot']==old['cases'] and meta['A']==old['A'] and meta['grid']==old['grid']
    with (PILOT/'paired.csv').open() as f:
        past = {r['case']: r for r in csv.DictReader(f)}
    assert list(past)==ids
    records = {c:read(root/'runs'/(c+'.json')) for c in ids}
    db, changes, sources = {}, [], {}
    for c in ids:
        s = read(root/'scores'/(c+'.json'))
        if not sources:
            sources = s['sources']
        assert s['sources']==sources and s['case']==c
        db[c] = s['scores']
        assert int(past[c]['G1_target'])==db[c]['G']['target']
        for k in ARMS:
            assert digest(root/k/(c+'.nii.gz'))==s['masks_sha256'][k]
        changes.append(dict(case=c, **{k+'_'+f:v for k,counts in s['changes'].items() for f,v in counts.items()}))
    for p in [HERE/'score_residual.py',Path(metrics.__file__),Path(data.__file__),root/'protocol.json']:
        assert sources[p.name]==digest(p)
    positive = [c for c in ids if db[c]['G']['target']>0]
    small = sorted(positive,key=lambda c:db[c]['G']['target'])[:25]
    low = sorted(ids,key=lambda c:float(past[c]['G0_TC_dice']))[:11]
    pilot = [c for c in ids if c in meta['pilot']]
    remaining = [c for c in ids if c not in meta['pilot']]
    assert len(pilot)==16 and len(remaining)==39 and len(positive)==50
    export(root/'paired.csv',[dict(case=c, small=int(c in small), low=int(c in low), pilot=int(c in pilot),
          **{k+'_'+f:v for k in ARMS for f,v in db[c][k].items()}) for c in ids])
    export(root/'changes.csv', changes)
    report = dict(all=summarize(db,ids), time=timing(records,meta,root))
    for name, cases in [('pilot',pilot),('remaining',remaining),('small',small),('low',low),('positive',positive)]:
        report[name]=summarize(db,cases,common=False)
    report['criteria']=assess(report)
    report['sources']=dict(sources, summary_script=digest(Path(__file__)), group_input=digest(PILOT/'paired.csv'))
    data.write_json(root/'summary.json',report)
    print(report['criteria'], report['time']['replay_diff'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
