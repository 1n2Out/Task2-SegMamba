"""Pre-registered comparisons for fixed weights. Percent Dice, mm HD95, seconds."""
import csv
from pathlib import Path
import sys

import numpy as np

from design import ARMS, PAIRS, PRIOR, ORIG20, HERE, order
from score_projection import PREV, REGIONS, data, metrics, digest, read
from summarize_residual import export, describe, interval, FIELDS


def median_effect(x):
    return dict(median=float(np.median(x)), ci95=interval(x,np.median),
                positive=int((x>0).sum()), zero=int((x==0).sum()), negative=int((x<0).sum()))


def group(db, ids, full=False):
    def col(k,f):
        return np.array([db[c][k][f] for c in ids])
    def who(keep):
        return [c for c,v in zip(ids,keep) if v]
    target = col('O','target')
    positive = target>0
    levels, comparisons = {}, {}
    for k in ARMS:
        assert np.array_equal(target,col(k,'ET_target'))
        n,tp = col(k,'ET_voxels'),col(k,'ET_tp')
        levels[k] = {f:float(col(k,f).mean()) for f in FIELDS}
        levels[k].update(empty=who(positive & (n==0)), nonempty_zero=who(positive & (n>0) & (tp==0)),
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
                item = dict(n=len(sub), lost=who((vb>0)&(va==0)), new=who((vb==0)&(va>0)))
                for m in ('dice','hd95_mm'):
                    if sub:
                        item[m] = describe(change[r+'_'+m][keep],sub,m=='dice')
                res['common'][r] = item
        comparisons[a+'-'+b] = res
    return dict(n=len(ids),positive=int(positive.sum()),levels=levels,pairs=comparisons)


def time_summary(meta,root):
    records,rows,snapshots = {},[],set()
    replay, repeat = {},{}
    for i,c in enumerate(meta['cases']):
        rec = records[c] = read(root/'runs'/(c+'.json'))
        first = order(i)
        again = c in meta['repeated']
        assert rec['case']==c and rec['orders']==([first,first[::-1]] if again else [first])
        assert len(rec['runs'])==len(rec['orders'])
        assert set(rec['replay'])==set()
        assert set(rec['repeat_diff'])==(set(ARMS) if again else set())
        replay.update({c+'_'+k:v for k,v in rec['replay'].items()})
        repeat.update({c+'_'+k:v for k,v in rec['repeat_diff'].items()})
        snapshots.update([rec['before'],rec['after']])
        for j,(trial,seq) in enumerate(zip(rec['runs'],rec['orders']),1):
            assert list(trial)==seq
            for pos,k in enumerate(seq,1):
                assert trial[k]['seconds']>0 and trial[k]['peak']>0
                rows.append(dict(case=c,round=j,method=k,position=pos,**trial[k]))
    assert len(rows)==4*(len(meta['cases'])+len(meta['repeated'])) and len(replay)==0 and len(repeat)==4*len(meta['repeated'])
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
        effects,gains = {},{}
        for a,b in PAIRS:
            x,y = values[a],values[b]
            key = a+'-'+b
            gains[key] = 100*(1-x/y)
            effects[key] = dict(median_effect(gains[key]),total_gain=float(100*(1-x.sum()/y.sum())),
                                seconds_saved=median_effect(y-x))
        return dict(n=len(cases),levels=levels,pairs=effects)
    repeated = meta['repeated']
    return dict(first=trial(meta['cases'],[0]),repeat_first=trial(repeated,[0]),
                repeat_reverse=trial(repeated,[1]),repeated_mean=trial(repeated,[0,1]),
                snapshots=sorted(snapshots),replayed=len(replay),replay_diff={k:v for k,v in replay.items() if v},
                repeated=len(repeat),repeat_diff={k:v for k,v in repeat.items() if v})


def check(q,t,a,b,speed):
    key = a+'-'+b
    x,y = t['levels'][a],t['levels'][b]
    d = q['pairs'][key]
    gates = dict(peak=x['peak_gib']<=y['peak_gib']+.25)
    if speed is not None:
        gates.update(speed=t['pairs'][key]['median']>=speed, total=x['total']<y['total'],
                     p90=x['p90']<=y['p90'])
    for r in ('macro',)+REGIONS:
        gates[r+'_dice'] = d[r+'_dice']['mean']>=-.5
        gates[r+'_hd95'] = d[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .50)
    for f in ('empty','nonempty_zero','fp_cases'):
        gates[f] = len(q['levels'][a][f])<=len(q['levels'][b][f])
    return gates


def main(root):
    assert not (root/'summary.json').exists()
    meta=read(root/'protocol.json')
    ids=meta['cases']
    year=meta['year']
    source=ORIG20 if year==2020 else PRIOR
    assert meta['methods']==ARMS and len(ids)==(55 if year==2020 else 187)
    assert meta['registration']==digest(HERE/'registration.txt')
    assert meta['repeated']==ids[::7 if year==2020 else 11] and read(root/'complete.json')['timings']==(252 if year==2020 else 816)
    with (source/'paired.csv').open() as f:
        prev = {r['case']:r for r in csv.DictReader(f) if r['case'] in ids}
    assert list(prev)==ids
    results,changes,sd,sha = {},{},{},{}
    for c in ids:
        rec = read(root/'scores'/(c+'.json'))
        if not sha:
            sha = rec['sources']
        assert sha==rec['sources'] and c==rec['case']
        results[c],changes[c] = rec['scores'],rec['changes']
        assert int(prev[c]['G_target' if year==2021 else 'O_target'])==results[c]['O']['target']
        for k in ARMS:
            assert digest(root/k/(c+'.nii.gz'))==rec['masks_sha256'][k]
        sd[c] = dict(case=c,max_error=rec['max_hd95_error'],**rec['surfaces'])
    for p in [HERE/'score_projection.py',HERE/'design.py',PREV/'score_residual.py',PREV/'check_surfaces.py',
              Path(metrics.__file__),Path(data.__file__),root/'protocol.json']:
        assert sha[p.name]==digest(p)
    groups={k:[c for c in ids if int(prev[c][k])] for k in ('small','low')}
    groups['positive']=[c for c in ids if results[c]['O']['target']]
    if year==2021:
        cfg=read(PRIOR/'groups.json')
        groups['without_overlap']=cfg['without_overlap']
        pilot=set(cfg['val'])-set(cfg['positive'])|set(cfg['positive'][::12])
        groups['without_pilot']=[c for c in ids if c not in pilot]
        assert len(groups['without_pilot'])==165
    export(root/'paired.csv',[dict(case=c,small=int(prev[c]['small']),low=int(prev[c]['low']),
        overlap=int(prev[c]['overlap']) if year==2021 else '',**{k+'_'+f:v for k in ARMS for f,v in results[c][k].items()}) for c in ids])
    export(root/'changes.csv',[dict(case=c,**{k+'_'+f:v for k,obj in changes[c].items()
                                             for f,v in obj.items()}) for c in ids])
    export(root/'surfaces.csv',list(sd.values()))
    deltas = []
    for i,c in enumerate(ids):
        t = read(root/'runs'/(c+'.json'))['runs'][0]
        row = dict(case=c)
        for a,b in PAIRS:
            key = a+'-'+b+'_'
            for f in FIELDS:
                row[key+f] = results[c][a][f]-results[c][b][f]
            row[key+'seconds_saved'] = t[b]['seconds']-t[a]['seconds']
            row[key+'percent_saved'] = 100*(1-t[a]['seconds']/t[b]['seconds'])
        deltas.append(row)
    export(root/'deltas.csv',deltas)
    report = dict(all=group(results,ids,True),time=time_summary(meta,root))
    for label,cases in groups.items():
        report[label] = group(results,cases)
    q,t=report['all'],report['time']['first']
    criteria=report['criteria']={}
    for a,b in PAIRS[:5]:
        key=a+'-'+b
        gates=check(q,t,a,b,None if a=='V' else (20 if b=='O' else 10))
        if b=='O':
            gates['parameters']=meta['variants'][a]['parameters']*10<=7*meta['variants']['O']['parameters']
        criteria[key]=dict(passed=all(gates.values()),gates=gates)
    drift={a:np.array([changes[c][a+'-V']['changed'] for c in ids]) for a in ('VI','VP4')}
    report['disagreement']={k:median_effect(v) for k,v in drift.items()}
    report['reduction']=median_effect(drift['VI']-drift['VP4'])
    assert digest(root/'selection.json')==meta['lock_sha']
    pick=read(root/'selection.json')['U']['pick']
    report['old_nonincrease']={k:q['pairs'][k]['macro_hd95_mm']['mean']<=0 for k in criteria}
    report['selected']=pick
    report['joint']=pick!='F' and all(criteria[k]['passed'] for k in ('V-O','V'+pick+'-V','V'+pick+'-O'))
    report['script']=digest(Path(__file__))
    data.write_json(root/'summary.json',report)
    print(criteria,report['reduction'])

if __name__=='__main__':
    main(Path(sys.argv[1]))
