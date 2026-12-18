"""Rebuild the joint decision from paired rows and first-pass measurements only."""
from pathlib import Path
import sys

import numpy as np

from spec_d import B,C,D,read,rows,sha
from aggregate import dump,export


def match(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=0,atol=1.e-9)


def interval(values,size=1,median=False):
    boot = np.random.default_rng(42).choice(values,(10000,len(values)))
    stats = (np.median if median else np.mean)(boot,axis=1)
    return np.quantile(stats,[.025/size,1-.025/size])


def verify_scene(path,year,budget,formal):
    meta = read(path/'protocol.json')
    log = read(path/'audit.json')
    assert sha(path/'summary.json')==log['summary']
    assert meta['year']==year and meta.get('budget',30)==budget and meta['split']=='val'
    assert meta['mode']==('formal' if formal else 'quality')
    data = rows(path/'paired.csv')
    ids = [r['case'] for r in data]
    arms = ['O','V-Auto','W','P-L1']+(['V-Fixed'] if budget==30 else [])
    n = len(data)
    assert ids==meta['cases'] and n==(55 if year==2020 else 187)
    timings = rows(path/('timing.csv' if formal else 'memory.csv'))
    assert len(timings)==log['records'] and log['timings']==len(timings)*int(formal)
    cols = {}
    def values(f):
        return np.array([float(z[f]) for z in data])
    small = values('small').astype(bool)
    low = values('low').astype(bool)
    assert small.sum()==(25 if year==2020 else 90)
    assert low.sum()==(11 if year==2020 else 37)
    truth = values('O_ET_target')
    assert np.all(truth[small]>0)
    for k in arms:
        trial = [r for r in timings if r['method']==k and int(r['round'])==1]
        assert [r['case'] for r in trial]==ids
        col = {}
        for r in ['WT','TC','ET']:
            match(values(k+'_'+r+'_target'),values('O_'+r+'_target'))
            z = values(k+'_'+r+'_target')+values(k+'_'+r+'_voxels')
            col[r+'_dice'] = np.divide(200*values(k+'_'+r+'_tp'),z,out=np.full(n,100.),where=z>0)
            match(col[r+'_dice'],values(k+'_'+r+'_dice'))
            col[r+'_hd95_mm'] = values(k+'_'+r+'_hd95_mm')
        for f in ['dice','hd95_mm']:
            col['macro_'+f] = np.mean([col[r+'_'+f] for r in ['WT','TC','ET']],axis=0)
            match(col['macro_'+f],values(k+'_macro_'+f))
        hit,pred = values(k+'_ET_tp'),values(k+'_ET_voxels')
        col['small_recall'] = 100*hit[small]/truth[small]
        col['low_TC'] = col['TC_dice'][low]
        col['fp_voxels'] = pred[truth==0].sum()
        col['events'] = {'empty':(truth>0)&(pred==0),
            'nonempty_zero':(truth>0)&(pred>0)&(hit==0),'fp_cases':(truth==0)&(pred>0)}
        col['peak_gib'] = max(int(t['peak']) for t in trial)/2**30
        col['parameters'] = int(meta['variants'][k]['parameters'])
        if formal:
            col['time'] = np.array([float(t['seconds']) for t in trial])
            assert np.all(col['time']>0)
        cols[k] = col
    assert cols['O']['parameters']==67416196
    replay = [r for r in rows(path/'replay.csv') if r['method']=='O']
    assert [r['case'] for r in replay]==ids
    count = dict(year=year,budget=budget,mode=meta['mode'],run=meta['run'],gpu=meta['gpu'],n=n,
                 masks=log['masks'],regions=log['regions'],components=log['components'],
                 peak_hd95_error=log['max_hd95_error'],times=log['timings'],
                 duration_s=log['monitor']['duration_s'],retested_changed=log['repeat_different_masks'],
                 o_replay_source='historical' if budget==30 else 'within_year_b30',
                 o_differing_masks=sum(int(r['different_voxels'])!=0 for r in replay),
                 o_differing_voxels=sum(int(r['different_voxels']) for r in replay))
    return ids,cols,count


def check_level(rec,cols,k,budget,formal):
    current,prior = cols[k],cols['O']
    assert int(rec['parameters'])==current['parameters']
    match(100*(1-current['parameters']/prior['parameters']),rec['reduction_pct'])
    match(current['peak_gib'],rec['peak_gib'])
    match(current['fp_voxels'],rec['fp_voxels'])
    failed = []
    for key in ('macro','WT','TC','ET'):
        for suffix in ('dice','hd95_mm'):
            name = key+'_'+suffix
            mean = current[name].mean()
            match(mean,rec[name])
            delta = mean-prior[name].mean()
            if (delta<-.5 if suffix=='dice' else delta>(.25 if key=='macro' else .50)):
                failed.append(name)
    for name,events in current['events'].items():
        assert int(rec[name])==events.sum()
        if events.sum()>prior['events'][name].sum():
            failed.append(name)
    match([current['small_recall'].mean(),current['low_TC'].mean()],[rec['small_recall'],rec['low_TC']])
    if formal:
        t = current['time']
        match([np.median(t),np.quantile(t,.9),sum(t)],[rec['median'],rec['p90'],rec['total']])
    if k=='O':
        assert not failed
        return []
    assert rec['quality_pass']==str(not failed)
    if current['parameters']*100>prior['parameters']*(100-budget):
        failed.append('parameters')
    if current['peak_gib']>prior['peak_gib']+.25:
        failed.append('peak_gib')
    assert set(failed)==set(filter(None,rec['failed'].split('|')))
    assert int(rec['drops'])==sum(current['macro_dice']-prior['macro_dice']< -1.)
    for name in ['macro_dice','macro_hd95_mm','small_recall']:
        d = current[name]-prior[name]
        match(d.mean(),rec[name+'_difference'])
        match(interval(d),[rec[name+'_lo95'],rec[name+'_hi95']])
    assert rec['passed']==(str(not failed) if formal else '')
    if formal:
        saving = 100*(1-current['time']/prior['time'])
        match(np.median(saving),rec['saving_pct'])
        match(interval(saving,median=True),[rec['saving_lo95'],rec['saving_hi95']])
    else:
        assert not rec['saving_pct']
    return failed


def audit(formal):
    out = D if formal else D/'quality'
    results = rows(out/'frontier.csv')+rows(out/'reference.csv')
    refs = rows(out/'auto_comparisons.csv')
    obs = read(out/'observations.json')
    def idx(r):
        return int(r['year']),int(r['budget']),r['method']
    levels = {idx(r):r for r in results}
    assert len(levels)==len(results)==26 and len(refs)==12 and obs['formal']==formal
    first,failures,scenes = {},set(),[]
    evidence = {}
    for year in [2020,2021]:
        primary,seen = None,{}
        for b in [30,40,50]:
            folder = (C if b==30 else D)/(('' if formal else 'quality-')+str(year)+('' if b==30 else '-b'+str(b)))
            ids,columns,count = verify_scene(folder,year,b,formal)
            assert primary is None or primary==ids
            primary = ids
            scenes.append(count)
            for key,h in obs['inputs'][f'{year}-{b}'].items():
                assert sha(folder/key)==h
            for k,col in columns.items():
                rec = levels[year,b,k]
                assert rec['run']==count['run'] and rec['gpu']==count['gpu']
                failed = check_level(rec,columns,k,b,formal)
                if failed and k not in seen:
                    seen[k] = b
                    for f in failed:
                        failures.add((year,b,k,f))
                if k in ['W','P-L1']:
                    r, = [t for t in refs if int(t['year'])==year and int(t['budget'])==b and t['reference']==k]
                    family = 6 if b==30 else 8
                    auto = columns['V-Auto']
                    diff = auto['macro_dice']-col['macro_dice']
                    lo,hi = interval(diff,family)
                    match([lo,hi,diff.mean()],[r['lo_adjusted'],r['hi_adjusted'],r['macro_dice']])
                    match(interval(diff),[r['lo95'],r['hi95']])
                    match((auto['macro_hd95_mm']-col['macro_hd95_mm']).mean(),r['macro_hd95_mm'])
                    match((auto['small_recall']-col['small_recall']).mean(),r['small_recall_pp'])
                    assert auto['parameters']-col['parameters']==int(r['delta_parameters'])
                    assert r['auto_pass']==levels[year,b,'V-Auto']['passed']
                    evidence.setdefault(str(b)+'-'+k,[]).append(bool(lo>0 and r['auto_pass']=='True'))
        first[str(year)] = {k:seen.get(k) for k in ['V-Auto','W','P-L1']}
    assert first==obs['first_failed_budget']
    assert all(len(x)==2 for x in evidence.values())
    assert obs['supported_macro_comparisons']=={k:(all(v) if formal else None) for k,v in evidence.items()}
    checkfails = rows(out/'first_failures.csv') if (out/'first_failures.csv').exists() else []
    assert failures=={(int(t['year']),int(t['first_failed_budget']),t['method'],t['criterion']) for t in checkfails}
    rank_rows = rows(out/'ranks.csv')
    assert len({(r['year'],r['budget'],r['layer']) for r in rank_rows})==len(rank_rows)==64
    for r in rank_rows:
        plan = read(B/r['year']/'allocation.json')['budgets'][r['budget']]
        assert str(plan['ranks'][r['layer']] or 'intact')==r['rank_auto_and_w']
        assert plan['by_layer'][r['layer']]==int(r['saved'])
        match(100*int(r['saved'])/plan['saved'],r['share_pct'])
    totals = {k:sum(r[k] for r in scenes) for k in ['masks','regions','components','times','duration_s','retested_changed']}
    assert totals['masks']==3388 and totals['regions']==10164 and totals['times']==(3738 if formal else 0)
    export(out/'scenes.csv',scenes)
    inputs = {f.name:sha(f) for f in [out/n for n in ['frontier.csv','reference.csv','auto_comparisons.csv',
                'ranks.csv','first_failures.csv','observations.json','scenes.csv']] if f.is_file()}
    dump(out/'curve_audit.json',dict(formal=formal,first_verified=first,confirmed_family_comparisons=len(refs),
        totals=totals,inputs=inputs,code=sha(Path(__file__))))
    print(first,totals)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ['formal','quality']
    audit(sys.argv[1]=='formal')
