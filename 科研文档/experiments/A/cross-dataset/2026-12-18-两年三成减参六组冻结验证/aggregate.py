"""Compile one entire prespecified cohort into paired tables. No prefix results used."""
import csv
import json
from pathlib import Path
import sys

from study import ARMS,PAIRS,HERE,REG,ROOT,V,COUNTS,order,read,rows,sha,verify
from costs import costs
from effects import FIELDS,EVENTS,REGIONS,compare,screen,timing_summary


def dump(p,value):
    with p.open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def export(p,items):
    with p.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)


def groups(y,db):
    ids = list(db)
    prev = rows(V/str(y)/'paired.csv')
    assert ids==[r['case'] for r in prev]
    assert all(db[x['case']]['O']['ET_target']==int(x['O_ET_target']) for x in prev)
    res = {'all':ids}
    for flag in ['small','low']:
        res[flag]=[x['case'] for x in prev if int(x[flag])]
    res['positive'] = [c for c in ids if db[c]['O']['ET_target']>0]
    assert len(res['positive'])==(50 if y==2020 else 181)
    if y==2021:
        pilot = (set(ids)-set(res['positive']))|set(res['positive'][::12])
        res['without_overlap'] = [x['case'] for x in prev if not int(x['overlap'])]
        res['without_pilot'] = [c for c in ids if c not in pilot]
        assert len(res['without_overlap'])==180 and len(res['without_pilot'])==165
    return res


def read_cohort(root,m,sequence=order):
    arms = m['methods']
    db,runs,records,checked = {},{},{},{}
    events,timings,parts,replay,changes,surfaces = [],[],[],[],[],[]
    ids = m['cases']
    formal = m['mode']=='formal'
    for i,c in enumerate(ids):
        runp,sp,cp = [root/k/(c+'.json') for k in ['runs','scores','checked']]
        run,score,check = map(read,(runp,sp,cp))
        assert run['case']==score['case']==check['case']==c
        assert check['score_sha256']==sha(sp) and check['run_sha256']==sha(runp)
        assert check['max_error']<1e-7 and score['max_hd95_error']<1e-7
        if not i:
            sources = score['sources']
            for path,val in sources.items():
                assert sha(Path(path))==val,path
        assert score['sources']==sources
        for k in arms:
            assert score['masks_sha256'][k]==sha(root/k/(c+'.nii.gz'))
        initial = sequence(i)
        again = c in m['repeated']
        assert run['orders']==([initial,initial[::-1]] if again else [initial])
        assert len(run['runs'])==len(run['orders'])
        assert set(run['repeat_diff'])==(set(arms) if again else set())
        for j,(seq,trial) in enumerate(zip(run['orders'],run['runs']),1):
            assert list(trial)==seq
            for pos,k in enumerate(seq,1):
                assert trial[k]['reserved']>=trial[k]['peak']>0
                assert ('seconds' in trial[k])==formal
                if formal:
                    assert trial[k]['seconds']>0
                timings.append(dict(case=c,round=j,method=k,position=pos,**trial[k],
                                    repeat_diff=run['repeat_diff'][k] if j==2 else ''))
        for k,r in check['prior'].items():
            replay.append(dict(case=c,method=k,**r))
        db[c],runs[c],records[c],checked[c] = score['scores'],run,score,check
        events.extend(check['regions'])
        parts.extend(check['components'])
        changes.append(dict(case=c,**{pair+'_'+f:v for pair,d in score['changes'].items() for f,v in d.items()}))
        surfaces.append(dict(case=c,max_error=check['max_error'],**score['surfaces']))
    assert len(events)==len(ids)*3*len(arms)
    assert len(timings)==(len(ids)+len(m['repeated']))*len(arms)
    table = {'timing' if formal else 'memory':timings,'regions':events,'components':parts,
             'replay':replay,'changes':changes,'surfaces':surfaces}
    return db,runs,table,sources


def risk_tables(events,arms=ARMS):
    result = []
    for k in arms:
        for r in REGIONS:
            values = [e for e in events if e['method']==k and e['region']==r]
            neg = [e for e in values if not e['target']]
            result.append(dict(method=k,region=r,n=len(values),negative=len(neg),
                positive_empty=sum(e['positive_empty'] for e in values),
                positive_zero_nonempty=sum(e['positive_zero_nonempty'] for e in values),
                negative_fp_count=sum(e['pred']>0 for e in neg),negative_fp_voxels=sum(e['pred'] for e in neg),
                remote_cases=sum(e['remote']>0 for e in values),remote_components=sum(e['remote'] for e in values),
                remote_voxels=sum(e['remote_voxels'] for e in values),
                disjoint_components=sum(e['disjoint'] for e in values)))
    return result


def case_tables(db,sets,arms=ARMS,pairs=PAIRS):
    t = {}
    t['paired'] = [dict(case=c,small=int(c in sets['small']),low=int(c in sets['low']),
        overlap=int(c not in sets['without_overlap']) if 'without_overlap' in sets else '',
        pilot=int(c not in sets['without_pilot']) if 'without_pilot' in sets else '',
        **{k+'_'+f:v for k in arms for f,v in d[k].items()}) for c,d in db.items()]
    t['deltas'] = [dict(case=c,candidate=a,reference=b,
        **{f:d[a][f]-d[b][f] for f in FIELDS},
        et_recall_pp=100*(d[a]['ET_tp']-d[b]['ET_tp'])/d[a]['ET_target'] if d[a]['ET_target'] else '',
        et_voxels=d[a]['ET_voxels']-d[b]['ET_voxels']) for c,d in db.items() for a,b in pairs]
    return t


def effect_tables(quality,cost,pairs=PAIRS,family=6):
    result = []
    for subset,group in quality.items():
        for a,b in pairs:
            key = a+'-'+b
            for field in FIELDS+['recall']:
                if field not in group['pairs'][key]:
                    continue
                stat = group['pairs'][key][field]
                adj = stat.get('ci_family'+str(family),['',''])
                result.append(dict(group=subset,candidate=a,reference=b,
                    param_delta=cost[a]['parameters']-cost[b]['parameters'],metric=field,n=stat['n'],
                    candidate_mean=group['levels'][a][field],reference_mean=group['levels'][b][field],
                    delta=stat['mean'],lo95=stat['ci95'][0],hi95=stat['ci95'][1],
                    **{'lo_family'+str(family):adj[0],'hi_family'+str(family):adj[1]},median=stat['median'],
                    better=stat['better'],tied=stat['tied'],worse=stat['worse'],
                    worst_case=stat['worst_case'],worst=stat['worst']))
    return result


def main(root,out,design=None):
    m = read(root/'protocol.json')
    y = m['year']
    prior = verify(y)
    arms,pairs,budget,sequence,family,registration = ARMS,PAIRS,30,order,6,REG
    if design is not None:
        arms,pairs,sequence,family,registration = design.METHODS,design.PAIRS,design.order,8,design.REG
        budget = m['budget']
        _,plans = design.locked(y,budget)
        assert all(plans[k]==m['variants'][k]['plan'] for k in arms)
    done = read(root/'complete.json')
    formal = m['mode']=='formal'
    assert m['mode'] in ['formal','quality'] and m['methods']==arms
    assert m['registration']==registration and m['manifest']==prior['manifest']
    assert m['cases']==prior['cases'] and m['repeated']==(prior['repeated'] if formal else [])
    assert done['protocol_sha256']==sha(root/'protocol.json') and done['cases']==len(m['cases'])
    assert done['timings']==((63 if y==2020 else 204)*len(arms) if formal else 0) and done['final_hashes_verified']
    if design is None:
        assert [m['variants'][k]['parameters'] for k in arms]==COUNTS[y]
    for path,val in m['files'].items():
        assert sha(Path(path))==val,path
    db,runs,tables,sources = read_cohort(root,m,sequence)
    sets = groups(y,db)
    tables.update(case_tables(db,sets,arms,pairs))
    tables['risks'] = risk_tables(tables['regions'],arms)
    cost,tables['layers'],tables['blocks'] = costs(m)
    quality = {flag:compare(db,ids,arms,pairs,full=flag=='all',family=family if flag=='all' else False)
               for flag,ids in sets.items()}
    tables['effects'] = effect_tables(quality,cost,pairs,family)
    time = dict(first=timing_summary(runs,m['cases'],[0],arms,pairs,formal))
    if formal:
        for k,rr in [('repeat_first',[0]),('repeat_reverse',[1]),('repeat_mean',[0,1])]:
            time[k] = timing_summary(runs,m['repeated'],rr,arms,pairs,True)
    gates = screen(quality['all'],time['first'],m['variants'],arms,budget,formal)
    levels = []
    for k in arms:
        q = quality['all']['levels'][k]
        timing = time['first']['levels'][k]
        d = quality['all']['pairs'].get(k+'-O',{})
        levels.append(dict(year=y,method=k,n=len(db),**cost[k],**{f:q[f] for f in FIELDS},
            **{f:len(q[f]) for f in EVENTS},fp_voxels=q['fp_voxels'],
            small_recall=quality['small']['levels'][k]['recall'],
            low_TC=quality['low']['levels'][k]['TC_dice'],drops=len(d.get('drops',[])),
            **timing,saving_pct=time['first']['pairs'].get(k+'-O',{}).get('median'),
            passed=gates.get(k,{}).get('passed'),failed='|'.join(gates.get(k,{}).get('failed',[]))))
    tables['levels'] = levels
    out.mkdir(parents=True,exist_ok=False)
    for name,items in tables.items():
        export(out/(name+'.csv'),items)
    for name in ['protocol','warmup','complete']:
        (out/(name+'.json')).write_bytes((root/(name+'.json')).read_bytes())
    dump(out/'groups.json',sets)
    dump(out/'summary.json',dict(year=y,budget=budget,root=str(root),mode=m['mode'],quality=quality,
        cost=cost,timing=time,gates=gates,sources=sources,analysis={str(p.relative_to(ROOT)):sha(p)
        for p in [HERE/(f+'.py') for f in ['study','effects','costs','aggregate']]}))
    for k in arms[1:]:
        d = quality['all']['pairs'][k+'-O']
        print(y,k,round(d['macro_dice']['mean'],5),round(d['macro_hd95_mm']['mean'],5),gates[k]['failed'])
    print('Wrote',out,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
