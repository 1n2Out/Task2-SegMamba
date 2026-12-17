"""Paired metrics, eligibility checks, and boundary diagnostics. CPU only."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import nibabel as nib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-12-16-BraTS2020固定八窗与补窗诊断'))
from score import data, read, table, score, quality, paired, write_rows, ROOT
from verify import digest, check_masks


def reduce_time(out,ids,arms,repeat):
    records = [read(out/'runs'/f'{c}.json') for c in ids]
    rows = []
    for c,r in zip(ids,records):
        assert r['case']==c
        for j,(order,t) in enumerate(zip(r['orders'],r['runs'])):
            assert set(order)==set(t)
            for i,k in enumerate(order):
                rows.append(dict(case=c,round=j+1,method=k,position=i+1,**t[k]))
    write_rows(out/'timing.csv',rows)
    times = {k:np.array([[t[k]['seconds'] for t in r['runs'] if k in t] for r in records])
             for k in arms}
    summary = {}
    for k,t in times.items():
        assert t.shape==(len(ids),repeat if k not in 'CF' else 1)
        s = t.mean(1)
        reduction = 100*(1-s/times['G'].mean(1))
        draws = np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
        summary[k] = dict(n=len(s),median=np.median(s),p90=np.percentile(s,90),total=s.sum(),
            peak_gib=max(r['peak'] for r in rows if r['method']==k)/2**30,
            paired_vs_G=np.median(reduction),
            ci95=np.percentile(np.median(reduction[draws],axis=1),[2.5,97.5]).tolist(),
            by_round=np.median(100*(1-t/times['G']),axis=0).tolist() if k not in 'CF' else None,
            total_vs_G=100*(1-s.sum()/times['G'].mean(1).sum()),
            vs_first={a:np.median(100*(1-t[:,0]/v[:,0])) for a,v in times.items()})
    return summary


def group_scores(db,ids,arms,subgroups):
    result = quality(db,ids,arms) if len(ids)<55 else quality(
        {c:dict(db[c],G0=subgroups['original'][c]) for c in ids},ids,arms)
    for k,row in result.items():
        for g,reg in [('small','ET'),('low','TC'),('positive','ET')]:
            selected = [c for c in ids if c in subgroups[g]]
            row[g+'_n'] = len(selected)
            for m in ('dice','hd95_mm'):
                row[g+'_'+reg+'_'+m] = np.mean([db[c][k][reg+'_'+m] for c in selected]) if selected else None
    return dict(quality=result,pairs={k:paired(db,ids,[k,'G']) for k in arms if k!='G'})


def groups(meta):
    old = table(ROOT/'2026-12-16-window-pilot/paired.csv')
    assert list(old)==meta['val']
    pos = [c for c in old if int(old[c]['G1_target'])>0]
    return dict(small=sorted(pos,key=lambda c:int(old[c]['G1_target']))[:25],
                low=sorted(old,key=lambda c:float(old[c]['G0_TC_dice']))[:11],
                positive=pos,original={c:dict(TC_dice=float(r['G0_TC_dice'])) for c,r in old.items()})


def screen(t,all_cases,limit):
    q = all_cases['quality']
    screening = {}
    for k,p in all_cases['pairs'].items():
        checks = dict(speed=min(t[k]['by_round'])>=5,total=t[k]['total']<t['G']['total'],
            p90=t[k]['p90']<=t['G']['p90'],memory=t[k]['peak_gib']<=8,
            dice=p['macro_dice']['delta']>=-.5,hd=p['macro_hd95_mm']['delta']<=0,
            severe=len(p['drops'])<=limit)
        checks.update({f:q[k][f]<=q['G'][f] for f in ('fp_cases','empty','nonempty_zero')})
        screening[k] = [f for f,v in checks.items() if not v]
    return screening


def evaluate(out,ids,arms,meta):
    assert set(ids)<=set(meta['val'])
    with ProcessPoolExecutor(8) as pool:
        db = dict(pool.map(score,[(out,c,arms) for c in ids]))
    sub = groups(meta)
    rows = [dict(case=c,small=int(c in sub['small']),low=int(c in sub['low']),
                 **{k+'_'+f:v for k in arms for f,v in db[c][k].items()}) for c in ids]
    write_rows(out/'paired.csv',rows)
    assert check_masks(out,rows,arms)==len(ids)*len(arms)
    return db,sub


def main(out):
    meta = read(out/'protocol.json')
    ids = meta['cases']
    assert meta['val']==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert ids[:8]==meta['timed']==meta['val'][::7]
    for p in (HERE/'registration.txt',HERE/'run.py',ROOT/'2026-12-16-window-pilot/paired.csv'):
        assert digest(p.resolve())=={Path(key).resolve():v for key,v in meta['files'].items()}[p.resolve()]
    runs = [read(out/'runs'/f'{c}.json') for c in ids[:8]]
    for r in runs:
        assert r['orders'][1]==''.join(k for k in r['orders'][0][::-1] if k in 'GED')
        for k in 'CF':
            assert np.array_equal(*[np.asarray(nib.load(out/a/(r['case']+'.nii.gz')).dataobj) for a in (k,'G')])
    report = dict(timing=reduce_time(out,ids[:8],'CFGED',2),replay={r['case']:r['diff_C'] for r in runs},
                  snapshots=sorted({r[t] for r in runs for t in ('before','after')}))
    db,sub = evaluate(out,ids,'GED',meta)
    for label,cases in [('all',ids),('timed',ids[:8]),('extra',ids[8:])]:
        report[label] = group_scores(db,cases,'GED',sub)
    report['failed'] = screen(report['timing'],report['all'],1)
    report['sha'] = {p.name:digest(p) for p in (Path(__file__),out/'protocol.json',out/'paired.csv',
        out/'timing.csv',Path('../common/brats2020/metrics.py'),Path(sys.modules['score'].__file__))}
    data.write_json(out/'summary.json',report)
    print(report['all']['quality'],report['failed'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
