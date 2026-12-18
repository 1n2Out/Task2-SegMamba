"""只读六场正式计时，汇总每场首轮及反序子集的配对节时，校验监测和日志。"""
import gzip
import hashlib
from pathlib import Path

import numpy as np

from spec_d import ROOT,C,D,HEAD,REG,PRIOR_REG,METHODS,read,rows,sha
from frontier import directory
from aggregate import dump,export


def scene(y,b):
    folder=directory(y,b,True)
    meta=read(folder/'protocol.json')
    audit=read(folder/'audit.json')
    doc=read(folder/'summary.json')
    complete=read(folder/'complete.json')
    assert doc['mode']==meta['mode']=='formal' and meta['split']=='val'
    assert audit['summary']==sha(folder/'summary.json')
    assert meta['year']==doc['year']==y and doc['budget']==b and meta['head']==HEAD
    assert meta['registration']==(PRIOR_REG if b==30 else REG)
    assert meta['original']['epoch']==100 and meta['optimizer_steps']==0 and meta['warmup']==1
    assert not meta['tta'] and not meta['postprocessing'] and len(meta['grid'])==18
    assert complete['protocol_sha256']==sha(folder/'protocol.json') and complete['final_hashes_verified']
    assert audit['monitor']['others']==0
    root=Path(doc['root']).resolve()
    assert root==ROOT/f'results/brats{y}/analysis'/meta['run']
    name=meta['run']
    assert sha(root/'complete.json')==sha(folder/'complete.json')
    logs=sorted(root.parent.glob(name+'.score*.log'))
    assert logs
    for f in logs+[root.with_suffix('.infer.log')]:
        assert sha(f)==sha(folder/f.with_suffix('.txt').name)
    assert len(logs[-1].read_text().splitlines())==len(meta['cases']) or any(
        len(f.read_text().splitlines())==len(meta['cases']) for f in logs)
    with gzip.open(folder/f'{name}.pmon.log.gz','rb') as f:
        assert hashlib.sha256(f.read()).hexdigest()==audit['monitor']['monitor_sha256']==sha(root.with_suffix('.pmon.log'))
    ids,reps=meta['cases'],meta['repeated']
    n,m=(55,8) if y==2020 else (187,17)
    assert n==len(ids)==len(set(ids)) and len(reps)==m
    assert reps==ids[::7 if y==2020 else 11]
    arms=meta['methods']
    assert arms==(['O','E','W','P-L1','V-Fixed','V-Auto'] if b==30 else METHODS)
    raw=rows(folder/'timing.csv')
    times={(t['case'],t['method'],int(t['round'])):t for t in raw}
    assert len(times)==len(raw)==(n+m)*len(arms)==audit['timings']==complete['timings']
    assert all(float(t['seconds'])>0 for t in raw)
    assert all(int(t['repeat_diff'])==0 for t in raw if t['round']=='2')
    for i,person in enumerate(ids):
        forward=[arms[(j+i)%len(arms)] for j in ([0,1,5,2,4,3] if b==30 else [0,1,3,2])]
        for j,k in enumerate(forward):
            assert int(times[person,k,1]['position'])==j+1
            if person in reps:
                assert int(times[person,k,2]['position'])==len(arms)-j
    def values(people,k,r=1):
        return np.array([float(times[i,k,r]['seconds']) for i in people])
    def save(a,ref):
        return 100*(1-a/ref)
    data=[]
    for k in arms:
        v=values(ids,k)
        p=values(reps,k)
        q=values(reps,k,2)
        level=next(t for t in rows(folder/'levels.csv') if t['method']==k)
        record=dict(year=y,budget=b,run=name,method=k,n=n,repeated=m,cpu_build_s=level['cpu_build_s'],
             median_s=np.median(v),p90_s=np.percentile(v,90),total_s=v.sum(),
             peak_gib=max(float(times[i,k,1]['peak']) for i in ids)/2**30,
             abs_change_repeat_ms=1000*np.median(np.abs(q-p)))
        np.testing.assert_allclose([record[t] for t in ('median_s','p90_s','total_s','peak_gib')],
             [float(level[t]) for t in ('median','p90','total','peak_gib')],atol=1.e-9,rtol=0)
        for col in ('first_pct','lo95','hi95','total_pct','median_saved_ms','mean_saved_ms',
                'repeat_first_pct','repeat_reverse_pct','repeat_mean_pct','flipped'):
            record[col]=''
        if k!='O':
            ref=values(ids,'O')
            r=values(reps,'O')
            s=values(reps,'O',2)
            first=save(v,ref)
            lo,hi=np.quantile(np.median(np.random.default_rng(42).choice(first,size=(10000,n)),axis=1),[.025,.975])
            first_rep=save(p,r)
            reverse=save(q,s)
            record.update(first_pct=np.median(first),lo95=lo,hi95=hi,total_pct=save(v.sum(),ref.sum()),
                median_saved_ms=1000*np.median(ref-v),mean_saved_ms=1000*(ref-v).mean(),
                repeat_first_pct=np.median(first_rep),repeat_reverse_pct=np.median(reverse),
                repeat_mean_pct=np.median(save(p+q,r+s)),flipped=int((first_rep*reverse<0).sum()))
            for cut,stats in doc['timing'].items():
                known=stats['pairs'][k+'-O']
                np.testing.assert_allclose(known['median'],record[cut+'_pct'],atol=1.e-9,rtol=0)
                if cut=='first':
                    np.testing.assert_allclose([lo,hi,record['total_pct']],[*known['ci95'],known['total_gain']],atol=1.e-9,rtol=0)
        data.append(record)
    checks=dict(year=y,budget=b,primary=n*len(arms),reverse=m*len(arms),
          gpu_uuid=meta['uuid'],monitor=audit['monitor'],elapsed_s=complete['elapsed_s'],
          files={f:sha(folder/f) for f in ('timing.csv','levels.csv','summary.json','audit.json',
                  'protocol.json','complete.json','outputs.sha256',name+'.pmon.log.gz',name+'.infer.txt',*[x.with_suffix('.txt').name for x in logs])})
    return data,checks


def main():
    assert __debug__ and Path.cwd()==ROOT
    data,checks=[],[]
    for y in (2020,2021):
        for b in (30,40,50):
            r,a=scene(y,b)
            data.extend(r)
            checks.append(a)
    assert len(data)==28 and len(checks)==6
    assert sum(a['primary'] for a in checks)==3388 and sum(a['reverse'] for a in checks)==350
    costs={stage:sum(a['monitor']['duration_s'] for a in checks if (a['budget']==30)==(stage=='c'))
           for stage in ('c','d')}
    export(D/'timing_summary.csv',data)
    dump(D/'timing_check.json',dict(code=sha(Path(__file__)),inputs=checks,
          monitor_s=costs,output=sha(D/'timing_summary.csv')))
    print(costs)


if __name__=='__main__':
    main()
