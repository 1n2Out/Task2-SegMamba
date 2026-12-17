"""Aggregate paired output drift by subject. Report all registered contrasts."""
import csv,sys,json
from pathlib import Path
import numpy as np
arms='EWGV'

def save(f,x):
    with f.open('x',newline='') as out:
        w=csv.DictWriter(out,list(x[0]))
        w.writeheader()
        w.writerows(x)

def main(root):
    windows=[]
    patients=[]
    result={}
    for y in (2020,2021):
        p=json.loads((root/f'{y}.json').read_text())
        group=[]
        for c in p['scan']:
            rows=json.loads((root/(c+'.json')).read_text())
            assert [w['window'] for w in rows]==list(range(18))
            windows.extend(dict(case=c,**r) for r in rows)
            total=sum(r['energy'] for r in rows)
            group.append(dict(case=c,**{a:100*np.sqrt(sum(r[a] for r in rows)/total) for a in arms}))
        patients.extend(group)
        X=np.array([[v[a] for a in arms] for v in group])
        assert (X>=0).all() and np.isfinite(X).all()
        n=len(group)
        idx=np.random.default_rng(42).integers(0,n,(10000,n))
        stats={}
        for j,k in enumerate(arms[:-1]):
            d=X[:,j]-X[:,-1]
            stats[k+'-V']=dict(mean=d.mean(),median=np.median(d),ci=np.percentile(d[idx].mean(1),[2.5,97.5]).tolist(),
                         positive=int((d>0).sum()),negative=int((d<0).sum()))
        result[str(y)]=dict(n=n,mean=dict(zip(arms,X.mean(0))),contrasts=stats)
    result['supported']={k:all(result[y]['contrasts'][k+'-V']['ci'][0]>0 for y in ('2020','2021')) for k in arms[:-1]}
    save(root/'windows.csv',windows)
    save(root/'patients.csv',patients)
    with (root/'summary.json').open('x') as f:json.dump(result,f,indent=2)
    print(result)

if __name__=='__main__':main(Path(sys.argv[1]))
