"""Independent masks, optimality, frequency, held-out arithmetic and screen checks."""
import sys,json,csv,hashlib
from pathlib import Path
from collections import Counter
import nibabel as nib
import numpy as np
from hwh_dice_check import exact
from select_scan import MAP,folder,REGIONS

def check(root):
    def read(n):return json.loads((root/n).read_text())
    def rows(n):
        with (root/n).open() as f:return list(csv.DictReader(f))
    evals=read('evaluation.json')
    sel=read('selection.json')
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    for l in (root/'inputs.sha256').read_text().splitlines():
        h,p=l.split('  ',1)
        assert sha(Path(p))==h
    for p,h in evals['sources'].items():assert sha(Path(p))==h
    assert sha(root/'selection.json')==evals['selection_sha']
    checks={(d['parent'],d['arm'],d['region'],d['case']):d for d in rows('bounds.csv')}
    pairs=rows('patients.csv')
    error=0
    agree={}
    bad=Counter()
    worst_gap={}
    for parent,arms in MAP.items():
        rows1=[x for x in pairs if x['parent']==parent]
        ids=[x['case'] for x in rows1 if x['arm']=='I']
        step=7 if len(ids)==55 else 12
        reference=sel['conditions'][parent]
        assert ids[::step]==reference['calibration']
        scores=np.zeros((2,2,len(ids),3),dtype='f8')
        switches=np.zeros((2,len(ids)),dtype=bool)
        for j,key in enumerate(['I','P4']):
            k,f,t=arms[key]
            for i,row in enumerate(x for x in rows1 if x['arm']==key):
                c=row['case']
                assert c==ids[i] and int(row['calibration'])==(i%step==0)
                a,b=[np.asarray(nib.load(folder(k)/model/(c+'.nii.gz')).dataobj) for model in (f,t)]
                # Crop the joint bounding box. Count foreground intersections independently.
                ia=np.flatnonzero((a>0)|(b>0))
                va,vb=a.flat[ia],b.flat[ia]
                for ri,(r,values) in enumerate(REGIONS.items()):
                    ma,mb=np.isin(va,values),np.isin(vb,values)
                    x,y,z=map(int,(ma.sum(),mb.sum(),np.count_nonzero(ma&mb)))
                    d=checks[parent,key,r,c]
                    assert (x,y,z)==tuple(int(d[k]) for k in 'abc')
                    bound=float(exact(x,y,z)[0])
                    error=max(error,abs(bound-float(d['U'])))
                    gap=1.-2*z/(x+y) if x+y else 0.
                    scores[:,j,i,ri]=[bound,gap]
                    switches[j,i]|=bool(x)!=bool(y)
                    def dice(k):
                        v,h,m=[float(row[k+'_'+r+'_'+f]) for f in ('voxels','tp','target')]
                        return 2*h/(v+m) if v+m else 1.
                    loss=dice('F')-dice('C')
                    assert loss<=bound+1e-12
                    if loss>gap+1e-12:
                        bad[r]+=1
                        if loss-gap>worst_gap.get('excess',0):
                            worst_gap=dict(case=c,parent=parent,method=key,region=r,loss=loss,
                                           gap=gap,upper=bound,excess=loss-gap)
            r=evals['conditions'][parent]['arms'][key]
            primary=[x for x in rows1 if x['arm']==key and not int(x['calibration'])]
            for subset,data in [('primary',primary),('full',[x for x in rows1 if x['arm']==key])]+(
                    [('distinct',[x for x in primary if not int(x['overlap'])])] if step==12 else []):
                def v(m):return np.array([float(x[m]) for x in data])
                a=r[subset]
                ok=[]
                for metric in ('dice','hd95_mm'):
                    for region in ('macro','WT','TC','ET'):
                        name=region+'_'+metric
                        d=v('C_'+name)-v('F_'+name)
                        item=a['quality'][name]
                        assert abs(d.mean()-item['mean'])<1e-10
                        draws=np.random.default_rng(42).choice(d,(10000,len(data)))
                        np.testing.assert_allclose(np.percentile(draws.mean(axis=1),[2.5,97.5]),item['ci95'])
                        ok.append(d.mean()>=-.5 if metric=='dice' else d.mean()<=(.25 if region=='macro' else .5))
                def events(k):
                    p,t,h=(v(k+'_ET_'+f) for f in ('voxels','target','tp'))
                    return np.array([sum((p==0)&(t>0)),sum((p>0)&(h==0)&(t>0)),sum((p>0)&(t==0))])
                x,y=v('F_seconds'),v('C_seconds')
                saving=100*(x-y)/x
                assert abs(np.median(saving)-a['saving']['median'])<1e-10
                ok.extend([all(events('C')<=events('F')),np.median(saving)>=10,y.sum()<x.sum(),
                           np.quantile(y,.9)<=np.quantile(x,.9),max(v('C_peak'))-max(v('F_peak'))<=2**28])
                assert a['passed']==all(ok)
        def compute(idx):
            ok=(scores[:,:,idx,:].mean(2).max(2)<=.005)&(~switches[:,idx].any(1))
            return ['I' if x else 'P4' if y else 'F' for x,y in ok]
        for j in range(step):
            x=compute(np.arange(j,len(ids),step))
            assert x==[reference['shifts'][j][f]['pick'] for f in ('U','gap')]
            if not j:assert x==[reference['primary'][f]['pick'] for f in ('U','gap')]
        rng=np.random.default_rng(42)
        cases=[compute(rng.choice(len(ids),len(ids[::step]),replace=False)) for i in range(1000)]
        for i,f in enumerate(['U','gap']):
            assert Counter(c[i] for c in cases)==reference['draws'][f]
        agree[parent]=sum(x==y for x,y in cases)
        print(parent,agree[parent],flush=True)
    assert sum(bad.values())==evals['violations_gap'] and error<1e-12
    with (root/'audit.json').open('x') as f:
        json.dump(dict(agreement_draws=agree,count=len(checks),max_U_error=error,excess_simple=bad,
              worst=worst_gap,sha256={p.name:sha(p) for p in [Path(__file__),root/'patients.csv',
              root/'bounds.csv',root/'evaluation.json',root/'selection.json']}),f,indent=2)

if __name__=='__main__': check(Path(sys.argv[1]))
