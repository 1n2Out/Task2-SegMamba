"""Label-free retrospective scan selection. Input is prediction masks + protocol only."""
from pathlib import Path
import csv, hashlib, json, sys
from collections import Counter
import numpy as np
import nibabel as nib
from dice_bound import bound,choose

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
REGIONS={'WT':[1,2,4],'TC':[1,4],'ET':[4]}
REG_SHA='2f5cd472a02565a50a0716e1fccd75649148144c9a48a72190db9ab55d822c26'
RUNS={
 '20o':('brats2020','2026-12-17-projection-skip','2026-12-17-BraTS2020原版及旁路直接跳层对照'),
 '20a':('brats2020','2026-12-16-stage0-transfer','2026-12-16-BraTS2020原版权重迁移与组合验证'),
 '20r':('brats2020','2026-12-16-stage0-residual','2026-12-16-BraTS2020首级序列压缩与残差验证'),
 '21o':('brats2021','2026-12-16-stage0-transfer','2026-12-16-BraTS2021首级共享更新与跳层验证'),
 '21a':('brats2021','2026-12-16-stage0-light','2026-12-16-BraTS2021轻量模型组合与跳层验证')}
# (session, full, simplified)
MAP={'2020 O':dict(I=('20o','O','I'),P4=('20o','O','P4')),
     '2020 A':dict(I=('20r','G','I'),P4=('20a','A','AB')),
     '2021 O':dict(I=('21o','G','I'),P4=('21o','G','P4')),
     '2021 A':dict(I=('21a','A','AI'),P4=('21a','A','AB'))}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def save(p,d):
    with p.open('x') as stream:
        json.dump(d,stream,ensure_ascii=False,indent=2,allow_nan=False)

def export(p,rows):
    with p.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def folder(k):
    return Path('results')/RUNS[k][0]/'analysis'/RUNS[k][1]

def archive(k,file):
    p=ROOT/RUNS[k][0]/RUNS[k][2]
    checks={name:h for h,name in [line.split('  ',1) for line in (p/'review.sha256').read_text().splitlines()]}
    assert checks[file]==sha(p/file)==sha(folder(k)/file),(k,file)
    return p/file

def protocol(k):
    return read(archive(k,'protocol.json'))

def pair_counts(a,b):
    # Use all non-background voxels, retaining a separate count for double background.
    either=(a!=0)|(b!=0)
    matrix=np.bincount((5*a[either]+b[either]).astype(np.int64),minlength=25).reshape(5,5)
    matrix[0,0]=either.size-int(either.sum())
    assert not (matrix[3,:].sum()+matrix[:,3].sum()) and matrix.sum()==a.size
    for r,lab in REGIONS.items():
        m,n,c=int(matrix[lab,:].sum()),int(matrix[:,lab].sum()),int(matrix[np.ix_(lab,lab)].sum())
        u=bound(m,n,c)
        gap=(m+n-2*c)/(m+n) if m+n else 0.
        assert 0<=gap<=u+1e-14 and u<=1.
        yield r,dict(a=m,b=n,c=c,U=u,gap=gap,switch=int(bool(m)!=bool(n)))

def statistics(database,ids):
    switches={k:sum(database[k,c,r]['switch'] for c in ids for r in REGIONS) for k in ('I','P4')}
    report=dict(n=len(ids),switches=switches)
    for field in ('U','gap'):
        v={k:{r:sum(database[k,c,r][field] for c in ids)/len(ids) for r in REGIONS} for k in ('I','P4')}
        report[field]=dict(means=v,pick=choose(v,switches))
    return report

def main(out):
    assert sha(HERE/'registration.txt')==REG_SHA
    files={str(p):sha(p) for p in (HERE/'registration.txt',HERE/'dice_bound.py',Path(__file__))}
    protocols={k:protocol(k) for k in RUNS}
    for k in RUNS:
        p=archive(k,'protocol.json')
        files[str(p)]=sha(p)
    rows,results=[],{}
    for name,mapping in MAP.items():
        step=7 if '2020' in name else 12
        n,nc=(55,8) if step==7 else (187,16)
        ids=protocols[mapping['I'][0]]['cases']
        cal=ids[::step]
        assert len(ids)==n and len(set(ids))==n and len(cal)==nc
        for k,_,_ in mapping.values():
            assert protocols[k]['val']==protocols[k]['cases']==ids
        if name=='2020 A':
            assert protocols['20r']['A']['sha256']==protocols['20a']['A']['sha256']
        db={}
        for i,case in enumerate(ids):
            cache={}
            def mask(k,m):
                p=folder(k)/m/(case+'.nii.gz')
                if p not in cache:
                    files[str(p)]=sha(p)
                    img=nib.load(p)
                    data=np.asarray(img.dataobj)
                    assert data.shape==(240,240,155) and data.max()<=4 and data.min()>=0
                    cache[p]=(data,img.affine)
                return cache[p]
            for key,(k,f,t) in mapping.items():
                a,af=mask(k,f)
                b,bf=mask(k,t)
                assert np.array_equal(af,bf)
                if key=='I':
                    first=a
                else:
                    assert np.array_equal(first,a)
                for r,d in pair_counts(a,b):
                    db[key,case,r]=d
                    rows.append(dict(parent=name,case=case,calibration=int(case in cal),arm=key,region=r,**d))
            if i%25==0:
                print(name,i+1,flush=True)
        z=results[name]=dict(calibration=cal,primary=statistics(db,cal))
        z['shifts']=[statistics(db,ids[j::step]) for j in range(step)]
        rng=np.random.default_rng(42)
        draws=[statistics(db,[ids[i] for i in rng.choice(n,nc,replace=False)]) for _ in range(1000)]
        z['draws']={f:dict(Counter(d[f]['pick'] for d in draws)) for f in ('U','gap')}
        print(name,z['primary'],z['draws'],flush=True)
    export(out/'bounds.csv',rows)
    with (out/'inputs.sha256').open('x') as stream:
        for p,h in sorted(files.items()):
            print(h+'  '+p,file=stream)
    save(out/'selection.json',dict(conditions=results,bounds=sha(out/'bounds.csv'),inputs=sha(out/'inputs.sha256')))
    with (out/'selection.sha256').open('x') as f:
        print(sha(out/'selection.json')+'  selection.json',file=f)

if __name__=='__main__':
    main(Path(sys.argv[1]))
