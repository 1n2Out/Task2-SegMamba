"""Independent NumPy reductions, covariance identities, orthogonal projection checks, and FP32 replay."""
import os,sys,hashlib,json,math,csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def values(f):return list(csv.DictReader(open(f)))
def check(root):
    p=read(root/'protocol.json')
    for f,h in p['files'].items():assert sha(f)==h
    samples=set()
    log=Path(str(root)+'.pmon.log')
    for line in log.read_text().splitlines():
        z=line.split()
        if z[1]=='#':continue
        samples.add(float(z[0]))
        assert z[3]=='G' or z[2]=='-' or int(z[2])==p['pid']
    assert len(samples)>40 and (root/'complete.json').exists()
    summary=read(root/'summary.json')
    rows=values(root/'windows.csv')
    patients=values(root/'patients.csv')
    assert len(rows)==432 and len(patients)==24
    result=dict(n_monitor=len(samples),pmon=sha(log),script=sha(__file__))
    outcomes={k:True for k in 'EGW'}
    for y,n in [('2020',8),('2021',16)]:
        sc=summary[y]
        meta=read(root/(y+'.json'))
        assert len(meta['scan'])==n and len(meta['deep'])==8 and not set(meta['scan'])&set(meta['deep'])
        for f,h in meta['files'].items():assert sha(f)==h
        ref=read(next(f for f in meta['files'] if f.endswith('protocol.json')))
        assert ref['scan']==meta['scan'] and ref['calibration']==meta['deep'] and not set(ref['cases'])&set(meta['scan']+meta['deep'])
        src=next(f for f in meta['files'] if f.endswith('.pth'))
        ck=torch.load(src,map_location='cpu',weights_only=True)['model']
        w=[ck['encoder5.layer.conv%d.conv.weight'%j] for j in (1,2,3)]
        z=np.load(root/(y+'.npz'))
        fac={k:[] for k in 'WGV'}
        errors=[]
        vs=[]
        for j,rank in enumerate((96,112)):
            key=str(j+1)
            mu=z['means'+key]
            assert mu.shape==(144,768)
            cov=z['V'+key]+np.cov(mu.T,bias=True)
            assert np.allclose(cov,z['G'+key],rtol=1e-9,atol=1e-10)
            assert np.allclose(z['raw'+key]-(mu.T@mu)/144,z['V'+key],rtol=1e-9,atol=1e-10)
            vs.append(float(np.trace(cov-z['V'+key])/np.trace(cov)))
            a=w[j].double().flatten(1)
            for k in fac:
                gram=a@a.T if k=='W' else torch.from_numpy(z[k+key])
                u=torch.linalg.eigh(gram)[1][:,-rank:]
                f=(u.T@a).float().view(rank,w[j].shape[1],3,3,3)
                g=u.float().view(768,rank,1,1,1)
                stored=meta['factors'][k][j]
                assert digest(f)==stored['w'] and digest(g)==stored['u']
                fac[k].append((f,g))
                alt=np.linalg.eigvalsh(gram.numpy())
                err=abs(float(torch.trace(u.T@gram@u))-sum(alt[-rank:]))/float(torch.trace(gram))
                assert err<1e-7
                errors.append(err)
        def conv(x,k,j):
            if k=='O':return F.conv3d(x,w[j],padding=1)
            f,g=fac[k][j]
            return F.conv3d(F.conv3d(x,f,padding=1),g)
        def block(x,k):
            skip=F.instance_norm(F.conv3d(x,w[-1]))
            if k!='E':
                first=F.leaky_relu(F.instance_norm(conv(x,k,0)),negative_slope=.01)
                skip=skip+F.instance_norm(conv(first,k,1))
            return F.leaky_relu(skip,negative_slope=.01)
        drift=[]
        rr={k:[] for k in 'EWGV'}
        for c in meta['scan']:
            saved=np.load(root/(c+'.npz'))
            patient,=[a for a in patients if a['case']==c]
            ws=[a for a in rows if a['case']==c]
            assert len(ws)==18
            for i,item in enumerate(read(root/(c+'.json'))):
                assert all(float(ws[i][a])==v for a,v in item.items())
            target=saved['O'].astype('d')
            assert np.isclose(np.linalg.norm(target)**2,float(ws[0]['energy']),rtol=1e-10)
            for k in 'OEWGV':
                alt=block(torch.tensor(saved['x']).float(),k).numpy().astype('d')
                drift.append(float(np.linalg.norm(alt-saved[k])/np.linalg.norm(alt)))
                if k=='O':continue
                assert np.isclose(np.linalg.norm(saved[k]-target)**2,float(ws[0][k]),rtol=1e-10)
                v=math.sqrt(10000*math.fsum(float(a[k]) for a in ws)/math.fsum(float(a['energy']) for a in ws))
                assert abs(v-float(patient[k]))<1e-8
                rr[k].append(v)
        for k in rr:
            assert np.isclose(np.mean(rr[k]),sc['mean'][k])
            if k=='V':continue
            a=np.subtract(rr[k],rr['V'])
            d=sc['contrasts'][k+'-V']
            assert abs(d['mean']-np.mean(a))<1e-8 and d['positive']==sum(a>0) and d['negative']==sum(a<0)
            boot=np.random.default_rng(42).choice(a,(10000,n)).mean(1)
            ci=np.quantile(boot,[.025,.975])
            assert np.allclose(ci,d['ci'],atol=1e-9)
            outcomes[k]=bool(outcomes[k] and ci[0]>0)
        result[y]=dict(n=n,cpu_amp_max_relative=max(drift),max_eig_error=max(errors),between_share=vs)
    assert summary['supported']==outcomes
    result['supported']=outcomes
    with (root/'review.json').open('x') as f:json.dump(result,f,indent=2)
    print(result)
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():check(Path(sys.argv[1]))
