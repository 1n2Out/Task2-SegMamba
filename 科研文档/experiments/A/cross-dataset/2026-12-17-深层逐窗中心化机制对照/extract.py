"""Take an identical, frozen block input for every control. Use training images only."""
import hashlib,json,sys,os,copy,math,time
from pathlib import Path
import torch,numpy as np
HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[2]/'B'/'cross-dataset'/'2026-12-17-深层特征分解与首级选择两年验证'
sys.path.insert(0,str(JOINT))
from run_vscan import years,image,prev,split,DEVICE,state,now
from model_segmamba.projection import Encoder5ProjectionBypass
from idle import available
sha=prev.sha256
REG='315d94d46b3cb3db6022d4e1397886a539e876acfbf8b1cb306a1b6087c5cf3d'
def dump(f,d):
    with open(f,'x') as s:json.dump(d,s,indent=2,allow_nan=False)
def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def load(y):
    data,_,path,_=years(y)
    ref=Path('results')/('brats'+str(y))/'analysis'/('2026-12-17-vscan'+('-r2' if y==2021 else ''))
    p=json.loads((ref/'protocol.json').read_text())
    m=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    train=m['splits']['train']
    deep=train[::math.ceil(len(train)/8)]
    rest=[i for i in train if i not in deep]
    scan=rest[::math.ceil(len(rest)/(16 if y==2021 else 8))]
    assert m['seed']==42 and m['sha256']==p['manifest']
    assert deep==p['calibration'] and scan==p['scan'] and not set(scan)&set(deep)
    assert sha(path)==p['original']['sha256']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model,mod=prev.load_evaluation_model(ck['model'],ck['config'],prev.resolve_evaluation_config(ck['config']))
    assert mod is None and ck['epoch']==100 and state(model)['parameters']==67416196
    assert all(torch.equal(t,ck['model'][k]) for k,t in model.state_dict().items())
    model.eval().requires_grad_(False)
    files={str(ref/'protocol.json'):sha(ref/'protocol.json'),str(path):sha(path)}
    for c in deep+scan:
        f=(data.DEFAULT_CACHE_DIR/c/'image.npy').resolve()
        files[str(f)]=sha(f)
        assert files[str(f)]==p['files'][str(f)]
    return data,model,deep,scan,p,files

class Responses:
    def __init__(self):
        self.gram=torch.zeros(768,768,dtype=torch.double)
        self.means=[]
        self.raw=torch.zeros_like(self.gram)
    def __call__(self,mod,args,out):
        f=out.detach().cpu().double().flatten(2)[0]
        assert f.shape==(768,512)
        mu=f.mean(1)
        self.means.append(mu)
        c=f-mu[:,None]
        self.gram.addmm_(c,c.T)
        self.raw.addmm_(f,f.T)
    def finish(self):
        assert len(self.means)==144
        mu=torch.stack(self.means)
        g=mu.mean(0)
        gram=self.gram/(144*512)
        full=self.raw/(144*512)
        glob=full-torch.outer(g,g)
        assert torch.allclose(glob,gram+(mu-g).T@(mu-g)/144,rtol=1e-9,atol=1e-10)
        return dict(V=gram,G=glob,means=mu,raw=full)

def variants(base,stats):
    layer=base.encoder5.layer
    models={'E':Encoder5ProjectionBypass(copy.deepcopy(layer))}
    desc={}
    for k in ['W','G','V']:
        m=copy.deepcopy(layer)
        desc[k]=[]
        for j,rank in enumerate([96,112],1):
            name='conv'+str(j)
            conv=getattr(layer,name).conv
            norm=getattr(layer,'norm'+str(j))
            assert not norm.track_running_stats
            gr=stats[j-1]['G' if k=='G' else 'V']
            f,_=split(conv,gr,rank,norm.eps,'W' if k=='W' else 'V')
            getattr(m,name).conv=f
            u=f[1].weight.double().flatten(1)
            v=stats[j-1]['V']
            desc[k].append(dict(w=digest(f[0].weight),u=digest(f[1].weight),rank=rank,
                         retained=float(torch.trace(u.T@v@u)/torch.trace(v))))
        models[k]=m
    for k,m in models.items():
        n=state(base)['parameters']-state(layer)['parameters']+state(m)['parameters']
        assert n==(43528324 if k=='E' else 47005828)
        m.eval().requires_grad_(False)
    return models,desc

@torch.inference_mode()
def run(root,y):
    data,model,deep,scan,p,files=load(y)
    grid=p['grid']
    assert grid==[[z,x,b] for z in [0,27] for x in [0,64,112] for b in [0,64,112]]
    model.to(DEVICE)
    def windows(c):
        t=image(data,c).to(DEVICE)
        for z,x,b in grid:
            with torch.autocast('cuda',dtype=torch.float16):
                yield model.vit(t[:,:,z:z+128,x:x+128,b:b+128].contiguous())[3]
    rec=[Responses(),Responses()]
    layer=model.encoder5.layer
    hooks=[getattr(layer,'conv'+str(j)).register_forward_hook(r) for j,r in enumerate(rec,1)]
    for c in deep:
        for v in windows(c):layer(v)
        print('cal',y,c,flush=True)
    for h in hooks:h.remove()
    stats=[r.finish() for r in rec]
    model.cpu()
    models,info=variants(model,stats)
    np.savez(root/(str(y)+'.npz'),**{k+str(j):v.numpy() for j,d in enumerate(stats,1) for k,v in d.items()})
    dump(root/(str(y)+'.json'),dict(deep=deep,scan=scan,files=files,grid=grid,factors=info))
    model.to(DEVICE)
    for m in models.values():m.to(DEVICE)
    for c in scan:
        rows=[]
        for i,v in enumerate(windows(c)):
            o=layer(v)
            pred={k:m(v) for k,m in models.items()}
            assert all(a.shape==o.shape==(1,768,8,8,8) for a in pred.values())
            den=o.double().square().sum()
            assert den.isfinite() and den>0
            row=dict(window=i,energy=float(den))
            for k,a in pred.items():
                d=(a.double()-o.double())
                row[k]=float(d.square().sum())
                assert math.isclose(row[k],float(torch.linalg.vector_norm(d).square()),rel_tol=1e-10)
            rows.append(row)
            if i==0:
                np.savez(root/(c+'.npz'),x=v.cpu().numpy(),O=o.cpu().numpy(),**{k:a.cpu().numpy() for k,a in pred.items()})
        dump(root/(c+'.json'),rows)
        print('probe',y,c,flush=True)

if __name__=='__main__':
    assert sha(HERE/'registration.txt')==REG
    with prev.configure_cpu_threads(4):
        if sys.argv[1]=='--check':
            for y in [2020,2021]:
                d,m,c,t,p,f=load(y)
                print(y,len(c),len(t),state(m))
        else:
            root=Path(sys.argv[1])
            uuid=os.environ['CUDA_VISIBLE_DEVICES']
            assert uuid in available()[0] and torch.cuda.device_count()==1
            props=torch.cuda.get_device_properties(DEVICE)
            torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,DEVICE)
            root.mkdir(exist_ok=False)
            src=[Path(__file__),HERE/'registration.txt',HERE/'idle.py',HERE/'guard.py',JOINT/'run_vscan.py',
                 Path(sys.modules['subspace'].__file__),Path('monai/networks/blocks/dynunet_block.py'),
                 Path('model_segmamba/projection.py'),Path('model_segmamba/segmamba.py')]
            dump(root/'protocol.json',dict(pid=os.getpid(),device=props.name,uuid=uuid,
                start=now(),torch=torch.__version__,files={str(f):sha(f) for f in src}))
            for y in [2020,2021]:run(root,y)
            dump(root/'complete.json',dict(finished=now()))
