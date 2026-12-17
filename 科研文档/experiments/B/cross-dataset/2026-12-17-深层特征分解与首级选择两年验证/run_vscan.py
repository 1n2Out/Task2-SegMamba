"""Frozen subspace and scan calibration on disjoint training subjects, then validation."""
from pathlib import Path
import hashlib,os,json,copy,sys,time,subprocess,math
import torch,numpy as np
from design import HERE,ARMS,PAIRS,REG_SHA,PILOT,PRIOR,RULE,ORIG20,order
from idle import available
sys.path[:0]=list(map(str,[PRIOR,PILOT,RULE]))
import infer_2021 as old
from infer_2021 import DEVICE,prev,io,timed,predict,state,now,Quarter
from subspace import split,Moments
from dice_bound import bound,choose
CAL=Path('results/brats2021/analysis/2026-12-17-residual-subspace')

def years(y):
    p=ORIG20 if y==2020 else PRIOR
    doc=json.loads((p/'protocol.json').read_text())
    data=io if y==2020 else old.data
    ck=Path('results')/('brats'+str(y))/'segmamba-baseline'/'best.pth'
    return data,doc,ck,p

def image(data,c):
    img=np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
    v=torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
    assert tuple(v.shape)==(1,4,155,240,240) and torch.isfinite(v).all()
    return v

def load(y):
    assert prev.sha256(HERE/'registration.txt')==REG_SHA
    data,doc,path,prior=years(y)
    manifest=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==doc['manifest'] and manifest['seed']==42
    train=manifest['splits']['train']
    n=8 if y==2020 else 16
    deep=train[::math.ceil(len(train)/8)]
    remaining=[c for c in train if c not in deep]
    scan=remaining[::math.ceil(len(remaining)/n)]
    val=manifest['splits']['val']
    assert val==doc['cases'] and len(val)==(55 if y==2020 else 187)
    assert len(deep)==8 and len(scan)==n and len(set(deep+scan+val))==len(val)+8+n
    info={c:io.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][c],data.DEFAULT_DATA_ROOT) for c in val}
    for c in deep+scan:
        m=json.loads((data.DEFAULT_CACHE_DIR/c/'metadata.json').read_text())
        assert m['case_id']==c and m['shape_xyz']==[240,240,155]
    sha=prev.sha256(path)
    assert sha==doc['original']['sha256'] and sha in (HERE/'registration.txt').read_text()
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=prev.resolve_evaluation_config(ck['config'])
    assert ck['epoch']==100 and cfg['manifest_sha256']==manifest['sha256'] and cfg['seed']==42
    assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1 and not cfg['smoke'] and not any(cfg['modules'].values())
    model,surgery=prev.load_evaluation_model(ck['model'],ck['config'],cfg)
    assert surgery is None and all(torch.equal(t,ck['model'][k]) for k,t in model.state_dict().items())
    model.eval().requires_grad_(False)
    orig=dict(epoch=100,sha256=sha,path=str(path),config=cfg,**state(model),surgery=None,
              optimizer_updates=0,parent_loaded_strictly=True)
    assert orig['parameters']==67416196
    return data,deep,scan,val,model,orig,info

def compressed(model,grams):
    net=copy.deepcopy(model)
    layer=net.encoder5.layer
    fit=[]
    for j,(rank,g) in enumerate(zip([96,112],grams),1):
        name='conv'+str(j)
        conv=getattr(layer,name).conv
        mod,stats=split(conv,g,rank,getattr(layer,'norm'+str(j)).eps,'V')
        setattr(layer,name,mod)
        fit.append(stats)
    net.eval().requires_grad_(False)
    assert state(net)==dict(parameters=47005828,state_bytes=188023312)
    for k,v in net.state_dict().items():
        if not k.startswith(('encoder5.layer.conv1.','encoder5.layer.conv2.')):
            assert torch.equal(v,model.state_dict()[k]),k
    return net,fit

def hashes(net):
    return {n:hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()
            for n,t in net.encoder5.layer.state_dict().items()}

def pilot(deep):
    assert prev.sha256(CAL/'moments.npz')=='8bcb9ee39c6c364c6bb3dad0d4b4514371d749b290cced553b7acae565662f21'
    doc=json.loads((CAL/'protocol.json').read_text())
    assert doc['calibration']==deep
    with np.load(CAL/'moments.npz') as z:
        return [torch.from_numpy(z[k]) for k in ['conv1','conv2']],doc

def compare(a,b):
    y={}
    for r,vals in [('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]:
        x,z=np.isin(a,vals),np.isin(b,vals)
        n,m,c=map(int,(x.sum(),z.sum(),np.count_nonzero(x&z)))
        y[r]=dict(a=n,b=m,c=c,U=bound(n,m,c),gap=(n+m-2*c)/(n+m) if n+m else 0.,switch=bool(n)!=bool(m))
    return y

def record(out,scan,rows):
    counts={k:sum(int(x['switch']) for c in scan for x in rows[c]['metrics'][k].values()) for k in ('I','P4')}
    choice=dict(counts=counts,rows=rows)
    for key in ['U','gap']:
        means={k:{r:sum(rows[c]['metrics'][k][r][key] for c in scan)/len(scan) for r in ('WT','TC','ET')} for k in counts}
        choice[key]=dict(pick=choose(means,counts),means=means)
    choice['written']=now()
    io.write_json(out/'selection.json',choice)
    print('Locked',choice['U'],choice['gap'],flush=True)
    return prev.sha256(out/'selection.json')

@torch.inference_mode()
def main(target,y):
    data,deep,scan,val,model,orig,info=load(y)
    print(y,'loaded',len(val),deep,scan,flush=True)
    if target=='--check':
        if y==2021:
            grams,doc=pilot(deep)
            net,_=compressed(model,grams)
            assert hashes(net)==doc['factor_sha']['V']
        else:
            net,_=compressed(model,[torch.eye(768,dtype=torch.float64)]*2)
        print('Checked',state(net))
        return
    out=Path(target)
    assert not out.exists()
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uuid in available()[0] and torch.cuda.device_count()==1
    initial=prev.snapshot()
    allowed={os.getpid()}|{int(r.split(',')[0]) for r in initial.splitlines()}
    def snapshot():
        s=prev.snapshot()
        assert {int(r.split(',')[0]) for r in s.splitlines()}<=allowed
        return s
    props=torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,DEVICE)
    cpu,gpu=[prev.make_inferer(orig['config'],DEVICE) for _ in range(2)]
    gpu.device=DEVICE
    gpu.with_coord=True
    grid=prev.starts([0,240,0,240],cpu)
    assert grid==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert gpu.mode=='gaussian' and gpu.overlap==.5 and gpu.sw_batch_size==1
    files=old.sources()
    for p in [Path(__file__),HERE/'registration.txt',HERE/'guard.py',HERE/'idle.py',HERE/'design.py',
              PILOT/'subspace.py',RULE/'dice_bound.py',years(y)[3]/'protocol.json']+[data.DEFAULT_CACHE_DIR/c/'image.npy' for c in deep+scan]:
        files[str(p.resolve())]=prev.sha256(p)
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(start=now(),year=y,methods=ARMS,manifest=orig['config']['manifest_sha256'],split='val',cases=val,
              calibration=deep,scan=scan,repeated=val[::7 if y==2020 else 11],original=orig,files=files,
              grid=grid,gpu=props.name,uuid=uuid,initial=initial,pid=os.getpid(),threads=torch.get_num_threads(),registration=REG_SHA,
              torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
              python=sys.version,monai=prev.monai.__version__,warmup=1,
              driver=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=driver_version',
                  '--format=csv,noheader'],text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    start=time.perf_counter()
    if y==2021:
        grams,doc=pilot(deep)
        for c in deep:
            key=str((data.DEFAULT_CACHE_DIR/c/'image.npy').resolve())
            assert doc['files'][key]==files[key]
        meta['prior_collect_s']=doc['collect_s']
    else:
        model.to(DEVICE)
        hook=[Moments(),Moments()]
        handles=[getattr(model.encoder5.layer,'conv'+str(j+1)).register_forward_hook(h.collect) for j,h in enumerate(hook)]
        for c in deep:
            snapshot()
            predict(model,image(data,c),(cpu,gpu),'G',grid)
            print('Moments',c,flush=True)
        for h in handles:h.remove()
        model.cpu()
        grams=[h.covariance() for h in hook]
    meta['collect_or_load_s']=time.perf_counter()-start
    start=time.perf_counter()
    v,meta['fit']=compressed(model,grams)
    meta['factor_s']=time.perf_counter()-start
    meta['factor_sha']=hashes(v)
    if y==2021:assert meta['factor_sha']==doc['factor_sha']['V']
    np.savez_compressed(out/'moments.npz',**{'conv'+str(j+1):g.numpy() for j,g in enumerate(grams)})
    meta['moments_sha']=prev.sha256(out/'moments.npz')
    meta['variants']={k:state(model if k=='O' else v) for k in ARMS}
    full=v.vit.stages[0]
    assert len(full)==2 and state(full)['parameters']==62976
    stages=dict(V=full,VI=torch.nn.Identity().eval(),VP4=Quarter(full,True).eval())
    def run(k):
        v.vit.stages[0]=full
        main,other=(model,v) if k=='O' else (v,model)
        other.cpu()
        main.to(DEVICE)
        assert state(main)==meta['variants'][k]
        if k!='O':main.vit.stages[0]=stages[k]
        assert state(main)['parameters']==meta['variants'][k]['parameters']-(62976 if k=='VI' else 0)
        assert not main.training and all(p.is_cuda and not p.requires_grad for p in main.parameters())
        return timed(lambda:predict(main,img,(cpu,gpu),'G',grid))
    rows={}
    start=time.perf_counter()
    for c in scan:
        snapshot()
        img=image(data,c)
        preds,dt={},{}
        for k in ['V','VI','VP4']:
            preds[k],dt[k]=run(k)
            dest=out/'calibration'/k/(c+'.npy')
            dest.parent.mkdir(exist_ok=True,parents=True)
            np.save(dest,preds[k],allow_pickle=False)
        rows[c]=dict(metrics={k:compare(preds['V'],preds['V'+k]) for k in ['I','P4']},timings=dt)
        print('Scan calibration',c,flush=True)
    meta['scan_s']=time.perf_counter()-start
    meta['lock_sha']=record(out,scan,rows)
    meta['started']=now()
    io.write_json(out/'protocol.json',meta)
    for i,c in enumerate(val):
        img=image(data,c)
        if i==0:
            for k in ARMS:run(k)
        orders=[order(i)]
        if c in meta['repeated']:orders.append(orders[0][::-1])
        rec=dict(case=c,before=snapshot(),orders=orders,runs=[],repeat_diff={},replay={})
        masks={}
        for seq in orders:
            result={}
            for k in seq:
                pred,result[k]=run(k)
                if k in masks:rec['repeat_diff'][k]=int(np.count_nonzero(masks[k]!=pred))
                else:masks[k]=pred
            rec['runs'].append(result)
        rec['after']=snapshot()
        for k,p in masks.items():io.save_prediction(p,info[c],out/k/(c+'.nii.gz'))
        io.write_json(out/'runs'/(c+'.json'),rec)
        print(i+1,c,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],rec['repeat_diff'],flush=True)
    assert meta['lock_sha']==prev.sha256(out/'selection.json')
    io.write_json(out/'complete.json',dict(cases=len(val),timings=(len(val)+len(meta['repeated']))*4,finished=now()))

if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        for y in ([2020,2021] if sys.argv[1]=='--check' else [int(Path(sys.argv[1]).parts[-3][-4:])]):
            main(sys.argv[1],y)
