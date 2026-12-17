"""Frozen forward pass for activation moments and small validation stress test."""
import copy,hashlib,json,os,sys,time,subprocess
from pathlib import Path
import torch,numpy as np
from design import ARMS,HERE,PRIOR,REG_SHA,order
from subspace import split,Moments
from idle import available
sys.path.insert(0,str(PRIOR))
import infer_2021 as old
from infer_2021 import DEVICE,prev,data,io,timed,predict,state,now
from model_segmamba.projection import apply_encoder5_projection_bypass

def image(c):
    img=np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
    v=torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
    assert tuple(v.shape)==(1,4,155,240,240) and torch.isfinite(v).all()
    return v

def load():
    assert prev.sha256(HERE/'registration.txt')==REG_SHA
    manifest=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==old.SPLIT_SHA
    groups=json.loads((PRIOR/'groups.json').read_text())
    assert groups['val']==manifest['splits']['val']
    cal=manifest['splits']['train'][::110]
    neg=set(groups['val'])-set(groups['positive'])
    val=sorted(list(neg)+groups['positive'][::12])
    assert len(set(cal))==8 and len(set(val))==22 and len(neg)==6 and not set(cal)&set(val)
    info={c:io.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][c],data.DEFAULT_DATA_ROOT) for c in val}
    for c in cal:
        meta=json.loads((data.DEFAULT_CACHE_DIR/c/'metadata.json').read_text())
        assert meta['case_id']==c and meta['shape_xyz']==[240,240,155]
    model,original=old.load_parent()
    variants=dict(O=model,E=copy.deepcopy(model))
    surgery=apply_encoder5_projection_bypass(variants['E'])
    variants['E'].eval()
    assert surgery['parameters_removed']==23887872
    return cal,val,variants,original,info

def build(variants,grams):
    detail={}
    for k in ['W','V','C']:
        m=variants[k]=copy.deepcopy(variants['O'])
        layer=m.encoder5.layer
        detail[k]=[]
        for j,(r,gram) in enumerate(zip([96,112],grams),1):
            name='conv'+str(j)
            mod,rec=split(getattr(layer,name).conv,gram,r,getattr(layer,'norm'+str(j)).eps,k)
            setattr(layer,name,mod)
            detail[k].append(rec)
        m.eval().requires_grad_(False)
        assert state(m)['parameters']==43528324+96*(384*27+768)+112*(768*27+768)
        for key,tensor in m.state_dict().items():
            if not key.startswith(('encoder5.layer.conv1.','encoder5.layer.conv2.')):
                assert torch.equal(tensor,variants['O'].state_dict()[key])
    return detail


@torch.inference_mode()
def main(out):
    cal,val,models,orig,info=load()
    print('Validated',cal,val,flush=True)
    if out=='--check':
        build(models,[torch.eye(768,dtype=torch.float64)]*2)
        print('Checked',state(models['C']))
        return
    out=Path(out)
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
              HERE/'subspace.py',PRIOR/'groups.json']+[data.DEFAULT_CACHE_DIR/c/'image.npy' for c in cal]:
        files[str(p.resolve())]=prev.sha256(p)
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(start=now(),methods=ARMS,manifest=old.SPLIT_SHA,split='val',cases=val,calibration=cal,
              repeated=val[::7],original=orig,files=files,grid=grid,gpu=props.name,uuid=uuid,initial=initial,
              pid=os.getpid(),threads=torch.get_num_threads(),registration=REG_SHA,torch=torch.__version__,
              cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),python=sys.version,monai=prev.monai.__version__,
              driver=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=driver_version',
                  '--format=csv,noheader'],text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    start=time.perf_counter()
    model=models['O'].to(DEVICE)
    hook=[Moments(),Moments()]
    handles=[getattr(model.encoder5.layer,'conv'+str(j+1)).register_forward_hook(h.collect) for j,h in enumerate(hook)]
    for c in cal:
        snapshot()
        predict(model,image(c),(cpu,gpu),'G',grid)
        print('Moments',c,flush=True)
    for h in handles:
        h.remove()
    model.cpu()
    grams=[h.covariance() for h in hook]
    meta['collect_s']=time.perf_counter()-start
    start=time.perf_counter()
    meta['fit']=build(models,grams)
    meta['factor_s']=time.perf_counter()-start
    meta['variants']={k:state(v) for k,v in models.items()}
    meta['variants']['CI']=meta['variants']['C']
    np.savez_compressed(out/'moments.npz',**{'conv'+str(j+1):g.numpy() for j,g in enumerate(grams)})
    meta['moments_sha']=prev.sha256(out/'moments.npz')
    meta['factor_sha']={k:{n:hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
        for n,t in models[k].encoder5.layer.state_dict().items()} for k in ['W','V','C']}
    data.write_json(out/'protocol.json',meta)
    print('Calibrated',meta['fit'],flush=True)
    prev_key=None
    full=models['C'].vit.stages[0]
    skip=torch.nn.Identity().eval()
    def run(k):
        nonlocal prev_key
        models['C'].vit.stages[0]=full
        key='C' if k=='CI' else k
        if prev_key and prev_key!=key:
            models[prev_key].cpu()
        net=models[key].to(DEVICE)
        prev_key=key
        assert state(net)==meta['variants'][k]
        assert all(p.is_cuda and not p.requires_grad for p in net.parameters())
        assert not net.training
        if k=='CI':
            net.vit.stages[0]=skip
            assert state(net)['parameters']==meta['variants'][k]['parameters']-62976
        return timed(lambda:predict(net,img,(cpu,gpu),'G',grid))
    for i,c in enumerate(val):
        img=image(c)
        if i==0:
            for k in ARMS:
                run(k)
        orders=[order(i)]
        if c in meta['repeated']:
            orders.append(orders[0][::-1])
        rec=dict(case=c,before=snapshot(),orders=orders,runs=[],repeat_diff={},replay={})
        masks={}
        for seq in orders:
            result={}
            for k in seq:
                pred,result[k]=run(k)
                if k in masks:
                    rec['repeat_diff'][k]=int(np.count_nonzero(masks[k]!=pred))
                else:
                    masks[k]=pred
            rec['runs'].append(result)
        rec['after']=snapshot()
        for k,p in masks.items():
            io.save_prediction(p,info[c],out/k/(c+'.nii.gz'))
        data.write_json(out/'runs'/(c+'.json'),rec)
        print(i+1,c,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],rec['repeat_diff'],flush=True)
    data.write_json(out/'complete.json',dict(cases=len(val),timings=156,finished=now()))

if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(sys.argv[1])
