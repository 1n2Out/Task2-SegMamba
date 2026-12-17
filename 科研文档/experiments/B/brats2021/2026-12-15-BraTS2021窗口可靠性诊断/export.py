"""Replay E2 unchanged, accumulate window probabilities separately, export WT risks."""
from pathlib import Path
import os
import sys
import json
import time
import numpy as np
import nibabel as nib
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-15-BraTS2021固定预算滑窗验证'))
import infer as prev
from train_brats2020 import predict_logits, logits_to_prediction

BASE = prev.ROOT/'analysis/2026-12-15-window-budget'


def maps(probs, grid, w, fused):
    """FP32 weighted mean and two-pass variance on the cropped volume."""
    device = probs[0].device
    shape = fused.shape[1:]
    weights = torch.zeros(shape,device=device)
    pbar = torch.zeros((4,*shape),device=device)
    count = torch.zeros(shape,device=device,dtype=torch.uint8)
    distance = torch.full(shape, float('inf'),device=device)
    v = (torch.arange(128,device=device,dtype=torch.float32)-63.5)**2
    radius = (v[:,None,None]+v[None,:,None]+v[None,None,:]).sqrt()
    slices = [tuple(slice(start,start+128) for start in xyz) for xyz in grid]
    assert len(slices)==len(probs)==8 and w.shape==(128,)*3
    for sl,p in zip(slices,probs):
        weights[sl] += w
        pbar[(slice(None),)+sl] += p*w
        count[sl] += 1
        distance[sl] = torch.minimum(distance[sl],radius)
    assert weights.min().item()>0
    pbar /= weights
    variance = torch.zeros_like(weights)
    for sl,p in zip(slices,probs):
        variance[sl] += ((p-pbar[(slice(None),)+sl])**2).sum(0)*w
    variance /= weights
    variance[count==1]=0
    logp = fused.log_softmax(dim=0)
    entropy = -(logp.exp()*logp).sum(0)
    return entropy,variance,distance,count


@torch.inference_mode()
def main(out):
    assert torch.cuda.device_count()==1 and not prev.snapshot()
    device=prev.DEVICE
    props=torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,device)
    original=json.loads((BASE/'protocol.json').read_text())
    assert prev.sha256(prev.CHECKPOINT)==prev.SHA==original['checkpoint_sha256']
    assert prev.sha256(Path(prev.__file__))==original['source_sha256']
    ck=torch.load(prev.CHECKPOINT,map_location='cpu',weights_only=True)
    cfg=prev.resolve_evaluation_config(ck['config'])
    assert cfg==original['config'] and ck['epoch']==100 and not any(cfg['modules'].values())
    model,surgery=prev.load_evaluation_model(ck['model'],ck['config'],cfg)
    assert surgery is None and sum(p.numel() for p in model.parameters())==67416196
    model.eval().to(device)
    del ck
    data=prev.data
    manifest=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    ids=manifest['splits']['val']
    assert len(ids)==len(set(ids))==187 and ids==original['cases']
    assert manifest['sha256']==cfg['manifest_sha256']
    engine=prev.SlidingWindowInferer(roi_size=cfg['patch_size'],sw_batch_size=1,overlap=.125,
        mode='gaussian',sw_device=device,device='cpu',cache_roi_weight_map=True)
    w=engine.roi_weight_map.to(device).float().squeeze()
    resume='--resume' in sys.argv
    if not resume:
        out.mkdir(exist_ok=False)
        (out/'maps').mkdir()
        (out/'scores').mkdir()
        (out/'registration.md').write_bytes(HERE.with_suffix('.md').read_bytes())
    meta=dict(split='val',cases=ids,manifest=manifest['sha256'],checkpoint=prev.SHA,
              epoch=100,torch=torch.__version__,cuda=torch.version.cuda,gpu=props.name,
              uuid=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),source=prev.sha256(Path(__file__)),
              registration=prev.sha256(out/'registration.md'),previous_script=original['source_sha256'],
              config=cfg,layout='flat indices, cropped ZXY, C contiguous',start=time.time())
    if resume:
        previous=json.loads((out/'protocol.json').read_text())
        for key in ('split','cases','manifest','checkpoint','epoch','torch','cuda','uuid','previous_script','registration','config','layout'):
            assert previous[key]==meta[key],key
        assert previous['source']==meta['source'] or previous['source']==prev.sha256(out/'export_initial.py')
        meta['reused']=[]
        for case in ids:
            record=out/'scores'/f'{case}.json'
            if not record.exists():
                break
            row=json.loads(record.read_text())
            assert row['case']==case and row['equal'] and row['windows']==8
            with np.load(out/'maps'/f'{case}.npz') as a:
                assert len(a['flat'])==row['WT'] and len(a['count'])==row['WT']
                for key in ('R2','R3','R4'):
                    assert abs(a[key].mean(dtype=np.float64)-row[key])<1e-12
            meta['reused'].append(case)
        assert len(meta['reused'])==len(list((out/'scores').glob('*.json')))
        prev.write_json(out/f'resume-{len(meta["reused"])}.json',meta)
        print('Reusing verified cases:',len(meta['reused']),flush=True)
    else:
        prev.write_json(out/'protocol.json',meta)
    print('Validated checkpoint and manifest',props.name,flush=True)
    for i,case in enumerate(ids,1):
        if resume and case in meta['reused']:
            continue
        prev.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][case],data.DEFAULT_DATA_ROOT)
        image=np.load(data.DEFAULT_CACHE_DIR/case/'image.npy',mmap_mode='r')
        image=torch.from_numpy(np.ascontiguousarray(np.moveaxis(image,1,0),dtype=np.float32))[None]
        box=prev.crop_box(image)
        x,u,y,v=box
        coords=prev.starts(box,engine)
        prior=json.loads((BASE/(case+'.json')).read_text())['runs']['E2']
        assert box==prior['box'] and coords==prior['grid']
        grid=[(z,a-x,b-y) for z,a,b in coords]
        crop=image[:,:,:,x:u,y:v]
        probs=[]
        def observe(window):
            logits=model(window)
            with torch.autocast('cuda',enabled=False):
                probs.append(logits[0].float().softmax(dim=0))
            return logits
        torch.cuda.reset_peak_memory_stats()
        tic=time.perf_counter()
        fused=predict_logits(observe,crop,engine)
        labels=logits_to_prediction(fused)
        risk=maps(probs,grid,w,fused[0].to(device).float())
        indices=np.flatnonzero(np.moveaxis(labels,-1,0).ravel()).astype(np.int32)
        assert indices.size>0
        idx=torch.as_tensor(indices,device=device,dtype=torch.long)
        arrays={name:value.flatten()[idx].cpu().numpy() for name,value in zip(('R2','R3','R4','count'),risk)}
        assert all(np.isfinite(a).all() for a in arrays.values())
        assert arrays['R3'].min()>=0 and arrays['R3'].max()<=.751
        assert arrays['R2'].min()>=0 and arrays['R2'].max()<=1.387
        seconds=time.perf_counter()-tic
        pred=np.zeros((240,240,155),dtype=np.uint8)
        pred[x:u,y:v]=labels
        ref=np.asanyarray(nib.load(BASE/'E2'/f'{case}.nii.gz').dataobj)
        assert np.array_equal(pred,ref),case
        row=dict(case=case,box=box,windows=len(probs),equal=True,WT=int(indices.size),
                 R1=int((labels==4).sum()),single=int((arrays['count']==1).sum()),
                 seconds=seconds,peak=torch.cuda.max_memory_allocated())
        for name in ('R2','R3','R4'):
            row[name]=float(arrays[name].mean(dtype=np.float64))
        np.savez(out/'maps'/f'{case}.npz',flat=indices,shape=np.array(fused.shape[2:]),**arrays)
        prev.write_json(out/'scores'/f'{case}.json',row)
        del risk,probs,fused,idx,crop,image
        print(i,case,'replay identical',round(seconds,3),flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
