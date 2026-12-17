"""Frozen BraTS2021 validation only. Same 18-window path as stage0-transfer."""
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from design import (HERE, QUARTER, PRIOR, OLD, ARMS, REPLAY, REG_SHA, CK_SHA, SPLIT_SHA, order)
from idle import available

sys.path.insert(0,str(QUARTER))
from validate_quarter import check_mapping, Quarter, predict, timed, prev, data as io
from brats2021 import data
DEVICE = prev.DEVICE
CHECKPOINT = Path('results/brats2021/segmamba-baseline/best.pth')


def now():
    return datetime.now(timezone.utc).isoformat()


def state(model):
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                state_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()))


def prepare():
    assert prev.sha256(HERE/'registration.txt')==REG_SHA
    check_mapping()
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==SPLIT_SHA and manifest['seed']==42
    ids = manifest['splits']['val']
    old = json.loads((PRIOR/'protocol.json').read_text())
    assert ids==old['cases'] and len(ids[::11])==17 and len(ids)==len(set(ids))==187
    info = {c:io.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][c],data.DEFAULT_DATA_ROOT)
            for c in ids}
    assert all(i['shape_xyz']==[240,240,155] and i['spacing_xyz_mm']==[1.]*3 for i in info.values())
    assert all((OLD/k/(c+'.nii.gz')).is_file() for c in ids for k in REPLAY.values())
    assert prev.sha256(CHECKPOINT)==CK_SHA
    ck = torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    models, entries, arms, counts, pruned = {}, {}, {}, {}, {}
    for key, p4, n in [('O','P4',67416196),('E','EP4',43528324)]:
        cfg = prev.resolve_evaluation_config(ck['config'])
        assert ck['epoch']==100 and cfg['manifest_sha256']==SPLIT_SHA and cfg['seed']==42
        assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1
        assert not cfg['smoke'] and not any(cfg['modules'].values())
        cfg['modules']['encoder5_projection_bypass'] = (key=='E')
        model,surgery = prev.load_evaluation_model(ck['model'],ck['config'],cfg)
        model.eval().requires_grad_(False)
        models[key] = model
        if key=='E':
            assert surgery['parent_loaded_strictly'] and surgery['optimizer_updates']==0
            assert surgery['retained_state_keys_exact']==289 and surgery['parameters_removed']==23887872
        else:
            assert surgery is None
        assert all(torch.equal(x,ck['model'][name]) for name,x in model.state_dict().items())
        entries[key] = dict(epoch=100,sha256=CK_SHA,path=str(CHECKPOINT),config=cfg,**state(model),
                            surgery=surgery,optimizer_updates=0,parent_loaded_strictly=True)
        layers = model.vit.stages[0]
        assert len(layers)==2 and all(l.mamba.nslices==64 and not l.direction_gate and
                                     not l.complementary_scan for l in layers)
        for arm, stage in [(key,layers),(p4,Quarter(layers,True).eval())]:
            arms[arm] = (key,stage)
            model.vit.stages[0] = stage
            counts[arm] = state(model)
            assert counts[arm]==dict(parameters=n,state_bytes=n*4)
        skip = 'I' if key=='O' else 'EI'
        stage = torch.nn.Identity().eval()
        arms[skip] = (key,stage)
        model.vit.stages[0] = stage
        pruned[skip] = state(model)
        assert pruned[skip]['parameters']==n-62976 and pruned[skip]['state_bytes']==4*(n-62976)
        model.vit.stages[0] = layers
        counts[skip] = state(model)
    print('CPU checked',len(ids),counts,entries['E']['surgery'],flush=True)
    return ids,info,old,models,entries,arms,counts,pruned


def sources():
    paths = [Path(__file__),HERE/'design.py', HERE/'idle.py', HERE/'guard.py', HERE/'registration.txt',
             PRIOR/'protocol.json',PRIOR/'groups.json',Path(io.__file__),Path(data.__file__),
             Path('train_brats2020.py'),Path('evaluate_brats2020.py'),
             Path('model_segmamba/experiment.py'),Path('model_segmamba/segmamba.py'),
             Path('model_segmamba/projection.py'),Path('monai/networks/blocks/dynunet_block.py'),
             Path('monai/inferers/inferer.py'),Path('monai/inferers/utils.py')]
    for name in ['quarter','validate_quarter','validate_residual','sequence','run','pilot',
                 'benchmark','infer_transfer','infer','mamba_ssm.modules.mamba_simple']:
        paths.append(Path(sys.modules[name].__file__))
    return {str(p.resolve()):prev.sha256(p) for p in paths}


@torch.inference_mode()
def main(out):
    ids,info,old,models,entries,arms,counts,pruned = prepare()
    files = sources()
    if out=='--check':
        print('Sources checked',len(files))
        return
    out = Path(out)
    assert not out.exists()
    assert torch.cuda.device_count()==1
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    initial = prev.snapshot()
    assert uuid in available()[0], 'Busy GPU'
    allowed = {os.getpid()} | {int(r.split(',')[0]) for r in initial.splitlines()}

    def snapshot():
        snap = prev.snapshot()
        if any(int(r.split(',')[0]) not in allowed for r in snap.splitlines()):
            raise RuntimeError('GPU no longer idle, stopping. '+snap)
        return snap

    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,DEVICE)
    cpu,gpu = [prev.make_inferer(entries['O']['config'],DEVICE) for _ in range(2)]
    gpu.device = DEVICE
    gpu.with_coord = True
    grid = prev.starts([0,240,0,240],cpu)
    assert grid==old['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert gpu.mode=='gaussian' and gpu.overlap==.5 and gpu.sw_batch_size==1
    driver = subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=driver_version',
                                      '--format=csv,noheader'],text=True).strip()
    meta = dict(initial=initial,util=0,split='val',manifest=SPLIT_SHA,cases=ids,val=ids,timed=ids,
                repeated=ids[::11],methods=ARMS,grid=grid,
                original=entries['O'],E=entries['E'],variants=counts,pruned=pruned,registration=REG_SHA,files=files,
                gpu=props.name,uuid=uuid,pid=os.getpid(),driver=driver,
                python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),monai=prev.monai.__version__,
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                threads=torch.get_num_threads(),started=now(),warmup=1,
                scope='synchronized FP32 CPU volume to XYZ labels, FP16 AMP, GPU Gaussian FP32 accumulation',
                stage0_parameters=state(arms['O'][1]),resident='one full model on GPU per arm, including skipped stage weights')
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    print('START',meta['started'],uuid,props.name,flush=True)

    def activate(k):
        key,stage = arms[k]
        model = models[key]
        other = models['O' if key=='E' else 'E']
        for parent in models:
            models[parent].vit.stages[0] = arms[parent][1]
        other.cpu()
        model.to(DEVICE)
        assert state(model)==counts[k]
        model.vit.stages[0] = stage
        assert state(model)==pruned.get(k,counts[k])
        assert all(not x.is_cuda for x in list(other.parameters())+list(other.buffers()))
        assert not model.training and all(x.is_cuda and not x.requires_grad for x in model.parameters())
        return model

    for i,c in enumerate(ids):
        img = np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
        assert tuple(image.shape)==(1,4,155,240,240)
        def run():
            return predict(model,image,(cpu,gpu),'G',grid)
        if not i:
            for k in ARMS:
                snapshot()
                model = activate(k)
                run()
            torch.cuda.synchronize()
            print('Warmup complete',now(),flush=True)
        orders = [order(i)]
        if c in meta['repeated']:
            orders.append(order(i)[::-1])
        rec = dict(case=c,orders=orders,before=snapshot(),runs=[],repeat_diff={},replay={})
        masks = {}
        for sequence in orders:
            trial = {}
            for k in sequence:
                model = activate(k)
                pred,trial[k] = timed(run)
                if k in masks:
                    rec['repeat_diff'][k] = int(np.count_nonzero(masks[k]!=pred))
                else:
                    masks[k] = pred
            rec['runs'].append(trial)
        rec['after'] = snapshot()
        for k,pred in masks.items():
            if k in REPLAY:
                ref = np.asarray(nib.load(OLD/REPLAY[k]/(c+'.nii.gz')).dataobj)
                rec['replay'][k] = int(np.count_nonzero(ref!=pred))
            io.save_prediction(pred,info[c],out/k/(c+'.nii.gz'))
        data.write_json(out/'runs'/(c+'.json'),rec)
        print(i+1,c,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],
              rec['repeat_diff'],rec['replay'],now(),flush=True)
    data.write_json(out/'complete.json',dict(finished=now(),cases=len(ids),
                    timings=(len(ids)+len(meta['repeated']))*len(ARMS)))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(sys.argv[1])
