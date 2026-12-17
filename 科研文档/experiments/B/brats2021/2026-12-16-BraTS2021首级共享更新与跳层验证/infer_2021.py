"""Registered BraTS2021 validation only. Run in SegMamba with one visible GPU."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BRATS20 = HERE.parent.parent / 'brats2020'
sys.path.insert(0, str(BRATS20 / '2026-12-16-BraTS2020首级四分之一序列验证'))
sys.path.insert(0, str(BRATS20 / '2026-12-16-BraTS2020跨窗共享冻结验证'))
from quarter import Quarter
from run import DEVICE, predict, timed, prev
from brats2021 import data
from brats2020 import data as io

ARMS = ['G','P4','D4','I']
CHECKPOINT = Path('results/brats2021/segmamba-baseline/best.pth')
CK_SHA = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
REG_SHA = '31312f807fc3424b6fa0f318d611b159da43b644e2efd41dc7fe0ef06073347e'
SPLIT_SHA = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'


def now():
    return datetime.now(timezone.utc).isoformat()


def order(i):
    return [ARMS[(i+j)%4] for j in (0,1,3,2)]


def state(model):
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                state_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()))


def load_parent():
    assert prev.sha256(CHECKPOINT)==CK_SHA
    ckpt = torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    cfg = prev.resolve_evaluation_config(ckpt['config'])
    assert ckpt['epoch']==100 and cfg['manifest_sha256']==SPLIT_SHA and cfg['seed']==42
    assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1
    assert not cfg['smoke'] and not any(cfg['modules'].values())
    model,surgery = prev.load_evaluation_model(ckpt['model'],ckpt['config'],cfg)
    assert surgery is None
    model.eval().requires_grad_(False)
    original = dict(epoch=100,sha256=CK_SHA,path=str(CHECKPOINT),config=cfg,**state(model),
                    surgery=None,optimizer_updates=0,parent_loaded_strictly=True)
    assert original['parameters']==67416196 and original['state_bytes']==269664784
    return model,original


def stages(model):
    # Keep the same parent resident for every timing, including the bypass.
    layers = model.vit.stages[0]
    assert len(layers)==2 and all(x.mamba.nslices==64 and not x.direction_gate
                                  and not x.complementary_scan for x in layers)
    variants = dict(G=layers, P4=Quarter(layers,True).eval(),
                    D4=Quarter(layers,False).eval(), I=torch.nn.Identity().eval())
    counts = {}
    for arm,stage in variants.items():
        model.vit.stages[0] = stage
        counts[arm] = state(model)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
    model.vit.stages[0] = layers
    assert counts['G']==counts['P4']==counts['D4']==state(model)
    for k,v in state(layers).items():
        assert counts['G'][k]-counts['I'][k]==v
    return variants,counts


def validation_data():
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert manifest['sha256']==SPLIT_SHA and manifest['seed']==42
    ids = manifest['splits']['val']
    assert len(ids)==len(set(ids))==187 and len(ids[::12])==16
    metadata = {c:io.check_cache(data.DEFAULT_CACHE_DIR,manifest['cases'][c],data.DEFAULT_DATA_ROOT)
                for c in ids}
    assert all(v['shape_xyz']==[240,240,155] and v['spacing_xyz_mm']==[1.,1.,1.]
               for v in metadata.values())
    return ids,metadata


def sources():
    paths = [Path(__file__),HERE/'registration.txt',Path('train_brats2020.py'),
             Path('evaluate_brats2020.py'),Path(io.__file__),Path(data.__file__),
             Path('model_segmamba/experiment.py'),Path('model_segmamba/segmamba.py'),
             Path('model_segmamba/projection.py'),Path('monai/networks/blocks/dynunet_block.py'),
             Path('monai/inferers/inferer.py'),Path('monai/inferers/utils.py')]
    for name in ['quarter','run','pilot','benchmark','infer_transfer','infer',
                 'mamba_ssm.modules.mamba_simple']:
        paths.append(Path(sys.modules[name].__file__))
    return {str(path):prev.sha256(path) for path in paths}


@torch.inference_mode()
def main(out):
    assert prev.sha256(HERE/'registration.txt')==REG_SHA
    assert torch.cuda.device_count()==1
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    initial = prev.snapshot()
    driver,util = subprocess.check_output(['nvidia-smi','-i',uuid,
        '--query-gpu=driver_version,utilization.gpu','--format=csv,noheader,nounits'],
        text=True).strip().split(', ')
    print('Preflight',uuid,initial,util,flush=True)
    assert int(util)==0 and sum(int(r.split(',')[1].split()[0]) for r in initial.splitlines())<1024
    props = torch.cuda.get_device_properties(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,DEVICE)
    ids,metadata = validation_data()
    model,original = load_parent()
    model.to(DEVICE)
    variants,counts = stages(model)
    cpu,gpu = [prev.make_inferer(original['config'],DEVICE) for _ in range(2)]
    gpu.device = DEVICE
    gpu.with_coord = True
    grid = prev.starts([0,240,0,240],cpu)
    assert grid==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert gpu.mode=='gaussian' and gpu.overlap==.5 and gpu.sw_batch_size==1
    meta = dict(initial=initial,util=int(util),split='val',manifest=SPLIT_SHA,
                cases=ids,val=ids,timed=ids,repeated=ids[::12],methods=ARMS,grid=grid,
                original=original,variants=counts,registration=REG_SHA,files=sources(),
                gpu=props.name,uuid=uuid,pid=os.getpid(),driver=driver,
                python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),monai=prev.monai.__version__,
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                threads=torch.get_num_threads(),started=now(),warmup=1,
                scope='synchronized FP32 CPU volume to XYZ labels, FP16 AMP, GPU Gaussian FP32 accumulation',
                stage0_parameters=state(variants['G']),resident='one complete frozen parent in all arms')
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    print('START',meta['started'],counts,flush=True)

    for i,c in enumerate(ids):
        img = np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
        assert tuple(image.shape)==(1,4,155,240,240)
        def run():
            return predict(model,image,(cpu,gpu),'G',grid)
        if not i:
            for k in ARMS:
                model.vit.stages[0] = variants[k]
                run()
            torch.cuda.synchronize()
            print('Warmup complete',now(),flush=True)
        orders = [order(i)]
        if c in meta['repeated']:
            orders.append(order(i)[::-1])
        rec = dict(case=c,orders=orders,before=prev.snapshot(),runs=[],repeat_diff={})
        masks = {}
        for sequence in orders:
            trial = {}
            for k in sequence:
                model.vit.stages[0] = variants[k]
                pred,trial[k] = timed(run)
                if k in masks:
                    rec['repeat_diff'][k] = int(np.count_nonzero(masks[k]!=pred))
                else:
                    masks[k] = pred
            rec['runs'].append(trial)
        rec['after'] = prev.snapshot()
        for k,pred in masks.items():
            io.save_prediction(pred,metadata[c],out/k/(c+'.nii.gz'))
        data.write_json(out/'runs'/(c+'.json'),rec)
        print(i+1,c,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],
              rec['repeat_diff'],now(),flush=True)
    data.write_json(out/'complete.json',dict(finished=now(),cases=len(ids),
                    timings=(len(ids)+len(meta['repeated']))*len(ARMS)))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
