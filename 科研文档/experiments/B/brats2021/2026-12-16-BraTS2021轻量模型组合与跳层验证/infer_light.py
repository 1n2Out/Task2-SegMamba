"""Paired BraTS2021 validation, original and three frozen lightweight arms."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / '2026-12-16-BraTS2021首级共享更新与跳层验证'
sys.path.insert(0,str(PRIOR))
from infer_2021 import (load_parent, state, validation_data, prev, now, DEVICE, Quarter,
                        io, data, timed, predict, SPLIT_SHA, sources as prior_sources)

REG_SHA = 'bfd285e241b6afe70a7180d1fe9dbbdd6294729c8014176b6d49fe886c4dca0b'
LIGHT_SHA = 'a7a97e91cf43ba87caaf80f3c397efcf385d39824f6cdedfd153f0ad5f611ed8'
LIGHT = Path('results/brats2021/segmamba-lightweight-decoder2/best.pth')
ARMS = ['O','A','AB','AI']


def order(i):
    return [ARMS[(i+j)%4] for j in (0,1,3,2)]


def load_light():
    assert prev.sha256(LIGHT)==LIGHT_SHA
    ck = torch.load(LIGHT,map_location='cpu',weights_only=True)
    cfg = prev.resolve_evaluation_config(ck['config'])
    assert ck['epoch']==100 and cfg['manifest_sha256']==SPLIT_SHA and cfg['seed']==42
    assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1 and not cfg['smoke']
    assert cfg['modules']['lightweight_decoder2'] and sum(cfg['modules'].values())==1
    cfg['modules']['encoder5_projection_bypass'] = True
    model,surgery = prev.load_evaluation_model(ck['model'],ck['config'],cfg)
    assert surgery['parent_loaded_strictly'] and surgery['optimizer_updates']==0
    assert surgery['parameters_before']==67215172 and surgery['parameters_after']==43327300
    assert surgery['retained_state_keys_exact']==288
    model.eval().requires_grad_(False)
    rec = dict(epoch=100,sha256=LIGHT_SHA,path=str(LIGHT),config=cfg,**state(model),
               surgery=surgery,optimizer_updates=0,parent_loaded_strictly=True)
    assert rec['parameters']==43327300 and rec['state_bytes']==173309200
    return model,rec


def variants(light):
    layers = light.vit.stages[0]
    assert len(layers)==2 and all(l.mamba.nslices==64 and not l.direction_gate
                                  and not l.complementary_scan for l in layers)
    stages = dict(A=layers, AB=Quarter(layers,True).eval(), AI=torch.nn.Identity().eval())
    counts = {}
    for k,stage in stages.items():
        light.vit.stages[0] = stage
        counts[k] = state(light)
    light.vit.stages[0] = layers
    assert counts['A']==counts['AB']==state(light)
    for k,v in state(layers).items():
        assert counts['A'][k]-counts['AI'][k]==v
    return stages,counts


def sources():
    files = prior_sources()
    files.pop(str(PRIOR/'registration.txt'))
    for p in (Path(__file__), HERE/'registration.txt', HERE/'groups.json'):
        files[str(p)] = prev.sha256(p)
    return files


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
    groups = json.loads((HERE/'groups.json').read_text())
    repeated = ids[::11][:16]
    assert groups['manifest']==SPLIT_SHA and groups['val']==ids and groups['repeated']==repeated
    assert Counter(order(ids.index(c))[0] for c in repeated)==Counter({k:4 for k in ARMS})
    original,o_rec = load_parent()
    light,a_rec = load_light()
    stages,counts = variants(light)
    counts = dict(O=state(original),**counts)
    cpu,gpu = [prev.make_inferer(o_rec['config'],DEVICE) for _ in range(2)]
    gpu.device = DEVICE
    gpu.with_coord = True
    grid = prev.starts([0,240,0,240],cpu)
    assert grid==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert gpu.mode=='gaussian' and gpu.overlap==.5 and gpu.sw_batch_size==1
    meta = dict(initial=initial,util=int(util),split='val',manifest=SPLIT_SHA,
                cases=ids,val=ids,timed=ids,repeated=repeated,methods=ARMS,grid=grid,
                original=o_rec,A=a_rec,variants=counts,registration=REG_SHA,files=sources(),
                gpu=props.name,uuid=uuid,pid=os.getpid(),driver=driver,
                python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),monai=prev.monai.__version__,
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                threads=torch.get_num_threads(),started=now(),warmup=1,
                scope='synchronized FP32 CPU volume to XYZ labels, FP16 AMP, GPU Gaussian FP32 accumulation',
                stage0_parameters=state(stages['A']),
                resident='one full parent on GPU per arm, O for O and complete A for A/AB/AI')
    out.mkdir(parents=True,exist_ok=False)
    data.write_json(out/'protocol.json',meta)
    print('START',meta['started'],counts,flush=True)

    def activate(arm):
        # Restore first so even an inactive stage in AI moves with the complete parent.
        light.vit.stages[0] = stages['A']
        model,other = (original,light) if arm=='O' else (light,original)
        other.cpu()
        model.to(DEVICE)
        assert all(not x.is_cuda for x in list(other.parameters())+list(other.buffers()))
        assert not model.training and all(x.is_cuda and not x.requires_grad for x in model.parameters())
        if model is light:
            light.vit.stages[0] = stages[arm]
        return model

    for i,c in enumerate(ids):
        img = np.load(data.DEFAULT_CACHE_DIR/c/'image.npy',mmap_mode='r',allow_pickle=False)
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,1,0),dtype=np.float32))[None]
        assert tuple(image.shape)==(1,4,155,240,240)
        def run():
            return predict(model,image,(cpu,gpu),'G',grid)
        if not i:
            for k in ARMS:
                model = activate(k)
                run()
            torch.cuda.synchronize()
            print('Warmup complete',now(),flush=True)
        orders = [order(i)]
        if c in repeated:
            orders.append(order(i)[::-1])
        rec = dict(case=c,orders=orders,before=prev.snapshot(),runs=[],repeat_diff={})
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
        rec['after'] = prev.snapshot()
        for k,pred in masks.items():
            io.save_prediction(pred,metadata[c],out/k/(c+'.nii.gz'))
        data.write_json(out/'runs'/(c+'.json'),rec)
        print(i+1,c,[round(rec['runs'][0][k]['seconds'],3) for k in ARMS],
              rec['repeat_diff'],now(),flush=True)
    data.write_json(out/'complete.json',dict(finished=now(),cases=len(ids),
                    timings=(len(ids)+len(repeated))*len(ARMS)))
    print('COMPLETE',now(),flush=True)


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
