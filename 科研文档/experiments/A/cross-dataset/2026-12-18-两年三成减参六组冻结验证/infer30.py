"""Fresh whole-volume predictions. A shared, throttled run has no timing endpoints."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from study import ARMS,HERE,ROOT,REG,order,sha
from prepare import prepare,v,model_sha


def smi(uuid,field):
    return subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu='+field,
                                    '--format=csv,noheader,nounits'],text=True).strip()


@torch.inference_mode()
def main(out):
    assert not out.exists() and re.fullmatch(r'results/brats202[01]/analysis/20\d\d-\d\d-\d\d-p01c-budget30(-quality)?(-r\d+)?',str(out))
    start = time.monotonic()
    year = int(out.parts[-3][-4:])
    quality = '-quality' in out.name
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    delay = 0.45 if quality else 0.
    assert torch.cuda.device_count()==1 and uuid.startswith('GPU-')
    allowed = {str(os.getpid())}|set(os.environ.get('IDLE_CONTEXTS','').split(','))
    def snapshot():
        s = v.prev.snapshot()
        if not quality:
            assert {x.split(',')[0] for x in s.splitlines()}<=allowed,s
        else:
            assert int(smi(uuid,'memory.free'))>=8192
        return s
    initial = snapshot()
    props = torch.cuda.get_device_properties(v.DEVICE)
    cap = 5 if quality else 8
    torch.cuda.set_per_process_memory_fraction(cap*2**30/props.total_memory,v.DEVICE)
    data,info,models,m = prepare(year)
    cpu,gpu = [v.prev.make_inferer(m['original']['config'],v.DEVICE) for _ in range(2)]
    gpu.device,gpu.with_coord = v.DEVICE,True
    grid = v.prev.starts([0,240,0,240],cpu)
    assert grid==m['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert gpu.mode=='gaussian' and gpu.overlap==.5 and gpu.sw_batch_size==1
    assert gpu.roi_size==[128]*3 or tuple(gpu.roi_size)==(128,)*3
    assert m['registration']==REG
    if quality:
        m['repeated']=[]
        def yield_window(net,args,out):
            torch.cuda.synchronize()
            time.sleep(delay)
        for net in models.values():
            net.out.register_forward_hook(yield_window)
    for p in [HERE/'infer30.py',HERE/'launch.py']:
        m['files'][str(p.relative_to(ROOT))]=sha(p)
    m.update(start=v.now(),mode='quality' if quality else 'formal',run=out.name,
             uuid=uuid,gpu=props.name,driver=smi(uuid,'driver_version'),pid=os.getpid(),
             initial=initial,allocator_cap_gib=cap,delay_s_per_window=delay,warmup=1,
             cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
             precision='FP16 autocast, FP32 Gaussian accumulation',tta=False,postprocessing=False)
    out.mkdir(parents=True,exist_ok=False)
    write = v.io.write_json
    write(out/'protocol.json',m)
    current = None
    def run(k):
        nonlocal current
        if current is not None and current!=k:
            models[current].cpu()
        current = k
        net = models[k].to(v.DEVICE)
        assert all(p.is_cuda and not p.requires_grad for p in net.parameters())
        assert not net.training and v.state(net)['parameters']==m['variants'][k]['parameters']
        if quality:
            assert torch.cuda.mem_get_info()[0]>8*2**30
        pred,stats = v.timed(lambda:v.predict(net,img,(cpu,gpu),'G',grid))
        if quality:
            del stats['seconds']
        return pred,stats
    def stop_requested():
        if quality and Path(str(out)+'.stop').is_file():
            write(out/'interrupted.json',dict(reason='yield to formal run',finished=v.now(),
                  elapsed_s=time.monotonic()-start,completed=len(list((out/'runs').glob('*.json')))))
            raise SystemExit(0)
    warm = {}
    for i,c in enumerate(m['cases']):
        stop_requested()
        img = v.image(data,c)
        img_sha = sha(data.DEFAULT_CACHE_DIR/c/'image.npy')
        if i==0:
            for k in ARMS:
                stop_requested()
                _,warm[k] = run(k)
                print('warm',k,warm[k],flush=True)
            write(out/'warmup.json',warm)
        orders = [order(i)]
        if c in m['repeated']:
            orders.append(orders[0][::-1])
        rec = dict(case=c,before=snapshot(),orders=orders,runs=[],repeat_diff={},image_sha256=img_sha)
        masks = {}
        for sequence in orders:
            result = {}
            for k in sequence:
                stop_requested()
                pred,result[k] = run(k)
                if k in masks:
                    rec['repeat_diff'][k]=int(np.count_nonzero(masks[k]!=pred))
                else:
                    masks[k]=pred
            rec['runs'].append(result)
        rec['after']=snapshot()
        for k,p in masks.items():
            v.io.save_prediction(p,info[c],out/k/(c+'.nii.gz'))
        write(out/'runs'/(c+'.json'),rec)
        print(v.now(),i+1,c,[] if quality else [round(rec['runs'][0][k]['seconds'],3) for k in ARMS],
              rec['repeat_diff'],flush=True)
    models[current].cpu()
    for k,net in models.items():
        assert model_sha(net)==m['variants'][k]['tensors_sha256']
    write(out/'complete.json',dict(cases=len(m['cases']),timings=0 if quality else
          (len(m['cases'])+len(m['repeated']))*len(ARMS),finished=v.now(),elapsed_s=time.monotonic()-start,
          protocol_sha256=sha(out/'protocol.json'),final_hashes_verified=True))
    print('Complete',out,flush=True)


if __name__=='__main__':
    with v.prev.configure_cpu_threads(4):
        main(Path(sys.argv[1]))
