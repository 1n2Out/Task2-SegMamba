"""P0-1a. Run from SegMamba; provide a single CUDA UUID via CUDA_VISIBLE_DEVICES."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
VSCAN = HERE.parents[2] / 'B/cross-dataset/2026-12-17-深层特征分解与首级选择两年验证'
REG = '73eeac091d0d648dfa2183ebd8cbf3397a04990a092fe5cfe9a398f416868a49'
BLOCKS = ['encoder5.layer','encoder4.layer','decoder5.conv_block','decoder4.conv_block']
KEYS = [b+'.conv'+n+'.conv' for b in BLOCKS for n in ('1','2')]
GRID = [[d,h,w] for d in (0,27) for h in (0,64,112) for w in (0,64,112)]
sys.path.insert(0, str(ROOT))
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var] = '4'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hwh-mpl-p01a')
import numpy as np
import torch
from torch import nn
from model_segmamba.experiment import build_segmamba_model


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def table(path,rows):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(y):
    reg = HERE/'registration.txt'
    assert sha(reg)==REG
    prior = VSCAN/str(y)/'protocol.json'
    assert sha(prior)=={s.split('  ')[1]:s.split('  ')[0] for s in
                        (VSCAN/'review.sha256').read_text().splitlines()}[str(y)+'/protocol.json']
    doc = json.loads(prior.read_text())
    manifest = ROOT.parent/f'datasets/BraTS{y}/split_seed42.json'
    split = json.loads(manifest.read_text())
    assert split.pop('sha256')==doc['manifest']==hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()
    train = split['splits']['train']
    ids = train[::math.ceil(len(train)/8)]
    assert len(ids)==8 and ids==doc['calibration'] and ' '.join(ids) in reg.read_text()
    assert split['seed']==42 and GRID==doc['grid']
    images = [ROOT.parent/f'datasets/cache/BraTS{y}'/c/'image.npy' for c in ids]
    files = {str(p):sha(p) for p in images}
    assert all(doc['files'][k]==v for k,v in files.items())
    return doc,files


def parent(y,doc):
    ck = ROOT/f'results/brats{y}/segmamba-baseline/best.pth'
    assert sha(ck)==doc['original']['sha256'] and doc['original']['sha256'] in (HERE/'registration.txt').read_text()
    checkpoint = torch.load(ck,map_location='cpu',weights_only=True)
    cfg = checkpoint['config']
    assert checkpoint['epoch']==100 and cfg['seed']==42 and cfg['manifest_sha256']==doc['manifest']
    assert not any(cfg.get('modules',{}).values()) and not cfg['smoke']
    net = build_segmamba_model(cfg)
    net.load_state_dict(checkpoint['model'],strict=True)
    assert sum(p.numel() for p in net.parameters())==67416196
    return net.eval().requires_grad_(False)


def inventory(model,shapes):
    rows = []
    for key,module in model.named_modules():
        n = sum(p.numel() for p in module.parameters(recurse=False))
        if n==0:
            continue
        eligible = key in KEYS
        reason = 'deep residual' if eligible else 'outside deep blocks'
        if not isinstance(module,nn.Conv3d) or module.kernel_size!=(3,3,3):
            reason = 'not 3x3x3 Conv3d'
        if eligible:
            assert module.bias is None and module.groups==1 and module.stride==(1,1,1)
            assert module.padding==module.dilation==(1,1,1)
            assert n==27*module.in_channels*module.out_channels
        shape = shapes.get(key,'')
        if not shape and key.startswith('vit.stages.'):
            # Fused Mamba uses linear/conv weights directly without calling submodule.forward.
            shape = 'stage grid '+str(64>>int(key.split('.')[2]))+'^3'
        rows.append(dict(layer=key,kind=type(module).__name__,parameters=n,share_pct=100*n/67416196,
                         output=shape,candidate=int(eligible),reason=reason,
                         cin=getattr(module,'in_channels',''),cout=getattr(module,'out_channels','')))
    assert sum(x['parameters'] for x in rows)==67416196
    assert {r['layer'] for r in rows if r['candidate']}==set(KEYS)
    return rows


def query(uuid):
    out = subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,memory.free,utilization.gpu,driver_version',
                                   '--format=csv,noheader,nounits'],text=True)
    u,name,free,util,driver = [s.strip() for s in out.split(',')]
    assert u==uuid and int(free)>12288, out
    return dict(uuid=u,name=name,free_mib=int(free),load=int(util),driver=driver)


@torch.inference_mode()
def collect(y,suffix,delay):
    doc,files = inputs(y)
    net = parent(y,doc)
    print('Inputs verified',y,doc['calibration'],flush=True)
    if delay is None:
        return
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    initial = query(uuid)
    assert torch.cuda.device_count()==1
    out = ROOT/f'results/brats{y}/analysis/2026-12-18-p01a-spectrum{suffix}'
    out.mkdir(exist_ok=False)
    sources = [Path(__file__).resolve(),HERE/'registration.txt',ROOT/'model_segmamba/segmamba.py',
               ROOT/'model_segmamba/experiment.py',ROOT/'monai/networks/blocks/dynunet_block.py',
               ROOT/'monai/networks/blocks/unetr_block.py',VSCAN/str(y)/'protocol.json']
    meta = dict(year=y,registration=REG,initial=initial,delay_s=delay,split='train',ids=doc['calibration'],
                files=files,sources={str(p.relative_to(ROOT)):sha(p) for p in sources},grid=GRID,
                parent=doc['original']['sha256'],manifest=doc['manifest'],epoch=100,optimizer_updates=0,
                pid=os.getpid(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                start=datetime.now(timezone.utc).isoformat(),torch=torch.__version__,numpy=np.__version__,
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),threads=torch.get_num_threads(),
                python=sys.version,precision='cuda autocast float16; CPU float64 covariance')
    save(out/'protocol.json',meta)
    start = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    net.cuda()
    grams,counts,shapes,windows = {},{}, {},[]
    seen = {}
    def hook(name):
        def observe(m,args,z):
            if not windows and torch.is_tensor(z):
                shapes[name] = 'x'.join(map(str,z.shape))
            if name not in KEYS:
                return
            assert name not in seen and z.shape[0]==1 and z.shape[1]==m.out_channels
            x = z.detach().cpu().double().flatten(2)[0]
            x -= x.mean(dim=1,keepdim=True)
            if name not in grams:
                grams[name] = torch.zeros(x.size(0),x.size(0),dtype=torch.float64)
                counts[name] = 0
            grams[name].addmm_(x,x.T)
            counts[name] += x.size(1)
            seen[name] = x.square().sum().item()
        return observe
    handles = [m.register_forward_hook(hook(k)) for k,m in net.named_modules()
               if any(True for p in m.parameters(recurse=False))]
    samples = []
    for idx,(case,path) in enumerate(zip(doc['calibration'],files)):
        samples.append(query(uuid))
        raw = np.load(path,mmap_mode='r',allow_pickle=False)
        assert raw.shape==(155,4,240,240) and Path(path).parent.name==case
        volume = torch.from_numpy(np.ascontiguousarray(np.moveaxis(raw,1,0),dtype='float32'))[None]
        assert torch.isfinite(volume).all()
        with torch.autocast('cuda',dtype=torch.float16):
            for d,h,w in GRID:
                seen.clear()
                patch = volume[:,:,d:d+128,h:h+128,w:w+128].contiguous().cuda()
                logits = net(patch)
                assert logits.shape==patch.shape and torch.isfinite(logits).all()
                assert set(seen)==set(KEYS) and all(math.isfinite(x) for x in seen.values())
                windows.append(dict(case=case,d=d,h=h,w=w,**seen))
                del patch,logits
                if len(windows)==1:
                    table(out/'layers.csv',inventory(net,shapes))
                    for handle in handles:
                        handle.remove()
                    handles = [net.get_submodule(k).register_forward_hook(hook(k)) for k in KEYS]
                time.sleep(delay)
        del volume
        print(y,idx+1,len(windows),'windows',round(time.monotonic()-start,2),'s',flush=True)
    for handle in handles:
        handle.remove()
    assert len(windows)==144
    table(out/'windows.csv',windows)
    np.savez_compressed(out/'moments.npz',**{k:grams[k].numpy()/counts[k] for k in KEYS})
    save(out/'complete.json',dict(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
         windows=len(windows),counts=counts,monitor=samples,hashes={p.name:sha(p) for p in out.iterdir()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--delay',type=float,default=.4)
    parser.add_argument('--year',type=int,choices=(2020,2021))
    parser.add_argument('--retry',type=int,default=1)
    args=parser.parse_args()
    assert __debug__ and args.retry>=1 and args.delay>=0
    torch.set_num_threads(4)
    for year in ([args.year] if args.year else [2020,2021]):
        collect(year,'' if args.retry==1 else '-r'+str(args.retry),args.delay if args.collect else None)
