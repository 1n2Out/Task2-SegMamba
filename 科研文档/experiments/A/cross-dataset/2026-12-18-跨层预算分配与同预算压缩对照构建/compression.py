"""Construct CPU variants in new models from locked P0-1b plans."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
A = HERE.parent/'2026-12-18-高参数卷积响应谱与压缩上限审计'
VSCAN = HERE.parents[2]/'B/cross-dataset/2026-12-17-深层特征分解与首级选择两年验证'
PILOT = HERE.parents[1]/'brats2021/2026-12-17-BraTS2021深层残差子空间压缩先导/subspace.py'
REG = '2d41fee1e7f9608dedb02ec90139539e27287f09b14cb3d3235a54059b0920aa'
sys.path.insert(0, str(ROOT))
from model_segmamba.experiment import build_segmamba_model
from budget import KEYS, BLOCKS, FIXED, TOTAL


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def hashes(net):
    return {k:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k,t in net.state_dict().items()}


def read(path):
    return json.loads(path.read_text())


def count(net):
    return sum(p.numel() for p in net.parameters())


def verify_inputs(year):
    assert __debug__ and year in (2020,2021) and sha(HERE/'registration.txt') == REG
    assert sha(A/'review.sha256')=='4af420e96231c12118672b22cc7a26a2827681bf077b1fd2c547ff5907d23a9b'
    assert sha(PILOT)=='9e702203b5fc1c1236f40bb65d37a33ac76b2da525f57ea0b0db1b66544cb389'
    for line in (A/'review.sha256').read_text().splitlines():
        digest, name = line.split('  ')
        if name.startswith(str(year)+'/'):
            assert sha(A/name)==digest, name
    p = A/str(year)
    protocol = read(p/'protocol.json')
    assert protocol['year']==year and protocol['split']=='train' and len(protocol['ids'])==8
    for source, value in protocol['sources'].items():
        assert sha(ROOT/source)==value, source
    path = ROOT/f'results/brats{year}/analysis'/read(p/'audit.json')['run']/'moments.npz'
    assert sha(path)==read(p/'complete.json')['hashes']['moments.npz']
    ck = ROOT/f'results/brats{year}/segmamba-baseline/best.pth'
    assert sha(ck)==protocol['parent']
    return ck, path, protocol


def load_parent(year):
    ck, path, protocol = verify_inputs(year)
    data = torch.load(ck,map_location='cpu',weights_only=True)
    cfg = data['config']
    assert cfg['manifest_sha256']==protocol['manifest'] and cfg['seed']==42 and data['epoch']==100
    assert not any(cfg.get('modules',{}).values()) and not cfg['smoke']
    net = build_segmamba_model(cfg)
    net.load_state_dict(data['model'],strict=True)
    assert count(net)==TOTAL
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)==set(KEYS)
        grams = {k:torch.from_numpy(f[k]) for k in KEYS}
    return net.eval().requires_grad_(False), grams


def load_split():
    # Reuse the exact decomposition used for V in the previous experiment.
    spec = importlib.util.spec_from_file_location('p01b_historical_subspace',PILOT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.split


def prune(block, keep):
    a,b,n = block.conv1.conv, block.conv2.conv, block.norm1
    assert a.bias is None and b.bias is None and a.groups==b.groups==1
    assert isinstance(n,nn.InstanceNorm3d) and not n.affine and not n.track_running_stats
    assert 0<len(keep)<=a.out_channels and sorted(set(keep))==keep
    assert keep[0]>=0 and keep[-1]<a.out_channels==b.in_channels==n.num_features
    indices = torch.tensor(keep,dtype=torch.long)
    a.weight = nn.Parameter(a.weight.index_select(0,indices), requires_grad=False)
    b.weight = nn.Parameter(b.weight.index_select(1,indices), requires_grad=False)
    a.out_channels = n.num_features = b.in_channels = len(keep)
    block.conv1.out_channels = block.conv2.in_channels = len(keep)


@torch.no_grad()
def transform(parent, grams, kind, plan):
    """Return frozen model and diagnostics. Never mutate or save the parent."""
    assert kind in ('V-Fixed','V-Auto','W','P-L1')
    assert not parent.training and all(p.device.type=='cpu' and not p.requires_grad for p in parent.parameters())
    net = copy.deepcopy(parent)
    diagnostics = {}
    if kind=='P-L1':
        for key in BLOCKS:
            prune(net.get_submodule(key),plan['keep'][key])
    else:
        split = load_split()
        ranks = FIXED if kind=='V-Fixed' else plan['ranks']
        for k in KEYS:
            r = ranks[k]
            if r is None:
                continue
            block, name, _ = k.rsplit('.',2)
            m = net.get_submodule(block)
            conv = net.get_submodule(k)
            assert 0 < r < conv.out_channels
            norm = getattr(m,'norm'+name[-1])
            ops,diag = split(conv,grams[k],r,norm.eps,'W' if kind=='W' else 'V')
            setattr(m,name,ops)
            diagnostics[k] = diag
    assert count(net)==plan['parameters']
    return net.eval().requires_grad_(False),diagnostics


def locked_variant(year,kind,budget=None):
    """For subsequent validation. Reconstruct from the immutable per-year attachment."""
    folder = HERE/str(year)
    assert torch.get_num_threads()==4, 'use four CPU threads to reproduce the factors'
    for line in (HERE/'review.sha256').read_text().splitlines():
        digest, name = line.split('  ')
        if name in ('compression.py','budget.py') or name.startswith(str(year)+'/'):
            assert sha(HERE/name)==digest, name
    parent,grams = load_parent(year)
    if kind=='V-Fixed':
        assert budget in (None,30)
        plan = read(folder/'allocation.json')['fixed']
        key = kind
    else:
        assert kind in ('V-Auto','W','P-L1') and budget in (20,30,40,50)
        plan = read(folder/('pruning.json' if kind=='P-L1' else 'allocation.json'))['budgets'][str(budget)]
        key = f'{kind}-{budget}'
    net,_ = transform(parent,grams,kind,plan)
    assert hashes(net)==read(folder/'hashes.json')[key]
    return net
