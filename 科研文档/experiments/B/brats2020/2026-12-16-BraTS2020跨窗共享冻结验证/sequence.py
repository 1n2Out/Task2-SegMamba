"""Independent first-stage scan ablation. No reuse between windows."""
import sys
from pathlib import Path
import torch
from torch import nn
from run import predict, prev
from local import paired_run


def mapping(x,arm):
    # Every D plane uses the same column partition for the interleaved v3 scan.
    if arm=='P':
        return None
    v = x.unflatten(-1,(-1,4))
    if arm=='N':
        energy = v.float().square().mean((1,2))
        idx = energy.topk(2,dim=-1).indices.sort(dim=-1).values
        return idx[:,None,None].expand(*v.shape[:-1],2)
    if arm=='T':
        diff = (v[...,1:]-v[...,:-1]).abs().mean((1,2),dtype=torch.float32)
        cut = diff.argmax(-1,keepdim=True)+1
        left = torch.arange(4,device=x.device)<cut
        return left[:,None,None],cut[:,None,None].to(x.dtype)
    raise ValueError(arm)


def compress(x,arm,plan):
    if arm=='P':
        return x.unflatten(-1,(-1,2)).mean(-1)
    v = x.unflatten(-1,(-1,4))
    if arm=='N':
        return v.gather(-1,plan).flatten(-2)
    left,count = plan
    a = (v*left).sum(-1,keepdim=True)/count
    b = (v*~left).sum(-1,keepdim=True)/(4-count)
    return torch.cat([a,b],dim=-1).flatten(-2)


def expand(y,arm,plan):
    v = y.unflatten(-1,(-1,2))
    if arm=='P':
        return y.repeat_interleave(2,dim=-1)
    if arm=='N':
        return y.new_zeros((*v.shape[:-1],4)).scatter_(-1,plan,v).flatten(-2)
    return torch.where(plan[0],v[...,0:1],v[...,1:2]).flatten(-2)


class Stage(nn.Module):
    def __init__(self,original,arm):
        super().__init__()
        self.original = original
        self.arm = arm

    def forward(self,x):
        assert x.shape==(1,48,64,64,64)
        if self.arm=='I':
            return x
        plan = mapping(x,self.arm)
        for layer in self.original:
            assert layer.mamba.nslices==64 and not layer.direction_gate and not layer.complementary_scan
            small = compress(x,self.arm,plan)
            assert small.shape==(1,48,64,64,32)
            tokens = small.flatten(2).transpose(1,2)
            update = layer.mamba(layer.norm(tokens)).transpose(1,2).reshape_as(small)
            x = x+expand(update,self.arm,plan)
        return x


def variant(arm,model,*args):
    stages = model.vit.stages
    original = stages[0]
    assert len(original)==2
    stages[0] = Stage(original,arm).eval()
    try:
        return predict(model,*args[:2],'G',args[2])
    finally:
        stages[0] = original


def test_mapping():
    # Check all split locations, both extremes of pruning and row/depth alignment.
    x = torch.tensor([1.,2.,2.,2., 1.,1.,2.,2., 1.,1.,1.,2.]).view(1,1,1,1,-1)
    x = x.expand(1,3,4,2,12)
    plan = mapping(x,'T')
    assert torch.equal(plan[1][0,0,0,0,:,0],torch.tensor([1.,2.,3.]))
    assert torch.equal(expand(compress(x,'T',plan),'T',plan),x)
    for arm in 'PT':
        flat = torch.ones_like(x)
        plan = mapping(flat,arm)
        assert torch.equal(expand(compress(flat,arm,plan),arm,plan),flat)
    v = torch.tensor([8.,1.,2.,7.,1.,7.,8.,2.]).view(1,1,1,1,8)
    plan = mapping(v,'N')
    assert compress(v,'N',plan).flatten().tolist()==[8,7,7,8]
    assert expand(compress(v,'N',plan),'N',plan).flatten().tolist()==[8,0,0,7,0,7,8,0]
    assert expand(compress(v,'P',None),'P',None).flatten().tolist()==[4.5]*4+[4.,4.,5.,5.]


if __name__=='__main__':
    with prev.configure_cpu_threads(4):
        test_mapping()
        paired_run(Path(sys.argv[1]),'sequence','GIPNT',variant,'sequence.txt',__file__)
