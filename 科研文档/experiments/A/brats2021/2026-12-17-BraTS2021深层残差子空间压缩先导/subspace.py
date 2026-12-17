"""Closed-form low-rank replacement of one Conv3d immediately followed by InstanceNorm."""
import torch
from torch import nn


def split(conv,gram,rank,eps,kind):
    assert conv.bias is None and conv.groups==1 and conv.kernel_size==(3,3,3)
    assert conv.stride==(1,1,1) and conv.padding==(1,1,1) and conv.dilation==(1,1,1)
    assert kind in ['W','V','C']
    w=conv.weight.detach().cpu().double().flatten(1)
    diag=torch.ones_like(gram.diagonal())
    if kind=='C':
        diag=(gram.diagonal()+eps).rsqrt()
    moment=w@w.T if kind=='W' else gram*diag[:,None]*diag[None,:]
    eigen,u=torch.linalg.eigh(moment)
    assert eigen.min()>=-1e-7*eigen.max()
    u=u[:,-rank:]
    left=u/diag[:,None]
    right=u.T*diag[None,:]
    assert torch.allclose(right@left,torch.eye(rank,dtype=gram.dtype),atol=1e-9)
    f=nn.Conv3d(conv.in_channels,rank,3,padding=1,bias=False)
    g=nn.Conv3d(rank,conv.out_channels,1,bias=False)
    with torch.no_grad():
        f.weight.copy_((right@w).reshape_as(f.weight))
        g.weight.copy_(left.reshape_as(g.weight))
    projected=left@right
    loss=torch.eye(w.shape[0],dtype=gram.dtype)-projected
    def residual(d):
        return float((torch.diag(loss@gram@loss.T)*d).sum()/(gram.diagonal()*d).sum())
    return nn.Sequential(f,g).requires_grad_(False).eval(),dict(rank=rank,
        objective_retained=float(eigen[-rank:].sum()/eigen.sum()),
        variance_error=residual(torch.ones_like(diag)),standardized_error=residual((gram.diagonal()+eps).reciprocal()),
        weight_error=float((loss@w).square().sum()/w.square().sum()))


class Moments:
    def __init__(self):
        self.n=0
        self.gram=None

    def collect(self,module,args,out):
        # Explicit CPU double, unaffected by CUDA autocast. Never retain a patient volume.
        raw=out.detach().cpu().double().flatten(2)
        assert raw.shape==(1,768,512)
        x=raw[0]-raw[0].mean(dim=1,keepdim=True)
        if self.gram is None:
            self.gram=torch.zeros((768,768),dtype=torch.float64)
        self.gram.addmm_(x,x.T)
        self.n+=x.shape[1]

    def covariance(self):
        assert self.n==8*18*512
        return self.gram/self.n
