"""Small independent linear and normalization tests. No subjects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from subspace import split

def test_identity_and_projection():
    torch.manual_seed(42)
    conv=torch.nn.Conv3d(3,7,3,padding=1,bias=False)
    x=torch.randn((2,3,7,6,5))
    y=conv(x)
    z=y.flatten(2).double()
    z=z-z.mean(-1,keepdim=True)
    gram=(z@z.transpose(-1,-2)).mean(0)/z.shape[-1]
    for mode in ('W','V','C'):
        net,_=split(conv,gram,7,1e-5,mode)
        torch.testing.assert_close(y,net(x),atol=1e-6,rtol=1e-5)
        net,info=split(conv,gram,3,1e-5,mode)
        pred=net(x).flatten(2).double()
        pred=pred-pred.mean(-1,keepdim=True)
        assert abs(float(((pred-z)**2).sum()/z.square().sum())-info['variance_error'])<1e-6

def test_remove_offset():
    torch.manual_seed(7)
    y=torch.randn(2,4,7,6,5)
    offset=torch.randn(2,4,1,1,1)
    norm=torch.nn.InstanceNorm3d(4)
    torch.testing.assert_close(norm(y+offset),norm(y),atol=1e-6,rtol=1e-5)
