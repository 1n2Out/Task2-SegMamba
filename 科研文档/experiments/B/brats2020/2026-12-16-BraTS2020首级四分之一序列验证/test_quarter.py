"""Small deterministic CPU tests for block geometry and residual update semantics."""
import pytest
import torch
from torch import nn
from quarter import Quarter, pool, restore


class Mixer(nn.Module):
    nslices = 3

    def forward(self,tokens):
        assert tokens.shape[1] == 3*2*4
        return tokens.roll(1,1)*.5 + 1.


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.mamba = Mixer()


def test_blocks_align_to_depth():
    x = torch.arange(2*5*3*4*8,dtype=torch.float32).reshape(2,5,3,4,8)
    small = pool(x)
    assert small.shape == (2,5,3,2,4)
    assert torch.equal(small, nn.functional.avg_pool3d(x,(1,2,2)))
    assert torch.equal(pool(restore(small)),small)
    for i in [0,1]:
        for j in [0,1]:
            assert torch.equal(restore(small)[...,i::2,j::2],small)


def test_two_layers_share_updates():
    x = torch.arange(2*5*3*4*8,dtype=torch.float32).reshape(2,5,3,4,8)
    seq = nn.Sequential(Layer(),Layer())
    p,d = Quarter(seq,True)(x), Quarter(seq,False)(x)
    assert torch.equal(pool(p),pool(d))
    assert torch.equal(restore(pool(d)),d)
    assert torch.equal(p-d,x-restore(pool(x)))
    assert not torch.equal(p,x)
    flat = restore(pool(x))
    assert torch.equal(Quarter(seq,True)(flat),Quarter(seq,False)(flat))


@pytest.mark.parametrize('shape',[(1,3,4,4,8),(1,3,3,3,8),(1,3,3,4,7)])
def test_reject_bad_geometry(shape):
    with pytest.raises((RuntimeError,AssertionError)):
        Quarter(nn.Sequential(Layer()),True)(torch.zeros(shape))


def test_accuracy_interaction_uses_same_patients():
    import numpy as np
    from analyze_quarter import contrast
    x = dict(P4=[7.,2.], D4=[5.,6.], P2=[8.,4.], D2=[7.,6.])
    np.testing.assert_array_equal(contrast({k:np.array(v) for k,v in x.items()}),[1.,-2.])


def test_label_change_sign_and_zero_denominator():
    from analyze_quarter import fidelity
    def make(p4,d4,p2,d2):
        return {k+'-G':dict(changed=n, corrected=0, damaged=n, both_wrong=0)
                for k,n in zip(('P4','D4','P2','D2'),(p4,d4,p2,d2))}
    cases = {'a':make(1,5,0,0), 'b':make(2,4,0,3), 'c':make(6,3,0,1)}
    result = fidelity(cases,list(cases))
    assert result['quarter']['median']==2 and result['interaction']['median']==-1
    assert result['relative']['2']['n']==2 and result['relative']['2']['median_reduction_pct']==100
    assert result['quarter']['negative']==1 and result['interaction']['negative']==2
