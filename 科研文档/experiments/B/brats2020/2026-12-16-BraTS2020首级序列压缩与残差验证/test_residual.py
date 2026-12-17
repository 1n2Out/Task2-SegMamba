"""CPU checks for the exact D/P operations and metrics, no patient data."""
import numpy as np
import torch
from torch import nn

from validate_residual import pool_all, sequence
from check_surfaces import distances, points


class Mixer(nn.Module):
    nslices = 64

    def forward(self, x):
        # Includes another token and a bias. Both layers update the full sequence.
        return x.roll(1, 1) * 0.25 + 2.


class Layer(nn.Module):
    direction_gate = complementary_scan = False

    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.mamba = Mixer()


def test_equal_scan_different_residual():
    layers = nn.Sequential(Layer(), Layer())
    x = torch.arange(64, dtype=torch.float32).expand(1, 48, 64, 64, -1)
    stage = sequence.Stage(layers,'P')
    p = stage(x)
    d = pool_all(x, layers)
    avg = (x[...,::2] + x[...,1::2]) / 2
    # Unequal input pairs. D is constant on every pair. P retains their differences.
    assert torch.equal(d[...,::2], d[...,1::2])
    assert torch.equal(p[...,::2] - p[...,1::2], x[...,::2] - x[...,1::2])
    assert torch.equal(p - d, x - avg.repeat_interleave(2, -1))
    flat = avg.repeat_interleave(2, -1)
    assert torch.equal(stage(flat), pool_all(flat, layers))


def test_surface_empty_and_spacing():
    a = np.zeros((5,6,7),dtype=np.uint8)
    spacing = np.array([1.,2.,3.])
    zero = points(a)['ET']
    assert distances(zero,zero,a.shape,spacing)==(0.,None)
    a[1,1,1] = 4
    pos = points(a)['ET']
    assert distances(pos,zero,a.shape,spacing)==(np.linalg.norm(a.shape*spacing),0.)
    assert distances(pos,pos + [0,1,0],a.shape,spacing)==(2.,100.)
    assert distances(pos,pos + [0,0,1],a.shape,spacing)==(3.,0.)
