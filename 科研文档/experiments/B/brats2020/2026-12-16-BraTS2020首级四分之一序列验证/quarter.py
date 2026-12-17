"""In-plane 2x2 pooling, leaving v3 depth columns intact."""
from torch import nn


def pool(x):
    return x.unflatten(-2, (-1, 2)).unflatten(-1, (-1, 2)).mean((-3, -1))


def restore(x):
    return x.repeat_interleave(2, -2).repeat_interleave(2, -1)


class Quarter(nn.Module):
    def __init__(self, layers, keep):
        super().__init__()
        self.layers = layers
        self.keep = keep

    def forward(self, x):
        for layer in self.layers:
            small = pool(x)
            assert small.shape[2] == layer.mamba.nslices
            tokens = small.flatten(2).transpose(1, 2)
            update = layer.mamba(layer.norm(tokens)).transpose(1, 2).reshape_as(small)
            x = x + restore(update) if self.keep else restore(small + update)
        return x
