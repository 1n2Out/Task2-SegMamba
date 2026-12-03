"""Local reclassification of BraTS voxels selected from coarse four-class logits."""

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_RADIUS = 2
DEFAULT_MARGIN = 0.15


def candidate_inputs(logits):
    # Channel 3 represents raw BraTS ET label 4. Keep argmax tie behavior.
    detached = logits.detach()
    prediction = detached.argmax(dim=1, keepdim=True)
    probabilities = detached.softmax(dim=1, dtype=torch.float32)
    gap = probabilities.amax(dim=1, keepdim=True) - probabilities[:, 3:4]
    return prediction, gap


def candidate_mask(prediction, gap, radius, margin):
    """Within a voxel cube around predicted ET, or ambiguous inside predicted tumor."""
    near = (prediction == 3).to(torch.float32)
    if radius:
        for axis, size in enumerate(prediction.shape[2:]):
            reach = min(radius, size - 1)
            kernel, pad = [1, 1, 1], [0, 0, 0]
            kernel[axis], pad[axis] = 2 * reach + 1, reach
            near = F.max_pool3d(near, kernel, stride=1, padding=pad)
    return near.bool() | ((prediction != 0) & (gap <= margin))


class ETRefinement(nn.Module):
    def __init__(self, decoder_channels, dense, radius, margin):
        super().__init__()
        self.dense = dense
        self.radius = radius
        self.margin = margin
        self.t1ce_features = nn.Conv3d(1, 4, kernel_size=3, padding=1)
        self.classifier = nn.Sequential(nn.Linear(decoder_channels + 8, 16),
                                        nn.LeakyReLU(), nn.Linear(16, 4))
        nn.init.zeros_(self.classifier[-1].weight)
        nn.init.zeros_(self.classifier[-1].bias)

    def forward(self, decoder, t1ce, logits):
        features = [value.movedim(1, -1) for value in (decoder, self.t1ce_features(t1ce), logits)]
        coarse = features[-1]
        if self.dense:
            residual = self.classifier(torch.cat(features, dim=-1))
        else:
            mask = candidate_mask(*candidate_inputs(logits), self.radius, self.margin)[:, 0]
            points = torch.cat([value[mask] for value in features], dim=-1)
            residual = torch.zeros_like(coarse)
            residual[mask] = self.classifier(points).to(coarse.dtype)
        return (coarse + residual).movedim(-1, 1).contiguous()
