import math

import torch


def absent_region_loss(logits, absent, channels, topk_fraction):
    """Average top-k region probabilities for patches from whole-case negatives."""
    indices = absent.nonzero(as_tuple=True)[0]
    if not indices.numel():
        return logits.new_zeros((), dtype=torch.float32)
    probabilities = logits.index_select(0, indices.to(logits.device)).softmax(dim=1, dtype=torch.float32)
    region_probabilities = probabilities[:, channels].sum(dim=1).flatten(1)
    topk = math.ceil(region_probabilities.shape[1] * topk_fraction)
    return region_probabilities.topk(topk, dim=1, sorted=False).values.mean()
