"""Training supervision at the WT outer and TC inner interfaces."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation


BOUNDARY_INTERFACE_DEFAULTS = {"normalization": "per_interface", "weight": 0.05}
BAND_RADIUS_VOXELS = 2
_axis = np.arange(-BAND_RADIUS_VOXELS, BAND_RADIUS_VOXELS + 1) ** 2
_EUCLIDEAN_BALL = (
    _axis[:, None, None] + _axis[None, :, None] + _axis[None, None, :] <= BAND_RADIUS_VOXELS**2
)


def normalize_boundary_interface(settings):
    if not isinstance(settings, dict) or settings.keys() - BOUNDARY_INTERFACE_DEFAULTS.keys():
        raise ValueError("boundary_interface accepts normalization and weight")
    config = {**BOUNDARY_INTERFACE_DEFAULTS, **settings}
    if config["normalization"] not in ("per_interface", "pooled"):
        raise ValueError("boundary_interface normalization must be per_interface or pooled")
    weight = config["weight"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("boundary_interface weight must be a positive finite number")
    return config


def interface_band(first, second):
    """Dilate the endpoints of face-adjacent pairs on the augmented voxel grid."""
    seeds = np.zeros(first.shape, dtype=bool)
    for axis in range(3):
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        touches = (first[low] & second[high]) | (second[low] & first[high])
        seeds[low] |= touches
        seeds[high] |= touches
    return binary_dilation(seeds, structure=_EUCLIDEAN_BALL) if seeds.any() else seeds


def prepare_boundary_interface_targets(target):
    """Return flat voxel indices for both interfaces from the augmented CPU labels."""
    if target.device.type != "cpu" or target.ndim != 4:
        raise ValueError("boundary_interface expects CPU B,D,H,W labels")
    if target.is_floating_point() or target.dtype == torch.bool:
        raise ValueError("boundary_interface expects integer class labels")
    labels = target.detach().numpy()
    if labels.size == 0 or labels.min() < 0 or labels.max() > 3:
        raise ValueError("boundary_interface expects nonempty remapped labels 0, 1, 2, 3")
    outer, inner = [], []
    patch_size = labels[0].size
    for batch, patch in enumerate(labels):
        tumor = patch != 0
        edema = patch == 2
        core = tumor & ~edema
        offset = batch * patch_size
        outer.append(np.flatnonzero(interface_band(tumor, ~tumor)) + offset)
        inner.append(np.flatnonzero(interface_band(edema, core) & tumor) + offset)
    return torch.from_numpy(np.concatenate(outer)), torch.from_numpy(np.concatenate(inner))


def boundary_interface_loss(logits, target, prepared, config):
    """Return weighted BCE and detached diagnostics for the two interface groups."""
    if logits.ndim != 5 or logits.shape[1] != 4 or target.shape != logits[:, 0].shape:
        raise ValueError("boundary_interface expects four-class 3D logits and matching targets")
    if target.dtype != torch.long or target.device != logits.device:
        raise ValueError("boundary_interface expects long targets on the logits device")
    outer, inner = (indices.to(logits.device, non_blocking=True) for indices in prepared)
    flat_logits = logits.flatten(2)
    flat_target = target.reshape(-1)
    volume_size = flat_logits.shape[-1]
    outer_logits = flat_logits[outer // volume_size, :, outer % volume_size].float()
    inner_logits = flat_logits[inner // volume_size, :, inner % volume_size].float()

    # The inner comparison conditions on the three tumor classes.
    outer_log_odds = torch.logsumexp(outer_logits[:, 1:], dim=1) - outer_logits[:, 0]
    inner_log_odds = torch.logaddexp(inner_logits[:, 1], inner_logits[:, 3]) - inner_logits[:, 2]
    outer_sum = F.binary_cross_entropy_with_logits(
        outer_log_odds, (flat_target[outer] != 0).float(), reduction="sum")
    inner_sum = F.binary_cross_entropy_with_logits(
        inner_log_odds, (flat_target[inner] != 2).float(), reduction="sum")
    n_outer, n_inner = outer.numel(), inner.numel()
    outer_mean = outer_sum / max(n_outer, 1)
    inner_mean = inner_sum / max(n_inner, 1)
    if config["normalization"] == "per_interface":
        active = int(n_outer > 0) + int(n_inner > 0)
        auxiliary = (outer_mean + inner_mean) / max(active, 1)
    else:
        auxiliary = (outer_sum + inner_sum) / max(n_outer + n_inner, 1)
    weighted = config["weight"] * auxiliary
    return weighted, {
        "wt_outer": outer_mean.detach(),
        "tc_inner": inner_mean.detach(),
        "wt_outer_voxels": n_outer,
        "tc_inner_voxels": n_inner,
        "auxiliary": weighted.detach(),
    }
