"""Training-only ET component balancing and positive/negative focal supervision.

Targets are built on the CPU *after* spatial augmentation and label remapping.
Components describe the observed patch, not the original whole-volume lesions.
The inference model has no dependency on these targets or additional parameters.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


LESION_HARD_DEFAULTS = {
    "weight": 0.1,
    "lesion_weight": 1.0,
    "hard_weight": 1.0,
    "component_smoothing": 32.0,
    "gamma": 2.0,
    "negative_fraction": 0.001,
    "boundary_radius": 2,
}
ET_CHANNEL = 3  # Raw BraTS label 4 is remapped before target preparation.


def normalize_lesion_hard(settings):
    """Expand defaults so every run/checkpoint records the effective definition."""
    if not isinstance(settings, dict) or settings.keys() - LESION_HARD_DEFAULTS.keys():
        raise ValueError("lesion_hard accepts only: " + ", ".join(LESION_HARD_DEFAULTS))
    config = {**LESION_HARD_DEFAULTS, **settings}
    for key in config.keys() - {"boundary_radius"}:
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"lesion_hard {key} must be a finite number")
    for key in ("weight", "component_smoothing"):
        if config[key] <= 0:
            raise ValueError(f"lesion_hard {key} must be positive")
    for key in ("lesion_weight", "hard_weight", "gamma"):
        if config[key] < 0:
            raise ValueError(f"lesion_hard {key} must be nonnegative")
    if config["lesion_weight"] + config["hard_weight"] == 0:
        raise ValueError("lesion_hard requires at least one active auxiliary term")
    if not 0 < config["negative_fraction"] <= 1:
        raise ValueError("lesion_hard negative_fraction must be in (0, 1]")
    radius = config["boundary_radius"]
    if type(radius) is not int or radius < 0:
        raise ValueError("lesion_hard boundary_radius must be a nonnegative integer")
    return config


def prepare_lesion_hard_targets(target, config):
    """Build B,D,H,W normalized component weights and a non-ET boundary band.

For a component of n voxels each voxel has unnormalized weight 1/(n+s).
Its total mass is n/(n+s), which attenuates tiny fragments instead of treating
each singleton as a full lesion. Nonempty patch weight maps sum to one.
"""
    from scipy import ndimage

    config = normalize_lesion_hard(config)
    if target.device.type != "cpu" or target.ndim != 4:
        raise ValueError("lesion_hard target preparation requires CPU B,D,H,W labels")
    if target.is_floating_point() or target.dtype == torch.bool:
        raise ValueError("lesion_hard targets must be integer class labels")
    labels = target.detach().numpy()
    if labels.size == 0 or labels.min() < 0 or labels.max() > ET_CHANNEL:
        raise ValueError("lesion_hard expects nonempty remapped labels 0, 1, 2, 3")
    weights = np.zeros(labels.shape, dtype=np.float32)
    band = np.zeros(labels.shape, dtype=bool)
    component_counts = np.zeros(labels.shape[0], dtype=np.int64)
    for index, patch in enumerate(labels):
        positive = patch == ET_CHANNEL
        components, count = ndimage.label(positive, structure=np.ones((3, 3, 3), dtype=bool))
        component_counts[index] = count
        if config["lesion_weight"] > 0 and count:
            sizes = np.bincount(components.ravel())
            inverse = 1.0 / (sizes.astype(np.float64) + config["component_smoothing"])
            inverse[0] = 0
            # Float64 normalization followed by a single float32 map transfer.
            normalizer = np.sum(sizes[1:] * inverse[1:])
            weights[index] = (inverse[components] / normalizer).astype(np.float32)
        if config["hard_weight"] > 0 and config["boundary_radius"] > 0:
            nearby = ndimage.maximum_filter(
                positive, size=2 * config["boundary_radius"] + 1, mode="constant", cval=0,
            )
            band[index] = nearby & ~positive
    return {
        "component_weights": torch.from_numpy(weights),
        "negative_band": torch.from_numpy(band),
        "component_counts": torch.from_numpy(component_counts),
    }


def lesion_hard_loss(logits, target, prepared, config):
    """Return the weighted auxiliary and detached, unweighted diagnostics.

Hard negatives are the union of the GT boundary band and the top fraction of
all non-ET voxels ranked by detached ET probability. Negative focal weights
use p_ET**gamma, but CE always uses the actual four-class target.
Missing positive/negative groups contribute zero to a fixed half/half mean.
"""
    config = normalize_lesion_hard(config)
    if logits.ndim != 5 or logits.shape[1] != 4 or target.shape != logits[:, 0].shape:
        raise ValueError("lesion_hard requires four-class 3D logits and matching B,D,H,W labels")
    if target.dtype != torch.long or target.device != logits.device:
        raise ValueError("lesion_hard loss requires long targets on the logits device")
    for key in ("component_weights", "negative_band"):
        if prepared[key].shape != target.shape:
            raise ValueError(f"lesion_hard {key} must match the augmented target shape")
    weights = prepared["component_weights"].to(logits.device, dtype=torch.float32, non_blocking=True)
    bands = prepared["negative_band"].to(logits.device, dtype=torch.bool, non_blocking=True)
    # Explicit FP32 for both CE and probabilities under CUDA autocast.
    log_probs = F.log_softmax(logits, dim=1, dtype=torch.float32)
    ce = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    et_probability = log_probs[:, ET_CHANNEL].exp()
    zero = ce.sum() * 0.0  # Keep the all-empty/all-disabled branches differentiable.
    lesion = (ce * weights).flatten(1).sum(1).mean() if config["lesion_weight"] else zero
    positives, negatives, negative_counts = [], [], []
    if config["hard_weight"]:
        for index in range(target.shape[0]):
            positive = target[index].flatten() == ET_CHANNEL
            error = ce[index].flatten()
            probability = et_probability[index].flatten()
            positives.append(((1 - probability[positive]).pow(config["gamma"]) * error[positive]).sum()
                             / positive.sum().clamp_min(1))
            negative_indices = (~positive).nonzero(as_tuple=True)[0]
            selected = bands[index].flatten().clone()
            if negative_indices.numel():
                count = math.ceil(negative_indices.numel() * config["negative_fraction"])
                ranks = probability.detach()[negative_indices].topk(count, sorted=False).indices
                selected[negative_indices[ranks]] = True
            selected &= ~positive
            negative_counts.append(selected.sum())
            negatives.append((probability[selected].pow(config["gamma"]) * error[selected]).sum()
                             / selected.sum().clamp_min(1))
        positive_loss, negative_loss = torch.stack(positives).mean(), torch.stack(negatives).mean()
    else:
        positive_loss, negative_loss = zero, zero
    hard = 0.5 * (positive_loss + negative_loss)
    auxiliary = config["weight"] * (config["lesion_weight"] * lesion + config["hard_weight"] * hard)
    diagnostics = {
        "lesion": lesion.detach(), "hard_positive": positive_loss.detach(),
        "hard_negative": negative_loss.detach(), "hard": hard.detach(),
        "auxiliary": auxiliary.detach(),
        "et_voxels_per_patch": (target == ET_CHANNEL).flatten(1).sum(1).float().mean(),
        "selected_negative_voxels_per_patch": (torch.stack(negative_counts).float().mean()
                                                if negative_counts else zero.detach()),
        "components_per_patch": prepared["component_counts"].float().mean(),
    }
    return auxiliary, diagnostics
