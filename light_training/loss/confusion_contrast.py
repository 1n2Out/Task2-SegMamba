"""Training-only, within-patch supervised contrast with matched sampling budgets."""

import math

import torch
from torch import nn
from torch.nn import functional as F


CONFUSION_CONTRAST_DEFAULTS = {
    "sampling": "pair_balanced",
    "samples_per_class": 128,
    "hidden_channels": 64,
    "projection_channels": 32,
    "temperature": 0.1,
    "weight": 0.01,
    "warmup_epochs": 10,
    "ramp_epochs": 10,
    "gradient_interval": 250,
}


def normalize_confusion_contrast(config):
    if not isinstance(config, dict) or config.keys() - CONFUSION_CONTRAST_DEFAULTS.keys():
        raise ValueError("confusion_contrast contains unknown settings or is not an object")
    result = {**CONFUSION_CONTRAST_DEFAULTS, **config}
    if result["sampling"] not in ("pair_balanced", "hard"):
        raise ValueError("confusion_contrast sampling must be pair_balanced or hard")
    for key in ("samples_per_class", "hidden_channels", "projection_channels", "ramp_epochs"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"confusion_contrast {key} must be a positive integer")
    for key in ("warmup_epochs", "gradient_interval"):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError(f"confusion_contrast {key} must be a nonnegative integer")
    for key in ("temperature", "weight"):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"confusion_contrast {key} must be finite and positive")
    return result


def contrast_weight(config, epoch):
    if type(epoch) is not int or epoch < 1:
        raise ValueError("confusion_contrast requires a positive, one-based epoch")
    progress = max(0, epoch - config["warmup_epochs"])
    return config["weight"] * min(1.0, progress / config["ramp_epochs"])


def make_contrast_head(in_channels, config, seed):
    # Fork only CPU RNG; do not call manual_seed(), which also changes CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed((seed + 104729) % (2**63 - 1)).get_state())
        return nn.Sequential(
            nn.Linear(in_channels, config["hidden_channels"]),
            nn.ReLU(),
            nn.Linear(config["hidden_channels"], config["projection_channels"]),
        )


def balanced_quotas(capacities, budget):
    """Equal allocations with capacity limits; ties follow input/class order."""
    if budget < 0 or any(count < 0 for count in capacities) or budget > sum(capacities):
        raise ValueError("Invalid confusion-pair capacities or budget")
    allocated = [0] * len(capacities)
    for _ in range(budget):
        eligible = [i for i, count in enumerate(capacities) if allocated[i] < count]
        index = min(eligible, key=lambda i: (allocated[i], i))
        allocated[index] += 1
    return allocated


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed % (2**63 - 1))


def _draw(pool, count, generator):
    """Uniform sampling without replacement, without permuting millions of voxels."""
    size = pool.numel()
    if not count:
        return pool[:0]
    if count == size:
        return pool
    if size <= 4 * count:
        positions = torch.randperm(size, device=pool.device, generator=generator)[:count]
    else:
        # Uniform IID positions, then a random subset of the unique positions.
        # Sorting by unique() must NOT be followed by taking the first k positions.
        positions = pool.new_empty(0)
        while positions.numel() < count:
            draws = torch.randint(size, (2 * (count - positions.numel()),),
                                  device=pool.device, generator=generator)
            positions = torch.unique(torch.cat((positions, draws)))
        order = torch.randperm(positions.numel(), device=pool.device, generator=generator)
        positions = positions[order[:count]]
    return pool[positions]


@torch.no_grad()
def sample_contrast_voxels(target, prediction, config, seed):
    """Return flat indices and true-class x predicted-class counts for one patch."""
    if target.shape != prediction.shape or target.device != prediction.device:
        raise ValueError("Contrast sampling requires aligned target and prediction")
    truth, pred = target.reshape(-1), prediction.reshape(-1)
    if truth.numel() == 0 or truth.dtype != torch.long or pred.dtype != torch.long:
        raise ValueError("Contrast sampling requires nonempty integer class labels")
    if truth.min() < 0 or truth.max() > 3 or pred.min() < 0 or pred.max() > 3:
        raise ValueError("Contrast sampling expects mapped labels 0/1/2/3, not raw ET label 4")
    available = torch.zeros(4, 4, device=truth.device, dtype=torch.long)
    selected = torch.zeros_like(available)
    indices = []
    for cls in range(4):
        pool = torch.nonzero(truth == cls, as_tuple=False).flatten()
        predictions = pred[pool]
        correct = pool[predictions == cls]
        wrong = pool[predictions != cls]
        rivals = [other for other in range(4) if other != cls]
        wrong_predictions = pred[wrong]
        groups = [wrong[wrong_predictions == other] for other in rivals]
        available[cls, cls] = correct.numel()
        for other, group in zip(rivals, groups):
            available[cls, other] = group.numel()
        total = min(config["samples_per_class"], pool.numel())
        initial_hard = min(total // 2, wrong.numel())
        easy_count = min(total - initial_hard, correct.numel())
        hard_count = total - easy_count
        # Independent streams keep correct samples identical between H/P for
        # identical inputs, even though their hard-sampling draws differ.
        easy = _draw(correct, easy_count, _generator(truth.device, seed + 2 * cls))
        hard_rng = _generator(truth.device, seed + 2 * cls + 1)
        if config["sampling"] == "hard":
            hard = _draw(wrong, hard_count, hard_rng)
        else:
            quotas = balanced_quotas([group.numel() for group in groups], hard_count)
            hard = torch.cat([_draw(group, quota, hard_rng) for group, quota in zip(groups, quotas)])
        chosen = torch.cat((easy, hard))
        indices.append(chosen)
        selected[cls] = torch.bincount(pred[chosen], minlength=4)
    return torch.cat(indices), available, selected


def supervised_contrast(z, labels, temperature):
    """Class-then-patch reduction; singleton classes remain in the class denominator."""
    classes = labels.unique()
    if classes.numel() < 2:
        return z.sum() * 0
    similarity = z @ z.T / temperature
    self_mask = torch.eye(labels.numel(), device=z.device, dtype=torch.bool)
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    positive_count = positives.sum(dim=1)
    log_normalizer = torch.logsumexp(similarity.masked_fill(self_mask, -torch.inf), dim=1)
    log_probability = similarity - log_normalizer[:, None]
    per_anchor = -log_probability.masked_fill(~positives, 0).sum(dim=1) / positive_count.clamp_min(1)
    class_losses = []
    for cls in classes:
        valid = (labels == cls) & (positive_count > 0)
        class_losses.append(per_anchor[valid].mean() if valid.any() else z.sum() * 0)
    return torch.stack(class_losses).mean()


def confusion_contrast_loss(features, logits, target, head, config, seed):
    if features.ndim != 5 or logits.ndim != 5 or target.ndim != 4:
        raise ValueError("confusion_contrast expects B,C,D,H,W features/logits and B,D,H,W labels")
    if (logits.shape[1] != 4 or features.shape[0] != target.shape[0]
            or logits.shape[0] != target.shape[0]
            or features.shape[2:] != target.shape[1:] or logits.shape[2:] != target.shape[1:]):
        raise ValueError("confusion_contrast requires full-resolution aligned features and four logits")
    prediction = logits.detach().argmax(dim=1)
    available = torch.zeros(4, 4, device=features.device, dtype=torch.long)
    selected = torch.zeros_like(available)
    losses, valid_anchors = [], features.new_zeros((), dtype=torch.float32)
    with torch.autocast(device_type=features.device.type, enabled=False):
        for batch in range(target.shape[0]):
            indices, counts, chosen = sample_contrast_voxels(
                target[batch], prediction[batch], config, seed + 104729 * batch)
            available += counts
            selected += chosen
            labels = target[batch].reshape(-1)[indices]
            gathered = features[batch].flatten(1).index_select(1, indices).T.float()
            if labels.unique().numel() < 2:
                losses.append(gathered.sum() * 0)
                continue
            z = F.normalize(head(gathered), p=2, dim=1, eps=1e-8)
            losses.append(supervised_contrast(z, labels, config["temperature"]))
            class_counts = torch.bincount(labels, minlength=4)
            valid_anchors += (class_counts[labels] > 1).sum()
        loss = torch.stack(losses).mean()
    batches = target.shape[0]
    details = {
        "contrast": loss.detach(),
        "selected": selected.sum().float() / batches,
        "valid_anchors": valid_anchors.detach() / batches,
    }
    for cls in range(4):
        for other in range(4):
            details[f"available_{cls}_to_{other}"] = available[cls, other].float() / batches
            details[f"selected_{cls}_to_{other}"] = selected[cls, other].float() / batches
    return loss, details


def feature_gradient_diagnostics(ce, auxiliary, features, scale):
    """Unscaled gradients on shared features; sampled steps only, not an extra update."""
    with torch.autocast(device_type=features.device.type, enabled=False):
        ce_grad = torch.autograd.grad(ce * scale, features, retain_graph=True)[0].detach().float() / scale
        aux_grad = torch.autograd.grad(auxiliary * scale, features, retain_graph=True)[0].detach().float() / scale
        finite = torch.isfinite(ce_grad).all() & torch.isfinite(aux_grad).all()
        if not finite:
            # AMP may skip a step with overflow. Do not write NaN/Inf diagnostics
            # or treat them as zero observations of an otherwise valid norm.
            return {"gradient_finite": finite.float()}
        ce_norm, aux_norm = ce_grad.norm(), aux_grad.norm()
        cosine = (ce_grad.flatten() @ aux_grad.flatten()) / (ce_norm * aux_norm).clamp_min(1e-30)
        return {
            "gradient_ce_norm": ce_norm,
            "gradient_aux_norm": aux_norm,
            "gradient_ratio": aux_norm / ce_norm.clamp_min(1e-30),
            "gradient_cosine": cosine,
            "gradient_finite": finite.float(),
        }
