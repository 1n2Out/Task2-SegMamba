"""Shared training objective; no model changes or inference-time auxiliary heads."""

import torch
import torch.nn.functional as F

from light_training.loss.absent_region import absent_region_loss
from light_training.loss.boundary_interface import boundary_interface_loss
from light_training.loss.lesion_hard import lesion_hard_loss
from light_training.loss.confusion_contrast import (
    confusion_contrast_loss, contrast_weight, feature_gradient_diagnostics,
)


def region_dice_loss(logits, target):
    """Historical present-region Dice definition, unchanged for old experiments."""
    probs = logits.softmax(dim=1, dtype=torch.float32)
    core = probs[:, 1] + probs[:, 3]
    region_probs = torch.stack((core + probs[:, 2], core, probs[:, 3]), dim=1)
    region_masks = torch.stack((target != 0, (target == 1) | (target == 3), target == 3), dim=1)
    spatial_axes = tuple(range(2, region_probs.ndim))
    target_mass = region_masks.sum(dim=spatial_axes, dtype=torch.float32)
    intersection = (region_probs * region_masks).sum(dim=spatial_axes)
    total_mass = region_probs.sum(dim=spatial_axes) + target_mass
    dice = (2 * intersection + 1e-5) / (total_mass + 1e-5)
    present = target_mass > 0
    patch_loss = ((1 - dice) * present).sum(dim=1) / present.sum(dim=1).clamp_min(1)
    return patch_loss.mean()


def compute_training_loss(logits, target, config, *, absent=None, lesion_targets=None,
                          features=None, contrast_head=None, epoch=None, absolute_step=None,
                          gradient_scale=1.0, interface_targets=None):
    """Keep the baseline CE path and old loss addition order exactly as before."""
    loss = F.cross_entropy(logits, target)
    diagnostics = {"ce": loss.detach()}
    if config.get("modules", {}).get("region_dice", False):
        region = region_dice_loss(logits, target)
        loss = loss + region
        diagnostics["region_dice"] = region.detach()
    absent_config = config.get("loss", {}).get("absent_region")
    if absent_config is not None:
        if absent is None:
            raise ValueError("absent_region requires whole-case absence flags")
        region = absent_config["weight"] * absent_region_loss(
            logits, absent, absent_config["channels"], absent_config["topk_fraction"])
        loss = loss + region
        diagnostics["absent_region_weighted"] = region.detach()
    lesion_config = config.get("loss", {}).get("lesion_hard")
    if lesion_config is not None:
        if lesion_targets is None:
            raise ValueError("lesion_hard requires targets prepared after spatial augmentation")
        auxiliary, details = lesion_hard_loss(logits, target, lesion_targets, lesion_config)
        loss = loss + auxiliary
        diagnostics.update({"lesion_hard/" + key: value for key, value in details.items()})
    contrast_config = config.get("loss", {}).get("confusion_contrast")
    if contrast_config is not None:
        weight = contrast_weight(contrast_config, epoch)
        diagnostics["confusion_contrast/weight"] = logits.new_tensor(weight, dtype=torch.float32)
        if weight:
            if features is None or contrast_head is None or absolute_step is None:
                raise ValueError("confusion_contrast requires features, a training head and an absolute step")
            raw, details = confusion_contrast_loss(
                features, logits, target, contrast_head, contrast_config,
                seed=(config["seed"] + 1000003 * absolute_step) % (2**63 - 1))
            auxiliary = weight * raw
            interval = contrast_config["gradient_interval"]
            if interval and absolute_step % interval == 0:
                details.update(feature_gradient_diagnostics(loss, auxiliary, features, gradient_scale))
            loss = loss + auxiliary
            details["auxiliary"] = auxiliary.detach()
            diagnostics.update({"confusion_contrast/" + key: value for key, value in details.items()})
    interface_config = config.get("loss", {}).get("boundary_interface")
    if interface_config is not None:
        if interface_targets is None:
            raise ValueError("boundary_interface requires targets prepared after spatial augmentation")
        auxiliary, details = boundary_interface_loss(logits, target, interface_targets, interface_config)
        loss = loss + auxiliary
        diagnostics.update({"boundary_interface/" + key: value for key, value in details.items()})
    return loss, diagnostics
