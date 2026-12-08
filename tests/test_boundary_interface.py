import math

import numpy as np
import pytest
import torch

from light_training.loss.boundary_interface import (
    boundary_interface_loss, normalize_boundary_interface, prepare_boundary_interface_targets,
)
from light_training.loss.segmamba import compute_training_loss
from model_segmamba.experiment import normalize_experiment, resolve_evaluation_config
from test_lesion_hard import trainer


def test_interface_bands_use_face_pairs_and_euclidean_distance():
    target = torch.zeros((2, 7, 7, 7), dtype=torch.uint8)
    target[0, 0, 0, 0] = 1
    target[1, 3, 3, 3] = 2
    target[1, 3, 3, 4] = 3
    outer, inner = prepare_boundary_interface_targets(target)
    outer_mask = torch.zeros(target.numel(), dtype=torch.bool)
    inner_mask = outer_mask.clone()
    outer_mask[outer], inner_mask[inner] = True, True
    outer_mask, inner_mask = outer_mask.reshape(target.shape), inner_mask.reshape(target.shape)
    assert outer_mask[0, 3, 0, 0]  # Two voxels from the background-side endpoint.
    assert not outer_mask[0, 2, 2, 0]
    assert not outer_mask[0, 6, 0, 0]
    assert torch.equal(inner_mask, (target == 2) | (target == 3))
    assert torch.count_nonzero(outer_mask & inner_mask) == 2


@pytest.mark.parametrize("normalization", ["per_interface", "pooled"])
def test_loss_uses_four_logits_and_normalizes_the_same_supervision(normalization):
    target = torch.tensor([[[[0, 2, 0]]], [[[0, 3, 0]]]])
    logits = torch.zeros((2, 4, 1, 1, 3), requires_grad=True)
    config = normalize_experiment({"modules": {}, "loss": {
        "boundary_interface": {"normalization": normalization, "weight": 0.05},
    }})
    # One voxel participates in both tasks, including one from the second patch.
    prepared = (torch.tensor([0, 1, 4]), torch.tensor([4]))
    loss, details = compute_training_loss(logits, target, config, interface_targets=prepared)
    outer_sum = math.log(4) + 2 * math.log(4 / 3)
    inner_sum = math.log(3 / 2)
    expected = ((outer_sum / 3 + inner_sum) / 2 if normalization == "per_interface"
                else (outer_sum + inner_sum) / 4)
    assert loss.item() == pytest.approx(math.log(4) + 0.05 * expected)
    assert details["boundary_interface/wt_outer_voxels"] == 3
    assert details["boundary_interface/tc_inner_voxels"] == 1
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_empty_patch_backward_and_inner_loss_excludes_background():
    labels = torch.zeros((1, 2, 2, 2), dtype=torch.long)
    logits = torch.full((1, 4, 2, 2, 2), 1000, dtype=torch.float16, requires_grad=True)
    config = normalize_boundary_interface({})
    empty = prepare_boundary_interface_targets(labels)
    loss, _ = boundary_interface_loss(logits, labels, empty, config)
    loss.backward()
    assert loss.item() == 0 and not torch.count_nonzero(logits.grad)

    labels[0, 0, 0, 0] = 3
    loss, _ = boundary_interface_loss(logits, labels, (empty[0], torch.tensor([0])), config)
    grad, = torch.autograd.grad(loss, logits)
    assert loss.dtype == torch.float32 and torch.isfinite(grad).all()
    assert not torch.count_nonzero(grad[:, 0])
    assert grad[0, 3, 0, 0, 0] < 0 < grad[0, 2, 0, 0, 0]


def test_snapshot_checks_normalization_and_keeps_legacy_baseline():
    raw = {"modules": {}, "loss": {"boundary_interface": {}}}
    candidate = normalize_experiment(raw)
    assert raw["loss"]["boundary_interface"] == {}
    assert candidate["loss"]["boundary_interface"] == normalize_boundary_interface({})
    assert resolve_evaluation_config(candidate, raw) == candidate
    assert "loss" not in normalize_experiment({"modules": {}})
    with pytest.raises(ValueError, match="differing settings: loss"):
        resolve_evaluation_config(candidate, {"modules": {}, "loss": {
            "boundary_interface": {"normalization": "pooled"},
        }})
    with pytest.raises(ValueError, match="positive finite"):
        normalize_boundary_interface({"weight": float("inf")})
    with pytest.raises(ValueError, match="other auxiliary"):
        normalize_experiment({"modules": {"region_dice": True}, "loss": raw["loss"]})


def test_surface_dice_uses_mm_and_excludes_dually_empty_regions(trainer, monkeypatch):
    monkeypatch.setattr(trainer, "REGIONS", {"WT": (1, 2, 4), "TC": (1, 4)})
    prediction = np.zeros((5, 5, 5), dtype=np.uint8)
    target = np.zeros_like(prediction)
    prediction[2, 2, 2], target[1, 2, 2] = 4, 1
    assert trainer.interface_surface_dice(prediction, target, [2, 1, 1]) == {"WT": 1, "TC": 1}
    assert trainer.interface_surface_dice(prediction, target, [2.5, 1, 1]) == {"WT": 0, "TC": 0}
    prediction[2, 2, 2] = 2
    assert trainer.interface_surface_dice(prediction, target, [2, 1, 1]) == {"WT": 1, "TC": 0}
    target[1, 2, 2] = 2
    assert trainer.interface_surface_dice(prediction, target, [2, 1, 1]) == {"WT": 1, "TC": None}
