"""Numeric and synthetic CPU checks; no claims about real BraTS or CUDA/Mamba."""

import json
import math
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from light_training.loss.confusion_contrast import (
    CONFUSION_CONTRAST_DEFAULTS, balanced_quotas, confusion_contrast_loss, contrast_weight,
    make_contrast_head, normalize_confusion_contrast, sample_contrast_voxels, supervised_contrast,
)
from light_training.loss.segmamba import compute_training_loss
from model_segmamba.experiment import load_evaluation_model, normalize_experiment, resolve_evaluation_config
from test_lesion_hard import trainer  # Existing fixture substitutes external data I/O and Windows flock.


def settings(**kwargs):
    return normalize_confusion_contrast(kwargs)


@pytest.mark.parametrize("bad", [
    {"sampling": "unknown"}, {"samples_per_class": True}, {"samples_per_class": 0},
    {"temperature": 0}, {"temperature": float("nan")}, {"weight": float("inf")},
    {"weight": True}, {"warmup_epochs": -1}, {"ramp_epochs": 0},
    {"gradient_interval": -1}, {"projection_channels": 1.5}, {"typo": 1}, [],
])
def test_invalid_settings(bad):
    with pytest.raises(ValueError, match="confusion_contrast"):
        normalize_experiment({"modules": {}, "loss": {"confusion_contrast": bad}})


def test_config_snapshot_schedule_and_evaluation_matching():
    raw = {"modules": {}, "loss": {"confusion_contrast": {}}}
    normalized = normalize_experiment(raw)
    params = normalized["loss"]["confusion_contrast"]
    assert params == CONFUSION_CONTRAST_DEFAULTS
    assert raw["loss"]["confusion_contrast"] == {}
    assert [contrast_weight(params, epoch) for epoch in (1, 10, 11, 15, 20, 100)] == pytest.approx(
        [0, 0, 0.001, 0.005, 0.01, 0.01])
    assert resolve_evaluation_config(normalized, raw) == normalized
    with pytest.raises(ValueError, match="loss"):
        resolve_evaluation_config(normalized, {"modules": {}})
    with pytest.raises(ValueError, match="loss"):
        resolve_evaluation_config(normalized, {"modules": {}, "loss": {"confusion_contrast": {"sampling": "hard"}}})
    with pytest.raises(ValueError, match="other auxiliary"):
        normalize_experiment({"modules": {}, "loss": {"confusion_contrast": {}, "lesion_hard": {}}})


def test_projection_initialization_does_not_change_rng_and_matches_between_arms():
    torch.manual_seed(123)
    state = torch.get_rng_state().clone()
    first = make_contrast_head(48, settings(), 42)
    assert torch.equal(torch.get_rng_state(), state)
    second = make_contrast_head(48, settings(sampling="hard"), 42)
    for key in first.state_dict():
        torch.testing.assert_close(first.state_dict()[key], second.state_dict()[key], rtol=0, atol=0)
    assert sum(p.numel() for p in first.parameters()) == 5216


def test_capacity_allocation_and_empty_groups():
    assert balanced_quotas([600, 300, 100], 60) == [20, 20, 20]
    assert balanced_quotas([1, 8, 100], 64) == [1, 8, 55]
    assert balanced_quotas([0, 20, 100], 9) == [0, 5, 4]
    assert balanced_quotas([0, 0, 0], 0) == [0, 0, 0]
    with pytest.raises(ValueError):
        balanced_quotas([1, 2, 3], 7)


def test_pair_sampling_independent_budgets_true_direction_and_correct_samples():
    # 1000 wrong ET and 1000 correct ET, plus tiny other true classes.
    truth = torch.cat((torch.full((2000,), 3), torch.tensor([0, 0, 1, 2])))
    pred = torch.cat((torch.ones(600), torch.full((300,), 2), torch.zeros(100),
                      torch.full((1000,), 3), torch.tensor([0, 3, 1, 3]))).long()
    state = torch.get_rng_state().clone()
    p, available, selected_p = sample_contrast_voxels(truth, pred, settings(samples_per_class=120), 42)
    h, same_available, selected_h = sample_contrast_voxels(
        truth, pred, settings(samples_per_class=120, sampling="hard"), 42)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(available, same_available)
    assert available[3].tolist() == [100, 600, 300, 1000]
    assert available[0, 3] == 1  # False positive is not counted as ET->background.
    assert selected_p[3].tolist() == [20, 20, 20, 60]
    assert torch.equal(selected_p.sum(1), selected_h.sum(1))
    assert torch.equal(selected_p.diag(), selected_h.diag())
    assert set(p[pred[p] == truth[p]].tolist()) == set(h[pred[h] == truth[h]].tolist())
    assert p.unique().numel() == p.numel() == 124
    repeat, _, _ = sample_contrast_voxels(truth, pred, settings(samples_per_class=120), 42)
    assert torch.equal(p, repeat)
    with pytest.raises(ValueError, match="mapped"):
        sample_contrast_voxels(torch.tensor([4]), torch.tensor([3]), settings(), 42)


def test_sampling_fill_from_available_side_without_replacement():
    for prediction in (0, 1):  # All correct or all wrong.
        target = torch.zeros(17, dtype=torch.long)
        pred = torch.full_like(target, prediction)
        for sampling in ("hard", "pair_balanced"):
            chosen, _, counts = sample_contrast_voxels(target, pred, settings(sampling=sampling), 3)
            assert sorted(chosen.tolist()) == list(range(17))
            assert counts[0, prediction] == 17


def test_supcon_value_and_gradient_against_explicit_pairs_with_singleton():
    z = F.normalize(torch.tensor([[1., 2.], [2., 1.], [-1., 1.], [-2., 1.], [1., -1.]],
                                 dtype=torch.float64), dim=1).requires_grad_()
    labels = torch.tensor([0, 0, 1, 1, 2])
    actual = supervised_contrast(z, labels, 0.7)
    class_losses = []
    for cls in (0, 1, 2):
        anchors = []
        for i, label in enumerate(labels.tolist()):
            if label != cls:
                continue
            positive = [j for j in range(len(labels)) if j != i and labels[j] == label]
            if not positive:
                continue
            denominator = sum(torch.exp((z[i] * z[j]).sum() / 0.7) for j in range(len(labels)) if i != j)
            anchors.append(-sum(torch.log(torch.exp((z[i] * z[j]).sum() / 0.7) / denominator)
                                for j in positive) / len(positive))
        class_losses.append(sum(anchors) / len(anchors) if anchors else z.sum() * 0)
    expected = sum(class_losses) / 3
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, z)[0],
                               torch.autograd.grad(expected, z)[0], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("labels", [[0], [0, 0, 0], [0, 1]])
def test_missing_positive_or_negative_has_finite_zero_gradient(labels):
    z = torch.randn(len(labels), 5, requires_grad=True)
    value = supervised_contrast(z, torch.tensor(labels), 0.1)
    assert value.item() == 0
    value.backward()
    torch.testing.assert_close(z.grad, torch.zeros_like(z))


def test_auxiliary_gradient_reaches_features_but_not_selection_logits():
    params = settings(samples_per_class=8, gradient_interval=0)
    features = torch.randn(2, 6, 3, 3, 3, requires_grad=True)
    logits = torch.randn(2, 4, 3, 3, 3, requires_grad=True)
    target = (torch.arange(54) % 4).reshape(2, 3, 3, 3)
    head = make_contrast_head(6, params, 42)
    value, details = confusion_contrast_loss(features, logits, target, head, params, 42)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in head.parameters()) > 0
    assert logits.grad is None
    assert details["selected"] <= 32
    assert not any(item.requires_grad for item in details.values())


def test_warmup_exact_ce_and_shared_feature_diagnostics():
    params = settings(warmup_epochs=1, ramp_epochs=1, samples_per_class=8, gradient_interval=1)
    config = {"seed": 42, "loss": {"confusion_contrast": params}}
    features = torch.randn(1, 6, 2, 2, 2, requires_grad=True)
    logits = nn.Conv3d(6, 4, 1)(features)
    target = (torch.arange(8) % 4).reshape(1, 2, 2, 2)
    expected = F.cross_entropy(logits, target)
    warmup, _ = compute_training_loss(logits, target, config, epoch=1)
    torch.testing.assert_close(warmup, expected, rtol=0, atol=0)
    head = make_contrast_head(6, params, 42)
    loss, details = compute_training_loss(
        logits, target, config, features=features, contrast_head=head, epoch=2, absolute_step=2, gradient_scale=128)
    assert details["confusion_contrast/gradient_finite"] == 1
    assert -1.0001 <= details["confusion_contrast/gradient_cosine"] <= 1.0001
    assert details["confusion_contrast/gradient_aux_norm"] > 0
    loss.backward()
    assert torch.isfinite(features.grad).all()


def test_entrypoint_seed_smoke_control_and_resume(trainer, monkeypatch, tmp_path):
    manifests, captured = [], []
    def manifest(path):
        manifests.append(path.name)
        return {"sha256": "fixed-seed42-manifest"}
    monkeypatch.setattr(trainer.brats2020_data, "load_manifest", manifest)
    monkeypatch.setattr(trainer, "configure_cpu_threads", lambda threads: nullcontext())
    def capture(args, config, data_root, cache_dir, manifest, run_dir, model_factory, **kwargs):
        captured.append((deepcopy(config), run_dir))
        (run_dir / "run.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    monkeypatch.setattr(trainer, "run_training", capture)
    path = tmp_path / "candidate.json"
    raw = {"modules": {}, "loss": {"confusion_contrast": {}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    trainer.main(["--config", str(path)], results_dir=tmp_path / "formal")
    cfg, directory = captured[-1]
    assert directory.name == "segmamba-confusion-pair-seed42"
    assert cfg["loss"]["confusion_contrast"]["warmup_epochs"] == 10
    trainer.main(["--config", str(path), "--seed", "17"], results_dir=tmp_path / "formal")
    cfg17, directory17 = captured[-1]
    assert directory17.name.endswith("-seed17")
    trainer.main(["--resume", "--run-dir", str(directory17)])
    assert captured[-1][0] == cfg17
    with pytest.raises(SystemExit):
        trainer.main(["--resume", "--run-dir", str(directory17), "--seed", "42"])
    trainer.main(["--config", str(path), "--smoke"], results_dir=tmp_path / "smoke")
    smoke, smoke_dir = captured[-1]
    assert smoke["loss"]["confusion_contrast"]["warmup_epochs"] == 0
    assert smoke["loss"]["confusion_contrast"]["ramp_epochs"] == 1
    trainer.main(["--config", str(path), "--smoke", "--resume", "--run-dir", str(smoke_dir)])
    assert captured[-1][0] == smoke
    assert json.loads(path.read_text()) == raw
    raw["loss"]["confusion_contrast"]["sampling"] = "hard"
    path.write_text(json.dumps(raw), encoding="utf-8")
    trainer.main(["--config", str(path)], results_dir=tmp_path / "formal")
    assert captured[-1][1].name == "segmamba-hard-contrast-seed42"
    assert all(name == "split_seed42.json" for name in manifests)
    snapshots = []
    monkeypatch.setattr(trainer, "start_background", lambda directory, lock, experiment: snapshots.append(deepcopy(experiment)))
    trainer.main(["--config", str(path), "--background", "--smoke"], results_dir=tmp_path / "background")
    assert snapshots[0]["loss"]["confusion_contrast"]["warmup_epochs"] == 0


class TinySegmentation(nn.Module):
    feat_size = [6]

    def __init__(self, config):
        super().__init__()
        self.feature = nn.Conv3d(4, 6, 1)
        self.out = nn.Conv3d(6, 4, 1)

    def forward(self, image, return_features=False):
        features = torch.tanh(self.feature(image))
        logits = self.out(features)
        return (logits, features) if return_features else logits


def test_actual_training_loop_resume_auxiliary_checkpoint_and_inference(trainer, monkeypatch, tmp_path):
    # Run the real training loop on CPU; replace only CUDA runtime plumbing and
    # external dataset/validation. This does not test GPU AMP or Mamba kernels.
    class Scaler:
        def get_scale(self): return 1.0
        def scale(self, value): return value
        def unscale_(self, optimizer): pass
        def step(self, optimizer): optimizer.step()
        def update(self): pass
        def state_dict(self): return {}
        def load_state_dict(self, state): pass
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda device: SimpleNamespace(name="CPU test stand-in", total_memory=32 * 2**30),
        set_per_process_memory_fraction=lambda *args: None, amp=SimpleNamespace(GradScaler=Scaler),
        get_rng_state=lambda device: torch.tensor([0], dtype=torch.uint8),
        set_rng_state=lambda *args: None, max_memory_reserved=lambda device: 0)
    class TorchProxy:
        cuda = fake_cuda
        device = staticmethod(lambda value: torch.device("cpu"))
        autocast = staticmethod(lambda *args, **kwargs: nullcontext())
        def __getattr__(self, name): return getattr(torch, name)
    monkeypatch.setattr(trainer, "torch", TorchProxy())
    class Batches(torch.utils.data.Dataset):
        et_absent = None
        def __init__(self, volumes, config): pass
        def __len__(self): return 6
        def __getitem__(self, step):
            image = torch.randn(1, 4, 2, 2, 2, generator=torch.Generator().manual_seed(42 + step))
            target = (torch.arange(8) % 4).reshape(1, 2, 2, 2)
            return image, target
    monkeypatch.setattr(trainer, "TrainingBatches", Batches)
    monkeypatch.setattr(trainer, "make_inferer", lambda *args: None)
    monkeypatch.setattr(trainer, "validate", lambda model, volumes, inferer, config, path:
                        {"mean_dice": int(path.name.split("_")[-1]) / 10})
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(trainer, "write_json", write_json)
    params = settings(samples_per_class=4, warmup_epochs=1, ramp_epochs=1, gradient_interval=2)
    config = {
        **normalize_experiment({"modules": {}, "loss": {"confusion_contrast": params}}),
        "seed": 42, "cache_dir": str(tmp_path), "allocator_gib": 18, "learning_rate": 0.01,
        "weight_decay": 3e-5, "epochs": 3, "steps_per_epoch": 2, "val_interval": 1,
        "early_stopping": {**trainer.EARLY_STOPPING_DEFAULTS, "enabled": False},
    }
    args = SimpleNamespace(resume=False, stop_after_epoch=None, workers=0)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir()
    resumed.mkdir()
    trainer.train(args, deepcopy(config), [0], [0], full, TinySegmentation)
    args.stop_after_epoch = 1
    trainer.train(args, deepcopy(config), [0], [0], resumed, TinySegmentation)
    before = torch.load(resumed / "latest.pth", weights_only=True)
    initial_head = make_contrast_head(6, params, 42)
    for key, value in initial_head.state_dict().items():
        torch.testing.assert_close(before["contrast_head"][key], value, rtol=0, atol=0)
    args.resume, args.stop_after_epoch = True, None
    trainer.train(args, deepcopy(config), [0], [0], resumed, TinySegmentation)
    expected = torch.load(full / "latest.pth", weights_only=True)
    actual = torch.load(resumed / "latest.pth", weights_only=True)
    for part in ("model", "contrast_head"):
        for key in expected[part]:
            torch.testing.assert_close(actual[part][key], expected[part][key], rtol=0, atol=0)
    assert any(not torch.equal(actual["contrast_head"][key], value) for key, value in initial_head.state_dict().items())
    assert len(actual["optimizer"]["param_groups"][0]["params"]) == 8  # Four main + four auxiliary tensors.
    history = json.loads((resumed / "history/epoch_003.json").read_text())
    assert history["loss_component_observations"]["confusion_contrast/gradient_ratio"] == 1
    assert history["loss_components"]["confusion_contrast/gradient_finite"] == 1
    loaded, surgery = load_evaluation_model(actual["model"], config, config, TinySegmentation)
    assert surgery is None and loaded(torch.randn(1, 4, 2, 2, 2)).shape == (1, 4, 2, 2, 2)
    assert set(actual["model"]) == set(TinySegmentation(config).state_dict())
    del actual["contrast_head"]
    trainer.save_checkpoint(resumed / "latest.pth", actual)
    args.stop_after_epoch = 3
    actual["epoch"] = 2
    trainer.save_checkpoint(resumed / "latest.pth", actual)
    with pytest.raises(ValueError, match="missing its auxiliary head"):
        trainer.train(args, config, [0], [0], resumed, TinySegmentation)
