"""Independent numeric/gradient and synthetic trainer integration checks.

The trainer fixture substitutes only external dataset I/O and Windows flock;
these checks do not run real BraTS cases or CUDA/Mamba kernels.
"""

import importlib.util
import io
import json
import math
import sys
import types
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from light_training.loss.lesion_hard import (
    LESION_HARD_DEFAULTS, lesion_hard_loss, normalize_lesion_hard, prepare_lesion_hard_targets,
)
from light_training.loss.segmamba import compute_training_loss
from model_segmamba.experiment import normalize_experiment, resolve_evaluation_config, load_evaluation_model


ROOT = Path(__file__).resolve().parents[1]


def settings(**overrides):
    return normalize_lesion_hard(overrides)


def auxiliary(logits, target, **overrides):
    config = settings(**overrides)
    prepared = prepare_lesion_hard_targets(target.cpu(), config)
    return lesion_hard_loss(logits, target, prepared, config)


def test_configuration_defaults_snapshot_and_legacy_matching():
    raw = {"modules": {}, "loss": {"lesion_hard": {}}}
    config = normalize_experiment(raw)
    assert config["loss"]["lesion_hard"] == LESION_HARD_DEFAULTS
    assert raw["loss"]["lesion_hard"] == {}
    assert resolve_evaluation_config(config, raw) == config
    modified = deepcopy(raw)
    modified["loss"]["lesion_hard"]["weight"] = 0.2
    with pytest.raises(ValueError, match="loss"):
        resolve_evaluation_config(config, modified)
    with pytest.raises(ValueError, match="loss"):
        resolve_evaluation_config(config, {"modules": {}})
    bypass = deepcopy(raw)
    bypass["modules"]["encoder5_projection_bypass"] = True
    assert resolve_evaluation_config(config, bypass)["loss"] == config["loss"]
    assert "loss" not in normalize_experiment({"modules": {}})


@pytest.mark.parametrize("bad", [
    {"weight": 0}, {"weight": True}, {"weight": "0.1"}, {"weight": float("nan")},
    {"gamma": float("inf")}, {"gamma": -1}, {"component_smoothing": 0},
    {"negative_fraction": 0}, {"negative_fraction": 1.01}, {"boundary_radius": True},
    {"boundary_radius": 1.5}, {"boundary_radius": -1}, {"lesion_weight": -1},
    {"lesion_weight": 0, "hard_weight": 0}, {"unrecognized": 1}, [],
])
def test_invalid_configuration_rejected(bad):
    with pytest.raises(ValueError, match="lesion_hard"):
        normalize_experiment({"modules": {}, "loss": {"lesion_hard": bad}})


def test_26_connectivity_and_smoothed_component_mass():
    target = torch.zeros(1, 7, 7, 7, dtype=torch.long)
    target[0, 0, 0, 0] = 3
    target[0, 3:5, 3:5, 3:5] = 3
    config = settings(component_smoothing=32)
    prepared = prepare_lesion_hard_targets(target, config)
    weights = prepared["component_weights"]
    assert prepared["component_counts"].tolist() == [2]
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
    assert (weights[target != 3] == 0).all()
    # A singleton's total mass is 1/33 versus the eight-voxel lesion's 8/40.
    expected_singleton = (1 / 33) / (1 / 33 + 8 / 40)
    assert weights[0, 0, 0, 0].item() == pytest.approx(expected_singleton)
    assert weights[0, 3:5, 3:5, 3:5].sum().item() == pytest.approx(1 - expected_singleton)
    target.zero_()
    target[0, 0, 0, 0] = target[0, 1, 1, 1] = 3
    prepared = prepare_lesion_hard_targets(target, config)
    assert prepared["component_counts"].tolist() == [1]
    assert prepared["component_weights"][0, 0, 0, 0].item() == 0.5


def test_boundary_band_has_no_wraparound_or_positive_voxels():
    target = torch.zeros(1, 5, 5, 5, dtype=torch.long)
    target[0, 0, 0, 0] = 3
    band = prepare_lesion_hard_targets(target, settings(boundary_radius=1))["negative_band"]
    expected = torch.zeros_like(band)
    expected[0, :2, :2, :2] = True
    expected[0, 0, 0, 0] = False
    assert torch.equal(band, expected)


def test_loss_matches_independent_uniform_probability_calculation():
    target = torch.zeros(2, 3, 3, 3, dtype=torch.long)
    target[0, 1, 1, 1] = 3  # The second patch has no ET.
    logits = torch.zeros(2, 4, 3, 3, 3, requires_grad=True)
    value, details = auxiliary(logits, target)
    ce = math.log(4)
    expected_lesion = ce / 2  # Patch average includes the empty patch as zero.
    expected_positive = 0.75 ** 2 * ce / 2
    expected_negative = 0.25 ** 2 * ce
    expected_hard = 0.5 * (expected_positive + expected_negative)
    assert details["lesion"].item() == pytest.approx(expected_lesion)
    assert details["hard_positive"].item() == pytest.approx(expected_positive)
    assert details["hard_negative"].item() == pytest.approx(expected_negative)
    assert value.item() == pytest.approx(0.1 * (expected_lesion + expected_hard))
    assert not any(term.requires_grad for term in details.values())
    value.backward()
    assert torch.isfinite(logits.grad).all()


def test_hard_negative_uses_true_class_and_includes_remote_false_positive():
    target = torch.zeros(1, 5, 5, 5, dtype=torch.long)
    target[0, 0, 0, 0] = 3
    target[0, 4, 4, 4] = 1  # A distant nonenhancing core mistaken for ET.
    logits = torch.zeros(1, 4, 5, 5, 5)
    logits[:, 0] = 6
    logits[0, :, 4, 4, 4] = torch.tensor([0.0, 0.0, 0.0, 8.0])
    logits.requires_grad_()
    loss, details = auxiliary(logits, target, lesion_weight=0, boundary_radius=1, negative_fraction=0.001)
    assert details["selected_negative_voxels_per_patch"].item() == 8  # Seven nearby + one remote.
    loss.backward()
    assert logits.grad[0, 3, 0, 0, 0] < 0  # Raise ET on a missed true lesion.
    assert logits.grad[0, 3, 4, 4, 4] > 0  # Lower ET on the false positive.
    assert logits.grad[0, 1, 4, 4, 4] < 0  # Recover actual class 1, not background.
    assert logits.grad[0, :, 2, 2, 2].abs().sum() == 0  # Outside both selections.


@pytest.mark.parametrize("target_class", [0, 1, 2, 3])
@pytest.mark.parametrize("lesion_weight,hard_weight", [(1, 1), (1, 0), (0, 1)])
def test_empty_full_and_ablation_backward(target_class, lesion_weight, hard_weight):
    target = torch.full((1, 3, 3, 3), target_class, dtype=torch.long)
    logits = torch.zeros(1, 4, 3, 3, 3, requires_grad=True)
    loss, details = auxiliary(logits, target, lesion_weight=lesion_weight, hard_weight=hard_weight)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    if target_class != 3:
        assert details["lesion"] == 0 and details["hard_positive"] == 0
    else:
        assert details["hard_negative"] == 0
    if hard_weight == 0:
        assert details["hard"] == 0


def test_empty_patch_does_not_double_negative_weight():
    logits = torch.zeros(1, 4, 3, 3, 3, requires_grad=True)
    target = torch.zeros(1, 3, 3, 3, dtype=torch.long)
    loss, details = auxiliary(logits, target, lesion_weight=0)
    assert loss.item() == pytest.approx(0.1 * 0.5 * 0.25 ** 2 * math.log(4))
    assert details["hard_positive"] == 0


def test_fp16_extreme_logits_are_accumulated_in_fp32():
    logits = torch.full((1, 4, 2, 2, 2), -1000.0, dtype=torch.float16)
    logits[:, 0] = 1000
    logits.requires_grad_()
    target = torch.full((1, 2, 2, 2), 3, dtype=torch.long)
    loss, _ = auxiliary(logits, target)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_disabled_path_is_exactly_baseline_in_value_and_gradient():
    torch.manual_seed(42)
    target = torch.randint(0, 4, (2, 4, 4, 4))
    logits = torch.randn(2, 4, 4, 4, 4, requires_grad=True)
    expected = F.cross_entropy(logits, target)
    actual, _ = compute_training_loss(logits, target, normalize_experiment({"modules": {}}))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                               torch.autograd.grad(expected, logits)[0], rtol=0, atol=0)


def test_checkpoint_roundtrip_keeps_model_and_loss_settings():
    factory = lambda config: torch.nn.Conv3d(4, 4, 1)
    model = factory({})
    config = normalize_experiment({"modules": {}, "loss": {"lesion_hard": {}}})
    data = torch.randn(1, 4, 4, 4, 4)
    target = torch.randint(0, 4, (1, 4, 4, 4))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    prepared = prepare_lesion_hard_targets(target, config["loss"]["lesion_hard"])
    for _ in range(3):
        optimizer.zero_grad()
        loss, _ = compute_training_loss(model(data), target, config, lesion_targets=prepared)
        loss.backward()
        optimizer.step()
    stream = io.BytesIO()
    torch.save({"model": model.state_dict(), "config": config}, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    assert restored["config"] == config
    loaded, surgery = load_evaluation_model(restored["model"], config, config, factory)
    assert surgery is None
    torch.testing.assert_close(loaded(data), model(data), rtol=0, atol=0)
    assert loaded.state_dict().keys() == factory({}).state_dict().keys()


@pytest.fixture
def trainer(monkeypatch, tmp_path):
    """Import the real entry point without the unsynced sibling common package."""
    if sys.platform == "win32":
        monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(
            flock=lambda *args: None, LOCK_EX=1, LOCK_NB=2))
    data = types.ModuleType("brats2020.data")
    data.DATASET_NAME = "synthetic"
    data.DEFAULT_CACHE_DIR = data.DEFAULT_DATA_ROOT = tmp_path
    def unavailable(*args, **kwargs):
        raise AssertionError("Real dataset I/O must not run in this test")
    for name in ("check_cache", "load_manifest", "open_case", "save_prediction", "write_json"):
        setattr(data, name, unavailable)
    package = types.ModuleType("brats2020")
    package.data = data
    metrics = types.ModuleType("brats2020.metrics")
    metrics.METRICS, metrics.REGIONS = (), ("WT", "TC", "ET")
    for name in ("evaluate_regions", "summarize", "summarize_et"):
        setattr(metrics, name, unavailable)
    for name, module in (("brats2020", package), ("brats2020.data", data), ("brats2020.metrics", metrics)):
        monkeypatch.setitem(sys.modules, name, module)
    original_path = sys.path[:]
    spec = importlib.util.spec_from_file_location("_test_brats_trainer", ROOT / "train_brats2020.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path[:] = original_path


@pytest.mark.parametrize("sampling,absent", [(False, False), (True, False), (False, True), (True, True)])
def test_augmented_batch_and_legacy_optional_fields(trainer, monkeypatch, sampling, absent):
    class Volumes:
        case_ids = ["positive", "negative"]
        metadata = {"positive": {"label_voxel_counts": {"4": 1}},
                    "negative": {"label_voxel_counts": {"4": 0}}}
        def __len__(self):
            return 2
    raw = torch.zeros(1, 1, 5, 5, 5)
    raw[0, 0, 0, 0, 0] = 4
    sampled = {"data": torch.ones(1, 4, 5, 5, 5), "seg": raw, "keys": np.array([0])}
    monkeypatch.setattr(trainer, "DataLoaderMultiProcess", lambda *args, **kwargs: iter([sampled]))
    def augment(**batch):
        # Move the component so using pre-augmentation geometry would fail.
        return {**batch, "seg": torch.flip(batch["seg"], dims=[-1])}
    monkeypatch.setattr(trainer, "get_train_transforms", lambda *args, **kwargs: augment)
    config = {"seed": 42, "epochs": 1, "steps_per_epoch": 1, "patch_size": [5] * 3,
              "batch_size": 1, "foreground_probability": 0.33, "loss": {"lesion_hard": settings()}}
    if sampling:
        config["et_absent_probability"] = 0.15
    if absent:
        config["loss"]["absent_region"] = {"labels": [4], "channels": [3], "weight": 1, "topk_fraction": 0.001}
    batches = trainer.TrainingBatches(Volumes(), config)
    batch = next(iter(torch.utils.data.DataLoader(batches, batch_size=None, num_workers=0)))
    assert len(batch) == 3 + int(sampling) + int(absent)
    assert batch[1][0, 0, 0, 4] == 3
    assert batch[-1]["component_weights"][0, 0, 0, 4] == 1
    assert batch[-1]["component_weights"][0, 0, 0, 0] == 0
    loss, details = trainer.compute_training_loss(
        torch.zeros(1, 4, 5, 5, 5, requires_grad=True), batch[1].long(), config,
        absent=batch[2 + int(sampling)] if absent else None, lesion_targets=batch[-1],
    )
    loss.backward()
    assert torch.isfinite(loss) and "lesion_hard/auxiliary" in details


def test_entrypoint_naming_resume_and_background_snapshot(trainer, monkeypatch, tmp_path):
    monkeypatch.setattr(trainer.brats2020_data, "load_manifest", lambda path: {"sha256": "synthetic"})
    monkeypatch.setattr(trainer, "configure_cpu_threads", lambda threads: nullcontext())
    captured = []
    def capture(args, config, data_root, cache_dir, manifest, run_dir, model_factory, **kwargs):
        captured.append((deepcopy(config), run_dir))
        (run_dir / "run.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    monkeypatch.setattr(trainer, "run_training", capture)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"modules": {}, "loss": {"lesion_hard": {}}}), encoding="utf-8")
    trainer.main(["--config", str(path)], results_dir=tmp_path / "results")
    config, run_dir = captured[-1]
    assert run_dir.name == "segmamba-lesion-hard"
    assert config["loss"]["lesion_hard"] == LESION_HARD_DEFAULTS
    trainer.main(["--resume", "--run-dir", str(run_dir)], results_dir=tmp_path / "results")
    assert captured[-1][0] == config
    modified = {"modules": {}, "loss": {"lesion_hard": {"weight": 0.2}}}
    path.write_text(json.dumps(modified), encoding="utf-8")
    with pytest.raises(SystemExit):
        trainer.main(["--resume", "--run-dir", str(run_dir), "--config", str(path)])
    backgrounds = []
    monkeypatch.setattr(trainer, "start_background", lambda directory, lock, experiment: backgrounds.append(experiment))
    trainer.main(["--config", str(path), "--background"], results_dir=tmp_path / "background")
    assert backgrounds == [normalize_experiment(modified)]
    for key, suffix in (("hard_weight", "lesion-only"), ("lesion_weight", "hard-only")):
        path.write_text(json.dumps({"modules": {}, "loss": {"lesion_hard": {key: 0}}}), encoding="utf-8")
        trainer.main(["--config", str(path)], results_dir=tmp_path / "ablations")
        assert captured[-1][1].name == "segmamba-lesion-hard-" + suffix
