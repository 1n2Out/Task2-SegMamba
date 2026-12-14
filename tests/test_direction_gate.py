"""B2 tests. CPU uses the actual v3 Python code with a differentiable scan stand-in."""
import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType

import pytest
import torch

from model_segmamba.experiment import (
    build_segmamba_model, load_evaluation_model, normalize_experiment, resolve_evaluation_config,
)
from verify_brats2021_direction_gate import candidate_config, zero_gate_copy
from test_lesion_hard import trainer


B2 = {"modules": {"direction_gate": True}}


def _scan(xz, conv, bias, x_proj, dt_proj, a, b, c, skip, **kwargs):
    # Distinguish input order, branch parameters and spatial alignment.
    x, z = xz.chunk(2, dim=1)
    return (x.cumsum(-1) / x.shape[-1] + z) * conv[:, 0, 0].view(1, -1, 1)


@pytest.fixture
def cpu_modules(monkeypatch):
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    # Isolate only the dependencies of these modules, including on CUDA hosts.
    package = ModuleType("mamba_ssm")
    monkeypatch.setitem(sys.modules, "mamba_ssm", package)
    conv = ModuleType("causal_conv1d")
    conv.causal_conv1d_fn = conv.causal_conv1d_update = None
    monkeypatch.setitem(sys.modules, conv.__name__, conv)
    ops = ModuleType("mamba_ssm.ops.selective_scan_interface")
    ops.selective_scan_fn = ops.mamba_inner_fn = ops.bimamba_inner_fn = None
    ops.mamba_inner_fn_no_out_proj = _scan
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    reference = load("_reference_v3", "mamba/mamba_ssm/modules/mamba_simple.py")
    package.Mamba = reference.Mamba
    gated = load("model_segmamba.direction_gate", "model_segmamba/direction_gate.py")
    model = load("model_segmamba.segmamba", "model_segmamba/segmamba.py")
    return gated, model


def test_config_and_checkpoint_policy():
    assert candidate_config() == normalize_experiment(B2)
    assert not resolve_evaluation_config({})["modules"]["direction_gate"]
    assert resolve_evaluation_config(B2) == normalize_experiment(B2)
    for source, target in (({}, B2), (B2, {"modules": {}})):
        with pytest.raises(ValueError, match="direction_gate"):
            resolve_evaluation_config(source, target)
    with pytest.raises(ValueError, match="direction_gate"):
        normalize_experiment({"modules": {"direction_gate": 1}})


def test_training_entrypoint_and_resume(trainer, monkeypatch, tmp_path):
    runs = []

    def capture(args, config, data_root, cache_dir, manifest, run_dir, factory, **kwargs):
        runs.append((config, run_dir.name))
        (run_dir / "run.json").write_text(json.dumps({"config": config}), encoding="utf-8")

    monkeypatch.setattr(trainer.brats2020_data, "load_manifest", lambda _: {"sha256": "fixed"})
    monkeypatch.setattr(trainer, "configure_cpu_threads", lambda _: nullcontext())
    monkeypatch.setattr(trainer, "run_training", capture)
    snapshot = tmp_path / "direction-gate.json"
    snapshot.write_text(json.dumps(candidate_config()), encoding="utf-8")
    flags = ["--config", str(snapshot)]
    trainer.main(flags + ["--smoke", "--stop-after-epoch", "1"], results_dir=tmp_path)
    trainer.main(flags + ["--smoke", "--resume"], results_dir=tmp_path)
    assert runs[0] == runs[1] and runs[0][1] == "smoke-direction-gate"
    trainer.main(flags, results_dir=tmp_path)
    config, directory = runs[-1]
    assert directory == "segmamba-direction-gate"
    assert [k for k, enabled in config["modules"].items() if enabled] == ["direction_gate"]
    assert "loss" not in config and config["seed"] == 42
    snapshot.write_text('{"modules": {}}', encoding="utf-8")
    with pytest.raises(SystemExit):
        trainer.main(flags + ["--resume", "--run-dir", str(tmp_path / directory)])


def test_per_position_weights(cpu_modules):
    gated, _ = cpu_modules
    head = gated.DirectionGate(2, 1)
    tokens = torch.tensor([[[-1., 0.], [0., 0.], [1., 0.]]])
    sequence, spatial = torch.randn(2, 1, 4, 3)
    with torch.no_grad():
        head.weight[0, 0] = torch.atanh(torch.tensor(0.5))
    # g = -0.5, 0, +0.5 at the three positions, shared over inner channels.
    expected = sequence * torch.tensor([1.25, 1., 0.75]) + spatial * torch.tensor([0.5, 1., 1.5])
    torch.testing.assert_close(head(tokens, sequence, spatial), expected)


def test_layer_alignment_gradients_and_update(cpu_modules):
    _, model = cpu_modules
    torch.manual_seed(42)
    original = model.MambaLayer(8, num_slices=3)
    torch.manual_seed(42)
    candidate = model.MambaLayer(8, num_slices=3, direction_gate=True)
    x = torch.randn(2, 8, 3, 4, 5, requires_grad=True)
    out = candidate(x)
    reference = original(x)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    out.square().mean().backward()
    reference.square().mean().backward()
    for name, param in original.named_parameters():
        if param.grad is not None:
            torch.testing.assert_close(param.grad, dict(candidate.named_parameters())[name].grad)
    gate = candidate.mamba.direction_gate
    for p in gate.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    torch.optim.SGD(gate.parameters(), lr=0.1).step()
    updated = candidate(x)
    assert not torch.equal(updated, reference)
    restored = model.MambaLayer(8, num_slices=3, direction_gate=True)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), updated, rtol=0, atol=0)
    with pytest.raises(ValueError, match="D=3"):
        candidate(x[:, :, :2])


def test_full_model_rng_parameter_count_and_logits(cpu_modules):
    torch.manual_seed(42)
    baseline = build_segmamba_model({}).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    candidate = build_segmamba_model(B2).eval()
    assert torch.equal(torch.get_rng_state(), rng)
    shared = baseline.state_dict()
    state = candidate.state_dict()
    for name, value in shared.items():
        assert torch.equal(value, state[name]), name
    extra = set(state) - set(shared)
    assert len(extra) == 16
    assert all(".mamba.direction_gate." in k and not state[k].count_nonzero() for k in extra)
    assert sum(p.numel() for p in candidate.parameters()) == 67_417_644
    assert sum(state[k].numel() for k in extra) == 1448
    assert not any(layer.complementary_scan for stage in candidate.vit.stages for layer in stage)
    with torch.no_grad():
        x = torch.randn(1, 4, 128, 16, 32)
        torch.testing.assert_close(candidate(x), baseline(x), rtol=0, atol=0)
    del candidate, state
    # Simulate a trained checkpoint with different shared tensors.
    with torch.no_grad():
        next(baseline.parameters()).add_(0.1)
        copied = zero_gate_copy(baseline, B2)
        torch.testing.assert_close(copied(x), baseline(x), rtol=0, atol=0)
        copied.vit.stages[0][0].mamba.direction_gate.bias.fill_(0.5)
        restored, _ = load_evaluation_model(copied.state_dict(), B2, B2)
        torch.testing.assert_close(restored(x), copied(x), rtol=0, atol=0)
    del baseline, copied, restored
    with pytest.raises(RuntimeError, match="direction_gate"):
        load_evaluation_model(shared, B2, B2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the project's CUDA v3 kernels")
def test_cuda_v3_gate_amp():
    from model_segmamba.segmamba import MambaLayer

    torch.manual_seed(42)
    baseline = MambaLayer(48, num_slices=8).cuda()
    torch.manual_seed(42)
    candidate = MambaLayer(48, num_slices=8, direction_gate=True).cuda()
    x = torch.randn(1, 48, 8, 8, 8, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        out = candidate(x)
        torch.testing.assert_close(out, baseline(x), rtol=0, atol=0)
    out.float().square().mean().backward()
    mixer = candidate.mamba
    for tensor in (x, mixer.A_log, mixer.A_b_log, mixer.A_s_log, *mixer.direction_gate.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert mixer.direction_gate.weight.grad.abs().sum() > 0
