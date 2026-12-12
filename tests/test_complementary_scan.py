"""Scan order, coordinates and checkpoint semantics. CPU tests use a sequence probe."""
import importlib.util
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from model_segmamba.experiment import (
    build_segmamba_model, load_evaluation_model, normalize_experiment, resolve_evaluation_config,
)


class SequenceProbe(nn.Module):
    def __init__(self, *, nslices, bimamba_type, **kwargs):
        super().__init__()
        assert bimamba_type == "v3"
        self.nslices = nslices

    def forward(self, tokens):
        self.tokens = tokens.detach()
        # Identity would hide an incorrect choice of scan direction.
        return tokens.cumsum(1) / tokens.shape[1]


@pytest.fixture
def architecture(monkeypatch):
    stub = ModuleType("mamba_ssm")
    stub.Mamba = SequenceProbe
    # Patch only these modules. PyTorch lazily registers ops during backprop.
    monkeypatch.setitem(sys.modules, "mamba_ssm", stub)
    spec = importlib.util.find_spec("model_segmamba.segmamba")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_configuration():
    active = normalize_experiment({"modules": {"complementary_scan": True}})
    assert not resolve_evaluation_config({})["modules"]["complementary_scan"]
    assert resolve_evaluation_config(active) == active
    for source, target in (({}, active), (active, {"modules": {}})):
        with pytest.raises(ValueError, match="complementary_scan"):
            resolve_evaluation_config(source, target)
    with pytest.raises(ValueError, match="complementary_scan"):
        normalize_experiment({"modules": {"complementary_scan": 1}})


def test_factory_layers_and_weights(architecture):
    torch.manual_seed(42)
    baseline = build_segmamba_model({})
    torch.manual_seed(42)
    candidate = build_segmamba_model({"modules": {"complementary_scan": True}})
    original = baseline.state_dict()
    assert original.keys() == candidate.state_dict().keys()
    assert all(torch.equal(original[k], v) for k, v in candidate.state_dict().items())
    assert len(candidate.vit.stages) == 4
    for stage, control, depth in zip(candidate.vit.stages, baseline.vit.stages, (64, 32, 16, 8)):
        assert [m.complementary_scan for m in control] == [False, False]
        assert [m.complementary_scan for m in stage] == [False, True]
        assert [m.mamba.nslices for m in stage] == [depth, depth]


@pytest.mark.parametrize("with_a", [False, True])
def test_reload_and_forward(architecture, with_a):
    source = {"modules": {"complementary_scan": True, "lightweight_decoder2": with_a}}
    parent = build_segmamba_model(source)
    target = {"modules": {**source["modules"], "encoder5_projection_bypass": with_a}}
    model, surgery = load_evaluation_model(parent.state_dict(), source, target)
    assert (surgery is not None) == with_a
    assert all(stage[1].complementary_scan for stage in model.vit.stages)
    with torch.no_grad():
        # Preserve all four depth/slice counts, limit in-plane CPU memory.
        image = torch.randn(1, 4, 128, 16, 32)
        logits = model(image)
    assert logits.shape == image.shape and torch.isfinite(logits).all()


@pytest.mark.parametrize("n", [64, 32, 16, 8])
def test_v3_scan_paths(architecture, n):
    grid = torch.arange(n**3).reshape(1, 1, n, n, n)
    for enabled in (False, True):
        layer = architecture.MambaLayer(1, num_slices=n, complementary_scan=enabled)
        layer.norm = nn.Identity()
        layer(grid)
        seq = layer.mamba.tokens.flatten()
        # Mirror the bundled v3 chunk/stack spatial branch.
        spatial = torch.stack(seq.chunk(layer.mamba.nslices), dim=-1).flatten()
        if enabled:
            expected = grid.flip(2).transpose(3, 4).flatten()
            spatial_expected = grid.flip(2).permute(0, 1, 4, 3, 2).flatten()
        else:
            expected = grid.flatten()
            spatial_expected = grid.permute(0, 1, 3, 4, 2).flatten()
        assert torch.equal(seq, expected)
        assert torch.equal(spatial, spatial_expected)


def test_inverse_residual_and_gradient(architecture):
    layer = architecture.MambaLayer(2, num_slices=3, complementary_scan=True)
    layer.norm = nn.Identity()
    x = torch.randn(2, 2, 3, 4, 5, requires_grad=True)
    actual = layer(x)
    # Independent reference using explicit (D descending, W, H) coordinates.
    coords = [(d, h, w) for d in reversed(range(3)) for w in range(5) for h in range(4)]
    ordered = torch.stack([x[:, :, d, h, w] for d, h, w in coords], dim=-1).cumsum(-1)
    expected = x.clone()
    for i, (d, h, w) in enumerate(coords):
        expected[:, :, d, h, w] = x[:, :, d, h, w] + ordered[:, :, i] / len(coords)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, x, weights)[0],
                               torch.autograd.grad(expected, x, weights)[0])
    with pytest.raises(ValueError, match="D=3"):
        layer(x[:, :, :2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and the project v3 Mamba")
def test_cuda_v3_forward_backward():
    from model_segmamba.segmamba import MambaLayer

    layer = MambaLayer(48, num_slices=8, complementary_scan=True).cuda()
    assert layer.mamba.bimamba_type == "v3" and layer.mamba.use_fast_path
    x = torch.randn(1, 48, 8, 8, 8, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        y = layer(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.float().square().mean().backward()
    for tensor in (x, layer.mamba.A_log, layer.mamba.A_b_log, layer.mamba.A_s_log):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
