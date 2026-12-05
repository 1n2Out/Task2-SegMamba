"""Frozen encoder5 projection surgery, independent of Mamba CUDA extensions."""

import torch
from torch import nn


class Encoder5ProjectionBypass(nn.Module):
    """Keep encoder5's learned projection path and remove its main convolutions."""

    def __init__(self, source_layer):
        super().__init__()
        required = ("conv3", "norm3", "lrelu")
        missing = [name for name in required if not hasattr(source_layer, name)]
        if missing:
            raise ValueError(
                "encoder5 projection bypass requires a residual encoder5 block with "
                f"{', '.join(required)}; missing {', '.join(missing)}"
            )
        self.conv3 = source_layer.conv3
        self.norm3 = source_layer.norm3
        self.lrelu = source_layer.lrelu

    def forward(self, inp):
        out = self.conv3(inp)
        out = self.norm3(out)
        return self.lrelu(out)


def apply_encoder5_projection_bypass(model):
    """Replace the loaded layer in place, keeping state names and learned tensors."""
    layer = model.encoder5.layer
    if isinstance(layer, Encoder5ProjectionBypass):
        raise ValueError("encoder5 projection bypass has already been applied")
    if not all(hasattr(layer, name) for name in ("conv1", "conv2", "norm1", "norm2")):
        raise ValueError("Expected the complete residual encoder5 main path")
    before = model.state_dict()
    before_parameters = sum(p.numel() for p in model.parameters())
    expected_removed = {
        "encoder5.layer." + name + "." + key
        for name in ("conv1", "conv2", "norm1", "norm2")
        for key in getattr(layer, name).state_dict()
    }
    model.encoder5.layer = Encoder5ProjectionBypass(layer)
    after = model.state_dict()
    removed = set(before) - set(after)
    if removed != expected_removed or set(after) - set(before):
        raise RuntimeError("Unexpected state keys changed during encoder5 projection surgery")
    if any(not torch.equal(value, before[key]) for key, value in after.items()):
        raise RuntimeError("Retained checkpoint tensors changed during encoder5 projection surgery")
    after_parameters = sum(p.numel() for p in model.parameters())
    return {
        "operation": "encoder5_projection_bypass",
        "optimizer_updates": 0,
        "removed_state_keys": sorted(removed),
        "retained_state_keys_exact": len(after),
        "parameters_before": before_parameters,
        "parameters_after": after_parameters,
        "parameters_removed": before_parameters - after_parameters,
    }


