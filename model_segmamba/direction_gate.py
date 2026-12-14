"""Position-dependent fusion for SegMamba's three v3 scan outputs."""

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from mamba_ssm import Mamba
from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn_no_out_proj


class DirectionGate(nn.Linear):
    def reset_parameters(self):
        # Linear calls this during construction. Avoid consuming the shared RNG.
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, tokens, sequence, spatial):
        # B,L,C -> B,1,L. Broadcast one coefficient over the inner channels.
        gate = super().forward(tokens).tanh().transpose(1, 2).to(sequence.dtype)
        return (1 - 0.5 * gate) * sequence + (1 + gate) * spatial


class GatedMamba(Mamba):
    """Use the installed v3 projections and kernels, with a local fusion step."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.bimamba_type != "v3" or not self.use_fast_path:
            raise ValueError("direction_gate requires the SegMamba v3 fast path")
        self.direction_gate = DirectionGate(self.d_model, 1)

    @staticmethod
    def _scan(xz, conv, x_proj, dt_proj, a_log, skip):
        return mamba_inner_fn_no_out_proj(
            xz, conv.weight, conv.bias, x_proj.weight, dt_proj.weight,
            -torch.exp(a_log.float()), None, None, skip.float(),
            delta_bias=dt_proj.bias.float(), delta_softplus=True,
        )

    def forward(self, hidden_states, inference_params=None):
        if inference_params is not None:
            raise ValueError("direction_gate requires full sequences without a decoding cache")
        # Match mamba/mamba_ssm/modules/mamba_simple.py v3, including AMP layout.
        length = hidden_states.shape[1]
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l c -> c (b l)"),
            "d (b l) -> b d l", l=length,
        )
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias.to(xz.dtype)[None, :, None]

        forward = self._scan(xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D)
        backward = self._scan(xz.flip(-1), self.conv1d_b, self.x_proj_b, self.dt_proj_b,
                              self.A_b_log, self.D_b)
        sequence = forward + backward.flip(-1)
        interleaved = torch.stack(xz.chunk(self.nslices, dim=-1), dim=-1).flatten(-2)
        spatial = self._scan(interleaved, self.conv1d_s, self.x_proj_s, self.dt_proj_s,
                             self.A_s_log, self.D_s)
        spatial = rearrange(spatial, "b c (p d) -> b c (d p)", d=self.nslices)
        fused = self.direction_gate(hidden_states, sequence, spatial)
        return F.linear(fused.transpose(1, 2), self.out_proj.weight, self.out_proj.bias)
