# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import torch.nn as nn
import torch 

from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from monai.networks.layers import get_norm_layer
from mamba_ssm import Mamba
from model_segmamba.projection import Encoder5ProjectionBypass
from model_segmamba.et_refinement import DEFAULT_MARGIN, DEFAULT_RADIUS, ETRefinement
import torch.nn.functional as F 

class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None,
                 complementary_scan=False, direction_gate=False):
        super().__init__()
        self.dim = dim
        self.complementary_scan = complementary_scan
        self.num_slices = num_slices
        self.norm = nn.LayerNorm(dim)
        self.direction_gate = direction_gate
        mixer = Mamba
        if direction_gate:
            from model_segmamba.direction_gate import GatedMamba
            mixer = GatedMamba
        self.mamba = mixer(
                d_model=dim, # Model dimension d_model
                d_state=d_state,  # SSM state expansion factor
                d_conv=d_conv,    # Local convolution width
                expand=expand,    # Block expansion factor
                bimamba_type="v3",
                nslices=num_slices,
        )
    
    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        assert C == self.dim
        if self.complementary_scan or self.direction_gate:
            # v3 interleaves num_slices equal chunks. Each must be one D plane.
            if x.ndim != 5 or x.shape[2] != self.num_slices:
                raise ValueError(f"Spatial scan expects B,C,D,H,W with D={self.num_slices}")
        if self.complementary_scan:
            x = x.transpose(3, 4).flip(2)
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        if self.complementary_scan:
            # Restore spatial coordinates before adding the original residual.
            out = out.flip(2).transpose(3, 4)
        out = out + x_skip
        
        return out
    
class MlpChannel(nn.Module):
    def __init__(self,hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class GSC(nn.Module):
    def __init__(self, in_channles) -> None:
        super().__init__()

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channles)
        self.nonliner = nn.ReLU()

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_channles)
        self.nonliner2 = nn.ReLU()

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_channles)
        self.nonliner3 = nn.ReLU()

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_channles)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):

        x_residual = x 

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)
        
        return x + x_residual

class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],
                 complementary_scan=False, direction_gate=False):
        super().__init__()

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
              nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
              )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        self.gscs = nn.ModuleList()
        num_slices_list = [64, 32, 16, 8]
        for i in range(4):
            gsc = GSC(dims[i])

            stage = nn.Sequential(
                *[MambaLayer(dim=dims[i], num_slices=num_slices_list[i],
                             complementary_scan=complementary_scan and j == 1,
                             direction_gate=direction_gate)
                  for j in range(depths[i])]
            )

            self.stages.append(stage)
            self.gscs.append(gsc)

        self.out_indices = out_indices

        self.mlps = nn.ModuleList()
        for i_layer in range(4):
            layer = nn.InstanceNorm3d(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)
            self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer]))

    def forward_features(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)

            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                x_out = self.mlps[i](x_out)
                outs.append(x_out)

        return tuple(outs)

    def forward(self, x):
        x = self.forward_features(x)
        return x

class ShallowModalityFusion(nn.Module):
    """Fuse four MRI modalities at the resolution of the input patch."""

    def __init__(self, out_channels):
        super().__init__()
        self.modality_features = nn.Conv3d(4, 16, kernel_size=3, padding=1, groups=4)
        self.modality_weights = nn.Conv3d(16, 4, kernel_size=1)
        self.projection = nn.Conv3d(16, out_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, image):
        features = F.leaky_relu(self.modality_features(image))
        weights = self.modality_weights(features).softmax(dim=1)
        weighted = features.unflatten(1, (4, 4)) * weights.unsqueeze(2)
        return self.projection(weighted.flatten(1, 2))


class LightweightDecoder2(nn.Module):
    """Refine deep features before upsampling and add the full-resolution skip."""

    def __init__(self, in_channels, out_channels, norm_name):
        super().__init__()
        hidden_channels = 24
        self.projection = nn.Conv3d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.refinement = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.norm = get_norm_layer(name=norm_name, spatial_dims=3, channels=hidden_channels)
        self.activation = nn.LeakyReLU(inplace=True)
        self.upsample = nn.ConvTranspose3d(hidden_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def forward(self, deep, skip):
        deep = self.projection(deep)
        deep = self.activation(self.norm(self.refinement(deep)))
        return self.upsample(deep) + skip


class SegMamba(nn.Module):
    def __init__(
        self,
        in_chans=1,
        out_chans=13,
        depths=[2, 2, 2, 2],
        feat_size=[48, 96, 192, 384],
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        hidden_size: int = 768,
        norm_name = "instance",
        conv_block: bool = True,
        res_block: bool = True,
        spatial_dims=3,
        shallow_modality_fusion=False,
        et_local_refinement=False,
        et_dense_refinement=False,
        radius=DEFAULT_RADIUS,
        margin=DEFAULT_MARGIN,
        lightweight_decoder2=False,
        encoder5_projection_bypass=False,
        complementary_scan=False,
        direction_gate=False,
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = depths
        self.drop_path_rate = drop_path_rate
        self.feat_size = feat_size
        self.layer_scale_init_value = layer_scale_init_value

        self.spatial_dims = spatial_dims
        self.vit = MambaEncoder(in_chans, 
                                complementary_scan=complementary_scan,
                                direction_gate=direction_gate,
                                depths=depths,
                                dims=feat_size,
                                drop_path_rate=drop_path_rate,
                                layer_scale_init_value=layer_scale_init_value,
                              )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.in_chans,
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[1],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[2],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[3],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.encoder5 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.hidden_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        if encoder5_projection_bypass:
            if spatial_dims != 3:
                raise ValueError("encoder5 projection bypass requires 3D inputs")
            self.encoder5.layer = Encoder5ProjectionBypass(self.encoder5.layer)

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.hidden_size,
            out_channels=self.feat_size[3],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.feat_size[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        if lightweight_decoder2:
            if spatial_dims != 3:
                raise ValueError("Lightweight decoder2 requires 3D inputs")
            self.decoder2 = LightweightDecoder2(self.feat_size[1], self.feat_size[0], norm_name)
        else:
            self.decoder2 = UnetrUpBlock(
                spatial_dims=spatial_dims,
                in_channels=self.feat_size[1],
                out_channels=self.feat_size[0],
                kernel_size=3,
                upsample_kernel_size=2,
                norm_name=norm_name,
                res_block=res_block,
            )
        self.decoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.out = UnetOutBlock(spatial_dims=spatial_dims, in_channels=48, out_channels=self.out_chans)
        if shallow_modality_fusion and (in_chans != 4 or spatial_dims != 3):
            raise ValueError("Shallow modality fusion requires four 3D MRI channels")
        self.shallow_modality_fusion = ShallowModalityFusion(self.feat_size[0]) if shallow_modality_fusion else None

        self.et_refinement = None
        if et_local_refinement or et_dense_refinement:
            if (in_chans, out_chans, spatial_dims) != (4, 4, 3) or (et_local_refinement and et_dense_refinement):
                raise ValueError("ET refinement requires four 3D modalities/classes and a single head")
            self.et_refinement = ETRefinement(self.feat_size[0], et_dense_refinement, radius, margin)

    def forward(self, x_in, return_features=False):
        outs = self.vit(x_in)
        enc1 = self.encoder1(x_in)
        x2 = outs[0]
        enc2 = self.encoder2(x2)
        x3 = outs[1]
        enc3 = self.encoder3(x3)
        x4 = outs[2]
        enc4 = self.encoder4(x4)
        enc_hidden = self.encoder5(outs[3])
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        if self.shallow_modality_fusion is not None:
            enc1 = enc1 + self.shallow_modality_fusion(x_in)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0)
                
        logits = self.out(out)
        if self.et_refinement is not None:
            logits = self.et_refinement(out, x_in[:, 1:2], logits)
        if return_features:
            return logits, out
        return logits
    
