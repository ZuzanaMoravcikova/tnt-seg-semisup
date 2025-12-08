# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

# code in this file is partially adapted from repository: https://github.com/iMED-Lab/CS-Net

from typing import Optional, List

import torch
import torch.nn as nn


def downsample() -> nn.Module:
    return nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))


def deconv(in_channels: int, out_channels: int) -> nn.Module:
    return nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(1, 2, 2), stride=(1, 2, 2))


def initialize_weights(*models) -> None:
    for model in models:
        for m in model.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class ResEncoder3d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResEncoder3d, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv1x1 = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv1x1(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = out + residual
        out = self.relu(out)
        return out


class Decoder3d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Decoder3d, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out


class SpatialAttentionBlock3d(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super(SpatialAttentionBlock3d, self).__init__()
        self.query = nn.Conv3d(in_channels, in_channels // 8, kernel_size=(1, 3, 1), padding=(0, 1, 0))
        self.key = nn.Conv3d(in_channels, in_channels // 8, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.judge = nn.Conv3d(in_channels, in_channels // 8, kernel_size=(1, 1, 3), padding=(0, 0, 1))
        self.value = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.size()
        N = H * W * D

        proj_query = self.query(x).view(B, -1, N).permute(0, 2, 1)
        proj_key = self.key(x).view(B, -1, N)
        proj_judge = self.judge(x).view(B, -1, N).permute(0, 2, 1)

        affinity1 = torch.matmul(proj_query, proj_key)
        affinity2 = torch.matmul(proj_judge, proj_key)
        affinity = torch.matmul(affinity1, affinity2)
        affinity = self.softmax(affinity)

        proj_value = self.value(x).view(B, -1, N)
        weights = torch.matmul(proj_value, affinity)
        weights = weights.view(B, C, H, W, D)
        out = self.gamma * weights + x
        return out


class ChannelAttentionBlock3d(nn.Module):
    def __init__(self):
        super(ChannelAttentionBlock3d, self).__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.size()

        proj_query = x.view(B, C, -1).permute(0, 2, 1)
        proj_key = x.view(B, C, -1)
        proj_judge = x.view(B, C, -1).permute(0, 2, 1)

        affinity1 = torch.matmul(proj_key, proj_query)
        affinity2 = torch.matmul(proj_key, proj_judge)
        affinity = torch.matmul(affinity1, affinity2)
        affinity_new = torch.max(affinity, -1, keepdim=True)[0].expand_as(affinity) - affinity
        affinity_new = self.softmax(affinity_new)

        proj_value = x.view(B, C, -1)
        weights = torch.matmul(affinity_new, proj_value)
        weights = weights.view(B, C, H, W, D)
        out = self.gamma * weights + x
        return out


class AffinityAttention3d(nn.Module):
    """ Affinity attention module """

    def __init__(self, in_channels):
        super(AffinityAttention3d, self).__init__()
        self.sab = SpatialAttentionBlock3d(in_channels)
        self.cab = ChannelAttentionBlock3d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sab = self.sab(x)
        cab = self.cab(x)
        out = sab + cab + x
        return out


class CSNet3D(nn.Module):
    """
    3D encoder-decoder with affinity attention at the bottleneck.
    Output: 1-channel sigmoid probability map.
    """
    def __init__(self, classes: int, channels: int) -> None:
        super(CSNet3D, self).__init__()
        self.enc_input = ResEncoder3d(channels, 16)
        self.encoder1 = ResEncoder3d(16, 32)
        self.encoder2 = ResEncoder3d(32, 64)
        self.encoder3 = ResEncoder3d(64, 128)
        self.encoder4 = ResEncoder3d(128, 256)
        self.downsample = downsample()

        self.affinity_attention = AffinityAttention3d(256)
        self.attention_fuse = nn.Conv3d(256 * 2, 256, kernel_size=1)

        self.decoder4 = Decoder3d(256, 128)
        self.decoder3 = Decoder3d(128, 64)
        self.decoder2 = Decoder3d(64, 32)
        self.decoder1 = Decoder3d(32, 16)
        self.deconv4 = deconv(256, 128)
        self.deconv3 = deconv(128, 64)
        self.deconv2 = deconv(64, 32)
        self.deconv1 = deconv(32, 16)

        self.final = nn.Conv3d(16, classes, kernel_size=1)
        initialize_weights(self)

    def forward(self, x):
        enc_input = self.enc_input(x)
        down1 = self.downsample(enc_input)

        enc1 = self.encoder1(down1)
        down2 = self.downsample(enc1)

        enc2 = self.encoder2(down2)
        down3 = self.downsample(enc2)

        enc3 = self.encoder3(down3)
        down4 = self.downsample(enc3)

        input_feature = self.encoder4(down4)

        attention = self.affinity_attention(input_feature)
        attention_fuse = input_feature + attention

        up4 = self.deconv4(attention_fuse)
        up4 = torch.cat((enc3, up4), dim=1)
        dec4 = self.decoder4(up4)

        up3 = self.deconv3(dec4)
        up3 = torch.cat((enc2, up3), dim=1)
        dec3 = self.decoder3(up3)

        up2 = self.deconv2(dec3)
        up2 = torch.cat((enc1, up2), dim=1)
        dec2 = self.decoder2(up2)

        up1 = self.deconv1(dec2)
        up1 = torch.cat((enc_input, up1), dim=1)
        dec1 = self.decoder1(up1)

        final = self.final(dec1)
        final = torch.sigmoid(final)
        return final


class CS2NetBackbone(nn.Module):
    """
    Wrap CSNet3D (returns 1-channel sigmoid prob) to produce TWO-CLASS LOGITS [B,2,Z,Y,X].
    Also inject 2× Dropout3d for MC-Dropout uncertainty:
        - after encoder4 (deep encoder)
        - after decoder4 (early decoder)
    """

    def __init__(
        self,
        in_channels: int = 1,
        clamp_eps: float = 1e-6,
        dropout_p: float = 0.5,
        **csnet_kwargs,
    ) -> None:
        super().__init__()
        self.clamp_eps = float(clamp_eps)

        csnet_kwargs = dict(csnet_kwargs) if csnet_kwargs else {}
        csnet_kwargs.setdefault("classes", 1)
        csnet_kwargs.setdefault("channels", in_channels)
        self.net = CSNet3D(**csnet_kwargs)

        # Dropouts injected via forward hooks
        self._dp1 = nn.Dropout3d(p=dropout_p)
        self._dp2 = nn.Dropout3d(p=dropout_p)
        self._use_mc_dropout = False
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

        self._bn_layers: List[nn.Module] = [m for m in self.net.modules() if isinstance(m, nn.BatchNorm3d)]

        # Register hooks AFTER encoder4 and AFTER decoder4
        self._hooks.append(self.net.encoder4.register_forward_hook(self._hook_dp1))
        self._hooks.append(self.net.decoder4.register_forward_hook(self._hook_dp2))

    def _hook_dp1(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return self._dp1(output) if self.training and self._use_mc_dropout else output

    def _hook_dp2(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return self._dp2(output) if self.training and self._use_mc_dropout else output

    def enable_mc_dropout(self, enabled: bool = True) -> None:
        self._use_mc_dropout = bool(enabled)
        self._dp1.train(enabled)
        self._dp2.train(enabled)

    def freeze_batchnorm_for_mc(self, freeze: bool = True) -> None:
        for bn in self._bn_layers:
            bn.eval() if freeze else bn.train()

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.net(x)
        if p.dtype != torch.float32:
            p = p.float()
        eps = self.clamp_eps
        p = torch.clamp(p, eps, 1.0 - eps)

        pos_logit = torch.log(p) - torch.log1p(-p)
        logits_2c = torch.cat([-pos_logit, pos_logit], dim=1)
        return logits_2c


def create_model(ema: bool = False,
                 in_channels: int = 1,
                 device: Optional[torch.device] = None,
                 **csnet_kwargs) -> nn.Module:
    model = CS2NetBackbone(in_channels=in_channels, **csnet_kwargs)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if ema:
        for p in model.parameters():
            p.requires_grad_(False)
            p.detach_()
    return model
