import torch
import math
import numpy as np
import cv2
import torch.nn
from torch import nn as nn
from torch.nn import functional as F
from basicsr.utils.registry import ARCH_REGISTRY
# from .arch_util import make_layer # 假设你本地有这个引用，保持原样
from thop import profile


class BSConvU(torch.nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=1, stride=1, dilation=1, bias=True,
                 padding_mode="zeros", with_bn=False, bn_kwargs=None):
        super().__init__()
        if bn_kwargs is None:
            bn_kwargs = {}
        self.add_module("pw", torch.nn.Conv2d(
            in_channels=in_channels, out_channels=out_channels, kernel_size=(1, 1),
            stride=1, padding=0, dilation=1, groups=1, bias=False,
        ))
        if with_bn:
            self.add_module("bn", torch.nn.BatchNorm2d(num_features=out_channels, **bn_kwargs))
        self.add_module("dw", torch.nn.Conv2d(
            in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation, groups=out_channels,
            bias=bias, padding_mode=padding_mode,
        ))


class FFC(nn.Module):
    """Official Fast Fourier Convolution (FFC) - Renamed from FFTConv"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, ratio_gin=0.5, ratio_gout=0.5):
        super(FFC, self).__init__()

        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout

        self.in_cg = int(in_channels * ratio_gin)
        self.in_cl = in_channels - self.in_cg
        self.out_cg = int(out_channels * ratio_gout)
        self.out_cl = out_channels - self.out_cg

        if self.out_cl > 0 and self.in_cl > 0:
            self.convl2l = nn.Conv2d(self.in_cl, self.out_cl, kernel_size, padding=padding)

        if self.out_cg > 0 and self.in_cl > 0:
            self.convl2g = nn.Conv2d(self.in_cl, self.out_cg, kernel_size, padding=padding)

        if self.out_cl > 0 and self.in_cg > 0:
            self.convg2l = nn.Conv2d(self.in_cg, self.out_cl, kernel_size, padding=padding)

        if self.out_cg > 0 and self.in_cg > 0:
            self.convg2g = nn.Conv2d(self.in_cg, self.out_cg, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        if self.in_cl > 0:
            x_l = x[:, :self.in_cl]
        if self.in_cg > 0:
            x_g = x[:, self.in_cl:]

        out_xl, out_xg = 0, 0

        if self.out_cl > 0 and self.in_cl > 0:
            out_xl = self.convl2l(x_l)

        if self.out_cg > 0 and self.in_cg > 0:
            x_g_fft = torch.fft.rfft2(x_g, dim=(-2, -1), norm='ortho')
            out_xg_fft = self.convg2g(x_g_fft.real) + 1j * self.convg2g(x_g_fft.imag)
            out_xg = torch.fft.irfft2(out_xg_fft, s=(H, W), dim=(-2, -1), norm='ortho')

        if self.out_cg > 0 and self.in_cl > 0:
            l2g = self.convl2g(x_l)
            if isinstance(out_xg, int):
                out_xg = l2g
            else:
                out_xg = out_xg + l2g

        if self.out_cl > 0 and self.in_cg > 0:
            g2l = self.convg2l(x_g)
            if isinstance(out_xl, int):
                out_xl = g2l
            else:
                out_xl = out_xl + g2l

        if self.out_cl > 0 and self.out_cg > 0:
            return torch.cat([out_xl, out_xg], dim=1)
        elif self.out_cl > 0:
            return out_xl
        else:
            return out_xg


class FSIU(nn.Module):
    """
    FSIU: Frequency-Spatial Interaction Unit
    (Formerly NewPAB)
    """

    def __init__(self, channels, kernel_size):
        super(FSIU, self).__init__()

        # FFT Branch
        self.fft_conv = FFC(channels, channels, kernel_size=3, padding=1, ratio_gin=0.5, ratio_gout=0.5)

        # BSConv Branch
        self.bsconv = BSConvU(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)

        # Fusion Layer
        self.fusion_layer = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1)
        )

    def forward(self, x):
        fft_out = self.fft_conv(x)
        bsconv_out = self.bsconv(x)

        concat_features = torch.cat([fft_out, bsconv_out], dim=1)
        fused = self.fusion_layer(concat_features)
        out = fused + x

        return out


class FrequencyDomainGuidanceBranch(nn.Module):
    """
    Frequency-domain guidance Branch
    (Formerly FFC_Guidance_Branch)
    """

    def __init__(self, channels):
        super(FrequencyDomainGuidanceBranch, self).__init__()

        self.ffc_global = FFC(
            in_channels=channels,
            out_channels=channels // 2,
            kernel_size=3,
            padding=1,
            ratio_gin=0.75,
            ratio_gout=0.75
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 4, 1),
            nn.Softmax(dim=1)
        )

        self.spatial_guide = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        ffc_feat = self.ffc_global(x)

        global_weights = self.global_pool(ffc_feat)
        global_scale_weights = self.global_fc(global_weights)

        spatial_scale_weights = self.spatial_guide(ffc_feat)

        adaptive_weights = global_scale_weights * spatial_scale_weights

        return adaptive_weights, ffc_feat


class FGEMSA(nn.Module):
    """
    FGEMSA: FFC-Guided Enhanced Multi-Scale Spatial Attention
    (Formerly FFC_Enhanced_EMSSA)
    """

    def __init__(self, channels):
        super(FGEMSA, self).__init__()

        self.BSConv3 = BSConvU(channels // 4, channels // 4, kernel_size=3, padding=1)
        self.BSConv5 = BSConvU(channels // 4, channels // 4, kernel_size=5, padding=2)
        self.BSConv7 = BSConvU(channels // 4, channels // 4, kernel_size=7, padding=3)

        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1)
        self.conv1_mid = nn.Conv2d(channels // 4, channels // 4, kernel_size=1)
        self.conv1_down = nn.Conv2d(channels, channels // 4, kernel_size=1)
        self.conv1_up = nn.Conv2d(channels // 4, channels, kernel_size=1)

        self.cross_scale_exchange = nn.ModuleList([
            nn.Conv2d(channels // 4, channels // 4, 1) for _ in range(4)
        ])

        self.sigmoid = nn.Sigmoid()

    def forward(self, x0, ffc_guidance_weights):
        B, C, H, W = x0.shape
        w_scale0, w_scale1, w_scale2, w_scale3 = ffc_guidance_weights.chunk(4, dim=1)

        x = self.conv1_down(x0)

        s0 = self.conv1_mid(x)
        s0_guided = s0 * w_scale0

        s1 = F.adaptive_max_pool2d(x, (H // 2, W // 2))
        s1 = self.BSConv7(s1)
        s1 = F.interpolate(s1, size=(H, W), mode='nearest')
        s1_guided = s1 * w_scale1

        s2 = F.adaptive_max_pool2d(x, (H // 4, W // 4))
        s2 = self.BSConv5(s2)
        s2 = F.interpolate(s2, size=(H, W), mode='nearest')
        s2_guided = s2 * w_scale2

        s3 = F.adaptive_max_pool2d(x, (H // 8, W // 8))
        s3 = self.BSConv3(s3)
        s3 = F.interpolate(s3, size=(H, W), mode='nearest')
        s3_guided = s3 * w_scale3

        s0_enhanced = s0_guided + self.cross_scale_exchange[0](s1_guided + s2_guided + s3_guided)
        s1_enhanced = s1_guided + self.cross_scale_exchange[1](s0_guided + s2_guided + s3_guided)
        s2_enhanced = s2_guided + self.cross_scale_exchange[2](s0_guided + s1_guided + s3_guided)
        s3_enhanced = s3_guided + self.cross_scale_exchange[3](s0_guided + s1_guided + s2_guided)

        multiscale_feat = torch.cat((s0_enhanced, s1_enhanced, s2_enhanced, s3_enhanced), dim=1)
        out = torch.add(self.conv1(multiscale_feat), self.conv1_up(x))
        out = self.sigmoid(self.conv1(out))

        return x0 * out


class Cross_Domain_Fusion(nn.Module):
    """
    Cross Domain Fusion Module
    (Variable names retained as generic)
    """

    def __init__(self, channels):
        super(Cross_Domain_Fusion, self).__init__()

        self.freq_process = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 3, padding=1)
        )

        self.spatial_process = nn.Conv2d(channels, channels, 1)

        self.fusion_weights = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, spatial_feat, freq_feat):
        processed_freq = self.freq_process(freq_feat)
        processed_spatial = self.spatial_process(spatial_feat)

        combined = torch.cat([processed_freq, processed_spatial], dim=1)
        fusion_weights = self.fusion_weights(combined)

        fused_feat = processed_freq * fusion_weights + processed_spatial * (1 - fusion_weights)

        return fused_feat


class FGAEM(nn.Module):
    """
    FGAEM: FFC-Guided Attention Enhancement Module
    (Formerly FFC_EMSSA)
    """

    def __init__(self, channels):
        super(FGAEM, self).__init__()

        # Renamed: ffc_guidance -> fd_guidance (Frequency Domain Guidance)
        self.fd_guidance = FrequencyDomainGuidanceBranch(channels)

        # Renamed: enhanced_emssa -> fgemsa
        self.fgemsa = FGEMSA(channels)

        self.cross_fusion = Cross_Domain_Fusion(channels)

    def forward(self, x0):
        # Update variable names in forward pass
        ffc_guidance_weights, ffc_feat = self.fd_guidance(x0)
        enhanced_features = self.fgemsa(x0, ffc_guidance_weights)
        final_feat = self.cross_fusion(enhanced_features, ffc_feat)

        return final_feat


class PFSFB(nn.Module):
    """
    PFSFB: Parallel Frequency-Spatial Feature Block
    (Formerly EBFB)
    """

    def __init__(self, channels):
        super(PFSFB, self).__init__()

        # Renamed: NewPAB -> FSIU
        self.FSIU3 = FSIU(channels, 3)
        self.FSIU5 = FSIU(channels, 5)
        self.FSIU7 = FSIU(channels, 7)

        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1, padding=0)
        self.conv1_down = nn.Conv2d(in_channels=channels * 4, out_channels=channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.FSIU3(x)  # New name
        out1 = torch.add(x1, x2)

        x3 = self.conv1(out1)
        x4 = self.FSIU5(out1)  # New name
        out2 = torch.add(x3, x4)

        x5 = self.conv1(out2)
        x6 = self.FSIU7(out2)  # New name
        out = self.conv1_down(torch.cat((x1, x3, x5, x6), 1))
        return out


def make_layer(basic_block, num_basic_block, **kwarg):
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)


class DDEB(nn.Module):
    """
    DDEB: Dual-Domain Enhancement Block
    (Formerly DFEB)
    """

    def __init__(self, channels):
        super(DDEB, self).__init__()

        # Renamed: EBFB -> PFSFB
        self.PFSFB = PFSFB(channels)

        # Renamed: FFC_EMSSA -> FGAEM
        self.FGAEM = FGAEM(channels)

    def forward(self, x0):
        # Update forward calls
        x = self.PFSFB(x0)
        x = self.FGAEM(x)
        x = torch.add(x, x0)
        return x


class upsampler(nn.Module):
    # Upsampler logic usually generic, kept as is or can be renamed if desired.
    def __init__(self, channels, upscale_factor, mid_channels=54):
        super(upsampler, self).__init__()
        self.BSConv_2 = BSConvU(channels, channels, kernel_size=3, padding=1)
        self.BSConv1_2 = BSConvU(channels // 4, channels, kernel_size=3, padding=1)
        self.BSConv_3 = BSConvU(channels, mid_channels, kernel_size=3, padding=1)
        self.BSConv1_3 = BSConvU(mid_channels // 9, channels, kernel_size=3, padding=1)
        self.up_2 = nn.PixelShuffle(upscale_factor=2)
        self.up_3 = nn.PixelShuffle(upscale_factor=3)
        self.GELU = nn.GELU()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        if self.upscale_factor == 2:
            x = self.BSConv_2(x)
            x = self.up_2(x)
            x = self.BSConv1_2(x)
            x = self.GELU(x)
            return x
        if self.upscale_factor == 3:
            x = self.BSConv_3(x)
            x = self.up_3(x)
            x = self.BSConv1_3(x)
            x = self.GELU(x)
            return x
        if self.upscale_factor == 4:
            x = self.BSConv_2(x)
            x = self.up_2(x)
            x = self.BSConv1_2(x)
            x = self.GELU(x)
            x = self.BSConv_2(x)
            x = self.up_2(x)
            x = self.BSConv1_2(x)
            x = self.GELU(x)
            return x


@ARCH_REGISTRY.register()
class FSDAN(nn.Module):
    """
    FSDAN: Frequency-Spatial Dual Attention Network
    (Formerly MSDAN)
    """

    def __init__(self, channels, num_DFEB, upscale_factor):
        super(FSDAN, self).__init__()
        # Renamed basic_block: DFEB -> DDEB
        self.layers = make_layer(basic_block=DDEB, num_basic_block=num_DFEB, channels=channels)
        self.BSConv_first = BSConvU(3, channels, kernel_size=3, padding=1)
        self.upsampler = upsampler(channels, upscale_factor)
        self.BSConv_last = BSConvU(channels, 3, kernel_size=3, padding=1)
        self.upscale_factor = upscale_factor

    def forward(self, x0):
        x1 = self.BSConv_first(x0)
        x = self.layers(x1)
        x = torch.add(x, x1)
        if self.upscale_factor == 2:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=2, mode='bicubic')
        if self.upscale_factor == 3:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=3, mode='bicubic')
        if self.upscale_factor == 4:
            x = self.upsampler(x)
            x_up = F.interpolate(x0, scale_factor=4, mode='bicubic')
        out = torch.add(x_up, self.BSConv_last(x))
        return out