"""平台 B 消融实验核心卷积块与注意力模块实现。

覆盖模块：
- 基础组件：ConvBNAct, LinearConvBN, LayerNorm2d, make_act
- 注意力：SEBlock, ECABlock, CoordAtt (CA)
- 卷积块：
  - B1: MBConvBlock（倒残差块，支持 SE / ECA / CA 插件）
  - B2: FusedMBConvBlock（浅层提速：3x3 标准卷积升维 + 1x1 线性投影）
  - B3: DSConvBlock（纯深度可分离卷积，无升维、无残差）
  - B4: ConvNeXtBlock（7x7 DW + BN/LN + 1x1 升维 + 1x1 降维）
  - B5a: RepVGGBlock（3x3 + 1x1 + Identity，支持 reparameterize 合并为单个 3x3）
  - B5b: MobileOneBlock（多分支 DW + 多分支 PW，支持 reparameterize 合并）
  - B6: GhostBottleneck（廉价线性操作生成一半特征图）
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_act(act_type: str, channels: int) -> nn.Module:
    if act_type == "prelu":
        return nn.PReLU(num_parameters=channels)
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "relu6":
        return nn.ReLU6(inplace=True)
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    if act_type == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {act_type}")


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """将 Conv2d(bias=False) 与 BatchNorm2d 合并为等效的 (weight, bias)。"""
    return fuse_kernel_bn(conv.weight, bn)


def fuse_kernel_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d):
    std = (bn.running_var + bn.eps).sqrt()
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    return kernel * t, bn.bias - bn.running_mean * bn.weight / std


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: str = "prelu",
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = make_act(act, out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class LinearConvBN(nn.Module):
    """无激活函数的卷积块（用于 Linear Bottleneck 投影层和 GDConv）。"""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm（用于原版 ConvNeXt 对照实验）。"""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# 注意力模块 (B7)
# ---------------------------------------------------------------------------


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w


class ECABlock(nn.Module):
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 == 1 else k + 1
        k = max(3, k)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean(dim=(2, 3))  # [B, C]
        y = self.conv(y.unsqueeze(1)).squeeze(1)  # [B, C]
        return x * torch.sigmoid(y).unsqueeze(-1).unsqueeze(-1)


class CoordAtt(nn.Module):
    """Coordinate Attention（使用 mean 替代 AdaptiveAvgPool，对 ONNX/端侧静态导出更友好）。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, 1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                  # [B, C, H, 1]
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # [B, C, W, 1]
        y = torch.cat([x_h, x_w], dim=2)                   # [B, C, H+W, 1]
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                      # [B, mid, 1, W]
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


def make_attn(attn: Optional[str], channels: int) -> nn.Module:
    if attn is None:
        return nn.Identity()
    if attn == "se":
        return SEBlock(channels)
    if attn == "eca":
        return ECABlock(channels)
    if attn == "ca":
        return CoordAtt(channels)
    raise ValueError(f"Unsupported attention: {attn}")


# ---------------------------------------------------------------------------
# 核心卷积块 (B1 - B6)
# ---------------------------------------------------------------------------


class MBConvBlock(nn.Module):
    """B1 / B7: 倒残差块 (1x1 升维 -> 3x3 DW -> [Attn] -> 1x1 线性降维 + Residual)。"""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        mid_c: int,
        stride: int = 1,
        act: str = "prelu",
        attn: Optional[str] = None,
    ):
        super().__init__()
        self.use_res = (stride == 1 and in_c == out_c)
        self.block = nn.Sequential(
            ConvBNAct(in_c, mid_c, kernel_size=1, stride=1, padding=0, act=act),
            ConvBNAct(mid_c, mid_c, kernel_size=3, stride=stride, padding=1, groups=mid_c, act=act),
            make_attn(attn, mid_c),
            LinearConvBN(mid_c, out_c, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class FusedMBConvBlock(nn.Module):
    """B2: 浅层提速块 (3x3 标准卷积升维 -> 1x1 线性降维 + Residual)。"""

    def __init__(self, in_c: int, out_c: int, mid_c: int, stride: int = 1, act: str = "prelu"):
        super().__init__()
        self.use_res = (stride == 1 and in_c == out_c)
        if mid_c == in_c and mid_c == out_c:
            # 扩张比为 1 时省去 1x1 投影层
            self.block = ConvBNAct(in_c, out_c, kernel_size=3, stride=stride, padding=1, act=act)
        else:
            self.block = nn.Sequential(
                ConvBNAct(in_c, mid_c, kernel_size=3, stride=stride, padding=1, act=act),
                LinearConvBN(mid_c, out_c, kernel_size=1, stride=1, padding=0),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class DSConvBlock(nn.Module):
    """B3: 标准深度可分离卷积 (3x3 DW -> BN -> Act -> 1x1 PW -> BN -> Act，无残差、无升维)。"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, act: str = "prelu"):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, act=act),
            ConvBNAct(in_c, out_c, kernel_size=1, stride=1, padding=0, act=act),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvNeXtBlock(nn.Module):
    """B4: 7x7 大核 ConvNeXt 块（端侧版用 BN+ReLU，也支持原版 LN+GELU 对照）。"""

    def __init__(
        self,
        channels: int,
        mid_c: int,
        kernel_size: int = 7,
        use_ln: bool = False,
        act: str = "relu",
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2,
            groups=channels, bias=use_ln,
        )
        self.norm = LayerNorm2d(channels) if use_ln else nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, mid_c, kernel_size=1, bias=True)
        self.act = make_act(act, mid_c)
        self.pw2 = nn.Conv2d(mid_c, channels, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw(x)
        out = self.norm(out)
        out = self.pw1(out)
        out = self.act(out)
        out = self.pw2(out)
        return x + self.gamma * out


class RepVGGBlock(nn.Module):
    """B5a: 训练态 3x3 + 1x1 + Identity，推理态合并为单个 3x3 卷积。"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, act: str = "relu"):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.stride = stride
        self.deployed = False

        self.rbr_3x3 = LinearConvBN(in_c, out_c, kernel_size=3, stride=stride, padding=1)
        self.rbr_1x1 = LinearConvBN(in_c, out_c, kernel_size=1, stride=stride, padding=0)
        self.rbr_id = nn.BatchNorm2d(in_c) if (in_c == out_c and stride == 1) else None
        self.act = make_act(act, out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.rbr_reparam(x))
        out = self.rbr_3x3(x) + self.rbr_1x1(x)
        if self.rbr_id is not None:
            out = out + self.rbr_id(x)
        return self.act(out)

    @torch.no_grad()
    def reparameterize(self) -> None:
        if self.deployed:
            return
        k3, b3 = fuse_conv_bn(self.rbr_3x3.conv, self.rbr_3x3.bn)
        k1, b1 = fuse_conv_bn(self.rbr_1x1.conv, self.rbr_1x1.bn)
        k1 = F.pad(k1, [1, 1, 1, 1])
        k, b = k3 + k1, b3 + b1

        if self.rbr_id is not None:
            kid = torch.zeros_like(k3)
            for i in range(self.in_c):
                kid[i, i, 1, 1] = 1.0
            ki, bi = fuse_kernel_bn(kid, self.rbr_id)
            k = k + ki
            b = b + bi

        self.rbr_reparam = nn.Conv2d(self.in_c, self.out_c, 3, self.stride, 1, bias=True).to(
            device=k.device, dtype=k.dtype
        )
        self.rbr_reparam.weight.copy_(k)
        self.rbr_reparam.bias.copy_(b)
        del self.rbr_3x3, self.rbr_1x1
        self.rbr_id = None
        self.deployed = True


class _MobileOneUnit(nn.Module):
    """MobileOne 单个重参数化单元（支持 DW 3x3 或 PW 1x1 多分支合并）。"""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        num_branches: int = 2,
        act: str = "relu",
    ):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = kernel_size // 2
        self.groups = groups
        self.deployed = False

        self.branches = nn.ModuleList([
            LinearConvBN(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=self.padding, groups=groups)
            for _ in range(num_branches)
        ])
        self.scale_1x1 = (
            LinearConvBN(in_c, out_c, kernel_size=1, stride=stride, padding=0, groups=groups)
            if kernel_size > 1 else None
        )
        self.skip_bn = nn.BatchNorm2d(in_c) if (in_c == out_c and stride == 1) else None
        self.act = make_act(act, out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act(self.reparam_conv(x))
        out = sum(b(x) for b in self.branches)
        if self.scale_1x1 is not None:
            out = out + self.scale_1x1(x)
        if self.skip_bn is not None:
            out = out + self.skip_bn(x)
        return self.act(out)

    @torch.no_grad()
    def reparameterize(self) -> None:
        if self.deployed:
            return
        k_sum, b_sum = None, None
        for br in self.branches:
            k, b = fuse_conv_bn(br.conv, br.bn)
            k_sum = k if k_sum is None else k_sum + k
            b_sum = b if b_sum is None else b_sum + b

        if self.scale_1x1 is not None:
            k1, b1 = fuse_conv_bn(self.scale_1x1.conv, self.scale_1x1.bn)
            pad = self.kernel_size // 2
            k_sum = k_sum + F.pad(k1, [pad, pad, pad, pad])
            b_sum = b_sum + b1

        if self.skip_bn is not None:
            kid = torch.zeros_like(k_sum)
            c_idx = self.kernel_size // 2
            in_per_group = self.in_c // self.groups
            for i in range(self.in_c):
                kid[i, i % in_per_group, c_idx, c_idx] = 1.0
            ki, bi = fuse_kernel_bn(kid, self.skip_bn)
            k_sum = k_sum + ki
            b_sum = b_sum + bi

        self.reparam_conv = nn.Conv2d(
            self.in_c, self.out_c, self.kernel_size, self.stride, self.padding,
            groups=self.groups, bias=True,
        ).to(device=k_sum.device, dtype=k_sum.dtype)
        self.reparam_conv.weight.copy_(k_sum)
        self.reparam_conv.bias.copy_(b_sum)
        del self.branches
        self.scale_1x1 = None
        self.skip_bn = None
        self.deployed = True


class MobileOneBlock(nn.Module):
    """B5b: MobileOne 块（重参数化 DW 3x3 + 重参数化 PW 1x1），合并后推理结构与 DSConv 完全一致。"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, num_branches: int = 2, act: str = "relu"):
        super().__init__()
        self.dw = _MobileOneUnit(in_c, in_c, kernel_size=3, stride=stride, groups=in_c, num_branches=num_branches, act=act)
        self.pw = _MobileOneUnit(in_c, out_c, kernel_size=1, stride=1, groups=1, num_branches=num_branches, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class GhostModule(nn.Module):
    """Ghost 模块：一半通道由 1x1 生成，另一半由廉价 3x3 DW 生成。"""

    def __init__(self, in_c: int, out_c: int, ratio: int = 2, act: Optional[str] = "relu"):
        super().__init__()
        self.out_c = out_c
        init_c = math.ceil(out_c / ratio)
        cheap_c = init_c * (ratio - 1)
        self._need_slice = (init_c + cheap_c) > out_c
        self.primary = (
            ConvBNAct(in_c, init_c, kernel_size=1, stride=1, padding=0, act=act)
            if act is not None else LinearConvBN(in_c, init_c, kernel_size=1, stride=1, padding=0)
        )
        self.cheap = (
            ConvBNAct(init_c, cheap_c, kernel_size=3, stride=1, padding=1, groups=init_c, act=act)
            if act is not None else LinearConvBN(init_c, cheap_c, kernel_size=3, stride=1, padding=1, groups=init_c)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary(x)
        x2 = self.cheap(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, : self.out_c, :, :] if self._need_slice else out


class GhostBottleneck(nn.Module):
    """B6: Ghost 倒残差块。"""

    def __init__(self, in_c: int, out_c: int, mid_c: int, stride: int = 1, act: str = "relu"):
        super().__init__()
        self.ghost1 = GhostModule(in_c, mid_c, act=act)
        self.dw = (
            LinearConvBN(mid_c, mid_c, kernel_size=3, stride=stride, padding=1, groups=mid_c)
            if stride > 1 else nn.Identity()
        )
        self.ghost2 = GhostModule(mid_c, out_c, act=None)

        if stride == 1 and in_c == out_c:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                LinearConvBN(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c),
                LinearConvBN(in_c, out_c, kernel_size=1, stride=1, padding=0),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ghost2(self.dw(self.ghost1(x))) + self.shortcut(x)
