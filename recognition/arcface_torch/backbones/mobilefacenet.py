"""可插拔 MobileFaceNet 骨架（固定 Stem 与 Head，只替换中间 3 个 Stage 的卷积块）。

基准 (b1_mbf): 论文标准 MobileFaceNet (scale=1, 112x112 输入, ~221 MFLOPs, ~1.0M 参数)。
所有消融变体 (b1 ~ b8) 均已将推理态计算量对齐至 ~220 MFLOPs (±5%)。
"""

from typing import Optional

import torch
import torch.nn as nn

from .blocks import (
    ConvBNAct,
    ConvNeXtBlock,
    DSConvBlock,
    FusedMBConvBlock,
    GhostBottleneck,
    LayerNorm2d,
    LinearConvBN,
    MBConvBlock,
    MobileOneBlock,
    RepVGGBlock,
)

# 激活函数与变体显式一一对应（PReLU 为 MobileFaceNet 默认，其余为端侧 NPU 对照）。
ACT_BY_VARIANT = {
    "b1_mbf": "prelu",
    "b1_mbf_relu": "relu",
    "b2_fused": "prelu",
    "b3_dsconv": "prelu",
    "b4_convnext": "relu",
    "b4_convnext_ln": "relu",
    "b5a_repvgg": "relu",
    "b5b_mobileone": "prelu",
    "b6_ghost": "relu",
    "b7_se": "prelu",
    "b7_eca": "prelu",
    "b7_ca": "prelu",
    "b8_gap": "prelu",
}


class GDCHead(nn.Module):
    """Global Depthwise Convolution 输出头（保留对齐人脸的空间位置权重）。"""

    def __init__(self, in_c: int, embedding_size: int):
        super().__init__()
        self.dw = LinearConvBN(in_c, in_c, kernel_size=7, stride=1, padding=0, groups=in_c)
        self.fc = nn.Linear(in_c, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x).flatten(1)
        return self.bn(self.fc(x))


class GAPHead(nn.Module):
    """B8 对照用 Global Average Pooling 输出头。"""

    def __init__(self, in_c: int, embedding_size: int):
        super().__init__()
        self.fc = nn.Linear(in_c, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=(2, 3))
        return self.bn(self.fc(x))


class MobileFaceNetAblation(nn.Module):
    def __init__(
        self,
        variant: str = "b1_mbf",
        num_features: int = 512,
        fp16: bool = False,
    ):
        super().__init__()
        self.variant = variant
        self.fp16 = fp16

        act = ACT_BY_VARIANT.get(variant)
        if act is None:
            raise ValueError(f"Unknown MobileFaceNet ablation variant: {variant}")

        # 1. 统一 Stem：112x112 -> 56x56, c=64 (~7.23 MFLOPs)
        self.stem = nn.Sequential(
            ConvBNAct(3, 64, kernel_size=3, stride=2, padding=1, act=act),
            ConvBNAct(64, 64, kernel_size=3, stride=1, padding=1, groups=64, act=act),
        )

        # 2. 中间 3 个 Stage（核心替换区，输出 7x7）
        self.stages, last_c = self._build_stages(variant, act)

        # 3. 输出头（仅 b8_gap 改用 GAP，其余全部使用 GDConv）
        self.conv_sep = ConvBNAct(last_c, 512, kernel_size=1, stride=1, padding=0, act=act)
        self.head = GAPHead(512, num_features) if variant == "b8_gap" else GDCHead(512, num_features)

        self._init_weights()

    def _build_stages(self, variant: str, act: str):
        layers = []

        if variant in ("b1_mbf", "b1_mbf_relu", "b7_se", "b7_eca", "b7_ca", "b8_gap"):
            attn: Optional[str] = None
            if variant.startswith("b7_"):
                attn = variant.split("_")[1]
            # 标准 MobileFaceNet: ~221 MFLOPs
            cfg = [
                # (in_c, out_c, mid_c, stride, num_blocks)
                (64, 64, 128, 2, 1),
                (64, 64, 128, 1, 4),
                (64, 128, 256, 2, 1),
                (128, 128, 256, 1, 6),
                (128, 128, 512, 2, 1),
                (128, 128, 256, 1, 2),
            ]
            for in_c, out_c, mid_c, s, n in cfg:
                for _ in range(n):
                    layers.append(MBConvBlock(in_c, out_c, mid_c, stride=s, act=act, attn=attn))
            last_c = 128

        elif variant == "b2_fused":
            # Stage 1 (56->28 高分辨率浅层) 替换为 Fused-MBConv，深层保留 MBConv: ~229 MFLOPs
            layers.append(FusedMBConvBlock(64, 64, mid_c=96, stride=2, act=act))
            layers.append(FusedMBConvBlock(64, 64, mid_c=96, stride=1, act=act))
            cfg = [
                (64, 128, 256, 2, 1),
                (128, 128, 256, 1, 6),
                (128, 128, 512, 2, 1),
                (128, 128, 256, 1, 2),
            ]
            for in_c, out_c, mid_c, s, n in cfg:
                for _ in range(n):
                    layers.append(MBConvBlock(in_c, out_c, mid_c, stride=s, act=act))
            last_c = 128

        elif variant == "b3_dsconv":
            # 纯 DSConv（无升维、无残差），拉宽通道对齐 FLOPs: ~224 MFLOPs
            c1, c2, c3 = 148, 296, 296
            layers.append(DSConvBlock(64, c1, stride=2, act=act))
            for _ in range(4):
                layers.append(DSConvBlock(c1, c1, stride=1, act=act))
            layers.append(DSConvBlock(c1, c2, stride=2, act=act))
            for _ in range(6):
                layers.append(DSConvBlock(c2, c2, stride=1, act=act))
            layers.append(DSConvBlock(c2, c3, stride=2, act=act))
            for _ in range(2):
                layers.append(DSConvBlock(c3, c3, stride=1, act=act))
            last_c = c3

        elif variant in ("b4_convnext", "b4_convnext_ln"):
            # ConvNeXt 7x7 DW 块（2x2 stride=2 下采样）: ~219 MFLOPs
            use_ln = (variant == "b4_convnext_ln")
            block_act = "gelu" if use_ln else "relu"

            def _down(c_in: int, c_out: int) -> nn.Sequential:
                norm = LayerNorm2d(c_in) if use_ln else nn.BatchNorm2d(c_in)
                return nn.Sequential(norm, nn.Conv2d(c_in, c_out, kernel_size=2, stride=2, bias=use_ln))

            layers.append(_down(64, 64))
            for _ in range(5):
                layers.append(ConvNeXtBlock(64, mid_c=128, kernel_size=7, use_ln=use_ln, act=block_act))
            layers.append(_down(64, 128))
            for _ in range(7):
                layers.append(ConvNeXtBlock(128, mid_c=256, kernel_size=7, use_ln=use_ln, act=block_act))
            layers.append(_down(128, 128))
            for _ in range(3):
                layers.append(ConvNeXtBlock(128, mid_c=256, kernel_size=7, use_ln=use_ln, act=block_act))
            last_c = 128

        elif variant == "b5a_repvgg":
            # RepVGG 块，合并后推理态对齐至 ~220 MFLOPs
            layers.append(RepVGGBlock(64, 64, stride=2, act=act))
            for _ in range(2):
                layers.append(RepVGGBlock(64, 64, stride=1, act=act))
            layers.append(RepVGGBlock(64, 128, stride=2, act=act))
            for _ in range(3):
                layers.append(RepVGGBlock(128, 128, stride=1, act=act))
            layers.append(RepVGGBlock(128, 128, stride=2, act=act))
            for _ in range(2):
                layers.append(RepVGGBlock(128, 128, stride=1, act=act))
            last_c = 128

        elif variant == "b5b_mobileone":
            # MobileOne 块，与 b3_dsconv 通道深度及激活函数完全一致（合并后与 b3 推理图完全相同: ~224 MFLOPs）
            c1, c2, c3 = 148, 296, 296
            layers.append(MobileOneBlock(64, c1, stride=2, num_branches=2, act=act))
            for _ in range(4):
                layers.append(MobileOneBlock(c1, c1, stride=1, num_branches=2, act=act))
            layers.append(MobileOneBlock(c1, c2, stride=2, num_branches=2, act=act))
            for _ in range(6):
                layers.append(MobileOneBlock(c2, c2, stride=1, num_branches=2, act=act))
            layers.append(MobileOneBlock(c2, c3, stride=2, num_branches=2, act=act))
            for _ in range(2):
                layers.append(MobileOneBlock(c3, c3, stride=1, num_branches=2, act=act))
            last_c = c3

        elif variant == "b6_ghost":
            # GhostBottleneck（因 Ghost 省一半 1x1 计算量，扩张宽度翻倍以对齐 ~219 MFLOPs）
            cfg = [
                (64, 64, 256, 2, 1),
                (64, 64, 224, 1, 4),
                (64, 128, 512, 2, 1),
                (128, 128, 480, 1, 6),
                (128, 128, 1024, 2, 1),
                (128, 128, 512, 1, 2),
            ]
            for in_c, out_c, mid_c, s, n in cfg:
                for _ in range(n):
                    layers.append(GhostBottleneck(in_c, out_c, mid_c, stride=s, act=act))
            last_c = 128

        else:
            raise ValueError(f"Unknown MobileFaceNet ablation variant: {variant}")

        return nn.Sequential(*layers), last_c

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.no_grad()
    def reparameterize(self) -> None:
        """将所有支持重参数化的子模块合并为部署态（调用前必须先 model.eval()）。"""
        if self.training:
            raise RuntimeError("Call model.eval() before model.reparameterize().")
        for m in self.modules():
            if m is not self and hasattr(m, "reparameterize"):
                m.reparameterize()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=self.fp16 and x.is_cuda):
            x = self.stem(x)
            x = self.stages(x)
        with torch.amp.autocast("cuda", enabled=False):
            x = self.conv_sep(x.float())
            return self.head(x)
