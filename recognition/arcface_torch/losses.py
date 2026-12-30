"""单卡标准 ArcFace 分类头（数值稳定，AMP FP16 安全）。"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    def __init__(
        self,
        embedding_size: int,
        num_classes: int,
        s: float = 64.0,
        m: float = 0.5,
    ):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 强制 FP32 计算余弦与角度边际，防止 AMP 下梯度溢出或 NaN
        emb = F.normalize(embeddings.float(), dim=1)
        w = F.normalize(self.weight.float(), dim=1)

        cosine = F.linear(emb, w).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        idx = torch.arange(labels.size(0), device=labels.device)
        target_cos = cosine[idx, labels]
        target_sin = torch.sqrt((1.0 - target_cos.square()).clamp_min(1e-7))
        target_phi = target_cos * self.cos_m - target_sin * self.sin_m
        target_phi = torch.where(target_cos > self.th, target_phi, target_cos - self.mm)

        logits = cosine.clone()
        logits[idx, labels] = target_phi
        logits = logits * self.s
        return F.cross_entropy(logits, labels)
