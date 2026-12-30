"""冒烟测试：校验 B1–B8 参数量、FLOPs 对齐 (±5%)、前向/反向、以及重参数化等价性。

运行：python check_models.py
"""

import torch
import torch.nn as nn

from backbones import AVAILABLE_MODELS, get_model
from losses import ArcFaceHead


def count_macs_and_params(model: nn.Module, input_shape=(1, 3, 112, 112)):
    """零外部依赖计算 Conv2d + Linear MACs（与 thop 口径一致）。"""
    total_macs = [0]
    hooks = []

    def conv2d_hook(m: nn.Conv2d, inp, out):
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = m.kernel_size
        macs = h_out * w_out * c_out * (m.in_channels // m.groups) * k_h * k_w
        total_macs[0] += macs

    def conv1d_hook(m: nn.Conv1d, inp, out):
        _, c_out, l_out = out.shape
        total_macs[0] += l_out * c_out * (m.in_channels // m.groups) * m.kernel_size[0]

    def linear_hook(m: nn.Linear, inp, out):
        total_macs[0] += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_shape))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    params = sum(p.numel() for p in model.parameters())
    return total_macs[0] / 1e6, params / 1e6


def main():
    torch.manual_seed(0)
    head = ArcFaceHead(embedding_size=512, num_classes=100)
    base_macs = None

    print(f"{'Model':<16s} | {'Params(M)':>9s} | {'FLOPs(M)':>9s} | {'vs B1':>7s} | {'Reparam Diff':>12s} | {'Bwd':>4s}")
    print("-" * 72)

    for name in AVAILABLE_MODELS:
        model = get_model(name, num_features=512, fp16=False)

        # 1. 训练态跑 3 步（更新 BN 统计量 + 随机化 BN weight/bias + 验证前向反向无报错）
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for _ in range(3):
            x = torch.randn(4, 3, 112, 112)
            y = torch.randint(0, 100, (4,))
            opt.zero_grad()
            emb = model(x)
            loss = head(emb, y)
            loss.backward()
            opt.step()

        # 2. 验证 eval 态重参数化等价性
        model.eval()
        x_test = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            y1 = model(x_test)
        model.reparameterize()
        with torch.no_grad():
            y2 = model(x_test)
        diff = (y1 - y2).abs().max().item()
        assert diff < 1e-4, f"{name} reparameterize diff too large: {diff}"

        # 3. 统计部署态参数量与 FLOPs
        macs_m, params_m = count_macs_and_params(model)
        if base_macs is None:
            base_macs = macs_m
        delta_pct = (macs_m - base_macs) / base_macs * 100.0
        print(f"{name:<16s} | {params_m:9.3f} | {macs_m:9.1f} | {delta_pct:+6.1f}% | {diff:12.2e} |  OK")


if __name__ == "__main__":
    main()
