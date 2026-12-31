"""冒烟测试：校验 B1–B8 参数量、FLOPs 对齐 (±5%)、前向/反向、以及重参数化等价性。

运行：python check_models.py
"""

import torch

from backbones import AVAILABLE_MODELS, count_params_and_macs, get_model
from losses import ArcFaceHead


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
        stats = count_params_and_macs(model)
        macs_m, params_m = stats["flops_m"], stats["params_m"]
        if base_macs is None:
            base_macs = macs_m
        delta_pct = (macs_m - base_macs) / base_macs * 100.0
        aligned = abs(delta_pct) <= 5.0
        status = "OK" if aligned else "FAIL"
        print(f"{name:<16s} | {params_m:9.3f} | {macs_m:9.1f} | {delta_pct:+6.1f}% | {diff:12.2e} | {status:>4s}")
        assert aligned, (
            f"{name} deploy-state MACs deviate {delta_pct:+.1f}% from b1_mbf, exceeds the ±5% alignment"
        )


if __name__ == "__main__":
    main()
