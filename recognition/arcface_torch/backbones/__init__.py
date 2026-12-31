from typing import Dict, Tuple

import torch

from .mobilefacenet import ACT_BY_VARIANT, MobileFaceNetAblation

AVAILABLE_MODELS = list(ACT_BY_VARIANT.keys())


def get_model(name: str, num_features: int = 512, fp16: bool = False):
    if name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {AVAILABLE_MODELS}")
    return MobileFaceNetAblation(variant=name, num_features=num_features, fp16=fp16)


def count_params_and_macs(
    model: torch.nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 112, 112),
) -> Dict[str, float]:
    """统计参数量与 MACs（单位：M，与 thop 口径一致）。

    用 forward hook 直接累加，避免 thop 往 state_dict 注入 total_ops/total_params；
    前向结束后无条件移除 hook 并恢复原训练态。
    """
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    total_macs = [0]
    hooks = []

    def conv2d_hook(m: torch.nn.Conv2d, _inp, out):
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = m.kernel_size
        total_macs[0] += h_out * w_out * c_out * (m.in_channels // m.groups) * k_h * k_w

    def conv1d_hook(m: torch.nn.Conv1d, _inp, out):
        _, c_out, l_out = out.shape
        total_macs[0] += l_out * c_out * (m.in_channels // m.groups) * m.kernel_size[0]

    def linear_hook(m: torch.nn.Linear, _inp, _out):
        total_macs[0] += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, torch.nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        dummy = torch.randn(*input_shape, device=device)
        with torch.no_grad():
            model(dummy)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return {"params_m": params_m, "flops_m": total_macs[0] / 1e6}
