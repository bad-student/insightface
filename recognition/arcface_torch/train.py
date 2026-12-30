"""平台 B 单卡训练脚本（PyTorch 2.4.1 / CUDA 12.1 / Python 3.10）。

用法示例：
  python train.py --network b1_mbf --data /data/faces_webface_112x112
"""

import argparse
import csv
import logging
import math
import os
import random
import time
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from backbones import AVAILABLE_MODELS, get_model
from dataset import build_train_dataset
from eval.verification import Verifier
from losses import ArcFaceHead


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(output_dir: str) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(output_dir, "train.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def count_params_and_macs(model: torch.nn.Module) -> Dict[str, float]:
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    flops_m = -1.0
    try:
        from thop import profile

        model_eval = model
        was_training = model_eval.training
        model_eval.eval()
        device = next(model_eval.parameters()).device
        dummy = torch.randn(1, 3, 112, 112, device=device)
        macs, _ = profile(model_eval, inputs=(dummy,), verbose=False)
        flops_m = macs / 1e6
        if was_training:
            model_eval.train()
    except Exception:
        pass
    return {"params_m": params_m, "flops_m": flops_m}


def append_results_csv(csv_path: str, row: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fields = [
        "network", "seed", "epochs", "params_M", "flops_M",
        "lfw", "cfp_fp", "agedb_30", "calfw", "cplfw", "avg_hard", "train_min",
    ]
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def parse_args():
    parser = argparse.ArgumentParser(description="Platform B: MobileFaceNet + ArcFace Ablation")
    parser.add_argument("--network", type=str, required=True, choices=AVAILABLE_MODELS)
    parser.add_argument("--data", type=str, required=True, help="Path to faces_webface_112x112 directory")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default: work_dirs/{network}_s{seed})")
    parser.add_argument("--results-csv", type=str, default="work_dirs/results.csv")
    parser.add_argument("--embedding-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true", help="Disable AMP FP16")
    parser.add_argument("--val-targets", nargs="+", default=["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"])
    parser.add_argument("--val-every", type=int, default=1, help="Run verification every N epochs")
    parser.add_argument("--log-every", type=int, default=100, help="Log loss every N steps")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_seed(args.seed)

    output_dir = args.output or os.path.join("work_dirs", f"{args.network}_s{args.seed}")
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (not args.no_fp16) and (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    logger.info(f"Args: {vars(args)}")
    logger.info(f"Device: {device} | AMP FP16: {use_fp16}")

    # 1. 数据集与验证集
    train_set, num_classes = build_train_dataset(args.data)
    logger.info(f"Train dataset: {len(train_set)} images, {num_classes} classes")
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    verifier = Verifier(args.data, args.val_targets)

    # 2. 模型与 ArcFace 损失头
    backbone = get_model(args.network, num_features=args.embedding_size, fp16=use_fp16).to(device)
    head = ArcFaceHead(args.embedding_size, num_classes, s=64.0, m=0.5).to(device)

    stats = count_params_and_macs(backbone)
    logger.info(f"Model {args.network} (train state): Params={stats['params_m']:.3f}M, FLOPs={stats['flops_m']:.1f}M")

    # 3. 优化器（BN / PReLU / bias 不做 weight decay）
    decay_params, no_decay_params = [], []
    for name, p in list(backbone.named_parameters()) + list(head.named_parameters()):
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or name.endswith(".gamma") or "bn" in name or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.SGD(
        [
            {"params": decay_params, "weight_decay": args.wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        momentum=0.9,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        head.train()
        running_loss = 0.0
        t_ep = time.perf_counter()

        for step, (imgs, labels) in enumerate(train_loader, start=1):
            lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            emb = backbone(imgs)
            loss = head(emb, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            global_step += 1

            if step % args.log_every == 0 or step == steps_per_epoch:
                avg_loss = running_loss / step
                speed = step * args.batch_size / max(time.perf_counter() - t_ep, 1e-6)
                logger.info(
                    f"Epoch [{epoch:02d}/{args.epochs}] Step [{step:04d}/{steps_per_epoch}] "
                    f"Loss: {avg_loss:.4f} | LR: {lr:.5f} | Speed: {speed:.0f} img/s"
                )

        # 保存最新权重
        torch.save(backbone.state_dict(), os.path.join(output_dir, "last.pt"))

        # 验证（每个 val_every 或最后一个 epoch 必跑）
        if (epoch % args.val_every == 0) or (epoch == args.epochs):
            metrics = verifier.eval_torch(backbone, device, batch_size=128)
            score = 0.5 * (metrics.get("cfp_fp", 0.0) + metrics.get("agedb_30", 0.0))
            if score == 0.0 and metrics:
                score = float(np.mean(list(metrics.values())))

            msg = " | ".join(f"{k}: {v * 100:.2f}%" for k, v in metrics.items())
            logger.info(f"[Val E{epoch:02d}] {msg} | avg_hard: {score * 100:.2f}%")

            if score > best_score:
                best_score = score
                best_metrics = dict(metrics)
                torch.save(backbone.state_dict(), os.path.join(output_dir, "best.pt"))
                logger.info(f"  -> New best saved (avg_hard={best_score * 100:.2f}%)")

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    logger.info(f"Training finished in {elapsed_min:.1f} min. Best avg_hard: {best_score * 100:.2f}%")

    # 统计部署态参数量与 FLOPs（如果是 RepVGG / MobileOne，合并后再统计）
    deploy_model = get_model(args.network, num_features=args.embedding_size, fp16=False).eval()
    deploy_model.reparameterize()
    deploy_stats = count_params_and_macs(deploy_model)

    append_results_csv(
        args.results_csv,
        {
            "network": args.network,
            "seed": args.seed,
            "epochs": args.epochs,
            "params_M": f"{deploy_stats['params_m']:.3f}",
            "flops_M": f"{deploy_stats['flops_m']:.1f}",
            "lfw": f"{best_metrics.get('lfw', 0.0) * 100:.2f}",
            "cfp_fp": f"{best_metrics.get('cfp_fp', 0.0) * 100:.2f}",
            "agedb_30": f"{best_metrics.get('agedb_30', 0.0) * 100:.2f}",
            "calfw": f"{best_metrics.get('calfw', 0.0) * 100:.2f}",
            "cplfw": f"{best_metrics.get('cplfw', 0.0) * 100:.2f}",
            "avg_hard": f"{best_score * 100:.2f}",
            "train_min": f"{elapsed_min:.1f}",
        },
    )


if __name__ == "__main__":
    main()
