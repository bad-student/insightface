#!/usr/bin/env bash
# 平台 B 云端 RTX 3090 串行消融队列脚本
# 用法：
#   bash run_ablation.sh batch1 /root/autodl-tmp/faces_webface_112x112
#   bash run_ablation.sh batch2 /root/autodl-tmp/faces_webface_112x112
#   bash run_ablation.sh batch3 /root/autodl-tmp/faces_webface_112x112
#   bash run_ablation.sh all    /root/autodl-tmp/faces_webface_112x112

set -euo pipefail

BATCH="${1:-batch1}"
DATA_DIR="${2:-/root/autodl-tmp/faces_webface_112x112}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-25}"
BS="${BS:-512}"

case "$BATCH" in
  batch1)
    # 第 1 批：基准 + 倒残差消融 + GDConv 消融 + ReLU 对照
    MODELS=(b1_mbf b1_mbf_relu b3_dsconv b8_gap)
    ;;
  batch2)
    # 第 2 批：主流卷积块 & 注意力横向对比
    MODELS=(b2_fused b4_convnext b6_ghost b7_se b7_eca b7_ca)
    ;;
  batch3)
    # 第 3 批：重参数化专场（RepVGG + MobileOne）
    MODELS=(b5a_repvgg b5b_mobileone)
    ;;
  all)
    MODELS=(b1_mbf b1_mbf_relu b3_dsconv b8_gap b2_fused b4_convnext b6_ghost b7_se b7_eca b7_ca b5a_repvgg b5b_mobileone)
    ;;
  *)
    echo "Unknown batch: $BATCH (choose: batch1 | batch2 | batch3 | all)"
    exit 1
    ;;
esac

echo "=== Running Platform B [$BATCH] on $DATA_DIR (seed=$SEED, epochs=$EPOCHS, bs=$BS) ==="
for net in "${MODELS[@]}"; do
  echo ""
  echo ">>> [$(date '+%F %T')] Start training: $net"
  python train.py \
    --network "$net" \
    --data "$DATA_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BS" \
    --seed "$SEED"

  echo ">>> [$(date '+%F %T')] Exporting static ONNX: $net"
  python export_onnx.py \
    --network "$net" \
    --weights "work_dirs/${net}_s${SEED}/best.pt" \
    --simplify
done

echo ""
echo "=== Done! Summary table (work_dirs/results.csv) ==="
cat work_dirs/results.csv

# 如需夜间跑完自动关机，取消下面一行注释：
# /usr/bin/shutdown -h now
