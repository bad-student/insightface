# 平台 B：MobileFaceNet + ArcFace 卷积块消融实验

面向单卡云 GPU（**PyTorch 2.4.1 / Ubuntu 22.04 / CUDA 12.1 / Python 3.10**）与**端侧部署**，零 MXNet / DDP 依赖，直接读取 `faces_webface_112x112`（`.rec/.idx` 与 `.bin`）。

## 目录结构

```text
arcface_torch/
├── backbones/
│   ├── __init__.py       # 模型注册（b1_mbf ~ b8_gap）
│   ├── blocks.py         # DSConv / MBConv / Fused-MBConv / ConvNeXt / RepVGG / MobileOne / Ghost / SE / ECA / CA
│   └── mobilefacenet.py  # 可插拔骨架（推理态统一对齐 ~220 MFLOPs ±5%）
├── dataset.py            # 纯 Python RecordIO 读取器（无需 mxnet）
├── losses.py             # 单卡标准 ArcFace 损失头（FP32 余弦，AMP 安全）
├── eval/verification.py  # .bin 验证评测（同时支持 PyTorch 权重和 FP32/INT8 ONNX）
├── train.py              # 单卡训练主脚本（自动保存 best.pt 并汇总 work_dirs/results.csv）
├── export_onnx.py        # 自动 eval + reparameterize + 静态 [1,3,112,112] ONNX 导出与校验
├── check_models.py       # 冒烟测试：校验参数量、FLOPs 对齐、重参数化等价性 (<1e-5)
├── run_ablation.sh       # 云端 3090 串行队列脚本（batch1 / batch2 / batch3 / all）
└── requirements.txt
```

## 快速上手（云端 RTX 3090）

### 1. 安装依赖与解压数据

```bash
pip install -r requirements.txt
unzip -q faces_webface_112x112.zip -d /root/autodl-tmp/
```

### 2. 冒烟测试（确认环境、FLOPs 对齐与重参数化等价性）

```bash
python check_models.py
```

### 3. 训练

```bash
# 单次训练（3090 单卡 25 epoch 约 1~1.5 小时）
python train.py --network b1_mbf --data /root/autodl-tmp/faces_webface_112x112

# 分批串行跑（建议放 tmux 里）
bash run_ablation.sh batch1 /root/autodl-tmp/faces_webface_112x112
bash run_ablation.sh batch2 /root/autodl-tmp/faces_webface_112x112
bash run_ablation.sh batch3 /root/autodl-tmp/faces_webface_112x112
```

所有实验结束后会自动把指标追加到 `work_dirs/results.csv`（重点看 `cfp_fp`、`agedb_30` 及二者均值 `avg_hard`）。

### 4. 导出静态 ONNX 与评测量化模型

```bash
# 导出（RepVGG / MobileOne 会自动合并多分支并校验误差 < 1e-4）
python export_onnx.py --network b5a_repvgg --weights work_dirs/b5a_repvgg_s42/best.pt --simplify --bench

# 用同一套 .bin 验证集评测导出/量化后的 ONNX 精度（计算 INT8 掉点）
python eval/verification.py --data /root/autodl-tmp/faces_webface_112x112 --onnx work_dirs/b5a_repvgg_s42/b5a_repvgg.onnx
```

## 模型清单

| 模型名 | 说明 | 对应实验 |
|---|---|---|
| `b1_mbf` | 原版 MobileFaceNet（MBConv + PReLU + GDConv，~221M FLOPs） | B1 基准 |
| `b1_mbf_relu` | B1 将 PReLU 替换为 ReLU（端侧 NPU 对照） | B1 激活对照 |
| `b2_fused` | Stage 1 浅层替换为 Fused-MBConv，深层保留 MBConv | B2 浅层提速 |
| `b3_dsconv` | 全部替换为纯 DSConv（无升维、无残差，拉宽对齐 FLOPs） | B3 倒残差消融 |
| `b4_convnext` | 7×7 DW ConvNeXt-BN 块（端侧友好版） | B4 大卷积核 |
| `b4_convnext_ln` | 原版 ConvNeXt（LayerNorm + GELU，端侧支持度对照） | B4 原版对照 |
| `b5a_repvgg` | RepVGG 多分支训练 → 合并为纯 3×3 卷积 | B5a 重参数化 |
| `b5b_mobileone` | MobileOne 多分支训练 → 合并后结构与 `b3_dsconv` 完全一致 | B5b 重参数化 |
| `b6_ghost` | GhostBottleneck 块 | B6 廉价特征 |
| `b7_se` / `b7_eca` / `b7_ca` | B1 分别加入 SE / ECA / Coordinate Attention | B7 注意力对比 |
| `b8_gap` | B1 将 `7×7 GDConv` 输出头替换为全局平均池化 GAP | B8 输出头消融 |
