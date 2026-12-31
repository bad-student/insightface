"""零 MXNet 依赖的人脸验证评测模块（支持 PyTorch 权重与 ONNX / INT8 模型）。

用法示例：
  # 评测 PyTorch 权重
  python eval/verification.py --data /data/faces_webface_112x112 --network b1_mbf --weights work_dirs/b1_mbf/best.pt
  # 评测导出的 FP32 / INT8 ONNX 模型
  python eval/verification.py --data /data/faces_webface_112x112 --onnx work_dirs/b1_mbf/model.onnx
"""

import argparse
import io
import os
import pickle
import sys
import time
from typing import Callable, Dict, List, Tuple

from PIL import Image
import numpy as np
from sklearn.model_selection import KFold
import torch


def load_bin(path: str, image_size: Tuple[int, int] = (112, 112)) -> Tuple[np.ndarray, np.ndarray]:
    """加载 InsightFace .bin 验证集，以 uint8 仅存原图以节省 8x 内存（推理时再在线归一化与翻转）。"""
    try:
        with open(path, "rb") as f:
            bins, issame_list = pickle.load(f)
    except UnicodeDecodeError:
        with open(path, "rb") as f:
            bins, issame_list = pickle.load(f, encoding="bytes")

    n = len(issame_list) * 2
    imgs = np.empty((n, 3, image_size[0], image_size[1]), dtype=np.uint8)

    for i in range(n):
        img = Image.open(io.BytesIO(bins[i])).convert("RGB")
        if img.size != (image_size[1], image_size[0]):
            img = img.resize((image_size[1], image_size[0]), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)  # [H, W, 3]
        imgs[i] = arr.transpose(2, 0, 1)       # [3, H, W]

    return imgs, np.asarray(issame_list, dtype=bool)


def _calculate_accuracy(threshold: float, dist: np.ndarray, actual_issame: np.ndarray) -> float:
    predict_issame = np.less(dist, threshold)
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    tn = np.sum(np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame)))
    return float(tp + tn) / dist.size


def evaluate_embeddings(embeddings: np.ndarray, actual_issame: np.ndarray, nrof_folds: int = 10) -> Tuple[float, float]:
    """10 折交叉验证计算人脸验证准确率 (mean, std)。"""
    thresholds = np.arange(0.0, 4.0, 0.01)
    emb1 = embeddings[0::2]
    emb2 = embeddings[1::2]
    dist = np.sum(np.square(emb1 - emb2), axis=1)

    k_fold = KFold(n_splits=nrof_folds, shuffle=False)
    indices = np.arange(len(actual_issame))
    accs = np.zeros(nrof_folds, dtype=np.float64)

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        best_th, best_acc = 0.0, -1.0
        for th in thresholds:
            acc = _calculate_accuracy(th, dist[train_set], actual_issame[train_set])
            if acc > best_acc:
                best_acc = acc
                best_th = th
        accs[fold_idx] = _calculate_accuracy(best_th, dist[test_set], actual_issame[test_set])

    return float(np.mean(accs)), float(np.std(accs))


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def evaluate_dataset(
    imgs: np.ndarray,
    issame: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    batch_size: int = 128,
) -> Tuple[float, float, float]:
    """用统一推理回调评测单个验证集（按 batch 在线归一化与水平翻转），返回 (acc_flip, std, infer_seconds)。"""
    n = imgs.shape[0]
    orig_chunks = []
    flip_chunks = []
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        raw = imgs[start : start + batch_size]
        batch = (raw.astype(np.float32) / 255.0 - 0.5) / 0.5
        batch_flip = np.ascontiguousarray(batch[:, :, :, ::-1])
        orig_chunks.append(infer_fn(batch))
        flip_chunks.append(infer_fn(batch_flip))
    elapsed = time.perf_counter() - t0

    emb_orig = np.concatenate(orig_chunks, axis=0)
    emb_flip = np.concatenate(flip_chunks, axis=0)
    embeddings = _l2_normalize(emb_orig + emb_flip)
    acc, std = evaluate_embeddings(embeddings, issame)
    return acc, std, elapsed


class Verifier:
    """在内存中缓存多个 .bin 验证集（uint8 原图，仅占 ~2.3GB），训练过程中反复调用无需重复解码。"""

    def __init__(self, data_dir: str, targets: List[str]):
        self.datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for name in targets:
            path = os.path.join(data_dir, f"{name}.bin")
            if os.path.exists(path):
                self.datasets[name] = load_bin(path)
            else:
                print(f"[Warn] Validation bin not found, skipped: {path}")

    @torch.no_grad()
    def eval_torch(self, backbone: torch.nn.Module, device: torch.device, batch_size: int = 128) -> Dict[str, float]:
        was_training = backbone.training
        backbone.eval()

        def _infer(batch_np: np.ndarray) -> np.ndarray:
            x = torch.from_numpy(batch_np).to(device, non_blocking=True)
            return backbone(x).float().cpu().numpy()

        results: Dict[str, float] = {}
        for name, (imgs, issame) in self.datasets.items():
            acc, _, _ = evaluate_dataset(imgs, issame, _infer, batch_size=batch_size)
            results[name] = acc

        if was_training:
            backbone.train()
        return results

    def eval_onnx(self, onnx_path: str, batch_size: int = 1, provider: str = "CPUExecutionProvider") -> Dict[str, float]:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=[provider])
        inp_name = sess.get_inputs()[0].name
        # 若 ONNX 为静态 batch=1，则按单张循环推理
        static_bs = sess.get_inputs()[0].shape[0]
        eff_bs = 1 if (isinstance(static_bs, int) and static_bs == 1) else batch_size

        def _infer(batch_np: np.ndarray) -> np.ndarray:
            if eff_bs == 1 and batch_np.shape[0] > 1:
                outs = [sess.run(None, {inp_name: batch_np[i : i + 1]})[0] for i in range(batch_np.shape[0])]
                return np.concatenate(outs, axis=0)
            return sess.run(None, {inp_name: batch_np})[0]

        results: Dict[str, float] = {}
        for name, (imgs, issame) in self.datasets.items():
            acc, _, elapsed = evaluate_dataset(imgs, issame, _infer, batch_size=eff_bs)
            results[name] = acc
            print(f"  [ONNX] {name:10s}: {acc * 100:.2f}% ({elapsed:.1f}s)", flush=True)
        return results


def main():
    # 支持从项目根目录或 eval/ 目录直接运行
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    parser = argparse.ArgumentParser(description="Verify PyTorch or ONNX face recognition model")
    parser.add_argument("--data", type=str, required=True, help="Directory containing *.bin files")
    parser.add_argument("--targets", nargs="+", default=["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"])
    parser.add_argument("--network", type=str, default=None, help="Backbone name (for PyTorch mode)")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pt weights (for PyTorch mode)")
    parser.add_argument("--reparam", action="store_true", help="Call reparameterize() before PyTorch eval")
    parser.add_argument("--onnx", type=str, default=None, help="Path to .onnx model (for ONNX Runtime mode)")
    parser.add_argument("--provider", type=str, default="CPUExecutionProvider", help="ONNX Runtime execution provider")
    parser.add_argument("--embedding-size", type=int, default=512, help="Embedding size used at training time (PyTorch mode)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    verifier = Verifier(args.data, args.targets)
    if args.onnx:
        results = verifier.eval_onnx(args.onnx, batch_size=args.batch_size, provider=args.provider)
    else:
        if not args.network or not args.weights:
            raise ValueError("Specify either --onnx OR both --network and --weights")
        from backbones import get_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = get_model(args.network, num_features=args.embedding_size, fp16=False)
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        if args.reparam:
            model.reparameterize()
        model.to(device)
        results = verifier.eval_torch(model, device, batch_size=args.batch_size)

    for k, v in results.items():
        print(f"  {k:10s}: {v * 100:.2f}%")
    if "cfp_fp" in results and "agedb_30" in results:
        avg_hard = 0.5 * (results["cfp_fp"] + results["agedb_30"])
        print(f"  {'avg_hard':10s}: {avg_hard * 100:.2f}%  (mean of cfp_fp & agedb_30)")


if __name__ == "__main__":
    main()
