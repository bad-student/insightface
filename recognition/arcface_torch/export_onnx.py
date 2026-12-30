"""导出端侧静态 shape [1, 3, 112, 112] ONNX（自动执行 eval + reparameterize + 精度校验）。

用法示例：
  python export_onnx.py --network b5a_repvgg --weights work_dirs/b5a_repvgg_s42/best.pt --simplify --bench
  # 不传 --weights 可直接导出随机权重用于上板提前测延迟
  python export_onnx.py --network b2_fused --output work_dirs/b2_fused.onnx --simplify
"""

import argparse
import os
import time

import numpy as np
import torch

from backbones import AVAILABLE_MODELS, get_model


def main():
    parser = argparse.ArgumentParser(description="Export static ONNX for edge deployment")
    parser.add_argument("--network", type=str, required=True, choices=AVAILABLE_MODELS)
    parser.add_argument("--weights", type=str, default=None, help="Path to .pt weights (optional)")
    parser.add_argument("--output", type=str, default=None, help="Output .onnx path")
    parser.add_argument("--embedding-size", type=int, default=512)
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version (11-13 recommended for NPU)")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim simplification")
    parser.add_argument("--bench", action="store_true", help="Benchmark ONNX Runtime CPU latency")
    args = parser.parse_args()

    model = get_model(args.network, num_features=args.embedding_size, fp16=False)
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    model.eval()

    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)
    with torch.no_grad():
        y_before = model(dummy).numpy()

    # 重参数化合并（对非重参数化模型无副作用）
    model.reparameterize()
    with torch.no_grad():
        y_after = model(dummy).numpy()
    reparam_diff = float(np.max(np.abs(y_before - y_after)))
    print(f"[Reparam check] max diff = {reparam_diff:.2e}")
    assert reparam_diff < 1e-4, f"Reparameterize mismatch: {reparam_diff}"

    out_path = args.output
    if out_path is None:
        base_dir = os.path.dirname(args.weights) if args.weights else "work_dirs/onnx"
        out_path = os.path.join(base_dir, f"{args.network}.onnx")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["embedding"],
        opset_version=args.opset,
        do_constant_folding=True,
    )

    if args.simplify:
        import onnx
        from onnxsim import simplify

        onnx_model = onnx.load(out_path)
        onnx_model, check = simplify(onnx_model)
        assert check, "onnxsim validation failed"
        onnx.save(onnx_model, out_path)
        print("[onnxsim] Simplified successfully")

    # 用 ONNX Runtime 校验输出一致性
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"input": dummy.numpy()})[0]
        onnx_diff = float(np.max(np.abs(y_after - y_onnx)))
        print(f"[ONNX check]    max diff = {onnx_diff:.2e} -> saved to {out_path}")
        assert onnx_diff < 1e-3, f"ONNX output mismatch too large: {onnx_diff}"

        if args.bench:
            inp = {"input": dummy.numpy()}
            for _ in range(10):
                sess.run(None, inp)
            iters = 100
            t0 = time.perf_counter()
            for _ in range(iters):
                sess.run(None, inp)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            print(f"[ORT CPU bench] {ms:.2f} ms / image (batch=1)")
    except ImportError:
        print(f"[Exported] {out_path} (install onnxruntime to verify & benchmark)")


if __name__ == "__main__":
    main()
