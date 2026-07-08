#!/usr/bin/env python3
"""Convert the thermal fall ONNX model to RKNN for RK3588."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Convert thermal fall ONNX to RKNN.")
    parser.add_argument(
        "--onnx",
        default="/mnt/hgfs/VMshare/fall_notebook/thermal_fall_temporal_cnn.onnx",
        help="input ONNX model",
    )
    parser.add_argument(
        "--out",
        default="/mnt/hgfs/VMshare/fall_notebook/thermal_fall_temporal_cnn.rknn",
        help="output RKNN model",
    )
    parser.add_argument("--target", default="rk3588")
    parser.add_argument("--quantize", action="store_true", help="enable int8 quantization later")
    parser.add_argument("--dataset", default="", help="calibration dataset txt for quantization")
    args = parser.parse_args()

    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise SystemExit(
            "Cannot import rknn.api. Install RKNN-Toolkit2 in this Python environment first."
        ) from exc

    onnx_path = Path(args.onnx)
    out_path = Path(args.out)
    if not onnx_path.exists():
        raise SystemExit(f"ONNX not found: {onnx_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=True)
    print(f"config target_platform={args.target}")
    ret = rknn.config(target_platform=args.target)
    if ret != 0:
        raise SystemExit(f"rknn.config failed: {ret}")

    print(f"loading ONNX: {onnx_path}")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise SystemExit(f"rknn.load_onnx failed: {ret}")

    do_quant = bool(args.quantize)
    dataset = args.dataset or None
    print(f"building RKNN quantize={do_quant}")
    ret = rknn.build(do_quantization=do_quant, dataset=dataset)
    if ret != 0:
        raise SystemExit(f"rknn.build failed: {ret}")

    print(f"exporting RKNN: {out_path}")
    ret = rknn.export_rknn(str(out_path))
    if ret != 0:
        raise SystemExit(f"rknn.export_rknn failed: {ret}")

    rknn.release()
    print("done")


if __name__ == "__main__":
    main()

