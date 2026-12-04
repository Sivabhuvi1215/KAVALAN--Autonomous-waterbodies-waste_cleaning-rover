#!/usr/bin/env python3
"""Export and benchmark an optimized YOLO model (OpenVINO IR or ONNX) for Hydro-Nav."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def export_model(model_path: Path, fmt: str, imgsz: int, half: bool) -> Path:
    if not model_path.exists():
        raise FileNotFoundError(f"Source model not found: {model_path}")

    target_fmt = fmt
    if target_fmt == "auto":
        if _has_module("openvino"):
            target_fmt = "openvino"
        elif _has_module("onnx") and _has_module("onnxruntime"):
            target_fmt = "onnx"
        else:
            raise RuntimeError("Install 'openvino' or 'onnx onnxruntime' to export an optimized model.")

    model = YOLO(str(model_path), task="detect")
    export_kwargs = {"format": target_fmt, "imgsz": imgsz}
    if target_fmt == "onnx":
        export_kwargs.update({"simplify": True, "dynamic": False})
    elif target_fmt == "openvino":
        export_kwargs.update({"half": half})

    print(f"Exporting {model_path.name} -> {target_fmt} (imgsz={imgsz})...")
    exported = Path(model.export(**export_kwargs))
    print(f"Optimized model created at: {exported}")
    return exported


def benchmark(model_path: Path, imgsz: int, runs: int) -> None:
    model = YOLO(str(model_path), task="detect")
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=imgsz, device="cpu", verbose=False)

    start = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, imgsz=imgsz, device="cpu", verbose=False)
    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / max(1, runs)) * 1000.0
    fps = runs / max(elapsed, 1e-6)
    print(f"Benchmark ({model_path.name}, CPU, imgsz={imgsz}): {avg_ms:.1f} ms/frame ({fps:.1f} FPS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark an optimized YOLO model.")
    parser.add_argument("--model", default="models/trained.pt", help="Path to source .pt weights")
    parser.add_argument("--format", default="auto", choices=["auto", "openvino", "onnx"], help="Export format")
    parser.add_argument("--imgsz", type=int, default=640, help="Square inference resolution")
    parser.add_argument("--half", action="store_true", help="Use FP16 where supported")
    parser.add_argument("--benchmark", action="store_true", help="Run a short CPU latency benchmark")
    parser.add_argument("--runs", type=int, default=20, help="Number of benchmark iterations")
    args = parser.parse_args()

    src = Path(args.model)
    if not src.is_absolute():
        src = PROJECT_ROOT / src

    exported = export_model(src, args.format, args.imgsz, args.half)
    if args.benchmark:
        benchmark(src, args.imgsz, args.runs)
        benchmark(exported, args.imgsz, args.runs)


if __name__ == "__main__":
    main()
