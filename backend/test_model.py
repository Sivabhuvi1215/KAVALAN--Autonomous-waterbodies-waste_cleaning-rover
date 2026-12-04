#!/usr/bin/env python3
"""Live IP Webcam vision test script using the trained or optimized YOLO model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_model() -> Path:
    candidates = (
        PROJECT_ROOT / "models" / "trained_openvino_model",
        PROJECT_ROOT / "models" / "trained.onnx",
        PROJECT_ROOT / "models" / "trained.pt",
        PROJECT_ROOT / "models" / "yolov8n.pt",
    )
    for path in candidates:
        if path.exists():
            return path
    return PROJECT_ROOT / "models" / "trained.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Test YOLO inference against a live MJPEG or webcam stream.")
    parser.add_argument(
        "--source",
        default=os.getenv("CAMERA_URL", "http://192.168.1.100:8080/video"),
        help="Camera stream URL (e.g. http://<phone-ip>:8080/video) or webcam index",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("YOLO_MODEL_PATH", str(_resolve_default_model())),
        help="Path to .pt, .onnx, or OpenVINO model directory",
    )
    parser.add_argument("--conf", type=float, default=float(os.getenv("YOLO_CONFIDENCE", "0.45")))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("YOLO_IMGSZ", "640")))
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path), task="detect")

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    print(f"Connecting to {source} ... Press 'q' in the video window to quit.")

    results = model(source=source, stream=True, conf=args.conf, imgsz=args.imgsz)
    try:
        for result in results:
            annotated_frame = result.plot()
            cv2.imshow("Hydro-Nav - Vision Test", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Shutting down stream...")
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
