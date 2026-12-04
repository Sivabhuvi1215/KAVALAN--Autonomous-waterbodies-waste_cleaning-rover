#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SYSTEM: Hydro-Nav Tactical OS - Central Laptop Master Node
ARCHITECTURE: Asynchronous Hub-and-Spoke WebSocket Server
DESCRIPTION:
    WebSocket hub for the Next.js tactical dashboard (8765) and ESP32 hardware
    (81). YOLOv8 runs on a daemon thread. Kinematics uses a vision-gated
    step-and-wait handshake so the ESP32 is never spammed.
================================================================================
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import smtplib
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import websockets

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:  # pragma: no cover
    YOLO = None

try:
    from shapely.geometry import LineString, Point, Polygon  # type: ignore
except ImportError:  # pragma: no cover
    LineString = Point = Polygon = None  # type: ignore

# ==============================================================================
# 1. TACTICAL LOGGING CONFIGURATION
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d [%(levelname)s] [%(name)s] -> %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("MasterNode")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding process env."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv(PROJECT_ROOT / ".env")


def _resolve_project_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _default_model_path() -> str:
    for candidate in ("models/trained.pt", "trained.pt", "models/yolov8n.pt", "yolov8n.pt"):
        resolved = PROJECT_ROOT / candidate
        if resolved.exists():
            return str(resolved)
    return str(PROJECT_ROOT / "models" / "trained.pt")


# ==============================================================================
# 2. CONFIGURATION
# ==============================================================================
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", _default_model_path())
OPTIMIZED_MODEL_FORMAT = os.getenv("OPTIMIZED_MODEL_FORMAT", "auto").strip().lower()
AUTO_EXPORT_MODEL = os.getenv("AUTO_EXPORT_MODEL", "true").strip().lower() in {"1", "true", "yes", "on"}
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "640"))
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.35"))
CONF_OBSTACLE = float(os.getenv("CONF_OBSTACLE", "0.35"))
CONF_TRASH = float(os.getenv("CONF_TRASH", "0.30"))
REVERSE_DURATION_MS = int(os.getenv("REVERSE_DURATION_MS", "500"))
OBSTACLE_HEIGHT_RATIO = 0.40
HIGH_TRASH_COUNT = 3
SWEPT_WIDTH_M = float(os.getenv("SWEPT_WIDTH_M", "7.0"))
COVERAGE_COMPLETE_PCT = 85.0
HISTORY_PATH = _resolve_project_path(os.getenv("MISSION_HISTORY_PATH", "mission_history.json"))
OBSTACLE_PROXIMITY_M = 2.0
FOOTPRINT_IGNORE_M = 0.8
MIN_OBSTACLE_AHEAD_M = 1.0
SPAWN_IGNORE_M = 0.8
FRONTAL_CONE_MIN = 0.20
FRONTAL_CONE_MAX = 0.80
AFTER_PHOTO_RADIUS_M = 1.0
DIRTY_ZONE_RADIUS_M = 1.5
VISION_INTERVAL_S = float(os.getenv("VISION_INTERVAL_S", "0.12"))
# Distance per FORWARD pulse ≈ LINEAR_SPEED * (STEP_DURATION_MS / 1000).
# Raise STEP_DURATION_MS to cover more water per drive; raise LINEAR_SPEED
# (in CentralServerHub) to match map/UI speed to the physical pulse.
STEP_DURATION_MS = 1600
TURN_DURATION_MS = 250
# Bow-first alignment bursts. Forward is illegal until the IMU proves the bow is on the bearing.
ALIGN_TURN_BURST_MS = 200
ALIGN_CORRECT_BURST_MS = 100
HEADING_ALIGN_DEG = 8.0
ALIGN_TOLERANCE_DEG = HEADING_ALIGN_DEG
ROTATION_DEG_PER_STEP = float(os.getenv("ROTATION_DEG_PER_STEP", "10.0"))
STUCK_TURN_PROGRESS_DEG = 1.5
STUCK_TURN_ATTEMPTS = 3
# Vision gate states; emergency motor commands are direction strings only.
NAVIGATING = 0
CONFIRMING = 1
VISION_BLOCKED = 2
CONFIRM_FRAME_COUNT = 15
OBSTACLE_TRIGGER_CONF = 0.30
CONFIRM_AVERAGE_CONF = 0.60
BINARY_MOTOR_CMDS = ("FORWARD", "STOP", "TURN_LEFT", "TURN_RIGHT")
_STATE_NAMES = {
    NAVIGATING: "NAVIGATING",
    CONFIRMING: "CONFIRMING",
    VISION_BLOCKED: "VISION_BLOCKED",
}
vision_nav_state = NAVIGATING

# Email delivery is optional and configured via environment variables (.env).
SMTP_SENDER = os.getenv("SMTP_SENDER", "").strip()
SMTP_USER = (os.getenv("SMTP_USER") or SMTP_SENDER).strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
REPORT_RECIPIENT = os.getenv("REPORT_RECIPIENT", "").strip()

REPORTS_ROOT = _resolve_project_path(os.getenv("MISSION_REPORTS_DIR", "mission_reports"))
DEFAULT_CAMERA_URL = os.getenv("CAMERA_URL", "http://192.168.1.100:8080/video").strip()
UI_WS_PORT = int(os.getenv("UI_WS_PORT", "8765"))
HW_WS_PORT = int(os.getenv("HW_WS_PORT", "81"))

Coord = Tuple[float, float]


def calculate_xy_offset(x: float, y: float, distance_m: float, bearing_deg: float) -> Coord:
    """Project a point in the map's local meter coordinates using its IMU heading convention."""
    bearing_rad = math.radians(bearing_deg)
    return (
        x + distance_m * math.cos(bearing_rad),
        y + distance_m * math.sin(bearing_rad),
    )


def inject_semicircle_bypass(
    current_x: float,
    current_y: float,
    current_heading: float,
    waypoint_list: List[Dict[str, Any]],
    insert_at: int = 0,
) -> List[Dict[str, Any]]:
    """Prepend three local-map detour points, keeping the original waypoint entries intact."""
    points = (
        (*calculate_xy_offset(current_x, current_y, 2.5, current_heading + 45), "ENTRY"),
        (*calculate_xy_offset(current_x, current_y, 4.0, current_heading), "APEX"),
        (*calculate_xy_offset(current_x, current_y, 5.0, current_heading - 45), "EXIT"),
    )
    for offset, (x, y, role) in enumerate(points):
        waypoint_list.insert(
            insert_at + offset,
            {"x": round(x, 3), "y": round(y, 3), "kind": "BYPASS", "role": role},
        )
    return waypoint_list


def _norm_heading(deg: float) -> float:
    while deg > 180.0:
        deg -= 360.0
    while deg < -180.0:
        deg += 360.0
    return deg


def apply_roi_and_draw(frame):
    """Mask the water region inside a horizontal trapezoid and draw its outline."""
    if frame is None or cv2 is None or np is None:
        height = 0 if frame is None else int(frame.shape[0])
        return frame, frame, height
    height, width = frame.shape[:2]

    top_left = [int(width * 0.10), int(height * 0.15)]
    top_right = [int(width * 0.90), int(height * 0.15)]
    bottom_right = [int(width * 0.75), int(height * 0.65)]
    bottom_left = [int(width * 0.25), int(height * 0.65)]

    roi_vertices = np.array(
        [[top_left, top_right, bottom_right, bottom_left]],
        dtype=np.int32,
    )

    mask = np.zeros_like(frame)
    cv2.fillPoly(mask, [roi_vertices], (255, 255, 255))
    roi_frame = cv2.bitwise_and(frame, mask)

    cv2.polylines(frame, [roi_vertices], isClosed=True, color=(0, 255, 255), thickness=2)

    return roi_frame, frame, height


def _paint_hud(ui_frame, text: str, y: int) -> None:
    if ui_frame is None or cv2 is None or not text:
        return
    cv2.putText(ui_frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)


def advance_vision_navigation(
    detections: List[Detection],
    ui_frame,
    hub: "CentralServerHub",
    send_motor,
) -> None:
    """Gate waypoint navigation until 15 vision frames confirm or clear an obstacle."""
    global vision_nav_state
    obstacles = [
        det
        for det in detections
        if det.kind == "OBSTACLE"
        and det.in_center
        and det.conf > OBSTACLE_TRIGGER_CONF
    ]
    primary = max(obstacles, key=lambda det: det.conf) if obstacles else None

    if primary is None:
        hub._vision_false_positive_latched = False
        if hub._vision_obstacle_latched:
            hub._vision_obstacle_latched = False
            hub._latched_obstacle_xy = None
    elif hub._vision_false_positive_latched:
        if primary.conf < CONFIRM_AVERAGE_CONF:
            primary = None
        else:
            hub._vision_false_positive_latched = False

    if hub._vision_obstacle_latched and primary is not None:
        candidate_xy = hub._obstacle_world_xy(primary)
        if (
            candidate_xy is not None
            and hub._latched_obstacle_xy is not None
            and math.hypot(
                candidate_xy[0] - hub._latched_obstacle_xy[0],
                candidate_xy[1] - hub._latched_obstacle_xy[1],
            ) < OBSTACLE_PROXIMITY_M
        ):
            primary = None
        else:
            hub._vision_obstacle_latched = False
            hub._latched_obstacle_xy = None

    if vision_nav_state == NAVIGATING:
        if primary is not None and not hub._vision_obstacle_latched:
            logger.info("[VISION] Potential obstacle detected; stopping navigation to clarify.")
            hub.confirm_frames = 0
            hub.confirm_buffer.clear()
            hub._confirm_candidate = primary
            hub.telemetry.nav_state = "CONFIRMING"
            send_motor("STOP", force=True)
            vision_nav_state = CONFIRMING
    elif vision_nav_state == CONFIRMING:
        if hub.telemetry.motor_cmd != "STOP":
            send_motor("STOP", force=True)
        hub.confirm_frames += 1
        hub.confirm_buffer.append(float(primary.conf) if primary is not None else 0.0)
        if primary is not None and (
            hub._confirm_candidate is None or primary.conf > hub._confirm_candidate.conf
        ):
            hub._confirm_candidate = primary
        _paint_hud(ui_frame, f"Gathering frames: {hub.confirm_frames}/{CONFIRM_FRAME_COUNT}", 52)

        if hub.confirm_frames >= CONFIRM_FRAME_COUNT:
            average = sum(hub.confirm_buffer) / len(hub.confirm_buffer)
            if average >= CONFIRM_AVERAGE_CONF and hub._confirm_candidate is not None:
                logger.info("[VISION] Obstacle confirmed with average confidence %.2f.", average)
                if hub._on_vision_obstacle_confirmed(hub._confirm_candidate):
                    hub._vision_obstacle_latched = True
                    vision_nav_state = NAVIGATING
                else:
                    vision_nav_state = VISION_BLOCKED
                    hub.telemetry.nav_state = "VISION_BLOCKED"
                    hub.telemetry.clearance = "UNSAFE_OBSTACLE"
            else:
                logger.info("[VISION] False positive cleared (average confidence %.2f).", average)
                vision_nav_state = NAVIGATING
                hub._vision_obstacle_latched = False
                hub._vision_false_positive_latched = True
            hub.confirm_frames = 0
            hub.confirm_buffer.clear()
            hub._confirm_candidate = None

    _paint_hud(ui_frame, _STATE_NAMES.get(vision_nav_state, "NAVIGATING"), 28)


def _scaled_roi_polygon(frame_w: int, frame_h: int):
    if cv2 is None or np is None or frame_w <= 0 or frame_h <= 0:
        return None
    top_left = [int(frame_w * 0.10), int(frame_h * 0.15)]
    top_right = [int(frame_w * 0.90), int(frame_h * 0.15)]
    bottom_right = [int(frame_w * 0.75), int(frame_h * 0.65)]
    bottom_left = [int(frame_w * 0.25), int(frame_h * 0.65)]
    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype=np.int32,
    )


def _heading_delta(target: float, current: float) -> float:
    return (target - current + 180.0) % 360.0 - 180.0


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "live", "on"}
    return False


def _bbox_distance_m(height_ratio: float) -> float:
    return min(10.0, 0.80 / max(float(height_ratio), 0.08))


def _quantize_key(x: float, y: float) -> Coord:
    return (round(float(x), 1), round(float(y), 1))


# ==============================================================================
# 3. SYSTEM STATE
# ==============================================================================
@dataclass
class Detection:
    kind: str  # OBSTACLE | TRASH
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    name: str
    cx_norm: float
    height_ratio: float
    in_center: bool


@dataclass
class RoverTelemetry:
    x: float = -99.1
    y: float = 0.0
    yaw: float = 0.0
    moving: bool = False
    cmd: str = "IDLE"
    motor_cmd: str = "STOP"
    nav_state: str = "IDLE"
    clearance: str = "SAFE_TO_PROCEED"
    heartbeat_ms: int = 0
    mode: str = "IDLE"
    target_idx: int = 0
    waypoints: List[Dict[str, Any]] = field(default_factory=list)
    primary_waypoints: List[Dict[str, Any]] = field(default_factory=list)
    dock: Dict[str, float] = field(default_factory=lambda: {"x": -99.1, "y": 0.0})
    ui_connected: bool = False
    esp32_connected: bool = False
    mission_id: str = ""
    mission_phase: str = "IDLE"  # IDLE | CLEANING | SURVEILLANCE | RETURNING_TO_DOCK
    abort_generation: int = 0
    latest_detections: List[Detection] = field(default_factory=list)
    trash_count: int = 0
    obstacle_count: int = 0
    frame_w: float = 1.0
    frame_h: float = 1.0
    learned_obstacles: List[Dict[str, float]] = field(default_factory=list)
    sludge_marks: List[Dict[str, float]] = field(default_factory=list)
    last_obstacle_inject: float = 0.0
    report_sent: bool = False
    latest_frame: Any = None
    vision_ready: bool = False
    handshake: str = "READY"  # READY | WAITING_FOR_ESP
    waypoints_cleared: int = 0
    surveillance_complete: bool = False
    original_waypoint_count: int = 0
    camera_url: Optional[str] = None
    stuck_turn_attempts: int = 0
    last_heading_error: Optional[float] = None
    # Hardware truth from the ESP32 WebSocket on port 81. Yaw is never invented here.
    imu_connected: bool = False
    hardware_mode: str = "SIMULATED"  # LIVE when imu_connected else SIMULATED
    mission_polygon: List[Dict[str, float]] = field(default_factory=list)
    area_covered_pct: float = 0.0
    history_logged: bool = False


# ==============================================================================
# 4. CAMERA + YOLO (daemon thread, never blocks the WS loop)
# ==============================================================================
class LatestFrameCamera:
    """Keep only the newest MJPEG frame. URL can be swapped at runtime."""

    def __init__(self, url: str) -> None:
        self._url_lock = threading.Lock()
        self._url = url
        self._lock = threading.Lock()
        self._frame = None
        self._stopped = threading.Event()
        self._reconnect = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.opened = False

    @property
    def url(self) -> str:
        with self._url_lock:
            return self._url

    def set_url(self, url: str) -> None:
        url = (url or "").strip()
        if not url:
            return
        with self._url_lock:
            if url == self._url:
                return
            self._url = url
        logger.info("[VISION] Camera URL updated -> %s", url)
        self._reconnect.set()

    def start(self) -> "LatestFrameCamera":
        if cv2 is None:
            logger.warning("[VISION] OpenCV is not installed; camera capture disabled.")
            return self
        if self._thread and self._thread.is_alive():
            return self
        self._stopped.clear()
        self._reconnect.clear()
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stopped.is_set():
            url = self.url
            if not url:
                time.sleep(1)
                continue
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                logger.warning("[VISION] Camera stream unavailable (%s). Retrying...", url)
                time.sleep(2.0)
                continue
            self.opened = True
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            logger.info("[VISION] Camera stream opened: %s", url)
            while not self._stopped.is_set() and not self._reconnect.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    break
                with self._lock:
                    self._frame = frame
            cap.release()
            self.opened = False
            self._reconnect.clear()
            time.sleep(0.25)

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        self._stopped.set()
        self._reconnect.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._frame = None
        self.opened = False


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class VisionEngine:
    def __init__(self) -> None:
        self.model = None
        self.device = "cpu"
        self.half = False
        self.is_exported = False
        self.runtime_backend = "none"

    def _resolve_model_target(self, model_path: Path) -> Tuple[Path, bool, str]:
        """Select or export an optimized runtime artifact (OpenVINO IR or ONNX) on CPU."""
        if model_path.is_dir() or model_path.suffix.lower() == ".xml":
            return model_path, True, "openvino"
        if model_path.suffix.lower() == ".onnx":
            return model_path, True, "onnxruntime"

        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        fmt = OPTIMIZED_MODEL_FORMAT
        if fmt == "pt":
            return model_path, False, "pytorch"

        use_openvino = fmt == "openvino" or (fmt == "auto" and _has_module("openvino"))
        use_onnx = fmt == "onnx" or (fmt == "auto" and not use_openvino and _has_module("onnxruntime"))

        if use_openvino:
            ov_dir = model_path.with_name(f"{model_path.stem}_openvino_model")
            if ov_dir.is_dir() and any(ov_dir.glob("*.xml")):
                return ov_dir, True, "openvino"
            if AUTO_EXPORT_MODEL:
                try:
                    logger.info("[VISION] Exporting %s -> OpenVINO IR (imgsz=%d)...", model_path.name, YOLO_IMGSZ)
                    exported = Path(YOLO(str(model_path), task="detect").export(format="openvino", imgsz=YOLO_IMGSZ))
                    return exported, True, "openvino"
                except Exception as exc:
                    logger.warning("[VISION] OpenVINO export failed (%s); falling back.", exc)

        if use_onnx or (fmt == "auto" and _has_module("onnxruntime")):
            onnx_file = model_path.with_suffix(".onnx")
            if onnx_file.is_file():
                return onnx_file, True, "onnxruntime"
            if AUTO_EXPORT_MODEL and _has_module("onnx"):
                try:
                    logger.info("[VISION] Exporting %s -> ONNX (imgsz=%d)...", model_path.name, YOLO_IMGSZ)
                    exported = Path(
                        YOLO(str(model_path), task="detect").export(
                            format="onnx",
                            imgsz=YOLO_IMGSZ,
                            simplify=True,
                            dynamic=False,
                        )
                    )
                    return exported, True, "onnxruntime"
                except Exception as exc:
                    logger.warning("[VISION] ONNX export failed (%s); falling back to PyTorch.", exc)

        return model_path, False, "pytorch"

    def load(self) -> None:
        if YOLO is None:
            logger.warning("[VISION] ultralytics is not installed. Object detection disabled.")
            return
        try:
            import numpy as np_mod
            import torch

            requested_path = _resolve_project_path(YOLO_MODEL_PATH)
            has_cuda = torch.cuda.is_available()

            if has_cuda and OPTIMIZED_MODEL_FORMAT in {"auto", "pt"} and requested_path.suffix.lower() == ".pt":
                target_path, self.is_exported, self.runtime_backend = requested_path, False, "pytorch-fp16"
                self.device = "cuda:0"
                self.half = True
            else:
                target_path, self.is_exported, self.runtime_backend = self._resolve_model_target(requested_path)
                self.device = "cpu"
                self.half = False

            logger.info("[VISION] Loading detection model: %s (%s)", target_path, self.runtime_backend)
            self.model = YOLO(str(target_path), task="detect")
            warmup = np_mod.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np_mod.uint8)
            predict_kwargs: Dict[str, Any] = {
                "imgsz": YOLO_IMGSZ,
                "device": self.device,
                "verbose": False,
            }
            if not self.is_exported:
                predict_kwargs["half"] = self.half
            self.model.predict(warmup, **predict_kwargs)
            logger.info(
                "[VISION] Model ready (%s, device=%s, imgsz=%d, half=%s).",
                self.runtime_backend,
                self.device,
                YOLO_IMGSZ,
                self.half,
            )
        except Exception as exc:
            logger.error("[VISION] Failed to load YOLO model: %s", exc)
            self.model = None

    def infer(self, frame) -> List[Detection]:
        if self.model is None or frame is None:
            return []
        h, w = frame.shape[:2]
        predict_kwargs: Dict[str, Any] = {
            "conf": YOLO_CONFIDENCE,
            "imgsz": YOLO_IMGSZ,
            "device": self.device,
            "verbose": False,
        }
        if not self.is_exported:
            predict_kwargs["half"] = self.half
        results = self.model.predict(frame, **predict_kwargs)
        detections: List[Detection] = []
        poly = _scaled_roi_polygon(w, h)
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = result.names if hasattr(result, "names") else {}
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = xyxy
                height_ratio = max(0.0, (y2 - y1) / max(1.0, h))
                cx = ((x1 + x2) / 2.0) / max(1.0, w)
                in_center = FRONTAL_CONE_MIN <= cx <= FRONTAL_CONE_MAX
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                label = str(name).upper()
                in_roi = True
                if poly is not None:
                    obj_base_x = (x1 + x2) / 2.0
                    obj_base_y = float(y2)
                    in_roi = cv2.pointPolygonTest(poly, (obj_base_x, obj_base_y), False) >= 0
                in_center = in_center and in_roi
                if "OBSTACLE" in label:
                    if conf <= OBSTACLE_TRIGGER_CONF:
                        continue
                    kind = "OBSTACLE"
                elif "TRASH" in label:
                    if conf < CONF_TRASH:
                        continue
                    kind = "TRASH"
                else:
                    kind = "OBSTACLE" if height_ratio >= OBSTACLE_HEIGHT_RATIO else "TRASH"
                detections.append(
                    Detection(
                        kind=kind,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        conf=conf,
                        name=name,
                        cx_norm=cx,
                        height_ratio=height_ratio,
                        in_center=in_center,
                    )
                )
        return detections


# ==============================================================================
# 5. EVIDENCE LOCKER + SMTP REPORT
# ==============================================================================
class MissionEvidence:
    def __init__(self) -> None:
        self.root: Optional[Path] = None
        self.mission_id = ""
        self.pair_files: Dict[Coord, Dict[str, Path]] = {}
        self.dirty_zones: List[Dict[str, Any]] = []

    def start_mission(self, mission_id: str) -> None:
        self.mission_id = mission_id
        self.pair_files = {}
        self.dirty_zones = []
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.root = REPORTS_ROOT / f"{stamp}_{mission_id[:8]}"
        self.root.mkdir(parents=True, exist_ok=True)
        logger.info("[EVIDENCE] Mission locker: %s", self.root)

    def save_named(self, stage: str, frame, key: Coord) -> Optional[Path]:
        if self.root is None or frame is None or cv2 is None:
            return None
        x, y = key
        path = self.root / f"{stage}_{x}_{y}.jpg"
        try:
            cv2.imwrite(str(path), frame)
            bucket = self.pair_files.setdefault(key, {})
            bucket[stage] = path
            logger.info("[EVIDENCE] Saved %s -> %s", stage, path)
            return path
        except Exception as exc:
            logger.error("[EVIDENCE] Failed to write %s: %s", path, exc)
            return None

    def matched_pairs(self) -> List[Path]:
        files: List[Path] = []
        for _key, parts in self.pair_files.items():
            before = parts.get("before")
            after = parts.get("after")
            if before and after and before.exists() and after.exists():
                files.extend([before, after])
        return files

    def merge_before_after(self, before_path: Path, after_path: Path, key: Coord) -> Optional[Path]:
        if self.root is None or cv2 is None:
            return None
        img_before = cv2.imread(str(before_path))
        img_after = cv2.imread(str(after_path))
        if img_before is None or img_after is None:
            logger.warning("[EVIDENCE] Cannot merge — missing before/after at %s", key)
            return None
        h = min(img_before.shape[0], img_after.shape[0])
        def _fit(img):
            if img.shape[0] == h:
                return img
            scale = h / float(img.shape[0])
            w = max(1, int(img.shape[1] * scale))
            return cv2.resize(img, (w, h))
        try:
            merged = cv2.hconcat([_fit(img_before), _fit(img_after)])
            x, y = key
            out = self.root / f"merged_evidence_{x}_{y}.jpg"
            cv2.imwrite(str(out), merged)
            logger.info("[EVIDENCE] Merged comparison -> %s", out)
            return out
        except Exception as exc:
            logger.error("[EVIDENCE] hconcat merge failed: %s", exc)
            return None


def _point_in_polygon(x: float, y: float, polygon: List[Coord]) -> bool:
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            denom = (yj - yi) or 1e-12
            if x < (xj - xi) * (y - yi) / denom + xi:
                inside = not inside
        j = i
    return inside


def _dist_point_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def coverage_percent(polygon: List[Coord], path: List[Coord], width_m: float) -> float:
    """Percent of the mission polygon covered by a swept track of the given width."""
    if len(polygon) < 3:
        return 0.0
    if Polygon is not None and LineString is not None and Point is not None:
        try:
            region = Polygon(polygon)
            if not region.is_valid:
                region = region.buffer(0)
            if region.is_empty or region.area <= 0:
                return 0.0
            if len(path) >= 2:
                swept = LineString(path).buffer(width_m / 2.0, cap_style=1, join_style=1)
            elif len(path) == 1:
                swept = Point(path[0]).buffer(width_m / 2.0)
            else:
                return 0.0
            covered = region.intersection(swept).area
            return max(0.0, min(100.0, 100.0 * covered / region.area))
        except Exception:
            pass

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    cell = max(0.8, width_m / 4.0)
    half = width_m / 2.0
    inside = 0
    hit = 0
    y = min(ys)
    y_max = max(ys)
    x_min, x_max = min(xs), max(xs)
    while y <= y_max + 1e-6:
        x = x_min
        while x <= x_max + 1e-6:
            if _point_in_polygon(x, y, polygon):
                inside += 1
                covered = False
                if len(path) == 1:
                    covered = math.hypot(x - path[0][0], y - path[0][1]) <= half
                else:
                    for i in range(max(0, len(path) - 1)):
                        if _dist_point_to_segment(x, y, path[i][0], path[i][1], path[i + 1][0], path[i + 1][1]) <= half:
                            covered = True
                            break
                if covered:
                    hit += 1
            x += cell
        y += cell
    if inside == 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * hit / inside))


def mission_status(area_pct: float, aborted: bool) -> str:
    if aborted and area_pct <= 0.0:
        return "Aborted"
    if area_pct >= COVERAGE_COMPLETE_PCT:
        return "Completed"
    if area_pct > 0.0:
        return "Partial Pending"
    return "Aborted"


class MissionHistoryStore:
    """JSON log of finished and aborted missions. Writes mission_history.json."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._read()

    def append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            rows = self._read()
            rows = [row for row in rows if row.get("id") != record.get("id")]
            rows.append(record)
            self._write(rows)

    def delete(self, mission_id: str) -> None:
        with self._lock:
            rows = [row for row in self._read() if str(row.get("id")) != mission_id]
            self._write(rows)

    def _read(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def _write(self, rows: List[Dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _collect_mission_attachments(evidence: MissionEvidence) -> List[Path]:
    prefixes = ("merged_evidence_", "obstacle_", "sludge_")
    files: List[Path] = []
    seen = set()
    search_root = evidence.root if (evidence.root is not None and evidence.root.exists()) else None
    if search_root is None:
        return files
    for path in sorted(search_root.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.startswith(prefixes):
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        files.append(path)
    return files


def send_mission_report(
    evidence: MissionEvidence,
    state: RoverTelemetry,
    high_trash_zones: Dict[Coord, bool],
) -> bool:
    if not SMTP_SENDER or not SMTP_PASSWORD or not SMTP_HOST or not REPORT_RECIPIENT:
        logger.warning(
            "[SMTP] SMTP credentials are not configured. "
            "Skipping live email; files remain in %s",
            evidence.root,
        )
        return False

    files = _collect_mission_attachments(evidence)
    phase2 = "COMPLETE" if state.surveillance_complete else "INCOMPLETE"
    obstacle_lines = "\n".join(
        f"  - ({obs['x']:.2f}, {obs['y']:.2f})" for obs in state.learned_obstacles
    ) or "  (none)"
    sludge_lines = "\n".join(
        f"  - ({mark['x']:.2f}, {mark['y']:.2f})" for mark in state.sludge_marks
    ) or "  (none)"
    zone_lines = "\n".join(
        f"  - ({x:.1f}, {y:.1f}) verified={verified}"
        for (x, y), verified in high_trash_zones.items()
    ) or "  (none)"

    subject = f"Hydro-Nav Mission Report {evidence.mission_id[:8]} — docked"
    body = (
        f"Hydro-Nav Tactical OS mission report\n"
        f"Mission ID: {evidence.mission_id}\n"
        f"Total waypoints cleared: {state.waypoints_cleared} / {state.original_waypoint_count}\n"
        f"Phase 2 (SURVEILLANCE) completion: {phase2}\n"
        f"Dock: x={state.dock.get('x')} y={state.dock.get('y')}\n"
        f"Final pose: x={state.x:.2f} y={state.y:.2f} yaw={state.yaw:.1f}\n\n"
        f"Learned obstacles:\n{obstacle_lines}\n\n"
        f"SLUDGE_DETECTED coordinates:\n{sludge_lines}\n\n"
        f"High-trash zones:\n{zone_lines}\n\n"
        f"Attachments (merged_evidence_ / obstacle_ / sludge_): {len(files)} file(s)\n"
        f"Evidence root: {evidence.root}\n"
    )
    message = MIMEMultipart()
    message["From"] = SMTP_SENDER
    message["To"] = REPORT_RECIPIENT
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))
    for path in files:
        with path.open("rb") as handle:
            part = MIMEApplication(handle.read(), Name=path.name)
        part["Content-Disposition"] = f'attachment; filename="{path.name}"'
        message.attach(part)

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
            smtp.starttls()
            smtp.login(SMTP_USER or SMTP_SENDER, SMTP_PASSWORD)
            smtp.sendmail(SMTP_SENDER, [REPORT_RECIPIENT], message.as_string())
        logger.info("[SMTP] Mission report emailed to %s (%d attachments).", REPORT_RECIPIENT, len(files))
        return True
    except Exception as exc:
        logger.error("[SMTP] Failed to send mission report: %s", exc)
        return False


def send_sludge_alert(x: float, y: float, evidence: MissionEvidence, frame=None) -> bool:
    if not SMTP_SENDER or not SMTP_PASSWORD or not SMTP_HOST or not REPORT_RECIPIENT:
        logger.warning("[SMTP] Sludge alert skipped — SMTP not configured.")
        return False
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    subject = f"Hydro-Nav SLUDGE ALERT at ({x:.2f}, {y:.2f})"
    body = (
        f"SLUDGE_DETECTED\n"
        f"Time (UTC): {stamp}\n"
        f"Coordinates: x={x:.2f} y={y:.2f}\n"
        f"Mission locker: {evidence.root}\n"
    )
    message = MIMEMultipart()
    message["From"] = SMTP_SENDER
    message["To"] = REPORT_RECIPIENT
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))
    if evidence.root is not None and frame is not None and cv2 is not None:
        path = evidence.root / f"sludge_{x:.1f}_{y:.1f}.jpg"
        try:
            cv2.imwrite(str(path), frame)
            with path.open("rb") as handle:
                part = MIMEApplication(handle.read(), Name=path.name)
            part["Content-Disposition"] = f'attachment; filename="{path.name}"'
            message.attach(part)
        except Exception as exc:
            logger.error("[SMTP] Sludge snapshot attach failed: %s", exc)
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
            smtp.starttls()
            smtp.login(SMTP_USER or SMTP_SENDER, SMTP_PASSWORD)
            smtp.sendmail(SMTP_SENDER, [REPORT_RECIPIENT], message.as_string())
        logger.info("[SMTP] Sludge alert emailed to %s.", REPORT_RECIPIENT)
        return True
    except Exception as exc:
        logger.error("[SMTP] Sludge alert failed: %s", exc)
        return False


# ==============================================================================
# 6. WEBSOCKET SERVER HUB
# ==============================================================================
class CentralServerHub:
    def __init__(self) -> None:
        self.telemetry = RoverTelemetry()
        # Boat cruise speed (m/s). Map pose and UI SPEED both use this.
        # Per-drive distance = LINEAR_SPEED * STEP_DURATION_MS / 1000.
        self.LINEAR_SPEED = 2.5
        
        self.HEADING_TOLERANCE = ALIGN_TOLERANCE_DEG
        self.checkpoint_radius = 2.0
        self.STEP_DURATION_MS = STEP_DURATION_MS
        self.TURN_DURATION_MS = TURN_DURATION_MS
        self.REVERSE_DURATION_MS = REVERSE_DURATION_MS
        self._spawn_origin: Coord = (-99.1, 0.0)

        self.ui_events: asyncio.Queue = asyncio.Queue()
        self._esp_command_queue: asyncio.Queue = asyncio.Queue()
        self._esp_ws = None
        self.vision = VisionEngine()
        self.camera_url: Optional[str] = DEFAULT_CAMERA_URL
        self.camera = LatestFrameCamera("")
        self.telemetry.camera_url = DEFAULT_CAMERA_URL
        self._vision_armed = threading.Event()
        self.evidence = MissionEvidence()

        self._state_lock = threading.Lock()
        self.vision_safe_to_proceed = False
        self.confirmed_obstacles: List[Dict[str, Any]] = []
        self.confirm_buffer: List[float] = []
        self.confirm_frames = 0
        self._confirm_candidate: Optional[Detection] = None
        self._vision_obstacle_latched = False
        self._vision_false_positive_latched = False
        self._latched_obstacle_xy: Optional[Coord] = None
        self._vision_detour_active = False
        self.high_trash_zones: Dict[Coord, bool] = {}
        self.handshake_state = "READY"

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._vision_frame_ready = asyncio.Event()
        self._step_complete = asyncio.Event()
        self._force_req = threading.Event()
        self._force_done = threading.Event()
        self._force_obstacle = False
        self._proximity_hold: Optional[Coord] = None
        self._after_photo_hold: Optional[Coord] = None
        self._last_moving = False
        self._translating = False
        self._step_token = 0
        self._vision_thread: Optional[threading.Thread] = None
        self._yaw_seq = 0
        self._path_samples: List[Coord] = []
        self._history = MissionHistoryStore(HISTORY_PATH)
        self._preemptively_evaded_obstacles: set[Coord] = set()

    def start_vision_thread(self) -> None:
        if self._vision_thread and self._vision_thread.is_alive():
            return
        self._vision_thread = threading.Thread(
            target=self.vision_loop,
            name="vision-loop",
            daemon=True,
        )
        self._vision_thread.start()
        logger.info("[VISION] Daemon inference thread launched.")

    def _emit_ui(self, payload: Dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(self.ui_events.put_nowait, payload)

    def _queue_esp(self, payload: Dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(self._esp_command_queue.put_nowait, payload)

    async def _send_esp(self, payload: Dict[str, Any]) -> bool:
        text = json.dumps(payload)
        ws = self._esp_ws
        if ws is None or not self.telemetry.esp32_connected:
            logger.warning("[ESP TX] DROPPED (no hardware on :81): %s", text)
            return False
        try:
            await ws.send(text)
            logger.info("[ESP TX] %s", text)
            return True
        except Exception as exc:
            logger.error("[ESP TX] send failed (%s): %s", text, exc)
            await self._esp_command_queue.put(payload)
            return False

    # ----- mission events from the dashboard -----
    def _handle_abort(self) -> None:
        with self._state_lock:
            self.telemetry.abort_generation += 1
            self.telemetry.waypoints.clear()
            self.telemetry.primary_waypoints = []
            self.telemetry.target_idx = 0
            self.telemetry.mission_phase = "RETURNING_TO_DOCK"
            self.telemetry.mode = "RETURNING_TO_DOCK"
            self.telemetry.cmd = "STOP"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.nav_state = "RETURNING_TO_DOCK"
            self.telemetry.moving = False
            self.handshake_state = "READY"
            self.telemetry.handshake = "READY"
        self._finalize_mission_log(aborted=True)
        self._queue_esp({"cmd": "STOP"})
        try:
            self._step_complete.set()
        except Exception:
            pass
        logger.warning(
            "[ABORT] Plan dropped. Direct return to dock (%.1f, %.1f).",
            self.telemetry.dock["x"],
            self.telemetry.dock["y"],
        )

    def _handle_start(self, message: Dict[str, Any]) -> None:
        global vision_nav_state

        self._vision_frame_ready.clear()
        waypoints = message.get("waypoints", [])
        radius = message.get("checkpointRadius", message.get("checkpoint_radius"))
        with self._state_lock:
            self.telemetry.waypoints = [dict(wp) for wp in waypoints]
            for wp in self.telemetry.waypoints:
                wp.setdefault("kind", "ASTAR")
            self.telemetry.primary_waypoints = [dict(wp) for wp in self.telemetry.waypoints]
            self.telemetry.dock = message.get("dock", {"x": -99.1, "y": 0.0})
            polygon: List[Dict[str, float]] = []
            for point in message.get("polygon") or []:
                if not isinstance(point, dict):
                    continue
                try:
                    polygon.append({"x": float(point["x"]), "y": float(point["y"])})
                except (KeyError, TypeError, ValueError):
                    continue
            if len(polygon) < 3 and self.telemetry.waypoints:
                xs = [float(wp["x"]) for wp in self.telemetry.waypoints]
                ys = [float(wp["y"]) for wp in self.telemetry.waypoints]
                polygon = [
                    {"x": min(xs), "y": min(ys)},
                    {"x": max(xs), "y": min(ys)},
                    {"x": max(xs), "y": max(ys)},
                    {"x": min(xs), "y": max(ys)},
                ]
            self.telemetry.mission_polygon = polygon
            self.telemetry.area_covered_pct = 0.0
            self.telemetry.history_logged = False
            self.telemetry.target_idx = 0
            self.telemetry.mode = "ALIGNING"
            self.telemetry.mission_phase = "CLEANING"
            self.telemetry.x = float(self.telemetry.dock["x"])
            self.telemetry.y = float(self.telemetry.dock["y"])
            self._path_samples = [(self.telemetry.x, self.telemetry.y)]
            self._spawn_origin = (self.telemetry.x, self.telemetry.y)
            self.telemetry.nav_state = "ALIGNING"
            self.telemetry.clearance = "SAFE_TO_PROCEED"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.report_sent = False
            self.telemetry.learned_obstacles = []
            self.confirmed_obstacles = []
            self.confirm_buffer.clear()
            self.confirm_frames = 0
            self._confirm_candidate = None
            self._vision_obstacle_latched = False
            self._vision_false_positive_latched = False
            self._latched_obstacle_xy = None
            self._vision_detour_active = False
            self._preemptively_evaded_obstacles.clear()
            self.telemetry.sludge_marks = []
            self.telemetry.waypoints_cleared = 0
            self.telemetry.surveillance_complete = False
            self.telemetry.original_waypoint_count = len(self.telemetry.waypoints)
            self.telemetry.mission_id = uuid.uuid4().hex
            self.telemetry.stuck_turn_attempts = 0
            self.telemetry.last_heading_error = None
            self.vision_safe_to_proceed = False
            vision_nav_state = NAVIGATING
            self.high_trash_zones = {}
            self._proximity_hold = None
            self._after_photo_hold = None
            self.handshake_state = "READY"
            self.telemetry.handshake = "READY"
            if radius is not None:
                try:
                    self.checkpoint_radius = float(radius)
                except (TypeError, ValueError):
                    pass
        self.evidence.start_mission(self.telemetry.mission_id)
        self._begin_vision()
        logger.info("[MISSION] CLEANING sequence: %d waypoints. Video processing started.", len(self.telemetry.waypoints))

    def _handle_sludge(self, message: Dict[str, Any]) -> None:
        x = float(message.get("x", self.telemetry.x))
        y = float(message.get("y", self.telemetry.y))
        with self._state_lock:
            self.telemetry.sludge_marks.append({"x": x, "y": y})
        frame = self.telemetry.latest_frame
        self.evidence.save_named("sludge", frame, _quantize_key(x, y))
        logger.info("[SLUDGE] Operator mark at (%.2f, %.2f)", x, y)
        self._emit_ui({"event": "SLUDGE_ACK", "x": x, "y": y})
        threading.Thread(
            target=send_sludge_alert,
            args=(x, y, self.evidence, frame),
            name="sludge-smtp",
            daemon=True,
        ).start()

    def _handle_camera_url(self, message: Dict[str, Any]) -> None:
        url = str(message.get("url") or "").strip()
        if not url:
            logger.warning("[VISION] UPDATE_CAMERA ignored — empty url.")
            return
        self.camera_url = url
        self.telemetry.camera_url = url
        if self._vision_armed.is_set():
            self.camera.set_url(url)
            logger.info("[VISION] Camera URL updated via UPDATE_CAMERA -> %s", url)
        else:
            logger.info("[VISION] Camera URL stored (processing starts on START_MISSION) -> %s", url)

    def generate_surveillance_route(self, primary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Zigzag / interleaved coverage of the original waypoint bounding box."""
        if not primary:
            return []
        xs = [float(wp["x"]) for wp in primary]
        ys = [float(wp["y"]) for wp in primary]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if math.isclose(min_x, max_x) and math.isclose(min_y, max_y):
            return [{"x": min_x, "y": min_y, "kind": "SURVEILLANCE"}]

        width = max(max_x - min_x, 1.0)
        height = max(max_y - min_y, 1.0)
        spacing = max(2.0, min(width, height) / 6.0)
        route: List[Dict[str, Any]] = []
        y = min_y
        going_east = True
        while y <= max_y + 1e-6:
            if going_east:
                route.append({"x": round(min_x, 3), "y": round(y, 3), "kind": "SURVEILLANCE"})
                route.append({"x": round(max_x, 3), "y": round(y, 3), "kind": "SURVEILLANCE"})
            else:
                route.append({"x": round(max_x, 3), "y": round(y, 3), "kind": "SURVEILLANCE"})
                route.append({"x": round(min_x, 3), "y": round(y, 3), "kind": "SURVEILLANCE"})
            y += spacing
            going_east = not going_east
        if not route:
            mid = {"x": (min_x + max_x) / 2.0, "y": (min_y + max_y) / 2.0, "kind": "SURVEILLANCE"}
            route.append(mid)
        logger.info(
            "[MISSION] Surveillance zigzag generated: %d pts, bbox (%.1f,%.1f)-(%.1f,%.1f)",
            len(route),
            min_x,
            min_y,
            max_x,
            max_y,
        )
        return route

    def _transition_to_surveillance(self) -> None:
        primary = list(self.telemetry.primary_waypoints)
        route = self.generate_surveillance_route(primary)
        with self._state_lock:
            self.telemetry.waypoints = route
            self.telemetry.target_idx = 0
            self.telemetry.mission_phase = "SURVEILLANCE"
            self.telemetry.mode = "SURVEILLANCE"
            self.telemetry.cmd = "STOP"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.nav_state = "ALIGNING"
            self.telemetry.moving = False
        self._emit_ui(
            {
                "event": "SURVEILLANCE_ROUTE",
                "waypoints": route,
                "phase": "SURVEILLANCE",
            }
        )
        logger.info("[MISSION] CLEANING complete. Entering SURVEILLANCE (%d waypoints).", len(route))

    def _begin_return_to_dock(self, reason: str) -> None:
        with self._state_lock:
            self.telemetry.waypoints.clear()
            self.telemetry.target_idx = 0
            self.telemetry.mission_phase = "RETURNING_TO_DOCK"
            self.telemetry.mode = "RETURNING_TO_DOCK"
            self.telemetry.cmd = "STOP"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.nav_state = "ALIGNING"
            self.telemetry.moving = False
            if reason == "surveillance_complete":
                self.telemetry.surveillance_complete = True
        logger.info("[MISSION] %s — direct vector to dock.", reason)

    def _sample_track(self) -> None:
        x, y = float(self.telemetry.x), float(self.telemetry.y)
        if not self._path_samples or math.hypot(x - self._path_samples[-1][0], y - self._path_samples[-1][1]) >= 0.4:
            self._path_samples.append((x, y))
        polygon = [(float(p["x"]), float(p["y"])) for p in self.telemetry.mission_polygon]
        if len(polygon) < 3:
            return
        self.telemetry.area_covered_pct = coverage_percent(polygon, list(self._path_samples), SWEPT_WIDTH_M)

    def _evidence_relative_paths(self) -> List[str]:
        root = self.evidence.root
        if root is None or not root.exists():
            return []
        prefixes = ("merged_evidence_", "obstacle_", "before_", "after_", "sludge_")
        rels: List[str] = []
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if not path.name.startswith(prefixes):
                continue
            try:
                rels.append(str(path.relative_to(REPORTS_ROOT)).replace("\\", "/"))
            except ValueError:
                rels.append(path.name)
        return rels

    def _finalize_mission_log(self, aborted: bool) -> None:
        if self.telemetry.history_logged or not self.telemetry.mission_id:
            return
        self._sample_track()
        pct = float(self.telemetry.area_covered_pct)
        status = mission_status(pct, aborted)
        record = {
            "id": self.telemetry.mission_id,
            "mission_id": self.telemetry.mission_id,
            "status": status,
            "area_covered_pct": round(pct, 1),
            "polygon": [dict(point) for point in self.telemetry.mission_polygon],
            "evidence": self._evidence_relative_paths(),
            "aborted": bool(aborted),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        self.telemetry.history_logged = True
        self._history.append(record)
        self._emit_ui({"event": "MISSION_HISTORY", "missions": self._history.all()})
        logger.info("[HISTORY] %s saved as %s (%.1f%%).", record["id"][:8], status, pct)

    # ----- dashboard / hardware sockets -----
    async def dashboard_handler(self, websocket, path=None):
        client_ip = websocket.remote_address[0] if websocket.remote_address else "unknown"
        logger.info("[WEB_UI] Tactical Dashboard Connected from %s", client_ip)
        self.telemetry.ui_connected = True

        async def telemetry_stream():
            try:
                while True:
                    while not self.ui_events.empty():
                        event = await self.ui_events.get()
                        await websocket.send(json.dumps(event))
                    payload = self._build_telemetry_update()
                    await websocket.send(json.dumps(payload))
                    await asyncio.sleep(0.1)
            except websockets.exceptions.ConnectionClosed:
                pass

        stream_task = asyncio.create_task(telemetry_stream())
        try:
            await websocket.send(json.dumps({"event": "MISSION_HISTORY", "missions": self._history.all()}))
        except Exception:
            pass
        try:
            async for raw_message in websocket:
                try:
                    message = json.loads(raw_message)
                except json.JSONDecodeError:
                    logger.error("[WEB_UI] Malformed JSON from dashboard.")
                    continue
                event_type = message.get("event")
                if event_type == "START_MISSION":
                    self._handle_start(message)
                elif event_type in {"ABORT_MISSION", "RTL", "RETURN_TO_DOCK"}:
                    self._handle_abort()
                elif event_type == "SLUDGE_DETECTED":
                    self._handle_sludge(message)
                elif event_type == "UPDATE_CAMERA":
                    self._handle_camera_url(message)
                elif event_type == "DELETE_MISSION_LOG":
                    self._history.delete(str(message.get("id") or ""))
                    self._emit_ui({"event": "MISSION_HISTORY", "missions": self._history.all()})
        except websockets.exceptions.ConnectionClosed:
            logger.info("[WEB_UI] Dashboard Disconnected (%s)", client_ip)
        finally:
            self.telemetry.ui_connected = False
            stream_task.cancel()

    def _sync_hardware_mode(self) -> None:
        """LIVE only while the ESP32 reports a connected IMU. Does not touch the nav FSM mode."""
        live = bool(self.telemetry.imu_connected)
        self.telemetry.hardware_mode = "LIVE" if live else "SIMULATED"

    def _on_esp_step_complete(self) -> None:
        self.telemetry.moving = False
        self.handshake_state = "READY"
        self.telemetry.handshake = "READY"
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._step_complete.set)

    async def esp32_hardware_handler(self, websocket, path=None):
        client_ip = websocket.remote_address[0] if websocket.remote_address else "unknown"
        logger.info("[ESP32] Hardware Core Connected from %s", client_ip)
        self.telemetry.esp32_connected = True
        self._esp_ws = websocket

        async def command_stream():
            try:
                while True:
                    motor_payload = await self._esp_command_queue.get()
                    if self._esp_ws is not websocket:
                        continue
                    text = json.dumps(motor_payload)
                    await websocket.send(text)
                    logger.info("[ESP TX] %s", text)
            except websockets.exceptions.ConnectionClosed:
                pass
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("[ESP TX] command stream error: %s", exc)

        command_task = asyncio.create_task(command_stream())
        try:
            async for raw_message in websocket:
                try:
                    sensor_data = json.loads(raw_message)
                except json.JSONDecodeError:
                    logger.error("[ESP32] Received malformed JSON from hardware.")
                    continue
                payload = sensor_data
                nested = sensor_data.get("data")
                if isinstance(nested, dict):
                    payload = {**nested, **sensor_data}
                if "imu_connected" in payload:
                    self.telemetry.imu_connected = _as_bool(payload.get("imu_connected"))
                if "yaw" in payload:
                    # Pass-through only. Never integrate LEFT/RIGHT into yaw on the laptop.
                    self.telemetry.yaw = float(payload["yaw"])
                    self._yaw_seq += 1
                self._sync_hardware_mode()
                moving = payload.get("moving")
                if moving is not None:
                    self.telemetry.moving = bool(moving)
                    self._last_moving = self.telemetry.moving
                if payload.get("event") == "STEP_COMPLETE" or payload.get("cmd") == "STEP_COMPLETE":
                    self._on_esp_step_complete()
        except websockets.exceptions.ConnectionClosed:
            logger.error("[ESP32] Hardware Link Lost (%s). Idling motors.", client_ip)
            self.telemetry.cmd = "STOP"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.moving = False
        finally:
            if self._esp_ws is websocket:
                self._esp_ws = None
            self.telemetry.esp32_connected = False
            self.telemetry.imu_connected = False
            self._sync_hardware_mode()
            command_task.cancel()

    def _serialize_detections(self) -> List[Dict[str, Any]]:
        h = float(max(1.0, self.telemetry.frame_h))
        w = float(max(1.0, self.telemetry.frame_w))
        packed: List[Dict[str, Any]] = []
        for det in self.telemetry.latest_detections:
            packed.append(
                {
                    "label": det.kind,
                    "conf": round(float(det.conf), 3),
                    "box": [
                        round(det.y1 / h, 4),
                        round(det.x1 / w, 4),
                        round(det.y2 / h, 4),
                        round(det.x2 / w, 4),
                    ],
                }
            )
        return packed

    def _build_telemetry_update(self) -> Dict[str, Any]:
        with self._state_lock:
            self.telemetry.heartbeat_ms = int(time.time() * 1000)
            data = {
                "x": round(self.telemetry.x, 2),
                "y": round(self.telemetry.y, 2),
                "yaw": float(self.telemetry.yaw),
                "motor_cmd": self.telemetry.motor_cmd,
                "cmd": self.telemetry.motor_cmd,
                "nav_state": self.telemetry.nav_state,
                "clearance": self.telemetry.clearance,
                "heartbeat_ms": self.telemetry.heartbeat_ms,
                "target_idx": self.telemetry.target_idx,
                "total_waypoints": len(self.telemetry.waypoints),
                "detections": self._serialize_detections(),
                "mode": self.telemetry.nav_state,
                "phase": self.telemetry.mission_phase,
                "waypoints": [
                    {"x": wp["x"], "y": wp["y"], "kind": wp.get("kind", "ASTAR")}
                    for wp in self.telemetry.waypoints
                ],
                "confirmed_obstacles": [
                    dict(obstacle) for obstacle in self.confirmed_obstacles
                ],
                "trash_count": self.telemetry.trash_count,
                "obstacle_count": self.telemetry.obstacle_count,
                "vision_ready": self.telemetry.vision_ready,
                "vision_safe": self.vision_safe_to_proceed,
                "handshake": self.telemetry.handshake,
                "imu_connected": bool(self.telemetry.imu_connected),
                "hardware_mode": self.telemetry.hardware_mode,
                "speed": self.LINEAR_SPEED if self.telemetry.motor_cmd in {"FORWARD", "REVERSE"} else 0.0,
                "area_covered_pct": round(float(self.telemetry.area_covered_pct), 1),
                "vision_state": _STATE_NAMES.get(vision_nav_state, "NAVIGATING"),
                "confirm_frames": self.confirm_frames,
            }
        return {"event": "TELEMETRY_UPDATE", "data": data}

    def _obstacle_world_xy(self, det: Detection) -> Optional[Coord]:
        if det.cx_norm < FRONTAL_CONE_MIN or det.cx_norm > FRONTAL_CONE_MAX:
            return None
        raw = _bbox_distance_m(det.height_ratio)
        if raw < FOOTPRINT_IGNORE_M:
            return None
        if 0.35 <= det.cx_norm <= 0.65 and det.height_ratio >= 0.50 and raw < 1.2:
            return None
        distance = max(MIN_OBSTACLE_AHEAD_M, raw)
        rx, ry = self.telemetry.x, self.telemetry.y
        # Project straight ahead of the bow. A floor on distance keeps the mark off the hull.
        obs_x = rx + (distance * math.cos(math.radians(self.telemetry.yaw)))
        obs_y = ry + (distance * math.sin(math.radians(self.telemetry.yaw)))
        if math.hypot(obs_x - rx, obs_y - ry) < FOOTPRINT_IGNORE_M:
            return None
        spawn_x, spawn_y = self._spawn_origin
        if math.hypot(obs_x - spawn_x, obs_y - spawn_y) < SPAWN_IGNORE_M:
            return None
        return (obs_x, obs_y)

    def _query_frontal_detections(self) -> Tuple[List[Detection], List[Detection]]:
        with self._state_lock:
            detections = list(self.telemetry.latest_detections)
        frontal = [d for d in detections if d.in_center]
        obstacles = [d for d in frontal if d.kind == "OBSTACLE"]
        trash = [d for d in frontal if d.kind == "TRASH"]
        return obstacles, trash

    async def _inspect_and_gate(self) -> str:
        self.telemetry.nav_state = "INSPECTING"
        self.telemetry.cmd = "STOP"
        self.telemetry.motor_cmd = "STOP"
        self.telemetry.moving = False
        await self._send_esp({"cmd": "STOP"})
        await asyncio.sleep(0.5)  # Stop-and-Stare: let water and camera settle
        obstacles, trash = self._query_frontal_detections()
        if obstacles and not self._vision_detour_active:
            self.telemetry.clearance = "UNSAFE_OBSTACLE"
            self.telemetry.nav_state = "AVOIDING"
            return self.telemetry.clearance
        if trash:
            self.telemetry.clearance = "TRASH_DETECTED"
            self._record_dirty_before(self.telemetry.latest_frame)
            logger.info("[VISION VERDICT] ⚠️ CAUTION: TRASH DETECTED ahead -> PREPARING COLLECTION STEP")
            return self.telemetry.clearance
        self.telemetry.clearance = "SAFE_TO_PROCEED"
        logger.info("[VISION VERDICT] ✅ CLEAR: PATH SAFE -> DISPATCHING STEP COMMAND")
        return self.telemetry.clearance

    def _current_target(self) -> Optional[Dict[str, float]]:
        phase = self.telemetry.mission_phase
        if phase == "RETURNING_TO_DOCK":
            bypass = self._rtd_active_bypass()
            if bypass is not None:
                return {"x": float(bypass["x"]), "y": float(bypass["y"])}
            return {"x": float(self.telemetry.dock["x"]), "y": float(self.telemetry.dock["y"])}
        if self.telemetry.target_idx < len(self.telemetry.waypoints):
            wp = self.telemetry.waypoints[self.telemetry.target_idx]
            return {"x": float(wp["x"]), "y": float(wp["y"])}
        return None

    def _rtd_active_bypass(self) -> Optional[Dict[str, Any]]:
        if self.telemetry.mission_phase != "RETURNING_TO_DOCK":
            return None
        if self.telemetry.target_idx >= len(self.telemetry.waypoints):
            return None
        wp = self.telemetry.waypoints[self.telemetry.target_idx]
        if wp.get("kind") == "BYPASS":
            return wp
        return None

    def _advance_rtd_bypass(self) -> None:
        current = self.telemetry.waypoints[self.telemetry.target_idx]
        self.telemetry.target_idx += 1
        if current.get("role") == "EXIT":
            self._vision_detour_active = False
        self.telemetry.nav_state = "RETURNING_TO_DOCK"
        self.telemetry.mode = "RETURNING_TO_DOCK"
        logger.info("[NAV] Return-to-dock bypass cleared — resuming dock vector.")

    def _advance_checkpoint(self) -> None:
        current = self.telemetry.waypoints[self.telemetry.target_idx]
        self.telemetry.waypoints_cleared += 1
        self.telemetry.target_idx += 1
        if current.get("role") == "EXIT":
            self._vision_detour_active = False
        self.telemetry.cmd = "STOP"
        self.telemetry.moving = False
        phase = self.telemetry.mission_phase
        if phase == "CLEANING" and self.telemetry.target_idx >= len(self.telemetry.waypoints):
            self._transition_to_surveillance()
            return
        if phase == "SURVEILLANCE" and self.telemetry.target_idx >= len(self.telemetry.waypoints):
            self._begin_return_to_dock("surveillance_complete")
            return
        if phase != "RETURNING_TO_DOCK":
            self.telemetry.nav_state = "ALIGNING"
            self.telemetry.mode = "ALIGNING" if phase == "CLEANING" else "SURVEILLANCE"

    def request_forced_frame_check(self, timeout: float = 1.8) -> bool:
        self._force_obstacle = False
        self._force_done.clear()
        self._force_req.set()
        finished = self._force_done.wait(timeout)
        if not finished:
            logger.warning("[VISION] Forced frame check timed out — treating obstacle as present.")
            return True
        return bool(self._force_obstacle)

    def _inject_bypass(self, obs_x: float, obs_y: float) -> None:
        arc = inject_semicircle_bypass(
            self.telemetry.x,
            self.telemetry.y,
            self.telemetry.yaw,
            [],
        )
        with self._state_lock:
            handled_obstacles = {(round(obs_x, 2), round(obs_y, 2))}
            handled_obstacles.update(
                (round(float(existing["x"]), 2), round(float(existing["y"]), 2))
                for existing in self.telemetry.learned_obstacles
                if math.hypot(float(existing["x"]) - obs_x, float(existing["y"]) - obs_y) < 2.0
            )
            for existing in self.telemetry.waypoints[self.telemetry.target_idx :]:
                if existing.get("kind") != "BYPASS" or existing.get("role") != "APEX":
                    continue
                if math.hypot(float(existing["x"]) - arc[1]["x"], float(existing["y"]) - arc[1]["y"]) < 2.0:
                    self._vision_detour_active = True
                    self._preemptively_evaded_obstacles.update(handled_obstacles)
                    return
            idx = min(self.telemetry.target_idx, len(self.telemetry.waypoints))
            for offset, point in enumerate(arc):
                self.telemetry.waypoints.insert(idx + offset, point)
            self._vision_detour_active = True
            self.telemetry.mode = "AVOIDING"
            self.telemetry.nav_state = "AVOIDING"
            self.telemetry.last_obstacle_inject = time.monotonic()
            self._preemptively_evaded_obstacles.update(handled_obstacles)
        logger.info(
            "[INJECT] Local-map semicircle entry (%.2f, %.2f) apex (%.2f, %.2f) exit (%.2f, %.2f) index %d",
            arc[0]["x"],
            arc[0]["y"],
            arc[1]["x"],
            arc[1]["y"],
            arc[2]["x"],
            arc[2]["y"],
            idx,
        )

    def _on_vision_obstacle_confirmed(self, det: Detection) -> bool:
        mapped = self._obstacle_world_xy(det)
        if mapped is None:
            self.telemetry.clearance = "UNSAFE_OBSTACLE"
            logger.error("[VISION] Confirmed obstacle could not be projected into local map; navigation remains blocked.")
            return False

        obs_x, obs_y = mapped
        self._remember_obstacle(obs_x, obs_y)
        self.evidence.save_named("obstacle", self.telemetry.latest_frame, _quantize_key(obs_x, obs_y))
        self._inject_bypass(obs_x, obs_y)
        self._latched_obstacle_xy = (obs_x, obs_y)
        return True

    def _nearest_learned_obstacle(self) -> Optional[Dict[str, float]]:
        best = None
        best_d = OBSTACLE_PROXIMITY_M
        for obs in self.telemetry.learned_obstacles:
            d = math.hypot(self.telemetry.x - obs["x"], self.telemetry.y - obs["y"])
            key = (round(float(obs["x"]), 2), round(float(obs["y"]), 2))
            if d >= OBSTACLE_PROXIMITY_M:
                self._preemptively_evaded_obstacles.discard(key)
                continue
            if key in self._preemptively_evaded_obstacles:
                continue
            if d < best_d:
                best_d = d
                best = obs
        return best

    def _apply_simulated_step(self, cmd: str, duration_ms: int) -> None:
        dt = duration_ms / 1000.0
        if cmd == "FORWARD":
            rad = math.radians(self.telemetry.yaw)
            self.telemetry.x += math.cos(rad) * self.LINEAR_SPEED * dt
            self.telemetry.y += math.sin(rad) * self.LINEAR_SPEED * dt
        elif cmd == "REVERSE":
            rad = math.radians(self.telemetry.yaw)
            self.telemetry.x -= math.cos(rad) * self.LINEAR_SPEED * dt
            self.telemetry.y -= math.sin(rad) * self.LINEAR_SPEED * dt
        # Yaw is never written here. telemetry.yaw equals the raw ESP32 IMU sample only.
        self._sample_track()

    async def _await_fresh_yaw(self, seq_before: int, timeout: float) -> None:
        """Block until a newer IMU yaw sample arrives, or the wait times out."""
        deadline = time.monotonic() + timeout
        while self._yaw_seq <= seq_before and time.monotonic() < deadline:
            await asyncio.sleep(0.02)

    async def _dispatch_micro_step(self, cmd: str, duration_ms: int) -> None:
        payload = {"cmd": cmd, "duration_ms": int(duration_ms)}
        self._last_binary_cmd = None
        self.telemetry.cmd = cmd
        self.telemetry.motor_cmd = cmd
        self._translating = cmd in {"FORWARD", "REVERSE"}
        self._step_token += 1
        token = self._step_token
        self.handshake_state = "WAITING_FOR_ESP"
        self.telemetry.handshake = "WAITING_FOR_ESP"
        self._step_complete.clear()
        if cmd == "FORWARD":
            self.telemetry.nav_state = "STEPPING"
            self.telemetry.mode = (
                "RETURNING_TO_DOCK"
                if self.telemetry.mission_phase == "RETURNING_TO_DOCK"
                else ("SURVEILLANCE" if self.telemetry.mission_phase == "SURVEILLANCE" else "STEPPING")
            )
        elif cmd == "REVERSE":
            self.telemetry.nav_state = "REVERSING"
            self.telemetry.mode = "AVOIDING"
        elif cmd in {"LEFT", "RIGHT"}:
            self.telemetry.nav_state = "ALIGNING"
            if self.telemetry.mission_phase == "RETURNING_TO_DOCK":
                self.telemetry.mode = "RETURNING_TO_DOCK"
            elif self.telemetry.mode not in {"AVOIDING", "SURVEILLANCE"}:
                self.telemetry.mode = "ALIGNING"

        pulse_s = max(0.05, duration_ms / 1000.0)
        yaw_before = self._yaw_seq
        sent = await self._send_esp(payload)
        if sent:
            try:
                await asyncio.wait_for(self._step_complete.wait(), timeout=pulse_s + 0.35)
            except asyncio.TimeoutError:
                logger.warning("[ESP TX] STEP_COMPLETE timeout after %s %d ms", cmd, duration_ms)
            if self.telemetry.imu_connected and cmd in {"LEFT", "RIGHT"}:
                await self._await_fresh_yaw(yaw_before, timeout=0.45)
            if token != self._step_token:
                return
            await self._send_esp({"cmd": "STOP"})
            await asyncio.sleep(0.08)
            if cmd in {"FORWARD", "REVERSE"}:
                self._apply_simulated_step(cmd, duration_ms)
        else:
            logger.warning("[NAV] %s not sent to ESP32 — hardware link is down.", cmd)
            self.telemetry.moving = cmd in {"FORWARD", "REVERSE", "LEFT", "RIGHT"}
            await asyncio.sleep(pulse_s)
            self._apply_simulated_step(cmd, duration_ms)
            self._on_esp_step_complete()

        if token != self._step_token:
            return
        self.telemetry.cmd = "STOP"
        self.telemetry.motor_cmd = "STOP"
        self.telemetry.moving = False
        self.handshake_state = "READY"
        self.telemetry.handshake = "READY"

    async def kinematics_loop(self) -> None:
        self._loop = asyncio.get_running_loop()
        while True:
            try:
                await self._run_nav_tick()
            except Exception as exc:
                logger.error("[NAV] Kinematics tick failed: %s", exc)
            await asyncio.sleep(0.03)

    async def _maybe_send_dock_report(self, distance: float) -> None:
        if self.telemetry.report_sent:
            return
        if self.telemetry.mission_phase != "RETURNING_TO_DOCK":
            return
        if distance >= self.checkpoint_radius:
            return
        if not self.telemetry.mission_id:
            return
        self.telemetry.report_sent = True
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(
            None,
            send_mission_report,
            self.evidence,
            self.telemetry,
            dict(self.high_trash_zones),
        )
        if ok:
            self._emit_ui({"event": "MISSION_REPORT_SENT", "to": REPORT_RECIPIENT})

    def _send_binary_motor(self, cmd: str, force: bool = False) -> None:
        """IN1-IN4 direction only. Speed, PWM, and duration are not accepted."""
        if cmd not in BINARY_MOTOR_CMDS:
            logger.error("[MOTOR] Rejected non-binary command: %s", cmd)
            return
        if not force and cmd == getattr(self, "_last_binary_cmd", None):
            return
        self._last_binary_cmd = cmd
        self.telemetry.cmd = cmd
        self.telemetry.motor_cmd = cmd
        if cmd == "STOP":
            self._step_token += 1
            self._translating = False
            self.telemetry.moving = False
            self.handshake_state = "READY"
            self.telemetry.handshake = "READY"
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._step_complete.set)
        self._queue_esp({"cmd": cmd})

    async def _run_nav_tick(self) -> None:
        if self._vision_armed.is_set():
            try:
                await asyncio.wait_for(
                    self._vision_frame_ready.wait(),
                    timeout=max(0.2, VISION_INTERVAL_S * 3),
                )
            except asyncio.TimeoutError:
                self.vision_safe_to_proceed = False
                if self.telemetry.motor_cmd != "STOP":
                    self._send_binary_motor("STOP", force=True)
                return
            self._vision_frame_ready.clear()
            if vision_nav_state != NAVIGATING or not self.vision_safe_to_proceed:
                if self.telemetry.motor_cmd != "STOP":
                    self._send_binary_motor("STOP", force=True)
                return
        if self.handshake_state == "WAITING_FOR_ESP":
            return

        nearby = self._nearest_learned_obstacle()
        if nearby is not None and not self._vision_detour_active:
            self._send_binary_motor("STOP", force=True)
            self._inject_bypass(nearby["x"], nearby["y"])
            return

        phase = self.telemetry.mission_phase
        mode = self.telemetry.mode
        if mode == "IDLE" and phase not in {"RETURNING_TO_DOCK"}:
            if self.telemetry.motor_cmd != "STOP":
                self.telemetry.cmd = "STOP"
                self.telemetry.motor_cmd = "STOP"
                self.telemetry.nav_state = "IDLE"
                self._queue_esp({"cmd": "STOP"})
            return

        if phase == "CLEANING" and self.telemetry.target_idx >= len(self.telemetry.waypoints) and self.telemetry.waypoints:
            self._transition_to_surveillance()
            return
        if (
            phase == "CLEANING"
            and self.telemetry.mode not in {"IDLE"}
            and not self.telemetry.waypoints
            and self.telemetry.primary_waypoints
        ):
            self._transition_to_surveillance()
            return

        target = self._current_target()
        if target is None:
            if phase == "CLEANING" and self.telemetry.primary_waypoints:
                self._transition_to_surveillance()
                return
            if phase == "SURVEILLANCE":
                self._begin_return_to_dock("surveillance_complete")
                return
            self.telemetry.cmd = "STOP"
            self.telemetry.motor_cmd = "STOP"
            self.telemetry.moving = False
            return

        dx = target["x"] - self.telemetry.x
        dy = target["y"] - self.telemetry.y
        distance = math.hypot(dx, dy)

        if phase == "RETURNING_TO_DOCK":
            if self._rtd_active_bypass() is not None:
                if distance < self.checkpoint_radius:
                    self._advance_rtd_bypass()
                    return
            else:
                await self._maybe_send_dock_report(distance)
                if distance < self.checkpoint_radius:
                    logger.info("[DOCKING] Rover berthed at Dock-01.")
                    self._emit_ui(
                        {
                            "event": "DOCKED",
                            "x": float(self.telemetry.dock["x"]),
                            "y": float(self.telemetry.dock["y"]),
                        }
                    )
                    self.telemetry.mode = "IDLE"
                    self.telemetry.nav_state = "IDLE"
                    self.telemetry.cmd = "STOP"
                    self.telemetry.motor_cmd = "STOP"
                    self.telemetry.moving = False
                    self.telemetry.x = float(self.telemetry.dock["x"])
                    self.telemetry.y = float(self.telemetry.dock["y"])
                    self.telemetry.waypoints.clear()
                    self.telemetry.target_idx = 0
                    self.telemetry.mission_phase = "IDLE"
                    self._sample_track()
                    self._finalize_mission_log(aborted=False)
                    self._queue_esp({"cmd": "STOP"})
                    self._halt_vision()
                    return

        if distance < self.checkpoint_radius and phase != "RETURNING_TO_DOCK":
            self._advance_checkpoint()
            return

        if phase == "SURVEILLANCE":
            hold_key = self._after_zone_in_range()
            if hold_key is not None:
                await self._capture_after_photo(hold_key)
                return

        # RETURNING_TO_DOCK uses the dock coordinate in the same bow-first loop as waypoints.
        # A bypass waypoint on the way home is still an alignment target; it does not skip the check.
        if phase == "RETURNING_TO_DOCK" and self._rtd_active_bypass() is None:
            align_x = float(self.telemetry.dock.get("x", -99.1))
            align_y = float(self.telemetry.dock.get("y", 0.0))
        else:
            align_x = float(target["x"])
            align_y = float(target["y"])

        if not await self._bow_first_align(align_x, align_y):
            return

        if self._vision_detour_active:
            clearance = "SAFE_TO_PROCEED"
        else:
            clearance = await self._inspect_and_gate()
            await self._maybe_resolve_dirty_zones(roi_trash_clear=(clearance != "TRASH_DETECTED"))
            if clearance == "UNSAFE_OBSTACLE":
                return

        if self._vision_armed.is_set() and (
            vision_nav_state != NAVIGATING or not self.vision_safe_to_proceed
        ):
            return

        logger.info("[DECISION] PATH CLEAR & PHYSICALLY ALIGNED -> Advancing")
        await self._dispatch_micro_step("FORWARD", self.STEP_DURATION_MS)

        target = self._current_target()
        if target is None:
            return
        dx = target["x"] - self.telemetry.x
        dy = target["y"] - self.telemetry.y
        if math.hypot(dx, dy) < self.checkpoint_radius:
            if self.telemetry.mission_phase == "RETURNING_TO_DOCK":
                if self._rtd_active_bypass() is not None:
                    self._advance_rtd_bypass()
                return
            self._advance_checkpoint()

    def _bearing_to(self, target_x: float, target_y: float) -> float:
        """IMU-frame bearing. 0° is +X, matching math.atan2(dy, dx)."""
        return math.degrees(math.atan2(target_y - self.telemetry.y, target_x - self.telemetry.x))

    async def _bow_first_align(self, target_x: float, target_y: float) -> bool:
        """Turn until the bow faces the target. FORWARD is allowed only inside tolerance.

        There is no reverse-to-target shortcut: a target behind the boat is a full pivot,
        including a 180° turn. The closed-loop IMU watchdog is unchanged.
        """
        for _ in range(12):
            if self._vision_armed.is_set() and (
                vision_nav_state != NAVIGATING or not self.vision_safe_to_proceed
            ):
                return False
            target_yaw = self._bearing_to(target_x, target_y)
            heading_error = _heading_delta(target_yaw, self.telemetry.yaw)
            if abs(heading_error) <= ALIGN_TOLERANCE_DEG:
                self.telemetry.stuck_turn_attempts = 0
                self.telemetry.last_heading_error = None
                return True

            if self.telemetry.last_heading_error is not None:
                progress = abs(self.telemetry.last_heading_error) - abs(heading_error)
                if progress < STUCK_TURN_PROGRESS_DEG:
                    self.telemetry.stuck_turn_attempts += 1
                else:
                    self.telemetry.stuck_turn_attempts = 0
            self.telemetry.last_heading_error = heading_error
            if self.telemetry.stuck_turn_attempts >= STUCK_TURN_ATTEMPTS:
                logger.warning("[WATCHDOG] ROVER STUCK DURING TURN! Initiating unblock maneuver.")
                await self._dispatch_micro_step("REVERSE", 1000)
                await asyncio.sleep(0.5)
                self.telemetry.stuck_turn_attempts = 0
                self.telemetry.last_heading_error = None
                return False

            cmd = "RIGHT" if heading_error > 0 else "LEFT"
            prior_error = heading_error
            self.telemetry.nav_state = "ALIGNING"
            logger.info(
                "[DECISION] REALIGNING -> %s (Remaining Error: %.1f deg)",
                cmd,
                heading_error,
            )
            await self._dispatch_micro_step(cmd, ALIGN_TURN_BURST_MS)

            target_yaw = self._bearing_to(target_x, target_y)
            heading_error = _heading_delta(target_yaw, self.telemetry.yaw)
            if abs(heading_error) <= ALIGN_TOLERANCE_DEG:
                self.telemetry.stuck_turn_attempts = 0
                self.telemetry.last_heading_error = None
                return True

            overshot = prior_error * heading_error < 0 and abs(heading_error) > ALIGN_TOLERANCE_DEG
            if overshot:
                corrective = "LEFT" if cmd == "RIGHT" else "RIGHT"
                logger.info(
                    "[DECISION] OVERSHOOT -> %s corrective burst (error %.1f deg)",
                    corrective,
                    heading_error,
                )
                await self._dispatch_micro_step(corrective, ALIGN_CORRECT_BURST_MS)
                target_yaw = self._bearing_to(target_x, target_y)
                heading_error = _heading_delta(target_yaw, self.telemetry.yaw)
                self.telemetry.last_heading_error = heading_error
                if abs(heading_error) <= ALIGN_TOLERANCE_DEG:
                    self.telemetry.stuck_turn_attempts = 0
                    self.telemetry.last_heading_error = None
                    return True
            # Undershoot: another measured burst on the next pass of this loop.

        return False

    def _after_zone_in_range(self) -> Optional[Coord]:
        for key, verified in self.high_trash_zones.items():
            if verified:
                continue
            if math.hypot(self.telemetry.x - key[0], self.telemetry.y - key[1]) < AFTER_PHOTO_RADIUS_M:
                return key
        return None

    async def _capture_after_photo(self, key: Coord) -> None:
        if self._after_photo_hold == key or self.high_trash_zones.get(key):
            return
        obstacles, trash = self._query_frontal_detections()
        if trash:
            return
        zone = None
        for candidate in self.evidence.dirty_zones:
            if candidate.get("resolved"):
                continue
            if math.hypot(candidate["x"] - key[0], candidate["y"] - key[1]) < DIRTY_ZONE_RADIUS_M:
                zone = candidate
                break
        if zone is None:
            zone = {"x": key[0], "y": key[1], "img_path": "", "resolved": False}
            self.evidence.dirty_zones.append(zone)
        self._after_photo_hold = key
        await self._capture_after_and_merge(zone)
        self.high_trash_zones[key] = True
        self._after_photo_hold = key

    def _record_dirty_before(self, frame) -> None:
        x = float(self.telemetry.x)
        y = float(self.telemetry.y)
        for zone in self.evidence.dirty_zones:
            if math.hypot(x - float(zone["x"]), y - float(zone["y"])) < DIRTY_ZONE_RADIUS_M:
                return
        key = _quantize_key(x, y)
        path = self.evidence.save_named("before", frame, key)
        self.evidence.dirty_zones.append(
            {
                "x": x,
                "y": y,
                "img_path": str(path) if path else "",
                "resolved": False,
            }
        )
        self.high_trash_zones.setdefault(key, False)
        logger.info("[EVIDENCE] Dirty-zone BEFORE captured at (%.2f, %.2f).", x, y)

    async def _maybe_resolve_dirty_zones(self, roi_trash_clear: bool) -> None:
        if not roi_trash_clear:
            return
        x = float(self.telemetry.x)
        y = float(self.telemetry.y)
        for zone in self.evidence.dirty_zones:
            if zone.get("resolved"):
                continue
            if math.hypot(x - float(zone["x"]), y - float(zone["y"])) >= DIRTY_ZONE_RADIUS_M:
                continue
            await self._capture_after_and_merge(zone)
            return

    async def _capture_after_and_merge(self, zone: Dict[str, Any]) -> None:
        if zone.get("resolved"):
            return
        logger.info("[EVIDENCE] AFTER snapshot at unresolved dirty zone (%.2f, %.2f).", zone["x"], zone["y"])
        self.telemetry.cmd = "STOP"
        self.telemetry.motor_cmd = "STOP"
        self.telemetry.moving = False
        self._queue_esp({"cmd": "STOP"})
        await asyncio.sleep(0.35)
        frame = self.telemetry.latest_frame
        key = _quantize_key(float(zone["x"]), float(zone["y"]))
        after_path = self.evidence.save_named("after", frame, key)
        before_path = Path(zone["img_path"]) if zone.get("img_path") else None
        if before_path is None or not before_path.exists():
            parts = self.evidence.pair_files.get(key, {})
            before_path = parts.get("before")
        if after_path is not None and before_path is not None and before_path.exists():
            self.evidence.merge_before_after(before_path, after_path, key)
        zone["resolved"] = True
        self.high_trash_zones[key] = True

    def _remember_obstacle(self, obs_x: float, obs_y: float) -> None:
        if math.hypot(obs_x - self.telemetry.x, obs_y - self.telemetry.y) < FOOTPRINT_IGNORE_M:
            return
        spawn_x, spawn_y = self._spawn_origin
        if math.hypot(obs_x - spawn_x, obs_y - spawn_y) < SPAWN_IGNORE_M:
            return
        with self._state_lock:
            for existing in self.telemetry.learned_obstacles:
                if math.hypot(existing["x"] - obs_x, existing["y"] - obs_y) < 2.0:
                    return
            entry = {"x": round(obs_x, 2), "y": round(obs_y, 2)}
            self.telemetry.learned_obstacles.append(entry)
            self.confirmed_obstacles.append({**entry, "type": "obstacle"})
        self._emit_ui({"event": "OBSTACLE_MAPPED", "x": entry["x"], "y": entry["y"]})
        logger.info("[MAP] Obstacle mapped at (%.2f, %.2f)", obs_x, obs_y)

    def _maybe_save_before_photo(self, frame, trash_count: int) -> None:
        if trash_count <= 0:
            return
        if self.telemetry.mission_phase not in {"CLEANING", "SURVEILLANCE", "RETURNING_TO_DOCK"}:
            return
        self._record_dirty_before(frame)

    def _begin_vision(self) -> None:
        url = (self.camera_url or DEFAULT_CAMERA_URL or "").strip()
        if url:
            self.camera_url = url
            self.telemetry.camera_url = url
            self.camera.set_url(url)
        self.camera.start()
        self._vision_armed.set()
        logger.info("[VISION] Armed — grabbing frames from %s", url or "(none)")

    def _halt_vision(self) -> None:
        self._vision_armed.clear()
        self.camera.stop()
        with self._state_lock:
            self.telemetry.latest_detections = []
            self.telemetry.latest_frame = None
            self.telemetry.obstacle_count = 0
            self.telemetry.trash_count = 0
        logger.info("[VISION] Disarmed — video processing stopped until the next START_MISSION.")

    def _process_vision_frame(self, forced: bool) -> None:
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.vision_safe_to_proceed = False
            if self.telemetry.motor_cmd != "STOP":
                self._send_binary_motor("STOP", force=True)
            if forced:
                self._force_obstacle = False
                self._force_req.clear()
                self._force_done.set()
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._vision_frame_ready.set)
            return

        masked, ui_frame, _ = apply_roi_and_draw(frame)
        detections = self.vision.infer(masked if masked is not None else frame)
        advance_vision_navigation(detections, ui_frame, self, self._send_binary_motor)
        frame = ui_frame if ui_frame is not None else frame
        obstacles = [d for d in detections if d.kind == "OBSTACLE"]
        trash = [d for d in detections if d.kind == "TRASH"]
        blocking = [d for d in obstacles if d.in_center]
        fh, fw = frame.shape[:2]

        with self._state_lock:
            self.telemetry.latest_detections = detections
            self.telemetry.latest_frame = frame
            self.telemetry.frame_h = float(fh)
            self.telemetry.frame_w = float(fw)
            self.telemetry.obstacle_count = len(obstacles)
            self.telemetry.trash_count = len(trash)
            self.vision_safe_to_proceed = (
                self.telemetry.vision_ready
                and vision_nav_state == NAVIGATING
                and (
                    len(blocking) == 0
                    or self._vision_detour_active
                    or self._vision_false_positive_latched
                )
            )

        if forced:
            self._force_obstacle = len(blocking) > 0
            self._force_req.clear()
            self._force_done.set()

        gen = self.telemetry.abort_generation
        if gen == self.telemetry.abort_generation:
            roi_trash = [d for d in trash if d.in_center]
            self._maybe_save_before_photo(frame, len(roi_trash))
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._vision_frame_ready.set)

    def vision_loop(self) -> None:
        self.vision.load()
        self.telemetry.vision_ready = self.vision.model is not None
        while True:
            forced = self._force_req.is_set()
            if not self._vision_armed.is_set():
                if forced:
                    self._force_obstacle = False
                    self._force_req.clear()
                    self._force_done.set()
                time.sleep(0.25)
                continue
            self._process_vision_frame(forced)
            time.sleep(0.02 if forced else VISION_INTERVAL_S)


# ==============================================================================
# 7. APPLICATION BOOTSTRAP
# ==============================================================================
async def main() -> None:
    hub = CentralServerHub()
    logger.info("=======================================================")
    logger.info("  HYDRO-NAV TACTICAL OS - CENTRAL MASTER NODE ONLINE   ")
    logger.info("=======================================================")
    logger.info(" -> Dashboard UI Server initializing on Port %d...", UI_WS_PORT)
    logger.info(" -> Hardware Comm Server initializing on Port %d...", HW_WS_PORT)
    logger.info(" -> Vision: idle until UI START_MISSION (default URL %s)", DEFAULT_CAMERA_URL)
    logger.info(
        " -> Mission reports: %s  SMTP -> %s",
        REPORTS_ROOT,
        REPORT_RECIPIENT or "(disabled - configure .env to enable)",
    )
    logger.info(
        " -> LINEAR_SPEED=%.2f m/s  step=%d ms  turn=%d ms  align=%.1f deg",
        hub.LINEAR_SPEED,
        hub.STEP_DURATION_MS,
        hub.TURN_DURATION_MS,
        hub.HEADING_TOLERANCE,
    )

    hub._loop = asyncio.get_running_loop()
    hub.start_vision_thread()

    ui_server = None
    hw_server = None
    try:
        ui_server = await websockets.serve(hub.dashboard_handler, "0.0.0.0", UI_WS_PORT)
        hw_server = await websockets.serve(hub.esp32_hardware_handler, "0.0.0.0", HW_WS_PORT)
        logger.info(" All subsystems operational. Awaiting incoming connections.")
        await asyncio.gather(
            hub.kinematics_loop(),
            asyncio.Future(),
        )
    except OSError as e:
        logger.critical("Failed to bind to ports. Are they already in use? Error: %s", e)
    finally:
        logger.info("Shutting down servers...")
        hub.camera.stop()
        if ui_server is not None:
            ui_server.close()
            await ui_server.wait_closed()
        if hw_server is not None:
            hw_server.close()
            await hw_server.wait_closed()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n")
        logger.info("Master Node shutdown initiated by operator (Ctrl+C).")
        sys.exit(0)
