# Hydro-Nav Tactical OS

Autonomous surface-water cleaning rover platform combining a **YOLOv8 vision & navigation master node** (Python), a **Next.js tactical mission dashboard**, and an **ESP32 hardware actuator/IMU controller**.

## Repository Structure

```text
├── backend/
│   ├── laptop_brain.py      # Central WebSocket hub (UI :8765, ESP32 :81), YOLO vision & kinematics
│   ├── optimize_model.py    # Export & benchmark trained.pt -> OpenVINO IR / ONNX
│   └── test_model.py        # Standalone IP Webcam / webcam YOLO preview script
├── dashboard/               # Next.js 16 + Tailwind tactical UI & mission planner
├── firmware/
│   └── hydro_nav_esp32/
│       ├── hydro_nav_esp32.ino  # ESP32 WebSocket client, motor/LED control, optional MPU6050 IMU
│       └── secrets.example.h    # Template for WiFi & master node IP (copy to secrets.h)
├── models/
│   └── trained.pt           # Custom trained YOLO weights for trash & obstacle detection
├── .env.example             # Environment configuration template
├── .gitignore
└── requirements.txt
```

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` at the repository root (and optionally `dashboard/.env.example` to `dashboard/.env.local`):

```bash
cp .env.example .env
```

Fill in `CAMERA_URL` (your phone/rover MJPEG stream) and, if you want automated mission report emails, your `SMTP_*` and `REPORT_RECIPIENT` settings.

### 2. Python Master Node (`backend/`)

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

#### Export & Benchmark Optimized Model (Recommended for CPU)

`laptop_brain.py` automatically exports and caches an optimized **OpenVINO IR** or **ONNX** model on first CPU run (`AUTO_EXPORT_MODEL=true`), and uses **FP16** automatically on CUDA GPUs. You can also export and benchmark manually:

```bash
python backend/optimize_model.py --model models/trained.pt --format auto --imgsz 640 --benchmark
```

#### Run the Master Node

```bash
python backend/laptop_brain.py
```

Servers started:
- **Dashboard WebSocket:** `ws://0.0.0.0:8765`
- **ESP32 Hardware WebSocket:** `ws://0.0.0.0:81`

### 3. Tactical Dashboard (`dashboard/`)

```bash
cd dashboard
pnpm install
pnpm dev
```

Open `http://localhost:3000`.

### 4. ESP32 Firmware (`firmware/hydro_nav_esp32/`)

1. Copy `firmware/hydro_nav_esp32/secrets.example.h` to `firmware/hydro_nav_esp32/secrets.h`.
2. Update `WIFI_SSID`, `WIFI_PASSWORD`, and `MASTER_NODE_IP` (your laptop's IP on the hotspot/LAN).
3. Install Arduino libraries: `WebSockets` (Links2004) and `ArduinoJson`.
4. Set `#define USE_PHYSICAL_IMU 1` in `hydro_nav_esp32.ino` if an **MPU6050** is wired to `SDA=21, SCL=22` (leave `0` for bench simulation).
5. Flash `firmware/hydro_nav_esp32/hydro_nav_esp32.ino` to your ESP32.

## Security Notes

- Never commit `.env`, `dashboard/.env.local`, or `firmware/hydro_nav_esp32/secrets.h`.
- Runtime captures (`mission_reports/`, `mission_history.json`) and local virtual environments (`venv/`, `node_modules/`) are excluded in `.gitignore`.
