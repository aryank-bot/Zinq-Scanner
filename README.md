# Zinq Scanner (`zinq_scanner`) — Live Barcode & QR Code Scanner SDK

A fast, cross-platform Python barcode and QR code scanner SDK (`zinq_scanner`) and live web/camera app powered by `zxing-cpp`, OpenCV, FastAPI, and SQLite (WAL + FTS5).

Run it immediately on your **Windows, macOS, or Linux laptop** with a USB webcam, and deploy the exact same code to a **Jetson Orin Nano** (USB or CSI camera, preview or `--headless`).

## Features

- **Real-time green bounding overlays**: Draws a green polygon around every detected QR code or barcode in real time.
- **Instant on-screen confirmation banner**: Displays `QR SCANNED: <value>` (or `<FORMAT> SCANNED: <value>`) at the top of the video window for 2.5 seconds (configurable) and prints it to the terminal.
- **Auto-capture & deduplication**: Immediately saves both the full frame and a padded barcode crop to `data/captures/YYYY-MM-DD/` with a configurable cooldown (default `4.0s`). 2D codes (QR, DataMatrix, etc.) confirm in 1 frame; 1D barcodes require 2 matching frames to avoid false positives.
- **SQLite WAL + FTS5 indexing**: Indexes every scan (`scan_uuid`, `captured_at_utc`, `symbology`, `payload`, `payload_sha256`, `sharpness`, `full_image_path`, `crop_image_path`, `camera_id`) in `data/scans.db` with instant full-text search.
- **Reusable Python SDK**: Clean `BarcodeScanner`, `ScannerConfig`, `CameraConfig`, `ScanEvent`, `@scanner.on_scan`, and `scanner.iter_scans()` API.

---

## Quick Start on Your Laptop (USB Camera)

### macOS / Linux

```bash
cd scanbot-sdk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run immediately (no pip install -e . required):
python run_scanner.py
```

### Windows (PowerShell)

```powershell
cd scanbot-sdk
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run immediately:
python run_scanner.py
```

Press **`q`** or **`Esc`** in the video window to quit.

### Optional: Install the `zinq-scanner` CLI command

```bash
pip install -e . --no-deps
zinq-scanner run --camera 0 --cooldown 4.0 --data-dir ./data
```

---

## CLI Usage

```bash
# Start live USB camera scanner (default camera 0)
python run_scanner.py run --camera 0 --cooldown 4.0 --data-dir ./data

# Use a second USB webcam or headless mode (no GUI window)
python run_scanner.py run --camera 1
python run_scanner.py run --camera 0 --headless

# List the 20 most recent indexed scans
python run_scanner.py list --data-dir ./data

# Full-text search indexed scans (payload or symbology)
python run_scanner.py search "example.com" --data-dir ./data
python run_scanner.py search "Code128" --data-dir ./data
```

If you installed the package with `pip install -e . --no-deps`, you can replace `python run_scanner.py` with `zinq-scanner`.

---

## Running on Jetson Orin Nano (JetPack 6)

> **Important JetPack 6 note:** JetPack 6 ships system OpenCV 4.8.0 compiled **with GStreamer support** (required for CSI cameras via `nvarguscamerasrc`). Do **not** install `opencv-python` from PyPI on Jetson, or it will shadow JetPack's OpenCV and disable GStreamer.

```bash
cd scanbot-sdk

# Create venv inheriting JetPack's system OpenCV
python3 -m venv .venv --system-site-packages
source .venv/bin/activate

# Install Jetson-safe dependencies (zxing-cpp + numpy<2)
pip install -r requirements-jetson.txt
pip install -e . --no-deps

# Verify GStreamer + zxing-cpp
python scripts/verify_env.py

# Run with Jetson CSI camera (headless, e.g. over SSH or systemd)
zinq-scanner run --camera-type csi --camera 0 --headless --data-dir ./data

# Or run with a USB camera on Jetson
zinq-scanner run --camera-type usb --camera 0 --headless --data-dir ./data
```

---

## Reusable Python SDK API

### Callback style (`@scanner.on_scan`)

```python
from pathlib import Path
from zinq_scanner import BarcodeScanner, CameraConfig, ScannerConfig

cfg = ScannerConfig(
    camera=CameraConfig(kind="usb", device=0, width=1280, height=720, fps=30),
    cooldown_sec=4.0,
    banner_duration_sec=2.5,
    data_dir=Path("./data"),
)

with BarcodeScanner(cfg) as scanner:
    @scanner.on_scan
    def handle_scan(event):
        print(f"[{event.symbology}] {event.payload} -> {event.crop_image_path}")

    # Live preview window (set headless=True for servers/Jetson without a display)
    scanner.run_live(headless=False)
```

### Generator style (`scanner.iter_scans()`)

```python
from zinq_scanner import BarcodeScanner, CameraConfig, ScannerConfig

cfg = ScannerConfig(camera=CameraConfig(kind="usb", device=0))

with BarcodeScanner(cfg) as scanner:
    for event in scanner.iter_scans():
        print(event.scan_uuid, event.symbology, event.payload)
```

---

## Running Tests

```bash
pip install -r requirements.txt pytest
pytest -v
```
