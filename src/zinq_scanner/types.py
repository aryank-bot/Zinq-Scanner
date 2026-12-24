from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

Point = Tuple[int, int]
Polygon = Tuple[Point, Point, Point, Point]
ROI = Tuple[float, float, float, float]  # Normalized (x, y, w, h) in [0.0, 1.0]


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for USB, Jetson CSI, or custom GStreamer camera sources."""

    kind: Literal["usb", "csi", "gstreamer"] = "usb"
    device: int | str = 0
    width: int = 3840
    height: int = 2160
    fps: int = 30
    flip_method: int = 0
    autofocus: bool = True
    focus: Optional[int] = None


@dataclass(frozen=True)
class ScannerConfig:
    """Configuration for the barcode/QR scanner pipeline."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    formats: Optional[Sequence[str]] = None  # e.g. ("QRCode", "Code128", "EAN13")
    roi: Optional[ROI] = None  # e.g. (0.15, 0.15, 0.70, 0.70)
    try_rotate: bool = True
    try_downscale: bool = True
    try_invert: bool = True
    try_denoise: bool = False
    long_range: bool = True
    decode_workers: int = 4
    confirm_frames_1d: int = 2
    confirm_frames_2d: int = 1
    confirm_window_sec: float = 2.0  # must span two decodes, even on a slow machine
    cooldown_sec: float = 4.0
    require_absence_sec: float = 0.0
    banner_duration_sec: float = 2.5
    save_full_image: bool = True
    save_crop_image: bool = True
    crop_padding_ratio: float = 0.15
    jpeg_quality: int = 95
    data_dir: Path = Path("./data")
    camera_id: str = "cam-0"
    window_title: str = "Zinq Scanner"


@dataclass(frozen=True)
class RawDetection:
    """Single-frame barcode or QR code detection produced by a Decoder."""

    symbology: str
    payload: str
    payload_bytes: bytes
    polygon: Polygon
    rotation_deg: int
    is_2d: bool


@dataclass(frozen=True)
class ScanEvent:
    """Confirmed, deduplicated scan event persisted to disk and SQLite."""

    scan_uuid: str
    captured_at: datetime
    symbology: str
    payload: str
    payload_bytes: bytes
    payload_sha256: str
    polygon: Polygon
    rotation_deg: int
    sharpness: float
    full_image_path: Optional[Path]
    crop_image_path: Optional[Path]
    camera_id: str
