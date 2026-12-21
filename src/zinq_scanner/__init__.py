"""zinq_scanner: Zinq Scanner — fast, cross-platform barcode & QR code scanner SDK."""

from .camera import ThreadedCamera, build_csi_pipeline
from .decoder import Decoder, ZxingDecoder
from .dedup import ScanGate
from .overlay import OverlayRenderer, format_scan_banner
from .scanner import BarcodeScanner
from .storage import ScanRepository, extract_crop
from .types import CameraConfig, Polygon, Point, ROI, RawDetection, ScanEvent, ScannerConfig

__all__ = [
    "BarcodeScanner",
    "CameraConfig",
    "Decoder",
    "OverlayRenderer",
    "Point",
    "Polygon",
    "ROI",
    "RawDetection",
    "ScanEvent",
    "ScanGate",
    "ScanRepository",
    "ScannerConfig",
    "ThreadedCamera",
    "ZxingDecoder",
    "build_csi_pipeline",
    "extract_crop",
    "format_scan_banner",
]

__version__ = "0.1.0"
