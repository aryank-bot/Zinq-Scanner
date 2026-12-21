from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from zinq_scanner import BarcodeScanner, ScannerConfig
from zinq_scanner.web import LiveWebScanner, create_app


def _make_qr_frame(text: str) -> np.ndarray:
    qr = zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, text)
    img = cv2.resize(np.asarray(qr, dtype=np.uint8), (220, 220), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((360, 480, 3), 255, dtype=np.uint8)
    canvas[70:290, 130:350] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return canvas


def test_live_web_scanner_list_search_and_images(tmp_path: Path) -> None:
    cfg = ScannerConfig(data_dir=tmp_path, cooldown_sec=0.0)
    scanner = BarcodeScanner(cfg)
    frame = _make_qr_frame("https://scanbot.local/item/42")
    _, events = scanner.process_frame(frame, now=1.0)
    assert len(events) == 1
    scanner.close()

    manager = LiveWebScanner(cfg, auto_start_camera=False)
    try:
        listing = manager.list_scans()
        assert listing["total"] == 1
        assert listing["count"] == 1
        scan = listing["scans"][0]
        assert scan["symbology"] == "QRCode"
        assert scan["payload"] == "https://scanbot.local/item/42"
        assert scan["banner"] == "QR SCANNED: https://scanbot.local/item/42"
        assert scan["has_crop"] is True
        assert scan["has_full"] is True

        # Search via FTS5 and substring fallback
        found = manager.list_scans(query="item/42")
        assert found["count"] == 1
        assert found["scans"][0]["scan_uuid"] == scan["scan_uuid"]

        crop_path = manager.get_scan_image_path(scan["scan_uuid"], "crop")
        full_path = manager.get_scan_image_path(scan["scan_uuid"], "full")
        assert crop_path is not None and crop_path.exists()
        assert full_path is not None and full_path.exists()
    finally:
        manager.stop()


def test_create_app_registers_routes(tmp_path: Path) -> None:
    cfg = ScannerConfig(data_dir=tmp_path)
    app = create_app(cfg, auto_start_camera=False)
    paths = {route.path for route in app.routes}
    assert "/" in paths
    assert "/video_feed" in paths
    assert "/api/events" in paths
    assert "/api/scans" in paths
    assert "/api/scans/{scan_uuid}/crop" in paths
    assert "/api/scans/{scan_uuid}/full" in paths
    assert "/api/status" in paths
    assert "/api/camera" in paths
    assert "/api/focus" in paths
    assert cfg.camera.width == 1920
    assert cfg.camera.height == 1080
    assert cfg.camera.autofocus is True
    app.state.scanner_manager.stop()
