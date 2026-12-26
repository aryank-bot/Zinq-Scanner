from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import cv2_enumerate_cameras
import numpy as np
import pytest
import zxingcpp

from zinq_scanner import BarcodeScanner, ScannerConfig
from zinq_scanner.web import LiveWebScanner, _render_preview, create_app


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
    assert "/api/cameras" in paths
    assert "/api/focus" in paths
    assert "/api/zoom" in paths
    assert (cfg.camera.width, cfg.camera.height, cfg.camera.fps) == (3840, 2160, 30)
    assert cfg.camera.autofocus is True
    app.state.scanner_manager.stop()


def test_zoomed_scan_keeps_full_frame_coordinates_and_preview_matches(tmp_path: Path) -> None:
    frame = np.full((2160, 3840, 3), 255, dtype=np.uint8)
    frame[900:1260, 1680:2160] = _make_qr_frame("ZOOM-1")
    scanner = BarcodeScanner(ScannerConfig(data_dir=tmp_path))
    try:
        scanner.zoom = 2.0
        detections, events = scanner.process_frame(frame, now=1.0)
        assert [e.payload for e in events] == ["ZOOM-1"]
        xs = [x for x, _ in detections[0].polygon]
        assert 1800 <= min(xs) < max(xs) <= 2040

        view, moved = _render_preview(frame, detections, 2.0)
        assert view.shape[:2] == (1080, 1920)
        assert min(x for x, _ in moved[0].polygon) == min(xs) - 960

        view, moved = _render_preview(frame, detections, 1.0)
        assert view.shape[:2] == (1080, 1920)
        assert min(x for x, _ in moved[0].polygon) == min(xs) // 2
    finally:
        scanner.close()


def _connect_cameras(monkeypatch: pytest.MonkeyPatch, *cameras: tuple[int, str, str]) -> None:
    found = [SimpleNamespace(index=i, name=name, path=path) for i, name, path in cameras]
    monkeypatch.setattr(cv2_enumerate_cameras, "enumerate_cameras", lambda _backend: found)


def test_cameras_are_listed_by_name_and_twins_numbered_by_usb_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _connect_cameras(monkeypatch, (0, "Owl", "usb-b"), (1, "Webcam", "usb-c"), (2, "Owl", "usb-a"))
    manager = LiveWebScanner(ScannerConfig(data_dir=tmp_path), auto_start_camera=False)
    try:
        assert manager.list_cameras() == [
            {"device": 0, "name": "Owl (2)"},
            {"device": 1, "name": "Webcam"},
            {"device": 2, "name": "Owl (1)"},
        ]
    finally:
        manager.stop()


@pytest.mark.parametrize("connected, opened", [([4], 4), ([0, 4], 2)])
def test_only_connected_camera_is_used_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connected: list[int], opened: int
) -> None:
    def refuse(_self: BarcodeScanner) -> None:
        raise RuntimeError("no hardware in tests")

    _connect_cameras(monkeypatch, *((i, f"Cam {i}", f"usb-{i}") for i in connected))
    monkeypatch.setattr(BarcodeScanner, "start", refuse)
    manager = LiveWebScanner(ScannerConfig(data_dir=tmp_path), auto_start_camera=False)
    try:
        assert manager.switch_camera(2)["device"] == opened
    finally:
        manager.stop()
