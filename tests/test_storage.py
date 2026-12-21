from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from zinq_scanner.dedup import ScanGate
from zinq_scanner.scanner import BarcodeScanner
from zinq_scanner.storage import ScanRepository
from zinq_scanner.types import RawDetection, ScannerConfig


def _make_qr_frame(payload: str) -> np.ndarray:
    bc = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
    gray = np.array(zxingcpp.write_barcode_to_image(bc, scale=6, add_quiet_zones=True))
    padded = cv2.copyMakeBorder(gray, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def test_storage_wal_fts5_and_jpeg_capture(tmp_path: Path) -> None:
    cfg = ScannerConfig(data_dir=tmp_path / "data", camera_id="usb-test-0")
    repo = ScanRepository(cfg)
    try:
        assert repo.get_journal_mode() == "wal"

        frame = _make_qr_frame("https://scanbot.example/order-42")
        det1 = RawDetection(
            symbology="QRCode",
            payload="https://scanbot.example/order-42",
            payload_bytes=b"https://scanbot.example/order-42",
            polygon=((45, 45), (240, 45), (240, 240), (45, 240)),
            rotation_deg=0,
            is_2d=True,
        )
        det2 = RawDetection(
            symbology="Code128",
            payload="PKG-98765",
            payload_bytes=b"PKG-98765",
            polygon=((20, 60), (260, 60), (260, 180), (20, 180)),
            rotation_deg=0,
            is_2d=False,
        )

        ev1 = repo.persist_async(det1, ScanGate.payload_hash(det1), frame)
        ev2 = repo.persist_async(det2, ScanGate.payload_hash(det2), frame)
        repo.flush()

        # Verify JPEGs exist and are valid readable images
        for ev in (ev1, ev2):
            assert ev.full_image_path is not None and ev.full_image_path.is_file()
            assert ev.crop_image_path is not None and ev.crop_image_path.is_file()
            assert "captures" in ev.full_image_path.parts
            full_img = cv2.imread(str(ev.full_image_path))
            crop_img = cv2.imread(str(ev.crop_image_path))
            assert full_img is not None and full_img.shape == frame.shape
            assert crop_img is not None and crop_img.size > 0

        recent = repo.list_recent(limit=10)
        assert len(recent) == 2
        row_by_uuid = {r["scan_uuid"]: r for r in recent}
        r1 = row_by_uuid[ev1.scan_uuid]
        assert r1["symbology"] == "QRCode"
        assert r1["payload"] == "https://scanbot.example/order-42"
        assert r1["payload_sha256"] == ev1.payload_sha256
        assert r1["camera_id"] == "usb-test-0"
        assert r1["sharpness"] > 0.0
        assert Path(r1["full_image_path"]).is_file()
        assert Path(r1["crop_image_path"]).is_file()

        # FTS5 search by payload token, hyphenated token, and symbology
        hits_order = repo.search("order")
        assert len(hits_order) == 1
        assert hits_order[0]["scan_uuid"] == ev1.scan_uuid

        hits_hyphen = repo.search("PKG-98765")
        assert len(hits_hyphen) == 1
        assert hits_hyphen[0]["scan_uuid"] == ev2.scan_uuid

        hits_sym = repo.search("Code128")
        assert len(hits_sym) == 1
        assert hits_sym[0]["scan_uuid"] == ev2.scan_uuid
    finally:
        repo.close()


def test_scanner_process_frame_end_to_end(tmp_path: Path) -> None:
    cfg = ScannerConfig(data_dir=tmp_path / "data", cooldown_sec=4.0, banner_duration_sec=2.5)
    scanner = BarcodeScanner(cfg)
    received = []

    @scanner.on_scan
    def _on_scan(event):
        received.append(event)

    try:
        frame = _make_qr_frame("E2E-QR-VALUE")
        dets1, events1 = scanner.process_frame(frame, now=100.0)
        assert len(dets1) == 1
        assert len(events1) == 1
        assert len(received) == 1
        assert scanner.overlay.active_banner(now=101.0) == "QR SCANNED: E2E-QR-VALUE"

        # Immediate second frame within cooldown should detect polygon but not emit duplicate event
        dets2, events2 = scanner.process_frame(frame, now=100.5)
        assert len(dets2) == 1
        assert len(events2) == 0
        assert len(received) == 1

        scanner.repo.flush()
        results = scanner.repo.search("E2E-QR-VALUE")
        assert len(results) == 1
    finally:
        scanner.close()
