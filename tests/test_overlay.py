from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from zinq_scanner.overlay import GREEN, OverlayRenderer, format_scan_banner
from zinq_scanner.types import RawDetection, ScanEvent


def _sample_detection(symbology: str = "QRCode", payload: str = "https://example.com") -> RawDetection:
    return RawDetection(
        symbology=symbology,
        payload=payload,
        payload_bytes=payload.encode("utf-8"),
        polygon=((100, 120), (260, 120), (260, 280), (100, 280)),
        rotation_deg=0,
        is_2d=(symbology == "QRCode"),
    )


def _sample_event(symbology: str = "QRCode", payload: str = "https://example.com") -> ScanEvent:
    return ScanEvent(
        scan_uuid="abc123",
        captured_at=datetime.now(timezone.utc),
        symbology=symbology,
        payload=payload,
        payload_bytes=payload.encode("utf-8"),
        payload_sha256="deadbeef",
        polygon=((100, 120), (260, 120), (260, 280), (100, 280)),
        rotation_deg=0,
        sharpness=150.0,
        full_image_path=None,
        crop_image_path=None,
        camera_id="cam-0",
    )


def test_format_scan_banner() -> None:
    assert format_scan_banner("QRCode", "https://example.com") == "QR SCANNED: https://example.com"
    assert format_scan_banner("Code128", "ITEM-99") == "CODE128 SCANNED: ITEM-99"


def test_overlay_draws_green_box_and_banner() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    original_snapshot = frame.copy()
    renderer = OverlayRenderer(banner_duration_sec=2.5)

    det = _sample_detection("QRCode", "HELLO-QR")
    event = _sample_event("QRCode", "HELLO-QR")

    banner_text = renderer.notify_scan(event, now=10.0)
    assert banner_text == "QR SCANNED: HELLO-QR"
    assert renderer.active_banner(now=11.0) == "QR SCANNED: HELLO-QR"
    assert renderer.active_banner(now=13.0) is None

    annotated = renderer.draw(frame, [det], now=11.0, roi=(0.1, 0.1, 0.8, 0.8), scan_count=1)

    # Original frame must not be mutated
    assert np.array_equal(frame, original_snapshot)
    assert annotated.shape == frame.shape

    # Verify bright green bounding box pixels were drawn along the polygon edge
    green_mask = (
        (annotated[:, :, 0] == GREEN[0])
        & (annotated[:, :, 1] == GREEN[1])
        & (annotated[:, :, 2] == GREEN[2])
    )
    assert int(np.count_nonzero(green_mask)) > 100

    # Verify top banner area contains non-zero rendered text/backdrop pixels
    top_strip = annotated[:60, :, :]
    assert int(np.count_nonzero(top_strip)) > 1000
    # Verify white text pixels were rendered inside the banner
    white_text_pixels = np.count_nonzero(
        (top_strip[:, :, 0] > 200) & (top_strip[:, :, 1] > 200) & (top_strip[:, :, 2] > 200)
    )
    assert int(white_text_pixels) > 50


def test_overlay_edge_cases_do_not_crash() -> None:
    renderer = OverlayRenderer(banner_duration_sec=2.0)

    # Grayscale frame and out-of-bounds polygon
    gray = np.zeros((100, 120), dtype=np.uint8)
    oob_det = RawDetection(
        symbology="Code128",
        payload="X" * 120,
        payload_bytes=b"X" * 120,
        polygon=((-20, -10), (200, -10), (200, 150), (-20, 150)),
        rotation_deg=0,
        is_2d=False,
    )
    out = renderer.draw(gray, [oob_det], now=1.0, scan_count=0)
    assert out.shape == (100, 120, 3)

    # Empty detections
    out_empty = renderer.draw(np.zeros((240, 320, 3), dtype=np.uint8), [], now=1.0)
    assert out_empty.shape == (240, 320, 3)
