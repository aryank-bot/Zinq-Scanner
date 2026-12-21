from __future__ import annotations

import cv2
import numpy as np
import zxingcpp

from zinq_scanner.decoder import ZxingDecoder


def _make_barcode_bgr(payload: str, fmt: zxingcpp.BarcodeFormat, scale: int = 5, pad: int = 40) -> np.ndarray:
    bc = zxingcpp.create_barcode(payload, fmt)
    gray = np.array(zxingcpp.write_barcode_to_image(bc, scale=scale, add_quiet_zones=True))
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def test_decode_real_qr_code() -> None:
    payload = "https://example.com/scanbot-qr-test"
    frame = _make_barcode_bgr(payload, zxingcpp.BarcodeFormat.QRCode, scale=6)

    decoder = ZxingDecoder()
    detections = decoder.decode(frame)

    assert len(detections) == 1
    det = detections[0]
    assert det.symbology == "QRCode"
    assert det.payload == payload
    assert det.payload_bytes == payload.encode("utf-8")
    assert det.is_2d is True
    assert len(det.polygon) == 4
    xs = [p[0] for p in det.polygon]
    ys = [p[1] for p in det.polygon]
    assert max(xs) > min(xs) > 0
    assert max(ys) > min(ys) > 0


def test_decode_real_code128() -> None:
    payload = "SCAN-12345-OK"
    frame = _make_barcode_bgr(payload, zxingcpp.BarcodeFormat.Code128, scale=3)

    decoder = ZxingDecoder()
    detections = decoder.decode(frame)

    assert len(detections) == 1
    det = detections[0]
    assert det.symbology == "Code128"
    assert det.payload == payload
    assert det.is_2d is False


def test_format_filter_and_roi_offset() -> None:
    qr = _make_barcode_bgr("QR-ROI-TEST", zxingcpp.BarcodeFormat.QRCode, scale=5, pad=20)
    canvas = np.full((600, 800, 3), 255, dtype=np.uint8)
    qh, qw = qr.shape[:2]
    ox, oy = 300, 200
    canvas[oy : oy + qh, ox : ox + qw] = qr

    # Format filter excluding QRCode should return nothing
    only_1d = ZxingDecoder(formats=("Code128",))
    assert only_1d.decode(canvas) == []

    # ROI covering the QR region should translate coordinates back to full-frame space
    roi_decoder = ZxingDecoder(formats=("QRCode",), roi=(0.25, 0.25, 0.6, 0.6))
    detections = roi_decoder.decode(canvas)
    assert len(detections) == 1
    det = detections[0]
    assert det.payload == "QR-ROI-TEST"
    xs = [p[0] for p in det.polygon]
    ys = [p[1] for p in det.polygon]
    assert min(xs) >= ox
    assert min(ys) >= oy
