from __future__ import annotations

import cv2
import numpy as np
import pytest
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


@pytest.mark.parametrize(
    ("payload", "fmt", "width"),
    [
        ("HTTPS://ZINQ.IN/A1", zxingcpp.BarcodeFormat.QRCode, 40),
        ("5901234123457", zxingcpp.BarcodeFormat.EAN13, 140),
        ("ZINQ-42", zxingcpp.BarcodeFormat.Code128, 140),
    ],
)
def test_long_range_decodes_tiny_code_in_soft_noisy_4k_frame(
    payload: str, fmt: zxingcpp.BarcodeFormat, width: int
) -> None:
    """Widths sit just above 1 px per module (21, 95 and 112 modules); below that no decoder can work."""
    barcode = zxingcpp.create_barcode(payload, fmt)
    img = np.array(zxingcpp.write_barcode_to_image(barcode, scale=10, add_quiet_zones=False))
    ys, xs = np.where(img < 128)
    img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    code = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    code = cv2.copyMakeBorder(code, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    code = (code * 0.7 + 40).astype(np.uint8)

    x, y = 2900, 1500
    scene = np.full((2160, 3840), 120, dtype=np.uint8)
    scene[y : y + code.shape[0], x : x + code.shape[1]] = code
    scene = cv2.GaussianBlur(scene, (0, 0), 0.6)
    noise = np.random.default_rng(7).normal(0, 3, scene.shape)
    frame = cv2.cvtColor(np.clip(scene + noise, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    decoder = ZxingDecoder()
    try:
        detections = decoder.decode(frame)
    finally:
        decoder.close()

    assert [d.payload for d in detections] == [payload]
    for px, py in detections[0].polygon:
        assert x <= px <= x + code.shape[1]
        assert y <= py <= y + code.shape[0]


@pytest.mark.parametrize("tilt", [0, 8, -20, 45, 90])
def test_reads_both_barcodes_on_a_tilted_dark_box_left_of_center(tilt: int) -> None:
    """White labels on a dark box held at arm's length: every code must read, not only the easiest."""
    scene = np.full((2160, 3840), 110, dtype=np.uint8)
    cv2.rectangle(scene, (1000, 500), (2000, 1500), 20, -1)
    for i in range(6):
        cv2.putText(scene, "Imported and marketed by", (1060, 720 + i * 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 200, 2)
    for payload, fmt, x, width, height in (
        ("KROLPU260900942", zxingcpp.BarcodeFormat.Code128, 1040, 400, 60),
        ("8904478901093", zxingcpp.BarcodeFormat.EAN13, 1600, 240, 110),
    ):
        img = np.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(payload, fmt), scale=8))
        bars = cv2.resize(img[img.shape[0] // 2 :][:1], (width, height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(scene, (x - 30, 1250), (x + width + 30, 1290 + height + 40), 215, -1)
        scene[1290 : 1290 + height, x : x + width] = (bars * 0.75 + 20).astype(np.uint8)
    turn = cv2.getRotationMatrix2D((1500, 1000), tilt, 1.0)
    scene = cv2.GaussianBlur(cv2.warpAffine(scene, turn, (3840, 2160), borderValue=110), (0, 0), 0.8)
    noise = np.random.default_rng(3).normal(0, 3, scene.shape)
    frame = cv2.cvtColor(np.clip(scene + noise, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    decoder = ZxingDecoder()
    try:
        found = {d.payload: d for d in decoder.decode(frame)}
    finally:
        decoder.close()

    assert set(found) == {"KROLPU260900942", "8904478901093"}
    ex, ey = turn @ (1720, 1345, 1)
    cx, cy = np.mean(found["8904478901093"].polygon, axis=0)
    assert abs(cx - ex) < 40 and abs(cy - ey) < 60
