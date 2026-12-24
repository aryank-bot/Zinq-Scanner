from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
import zxingcpp

from .types import ROI, RawDetection

_TWO_D_FORMATS = frozenset(
    {
        "QRCode",
        "QRCodeModel1",
        "QRCodeModel2",
        "MicroQRCode",
        "RMQRCode",
        "DataMatrix",
        "Aztec",
        "AztecCode",
        "AztecRune",
        "PDF417",
        "CompactPDF417",
        "MicroPDF417",
        "MaxiCode",
    }
)

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1

_ENERGY_SCALE = 4
_MAX_CANDIDATES = 8
_MAX_UPSCALED_SIDE = 1400


class Decoder(Protocol):
    """Protocol for pluggable barcode/QR decoders."""

    def decode(self, frame_bgr: np.ndarray) -> List[RawDetection]: ...


def propose_code_regions(gray: np.ndarray, max_candidates: int = _MAX_CANDIDATES) -> List[Box]:
    """Return padded boxes around dense high-contrast texture, most code-like first.

    Gradients are taken at full resolution and only then averaged down. Shrinking the
    image first would blur the 1-2 px modules of a distant code into flat grey.
    """
    h, w = gray.shape[:2]
    if h < 32 or w < 32:
        return []

    gx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3), alpha=0.25)
    gy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3), alpha=0.25)
    small = (max(1, w // _ENERGY_SCALE), max(1, h // _ENERGY_SCALE))
    energy = cv2.resize(cv2.max(gx, gy), small, interpolation=cv2.INTER_AREA)
    energy = cv2.blur(energy, (5, 5))

    mean, std = cv2.meanStdDev(energy)
    threshold = max(10.0, float(mean[0][0]) + 1.5 * float(std[0][0]))
    mask = (energy > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    sx, sy = w / small[0], h / small[1]
    scored: List[Tuple[float, Box]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 5 or bh < 3 or bw > small[0] * 0.6 or bh > small[1] * 0.8:
            continue
        fill = cv2.contourArea(contour) / float(bw * bh)
        if fill < 0.3:
            continue
        score = float(energy[y : y + bh, x : x + bw].mean()) * fill
        pad_x = int(bw * sx * 0.2) + 12
        pad_y = int(bh * sy * 0.2) + 12
        box = (
            max(0, int(x * sx) - pad_x),
            max(0, int(y * sy) - pad_y),
            min(w, int((x + bw) * sx) + pad_x),
            min(h, int((y + bh) * sy) + pad_y),
        )
        scored.append((score, box))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored[:max_candidates]]


def _enhance(gray: np.ndarray) -> np.ndarray:
    """Local contrast stretch plus unsharp mask for soft, low-contrast crops."""
    contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    return cv2.addWeighted(contrast, 2.0, cv2.GaussianBlur(contrast, (0, 0), 2.0), -1.0, 0)


class ZxingDecoder:
    """CPU barcode and QR code decoder backed by zxing-cpp.

    With `long_range`, frames where the direct pass finds nothing get a second look at
    upscaled crops of code-like regions, then at the center of the frame.
    """

    def __init__(
        self,
        formats: Optional[Sequence[str]] = None,
        roi: Optional[ROI] = None,
        try_rotate: bool = True,
        try_downscale: bool = True,
        try_invert: bool = True,
        try_denoise: bool = False,
        long_range: bool = True,
    ) -> None:
        self._formats = (
            zxingcpp.barcode_formats_from_str(",".join(formats)) if formats else None
        )
        self._roi = roi
        self._try_rotate = try_rotate
        self._try_downscale = try_downscale
        self._try_invert = try_invert
        self._try_denoise = try_denoise
        self._long_range = long_range
        self._pool = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="zinq-decode") if long_range else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)

    def decode(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        ox, oy = 0, 0
        view = frame_bgr

        if self._roi is not None:
            rx, ry, rw, rh = self._roi
            ox = max(0, min(w - 1, int(rx * w)))
            oy = max(0, min(h - 1, int(ry * h)))
            x1 = max(ox + 1, min(w, ox + int(rw * w)))
            y1 = max(oy + 1, min(h, oy + int(rh * h)))
            view = frame_bgr[oy:y1, ox:x1]

        if view.ndim == 3 and view.shape[2] == 3:
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        elif view.ndim == 3 and view.shape[2] == 4:
            gray = cv2.cvtColor(view, cv2.COLOR_BGRA2GRAY)
        else:
            gray = view

        detections = self._read(gray, ox, oy)
        if detections or self._pool is None:
            return detections

        detections = self._read_boxes(gray, propose_code_regions(gray), ox, oy)
        if detections:
            return detections

        vh, vw = gray.shape[:2]
        center = (vw * 3 // 8, vh * 3 // 8, vw * 5 // 8, vh * 5 // 8)
        return self._read_boxes(gray, [center], ox, oy)

    def _read_boxes(self, gray: np.ndarray, boxes: Sequence[Box], ox: int, oy: int) -> List[RawDetection]:
        assert self._pool is not None
        found: Dict[Tuple[str, bytes], RawDetection] = {}
        for detections in self._pool.map(lambda box: self._read_crop(gray, box, ox, oy), boxes):
            for det in detections:
                found.setdefault((det.symbology, det.payload_bytes), det)
        return list(found.values())

    def _read_crop(self, gray: np.ndarray, box: Box, ox: int, oy: int) -> List[RawDetection]:
        x0, y0, x1, y1 = box
        crop = gray[y0:y1, x0:x1]
        side = max(crop.shape[:2])
        if side == 0:
            return []
        scale = min(3.0 if side <= 300 else 2.0, max(1.0, _MAX_UPSCALED_SIDE / side))
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        detections = self._read(crop, ox + x0, oy + y0, scale)
        return detections or self._read(_enhance(crop), ox + x0, oy + y0, scale)

    def _read(self, gray: np.ndarray, ox: int, oy: int, scale: float = 1.0) -> List[RawDetection]:
        kwargs: Dict[str, Any] = {
            "try_rotate": self._try_rotate,
            "try_downscale": self._try_downscale,
            "try_invert": self._try_invert,
            "try_denoise": self._try_denoise,
        }
        if self._formats is not None:
            kwargs["formats"] = self._formats

        try:
            results = zxingcpp.read_barcodes(gray, **kwargs)
        except (ValueError, RuntimeError):
            return []

        detections: List[RawDetection] = []
        for r in results:
            if not r.valid:
                continue
            p = r.position
            poly = tuple(
                (int(corner.x / scale) + ox, int(corner.y / scale) + oy)
                for corner in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)
            )
            fmt = r.format.name
            rotation = getattr(r, "rotation", None)
            if rotation is None:
                rotation = getattr(r, "orientation", 0)
            detections.append(
                RawDetection(
                    symbology=fmt,
                    payload=r.text,
                    payload_bytes=bytes(r.bytes),
                    polygon=poly,
                    rotation_deg=int(rotation),
                    is_2d=fmt in _TWO_D_FORMATS,
                )
            )
        return detections
