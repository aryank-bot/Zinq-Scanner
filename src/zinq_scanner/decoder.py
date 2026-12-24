from __future__ import annotations

import math
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import replace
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
_FULL_READ_MAX_SIDE = 1920
_OVERVIEW_SIDE = 960
_MIN_STRIPE_COHERENCE = 0.4


class Decoder(Protocol):
    """Protocol for pluggable barcode/QR decoders."""

    def decode(self, frame_bgr: np.ndarray) -> List[RawDetection]: ...


def propose_code_regions(
    gray: np.ndarray, pool: Executor, max_candidates: int = _MAX_CANDIDATES
) -> Tuple[List[Box], List[Box]]:
    """Return unpadded (stripe, texture) boxes, most code-like first in each list.

    Stripe boxes have gradients in mostly one direction, like a 1D barcode; this keeps a
    barcode apart from the text around it. Texture boxes are dense in any direction,
    which covers 2D codes and barcodes near 45 degrees.

    Pixel differences are taken at full resolution and only then averaged down. Shrinking the
    image first would blur the 1-2 px modules of a distant code into flat grey.
    """
    h, w = gray.shape[:2]
    if h < 32 or w < 32:
        return [], []

    # Exact multiples of the scale keep the area resize on its fast path.
    small = ((w - 1) // _ENERGY_SCALE, (h - 1) // _ENERGY_SCALE)
    rows, cols = small[1] * _ENERGY_SCALE, small[0] * _ENERGY_SCALE

    def average_difference(shifts: Tuple[int, int, int, int]) -> np.ndarray:
        ay, ax, by, bx = shifts
        diff = cv2.absdiff(gray[ay : ay + rows, ax : ax + cols], gray[by : by + rows, bx : bx + cols])
        return cv2.resize(diff, small, interpolation=cv2.INTER_AREA)

    ex, ey, down, up = pool.map(average_difference, ((0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 0, 1)))

    def boxes(mask: np.ndarray, energy: np.ndarray, stripes: bool) -> List[Tuple[float, Box]]:
        scale = _ENERGY_SCALE
        scored: List[Tuple[float, Box]] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if stripes:
                if max(bw, bh) < 8 or min(bw, bh) < 3:
                    continue
                weight = math.sqrt(bw * bh)
            else:
                if bw < 5 or bh < 3 or bw > small[0] * 0.6 or bh > small[1] * 0.8:
                    continue
                weight = cv2.contourArea(contour) / float(bw * bh)
                if weight < 0.3:
                    continue
            score = float(energy[y : y + bh, x : x + bw].mean()) * weight
            scored.append((score, (x * scale, y * scale, (x + bw) * scale, (y + bh) * scale)))
        return scored

    def top(scored: List[Tuple[float, Box]]) -> List[Box]:
        return [box for _, box in sorted(scored, key=lambda item: item[0], reverse=True)[:max_candidates]]

    bx, by, bd, bu = (cv2.blur(e, (7, 7)) for e in (ex, ey, down, up))
    stripe_boxes: List[Tuple[float, Box]] = []
    for along, across, kernel in ((bx, by, (3, 7)), (by, bx, (7, 3)), (bd, bu, (5, 5)), (bu, bd, (5, 5))):
        mask = (cv2.subtract(along, cv2.multiply(across, 1.5)) > 14).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones(kernel, np.uint8))
        stripe_boxes += boxes(mask, along, stripes=True)

    energy = cv2.blur(cv2.max(ex, ey), (5, 5))
    mean, std = cv2.meanStdDev(energy)
    mask = (energy > max(10.0, float(mean[0][0]) + 1.5 * float(std[0][0]))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return top(stripe_boxes), top(boxes(mask, energy, stripes=False))


def _stripe_angle(crop: np.ndarray) -> Optional[float]:
    """Return how many degrees the crop's bars are turned from vertical, or None if it has no clear bars."""
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    xx, yy, xy = cv2.norm(gx, cv2.NORM_L2SQR), cv2.norm(gy, cv2.NORM_L2SQR), float(cv2.multiply(gx, gy).sum())
    if math.hypot(xx - yy, 2 * xy) < _MIN_STRIPE_COHERENCE * (xx + yy) or xx + yy == 0:
        return None
    return math.degrees(0.5 * math.atan2(2 * xy, xx - yy))


def _sharpen(gray: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(gray, 2.0, cv2.GaussianBlur(gray, (0, 0), 2.0), -1.0, 0)


class ZxingDecoder:
    """CPU barcode and QR code decoder backed by zxing-cpp.

    With `long_range`, code-like regions are also cut out at full resolution, turned
    upright, upscaled and read one by one. Large frames then get only a downscaled
    whole-frame read, because reading all of a 4K frame takes several times longer.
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
        workers: int = 4,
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
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="zinq-decode") if long_range else None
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

        if self._pool is None:
            return self._read(gray, ox, oy)

        jobs = [self._pool.submit(self._read_overview, gray, ox, oy)]
        stripes, textures = propose_code_regions(gray, self._pool)
        jobs += [self._pool.submit(self._read_crop, gray, box, ox, oy, True) for box in stripes]
        jobs += [self._pool.submit(self._read_crop, gray, box, ox, oy, False) for box in textures]
        found: Dict[Tuple[str, bytes], RawDetection] = {}
        for job in jobs:
            for det in job.result():
                found.setdefault((det.symbology, det.payload_bytes), det)
        return list(found.values())

    def _read_overview(self, gray: np.ndarray, ox: int, oy: int) -> List[RawDetection]:
        side = max(gray.shape[:2])
        if side <= _FULL_READ_MAX_SIDE:
            return self._read(gray, ox, oy)
        scale = _OVERVIEW_SIDE / side
        return self._read(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), ox, oy, scale)

    def _read_crop(self, gray: np.ndarray, box: Box, ox: int, oy: int, stripes: bool) -> List[RawDetection]:
        x0, y0, x1, y1 = box
        angle = _stripe_angle(gray[y0:y1, x0:x1])
        if stripes and angle is None:
            return []

        w, h = (x1 - x0) * 1.3 + 32, (y1 - y0) * 1.3 + 32
        side = max(w, h)
        scale = min(3.0 if side <= 300 else 2.0, max(1.0, _MAX_UPSCALED_SIDE / side))
        turn = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), angle or 0.0, scale)
        cos, sin = abs(turn[0, 0]), abs(turn[0, 1])  # both already include the scale
        out_w, out_h = int(w * cos + h * sin), int(w * sin + h * cos)
        turn[0, 2] += out_w / 2 - (x0 + x1) / 2
        turn[1, 2] += out_h / 2 - (y0 + y1) / 2
        crop = cv2.warpAffine(gray, turn, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # One attempt per crop: most crops hold no code, so retries mainly lower the frame
        # rate, and the next frame is a better second chance than the same pixels again.
        detections = self._read(
            _sharpen(crop), try_rotate=self._try_rotate and not stripes, try_invert=False, try_downscale=False
        )
        back = cv2.invertAffineTransform(turn)
        return [
            replace(
                det,
                polygon=tuple(
                    (int(back[0] @ (x, y, 1)) + ox, int(back[1] @ (x, y, 1)) + oy) for x, y in det.polygon
                ),
                rotation_deg=int(round(det.rotation_deg + (angle or 0.0))),
            )
            for det in detections
        ]

    def _read(
        self,
        gray: np.ndarray,
        ox: int = 0,
        oy: int = 0,
        scale: float = 1.0,
        **overrides: bool,
    ) -> List[RawDetection]:
        kwargs: Dict[str, Any] = {
            "try_rotate": self._try_rotate,
            "try_downscale": self._try_downscale,
            "try_invert": self._try_invert,
            "try_denoise": self._try_denoise,
            **overrides,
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
