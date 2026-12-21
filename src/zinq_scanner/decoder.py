from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence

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


class Decoder(Protocol):
    """Protocol for pluggable barcode/QR decoders."""

    def decode(self, frame_bgr: np.ndarray) -> List[RawDetection]: ...


class ZxingDecoder:
    """Fast CPU barcode and QR code decoder backed by zxing-cpp."""

    def __init__(
        self,
        formats: Optional[Sequence[str]] = None,
        roi: Optional[ROI] = None,
        try_rotate: bool = True,
        try_downscale: bool = True,
        try_invert: bool = True,
        try_denoise: bool = False,
    ) -> None:
        self._formats = (
            zxingcpp.barcode_formats_from_str(",".join(formats)) if formats else None
        )
        self._roi = roi
        self._try_rotate = try_rotate
        self._try_downscale = try_downscale
        self._try_invert = try_invert
        self._try_denoise = try_denoise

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
            poly = (
                (int(p.top_left.x) + ox, int(p.top_left.y) + oy),
                (int(p.top_right.x) + ox, int(p.top_right.y) + oy),
                (int(p.bottom_right.x) + ox, int(p.bottom_right.y) + oy),
                (int(p.bottom_left.x) + ox, int(p.bottom_left.y) + oy),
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
