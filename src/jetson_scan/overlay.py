from __future__ import annotations

import time
from typing import Optional, Sequence

import cv2
import numpy as np

from .types import ROI, RawDetection, ScanEvent

_QR_SYMBOLOGIES = frozenset(
    {"QRCode", "QRCodeModel1", "QRCodeModel2", "MicroQRCode", "RMQRCode"}
)

# BGR colors
GREEN = (0, 255, 0)
DARK_GREEN = (24, 96, 28)
WHITE = (255, 255, 255)
DARK_BG = (24, 24, 24)
MUTED_WHITE = (220, 220, 220)


def format_scan_banner(symbology: str, payload: str, max_len: int = 80) -> str:
    """Format the on-screen and terminal scan confirmation banner."""
    clean_payload = " ".join(payload.splitlines()).strip()
    if len(clean_payload) > max_len:
        clean_payload = clean_payload[: max_len - 3] + "..."
    if symbology in _QR_SYMBOLOGIES:
        return f"QR SCANNED: {clean_payload}"
    return f"{symbology.upper()} SCANNED: {clean_payload}"


class OverlayRenderer:
    """Draws real-time green detection boxes and timed scan confirmation banners."""

    def __init__(self, banner_duration_sec: float = 2.5) -> None:
        self.banner_duration_sec = max(0.0, banner_duration_sec)
        self._banner_text: Optional[str] = None
        self._banner_until: float = 0.0

    def notify_scan(self, event: ScanEvent, now: Optional[float] = None) -> str:
        """Record a newly confirmed scan so its banner is displayed for `banner_duration_sec`."""
        ts = time.monotonic() if now is None else now
        text = format_scan_banner(event.symbology, event.payload)
        self._banner_text = text
        self._banner_until = ts + self.banner_duration_sec
        return text

    def active_banner(self, now: Optional[float] = None) -> Optional[str]:
        ts = time.monotonic() if now is None else now
        if self._banner_text is not None and ts <= self._banner_until:
            return self._banner_text
        return None

    def draw(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[RawDetection],
        now: Optional[float] = None,
        roi: Optional[ROI] = None,
        scan_count: Optional[int] = None,
    ) -> np.ndarray:
        """Render green bounding polygons, active scan banner, and status footer onto a copy."""
        if frame_bgr.ndim == 2:
            canvas = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        else:
            canvas = frame_bgr.copy()

        h, w = canvas.shape[:2]
        if h == 0 or w == 0:
            return canvas

        if roi is not None:
            self._draw_roi_guides(canvas, roi)

        for det in detections:
            self._draw_detection(canvas, det)

        banner = self.active_banner(now=now)
        if banner:
            self._draw_banner(canvas, banner)

        if scan_count is not None:
            self._draw_footer(canvas, scan_count)

        return canvas

    @staticmethod
    def _draw_detection(canvas: np.ndarray, det: RawDetection) -> None:
        h, w = canvas.shape[:2]
        pts = np.array(
            [[max(0, min(w - 1, x)), max(0, min(h - 1, y))] for x, y in det.polygon],
            dtype=np.int32,
        )
        if pts.shape[0] < 3:
            return

        # Green polygon outline
        cv2.polylines(canvas, [pts.reshape((-1, 1, 2))], isClosed=True, color=GREEN, thickness=3)

        # Corner accents
        for x, y in pts:
            cv2.circle(canvas, (int(x), int(y)), radius=4, color=GREEN, thickness=-1)

        # Compact tag above bounding box
        label_prefix = "QR" if det.symbology in _QR_SYMBOLOGIES else det.symbology
        snippet = " ".join(det.payload.splitlines()).strip()
        if len(snippet) > 36:
            snippet = snippet[:33] + "..."
        label = f"{label_prefix}: {snippet}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        x_min = int(np.min(pts[:, 0]))
        y_min = int(np.min(pts[:, 1]))
        box_x0 = max(0, min(w - tw - 12, x_min))
        box_y1 = max(th + baseline + 8, y_min - 6)
        box_y0 = max(0, box_y1 - th - baseline - 8)

        cv2.rectangle(canvas, (box_x0, box_y0), (min(w - 1, box_x0 + tw + 10), box_y1), DARK_GREEN, -1)
        cv2.rectangle(canvas, (box_x0, box_y0), (min(w - 1, box_x0 + tw + 10), box_y1), GREEN, 1)
        cv2.putText(
            canvas,
            label,
            (box_x0 + 5, box_y1 - baseline - 4),
            font,
            font_scale,
            WHITE,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_banner(canvas: np.ndarray, text: str) -> None:
        h, w = canvas.shape[:2]
        banner_h = min(max(48, int(h * 0.11)), 76)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), DARK_GREEN, -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.line(canvas, (0, banner_h), (w, banner_h), GREEN, 3)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        max_text_w = max(40, w - 32)
        if tw > max_text_w:
            font_scale = max(0.45, font_scale * (max_text_w / tw))
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)

        text_x = 16
        text_y = (banner_h + th) // 2
        cv2.putText(canvas, text, (text_x, text_y), font, font_scale, WHITE, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_roi_guides(canvas: np.ndarray, roi: ROI) -> None:
        h, w = canvas.shape[:2]
        rx, ry, rw, rh = roi
        x0, y0 = int(rx * w), int(ry * h)
        x1, y1 = int((rx + rw) * w), int((ry + rh) * h)
        arm = max(14, min(x1 - x0, y1 - y0) // 8)
        color = (160, 230, 160)
        for cx, cy, dx, dy in (
            (x0, y0, arm, arm),
            (x1, y0, -arm, arm),
            (x0, y1, arm, -arm),
            (x1, y1, -arm, -arm),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx, cy), color, 2)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), color, 2)

    @staticmethod
    def _draw_footer(canvas: np.ndarray, scan_count: int) -> None:
        h, w = canvas.shape[:2]
        footer_h = 30
        if h <= footer_h + 40:
            return
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, h - footer_h), (w, h), DARK_BG, -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
        text = f"Scans saved: {scan_count}  |  Press 'q' or Esc to quit"
        cv2.putText(
            canvas,
            text,
            (12, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            MUTED_WHITE,
            1,
            cv2.LINE_AA,
        )
