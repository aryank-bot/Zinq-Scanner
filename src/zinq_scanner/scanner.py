from __future__ import annotations

import signal
import threading
import time
from dataclasses import replace
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .camera import ThreadedCamera
from .decoder import Decoder, ZxingDecoder
from .dedup import ScanGate
from .overlay import OverlayRenderer, format_scan_banner
from .storage import ScanRepository
from .types import RawDetection, ScanEvent, ScannerConfig

ScanCallback = Callable[[ScanEvent], None]


def center_crop_box(width: int, height: int, zoom: float) -> Tuple[int, int, int, int]:
    """Return the centered (x0, y0, x1, y1) region that a digital zoom factor shows."""
    crop_w, crop_h = int(width / zoom), int(height / zoom)
    x0, y0 = (width - crop_w) // 2, (height - crop_h) // 2
    return x0, y0, x0 + crop_w, y0 + crop_h


class BarcodeScanner:
    """Reusable live barcode and QR code scanner SDK for laptops and Jetson Orin Nano."""

    def __init__(
        self,
        config: Optional[ScannerConfig] = None,
        decoder: Optional[Decoder] = None,
    ) -> None:
        self.config = config or ScannerConfig()
        self._camera = ThreadedCamera(self.config.camera)
        self._decoder: Decoder = decoder or ZxingDecoder(
            formats=self.config.formats,
            roi=self.config.roi,
            try_rotate=self.config.try_rotate,
            try_downscale=self.config.try_downscale,
            try_invert=self.config.try_invert,
            try_denoise=self.config.try_denoise,
            long_range=self.config.long_range,
            workers=self.config.decode_workers,
        )
        self._gate = ScanGate(
            confirm_frames_1d=self.config.confirm_frames_1d,
            confirm_frames_2d=self.config.confirm_frames_2d,
            confirm_window_sec=self.config.confirm_window_sec,
            cooldown_sec=self.config.cooldown_sec,
            require_absence_sec=self.config.require_absence_sec,
        )
        self.repo = ScanRepository(self.config)
        self.overlay = OverlayRenderer(banner_duration_sec=self.config.banner_duration_sec)
        self._callbacks: List[ScanCallback] = []
        self._stop = threading.Event()
        self._started = False
        self._scan_count = 0
        self.zoom: float = 1.0

    def on_scan(self, callback: ScanCallback) -> ScanCallback:
        """Decorator/method to register a callback invoked on each confirmed ScanEvent."""
        self._callbacks.append(callback)
        return callback

    def start(self) -> None:
        if not self._started:
            self._camera.start()
            self._started = True

    def close(self) -> None:
        self.stop()
        if self._started:
            self._camera.stop()
            self._started = False
        close_decoder = getattr(self._decoder, "close", None)
        if close_decoder is not None:
            close_decoder()
        self.repo.close()

    def __enter__(self) -> "BarcodeScanner":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def stop(self) -> None:
        self._stop.set()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        now: Optional[float] = None,
    ) -> Tuple[List[RawDetection], List[ScanEvent]]:
        """Decode one frame, apply confirmation/cooldown gating, persist matches, and dispatch callbacks."""
        ts = time.monotonic() if now is None else now
        detections = self._decode(frame_bgr)
        events: List[ScanEvent] = []
        for det in detections:
            ok, digest = self._gate.should_emit(det, ts)
            if not ok:
                continue
            event = self.repo.persist_async(det, digest, frame_bgr)
            self._scan_count += 1
            self.overlay.notify_scan(event, now=ts)
            for cb in self._callbacks:
                cb(event)
            events.append(event)
        return detections, events

    def _decode(self, frame_bgr: np.ndarray) -> List[RawDetection]:
        zoom = self.zoom
        if zoom <= 1.0:
            return self._decoder.decode(frame_bgr)
        x0, y0, x1, y1 = center_crop_box(frame_bgr.shape[1], frame_bgr.shape[0], zoom)
        return [
            replace(det, polygon=tuple((x + x0, y + y0) for x, y in det.polygon))
            for det in self._decoder.decode(frame_bgr[y0:y1, x0:x1])
        ]

    def iter_scans(self) -> Iterator[ScanEvent]:
        """Yield ScanEvent objects in real time as barcodes/QR codes are scanned."""
        if not self._started:
            self.start()
        self._stop.clear()
        while not self._stop.is_set():
            sample = self._camera.read_latest(timeout=0.5)
            if sample is None:
                continue
            frame, ts = sample
            _, events = self.process_frame(frame, now=ts)
            for event in events:
                yield event

    def run_live(
        self,
        headless: bool = False,
        print_to_terminal: bool = True,
    ) -> int:
        """Run the live camera scanner with optional OpenCV preview window and overlays."""
        if not self._started:
            self.start()
        self._stop.clear()

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_signal(_signum: int, _frame: object) -> None:
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)

        try:
            while not self._stop.is_set():
                sample = self._camera.read_latest(timeout=0.5)
                if sample is None:
                    if not headless:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27):
                            self.stop()
                    continue

                frame, ts = sample
                detections, events = self.process_frame(frame, now=ts)

                if print_to_terminal:
                    for event in events:
                        banner = format_scan_banner(event.symbology, event.payload)
                        print(f"[SCAN #{self._scan_count}] {banner}", flush=True)
                        if event.full_image_path:
                            print(f"    full: {event.full_image_path}", flush=True)
                        if event.crop_image_path:
                            print(f"    crop: {event.crop_image_path}", flush=True)

                if not headless:
                    annotated = self.overlay.draw(
                        frame,
                        detections,
                        now=ts,
                        roi=self.config.roi,
                        scan_count=self._scan_count,
                    )
                    cv2.imshow(self.config.window_title, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        self.stop()
                    elif cv2.getWindowProperty(self.config.window_title, cv2.WND_PROP_VISIBLE) < 1:
                        self.stop()
        finally:
            if not headless:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)

        return self._scan_count

    def run_forever(self) -> None:
        """Blocking headless mode that dispatches to registered on_scan callbacks."""
        self.run_live(headless=True, print_to_terminal=False)
