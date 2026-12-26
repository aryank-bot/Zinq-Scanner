from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .types import CameraConfig

FOCUS_MAX = 1023
_FALLBACK_SIZES = ((1920, 1080), (1280, 720))


def build_csi_pipeline(cfg: CameraConfig) -> str:
    """Build an NVIDIA Argus GStreamer pipeline for Jetson CSI cameras."""
    return (
        f"nvarguscamerasrc sensor-id={cfg.device} ! "
        f"video/x-raw(memory:NVMM), width={cfg.width}, height={cfg.height}, "
        f"format=NV12, framerate={cfg.fps}/1 ! "
        f"nvvidconv flip-method={cfg.flip_method} ! "
        f"video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"appsink drop=1 max-buffers=1 sync=false"
    )


def _normalize_device(device: int | str) -> int | str:
    return int(device) if isinstance(device, int) or str(device).isdigit() else str(device)


def list_usb_cameras() -> List[Dict[str, Any]]:
    """Return the connected cameras as {"device": index, "name": label}, in index order.

    Cameras of the same model get a number that follows their USB port, not their index.
    """
    from cv2_enumerate_cameras import enumerate_cameras

    # Must be the API that _open_usb_capture uses, because each one has its own index order.
    backend = {"win32": cv2.CAP_MSMF, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_V4L2)
    found = list(enumerate_cameras(backend))
    totals = Counter(cam.name for cam in found)
    seen: Counter[str] = Counter()
    labels = {}
    for cam in sorted(found, key=lambda c: str(c.path)):
        seen[cam.name] += 1
        labels[cam.index] = f"{cam.name} ({seen[cam.name]})" if totals[cam.name] > 1 else cam.name
    return [{"device": index, "name": labels[index]} for index in sorted(labels)]


def _apply_windows_dshow_focus(
    device: int | str,
    autofocus: bool,
    focus: Optional[int] = None,
    settle_frames: int = 10,
) -> Dict[str, Any]:
    """Use DirectShow briefly to engage/update UVC hardware focus on Windows.

    MSMF streams true 30fps MJPG at 1080p (avoiding DSHOW's 5fps YUY2 rolling-shutter
    jello), while DSHOW properly exposes UVC autofocus/focus controls whose state
    persists in the camera firmware when MSMF opens immediately afterward.
    """
    state: Dict[str, Any] = {
        "supported": False,
        "autofocus": autofocus,
        "focus": int(focus) if focus is not None else 128,
        "min": 0,
        "max": FOCUS_MAX,
    }
    cap = cv2.VideoCapture(_normalize_device(device), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return state
    try:
        af_probe = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        f_probe = cap.get(cv2.CAP_PROP_FOCUS)
        supported = (af_probe >= 0) or (f_probe >= 0)
        state["supported"] = supported
        if supported:
            if autofocus:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            else:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                if focus is not None:
                    cap.set(cv2.CAP_PROP_FOCUS, max(0, min(FOCUS_MAX, int(focus))))
            for _ in range(max(1, settle_frames)):
                cap.read()
                time.sleep(0.03)
            af_after = cap.get(cv2.CAP_PROP_AUTOFOCUS)
            f_after = cap.get(cv2.CAP_PROP_FOCUS)
            if af_after >= 0:
                state["autofocus"] = bool(round(af_after))
            if f_after >= 0:
                state["focus"] = max(0, min(FOCUS_MAX, int(round(f_after))))
    finally:
        cap.release()
    return state


def _open_usb_capture(cfg: CameraConfig) -> cv2.VideoCapture:
    device = _normalize_device(cfg.device)
    cap: Optional[cv2.VideoCapture] = None

    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(device)
    elif sys.platform == "win32":
        cap = cv2.VideoCapture(device, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(device)
    else:
        cap = cv2.VideoCapture(device)

    if cap.isOpened():
        if sys.platform.startswith("linux") or sys.platform == "win32":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)

        want_w, want_h = cfg.width, cfg.height
        for next_w, next_h in _FALLBACK_SIZES:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if actual_w >= want_w and actual_h >= want_h:
                break
            if next_w >= want_w:
                continue
            want_w, want_h = next_w, next_h
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)

        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if sys.platform != "win32":
            if cfg.autofocus:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            else:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                if cfg.focus is not None:
                    cap.set(cv2.CAP_PROP_FOCUS, int(cfg.focus))

    return cap


class ThreadedCamera:
    """Low-latency latest-frame camera grabber for USB (cross-platform) and Jetson CSI."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._actual_width: int = cfg.width
        self._actual_height: int = cfg.height
        self._actual_fps: float = float(cfg.fps)

        self._focus_lock = threading.Lock()
        self._pending_focus: Optional[Tuple[bool, Optional[int]]] = None
        self._focus_applied = threading.Event()
        self._focus_supported: bool = False
        self._autofocus: bool = cfg.autofocus
        self._focus_value: int = int(cfg.focus) if cfg.focus is not None else 128

    @property
    def actual_size(self) -> Tuple[int, int]:
        return self._actual_width, self._actual_height

    @property
    def actual_fps(self) -> float:
        return self._actual_fps

    def get_focus_state(self) -> Dict[str, Any]:
        with self._focus_lock:
            return {
                "supported": self._focus_supported,
                "autofocus": self._autofocus,
                "focus": self._focus_value,
                "min": 0,
                "max": FOCUS_MAX,
            }

    def set_focus(self, autofocus: bool, focus: Optional[int] = None) -> Dict[str, Any]:
        """Queue a focus update to be applied safely on the camera capture thread."""
        clamped = None if focus is None else max(0, min(FOCUS_MAX, int(focus)))
        with self._focus_lock:
            self._pending_focus = (bool(autofocus), clamped)
            self._focus_applied.clear()
        if self._thread and self._thread.is_alive():
            self._focus_applied.wait(timeout=3.0)
        return self.get_focus_state()

    def _store_focus_state(self, state: Dict[str, Any]) -> None:
        with self._focus_lock:
            self._focus_supported = bool(state.get("supported", False))
            self._autofocus = bool(state.get("autofocus", self._autofocus))
            if state.get("focus") is not None:
                self._focus_value = max(0, min(FOCUS_MAX, int(state["focus"])))

    def _read_focus_from_cap(self) -> None:
        if self._cap is None:
            return
        af_val = self._cap.get(cv2.CAP_PROP_AUTOFOCUS)
        f_val = self._cap.get(cv2.CAP_PROP_FOCUS)
        supported = (af_val >= 0) or (f_val >= 0)
        with self._focus_lock:
            self._focus_supported = supported
            if af_val >= 0:
                self._autofocus = bool(round(af_val))
            if f_val >= 0:
                self._focus_value = max(0, min(FOCUS_MAX, int(round(f_val))))

    def _apply_pending_focus(self) -> None:
        with self._focus_lock:
            pending = self._pending_focus
            self._pending_focus = None
        if pending is None or self._cap is None:
            return
        autofocus, focus_val = pending
        if sys.platform == "win32" and self._cfg.kind == "usb":
            self._cap.release()
            self._cap = None
            state = _apply_windows_dshow_focus(
                self._cfg.device,
                autofocus=autofocus,
                focus=focus_val,
                settle_frames=10 if autofocus else 5,
            )
            self._store_focus_state(state)
            self._cap = _open_usb_capture(self._cfg)
        else:
            if autofocus:
                self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            else:
                self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                if focus_val is not None:
                    self._cap.set(cv2.CAP_PROP_FOCUS, focus_val)
            with self._focus_lock:
                self._autofocus = autofocus
                if focus_val is not None:
                    self._focus_value = focus_val
            self._read_focus_from_cap()
        self._focus_applied.set()

    def start(self) -> None:
        if self._cfg.kind == "csi":
            self._cap = cv2.VideoCapture(build_csi_pipeline(self._cfg), cv2.CAP_GSTREAMER)
        elif self._cfg.kind == "gstreamer":
            self._cap = cv2.VideoCapture(str(self._cfg.device), cv2.CAP_GSTREAMER)
        else:
            if sys.platform == "win32":
                state = _apply_windows_dshow_focus(
                    self._cfg.device,
                    autofocus=self._cfg.autofocus,
                    focus=self._cfg.focus,
                    settle_frames=6 if self._cfg.autofocus else 3,
                )
                self._store_focus_state(state)
            self._cap = _open_usb_capture(self._cfg)

        if not self._cap or not self._cap.isOpened():
            raise RuntimeError(
                f"Failed to open {self._cfg.kind} camera ({self._cfg.device}). "
                "Check that the camera is connected and not in use by another app."
            )

        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if w > 0 and h > 0:
            self._actual_width, self._actual_height = w, h
        if fps > 0:
            self._actual_fps = round(fps, 1)
        if sys.platform != "win32" or self._cfg.kind != "usb":
            self._read_focus_from_cap()

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="jetson-camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._pending_focus is not None:
                self._apply_pending_focus()
            if self._cap is None or not self._cap.isOpened():
                time.sleep(0.02)
                continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._frame_ts = time.monotonic()
            self._new_frame.set()

    def read_latest(self, timeout: float = 1.0) -> Optional[Tuple[np.ndarray, float]]:
        """Wait for and return the newest frame and its monotonic timestamp.

        Treat the frame as read-only: it is not copied, because copying 24 MB per 4K
        frame costs about a quarter of the preview frame rate.
        """
        if not self._new_frame.wait(timeout=timeout):
            return None
        with self._lock:
            self._new_frame.clear()
            if self._frame is None:
                return None
            return self._frame, self._frame_ts

    def stop(self) -> None:
        self._stop.set()
        self._new_frame.set()
        self._focus_applied.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
