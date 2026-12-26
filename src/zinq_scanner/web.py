from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Sequence, Set

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .camera import FOCUS_MAX, list_usb_cameras
from .overlay import format_scan_banner
from .scanner import BarcodeScanner, center_crop_box
from .storage import ScanRepository
from .types import CameraConfig, RawDetection, ScanEvent, ScannerConfig

STATIC_DIR = Path(__file__).resolve().parent / "static"
PREVIEW_SIZE = (1920, 1080)
# Boxes stay up until the next decode replaces them; this caps them if decoding stalls.
DETECTION_HOLD_SEC = 0.7


def _render_preview(
    frame: np.ndarray, detections: Sequence[RawDetection], zoom: float
) -> tuple[np.ndarray, List[RawDetection]]:
    """Crop to the zoomed view, shrink to preview size, and move detections to match."""
    x0, y0, x1, y1 = center_crop_box(frame.shape[1], frame.shape[0], zoom)
    view = frame[y0:y1, x0:x1]
    scale = min(1.0, PREVIEW_SIZE[0] / view.shape[1], PREVIEW_SIZE[1] / view.shape[0])
    if scale < 1.0:
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    moved = [
        replace(det, polygon=tuple((int((x - x0) * scale), int((y - y0) * scale)) for x, y in det.polygon))
        for det in detections
    ]
    return view, moved


def _serialize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    scan_uuid = str(row["scan_uuid"])
    symbology = str(row["symbology"])
    payload = str(row["payload"])
    crop_path = row.get("crop_image_path")
    full_path = row.get("full_image_path")
    has_crop = bool(crop_path and Path(crop_path).exists())
    has_full = bool(full_path and Path(full_path).exists())
    return {
        "id": row.get("id"),
        "scan_uuid": scan_uuid,
        "captured_at_utc": row["captured_at_utc"],
        "symbology": symbology,
        "payload": payload,
        "rotation_deg": row.get("rotation_deg", 0),
        "sharpness": round(float(row.get("sharpness", 0.0)), 1),
        "camera_id": row.get("camera_id", "cam-0"),
        "banner": format_scan_banner(symbology, payload),
        "has_crop": has_crop,
        "has_full": has_full,
        "crop_url": f"/api/scans/{scan_uuid}/crop" if (has_crop or has_full) else None,
        "full_url": f"/api/scans/{scan_uuid}/full" if has_full else None,
    }


def _render_status_frame(title: str, subtitle: str, width: int = 1280, height: int = 720) -> bytes:
    canvas = np.full((height, width, 3), (18, 18, 22), dtype=np.uint8)
    cv2.rectangle(canvas, (36, 36), (width - 36, height - 36), (48, 48, 56), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw1, th1), _ = cv2.getTextSize(title, font, 1.0, 2)
    cv2.putText(
        canvas,
        title,
        (max(48, (width - tw1) // 2), height // 2 - 14),
        font,
        1.0,
        (235, 235, 240),
        2,
        cv2.LINE_AA,
    )

    if len(subtitle) > 90:
        subtitle = subtitle[:87] + "..."
    (tw2, _), _ = cv2.getTextSize(subtitle, font, 0.62, 1)
    cv2.putText(
        canvas,
        subtitle,
        (max(48, (width - tw2) // 2), height // 2 + 30),
        font,
        0.62,
        (150, 150, 165),
        1,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class LiveWebScanner:
    """Manages a live BarcodeScanner, MJPEG frame buffer, and SSE scan event fan-out."""

    def __init__(self, config: ScannerConfig, auto_start_camera: bool = True) -> None:
        self._base_config = config
        self._current_config = config
        self._auto_start_camera = auto_start_camera
        self._zoom: float = 1.0
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes = _render_status_frame(
            "Starting camera...",
            f"Opening {config.camera.kind} camera {config.camera.device}",
        )
        self._frame_seq: int = 0

        self._scanner: Optional[BarcodeScanner] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._decode_thread: Optional[threading.Thread] = None
        self._decode_lock = threading.Lock()
        self._decode_event = threading.Event()
        self._decode_frame: Optional[tuple[np.ndarray, float]] = None
        self._latest_detections: List[Any] = []
        self._latest_detections_ts: float = 0.0
        self._decode_interval: float = 0.0
        self._running: bool = False
        self._error: Optional[str] = None

        # Standalone repository for reads/searches even if the camera is closed or unavailable.
        self._read_repo = ScanRepository(config)

        # SSE subscribers: (asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]])
        self._subs_lock = threading.Lock()
        self._subscribers: Set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = set()

    def start(self) -> None:
        if self._auto_start_camera:
            self.switch_camera(self._current_config.camera.device)

    def stop(self) -> None:
        with self._lock:
            self._stop_active_locked()
        self._read_repo.close()

    def _stop_active_locked(self) -> None:
        self._stop_event.set()
        self._decode_event.set()
        if self._scanner is not None:
            self._scanner.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        if self._decode_thread is not None and self._decode_thread.is_alive():
            self._decode_thread.join(timeout=2.5)
        self._decode_thread = None
        with self._decode_lock:
            self._decode_frame = None
            self._latest_detections = []
            self._latest_detections_ts = 0.0
            self._decode_interval = 0.0
        if self._scanner is not None:
            try:
                self._scanner.close()
            except Exception:
                pass
            self._scanner = None
        self._running = False

    def list_cameras(self) -> List[Dict[str, Any]]:
        return list_usb_cameras() if self._base_config.camera.kind == "usb" else []

    def switch_camera(self, device: int | str) -> Dict[str, Any]:
        with self._lock:
            self._stop_active_locked()

            cameras = self.list_cameras()
            if len(cameras) == 1 and isinstance(device, int):
                device = cameras[0]["device"]

            cam_cfg = replace(self._base_config.camera, device=device)
            new_cfg = replace(
                self._base_config,
                camera=cam_cfg,
                camera_id=f"cam-{device}",
            )
            self._current_config = new_cfg
            self._error = None

            scanner = BarcodeScanner(new_cfg)
            scanner.zoom = self._zoom
            scanner.on_scan(self._handle_scan_event)

            try:
                scanner.start()
            except Exception as exc:
                try:
                    scanner.close()
                except Exception:
                    pass
                self._error = str(exc)
                self._running = False
                self._publish_jpeg(
                    _render_status_frame(
                        f"Camera {device} unavailable",
                        self._error,
                    )
                )
                status = self._status_dict_locked()
                self._broadcast({"type": "status", "data": status})
                return status

            self._scanner = scanner
            self._running = True
            self._stop_event.clear()
            self._decode_event.clear()
            self._decode_thread = threading.Thread(
                target=self._decode_loop,
                args=(scanner,),
                name="zinq-web-decode",
                daemon=True,
            )
            self._decode_thread.start()
            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(scanner,),
                name="zinq-web-stream",
                daemon=True,
            )
            self._thread.start()
            status = self._status_dict_locked()

        self._broadcast({"type": "status", "data": status})
        return status

    def _handle_scan_event(self, event: ScanEvent) -> None:
        # Flush the async JPEG + SQLite commit on a short helper thread so thumbnails
        # and DB rows are guaranteed ready before the frontend receives the SSE event.
        scanner = self._scanner

        def _flush_and_notify() -> None:
            if scanner is not None:
                try:
                    scanner.repo.flush()
                except Exception:
                    pass
            row = self._read_repo.get_by_uuid(event.scan_uuid)
            if row is not None:
                item = _serialize_row(row)
            else:
                item = {
                    "scan_uuid": event.scan_uuid,
                    "captured_at_utc": event.captured_at.isoformat(),
                    "symbology": event.symbology,
                    "payload": event.payload,
                    "rotation_deg": event.rotation_deg,
                    "sharpness": round(event.sharpness, 1),
                    "camera_id": event.camera_id,
                    "banner": format_scan_banner(event.symbology, event.payload),
                    "has_crop": event.crop_image_path is not None,
                    "has_full": event.full_image_path is not None,
                    "crop_url": f"/api/scans/{event.scan_uuid}/crop",
                    "full_url": f"/api/scans/{event.scan_uuid}/full",
                }
            self._broadcast(
                {
                    "type": "scan",
                    "data": {
                        "scan": item,
                        "total": self._read_repo.count(),
                    },
                }
            )

        threading.Thread(target=_flush_and_notify, name="scanbot-sse-notify", daemon=True).start()

    def _decode_loop(self, scanner: BarcodeScanner) -> None:
        while not self._stop_event.is_set():
            if not self._decode_event.wait(timeout=0.4):
                continue
            with self._decode_lock:
                self._decode_event.clear()
                item = self._decode_frame
                self._decode_frame = None
            if item is None:
                continue
            frame, ts = item
            try:
                detections, _ = scanner.process_frame(frame, now=ts)
                with self._decode_lock:
                    done = time.monotonic()
                    if self._latest_detections_ts:
                        interval = done - self._latest_detections_ts
                        self._decode_interval += ((interval - self._decode_interval) * 0.1) if self._decode_interval else interval
                    self._latest_detections = detections
                    self._latest_detections_ts = done
            except Exception as exc:
                print(f"[zinq-web] decode error: {exc}", flush=True)

    def _capture_loop(self, scanner: BarcodeScanner) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        while not self._stop_event.is_set():
            sample = scanner._camera.read_latest(timeout=0.4)
            if sample is None:
                continue
            frame, ts = sample
            try:
                with self._decode_lock:
                    self._decode_frame = (frame, ts)
                    self._decode_event.set()
                    if time.monotonic() - self._latest_detections_ts <= DETECTION_HOLD_SEC:
                        detections = list(self._latest_detections)
                    else:
                        detections = []
                view, detections = _render_preview(frame, detections, scanner.zoom)
                if detections or scanner.overlay.active_banner(now=ts) or scanner.config.roi is not None:
                    annotated = scanner.overlay.draw(
                        view,
                        detections,
                        now=ts,
                        roi=scanner.config.roi,
                        scan_count=None,
                    )
                else:
                    annotated = view
                ok, buf = cv2.imencode(".jpg", annotated, encode_params)
                if ok:
                    self._publish_jpeg(buf.tobytes())
            except Exception as exc:
                print(f"[zinq-web] stream frame error: {exc}", flush=True)

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def wait_next_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=100)
        with self._subs_lock:
            self._subscribers.add((loop, queue))
        return loop, queue

    def unsubscribe(self, sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]) -> None:
        with self._subs_lock:
            self._subscribers.discard(sub)

    def _broadcast(self, message: Dict[str, Any]) -> None:
        with self._subs_lock:
            subs = list(self._subscribers)
        for loop, queue in subs:
            if loop.is_closed():
                continue

            def _enqueue(q: asyncio.Queue[Dict[str, Any]] = queue, msg: Dict[str, Any] = message) -> None:
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_enqueue)

    def _status_dict_locked(self) -> Dict[str, Any]:
        cam = self._current_config.camera
        width, height = cam.width, cam.height
        fps: float = float(cam.fps)
        focus_state: Dict[str, Any] = {
            "supported": False,
            "autofocus": cam.autofocus,
            "focus": cam.focus if cam.focus is not None else 128,
            "min": 0,
            "max": FOCUS_MAX,
        }
        if self._scanner is not None and self._running:
            width, height = self._scanner._camera.actual_size
            fps = self._scanner._camera.actual_fps
            focus_state = self._scanner._camera.get_focus_state()
        return {
            "running": self._running,
            "device": cam.device,
            "kind": cam.kind,
            "width": width,
            "height": height,
            "fps": fps,
            "decode_fps": round(1.0 / self._decode_interval, 1) if self._decode_interval else 0.0,
            "cooldown_sec": self._current_config.cooldown_sec,
            "error": self._error,
            "total_scans": self._read_repo.count(),
            "focus": focus_state,
            "zoom": self._zoom,
        }

    def set_focus(self, autofocus: bool, focus: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if self._scanner is None or not self._running:
                return self._status_dict_locked()
            self._scanner._camera.set_focus(autofocus=autofocus, focus=focus)
            status = self._status_dict_locked()
        self._broadcast({"type": "status", "data": status})
        return status

    def set_zoom(self, zoom: float) -> Dict[str, Any]:
        with self._lock:
            self._zoom = zoom
            if self._scanner is not None:
                self._scanner.zoom = zoom
            status = self._status_dict_locked()
        self._broadcast({"type": "status", "data": status})
        return status

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_dict_locked()

    def list_scans(self, query: str = "", limit: int = 100) -> Dict[str, Any]:
        q = query.strip()
        rows = self._read_repo.search(q, limit=limit) if q else self._read_repo.list_recent(limit=limit)
        return {
            "total": self._read_repo.count(),
            "count": len(rows),
            "query": q,
            "scans": [_serialize_row(r) for r in rows],
        }

    def get_scan_image_path(self, scan_uuid: str, kind: str) -> Optional[Path]:
        row = self._read_repo.get_by_uuid(scan_uuid)
        if row is None:
            return None
        if kind == "crop":
            candidates = [row.get("crop_image_path"), row.get("full_image_path")]
        else:
            candidates = [row.get("full_image_path")]
        for raw in candidates:
            if raw:
                p = Path(raw)
                if p.exists():
                    return p
        return None


class CameraSwitchRequest(BaseModel):
    device: int | str = 0


class FocusRequest(BaseModel):
    autofocus: bool = True
    focus: Optional[int] = None


class ZoomRequest(BaseModel):
    zoom: Literal[1, 2, 3] = 1


def create_app(
    config: Optional[ScannerConfig] = None,
    auto_start_camera: bool = True,
) -> FastAPI:
    cfg = config or ScannerConfig()
    manager = LiveWebScanner(cfg, auto_start_camera=auto_start_camera)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        manager.start()
        try:
            yield
        finally:
            manager.stop()

    app = FastAPI(title="Zinq Scanner", version="0.1.0", lifespan=lifespan)
    app.state.scanner_manager = manager

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        async def _frame_generator() -> AsyncIterator[bytes]:
            last_seq = -1
            while True:
                seq, jpeg = await asyncio.to_thread(manager.wait_next_frame, last_seq, 1.0)
                last_seq = seq
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )

        return StreamingResponse(
            _frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/events")
    async def sse_events() -> StreamingResponse:
        sub = manager.subscribe()
        _, queue = sub

        async def _event_stream() -> AsyncIterator[str]:
            try:
                status_payload = json.dumps(manager.get_status())
                yield f"event: status\ndata: {status_payload}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                        event_type = msg.get("type", "message")
                        data = json.dumps(msg.get("data", {}))
                        yield f"event: {event_type}\ndata: {data}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                manager.unsubscribe(sub)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/scans")
    async def get_scans(
        q: str = Query(default="", description="Optional search query"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        return manager.list_scans(query=q, limit=limit)

    @app.get("/api/scans/{scan_uuid}/crop")
    async def get_scan_crop(scan_uuid: str) -> FileResponse:
        path = manager.get_scan_image_path(scan_uuid, kind="crop")
        if path is None:
            raise HTTPException(status_code=404, detail="Crop image not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/scans/{scan_uuid}/full")
    async def get_scan_full(scan_uuid: str) -> FileResponse:
        path = manager.get_scan_image_path(scan_uuid, kind="full")
        if path is None:
            raise HTTPException(status_code=404, detail="Full image not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/status")
    async def get_status() -> Dict[str, Any]:
        return manager.get_status()

    @app.get("/api/cameras")
    async def get_cameras() -> Dict[str, Any]:
        return {"cameras": await asyncio.to_thread(manager.list_cameras)}

    @app.post("/api/camera")
    async def switch_camera(req: CameraSwitchRequest) -> Dict[str, Any]:
        return await asyncio.to_thread(manager.switch_camera, req.device)

    @app.get("/api/focus")
    async def get_focus() -> Dict[str, Any]:
        return manager.get_status()["focus"]

    @app.post("/api/focus")
    async def update_focus(req: FocusRequest) -> Dict[str, Any]:
        return await asyncio.to_thread(manager.set_focus, req.autofocus, req.focus)

    @app.post("/api/zoom")
    async def update_zoom(req: ZoomRequest) -> Dict[str, Any]:
        return await asyncio.to_thread(manager.set_zoom, float(req.zoom))

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zinq Scanner Live Web App")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--camera-kind",
        choices=("usb", "csi", "gstreamer"),
        default="usb",
        help="Camera source type (default: usb)",
    )
    parser.add_argument("--device", default="0", help="Camera index or GStreamer pipeline (default: 0)")
    parser.add_argument("--width", type=int, default=None, help="Capture width (default: 3840, or 1920 for csi)")
    parser.add_argument("--height", type=int, default=None, help="Capture height (default: 2160, or 1080 for csi)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--flip-method", type=int, default=0, help="Jetson CSI flip method")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Duplicate cooldown seconds (default: 4.0)")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for scans.db and captures")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    import uvicorn

    args = build_parser().parse_args(argv)
    device: int | str = int(args.device) if str(args.device).isdigit() else args.device
    # Argus rejects sizes a CSI sensor lacks instead of falling back like UVC does.
    default_w, default_h = (1920, 1080) if args.camera_kind == "csi" else (3840, 2160)
    cfg = ScannerConfig(
        camera=CameraConfig(
            kind=args.camera_kind,
            device=device,
            width=args.width or default_w,
            height=args.height or default_h,
            fps=args.fps,
            flip_method=args.flip_method,
        ),
        cooldown_sec=args.cooldown,
        data_dir=args.data_dir,
    )
    # The decoder runs its own threads; OpenCV's default of one per CPU on top of them
    # burns about a core on a 4-core laptop without raising the frame rate.
    cv2.setNumThreads(2)
    app = create_app(cfg, auto_start_camera=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
