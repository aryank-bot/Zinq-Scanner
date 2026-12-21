from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .scanner import BarcodeScanner
from .storage import ScanRepository
from .types import CameraConfig, ScannerConfig


def _parse_camera_device(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jetson-scan",
        description="Live USB/CSI barcode & QR code scanner with SQLite indexing.",
    )
    sub = parser.add_subparsers(dest="command")

    # run subcommand
    p_run = sub.add_parser("run", help="Start the live camera barcode/QR scanner.")
    p_run.add_argument(
        "--camera",
        default="0",
        help="Camera index (e.g. 0, 1), device path, or GStreamer pipeline (default: 0).",
    )
    p_run.add_argument(
        "--camera-type",
        choices=("usb", "csi", "gstreamer"),
        default="usb",
        help="Camera backend: 'usb' for laptop/USB webcams, 'csi' for Jetson CSI cameras (default: usb).",
    )
    p_run.add_argument("--width", type=int, default=1280, help="Capture width in pixels (default: 1280).")
    p_run.add_argument("--height", type=int, default=720, help="Capture height in pixels (default: 720).")
    p_run.add_argument("--fps", type=int, default=30, help="Target camera FPS (default: 30).")
    p_run.add_argument("--flip-method", type=int, default=0, help="Jetson CSI flip-method 0..7 (default: 0).")
    p_run.add_argument("--headless", action="store_true", help="Run without OpenCV preview window.")
    p_run.add_argument(
        "--cooldown",
        type=float,
        default=4.0,
        help="Deduplication cooldown in seconds per code (default: 4.0).",
    )
    p_run.add_argument(
        "--confirm-1d",
        type=int,
        default=2,
        help="Matching frames required to confirm 1D barcodes (default: 2).",
    )
    p_run.add_argument(
        "--banner-sec",
        type=float,
        default=2.5,
        help="Seconds to display the on-screen scan confirmation banner (default: 2.5).",
    )
    p_run.add_argument(
        "--formats",
        default=None,
        help="Optional comma-separated symbologies, e.g. 'QRCode,Code128,EAN13'.",
    )
    p_run.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory for scans.db and captures/ (default: ./data).",
    )
    p_run.add_argument("--camera-id", default="cam-0", help="Camera identifier stored in SQLite (default: cam-0).")
    p_run.add_argument(
        "--window-title",
        default="Scanbot Live Scanner",
        help="Preview window title (default: 'Scanbot Live Scanner').",
    )

    # list subcommand
    p_list = sub.add_parser("list", help="List recent indexed scans.")
    p_list.add_argument("--limit", type=int, default=20, help="Max rows to show (default: 20).")
    p_list.add_argument("--data-dir", type=Path, default=Path("./data"), help="Data directory (default: ./data).")

    # search subcommand
    p_search = sub.add_parser("search", help="Full-text search indexed scans.")
    p_search.add_argument("query", help="Search query (payload text or symbology).")
    p_search.add_argument("--limit", type=int, default=50, help="Max rows to show (default: 50).")
    p_search.add_argument("--data-dir", type=Path, default=Path("./data"), help="Data directory (default: ./data).")

    return parser


def _print_rows(rows: List[dict]) -> None:
    if not rows:
        print("No scans found.")
        return
    print(f"{'CAPTURED (UTC)':<26}  {'SYMBOLOGY':<12}  {'PAYLOAD':<40}  {'CROP IMAGE'}")
    print("-" * 110)
    for r in rows:
        ts = str(r.get("captured_at_utc", ""))[:26]
        sym = str(r.get("symbology", ""))[:12]
        payload = " ".join(str(r.get("payload", "")).splitlines())
        if len(payload) > 40:
            payload = payload[:37] + "..."
        crop = r.get("crop_image_path") or r.get("full_image_path") or ""
        print(f"{ts:<26}  {sym:<12}  {payload:<40}  {crop}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Default to `run` if invoked without a subcommand (e.g., `python run_scanner.py` or `--camera 1`)
    if not raw_args or (raw_args[0].startswith("-") and raw_args[0] not in ("-h", "--help")):
        raw_args = ["run", *raw_args]

    parser = _build_parser()
    args = parser.parse_args(raw_args)

    if args.command == "run":
        formats = [f.strip() for f in args.formats.split(",") if f.strip()] if args.formats else None
        cfg = ScannerConfig(
            camera=CameraConfig(
                kind=args.camera_type,
                device=_parse_camera_device(args.camera),
                width=args.width,
                height=args.height,
                fps=args.fps,
                flip_method=args.flip_method,
            ),
            formats=formats,
            confirm_frames_1d=args.confirm_1d,
            cooldown_sec=args.cooldown,
            banner_duration_sec=args.banner_sec,
            data_dir=args.data_dir,
            camera_id=args.camera_id,
            window_title=args.window_title,
        )
        mode = "headless" if args.headless else "live preview (press 'q' or Esc to quit)"
        print(
            f"Starting {args.camera_type.upper()} camera ({args.camera}) in {mode} mode. "
            f"Saving to {args.data_dir.resolve()}",
            flush=True,
        )
        with BarcodeScanner(cfg) as scanner:
            total = scanner.run_live(headless=args.headless)
        print(f"Scanner stopped. Total scans saved this session: {total}")
        return 0

    if args.command == "list":
        repo = ScanRepository(ScannerConfig(data_dir=args.data_dir))
        try:
            _print_rows(repo.list_recent(limit=args.limit))
        finally:
            repo.close()
        return 0

    if args.command == "search":
        repo = ScanRepository(ScannerConfig(data_dir=args.data_dir))
        try:
            _print_rows(repo.search(args.query, limit=args.limit))
        finally:
            repo.close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
