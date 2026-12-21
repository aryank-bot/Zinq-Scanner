#!/usr/bin/env python3
"""Verify OpenCV (with GStreamer on Jetson), NumPy, and zxing-cpp installation."""

from __future__ import annotations

import sys


def main() -> int:
    ok = True

    try:
        import numpy as np

        print(f"[OK] numpy {np.__version__}")
    except Exception as exc:
        print(f"[FAIL] numpy import failed: {exc}")
        ok = False

    try:
        import cv2

        build_info = cv2.getBuildInformation()
        gstreamer_line = next(
            (line.strip() for line in build_info.splitlines() if "GStreamer:" in line),
            "GStreamer: unknown",
        )
        print(f"[OK] opencv {cv2.__version__} ({gstreamer_line})")
        if sys.platform.startswith("linux") and "YES" not in gstreamer_line:
            print(
                "[WARN] OpenCV was built without GStreamer. USB cameras still work, "
                "but Jetson CSI cameras require JetPack's system OpenCV (--system-site-packages)."
            )
    except Exception as exc:
        print(f"[FAIL] cv2 import failed: {exc}")
        ok = False

    try:
        import zxingcpp

        bc = zxingcpp.create_barcode("verify-ok", zxingcpp.BarcodeFormat.QRCode)
        img = zxingcpp.write_barcode_to_image(bc, scale=4, add_quiet_zones=True)
        decoded = zxingcpp.read_barcodes(img)
        assert decoded and decoded[0].text == "verify-ok"
        print("[OK] zxing-cpp roundtrip encode/decode succeeded")
    except Exception as exc:
        print(f"[FAIL] zxing-cpp check failed: {exc}")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
