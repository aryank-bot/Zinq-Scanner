#!/usr/bin/env python3
"""Convenience entry script to launch the live scanner without `pip install -e .`.

Examples:
    python run_scanner.py
    python run_scanner.py run --camera 0 --cooldown 4.0 --data-dir ./data
    python run_scanner.py run --camera-type csi --headless
    python run_scanner.py list
    python run_scanner.py search "example.com"
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from zinq_scanner.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
