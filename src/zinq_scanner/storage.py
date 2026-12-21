from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import cv2
import numpy as np

from .types import Polygon, RawDetection, ScanEvent, ScannerConfig

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS scans (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_uuid       TEXT    NOT NULL UNIQUE,
    captured_at_utc TEXT    NOT NULL,
    symbology       TEXT    NOT NULL,
    payload         TEXT    NOT NULL,
    payload_bytes   BLOB    NOT NULL,
    payload_sha256  TEXT    NOT NULL,
    polygon_json    TEXT    NOT NULL,
    rotation_deg    INTEGER NOT NULL DEFAULT 0,
    sharpness       REAL    NOT NULL DEFAULT 0.0,
    full_image_path TEXT,
    crop_image_path TEXT,
    camera_id       TEXT    NOT NULL,
    metadata_json   TEXT    NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_scans_captured_at ON scans(captured_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_scans_payload_hash ON scans(payload_sha256, captured_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_scans_symbology ON scans(symbology);

CREATE VIRTUAL TABLE IF NOT EXISTS scans_fts USING fts5(
    payload,
    symbology,
    content='scans',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS scans_ai AFTER INSERT ON scans BEGIN
    INSERT INTO scans_fts(rowid, payload, symbology)
    VALUES (new.id, new.payload, new.symbology);
END;

CREATE TRIGGER IF NOT EXISTS scans_ad AFTER DELETE ON scans BEGIN
    INSERT INTO scans_fts(scans_fts, rowid, payload, symbology)
    VALUES ('delete', old.id, old.payload, old.symbology);
END;

CREATE TRIGGER IF NOT EXISTS scans_au AFTER UPDATE ON scans BEGIN
    INSERT INTO scans_fts(scans_fts, rowid, payload, symbology)
    VALUES ('delete', old.id, old.payload, old.symbology);
    INSERT INTO scans_fts(rowid, payload, symbology)
    VALUES (new.id, new.payload, new.symbology);
END;
"""


def extract_crop(
    frame_bgr: np.ndarray,
    polygon: Polygon,
    padding_ratio: float,
) -> np.ndarray:
    """Extract a padded bounding-box crop around the detected barcode polygon."""
    h, w = frame_bgr.shape[:2]
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad_x = int((x1 - x0) * padding_ratio) + 8
    pad_y = int((y1 - y0) * padding_ratio) + 8
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x)
    cy1 = min(h, y1 + pad_y)
    if cx1 <= cx0 or cy1 <= cy0:
        return frame_bgr[0:0, 0:0]
    return frame_bgr[cy0:cy1, cx0:cx1]


def _compute_sharpness(image: np.ndarray) -> float:
    if image.size == 0:
        return 0.0
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class ScanRepository:
    """Async image writer and SQLite (WAL + FTS5) scan index."""

    def __init__(self, cfg: ScannerConfig) -> None:
        self._cfg = cfg
        self._data_dir = Path(cfg.data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._data_dir / "scans.db"
        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scan-io")
        self._futures_lock = threading.Lock()
        self._pending: List[Future[None]] = []

    @property
    def db_path(self) -> Path:
        return self._db_path

    def get_journal_mode(self) -> str:
        with self._db_lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def persist_async(
        self,
        det: RawDetection,
        payload_sha256: str,
        frame_bgr: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ScanEvent:
        """Schedule saving full + cropped JPEGs and indexing the scan in SQLite."""
        now = datetime.now(timezone.utc)
        scan_uuid = uuid4().hex
        day_dir = self._data_dir / "captures" / now.strftime("%Y-%m-%d")

        crop = extract_crop(frame_bgr, det.polygon, self._cfg.crop_padding_ratio)
        sharpness = _compute_sharpness(crop)

        full_path = day_dir / f"{scan_uuid}_full.jpg" if self._cfg.save_full_image else None
        crop_path = day_dir / f"{scan_uuid}_crop.jpg" if (self._cfg.save_crop_image and crop.size > 0) else None

        event = ScanEvent(
            scan_uuid=scan_uuid,
            captured_at=now,
            symbology=det.symbology,
            payload=det.payload,
            payload_bytes=det.payload_bytes,
            payload_sha256=payload_sha256,
            polygon=det.polygon,
            rotation_deg=det.rotation_deg,
            sharpness=sharpness,
            full_image_path=full_path,
            crop_image_path=crop_path,
            camera_id=self._cfg.camera_id,
        )

        frame_copy = frame_bgr.copy() if full_path else None
        crop_copy = crop.copy() if crop_path else None
        future = self._io_pool.submit(self._write_all, event, frame_copy, crop_copy, metadata or {})

        with self._futures_lock:
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(future)

        return event

    def flush(self) -> None:
        """Wait for all queued image writes and SQLite commits to complete."""
        with self._futures_lock:
            futures = list(self._pending)
            self._pending.clear()
        for f in futures:
            f.result()

    def _write_all(
        self,
        event: ScanEvent,
        frame_bgr: Optional[np.ndarray],
        crop_bgr: Optional[np.ndarray],
        metadata: Dict[str, Any],
    ) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._cfg.jpeg_quality]
        if event.full_image_path and frame_bgr is not None:
            event.full_image_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(event.full_image_path), frame_bgr, encode_params)
        if event.crop_image_path and crop_bgr is not None:
            event.crop_image_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(event.crop_image_path), crop_bgr, encode_params)

        with self._db_lock:
            self._conn.execute(
                """
                INSERT INTO scans (
                    scan_uuid, captured_at_utc, symbology, payload, payload_bytes,
                    payload_sha256, polygon_json, rotation_deg, sharpness,
                    full_image_path, crop_image_path, camera_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.scan_uuid,
                    event.captured_at.isoformat(),
                    event.symbology,
                    event.payload,
                    event.payload_bytes,
                    event.payload_sha256,
                    json.dumps(event.polygon),
                    event.rotation_deg,
                    event.sharpness,
                    str(event.full_image_path) if event.full_image_path else None,
                    str(event.crop_image_path) if event.crop_image_path else None,
                    event.camera_id,
                    json.dumps(metadata),
                ),
            )
            self._conn.commit()

    def count(self) -> int:
        """Return total number of persisted scans in SQLite."""
        with self._db_lock:
            row = self._conn.execute("SELECT COUNT(*) FROM scans").fetchone()
            return int(row[0]) if row else 0

    def get_by_uuid(self, scan_uuid: str) -> Optional[Dict[str, Any]]:
        """Look up a single scan record by its scan_uuid."""
        with self._db_lock:
            row = self._conn.execute(
                "SELECT * FROM scans WHERE scan_uuid = ? LIMIT 1",
                (scan_uuid,),
            ).fetchone()
            return dict(row) if row else None

    def list_recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent scans ordered newest-first."""
        with self._db_lock:
            rows = self._conn.execute(
                """
                SELECT * FROM scans
                ORDER BY captured_at_utc DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Full-text search across indexed scan payloads and symbologies via FTS5, with substring fallback."""
        sql = """
            SELECT s.* FROM scans s
            JOIN scans_fts f ON s.id = f.rowid
            WHERE scans_fts MATCH ?
            ORDER BY s.captured_at_utc DESC, s.id DESC
            LIMIT ?
        """
        with self._db_lock:
            try:
                rows = self._conn.execute(sql, (query, limit)).fetchall()
            except sqlite3.OperationalError:
                escaped = '"' + query.replace('"', '""') + '"'
                rows = self._conn.execute(sql, (escaped, limit)).fetchall()
            if not rows and query.strip():
                like_pattern = f"%{query.strip()}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM scans
                    WHERE payload LIKE ? OR symbology LIKE ?
                    ORDER BY captured_at_utc DESC, id DESC
                    LIMIT ?
                    """,
                    (like_pattern, like_pattern, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        self.flush()
        self._io_pool.shutdown(wait=True)
        with self._db_lock:
            self._conn.close()
