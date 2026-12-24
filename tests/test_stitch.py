from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import zxingcpp

import zinq_scanner.scanner as scanner_module
from zinq_scanner.stitch import SOURCE_H, SOURCE_W, TILE_H, TILE_W, StitchLayout, Stitcher, _wrap, auto_align
from zinq_scanner.types import RawDetection, ScannerConfig
from zinq_scanner.web import LiveWebScanner, parse_devices


def _scene(width: int = 2400, height: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(5)
    scene = np.full((height, width, 3), 120, dtype=np.uint8)
    for _ in range(500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        size = int(rng.integers(8, 60))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(scene, (x, y), (x + size, y + int(rng.integers(8, 60))), color, -1)
    return cv2.GaussianBlur(scene, (0, 0), 1.0)


def _photo(scene: np.ndarray, x: int, y: int) -> np.ndarray:
    """What a camera sees when its wrapped picture has its top-left corner at (x, y) of the scene."""
    xs, ys = np.meshgrid(np.arange(SOURCE_W), np.arange(SOURCE_H))
    spots = _wrap(np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float)).astype(np.float32) + (x, y)
    grid = spots.reshape(SOURCE_H, SOURCE_W, 2).astype(np.float32)
    return cv2.remap(scene, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)


def _views(dx: int = 780, dy: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scene = _scene()
    return scene, _photo(scene, 50, 100), _photo(scene, 50 + dx, 100 + dy)


def _spot(x: int, y: int) -> tuple[float, float]:
    return tuple(_wrap(np.array([[x, y]], dtype=float))[0])


def _det(payload: str, x: int, y: int) -> RawDetection:
    polygon = ((x, y), (x + 40, y), (x + 40, y + 40), (x, y + 40))
    return RawDetection("QRCode", payload, payload.encode(), polygon, 0, True)


def test_auto_align_rebuilds_the_original_scene_in_either_order() -> None:
    scene, left, right = _views()
    layout = auto_align([(left, right)])
    assert layout is not None and not layout.swapped
    assert layout.overlap == pytest.approx((TILE_W - 780) / TILE_W * 100, abs=0.3)
    assert layout.right_height == pytest.approx(-40 / TILE_H * 100, abs=0.3)

    canvas, _ = Stitcher().render(left, right, ([], []), layout)
    expected = scene[140 : 140 + canvas.shape[0], 50 : 50 + canvas.shape[1]]
    assert canvas.shape[1] > TILE_W + 700
    assert np.abs(canvas.astype(int) - expected.astype(int)).mean() < 6

    flipped = auto_align([(right, left)])
    assert flipped is not None and flipped.swapped
    assert flipped.overlap == pytest.approx(layout.overlap, abs=0.3)


def test_auto_align_levels_a_tilted_camera() -> None:
    scene, left, _ = _views()
    turn = cv2.getRotationMatrix2D((830 + TILE_W / 2, 100 + TILE_H / 2), 4, 1.0)
    right = _photo(cv2.warpAffine(scene, turn, (2400, 1000)), 830, 100)
    layout = auto_align([(left, right)])
    assert layout is not None and abs(layout.angle) == pytest.approx(4, abs=0.3)
    canvas, _ = Stitcher().render(left, right, ([], []), layout)
    top = min(range(90, 200), key=lambda y: np.abs(canvas[:300, :800].astype(int) - scene[y : y + 300, 50:850]).mean())
    expected = scene[top : top + canvas.shape[0], 50 : 50 + canvas.shape[1]]
    assert np.abs(canvas.astype(int) - expected.astype(int)).mean() < 8


def test_auto_align_gives_up_when_views_share_nothing() -> None:
    scene = _scene()
    assert auto_align([(scene[:720, :1000], cv2.flip(scene[200:920, 1300:2300], 1))]) is None
    blank = np.full((720, 1280, 3), 90, dtype=np.uint8)
    assert auto_align([(blank, blank)]) is None


def test_height_moves_one_camera_and_leaves_no_black_bars() -> None:
    left = np.full((1440, 2560, 3), 200, dtype=np.uint8)
    marks = ([_det("L", 1280, 720)], [_det("R", 1280, 720)])
    canvas, flat = Stitcher().render(left, left, marks, StitchLayout())
    assert canvas.shape == (TILE_H & ~1, 2 * TILE_W, 3)
    assert flat[0].polygon[0] == (TILE_W // 2, round(TILE_H / 2))
    assert flat[1].polygon[0] == (TILE_W // 2 + TILE_W, round(TILE_H / 2))

    canvas, moved = Stitcher().render(left, left, marks, StitchLayout(right_height=10))
    assert canvas.shape[0] == pytest.approx(TILE_H * 0.9, abs=2)
    assert canvas.min() == 200
    assert moved[0].polygon[0][1] - moved[1].polygon[0][1] == pytest.approx(TILE_H * 0.1, abs=1)


def test_code_seen_by_both_cameras_is_drawn_once_and_zoom_moves_boxes() -> None:
    _, left, right = _views(dy=0)
    layout = StitchLayout(overlap=(TILE_W - 780) / TILE_W * 100)
    both = ([_det("SAME", 1100, 360)], [_det("SAME", 150, 360)])
    canvas, merged = Stitcher().render(left, right, both, layout)
    assert len(merged) == 1 and merged[0].polygon[0][0] == pytest.approx(_spot(1100, 360)[0], abs=1)

    zoomed, boxes = Stitcher().render(left, right, both, layout, zoom=2.0)
    assert zoomed.shape == canvas.shape
    assert boxes[0].polygon[0][0] == pytest.approx(2 * _spot(1100, 360)[0] - canvas.shape[1] / 2, abs=2)


def test_parse_devices() -> None:
    assert parse_devices(0) == [0]
    assert parse_devices("0, 2") == [0, 2]
    assert parse_devices("v4l2src ! video/x-raw, width=1 ! appsink") == ["v4l2src ! video/x-raw, width=1 ! appsink"]


class _FakeCamera:
    """Shows one code only this camera sees plus one that both see."""

    actual_size, actual_fps = (1280, 720), 30.0

    def __init__(self, cfg) -> None:
        self.device = cfg.device
        self.frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        for payload, x in ((f"ONLY-{cfg.device}", 200), ("SHARED", 800)):
            code = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
            image = cv2.resize(np.array(zxingcpp.write_barcode_to_image(code)), (220, 220), interpolation=cv2.INTER_NEAREST)
            self.frame[200:420, x : x + 220] = image[:, :, None]

    def start(self) -> None:
        if self.device == 9:
            raise RuntimeError("Failed to open usb camera (9).")

    def stop(self) -> None: ...

    def get_focus_state(self) -> dict:
        return {"supported": False}

    def read_latest(self, timeout: float = 1.0):
        time.sleep(0.02)
        return self.frame, time.monotonic()


def _wait(condition, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_two_cameras_both_detect_and_shared_code_is_saved_once(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(scanner_module, "ThreadedCamera", _FakeCamera)
    manager = LiveWebScanner(ScannerConfig(data_dir=tmp_path, cooldown_sec=60.0))
    try:
        status = manager.switch_camera("0,2")
        assert status["error"] is None and [c["device"] for c in status["cameras"]] == [0, 2]
        assert _wait(lambda: manager.list_scans()["total"] >= 3)
        time.sleep(0.5)
        scans = manager.list_scans()["scans"]
        assert sorted(s["payload"] for s in scans) == ["ONLY-0", "ONLY-2", "SHARED"]
        assert {s["payload"]: s["camera_id"] for s in scans}["ONLY-2"] == "cam-2"

        assert manager.set_layout(left_height=3.5, right_height=-99)["layout"]["right_height"] == -40
    finally:
        manager.stop()

    reopened = LiveWebScanner(ScannerConfig(data_dir=tmp_path), auto_start_camera=False)
    assert reopened._layout.left_height == 3.5
    reopened.stop()


def test_one_missing_camera_does_not_stop_the_other(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(scanner_module, "ThreadedCamera", _FakeCamera)
    manager = LiveWebScanner(ScannerConfig(data_dir=tmp_path))
    try:
        status = manager.switch_camera("9,2")
        assert status["running"] and "(9)" in status["error"] and status["layout"] is None
        assert _wait(lambda: manager.list_scans()["total"] >= 2)
    finally:
        manager.stop()
