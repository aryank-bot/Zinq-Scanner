"""Join two side-by-side camera views into one picture."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import RawDetection

# Each frame is shrunk to this size, then wrapped onto a cylinder. Flat pictures from cameras
# pointing in different directions disagree by 10 degrees or more where they meet; wrapped
# ones line up with little more than a shift.
SOURCE_W, SOURCE_H = 1280, 720
_FOCAL = SOURCE_W / 2 / math.tan(math.radians(70) / 2)  # 70 degrees across, fitted on Kreo Owl 4K PROs
_EDGE = math.atan(SOURCE_W / 2 / _FOCAL)
# The largest rectangle that the wrapped picture fills completely.
TILE_W, TILE_H = int(2 * _FOCAL * _EDGE), int(SOURCE_H * math.cos(_EDGE))
MAX_HEIGHT = 40.0
MAX_OVERLAP = 80.0
_MAX_BLEND = 60
_MIN_MATCHES = 15
_MIN_SPREAD = 80


@dataclass(frozen=True)
class StitchLayout:
    """Where the two views sit. Heights and overlap are percentages of one camera's picture."""

    left_height: float = 0.0  # positive moves the picture up
    right_height: float = 0.0
    overlap: float = 0.0
    swapped: bool = False
    angle: float = 0.0  # degrees and size applied to the right view, set by auto-align
    scale: float = 1.0

    def clamped(self) -> "StitchLayout":
        def limit(value: float, low: float, high: float) -> float:
            return round(max(low, min(high, float(value))), 2)

        return StitchLayout(
            left_height=limit(self.left_height, -MAX_HEIGHT, MAX_HEIGHT),
            right_height=limit(self.right_height, -MAX_HEIGHT, MAX_HEIGHT),
            overlap=limit(self.overlap, 0.0, MAX_OVERLAP),
            swapped=bool(self.swapped),
            angle=max(-15.0, min(15.0, float(self.angle))),
            scale=max(0.75, min(1.33, float(self.scale))),
        )


def _to_3x3(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([matrix, (0.0, 0.0, 1.0)])


def _wrap(points: np.ndarray) -> np.ndarray:
    """Map (N, 2) source positions to tile positions."""
    angle = np.arctan((points[:, 0] - SOURCE_W / 2) / _FOCAL)
    y = (points[:, 1] - SOURCE_H / 2) * np.cos(angle)
    return np.stack([angle * _FOCAL + TILE_W / 2, y + TILE_H / 2], axis=1)


def _sample(frame: np.ndarray, tile_x: np.ndarray, tile_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the frame pixel positions that show the given tile positions."""
    angle = (tile_x - TILE_W / 2) / _FOCAL
    x = np.tan(angle) * _FOCAL + SOURCE_W / 2
    y = (tile_y - TILE_H / 2) / np.cos(angle) + SOURCE_H / 2
    h, w = frame.shape[:2]
    return (x * (w / SOURCE_W)).astype(np.float32), (y * (h / SOURCE_H)).astype(np.float32)


def _tile_transforms(layout: StitchLayout) -> Tuple[np.ndarray, np.ndarray]:
    left = np.eye(3)
    left[1, 2] = -layout.left_height / 100 * TILE_H
    right = _to_3x3(cv2.getRotationMatrix2D((TILE_W / 2, TILE_H / 2), -layout.angle, layout.scale))
    right[0, 2] += TILE_W * (1 - layout.overlap / 100)
    right[1, 2] -= layout.right_height / 100 * TILE_H
    return left, right


def _corners(transform: np.ndarray) -> np.ndarray:
    """Return the tile's top-left, top-right, bottom-right and bottom-left corners after a transform."""
    points = np.array([(0, 0, 1), (TILE_W, 0, 1), (TILE_W, TILE_H, 1), (0, TILE_H, 1)], dtype=float)
    return (transform @ points.T).T[:, :2]


def find_matches(left_frame: np.ndarray, right_frame: np.ndarray) -> np.ndarray:
    """Return (N, 4) rows of right x, right y, left x, left y for details both cameras show."""
    sift = cv2.SIFT_create(nfeatures=3000)
    grid = np.meshgrid(np.arange(TILE_W, dtype=np.float64), np.arange(TILE_H, dtype=np.float64))
    found = []
    for frame in (left_frame, right_frame):
        small = cv2.resize(frame, (SOURCE_W, SOURCE_H), interpolation=cv2.INTER_AREA)
        tile = cv2.remap(small, *_sample(small, *grid), cv2.INTER_LINEAR)
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) if tile.ndim == 3 else tile
        found.append(sift.detectAndCompute(gray, None))
    (left_points, left_desc), (right_points, right_desc) = found
    if left_desc is None or right_desc is None or len(left_desc) < 2:
        return np.empty((0, 4), dtype=np.float32)
    rows = [
        (*right_points[pair[0].queryIdx].pt, *left_points[pair[0].trainIdx].pt)
        for pair in cv2.BFMatcher().knnMatch(right_desc, left_desc, k=2)
        if pair[0].distance < 0.75 * pair[1].distance
    ]
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def auto_align(frame_pairs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Optional[StitchLayout]:
    """Work out the layout from details both cameras can see, or return None if too few agree.

    Pass several moments: the still background agrees across all of them, while moving
    people do not. The cameras may be in either order; `swapped` in the result says
    whether they have to trade places.
    """
    matches = np.concatenate([find_matches(left, right) for left, right in frame_pairs])
    if len(matches) < _MIN_MATCHES:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        matches[:, :2].copy(),  # OpenCV rejects the strided views that slicing gives
        matches[:, 2:].copy(),
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=10000,
        confidence=0.999,
    )
    if matrix is None:
        return None
    agreeing = matches[inliers.ravel() > 0, 2:]
    # Agreement within one small patch says little about rotation, so demand some spread.
    if len(agreeing) < max(_MIN_MATCHES, 0.08 * len(matches)) or np.ptp(agreeing, axis=0).max() < _MIN_SPREAD:
        return None

    right_to_left = _to_3x3(matrix)
    center = np.array((TILE_W / 2, TILE_H / 2, 1.0))
    swapped = (right_to_left @ center)[0] < TILE_W / 2
    if swapped:
        right_to_left = np.linalg.inv(right_to_left)
    cx, cy, _ = right_to_left @ center
    layout = StitchLayout(
        right_height=(TILE_H / 2 - cy) / TILE_H * 100,
        overlap=(1.5 * TILE_W - cx) / TILE_W * 100,
        swapped=bool(swapped),
        angle=math.degrees(math.atan2(right_to_left[1, 0], right_to_left[0, 0])),
        scale=math.hypot(right_to_left[0, 0], right_to_left[1, 0]),
    )
    in_range = (
        3.0 <= layout.overlap <= MAX_OVERLAP
        and abs(layout.right_height) <= MAX_HEIGHT
        and abs(layout.angle) <= 15.0
        and 0.75 <= layout.scale <= 1.33
    )
    return layout.clamped() if in_range else None


class Stitcher:
    """Renders two frames as one picture, matching their brightness and softening the seam."""

    def __init__(self) -> None:
        self._gain = np.ones(3)
        self._maps: Dict[int, Tuple[tuple, Tuple[np.ndarray, np.ndarray]]] = {}

    def render(
        self,
        left_frame: np.ndarray,
        right_frame: np.ndarray,
        detections: Tuple[Sequence[RawDetection], Sequence[RawDetection]],
        layout: StitchLayout,
        zoom: float = 1.0,
    ) -> Tuple[np.ndarray, List[RawDetection]]:
        """Return the joined picture and both cameras' detections in its coordinates.

        Only rows both cameras cover are shown, so a height change leaves no black bars.
        """
        tiles = _tile_transforms(layout)
        corners = [_corners(t) for t in tiles]
        top = max(c[:2, 1].max() for c in corners)
        bottom = min(c[2:, 1].min() for c in corners)
        width = int(max(corners[1][1:3, 0].min(), TILE_W))
        height = max(2, int(bottom - top))
        width, height = width & ~1, height & ~1

        # The seam runs down the middle of the strip that both cameras cover.
        strip_start = min(float(TILE_W), max(0.0, corners[1][[0, 3], 0].max()))
        seam_x = (strip_start + TILE_W) / 2
        blend = min(_MAX_BLEND, int((TILE_W - strip_start) / 2))

        view = np.array(
            [
                (zoom, 0, width / 2 * (1 - zoom)),
                (0, zoom, height / 2 * (1 - zoom) - top * zoom),
                (0, 0, 1),
            ]
        )
        seam = int(round(view[0, 0] * seam_x + view[0, 2]))
        blend = int(blend * zoom)
        start, end = max(0, min(width, seam - blend)), max(0, min(width, seam + blend))

        full = [view @ tile for tile in tiles]
        left = self._draw(0, left_frame, full[0], zoom, 0, end, height)
        right = self._draw(1, right_frame, full[1], zoom, start, width, height)

        if end - start >= 8:
            left_mean = np.array(cv2.mean(left[:, start:end])[:3]) + 1
            right_mean = np.array(cv2.mean(right[:, : end - start])[:3]) + 1
            self._gain += 0.1 * (np.clip(np.sqrt(right_mean / left_mean), 0.75, 1.33) - self._gain)
        if layout.overlap > 0:
            left, right = self._brighten(left, self._gain), self._brighten(right, 1 / self._gain)

        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:, :start] = left[:, :start]
        canvas[:, end:] = right[:, end - start :]
        if end > start:
            fade = np.tile(np.linspace(0, 1, end - start, dtype=np.float32), (height, 1))
            canvas[:, start:end] = cv2.blendLinear(left[:, start:end], right[:, : end - start], 1 - fade, fade)
        sizes = [f.shape[1::-1] for f in (left_frame, right_frame)]
        return canvas, self._merge_detections(detections, full, sizes, seam)

    @staticmethod
    def _brighten(image: np.ndarray, gain: np.ndarray) -> np.ndarray:
        if not image.size:
            return image
        table = np.clip(np.arange(256)[:, None] * gain, 0, 255).astype(np.uint8)
        return cv2.LUT(image, table[None])

    def _draw(
        self, side: int, frame: np.ndarray, transform: np.ndarray, zoom: float, x0: int, x1: int, height: int
    ) -> np.ndarray:
        """Render columns x0..x1 of the canvas from one camera."""
        if x1 <= x0:
            return np.empty((height, 0, 3), dtype=np.uint8)
        # Shrinking with an area average first avoids the shimmer of sampling pixels sparsely.
        size = (int(SOURCE_W * zoom), int(SOURCE_H * zoom))
        if size[0] < frame.shape[1]:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        key = (transform.tobytes(), x0, x1, height, frame.shape)
        if side not in self._maps or self._maps[side][0] != key:
            back = np.linalg.inv(transform)
            x, y = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(height, dtype=np.float64))
            tile_x = back[0, 0] * x + back[0, 1] * y + back[0, 2]
            tile_y = back[1, 0] * x + back[1, 1] * y + back[1, 2]
            self._maps[side] = (key, cv2.convertMaps(*_sample(frame, tile_x, tile_y), cv2.CV_16SC2))
        return cv2.remap(frame, *self._maps[side][1], cv2.INTER_LINEAR)

    @staticmethod
    def _merge_detections(
        detections: Tuple[Sequence[RawDetection], Sequence[RawDetection]],
        transforms: Sequence[np.ndarray],
        sizes: Sequence[Tuple[int, int]],
        seam: int,
    ) -> List[RawDetection]:
        """Move boxes onto the canvas, once per code, preferring the camera whose pixels are shown there."""
        kept: List[RawDetection] = []
        hidden: List[RawDetection] = []
        for index, side in enumerate(detections):
            for det in side:
                scale = (SOURCE_W / sizes[index][0], SOURCE_H / sizes[index][1])
                wrapped = _wrap(np.array(det.polygon, dtype=float) * scale)
                points = [transforms[index] @ (x, y, 1) for x, y in wrapped]
                center_x = sum(p[0] for p in points) / len(points)
                on_own_side = center_x <= seam if index == 0 else center_x > seam
                moved = replace(det, polygon=tuple((round(p[0]), round(p[1])) for p in points))
                (kept if on_own_side else hidden).append(moved)
        for det in hidden:
            # Near objects shift between the cameras, so each may place a code on the other's side.
            if all(det.payload_bytes != other.payload_bytes for other in kept):
                kept.append(det)
        return kept
