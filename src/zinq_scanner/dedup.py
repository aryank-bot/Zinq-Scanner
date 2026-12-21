from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from .types import RawDetection


class ScanGate:
    """Combines multi-frame confirmation (1D reliability) and cooldown deduplication."""

    def __init__(
        self,
        confirm_frames_1d: int = 2,
        confirm_frames_2d: int = 1,
        confirm_window_sec: float = 0.6,
        cooldown_sec: float = 4.0,
        require_absence_sec: float = 0.0,
    ) -> None:
        self._confirm_1d = max(1, confirm_frames_1d)
        self._confirm_2d = max(1, confirm_frames_2d)
        self._confirm_window = max(0.0, confirm_window_sec)
        self._cooldown = max(0.0, cooldown_sec)
        self._require_absence = max(0.0, require_absence_sec)
        self._recent_hits: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._last_emitted: Dict[Tuple[str, str], float] = {}
        self._last_seen: Dict[Tuple[str, str], float] = {}

    @staticmethod
    def payload_hash(det: RawDetection) -> str:
        return hashlib.sha256(det.payload_bytes).hexdigest()

    def reset(self) -> None:
        self._recent_hits.clear()
        self._last_emitted.clear()
        self._last_seen.clear()

    def should_emit(self, det: RawDetection, now: float) -> Tuple[bool, str]:
        """Return (emit, payload_sha256) for a detection observed at monotonic time `now`."""
        digest = self.payload_hash(det)
        key = (det.symbology, digest)
        prev_seen = self._last_seen.get(key)
        self._last_seen[key] = now

        # 1. Multi-frame confirmation
        needed = self._confirm_2d if det.is_2d else self._confirm_1d
        hits = self._recent_hits[key]
        hits.append(now)
        while hits and (now - hits[0]) > self._confirm_window:
            hits.popleft()
        if len(hits) < needed:
            return False, digest

        # 2. Cooldown & optional absence gate
        last_emitted = self._last_emitted.get(key)
        if last_emitted is not None:
            if (now - last_emitted) < self._cooldown:
                return False, digest
            if (
                self._require_absence > 0.0
                and prev_seen is not None
                and (now - prev_seen) < self._require_absence
            ):
                return False, digest

        self._last_emitted[key] = now
        hits.clear()
        return True, digest
