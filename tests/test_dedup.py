from __future__ import annotations

from zinq_scanner.dedup import ScanGate
from zinq_scanner.types import RawDetection


def _det(symbology: str, payload: str, is_2d: bool) -> RawDetection:
    return RawDetection(
        symbology=symbology,
        payload=payload,
        payload_bytes=payload.encode("utf-8"),
        polygon=((10, 10), (100, 10), (100, 100), (10, 100)),
        rotation_deg=0,
        is_2d=is_2d,
    )


def test_2d_triggers_on_first_frame_and_respects_cooldown() -> None:
    gate = ScanGate(confirm_frames_1d=2, confirm_frames_2d=1, cooldown_sec=4.0)
    qr = _det("QRCode", "https://example.com/1", is_2d=True)

    emit1, hash1 = gate.should_emit(qr, now=10.0)
    assert emit1 is True
    assert len(hash1) == 64

    # Within 4.0s cooldown -> suppressed
    assert gate.should_emit(qr, now=10.5)[0] is False
    assert gate.should_emit(qr, now=13.9)[0] is False

    # After 4.0s cooldown -> allowed again
    assert gate.should_emit(qr, now=14.1)[0] is True


def test_1d_requires_two_matching_frames_within_window() -> None:
    gate = ScanGate(confirm_frames_1d=2, confirm_frames_2d=1, confirm_window_sec=0.5, cooldown_sec=4.0)
    bar = _det("Code128", "SKU-0001", is_2d=False)

    # First frame alone must not trigger
    assert gate.should_emit(bar, now=1.0)[0] is False

    # If second frame arrives after confirm_window_sec, still only 1 hit in window
    assert gate.should_emit(bar, now=2.0)[0] is False

    # Second hit within window confirms and emits
    assert gate.should_emit(bar, now=2.2)[0] is True

    # Suppressed during cooldown even with repeated frames
    assert gate.should_emit(bar, now=2.3)[0] is False
    assert gate.should_emit(bar, now=2.4)[0] is False

    # Different barcode emits after 2 frames independently
    other = _det("Code128", "SKU-0002", is_2d=False)
    assert gate.should_emit(other, now=2.5)[0] is False
    assert gate.should_emit(other, now=2.6)[0] is True


def test_require_absence_prevents_stationary_retrigger() -> None:
    gate = ScanGate(confirm_frames_2d=1, cooldown_sec=2.0, require_absence_sec=1.5)
    qr = _det("QRCode", "STATIONARY", is_2d=True)

    assert gate.should_emit(qr, now=10.0)[0] is True
    # Seen continuously every 0.5s -> never absent for 1.5s, so still blocked after cooldown
    assert gate.should_emit(qr, now=11.0)[0] is False
    assert gate.should_emit(qr, now=12.0)[0] is False
    assert gate.should_emit(qr, now=12.5)[0] is False
    # Absent for 2.0s (> 1.5s) -> re-triggers
    assert gate.should_emit(qr, now=14.6)[0] is True
