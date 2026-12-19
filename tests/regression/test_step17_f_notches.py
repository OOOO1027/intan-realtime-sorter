"""Reject flicker in the one-second detector, including on a borrowed preview."""

import numpy as np

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import OnlinePreprocessor


def _block(second: int, hz: int) -> WaveformBlock:
    fs = 30000
    x = np.random.default_rng(second).normal(0, 4, (1, fs)).astype("f")
    x += 30 * np.sin(2 * np.pi * hz * np.arange(fs) / fs)
    return WaveformBlock(second * fs, fs, np.array([0], dtype="i"), x)


def test_require_consecutive_hits_and_misses() -> None:
    """One interruption breaks a streak. Removing a line needs three misses too."""
    p = OnlinePreprocessor(30000, {})
    observed = []
    for i, hz in enumerate([350, 0, 350, 349, 350, 0, 0, 350, 0, 0, 0]):
        b = _block(i, hz)
        p.preview(b)
        p.process(b)
        observed.append(tuple(p.notch.harmonics))
    assert observed == [()] * 4 + [(350,)] * 6 + [()]


def test_in_band_motion_preserves_voltage_and_warmup() -> None:
    """Compare the actual causal output to a filter held at its original frequency."""
    p = OnlinePreprocessor(30000, {})
    ref = OnlinePreprocessor(30000, {})
    for i, hz in enumerate([350, 350, 350, 349, 352, 351, 349]):
        b = _block(i, hz)
        if i == 3:
            ref.harmonic_notch = False
        (part,) = p.process(b)
        (expected,) = ref.process(b)
        np.testing.assert_array_equal(part.block.samples_uv, expected.block.samples_uv)
        if i > 3:
            assert part.harmonics == (350,) and not part.intervals


def test_persistent_motion_outside_band_replaces_once() -> None:
    """A sustained move beyond half the full width must eventually retune."""
    p = OnlinePreprocessor(30000, {})
    for i, hz in enumerate([350, 350, 350, 353, 354, 353, 353]):
        (part,) = p.process(_block(i, hz))
        if 3 <= i <= 5:
            assert part.harmonics == (350,)
    assert part.harmonics == (353,)
    assert any(w.reason == "预热" for w in part.intervals)
