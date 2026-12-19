"""A-07. Exercise the real block split, noise estimator and causal filter."""

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from test_a03_batch import _ManualSource
from test_a05_a17_clocks import _block

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


@pytest.mark.parametrize("index,want", [(32, ((0, 29684),)), (80, ((0, 29732),))])
def test_mask_follows_each_piece(index: int, want: tuple) -> None:
    """48 and 80 samples straddle the first notch refresh at sample 30000."""
    worker = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
    x, y = _block(0, 29952), _block(29952, 128)
    rng = np.random.default_rng(604)
    for b in [x, y]:
        b.samples_uv[:] = rng.normal(0, 6, b.samples_uv.shape)
    y.samples_uv[0, index : index + 2] = -6390
    worker._ingest([(0, x), (0, y)], [], _ManualSource(), False)
    epoch = worker.state.statistics_copy().epochs[0]
    assert dict(epoch.coverage)[0] == want
    assert not epoch.events
    ch = epoch.channels[0]
    assert ch.saturated_samples == 2
    assert ch.effective_samples == 29952 + index - 300
    assert ch.valid_windows == ch.effective_samples // 60
    assert any(
        w.reason == "饱和" and (w.start_sample, w.end_sample) == (29952, 30080)
        for w in epoch.intervals
    )


def test_impedance_strict_boundaries() -> None:
    """High phase lag alone cannot exclude a connected electrode."""
    assert find_spec("intan_realtime_sorter.sorting.preprocessing")
    from intan_realtime_sorter.sorting.preprocessing import classify_channel_impedance as classify

    assert [classify(*x) for x in [(0, 0), (-1, 0), (np.nan, -10), (200000, -61.6)]] == [
        "untested",
        "untested",
        "untested",
        "normal",
    ]
    assert [classify(*x) for x in [(1.5e6, -70), (2e6, -60), (1.51e6, -61)]] == [
        "normal",
        "normal",
        "open",
    ]
    assert [classify(*x) for x in [(9999, -19), (9999, 20), (10000, 0)]] == [
        "short",
        "normal",
        "normal",
    ]


def test_notch_has_memory_and_rejects_dense_comb() -> None:
    """The clean path is bit-exact and a 5 Hz impulse train cannot arm the filter."""
    assert find_spec("intan_realtime_sorter.sorting.preprocessing")
    from intan_realtime_sorter.sorting.preprocessing import HarmonicNotchFilter

    fs = 30000
    t = np.arange(fs) / fs
    x = np.random.default_rng(8715).normal(0, 0.1, (6, fs)).astype(np.float32)
    line = (x + 8 * np.sin(2 * np.pi * 350 * t) + 7 * np.sin(2 * np.pi * 550 * t)).astype(
        np.float32
    )
    a, b = HarmonicNotchFilter(fs), HarmonicNotchFilter(fs)
    assert a.detect(x) == []
    np.testing.assert_array_equal(a.process(x), x)
    impulses = x.copy()
    impulses[:, ::6000] = 2000
    assert a.detect(impulses) == []
    hits = a.detect(line)
    assert hits == [350, 550]
    for filt in (a, b):
        filt.set_harmonics(hits)
    expected = a.process(line)
    pieces = [b.process(line[:, i : i + 128]) for i in range(0, fs, 128)]
    np.testing.assert_allclose(np.hstack(pieces), expected, atol=1e-6)
    assert np.std(expected[:, 15000:]) < 0.2


def test_reference_membership_logged_and_masked_rows_never_contribute() -> None:
    """A saturated member and an open channel cannot set the median."""
    from devtools.demo_source import SyntheticDemoSource

    src = SyntheticDemoSource(5)
    src._impedances[4] = (2e6, -72)
    worker = AcquisitionWorker(UIStateStore(5), "threshold_only")
    try:
        worker.connect(src)
        for start in (0, 128, 256):
            x = np.repeat(np.array([3, 8, 15, 30, 900], np.float32)[:, None], 128, axis=1)
            if start == 128:
                x[3, :2] = 6390
            b = WaveformBlock(start, 30000, np.arange(5, dtype=np.int32), x)
            worker._ingest([(0, b)], [], src, False)
        z = worker.state.get_channel_trace_snapshot(0).samples_uv
        np.testing.assert_array_equal(z[::128], [-8.5, -5, -8.5])
        epoch = worker.state.statistics_copy().epochs[0]
        assert epoch.reference_changes == ((0, (0, 1, 2, 3)), (128, (0, 1, 2)), (256, (0, 1, 2, 3)))
    finally:
        worker.disconnect()


def test_rolling_mad_not_wall_clock_and_no_update_on_artifact_or_gap() -> None:
    """Two different noise levels must actually move the decision boundary."""
    w = AcquisitionWorker(UIStateStore(1), "threshold_only")

    def feed(start: int, n: int, amplitude: float, artifact: bool = False) -> None:
        """Send a continuous stretch of known median deviation."""
        b = _block(start, n)
        b.samples_uv[0, ::2], b.samples_uv[0, 1::2] = -amplitude, amplitude
        if artifact:
            b.samples_uv[0, 100] = 1200
        w._ingest([(0, b)], [], _ManualSource(), False)

    feed(0, 30000, 2)
    assert w.auto_threshold_values.get(0) == pytest.approx(-4.5 * 2 / 0.6745)
    feed(30000, 30000, 6)
    assert w.auto_threshold_values[0] == pytest.approx(-4.5 * 6 / 0.6745)
    feed(60000, 30000, 8, True)
    assert w.auto_threshold_values[0] == pytest.approx(-4.5 * 6 / 0.6745)
    feed(90000, 20000, 12)
    feed(120000, 15000, 12)
    assert w.auto_threshold_values[0] == pytest.approx(-4.5 * 6 / 0.6745)
    feed(135000, 15000, 12)
    assert w.auto_threshold_values[0] == pytest.approx(-4.5 * 12 / 0.6745)
    w.set_auto_threshold(True, multiplier=3.5)
    feed(150000, 30000, 4)
    assert w.auto_threshold_values[0] == pytest.approx(-3.5 * 4 / 0.6745)
    w.set_auto_threshold(False)
    assert w.state.get_channel_threshold(0) == -50


def test_replay_detects_saturation_before_bandpass(tmp_path: Path) -> None:
    """A flat ADC rail would disappear after high-pass filtering."""
    from test_b07_replay import _recording

    from devtools.replay_source import RHDReplaySource

    folder = _recording(tmp_path)
    np.full(128, 32767, "<i2").tofile(folder / "amplifier.dat")
    src = RHDReplaySource(folder, speed=0)
    w = AcquisitionWorker(UIStateStore(1))
    try:
        w.connect(src)
        src.start_acquisition()
        w._ingest([(0, src.poll_waveform_blocks()[0])], [], src, False)
        epoch = w.state.statistics_copy().epochs[0]
        assert dict(epoch.coverage)[0] == ()
        assert epoch.channels[0].saturated_samples == 128
    finally:
        w.disconnect()


def test_replay_one_broad_pulse_one_peak_and_no_cross_gap(tmp_path: Path) -> None:
    """Keep the peak's original tick after the fixed causal bandpass delay."""
    from scipy.signal import find_peaks
    from test_b07_replay import _recording

    from devtools.replay_source import RHDReplaySource

    folder = _recording(tmp_path)
    n = 4096
    ts = np.arange(n, dtype="<i4")
    ts[2048:] += 100
    ts.tofile(folder / "time.dat")
    raw = -615 * np.exp(-0.5 * ((np.arange(n) - 1022) / 6) ** 2)
    raw[2048:] = 4000
    raw.astype("<i2").tofile(folder / "amplifier.dat")
    src = RHDReplaySource(folder, speed=0)
    try:
        src.connect()
        src.start_acquisition()
        packets = src.poll_waveform_blocks()
        y = np.hstack([b.samples_uv[0] for b in packets])
        assert [p.timestamp_start for p in packets] == list(ts[::128])
        assert find_peaks(-y, height=16, distance=30)[0].tolist() == [1022]
        assert np.max(np.abs(y[1750:])) < 0.001
        src.seek_seconds(0)
        src.start_acquisition()
        again = [src.poll_waveform_blocks(1)[0].samples_uv[0] for _ in packets]
        np.testing.assert_array_equal(np.hstack(again), y)
    finally:
        src.disconnect()


def test_mad_cannot_retroactively_lower_the_threshold() -> None:
    """A shallow trough before the update must not cross the next second's cutoff."""
    w = AcquisitionWorker(UIStateStore(1), "threshold_only")
    b = _block(0, 30128)
    b.samples_uv[0, ::2], b.samples_uv[0, 1::2] = -2, 2
    b.samples_uv[0, [29980, 30040]] = -30
    w._ingest([(0, b)], [], _ManualSource(), False)
    epoch = w.state.statistics_copy().epochs[0]
    assert [x.timestamp_sample for x in epoch.events] == [30040]
    assert epoch.channels[0].threshold_history[1][0] == 30000


def test_synchronous_artifact_freezes_mad() -> None:
    """The same 120 µV pulse on every electrode also contaminates the MAD interval."""
    w = AcquisitionWorker(UIStateStore(8), "threshold_only")
    rng = np.random.default_rng(872)
    for i in range(3):
        x = rng.normal(0, 5 * (i + 1), (8, 30000)).astype(np.float32)
        if i == 1:
            x[:, 500:504] -= 120
        b = WaveformBlock(i * 30000, 30000, np.arange(8, dtype=np.int32), x)
        w._ingest([(0, b)], [], _ManualSource(), False)
        if i == 0:
            first = w.auto_threshold_values
            assert len(first) == 8
        elif i == 1:
            assert w.auto_threshold_values == first
        else:
            assert all(w.auto_threshold_values[ch] < 2 * first[ch] for ch in first)


def test_unchanged_line_keeps_state_after_grid_change() -> None:
    """A new line must not reintroduce a component that was already removed."""
    from intan_realtime_sorter.sorting.preprocessing import HarmonicNotchFilter

    x = np.sin(np.arange(31000) * 2 * np.pi * 350 / 30000)[None].astype("f")
    f = HarmonicNotchFilter(30000)
    f.set_harmonics([350])
    f.process(x[:, :30000])
    f.set_harmonics([350, 550])
    assert np.max(np.abs(f.process(x[:, 30000:]))) < 0.001
