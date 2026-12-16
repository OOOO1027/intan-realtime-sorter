"""Sample-clock, export and worker regression tests."""

import csv
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.statistics import (
    SessionStatisticsEngine,
    compute_event_rhythm_psd,
    compute_voltage_psd,
)
from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.io import SyntheticDemoSource
from intan_realtime_sorter.sorting.preprocessing import HarmonicNotchFilter, OnlinePreprocessor
from intan_realtime_sorter.sorting.quality import _acg
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _block(t: int, n: int = 30000, channels: int = 1) -> WaveformBlock:
    x = np.zeros((channels, n), np.float32)
    x[:, 60] = -90
    return WaveformBlock(t, 30000, np.arange(channels, dtype=np.int32), x)


def test_snapshot_cached_with_units() -> None:
    """A populated occupancy table must not replace the cache key."""
    state = UIStateStore(1)
    state.record_trace_blocks([_block(0)])
    state.record_snippets([SpikeSnippet(60, 0, np.ones(60, np.float32), 1)])
    first = state.get_statistics_snapshot()
    assert first["unit_occupancy"] == {(0, 1): 1 / 500}
    with patch.object(SessionStatisticsEngine, "snapshot", side_effect=AssertionError):
        assert state.get_statistics_snapshot() is first


def test_clock_rewind_inside_poll_preserves_both_batches() -> None:
    """The worker seals the first batch and processes the new clock from scratch."""
    state = UIStateStore(1)
    worker = AcquisitionWorker(state, "threshold_only")
    source = SyntheticDemoSource(32)
    worker.connect(source)
    old = worker._sorter
    batches = iter([[_block(1000, 128), _block(0, 128)]])
    source.poll_waveform_blocks = lambda max_blocks: next(batches, [])
    worker.start_acquisition()
    try:
        until = time.monotonic() + 2
        while time.monotonic() < until and not state.statistics_copy().current.events:
            time.sleep(0.01)
        assert worker._sorter is not old and state.epoch_id == 1
        assert [[e[1] for e in epoch.events] for epoch in state.statistics_copy().epochs] == [
            [1060], [60]
        ]
        assert state.population_events(True, 5)[0][:, 0].tolist() == [60 / 30000]
    finally:
        worker.disconnect()


def test_weighted_rates_replay_and_source_separation() -> None:
    """Compare changing channel exposure, per-channel replay rates and RHX priority."""
    state = UIStateStore(2)
    state.record_trace_blocks([_block(0, channels=2), _block(30000)])
    state.record_snippets([SpikeSnippet(t, ch, np.ones(60, np.float32))
                           for t, ch in [(60, 0), (70, 1), (80, 1), (30060, 0)]])
    np.testing.assert_allclose(state.get_firing_rates(), [1, 2])
    engine = state.statistics_copy()
    for summary in [engine.snapshot()["summary"], engine.session_summary()]:
        assert summary["rate_hz"] == summary["total_rate_hz"] == 2
        assert summary["mean_channel_rate_hz"] == 4 / 3
    assert [row["mean_channel_rate_hz"] for row in engine.rate_trend()] == [1.5, 1]
    state.record_spike_events([SpikeEvent(200, 0)])
    np.testing.assert_allclose(state.get_firing_rates(), [0.5, 0])
    assert state.get_global_kpis()["rhx_events"] == 1


@pytest.mark.parametrize("n,expected", [(100, False), (101, True)])
def test_saturation_uses_all_raw_samples(n: int, expected: bool) -> None:
    """Check both sides of 1% even after masked samples have been zeroed."""
    state = UIStateStore(1)
    pre = OnlinePreprocessor(30000, mask_bad_channels=True)
    first = _block(0, 200)
    first.samples_uv[0, :n] = 6400
    for block in (first, _block(200, 9800)):
        clean, health = pre.process(block)
        state.record_trace_blocks([clean], [health])
    assert (state.get_channel_summaries()[0].health == "saturated") == expected


def test_short_voltage_and_odd_harmonics() -> None:
    """No line inference before one second."""
    x = np.sin(2 * np.pi * 350 * np.arange(15000) / 30000)
    assert HarmonicNotchFilter(30000).detect(x) == []
    assert compute_voltage_psd(x, 30000)["harmonic_fraction"] is None


def test_rhythm_bounds_before_bincount(monkeypatch: pytest.MonkeyPatch) -> None:
    """A corrupt timestamp cannot request an unbounded histogram."""
    original = np.bincount

    def bounded(idx: np.ndarray, minlength: int) -> np.ndarray:
        assert idx.max() < 60000
        return original(idx, minlength=minlength)

    monkeypatch.setattr(np, "bincount", bounded)
    assert compute_event_rhythm_psd([0, 10**12], 30000)["power"].size


def test_acg_at_integer_milliseconds() -> None:
    """Integer lags must be mirrored exactly."""
    _, counts = _acg(np.array([0, 30, 60, 1500]), 30000)
    np.testing.assert_array_equal(counts, counts[::-1])
    assert counts.sum() == 12


def test_nonfinite_exports(tmp_path: Path) -> None:
    """Use empty CSV cells and JSON null for unavailable numeric fields."""
    engine = UIStateStore(1).statistics_copy()
    engine.impedances = {0: (np.nan, np.inf)}
    engine.current.suppressed = float("nan")
    export_session_bundle(tmp_path, engine)
    with (tmp_path / "channels.csv").open(encoding="utf-8-sig") as file:
        row = next(csv.DictReader(file))
        assert not row["impedance_phase_deg"] and not row["impedance_magnitude_ohm"]
    data = json.loads((tmp_path / "manifest.json").read_text())
    assert data["epochs"][0]["suppressed_artifacts"] is None
    assert data["session"]["suppressed_artifacts"] is None
