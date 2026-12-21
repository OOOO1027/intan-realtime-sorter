"""A-10. Live statistics cuts must not hold acquisition up for unused history or grades."""

import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from test_a05_a17_clocks import _block, _peak

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.statistics import _Trace
from intan_realtime_sorter.ui.state import UIStateStore


def _with_signal() -> UIStateStore:
    state = UIStateStore(1)
    for i in range(4):
        state.set_channel_threshold(0, -40 - i)
        block = _block(30000 * i, 30000)
        block.samples_uv[:] = np.random.default_rng(i).normal(0, 4, (1, 30000))
        block.samples_uv[0, 100] = -120
        state.record_trace_blocks([block])
        state.record_snippets([_peak(30000 * i + 100)])
    return state


def test_cut_does_not_copy_old_thresholds(tmp_path: Path) -> None:
    """Capture a prefix without replaying it. Export that exact prefix after later edits."""
    state = _with_signal()
    trace = state._statistics.current.traces[0]
    expected = tuple(trace.history)

    class CheckedList(list):
        walked = False

        def __iter__(self):
            self.walked = True
            return super().__iter__()

    entries = CheckedList(trace.history)
    trace.history = entries
    report = state.statistics_copy()
    assert not entries.walked
    state.set_channel_threshold(0, -99)
    state.record_trace_blocks([_block(120000, 128)])
    history = report.epochs[0].channels[0].threshold_history
    assert len(history) == 4 and history == expected
    assert history[-1] == expected[-1] and history[::-1] == expected[::-1]
    with pytest.raises(IndexError):
        _ = history[4]
    with pytest.raises(IndexError):
        _ = history[-5]
    assert state.statistics_copy().epochs[0].channels[0].threshold_history[-1] == (120000, -99)
    folder = export_session_bundle(tmp_path / "snapshot", report)
    with (folder / "channels.csv").open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert row["threshold_history"] == json.dumps(expected)


def test_group_count_skips_unread_grades_and_freezes_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Later changes to noise, polarity and the threshold must not change a captured grade."""
    state = _with_signal()
    expected = tuple(state.statistics_copy().epochs[0].units)
    calls = []
    measure = _Trace.measure

    def count(self: _Trace, fs: float) -> tuple:
        calls.append(fs)
        return measure(self, fs)

    monkeypatch.setattr(_Trace, "measure", count)
    snapshot = state.statistics_copy().epochs[0]
    assert len(snapshot.units) == 1 and not calls
    state.set_channel_threshold(0, -90)
    state.record_trace_blocks([_block(120000, 90000)])
    state.record_snippets([_peak(120010)])
    assert tuple(snapshot.units) == expected
    assert snapshot.units[0] == expected[0] and len(calls) == 1
    assert tuple(state.statistics_copy().epochs[0].units) != expected


def test_grade_read_does_not_block_a_new_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block the quality reader, then commit a waveform before allowing it to finish."""
    state = _with_signal()
    started, release = threading.Event(), threading.Event()
    measure = _Trace.measure

    def pause(self: _Trace, fs: float) -> tuple:
        started.set()
        release.wait(3)
        return measure(self, fs)

    monkeypatch.setattr(_Trace, "measure", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = pool.submit(lambda: tuple(state.statistics_copy().epochs[0].units))
        try:
            assert started.wait(1)
            writer = pool.submit(state.record_trace_blocks, [_block(120000, 128)])
            writer.result(timeout=1)
            assert state.get_status_snapshot().as_of_sample == 120128
        finally:
            release.set()
        assert reader.result(timeout=1)[0].n_spikes == 4
