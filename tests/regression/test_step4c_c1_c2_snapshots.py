"""Step 4c C1/C2. Sealed keys and independent readers of per-snapshot details."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_a10_refresh_cut import _with_signal

from intan_realtime_sorter.core.statistics import _Trace


def test_sealed_epoch_and_threshold_prefix_are_hashable() -> None:
    """A frozen prefix must hash like the tuple it compares equal to."""
    state = _with_signal()
    state.new_epoch("stop")
    epoch = state.statistics_copy().epochs[0]
    assert epoch.sealed
    row = epoch.channels[0]
    as_tuple = row._replace(threshold_history=tuple(row.threshold_history))
    assert row == as_tuple
    assert {row: 1}[as_tuple] == 1
    assert {epoch: 2}[state.statistics_copy().epochs[0]] == 2


def test_sealing_does_not_wait_for_another_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pause an export during measurement while the second reader seals the same signal."""
    state = _with_signal()
    live = state.statistics_copy().epochs[0]
    started, release = threading.Event(), threading.Event()
    measure = _Trace.measure

    def pause_first(trace: _Trace, fs: float) -> tuple:
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return measure(trace, fs)

    monkeypatch.setattr(_Trace, "measure", pause_first)
    with ThreadPoolExecutor(max_workers=2) as pool:
        export = pool.submit(tuple, live.units)
        try:
            assert started.wait(2)
            stop = pool.submit(state.new_epoch, "stop")
            stop.result(timeout=1)
            sealed = state.statistics_copy().epochs[0]
            assert sealed.sealed and sealed.units[0].n_spikes == 4
        finally:
            release.set()
        assert export.result(timeout=2) == sealed.units
