"""A-10. Full history must neither delay new arrivals nor live in snapshot tuples."""

import csv
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from test_a05_a17_clocks import _block, _peak

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.ring_buffer import BoundedRingBuffer
from intan_realtime_sorter.core.types import SpikeEvent
from intan_realtime_sorter.ui.state import UIStateStore


def _prefill(count: int) -> UIStateStore:
    state = UIStateStore(1)
    state.record_trace_blocks([_block(0, count + 2000)])
    for base in range(0, count, 2000):
        state.commit_batch(
            [], [], [(0, SpikeEvent(t, 0)) for t in range(base, base + 2000)], None, {}
        )
    return state


def test_snapshot_cost_is_independent_of_old_events() -> None:
    """A 100-fold larger log cannot force a full recount or array copy on refresh."""
    durations = []
    for n in (2000, 200000):
        state = _prefill(n)
        elapsed = []
        for _ in range(5):
            t0 = time.perf_counter()
            epoch = state.statistics_copy().epochs[0]
            elapsed.append(time.perf_counter() - t0)
            assert len(epoch.events) == epoch.channels[0].rhx_events == n
        durations.append(np.median(elapsed))
    assert durations[1] < max(0.003, 6 * durations[0]), durations


def test_refresh_can_drain_new_arrivals_before_overwrite() -> None:
    """A small ring with a 10 ms budget must drain during continuous full refresh."""
    state = _prefill(600000)
    ring = BoundedRingBuffer(10)
    # 独立时钟每毫秒到一条。按经过的时间补齐，避免发送线程也因统计占用解释器而慢下来。
    start = time.perf_counter()
    sent = 0
    while sent < 80:
        state.statistics_copy()
        due = min(80, int(1000 * (time.perf_counter() - start)))
        for t in range(sent, due):
            ring.push(SpikeEvent(600000 + t, 0))
        sent = due
        state.commit_batch([], [], [(0, s) for s in ring.pop_all(10)], None, {})
        time.sleep(0.0005)
    assert ring.dropped_count == 0
    assert state.statistics_copy().epochs[0].channels[0].rhx_events == 600080


def test_sealed_history_and_live_cut_are_bounded_and_repeatable(tmp_path: Path) -> None:
    """Retain a fixed prefix without holding the rows after a new epoch starts."""
    tracemalloc.start()
    try:
        state = _prefill(80000)
        state.record_snippets([_peak(70), _peak(120)])
        cut = state.statistics_copy()
        state.commit_batch([], [], [(0, SpikeEvent(80001, 0))], None, {})
        state.new_epoch("clear")
        resident = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert resident < 6_000_000, resident
    assert len(state.statistics_copy().epochs[0].events) == 80003
    for name in ("a", "b"):
        path = export_session_bundle(tmp_path / name, cut)
        with (path / "events.csv").open(encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            for t in range(80000):
                assert int(next(rows)["timestamp_sample"]) == t
            assert [int(r["timestamp_sample"]) for r in rows] == [70, 120]


def test_late_voltage_does_not_keep_all_waiting_packets_in_ram() -> None:
    """Even a long voltage pause must retain event order and the live pending cut."""
    state = UIStateStore(1)
    tracemalloc.start()
    try:
        for start in range(0, 100000, 2000):
            events = [(0, SpikeEvent(t, 0)) for t in range(start, start + 2000)]
            state.commit_batch([], [], events, None, {})
        cut = state.statistics_copy()
        used = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert used < 6_000_000, used
    assert len(cut.pending) == 100000
    state.commit_batch([_block(0, 55555)], [], [], None, {})
    partial = state.statistics_copy()
    state.commit_batch([_block(55555, 44445)], [], [], None, {})
    final = state.statistics_copy()
    assert [r.timestamp_sample for r in partial.pending] == list(range(55555, 100000))
    assert len(partial.epochs[0].events) == 55555
    assert not final.pending and [r.timestamp_sample for r in final.epochs[0].events] == list(
        range(100000)
    )
    assert [r.timestamp_sample for r in cut.pending] == list(range(100000))


def test_streaming_csv_does_not_block_qt(
    qapp: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow export must leave the GUI responsive and use the original cut."""
    import threading

    from PySide6.QtWidgets import QFileDialog

    from intan_realtime_sorter.ui import main_window

    win = main_window.MainWindow()
    started, release = threading.Event(), threading.Event()
    threads = []

    def export(path: Path, report: object) -> Path:
        threads.append(threading.get_ident())
        started.set()
        release.wait(1)
        return export_session_bundle(path, report)

    monkeypatch.setattr(main_window, "export_session_bundle", export)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(win, "_confirm_export", lambda text: True)
    try:
        win.state.commit_batch([_block(0, 128)], [_peak(75)], [], None, {})
        win.export_btn.click()
        assert started.wait(1) and threads[0] != threading.get_ident()
        win.state.commit_batch([_block(128, 128)], [_peak(151)], [], None, {})
        win._on_ui_tick()
        assert not win.export_btn.isEnabled()
    finally:
        release.set()
        win.close()
    (target,) = tmp_path.rglob("events.csv")
    with target.open(encoding="utf-8-sig") as stream:
        assert [row["timestamp_sample"] for row in csv.DictReader(stream)] == ["75"]


def test_refresh_skips_retired_groups_but_keeps_current_exposure() -> None:
    """An old label with no new spikes still acquires more complete time windows."""
    state = UIStateStore(1)
    state.commit_batch([_block(0, 6059)], [_peak(t, t) for t in range(1, 6059)], [], None, {})
    before = state.statistics_copy().epochs[0]
    durations = []
    for k in range(5):
        state.commit_batch([_block(6059 + k * 120, 120)], [_peak(6110 + k * 120)], [], None, {})
        start = time.perf_counter()
        after = state.statistics_copy().epochs[0]
        durations.append(time.perf_counter() - start)
        assert len(after.units) == 6058
    assert np.median(durations) < 0.005, durations
    assert before.units[0].n_spikes == 1 and after.units[0].n_spikes == 6
    assert before.units[-1].occupied_windows == 0 and after.units[-1].occupied_windows == 1
    assert before.units[-1].valid_windows == 100 and after.units[-1].valid_windows == 110
    assert after.units[-1].local_rate_hz == 30000 / 6659
    assert after.channels[0].isi_pairs == 5 and not after.channels[0].isi_violations


def test_raster_does_not_redraw_labels_outside_window() -> None:
    """Past groups stay in the export without leaving empty rows on a live raster."""
    state = UIStateStore(1)
    state.commit_batch([_block(0, 180128)], [_peak(70, 17), _peak(180050, 18)], [], None, {})
    assert state.get_raster_snapshot([0], window_seconds=5).row_unit_ids == [18]
    assert [u.unit_id for u in state.statistics_copy().epochs[0].units] == [17, 18]


def test_export_confirmation_does_not_read_unmatched_history() -> None:
    """The preview must show exact channel names using bounded metadata."""
    from dataclasses import replace

    from intan_realtime_sorter.core.export import describe_export

    class MetadataOnly:
        def __len__(self) -> int:
            return len(before.pending)

        def __iter__(self) -> None:
            raise AssertionError("确认窗口不能从历史文件读取事件")

    state = UIStateStore(3)
    for start in range(0, 100000, 2000):
        events = [(0, SpikeEvent(t, t // 50000)) for t in range(start, start + 2000)]
        state.commit_batch([], [], events, None, {})
    before = state.statistics_copy()
    state.commit_batch([_block(0, 50000)], [], [(None, SpikeEvent(50001, 2))], None, {})
    after = state.statistics_copy()
    preview = describe_export(replace(before, pending=MetadataOnly()))
    assert "100000 条，单列通道 A-000, A-001" in preview
    assert "50001 条，单列通道 A-001, A-002" in describe_export(after)


@pytest.mark.parametrize("size", [100, 20000])
def test_storage_failure_stops_and_reports_missing_history(
    monkeypatch: pytest.MonkeyPatch, qapp: object, size: int
) -> None:
    """A failing spool must never leave a healthy running status or export success."""
    from test_a03_batch import _ManualSource
    from test_rhx_client import _wait_until

    from intan_realtime_sorter.ui.main_window import MainWindow

    def unavailable() -> None:
        raise OSError("模拟磁盘已满")

    monkeypatch.setattr(tempfile, "TemporaryFile", unavailable)
    win = MainWindow()
    src = _ManualSource()
    src.blocks = [_block(0, 25000)]
    src.events = [SpikeEvent(i, 0) for i in range(size)]
    worker = win.worker
    worker.connect(src)
    try:
        worker.start_acquisition()
        if size == 100:
            assert _wait_until(lambda: bool(worker.state.statistics_copy().epochs), 2)
            worker.stop_acquisition()
        assert _wait_until(lambda: not worker.is_running, timeout=3)
        status = worker.state.get_status_snapshot()
        assert not status.running and "模拟磁盘已满" in status.last_error
        win._on_ui_tick()
        assert "模拟磁盘已满" in win.connection_label.toolTip()
        with pytest.raises(OSError, match="模拟磁盘已满"):
            worker.state.statistics_copy()
    finally:
        win.close()
