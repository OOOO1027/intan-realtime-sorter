"""Step 4 review 1/2. Only compare cuts expressed in the same device clock."""

from pathlib import Path

import numpy as np
import pytest
from test_a05_a17_clocks import _block
from test_b07_replay import _recording
from test_rhx_client import _wait_until


def test_wait_for_first_block_after_epoch_change(qapp: object) -> None:
    """An empty epoch has no cut even when a previous epoch reached ten minutes."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow()
    try:
        win.state.record_trace_blocks([_block(17_999_872, 128)])
        win._refresh_rate_summary()
        win.state.new_epoch("manual_threshold")
        win._refresh_rate_summary()
        win._show_rate_cut({"received_sample": 18_000_000})
        text = win.heatmap_panel.rate_summary.text()
        assert "等待本段首包" in text and "距已收数据" not in text
        assert win.state.active_summary()["as_of_sample"] is None
        assert win.state.get_status_snapshot().as_of_sample is None
        win.state.record_trace_blocks([_block(18_000_000, 128)])
        win._refresh_rate_summary()
        win._show_rate_cut({"received_sample": 18_000_428})
        assert "10.0 ms" in win.heatmap_panel.rate_summary.text()
    finally:
        win.close()


@pytest.mark.parametrize("first", [1_800_000, -30_000])
def test_replay_lag_uses_recorded_ticks(qapp: object, tmp_path: Path, first: int) -> None:
    """Run the RHD reader with signed ticks and a gap, including its sealed result."""
    from devtools.replay_source import RHDReplaySource
    from intan_realtime_sorter.ui.main_window import MainWindow

    recording = _recording(tmp_path)
    ticks = np.arange(first, first + 128, dtype="<i4")
    ticks[64:] += 300
    ticks.tofile(recording / "time.dat")
    source = RHDReplaySource(recording, speed=0, bandpass=False)
    win = MainWindow(source_factory=lambda _: source)
    try:
        assert win.connect_source() and win.start_acquisition()
        assert _wait_until(lambda: not win.worker.is_running, timeout=2)
        win._refresh_rate_summary()
        text = win.heatmap_panel.rate_summary.text()
        assert f"统计截至样点 {first + 428}" in text and "距已收数据 0.0 ms" in text
        stats = source.rx_stats()
        assert stats["samples"] == 128
        assert stats["received_sample"] == first + 428
        assert stats["received_clock_id"] == win.state.get_status_snapshot().clock_id
        win._show_rate_cut({"samples": 128})
        assert "距已收数据 0.0 ms" in win.heatmap_panel.rate_summary.text()
    finally:
        win.close()


def test_replay_clock_follows_rewind_and_loop(tmp_path: Path) -> None:
    """A backwards tick within a pass and a repeat of the file each start a new clock."""
    from devtools.replay_source import RHDReplaySource

    recording = _recording(tmp_path)
    ticks = np.arange(1000, 1128, dtype="<i4")
    ticks[64:] -= 500
    ticks.tofile(recording / "time.dat")
    source = RHDReplaySource(recording, speed=0, loop=True, bandpass=False)
    try:
        source.connect()
        source.start_acquisition()
        for clock, end in enumerate((1064, 628, 1064, 628)):
            assert len(source.poll_waveform_blocks(1)) == 1
            stats = source.rx_stats()
            assert (stats.get("received_clock_id"), stats.get("received_sample")) == (clock, end)
    finally:
        source.disconnect()
