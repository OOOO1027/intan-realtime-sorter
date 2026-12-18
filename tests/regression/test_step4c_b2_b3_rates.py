"""Step 4c B2/B3. A missing denominator is different from a known silent channel."""

import numpy as np
import pytest
from test_a05_a17_clocks import _block

from devtools.demo_source import SyntheticDemoSource
from intan_realtime_sorter.core.types import SpikeEvent, WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import OnlinePreprocessor


@pytest.mark.parametrize("sealed", [False, True])
def test_saturated_channel_cannot_fill_top16(qapp: object, sealed: bool) -> None:
    """Keep the silent channel with voltage, even when it ties the masked one at zero."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    src = SyntheticDemoSource(2, "pure_noise")
    win = MainWindow(source_factory=lambda _: src)
    try:
        assert win.connect_source()
        x = np.empty((2, 30000), np.float32)
        x[0, ::2], x[0, 1::2] = -6300, 6300
        x[1] = np.random.default_rng(13).normal(0, 5, 30000)
        block = WaveformBlock(0, 30000, np.arange(2, dtype=np.int32), x)
        pre = OnlinePreprocessor(30000, {0: "normal", 1: "normal"})
        parts = pre.process(block)
        win.state.commit_batch([p.block for p in parts], [], [], None, {}, processed=parts)
        if sealed:
            win.state.new_epoch("stop")
        bad, silent = win.state.statistics_copy().epochs[0].channels
        assert bad.saturated_samples == 30000 and bad.effective_samples == 0
        assert bad.status == "已屏蔽" and silent.local_rate_hz == 0
        win._refresh_rate_summary()
        win.heatmap_panel.top16_btn.click()
        assert win.worker.active_channels == [1]
        assert win.state.excluded_channels() == {0}
    finally:
        win.close()


@pytest.mark.parametrize("sealed", [False, True])
def test_lost_events_without_voltage_show_unknown(qapp: object, sealed: bool) -> None:
    """Display an unknown rate after loss, even for subsequent clean batches."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    src = SyntheticDemoSource(2, "pure_noise")
    win = MainWindow(source_factory=lambda _: src)
    try:
        assert win.connect_source()
        state = win.state
        for second in range(3):
            start = second * 30000
            losses = {"spike_channels": (0, 1), "spike_dropped_events": int(second > 0)}
            state.commit_batch(
                [_block(start, 30000)], [], [(0, SpikeEvent(start + 40, 1))], None, losses
            )
            if second == 0:
                assert state.get_firing_rates()[1] == 1 and 1 not in state.excluded_channels()
        if sealed:
            state.new_epoch("stop")
        row = state.statistics_copy().epochs[0].channels[1]
        assert row.rhx_rate_hz is row.local_rate_hz is None and "未知" in row.rhx_status
        rates = state.get_firing_rates()
        win.snaps_panel.set_channel(1)
        win.snaps_panel.refresh_from_state(state, rates)
        assert "未知" in win.snaps_panel._info_label.text()
        win.spike_panel._rows[1].update_from_state(state, rates[1])
        assert "未知" in win.spike_panel._rows[1].header.text()
        win._open_channel_detail(1)
        assert "未知" in win._detail_dialogs[1].summary_label.text()
        panel = win.heatmap_panel
        panel.update_heatmap(rates, [0, 1], {}, state.excluded_channels())
        panel._on_channel_hovered(1)
        assert "未知" in panel._hover_label.text()
        win._refresh_rate_summary()
        panel.top16_btn.click()
        assert win.worker.active_channels == [0]
        assert state.excluded_channels() == {1} and rates[0] == 0
    finally:
        win.close()
