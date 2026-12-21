"""B-23. A cached measurement must identify its cut separately from compute cost."""

import time

from test_a05_a17_clocks import _block


def test_visible_sample_cut_and_lag_follow_cached_summary(qapp: object) -> None:
    """A later committed block changes lag before the next card refresh."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow()
    try:
        win.state.record_trace_blocks([_block(3000, 600)])
        win._refresh_rate_summary()
        win.state.record_trace_blocks([_block(3600, 300)])
        win._last_heatmap_t = time.perf_counter()
        win._on_ui_tick()
        assert "批计算耗时" in win.latency_label.text() and "延迟" not in win.latency_label.text()
        assert win.state.active_summary()["as_of_sample"] == 3900
        text = win.heatmap_panel.rate_summary.text()
        assert "3600" in text and "10.0 ms" in text
        win._refresh_rate_summary()
        assert "3900" in win.heatmap_panel.rate_summary.text()
    finally:
        win.close()


def test_received_clock_precedes_analysis_and_detects_rewind() -> None:
    """The voltage decoder cut can advance even while analysis is paused."""
    from test_a06_rhx_ticks import _client, _wave

    client = _client()
    _wave(client, 90000)
    before = client.rx_stats()
    assert before.get("received_sample") == 90128
    assert before["received_clock_id"] == 0
    _wave(client, 0)
    after = client.rx_stats()
    assert (after["received_clock_id"], after["received_sample"]) == (1, 128)
