"""Exercise deferred thresholds, persistent status and ranking with missing results."""

import pytest
from test_b01_b25_ui import MainWindow, Qt, QTest, _block, _display, _peak
from test_rhx_client import _wait_until
from test_step4_review_03_05_06_controls import _window
from test_step4c_a1_a2_a4_a6_controls import _noise_second
from test_step5c_r1_r2_r3 import _receipt

pytest_plugins = ("test_b01_b25_ui",)


def test_u4_eof_clear_never_writes_a_stale_multiplier(qapp: object) -> None:
    """End a writable stream, preset 3.5 sigma, clear, and start on the same device."""
    with _window() as (w, server, client):
        w.show()
        client.poll_clocked_waveforms = lambda max_blocks: []
        client.poll_clocked_events = lambda max_events: []
        client.ended = False
        assert w.start_acquisition()
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        assert server.thresholds == {0: -27, 1: -27}
        _noise_second(w.worker, client, 1, 8)
        client.ended = True
        assert _wait_until(lambda: not w.worker.is_running, 2)
        _display(w)
        assert w.worker.thresholds_deferred
        writes = []
        apply = server._apply_set

        def record(param: str, value: str) -> None:
            if "threshold" in param:
                writes.append((param, value))
            apply(param, value)

        server._apply_set = record
        w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
        QTest.mouseClick(w.clear_btn, Qt.LeftButton)
        _receipt(w, "clear")
        print("U4 writes during clear", writes)
        assert not writes and w.worker.threshold_settings.multiplier == 3.5
        client.ended = False
        assert w.start_acquisition()
        _noise_second(w.worker, client, 2, 8)
        _receipt(w, "rolling")
        print("U4 writes after restart", writes, server.thresholds)
        assert len(writes) == 2 and server.thresholds == {0: -42, 1: -42}
        w.disconnect_source()


def test_u5_status_survives_temporary_messages(window: MainWindow) -> None:
    """An export notification must leave the stream state visible."""
    window.connection_label.setText("部分数据流中断")
    window.statusBar().clearMessage()
    assert window.connection_label.isVisible()
    window.statusBar().showMessage("导出完成", 8000)
    assert window.connection_label.isVisible()


@pytest.mark.parametrize("button", ["top16_btn", "top32_btn", "sorted_only_btn"])
def test_u6_wait_for_epoch_ranking(window: MainWindow, button: str) -> None:
    """Available raw evidence must not bypass the still-pending display summary."""
    w = window
    w.worker.set_active_channels([0, 22])
    w.state.commit_batch([_block([22])], [_peak(120, 22)], [], None, {})
    assert w._epoch is None
    before = w.worker.active_channels
    getattr(w.heatmap_panel, button).click()
    assert w.worker.active_channels == before
    assert "等待本段统计" in w.heatmap_panel.filter_hint_label.text()
