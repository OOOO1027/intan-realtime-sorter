"""Step 4 review 3/5/6. Writable device changes, reset and control receipts."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from test_a05_a17_clocks import _block
from test_rhx_client import _running_client, _wait_until

from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


@contextmanager
def _window() -> Iterator[tuple]:
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(2,)) as (server, client):
        win = MainWindow(source_factory=lambda _: client)
        win.access_combo.setCurrentText("可写")
        try:
            assert win.connect_source()
            assert _wait_until(lambda: "channels" in win.worker.controls.results(), timeout=2)
            yield win, server, client
        finally:
            win.worker.disconnect()
            win.close()


def test_writable_follows_external_high_change() -> None:
    """Change HIGH in the RHX simulator without sending any local channel request."""
    with _running_client(channels_per_port=(2,)) as (server, client):
        client.config.layout_poll_interval_s = 0.04
        state = UIStateStore(2)
        state.set_active_channels([0])
        worker = AcquisitionWorker(state, global_threshold_uv=-70)
        try:
            worker.connect(client)
            worker.start_acquisition()
            assert _wait_until(lambda: bool(state.statistics_copy().epochs), timeout=3)
            with server.lock:
                server.flags[0, "high"] = False
                server.flags[1, "high"] = True
            assert _wait_until(lambda: client.active_waveform_channels == (1,), timeout=3)
            assert _wait_until(lambda: worker.active_channels == [1], timeout=1)
            assert state.get_active_channels() == [1]
            assert state.get_channel_threshold(1) == server.thresholds[1] == -50
            assert _wait_until(
                lambda: 1 in dict(state.statistics_copy().epochs[-1].coverage), timeout=2
            )
            row = state.statistics_copy().epochs[-1].channels[1]
            assert row.stopped_sample is None
            worker.controls.submit("threshold", lambda: worker.set_global_threshold(-82))
            assert _wait_until(lambda: server.thresholds[1] == -82, timeout=2)
            assert server.thresholds[0] == -70
        finally:
            worker.disconnect()


def test_clear_dispatches_off_ui_and_reads_back(qapp: object) -> None:
    """Hold a real control send and refuse writes so requested and confirmed differ."""
    with _window() as (win, server, client):
        original = server._apply_set
        send = client.set_channel_threshold
        calls = []
        entered, release = threading.Event(), threading.Event()

        def refuse(param: str, value: str) -> None:
            if "threshold" not in param:
                original(param, value)

        def hold(ch: int, value: float) -> None:
            calls.append((threading.current_thread().name, ch, value))
            entered.set()
            release.wait(0.5)
            send(ch, value)

        server._apply_set = refuse
        server.thresholds.update({0: -61, 1: -62})
        client.set_channel_threshold = hold
        win.state.record_trace_blocks([_block(500, 128)])
        try:
            win.clear_btn.click()
            assert entered.wait(2)
            assert calls == [("RHXControl", 0, -50)]
            before = time.monotonic()
            win._on_ui_tick()
            assert time.monotonic() - before < 0.1
            assert win.state.get_channel_threshold(0) == -50
        finally:
            release.set()
        assert _wait_until(lambda: win.state.get_channel_threshold(1) == -62, timeout=2)
        assert _wait_until(lambda: _clear_shown(win), timeout=2)
        assert win.threshold_spin.value() == (-61 - 62) / 2
        assert "-62 ~ -61" in win.auto_threshold_label.text()
        assert calls == [("RHXControl", 0, -50), ("RHXControl", 1, -50)]
        for ch, value in server.thresholds.items():
            assert win.state.get_channel_threshold(ch) == value
            assert all(m._thresholds_uv[ch] == value for m in win.worker._models())
        assert win.state.statistics_copy().epochs[-1].sealed


def _clear_shown(win: object) -> bool:
    win._receive_controls()
    return "清除中" not in win.auto_threshold_label.text()


def test_clear_keeps_unsent_threshold(qapp: object) -> None:
    """Apply the pending manual edit before resetting the display."""
    with _window() as (win, server, client):
        win.auto_threshold_check.setChecked(False)
        win.threshold_spin.setValue(-91)
        win.clear_btn.click()
        assert _wait_until(lambda: _clear_shown(win), timeout=2)
        assert server.thresholds == {0: -91, 1: -91}
        assert win.worker.global_threshold_uv == -91
        assert not win.worker._auto_threshold_enabled
        assert not win.auto_threshold_check.isChecked() and win.threshold_spin.value() == -91


def test_disconnect_never_falls_back_to_synchronous_control(qapp: object) -> None:
    """Pause the disconnect task between queue closure and source detachment."""
    with _window() as (win, server, client):
        assert win.start_acquisition()
        entered, release = threading.Event(), threading.Event()
        stop = win.worker.stop_acquisition
        writes = []

        def hold() -> None:
            entered.set()
            release.wait(3)
            stop()

        win.worker.stop_acquisition = hold
        client.set_channel_threshold = lambda *args: writes.append(threading.current_thread().name)
        try:
            win.acquire_btn.click()
            assert entered.wait(2)
            win.auto_threshold_check.click()
            win.clear_btn.click()
            assert writes == []
            assert win.worker.controls is not None
        finally:
            release.set()
        win._op_thread.join(3)
        qapp.processEvents()
        assert not win.worker.is_connected and win.worker.controls is None


@pytest.mark.parametrize("edit", ["mode", "multiplier"])
def test_failed_auto_edit_restores_confirmed_widgets(qapp: object, edit: str) -> None:
    """Failure must undo optimistically displayed mode and multiplier without re-sending."""
    with _window() as (win, server, client):
        calls = []

        def reject(*args: object) -> None:
            calls.append(args)
            raise TimeoutError("模拟阈值命令失败")

        client.set_channel_threshold = reject
        if edit == "mode":
            win.auto_threshold_check.click()
        else:
            win.multiplier_combo.setCurrentIndex(1)
        assert _wait_until(lambda: bool(calls), timeout=2)
        assert _wait_until(lambda: _receipt_shown(win), timeout=1)
        assert win.auto_threshold_check.isChecked() == win.worker._auto_threshold_enabled is True
        assert win.multiplier_combo.currentData() == win.worker._auto_threshold_multiplier == 4.5
        assert win.multiplier_combo.isEnabled() and not win.threshold_spin.isEnabled()
        assert len(calls) == 1


def _receipt_shown(win: object) -> bool:
    win._receive_controls()
    return win.auto_threshold_label.text() != "阈值等待读回"


def test_pending_multiplier_keeps_wait_label(qapp: object) -> None:
    """Rolling values from the previous setting cannot overwrite an in-flight status."""
    with _window() as (win, server, client):
        win.worker._auto_threshold_values[0] = -81
        win.multiplier_combo.setCurrentIndex(1)
        win._on_ui_tick()
        assert win.auto_threshold_label.text() == "阈值等待读回"


def test_missing_readback_does_not_confirm_mode(qapp: object) -> None:
    """A protocol failure is reported by RHXClient as a missing readback, not a raise."""
    from intan_realtime_sorter.io.rhx_client import RHXProtocolError

    with _window() as (win, server, client):
        verify = client._write_verified

        def missing(*args: object, **kwargs: object) -> None:
            raise RHXProtocolError("模拟阈值回执丢失")

        client._write_verified = missing
        try:
            win.auto_threshold_check.click()
            assert _wait_until(lambda: _receipt_shown(win), timeout=2)
            assert client.rx_stats()["threshold_readbacks"][0][2] is None
            assert win.auto_threshold_check.isChecked() and win.worker._auto_threshold_enabled
        finally:
            client._write_verified = verify


def test_local_channel_write_waits_for_threshold_readback(qapp: object) -> None:
    """An incomplete local channel command must not look like an external layout change."""
    with _window() as (win, server, client):
        client.config.layout_poll_interval_s = 0.04
        # 只有手动模式会在换道时写入阈值。自动模式仅读取新道的设备值。
        win.auto_threshold_check.click()
        win.threshold_spin.setValue(-70)
        assert _wait_until(lambda: _receipt_shown(win), 2)
        win.worker.set_active_channels([0])
        assert win.start_acquisition()
        server.thresholds[1] = -61
        send = client.set_channel_threshold
        entered, release = threading.Event(), threading.Event()

        def hold(ch: int, value: float) -> None:
            entered.set()
            release.wait(2)
            send(ch, value)

        client.set_channel_threshold = hold
        try:
            win._apply_active_channels([1])
            assert entered.wait(2)
            assert client.active_waveform_channels == (1,)
            time.sleep(0.15)
            assert win.worker.active_channels == win.state.get_active_channels() == [0]
        finally:
            release.set()
        assert _wait_until(lambda: win.worker.active_channels == [1], timeout=2)
        assert server.thresholds[1] == win.state.get_channel_threshold(1) == -70
