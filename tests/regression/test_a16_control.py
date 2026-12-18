"""A-16. Real RHX control traffic must stay off the Qt event loop."""

import threading
import time

import pytest
from test_rhx_client import _running_client


@pytest.mark.parametrize("action", ["channels", "threshold"])
def test_drag_sends_only_final_command_off_ui_thread(qapp: object, action: str) -> None:
    """Check the final device state, callback thread, coalescing and UI responsiveness."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(4,)) as (server, client):
        win = MainWindow(source_factory=lambda _: client)
        win.access_combo.setCurrentText("可写")
        win.auto_threshold_check.setChecked(False)
        entered, release = threading.Event(), threading.Event()
        try:
            assert win.connect_source()
            calls = []
            name = (
                "set_active_waveform_channels" if action == "channels" else "set_channel_threshold"
            )
            send = getattr(client, name)

            def slow(*args: object) -> None:
                calls.append((threading.get_ident(), args))
                entered.set()
                # 等界面检查完旧状态再发命令，超时不能当作已放行。
                if not release.wait(2):
                    raise TimeoutError("UI did not release the simulated device write")
                send(*args)

            setattr(client, name, slow)
            for n in (1, 2, 3):
                if action == "channels":
                    win._apply_active_channels([n])
                else:
                    win.threshold_spin.setValue(-70 - n)
            deadline = time.monotonic() + 2
            while not entered.is_set() and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.002)
            assert entered.is_set() and all(t != threading.get_ident() for t, _ in calls)
            before = time.monotonic()
            win._on_ui_tick()
            assert time.monotonic() - before < 0.1
            if action == "channels":
                assert win.state.get_active_channels() == list(range(4))
            else:
                assert win.state.get_channel_threshold(0) == -50
            release.set()
            while time.monotonic() < deadline:
                qapp.processEvents()
                if action == "channels" and win.spike_panel.active_channels == [3]:
                    break
                if action == "threshold" and win.state.get_channel_threshold(0) == -73:
                    break
                time.sleep(0.005)
            if action == "channels":
                assert win.spike_panel.active_channels == [3]
                assert client.active_waveform_channels == (3,) and len(calls) == 1
            else:
                assert win.state.get_channel_threshold(0) == -73
                assert {server.thresholds[ch] for ch in range(4)} == {-73}
                assert len(calls) == 4
        finally:
            release.set()
            win.worker.disconnect()
            win.close()


def test_rejected_threshold_keeps_confirmed_detection_level(qapp: object) -> None:
    """An ignored command must not silently become the local detection level."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(1,)) as (server, client):
        win = MainWindow(source_factory=lambda _: client)
        win.access_combo.setCurrentText("可写")
        try:
            assert win.connect_source()
            original = server._apply_set

            def refuse(param: str, value: str) -> None:
                if "threshold" not in param:
                    original(param, value)

            server._apply_set = refuse
            win.auto_threshold_check.setChecked(False)
            win.threshold_spin.setValue(-91)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                qapp.processEvents()
                if "A-000" in win.connection_label.toolTip():
                    break
                time.sleep(0.005)
            assert "A-000" in win.connection_label.toolTip()
            assert win.state.get_channel_threshold(0) == server.thresholds[0] == -50
            assert win.worker.global_threshold_uv == win.threshold_spin.value() == -50
        finally:
            win.worker.disconnect()
            win.close()
