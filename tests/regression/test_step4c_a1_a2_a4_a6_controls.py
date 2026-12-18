"""Step 4c A1, A2, A4, A6. Exercise the real control queue and RHX protocol."""

import threading

import numpy as np
import pytest
from test_a05_a17_clocks import _block
from test_rhx_client import _running_client, _wait_until
from test_step4_review_03_05_06_controls import _receipt_shown, _window

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.io.rhx_client import RHXClient, RHXProtocolError
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _lose_reads(client: RHXClient, channels: set[int]) -> None:
    verify = client._write_verified
    keys = {f"A-{ch:03d}.spikethresholdmicrovolts" for ch in channels}

    def lose(updates: dict[str, str], *, strict: bool = True) -> dict[str, str]:
        reply = verify(updates, strict=strict)
        if keys.intersection(updates):
            raise RHXProtocolError("写入后的读回丢失")
        return reply

    client._write_verified = lose


@pytest.mark.parametrize("action", ["manual", "auto", "clear"])
def test_partial_threshold_readback(qapp: object, action: str) -> None:
    """Keep the fifth channel's last confirmed value, applying all other readbacks."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(16,)) as (server, client):
        win = MainWindow(default_sorter="online_gmm_multichannel", source_factory=lambda _: client)
        win.access_combo.setCurrentText("可写")
        try:
            assert win.connect_source()
            controls = win.worker.controls
            assert _wait_until(lambda: not controls.is_busy("channels"), 2)
            if action == "auto":
                win.auto_threshold_check.click()
                assert _wait_until(lambda: _receipt_shown(win), 2)
            if action != "manual":
                # 清除和切自动都请求 -50，设备拒绝并返回当前的 -80。
                server.thresholds.update(dict.fromkeys(range(16), -80))
                apply = server._apply_set

                def refuse(param: str, value: str) -> None:
                    if "threshold" not in param:
                        apply(param, value)

                server._apply_set = refuse
            win.state.record_trace_blocks([_block(0, 128)])
            missing = {4} if action == "manual" else {4, 5}
            _lose_reads(client, missing)
            if action == "clear":
                win.clear_btn.click()
            elif action == "auto":
                win.auto_threshold_check.click()
            else:
                win.auto_threshold_check.click()
                win.threshold_spin.setValue(-80)
            assert _wait_until(
                lambda: not controls.is_busy("threshold") and not controls.is_busy("clear"), 3
            )
            win._on_ui_tick()
            assert set(server.thresholds.values()) == {-80}
            expected = [-50 if ch in missing else -80 for ch in range(16)]
            assert [win.state.get_channel_threshold(ch) for ch in range(16)] == expected
            for model in win.worker._models():
                assert [model._thresholds_uv[ch] for ch in range(16)] == expected
            assert win.state.statistics_copy().epochs[0].sealed
            assert win.auto_threshold_check.isChecked() == (action != "manual")
            for ch in missing:
                assert f"A-{ch:03d} 阈值未确认" in win.connection_label.toolTip()
            assert "未确认" in win.auto_threshold_label.text()
        finally:
            win.worker.disconnect()
            win.close()


def test_manual_range_matches_readbacks(qapp: object) -> None:
    """Show the median and both endpoints, keeping the unseen-channel default separate."""
    with _window() as (win, server, client):
        server.thresholds.update({0: -61, 1: -62})
        apply = server._apply_set

        def refuse(param: str, value: str) -> None:
            if "threshold" not in param:
                apply(param, value)

        server._apply_set = refuse
        win.auto_threshold_check.click()
        win.threshold_spin.setValue(-80)
        assert _wait_until(lambda: _receipt_shown(win), 2)
        assert win.worker.global_threshold_uv == -50
        assert win.threshold_spin.value() == -61.5
        assert "手动阈值" in win.auto_threshold_label.text()
        assert "-62 ~ -61" in win.auto_threshold_label.text()


@pytest.mark.parametrize("missing", [False, True])
def test_external_high_uses_device_threshold(missing: bool) -> None:
    """Follow the external HIGH switch without silently applying the local default."""
    with _running_client(channels_per_port=(2,), thresholds={1: -55}) as (server, client):
        client.config.layout_poll_interval_s = 0.04
        state = UIStateStore(2)
        state.set_active_channels([0])
        worker = AcquisitionWorker(state, global_threshold_uv=-70)
        try:
            worker.connect(client)
            worker.start_acquisition()
            reply = server._reply_for_get

            def read(param: str) -> str:
                if missing and param == "a-001.spikethresholdmicrovolts":
                    return "Return: SpikeThresholdMicroVolts unknown"
                return reply(param)

            server._reply_for_get = read
            with server.lock:
                server.thresholds[1] = -63
                server.flags[0, "high"] = False
                server.flags[1, "high"] = True
            assert _wait_until(lambda: worker.active_channels == [1], 3)
            assert server.thresholds[1] == -63
            level = -55 if missing else -63
            assert state.get_channel_threshold(1) == level
            assert all(m._thresholds_uv[1] == level for m in worker._models())
            warning = client.rx_stats()["threshold_warning"]
            assert ("A-001 阈值未确认" in warning) == missing
            assert _wait_until(
                lambda: bool(state.statistics_copy().epochs[-1].channels[1].threshold_history)
                if state.statistics_copy().epochs else False, 2
            )
            assert state.statistics_copy().epochs[-1].channels[1].threshold_history[0][1] == level
        finally:
            worker.disconnect()


def test_failed_local_high_keeps_last_device_value(qapp: object) -> None:
    """After HIGH succeeds, a lost threshold receipt must not confirm the request."""
    with _window() as (win, server, client):
        win.worker.set_active_channels([0])
        win.worker.set_global_threshold(-70)
        _lose_reads(client, {1})
        win._apply_active_channels([1])
        assert _wait_until(lambda: not win.worker.controls.is_busy("channels"), 2)
        win._on_ui_tick()
        assert server.thresholds[1] == -70 and win.worker.active_channels == [1]
        assert win.state.get_channel_threshold(1) == -50
        assert "A-001 阈值未确认" in win.connection_label.toolTip()


def test_disconnect_finishes_completed_clear(qapp: object) -> None:
    """A clear that finished during disconnect still closes the old detail window."""
    with _window() as (win, server, client):
        assert win.start_acquisition()
        win._open_channel_detail(0)
        dialog = win._detail_dialogs[0]
        assert dialog.isVisible()
        send = client.set_channel_threshold
        entered, release = threading.Event(), threading.Event()

        def hold(ch: int, value: float) -> None:
            entered.set()
            assert release.wait(4)
            send(ch, value)

        client.set_channel_threshold = hold
        try:
            win.clear_btn.click()
            assert entered.wait(2)
            win.acquire_btn.click()
            assert win._op_inflight
        finally:
            release.set()
        win._op_thread.join(4)
        qapp.processEvents()
        assert not win._op_inflight and not win.worker.is_connected
        assert not win._detail_dialogs and not dialog.isVisible()


def _noise_second(worker: AcquisitionWorker, client: RHXClient, second: int, level: int) -> None:
    channels = np.array(worker.active_channels, np.int32)
    data = np.empty((len(channels), 30000), np.float32)
    data[:, ::2], data[:, 1::2] = -level, level
    data[1::2] *= -1
    block = WaveformBlock(second * 30000, 30000, channels, data)
    with worker._control_lock, worker._sorter_lock:
        client._next_sample = (second + 1) * 30000
        worker._ingest([(0, block)], [], client, False)


@pytest.mark.parametrize("change_multiplier", [False, True])
def test_writable_auto_writes_once_per_estimate(change_multiplier: bool) -> None:
    """Count real threshold SETs and measured 5002 exclusions over ten voltage seconds."""
    with _running_client(channels_per_port=(16,)) as (server, client):
        worker = AcquisitionWorker(UIStateStore(16), "threshold_only")
        worker.set_active_channels(range(16))
        writes = []
        apply = server._apply_set

        def count(param: str, value: str) -> None:
            if param.endswith(".spikethresholdmicrovolts"):
                writes.append((param, int(value)))
                # 让设备时钟在每条写命令期间走一点，过渡区间才有可量的长度。
                client._next_sample += 1
            apply(param, value)

        server._apply_set = count
        try:
            worker.connect(client)
            controls = worker.controls
            for second in range(10):
                if change_multiplier and second == 5:
                    client._next_sample += 128
                    controls.submit("threshold", lambda: worker.set_auto_threshold(True, 3.5))
                    assert _wait_until(lambda: not controls.is_busy("threshold"), 2)
                    assert controls.results()["threshold"] == ""
                _noise_second(worker, client, second, 4 + second)
                assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
                assert not any(controls.results().values())
            edges = worker.state._statistics._write_edges
            expected = [-27, -42] if change_multiplier else [-27]
            assert (len(writes), len(edges) // 2) == (16 * len(expected), len(expected))
            assert writes == [
                (f"a-{ch:03d}.spikethresholdmicrovolts", value)
                for value in expected for ch in range(16)
            ]
            assert len(edges) == 2 * len(expected)
            assert edges[:2] == [(0, 30000), (0, 30016)]
            assert set(server.thresholds.values()) == {expected[-1]}
            assert worker.auto_threshold_values == server.thresholds
            for ch, value in server.thresholds.items():
                assert worker.state.get_channel_threshold(ch) == value
                assert worker._sorter._thresholds_uv[ch] == value
        finally:
            worker.disconnect()


def test_writable_rolling_levels_wait_for_readback(qapp: object) -> None:
    """Keep the first confirmed levels through changes during and after a delayed receipt."""
    with _window() as (win, server, client):
        entered, release = threading.Event(), threading.Event()
        send = client.set_channel_threshold
        calls = []

        def pause(ch: int, value: float) -> None:
            assert threading.current_thread().name == "RHXControl"
            calls.append(ch)
            entered.set()
            assert release.wait(4)
            send(ch, value)

        client.set_channel_threshold = pause
        try:
            _noise_second(win.worker, client, 0, 4)
            assert entered.wait(2)
            _noise_second(win.worker, client, 1, 8)
            assert win.state.get_channel_threshold(0) == server.thresholds[0] == -50
        finally:
            release.set()
        assert _wait_until(lambda: not win.worker.controls.is_busy("rolling"), 2)
        _noise_second(win.worker, client, 2, 12)
        assert _wait_until(lambda: not win.worker.controls.is_busy("rolling"), 2)
        assert calls == [0, 1]
        assert win.state.get_channel_threshold(0) == -27
        assert win.worker.auto_threshold_values[0] == server.thresholds[0] == -27
        assert win.worker._sorter._thresholds_uv[0] == -27


@pytest.mark.parametrize("action", ["auto", "clear"])
def test_writable_auto_explicit_reestimate(qapp: object, action: str) -> None:
    """A user action applies the most recent valid noise once, even after a lost receipt."""
    with _window() as (win, server, client):
        controls = win.worker.controls
        _noise_second(win.worker, client, 0, 4)
        assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
        if action == "auto":
            win.auto_threshold_check.click()
            assert _wait_until(lambda: _receipt_shown(win), 2)
        _noise_second(win.worker, client, 1, 8)
        assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
        previous = client.last_threshold(1)
        _lose_reads(client, {1})
        if action == "auto":
            win.auto_threshold_check.click()
            assert _wait_until(lambda: _receipt_shown(win), 2)
        else:
            win.clear_btn.click()
            assert _wait_until(lambda: not controls.is_busy("clear"), 2)
        assert set(server.thresholds.values()) == {-53}
        _noise_second(win.worker, client, 2, 12)
        assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
        assert set(server.thresholds.values()) == {-53}
        assert win.state.get_channel_threshold(0) == -53
        assert win.state.get_channel_threshold(1) == previous
        assert client.rx_stats()["threshold_unconfirmed"] == (1,)
        for model in win.worker._models():
            assert [model._thresholds_uv[ch] for ch in range(2)] == [-53, previous]


def test_writable_auto_calibration_estimates_once() -> None:
    """Use a valid calibration interval for the model and hold its confirmed thresholds."""
    with _running_client(channels_per_port=(2,)) as (server, client):
        worker = AcquisitionWorker(UIStateStore(2), "threshold_only")
        # 采集线程正常轮询、执行校准，测试单独送入有确定幅度的电压。
        client.poll_clocked_waveforms = lambda max_blocks: []
        client.poll_clocked_events = lambda max_events: []
        try:
            worker.connect(client)
            worker.start_acquisition()
            controls = worker.controls
            _noise_second(worker, client, 0, 4)
            assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
            assert set(server.thresholds.values()) == {-27}
            worker.request_calibration(duration_s=0.1, min_blocks=1)
            _noise_second(worker, client, 1, 8)
            assert _wait_until(lambda: not worker.state.get_status_snapshot().calibrating, 3)
            assert worker._sorter.is_calibrated
            assert set(server.thresholds.values()) == {-53}
            _noise_second(worker, client, 2, 12)
            assert _wait_until(lambda: not controls.is_busy("rolling"), 2)
            assert worker.auto_threshold_values == server.thresholds == {0: -53, 1: -53}
            assert worker._sorter._thresholds_uv[0] == -53
        finally:
            worker.disconnect()


def test_writable_auto_lost_first_receipt_does_not_repeat(qapp: object) -> None:
    """Do not retry a failed first estimate on the next second of noise."""
    with _window() as (win, server, client):
        _lose_reads(client, {0, 1})
        for second in range(3):
            _noise_second(win.worker, client, second, 4 + second)
            assert _wait_until(lambda: not win.worker.controls.is_busy("rolling"), 2)
        assert server.thresholds == {0: -27, 1: -27}
        assert client.rx_stats()["threshold_unconfirmed"] == (0, 1)
        assert not win.worker.auto_threshold_values
        assert win.state.get_channel_threshold(0) == win.worker._sorter._thresholds_uv[0] == -50


def test_writable_auto_preserves_rhx_before_estimation_and_on_selection() -> None:
    """Neither connecting nor selecting HIGH may overwrite a device level in auto mode."""
    with _running_client(channels_per_port=(2,), thresholds={0: -65, 1: -75}) as (server, client):
        state = UIStateStore(2)
        state.set_active_channels([0])
        worker = AcquisitionWorker(state, "threshold_only")
        try:
            worker.connect(client)
            at_connect = state.get_channel_threshold(0)
            _noise_second(worker, client, 0, 4)
            assert _wait_until(lambda: not worker.controls.is_busy("rolling"), 2)
            server.thresholds[1] = -83
            entered, release = threading.Event(), threading.Event()
            reply = server._reply_for_get

            def hold(param: str) -> str:
                if param == "a-001.spikethresholdmicrovolts":
                    entered.set()
                    release.wait(4)
                return reply(param)

            server._reply_for_get = hold
            try:
                worker.controls.submit("channels", lambda: worker.set_active_channels([0, 1]))
                assert entered.wait(2)
                assert client.active_waveform_channels == (0, 1)
                assert worker.active_channels == state.get_active_channels() == [0]
            finally:
                release.set()
            assert _wait_until(lambda: not worker.controls.is_busy("channels"), 2)
            assert worker.active_channels == state.get_active_channels() == [0, 1]
            _noise_second(worker, client, 1, 8)
            assert _wait_until(lambda: not worker.controls.is_busy("rolling"), 2)
            assert at_connect == -65
            assert server.thresholds == {0: -27, 1: -83}
            assert state.get_channel_threshold(1) == worker._sorter._thresholds_uv[1] == -83
            # 换回曾估过的道，不能让旧自动值在下一次重建模型时覆盖新读数。
            worker.controls.submit("channels", lambda: worker.set_active_channels([1]))
            assert _wait_until(lambda: not worker.controls.is_busy("channels"), 2)
            server.thresholds[0] = -74
            worker.controls.submit("channels", lambda: worker.set_active_channels([0]))
            assert _wait_until(lambda: not worker.controls.is_busy("channels"), 2)
            assert worker.auto_threshold_values[0] == -74
            assert state.get_channel_threshold(0) == worker._sorter._thresholds_uv[0] == -74
        finally:
            worker.disconnect()


def test_mixed_levels_survive_model_replacement(qapp: object) -> None:
    """Rebuilding the detector must preserve previous device-specific values."""
    with _window() as (win, server, client):
        _lose_reads(client, {1})
        win.auto_threshold_check.click()
        win.threshold_spin.setValue(-80)
        assert _wait_until(lambda: _receipt_shown(win), 2)
        model = win.worker.switch_sorter("online_kmeans")
        assert [model._thresholds_uv[ch] for ch in range(2)] == [-80, -50]
