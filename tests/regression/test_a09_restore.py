"""A-09. Compare against RHX itself, including ignored commands and operator edits."""

from test_rhx_client import _running_client, _wait_until


def test_threshold_readback_and_ignored_restore_are_reported() -> None:
    """A silent refusal must not overwrite the last verified value."""
    with _running_client(channels_per_port=(2,), thresholds={0: -70}) as (server, client):
        meta = client.connect()
        client.set_channel_threshold(0, -41.6)
        assert meta.channels[0].threshold_uv == server.thresholds[0] == -42
        assert client.rx_stats()["threshold_readbacks"][0] == (-41.6, -42, -42.0)
        apply = server._apply_set

        def refuse_threshold(param: str, value: str) -> None:
            """RHX has no acknowledgement for set."""
            if "threshold" not in param:
                apply(param, value)

        server._apply_set = refuse_threshold
        client.set_channel_threshold(0, -99)
        assert client.rx_stats()["threshold_readbacks"][0] == (-99.0, -99, -42.0)
        assert meta.channels[0].threshold_uv == -42
        assert "A-000" in (client.last_error or "")
        client.disconnect()
        assert server.thresholds[0] == -42
        assert "A-000.spikethresholdmicrovolts" in client.rx_stats()["restore_failures"]
        assert "恢复" in (client.last_error or "")
        assert set(server.status_on_disconnect.values()) == {"Disconnected"}


def test_restore_all_except_operator_changes() -> None:
    """Do not overwrite an operator's newer settings during disconnect."""
    with _running_client(
        channels_per_port=(4,),
        thresholds={0: -70, 1: -63},
        pre_enable=((3, "high"),),
        data_port_status="Disconnected",
    ) as (server, client):
        client.connect()
        client.set_active_waveform_channels([0, 1])
        client.start_acquisition()
        client.set_channel_threshold(0, -41.6)
        client.set_channel_threshold(1, -44)
        client._query_one("runmode")
        with server.lock:
            server.thresholds[1] = -81
            server.flags[0, "spike"] = False
        client.disconnect()
        assert server.thresholds[0] == -70 and server.thresholds[1] == -81
        assert server.flags[3, "high"] and not server.flags[0, "high"]
        assert not any(server.flags[i, "spike"] for i in range(4))
        assert set(server.data_port_status.values()) == {"Disconnected"}
        assert set(server.status_on_disconnect.values()) == {"Disconnected"}
        stats = client.rx_stats()
        assert not stats["restore_failures"]
        assert set(stats["restore_skipped"]) == {
            "A-001.spikethresholdmicrovolts",
            "A-000.tcpdataoutputenabledspike",
        }


def test_bad_original_read_on_exit_does_not_block_other_restores() -> None:
    """An unreadable setting must be isolated and its neighbours restored."""
    with _running_client(channels_per_port=(4,), thresholds={0: -70, 1: -63}) as (server, client):
        client.connect()
        client.set_channel_threshold(0, -51)
        client.set_channel_threshold(1, -52)
        reply = server._reply_for_channel

        def corrupt(channel: int, item: str) -> str:
            """Make only one pre-restore value unverifiable."""
            if channel == 1 and item == "spikethresholdmicrovolts":
                return "Return: SpikeThresholdMicroVolts unknown"
            return reply(channel, item)

        server._reply_for_channel = corrupt
        client.disconnect()
        assert server.thresholds[0] == -70
        assert server.thresholds[1] == -52
        assert client.rx_stats()["restore_failures"] == ["A-001.spikethresholdmicrovolts"]
        assert set(server.status_on_disconnect.values()) == {"Disconnected"}


def test_threshold_refusal_is_visible_in_window(qapp) -> None:
    """Do not confirm success to an operator when RHX ignored the threshold."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with _running_client(channels_per_port=(1,)) as (server, client):
        win = MainWindow(source_factory=lambda _: client)
        try:
            if hasattr(win, "access_combo"):
                win.access_combo.setCurrentIndex(win.access_combo.findText("可写"))
            assert win.connect_source()
            apply = server._apply_set

            def refuse(param: str, value: str) -> None:
                """Reject threshold writes without a response."""
                if "threshold" not in param:
                    apply(param, value)

            server._apply_set = refuse
            win.auto_threshold_check.setChecked(False)
            win.threshold_spin.setValue(-91)
            # 自动模式连接时不发初值，首条手动命令读回前还没有该道的回执。
            assert _wait_until(
                lambda: client.rx_stats()["threshold_readbacks"].get(0) == (-91, -91, -50), 2
            )
            win._on_ui_tick()
            assert "成功" not in win._toast.text()
            assert "A-000" in win.connection_label.toolTip()
            assert server.thresholds[0] == -50
        finally:
            win.worker.disconnect()
            win.close()


def test_clamped_threshold_restores_first_and_subsequent_writes() -> None:
    """A device clamp still changes RHX and must be reverted on disconnect."""
    with _running_client(channels_per_port=(2,), thresholds={0: -70, 1: -66}) as (server, client):
        client.connect()
        client.set_channel_threshold(1, -42)
        apply = server._apply_set

        def clamp(param: str, value: str) -> None:
            """Limit an out-of-range value at the device."""
            apply(param, "-500" if "threshold" in param and value == "-1000" else value)

        server._apply_set = clamp
        for channel in (0, 1):
            client.set_channel_threshold(channel, -1000)
            assert server.thresholds[channel] == -500
            assert client.rx_stats()["threshold_readbacks"][channel] == (-1000, -1000, -500)
        client.disconnect()
        assert server.thresholds == {0: -70, 1: -66}
        assert not client.rx_stats()["restore_skipped"]
        assert not client.rx_stats()["restore_failures"]


def test_already_restored_threshold_is_not_an_operator_conflict() -> None:
    """Leave a subsequent operator edit intact without a spurious warning."""
    with _running_client(channels_per_port=(1,), thresholds={0: -70}) as (server, client):
        client.connect()
        client.set_channel_threshold(0, -42)
        client.set_channel_threshold(0, -70)
        server.thresholds[0] = -81
        client.disconnect()
        assert server.thresholds[0] == -81
        assert not client.rx_stats()["restore_skipped"]
        assert not client.last_error
