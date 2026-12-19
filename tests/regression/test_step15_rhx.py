"""A10 / E1 / E6. Query only, keeping independent WIDE evidence if transmitted."""

import socket

import numpy as np
import pytest
from test_rhx_client import _make_client, _running_client, _wait_until


def test_rhx_get_only_bandwidth() -> None:
    """Keep unavailable settings unknown, and read every supported field."""
    with _running_client(channels_per_port=(32,)) as (server, _):
        commands = []
        handle = server._handle_command
        settings = {
            "version": "3.5.2",
            "actualdspcutofffreqhertz": "1.16",
            "dspenabled": "True",
            "actuallowerbandwidthhertz": "0.095",
            "actualupperbandwidthhertz": "7604",
            "highpassfiltercutofffreqhertz": "250",
        }

        def respond(command: str, conn: socket.socket) -> None:
            """Serve the optional globals over the same socket as the layout."""
            commands.append(command)
            key = command.split()[-1].lower()
            if key in settings:
                conn.sendall(f"Return: {key} {settings[key]}".encode())
            else:
                handle(command, conn)

        server._handle_command = respond
        client = _make_client(server)
        try:
            client.connect()
            assert all(c.startswith("get ") for c in commands)
            assert settings.keys() <= {c.split()[-1].lower() for c in commands}
            info = client.get_source_info()
            assert info["version"] == "3.5.2" and info["command_port"] == server.cmd_port
            assert info["rhx_settings"]["dsp_enabled"] is True
            assert info["rhx_settings"]["dsp_cutoff_hz"] == 1.16
            assert info["rhx_settings"]["highpass_hz"] == 250
            assert info["rhx_settings"]["notch_hz"] is None
        finally:
            client.disconnect()


def test_rhx_keeps_pre_highpass_voltage() -> None:
    """WIDE is carried separately, preserving HIGH and mixed channel order."""
    with _running_client(
        channels_per_port=(32,), pre_enable=((0, "wide"), (0, "high"), (1, "high"))
    ) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([0, 1])
            client.start_acquisition()
            blocks = []
            assert _wait_until(lambda: blocks.extend(client.poll_waveform_blocks()) or blocks)
            first = blocks[0]
            assert hasattr(first, "raw_samples_uv")
            np.testing.assert_allclose(first.samples_uv[:, 0], [0.39, 1.95])
            np.testing.assert_allclose(first.raw_samples_uv[:, 0], [0, 1.95])
            assert first.wide_channels == (0,)
        finally:
            client.disconnect()


@pytest.mark.parametrize(
    "synthetic,playback,mode",
    [
        (None, None, "unknown"),
        ("False", "False", "live"),
        ("True", "False", "simulation"),
        ("False", "True", "playback"),
    ],
)
def test_rhx_source_modes_do_not_assume_live_hardware(
    synthetic: str | None, playback: str | None, mode: str
) -> None:
    """Only negative playback and synthetic replies together identify live hardware."""
    with _running_client(channels_per_port=(32,)) as (server, _):
        handle = server._handle_command
        settings = {"highpassfiltercutofffreqhertz": "350"}
        if synthetic and playback:
            settings.update(synthetic=synthetic, playback=playback)

        def respond(command: str, conn: socket.socket) -> None:
            """Support an older server as well as all transport modes."""
            assert command.startswith("get ")
            key = command.split()[-1].lower()
            if key in settings:
                conn.sendall(f"Return: {key} {settings[key]}".encode())
            else:
                handle(command, conn)

        server._handle_command = respond
        client = _make_client(server)
        try:
            client.connect()
            info = client.get_source_info()
            assert info["mode"] == mode
            assert info["detection"]["highpass_hz"] == 350
        finally:
            client.disconnect()
