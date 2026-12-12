"""无需监听端口即可测试的 RHX 字节流边界。"""

import socket

import numpy as np
import pytest

from intan_realtime_sorter.io import rhx_client as rhx


@pytest.mark.parametrize("sentinel", [b"", b"2Return: RunMode R"])
def test_port_timeout_cannot_commit_a_prefix(monkeypatch, sentinel):
    monkeypatch.setattr(rhx, "_PORT_PROBE_TIMEOUT_S", 0.04)
    client = rhx.RHXClient()
    with _command_pair(client) as peer:
        peer.sendall(b"Return: NumberAmplifierChannels 3" + sentinel)
        with pytest.raises(rhx.RHXProtocolError, match="RunMode"):
            client._probe_port_count("a")
        assert not client.is_connected() and client._command_sock is None
        assert not client._command_rx


def _command_pair(client):
    client._connected = True
    client._command_sock, peer = socket.socketpair()
    return peer


def test_batch_without_complete_sentinel_invalidates_session(monkeypatch):
    monkeypatch.setattr(rhx, "_COMMAND_READ_TIMEOUT_MIN_S", 0.04)
    client = rhx.RHXClient()
    with _command_pair(client) as peer:
        peer.sendall(b"Return: SampleRateHertz 20000Return: RunMode Ru")
        with pytest.raises(rhx.RHXProtocolError, match="RunMode"):
            client._query_one("sampleratehertz")
        assert not client.is_connected() and not client._command_rx


def _decoder():
    client = rhx.RHXClient()
    client._num_channels = 1
    client._sample_rate_hz = 20000
    client._active_channels = [0]
    client._band_flags = {0: {"high": True}}
    client._raw_name_to_index = {b"A-000": 0}
    client._rebuild_layout()
    return client


def _packet(start, jump=0):
    packet = np.zeros(1, dtype=rhx.waveform_block_dtype(1))
    packet["magic"] = rhx.RHX_WAVEFORM_MAGIC_NUMBER
    stamps = np.arange(128, dtype=np.int64) + start
    stamps[64:] += jump
    packet["frames"]["timestamp"] = stamps.astype(np.uint32)
    packet["frames"]["words"] = 32768
    return packet.tobytes()


def test_gap_inside_block_is_never_reconstructed_as_continuous():
    client = _decoder()
    client._consume_waveform(bytearray(_packet(0) + _packet(128, 100) + _packet(356)))
    assert [b.timestamp_start for b in client.poll_waveform_blocks()] == [0, 356]
    assert client.get_dropped_count() == 1
    assert client.stream_gaps >= 1


def test_timestamp_rollover_is_continuous_for_waveforms_and_events():
    client = _decoder()
    modulus = 1 << 32
    client._consume_waveform(bytearray(_packet(modulus - 64) + _packet(64)))
    assert [b.timestamp_start for b in client.poll_waveform_blocks()] == [
        modulus - 64,
        modulus + 64,
    ]
    payload = rhx.RHX_SPIKE_MAGIC_BYTES + b"A-000" + (70).to_bytes(4, "little") + bytes([1])
    client._consume_spikes(bytearray(payload))
    assert client.poll_spike_events()[0].timestamp == modulus + 70
    assert client.stream_gaps == client.get_dropped_count() == 0


def test_jump_between_blocks_is_visible_and_duplicate_blocks_fail_closed():
    client = _decoder()
    client._consume_waveform(bytearray(_packet(0) + _packet(256)))
    assert client.stream_gaps == 1
    assert [b.timestamp_start for b in client.poll_waveform_blocks()] == [0, 256]
    with pytest.raises(rhx.RHXProtocolError, match="回退"):
        client._consume_waveform(bytearray(_packet(256)))
    assert not client.poll_waveform_blocks()
