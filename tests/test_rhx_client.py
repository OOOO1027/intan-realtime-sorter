"""RHXClient 的 TCP 协议回归测试：用本地假 RHX 服务端替代真机硬件。

假服务端严格按 Intan RHX 3.5.2 的帧格式生成数据：

* ``5000``：``;`` 分隔的文本命令，``get`` 回 ``Return: <参数> <值>``（无换行），``set`` 无回执；
* ``5001``：4 字节魔数 ``0x2EF07A08`` + 128 帧 ×（4 字节时间戳 + 每个启用频段 2 字节字）；
* ``5002``：14 字节事件块（魔数 ``0x3AE2710F`` + 5 字节通道名 + 时间戳 + spike id）。

采样字里写入 ``32768 + channel * 8 + band_index``，因此解包结果可以直接反推
“第几个采样字属于哪个通道的哪个频段”，用于验证字序映射是否完全正确。
"""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeEvent, WaveformBlock
from intan_realtime_sorter.io.rhx_client import (
    RHXClient,
    RHXConnectionConfig,
    channel_index_from_native_name,
    native_channel_name,
    waveform_block_dtype,
)

BAND_ORDER = ("wide", "low", "high", "dc", "stim")
_BAND_ITEM = {
    "wide": "tcpdataoutputenabled",
    "low": "tcpdataoutputenabledlow",
    "high": "tcpdataoutputenabledhigh",
    "dc": "tcpdataoutputenableddc",
    "stim": "tcpdataoutputenabledstim",
    "spike": "tcpdataoutputenabledspike",
}
_ITEM_BAND = {item: band for band, item in _BAND_ITEM.items()}
_BAND_REPLY_NAME = {
    "tcpdataoutputenabled": "TCPDataOutputEnabled",
    "tcpdataoutputenabledlow": "TCPDataOutputEnabledLow",
    "tcpdataoutputenabledhigh": "TCPDataOutputEnabledHigh",
    "tcpdataoutputenableddc": "TCPDataOutputEnabledDC",
    "tcpdataoutputenabledstim": "TCPDataOutputEnabledStim",
    "tcpdataoutputenabledspike": "TCPDataOutputEnabledSpike",
}
_FRAMES = 128
_SAMPLE_RATE = 30000.0
_WAVE_MAGIC = 0x2EF07A08
_SPIKE_MAGIC = 0x3AE2710F
_TCP_SOCKET_NAMES = {
    "tcpcommandsocket": "TCPCommandSocket",
    "tcpwaveformdatasocket": "TCPWaveformDataSocket",
    "tcpspikedatasocket": "TCPSpikeDataSocket",
}


class _FakeRHX:
    """最小可用的 Intan RHX TCP 服务端替身（仅覆盖本仓库用到的命令与数据流）。"""

    def __init__(
        self,
        channels_per_port: tuple[int, ...] = (128,) * 8,
        controller_type: str = "ControllerRecordUSB3",
        sample_rate: float = _SAMPLE_RATE,
        extra_words_per_frame: int = 0,
        pre_enable: tuple[tuple[int, str], ...] = (),
        thresholds: dict[int, float] | None = None,
        data_port_status: str = "Pending",
        split_command_replies: bool = False,
    ) -> None:
        self.channels_per_port = list(channels_per_port)
        self.controller_type = controller_type
        self.sample_rate = sample_rate
        self.extra_words_per_frame = extra_words_per_frame
        self.split_command_replies = split_command_replies
        self.data_port_status = {
            "TCPWaveformDataSocket": data_port_status,
            "TCPSpikeDataSocket": data_port_status,
        }
        # RHX 三个 TCP 通信项的断线策略默认都是 Disconnected。
        self.status_on_disconnect = {
            name: "Disconnected" for name in _TCP_SOCKET_NAMES.values()
        }

        offsets: list[int] = []
        offset = 0
        for count in self.channels_per_port:
            offsets.append(offset)
            offset += count
        self.port_offsets = offsets
        self.num_channels = offset

        self.flags = {
            (channel, flag): False
            for channel in range(self.num_channels)
            for flag in (*BAND_ORDER, "spike")
        }
        for channel, flag in pre_enable:
            self.flags[(channel, flag)] = True
        self.thresholds = {channel: -50.0 for channel in range(self.num_channels)}
        if thresholds:
            self.thresholds.update(thresholds)

        self.lock = threading.Lock()
        self.stop = threading.Event()
        self._connections: list[socket.socket] = []
        self._cmd_server = self._listen()
        self._wave_server = self._listen()
        self._spike_server = self._listen()
        self.cmd_port = self._cmd_server.getsockname()[1]
        self.wave_port = self._wave_server.getsockname()[1]
        self.spike_port = self._spike_server.getsockname()[1]
        self._threads = [
            threading.Thread(target=self._serve_commands, daemon=True),
            threading.Thread(target=self._serve_waveform, daemon=True),
            threading.Thread(target=self._serve_spikes, daemon=True),
        ]

    # ---- 生命周期 -------------------------------------------------------

    @staticmethod
    def _listen() -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return sock

    def start(self) -> "_FakeRHX":
        for thread in self._threads:
            thread.start()
        return self

    def close(self) -> None:
        self.stop.set()
        for sock in (self._cmd_server, self._wave_server, self._spike_server):
            with contextlib.suppress(OSError):
                sock.close()
        with self.lock:
            connections, self._connections = self._connections, []
        for conn in connections:
            with contextlib.suppress(OSError):
                conn.close()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=2.0)

    # ---- 通道换算 -------------------------------------------------------

    def _channel_index(self, channel_part: str) -> int:
        port_letter, number = channel_part.upper().split("-")
        port = ord(port_letter) - ord("A")
        if port >= len(self.channels_per_port):
            raise ValueError(channel_part)
        count = self.channels_per_port[port]
        number_int = int(number)
        if number_int >= count:
            raise ValueError(channel_part)
        return self.port_offsets[port] + number_int

    def _native_name(self, channel: int) -> str:
        for port, (start, count) in enumerate(zip(self.port_offsets, self.channels_per_port)):
            if start <= channel < start + count:
                return f"{chr(ord('A') + port)}-{channel - start:03d}"
        raise ValueError(channel)

    # ---- 5000 命令端口 --------------------------------------------------

    def _serve_commands(self) -> None:
        try:
            conn, _ = self._cmd_server.accept()
        except OSError:
            return
        with self.lock:
            self._connections.append(conn)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buffer = ""
        with contextlib.suppress(OSError), conn:
            while not self.stop.is_set():
                try:
                    data = conn.recv(65536)
                except OSError:
                    return
                if not data:
                    return
                buffer += data.decode("latin-1")
                while ";" in buffer:
                    command, buffer = buffer.split(";", 1)
                    self._handle_command(command.strip(), conn)

    def _handle_command(self, command: str, conn: socket.socket) -> None:
        words = command.split()
        if not words:
            return
        verb = words[0].lower()
        if verb == "get" and len(words) == 2:
            param = words[1].lower()
            reply = self._reply_for_get(param).encode("latin-1")
            if self.split_command_replies and len(reply) > 2:
                if param == "runmode":
                    # 哨兵延迟到达，确保客户端不能只靠前一条回执提前返回。
                    time.sleep(0.01)
                    conn.sendall(reply)
                else:
                    conn.sendall(reply[:-1])
                    time.sleep(0.01)
                    conn.sendall(reply[-1:])
                    time.sleep(0.01)
            else:
                conn.sendall(reply)
        elif verb == "set" and len(words) == 3:
            self._apply_set(words[1].lower(), words[2].lower())

    def _reply_for_get(self, param: str) -> str:
        if param == "type":
            return f"Return: Type {self.controller_type}"
        if param == "sampleratehertz":
            return f"Return: SampleRateHertz {self.sample_rate:g}"
        if param == "runmode":
            return "Return: RunMode RunMode Run"
        if "." in param:
            socket_name, _, attribute = param.partition(".")
            key = _TCP_SOCKET_NAMES.get(socket_name)
            if key is not None and attribute == "status":
                return f"Return: {key}.status {self.data_port_status.get(key, 'Pending')}"
            if key is not None and attribute == "statusonclientdisconnect":
                return f"Return: {key}.StatusOnClientDisconnect {self.status_on_disconnect[key]}"
        if len(param) > 2 and param[1] == "." and param[0].isalpha():
            return self._reply_for_port(param[0], param[2:])
        if "-" in param and "." in param:
            channel_part, item = param.split(".", 1)
            try:
                channel = self._channel_index(channel_part)
            except ValueError:
                return "Unrecognized parameter"
            return self._reply_for_channel(channel, item)
        return "Unrecognized parameter"

    def _reply_for_port(self, port_letter: str, item: str) -> str:
        if item != "numberamplifierchannels":
            return "Unrecognized parameter"
        port = ord(port_letter.upper()) - ord("A")
        if port >= len(self.channels_per_port):
            # 与真实 RHX 一致：只创建实际存在的端口状态项，其余端口报“未识别参数”。
            return "Unrecognized parameter"
        return f"Return: NumberAmplifierChannels {self.channels_per_port[port]}"

    def _reply_for_channel(self, channel: int, item: str) -> str:
        if channel >= self.num_channels:
            return "Unrecognized parameter"
        if item == "spikethresholdmicrovolts":
            return f"Return: SpikeThresholdMicroVolts {self.thresholds[channel]:g}"
        band = _ITEM_BAND.get(item)
        if band is None:
            return "Unrecognized parameter"
        with self.lock:
            value = self.flags[(channel, band)]
        return f"Return: {_BAND_REPLY_NAME[item]} {'True' if value else 'False'}"

    def _apply_set(self, param: str, value: str) -> None:
        if "." in param:
            socket_name, _, attribute = param.partition(".")
            key = _TCP_SOCKET_NAMES.get(socket_name)
            if key is not None and attribute == "status":
                self.data_port_status[key] = (
                    "Disconnected" if value == "disconnected" else "Pending"
                )
                return
            if key is not None and attribute == "statusonclientdisconnect":
                self.status_on_disconnect[key] = (
                    "Pending" if value == "pending" else "Disconnected"
                )
                return
        if "." not in param or "-" not in param.split(".", 1)[0]:
            return
        channel_part, item = param.split(".", 1)
        try:
            channel = self._channel_index(channel_part)
        except ValueError:
            return
        if channel >= self.num_channels:
            return
        if item == "spikethresholdmicrovolts":
            with self.lock:
                self.thresholds[channel] = float(value)
            return
        band = _ITEM_BAND.get(item)
        if band is None:
            return
        with self.lock:
            self.flags[(channel, band)] = value == "true"

    # ---- 5001 波形端口 --------------------------------------------------

    def _slots(self) -> list[tuple[int, str]]:
        with self.lock:
            return [
                (channel, band)
                for channel in range(self.num_channels)
                for band in BAND_ORDER
                if self.flags[(channel, band)]
            ]

    def _serve_waveform(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self._wave_server.accept()
            except OSError:
                return
            with self.lock:
                self._connections.append(conn)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            timestamp = 0
            period = _FRAMES / self.sample_rate / 2.0  # 2 倍速推流，缩短测试时间
            with contextlib.suppress(OSError), conn:
                while not self.stop.is_set():
                    slots = self._slots()
                    words = len(slots) + self.extra_words_per_frame
                    frame_dtype = np.dtype([("timestamp", "<u4"), ("words", "<u2", (words,))])
                    frames = np.zeros(_FRAMES, dtype=frame_dtype)
                    frames["timestamp"] = np.arange(timestamp, timestamp + _FRAMES, dtype=np.uint32)
                    for position in range(len(slots), words):
                        frames["words"][:, position] = 12345
                    for position, (channel, band) in enumerate(slots):
                        frames["words"][:, position] = (
                            32768 + channel * 8 + BAND_ORDER.index(band)
                        )
                    conn.sendall(np.uint32(_WAVE_MAGIC).tobytes() + frames.tobytes())
                    timestamp += _FRAMES
                    time.sleep(period)

    # ---- 5002 Spike 端口 ------------------------------------------------

    def _serve_spikes(self) -> None:
        rng = np.random.default_rng(7)
        while not self.stop.is_set():
            try:
                conn, _ = self._spike_server.accept()
            except OSError:
                return
            with self.lock:
                self._connections.append(conn)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            timestamp = 0
            with contextlib.suppress(OSError), conn:
                while not self.stop.is_set():
                    with self.lock:
                        enabled = [
                            channel
                            for channel in range(self.num_channels)
                            if self.flags[(channel, "spike")]
                        ]
                    payload = bytearray()
                    for channel in rng.choice(
                        enabled, size=min(3, len(enabled)), replace=False
                    ).tolist() if enabled else []:
                        timestamp += 1
                        payload += np.uint32(_SPIKE_MAGIC).tobytes()
                        payload += self._native_name(channel).encode("ascii")
                        payload += np.uint32(timestamp).tobytes()
                        payload += bytes([int(rng.integers(1, 5))])
                    if payload:
                        conn.sendall(bytes(payload))
                    time.sleep(0.01)


# ---------------------------------------------------------------------------
# 夹具与工具函数
# ---------------------------------------------------------------------------


def _make_client(server: _FakeRHX) -> RHXClient:
    return RHXClient(
        RHXConnectionConfig(
            command_port=server.cmd_port,
            waveform_port=server.wave_port,
            spike_port=server.spike_port,
            socket_timeout_s=3.0,
        )
    )


@contextlib.contextmanager
def _running_client(**server_kwargs: Any) -> Iterator[tuple[_FakeRHX, RHXClient]]:
    server = _FakeRHX(**server_kwargs).start()
    client = _make_client(server)
    try:
        yield server, client
    finally:
        client.disconnect()
        server.close()


def _expected_uv(channel: int, band: str = "high") -> float:
    return float(np.float32((channel * 8 + BAND_ORDER.index(band)) * 0.195))


def _wait_until(predicate: Any, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _collect_blocks(
    client: RHXClient, count: int = 1, timeout: float = 10.0
) -> list[WaveformBlock]:
    blocks: list[WaveformBlock] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        blocks.extend(client.poll_waveform_blocks(4096))
        if len(blocks) >= count:
            break
        time.sleep(0.01)
    return blocks


def _collect_events(client: RHXClient, count: int = 1, timeout: float = 10.0) -> list[SpikeEvent]:
    events: list[SpikeEvent] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events.extend(client.poll_spike_events(8192))
        if len(events) >= count:
            break
        time.sleep(0.01)
    return events


def _wait_block_for(
    client: RHXClient, channels: list[int], timeout: float = 10.0
) -> WaveformBlock:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for block in client.poll_waveform_blocks(4096):
            if list(block.channel_indices) == channels:
                return block
        time.sleep(0.01)
    raise AssertionError(f"{timeout} 秒内没有收到通道 {channels} 的波形块")


def _assert_block_mapping(block: WaveformBlock, channels: list[int]) -> None:
    block.validate()
    assert block.samples_uv.dtype == np.float32
    assert block.samples_uv.shape == (len(channels), _FRAMES)
    assert list(block.channel_indices) == channels
    expected = np.array([_expected_uv(channel) for channel in channels], dtype=np.float32)
    np.testing.assert_allclose(block.samples_uv[:, 0], expected, atol=1e-4)


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------


def test_connect_metadata_thresholds_and_pure_helpers() -> None:
    with _running_client(
        channels_per_port=(16, 16),
        thresholds={5: -70.0},
    ) as (server, client):
        meta = client.connect()
        assert meta.num_channels == 32
        assert meta.sample_rate_hz == pytest.approx(30000.0)
        assert meta.source_name == "IntanRHX"
        assert meta.channels[5].native_name == "A-005"
        assert meta.channels[20].native_name == "B-004"
        assert meta.channels[5].threshold_uv == pytest.approx(-70.0)
        assert meta.channels[0].threshold_uv == pytest.approx(-50.0)
        assert client.is_connected() is True
        assert client.get_dropped_count() == 0

        assert native_channel_name(892) == "G-124"
        assert channel_index_from_native_name("G-124") == 892
        assert waveform_block_dtype(3).itemsize == 4 + _FRAMES * (4 + 2 * 3)


def test_playback_mode_with_fewer_ports_is_discovered() -> None:
    """Playback / 少端口控制器下只存在 A 端口，且采样率来自文件（20 kHz）。"""
    with _running_client(
        channels_per_port=(32,),
        controller_type="ControllerRecordUSB3",
        sample_rate=20000.0,
    ) as (server, client):
        meta = client.connect()
        assert meta.num_channels == 32
        assert meta.sample_rate_hz == pytest.approx(20000.0)
        assert meta.channels[31].native_name == "A-031"
        assert client.is_connected() is True

        client.set_active_waveform_channels([0, 31])
        client.start_acquisition()
        try:
            _assert_block_mapping(_wait_block_for(client, [0, 31]), [0, 31])
        finally:
            client.stop_acquisition()


def test_port_probe_handles_split_tcp_packets_and_drains_sentinel() -> None:
    """端口探测必须等待哨兵 runmode 到达，防止分包截断数字或残留回执污染阈值读取。"""
    with _running_client(
        channels_per_port=(32,),
        controller_type="ControllerRecordUSB3",
        sample_rate=20000.0,
        thresholds={0: -70.0, 31: -65.0},
        split_command_replies=True,
    ) as (server, client):
        meta = client.connect()
        assert meta.num_channels == 32
        assert meta.channels[0].threshold_uv == pytest.approx(-70.0)
        assert meta.channels[31].threshold_uv == pytest.approx(-65.0)


def test_auto_enables_data_ports_when_disconnected() -> None:
    """RHX 的 5001/5002 未点 Connect 时，start_acquisition() 应通过 5000 端口自动切到 Pending。"""
    with _running_client(
        channels_per_port=(16,),
        data_port_status="Disconnected",
    ) as (server, client):
        client.connect()
        assert server.data_port_status["TCPWaveformDataSocket"] == "Disconnected"
        client.set_active_waveform_channels([0, 1])
        client.start_acquisition()
        try:
            assert server.data_port_status["TCPWaveformDataSocket"] == "Pending"
            assert server.data_port_status["TCPSpikeDataSocket"] == "Pending"
            _assert_block_mapping(_wait_block_for(client, [0, 1]), [0, 1])
        finally:
            client.stop_acquisition()


def test_connect_arms_status_on_client_disconnect() -> None:
    """connect() 应把三个 TCP 通信项的断线策略改成 Pending。

    RHX 默认 ``StatusOnClientDisconnect=Disconnected``，客户端一断就关监听，
    下次必须人工点 Connect；改成 Pending 后断开会自动重新 listen。
    """
    with _running_client(channels_per_port=(16,)) as (server, client):
        assert server.status_on_disconnect == {
            name: "Disconnected" for name in _TCP_SOCKET_NAMES.values()
        }
        client.connect()
        assert server.status_on_disconnect == {
            name: "Pending" for name in _TCP_SOCKET_NAMES.values()
        }


def test_waveform_blocks_and_spike_events() -> None:
    with _running_client(channels_per_port=(16,)) as (server, client):
        client.connect()
        client.set_active_waveform_channels([0, 3])
        client.start_acquisition()
        try:
            blocks = _collect_blocks(client, count=3)
            assert len(blocks) >= 3
            for block in blocks[-2:]:
                _assert_block_mapping(block, [0, 3])
            events = _collect_events(client, count=1)
            assert events
            assert all(0 <= event.channel_index < 16 for event in events)
            assert all(event.spike_id > 0 for event in events)
            assert client.get_dropped_count() == 0
            assert client.last_error is None
        finally:
            client.stop_acquisition()


def test_dynamic_channel_switch_across_regions() -> None:
    with _running_client(channels_per_port=(128,) * 8) as (server, client):
        client.connect()
        client.set_active_waveform_channels([5, 33, 142, 892])
        client.start_acquisition()
        try:
            _assert_block_mapping(_wait_block_for(client, [5, 33, 142, 892]), [5, 33, 142, 892])
            client.poll_waveform_blocks(4096)

            client.set_active_waveform_channels([0, 1, 2])
            _assert_block_mapping(_wait_block_for(client, [0, 1, 2]), [0, 1, 2])
            assert server.flags[(5, "high")] is False
            assert server.flags[(0, "high")] is True
        finally:
            client.stop_acquisition()


def test_foreign_band_words_do_not_shift_channels() -> None:
    with _running_client(
        channels_per_port=(128,) * 8,
        pre_enable=((7, "wide"), (300, "low"), (900, "high")),
    ) as (server, client):
        client.connect()
        client.set_active_waveform_channels([5, 33])
        client.start_acquisition()
        try:
            _assert_block_mapping(_wait_block_for(client, [5, 33]), [5, 33])
            assert server.flags[(7, "wide")] is True
            assert server.flags[(300, "low")] is True
            assert server.flags[(900, "high")] is False
        finally:
            client.stop_acquisition()


def test_restart_acquisition_after_stop() -> None:
    with _running_client(channels_per_port=(16,)) as (server, client):
        client.connect()
        client.set_active_waveform_channels([3, 4])
        client.start_acquisition()
        try:
            _assert_block_mapping(_wait_block_for(client, [3, 4]), [3, 4])
            client.stop_acquisition()
            assert client.is_connected() is True
            client.start_acquisition()
            _assert_block_mapping(_wait_block_for(client, [3, 4]), [3, 4])
        finally:
            client.stop_acquisition()


def test_high_throughput_keeps_dropped_count_zero() -> None:
    with _running_client(channels_per_port=(64,)) as (server, client):
        client.connect()
        client.set_active_waveform_channels(list(range(64)))
        client.start_acquisition()
        try:
            total_blocks = 0
            total_events = 0
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                total_blocks += len(client.poll_waveform_blocks(4096))
                total_events += len(client.poll_spike_events(8192))
                time.sleep(0.02)
            total_blocks += len(client.poll_waveform_blocks(4096))
            total_events += len(client.poll_spike_events(8192))

            assert total_blocks > 40, f"只消费到 {total_blocks} 个波形块"
            assert total_events > 10, f"只消费到 {total_events} 个 Spike 事件"
            assert client.get_dropped_count() == 0
            assert client.last_error is None
        finally:
            client.stop_acquisition()


def test_layout_mismatch_reports_actionable_error_without_garbage() -> None:
    with _running_client(
        channels_per_port=(8,),
        extra_words_per_frame=2,
    ) as (server, client):
        client.connect()
        client.set_active_waveform_channels([1, 2])
        client.start_acquisition()
        try:
            assert _wait_until(lambda: client.last_error is not None, timeout=15.0)
            assert client.last_error is not None
            assert "对齐" in client.last_error
            assert client.poll_waveform_blocks(4096) == []
            # Spike 走独立端口，不受波形熔断影响。
            assert _collect_events(client, count=1, timeout=5.0)
        finally:
            client.stop_acquisition()


def test_concurrent_commands_are_serialized() -> None:
    with _running_client(channels_per_port=(16, 16)) as (server, client):
        client.connect()
        client.set_active_waveform_channels([0, 1])
        client.start_acquisition()
        errors: list[BaseException] = []

        def update_thresholds() -> None:
            try:
                for index in range(40):
                    client.set_channel_threshold(index % 32, -60.0 - index)
            except BaseException as exc:  # noqa: BLE001 - 失败要带回主线程断言
                errors.append(exc)

        def switch_channels() -> None:
            try:
                for index in range(12):
                    client.set_active_waveform_channels([0, 1, 2 + index % 4])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=update_thresholds, name="thresholds"),
            threading.Thread(target=switch_channels, name="channels"),
        ]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30.0)
                assert not thread.is_alive()

            assert errors == []
            assert client.is_connected() is True
            assert client.last_error is None

            # 串包的典型后果之一是“阈值/开关被写成别的通道的值”，这里比对 RHX 与本地视图。
            for channel in range(20):
                assert server.thresholds[channel] == pytest.approx(
                    client._thresholds_uv[channel]
                )
            # 最后一次切通道应为 [0, 1, 5]（index=11 -> 2 + 11 % 4 = 5）。
            assert list(client.active_waveform_channels) == [0, 1, 5]
            for channel in range(16):
                expected = channel in {0, 1, 5}
                assert server.flags[(channel, "high")] is expected
        finally:
            client.stop_acquisition()


def test_guard_paths_raise_clear_errors() -> None:
    client = RHXClient()
    with pytest.raises(RuntimeError):
        client.start_acquisition()
    with pytest.raises(RuntimeError):
        client.set_active_waveform_channels([0])
    with pytest.raises(RuntimeError):
        client.set_channel_threshold(0, -50.0)

    with _running_client(channels_per_port=(16,)) as (server, client):
        client.connect()
        with pytest.raises(ValueError):
            client.set_active_waveform_channels([1, 1])
        with pytest.raises(ValueError):
            client.set_active_waveform_channels([16])
        with pytest.raises(ValueError):
            client.set_channel_threshold(16, -50.0)


def test_read_only_never_sets_and_switch_preserves_stream() -> None:
    from dataclasses import replace

    with _running_client(channels_per_port=(16,), pre_enable=((0, "high"), (1, "high"))) as (
        server,
        c,
    ):
        c.config = replace(c.config, read_only=True)
        writes = []
        server._apply_set = lambda *args: writes.append(args)
        c.connect()
        c.set_active_waveform_channels([0])
        c.set_channel_threshold(0, -70)
        c.start_acquisition()
        _assert_block_mapping(_wait_block_for(c, [0]), [0])
        c.set_active_waveform_channels([1])
        _assert_block_mapping(_wait_block_for(c, [1]), [1])
        c.disconnect()
        assert not writes


def test_control_restores_and_switch_drops_queued_layout() -> None:
    with _running_client(channels_per_port=(16,), pre_enable=((5, "high"),)) as (server, c):
        original = server.flags.copy()
        c.connect()
        c.set_channel_threshold(0, -72)
        c.set_active_waveform_channels([0])
        c.start_acquisition()
        assert _wait_until(lambda: c.rx_stats()["waveform_ring"] >= 3)
        epoch = c.rx_stats()["layout_epoch"]
        c.set_active_waveform_channels([1])
        assert c.rx_stats()["layout_epoch"] > epoch
        for b in _collect_blocks(c, 3):
            _assert_block_mapping(b, [1])
        c.disconnect()
        assert _wait_until(lambda: server.flags == original and server.thresholds[0] == -50)
        assert set(server.status_on_disconnect.values()) == {"Disconnected"}


def test_raw_overwrite_and_internal_gap_are_visible() -> None:
    c = RHXClient()
    q = c._waveform_raw_queue
    for _ in range(q.maxsize + 1):
        c._enqueue_raw(q, b"abc", "波形")
    assert c.get_dropped_count() >= 1 and c.rx_stats()["raw_queue_drops"] == 1
    c._num_channels = 1
    c._active_channels = [0]
    c._band_flags = {0: {"high": True}}
    c._rebuild_layout()
    arr = np.zeros(2, dtype=waveform_block_dtype(1))
    arr["magic"] = _WAVE_MAGIC
    arr["frames"]["timestamp"] = np.arange(128)
    arr["frames"]["timestamp"][1] += 256
    arr["frames"]["timestamp"][1, 64:] += 10
    c._consume_waveform(bytearray(arr.tobytes()))
    stats = c.rx_stats()
    assert stats["gap_intervals"] == [(128, 256), (320, 330)]
    assert stats["timestamp_jump_count"] == stats["gap_count"] == 2
    assert stats["gap_samples"] == 138 and stats["max_gap_samples"] == 128
    assert [b.timestamp_start for b in c.poll_waveform_blocks()] == [0, 256, 330]


def test_equal_width_switch_while_decoder_holds_old_bytes() -> None:
    with _running_client(channels_per_port=(16,)) as (_, c):
        c.connect()
        c.set_active_waveform_channels([0])
        ready = threading.Event()
        release = threading.Event()
        consume = c._consume_waveform

        def pause(buf: bytearray) -> None:
            ready.set()
            release.wait(2)
            consume(buf)

        c._consume_waveform = pause
        c.start_acquisition()
        assert ready.wait(1)
        c.set_active_waveform_channels([1])
        release.set()
        blocks = _collect_blocks(c, 3)
        assert blocks
        for b in blocks:
            _assert_block_mapping(b, [1])


def test_read_only_discovers_existing_high_outside_default_page() -> None:
    from dataclasses import replace

    with _running_client(channels_per_port=(32,), pre_enable=((27, "high"),)) as (_, c):
        c.config = replace(c.config, read_only=True)
        c.connect()
        c.start_acquisition()
        assert c.active_waveform_channels == (27,)
        _assert_block_mapping(_wait_block_for(c, [27]), [27])


def test_overwrite_uses_single_layout_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a layout disappearing immediately after a read."""
    from types import SimpleNamespace
    from unittest.mock import PropertyMock

    c = RHXClient()
    q = c._waveform_raw_queue
    for i in range(q.maxsize):
        q.put_nowait((i, bytes(2048)))
    layout = PropertyMock(side_effect=[SimpleNamespace(words_per_frame=1), None])
    monkeypatch.setattr(RHXClient, "_layout", layout, raising=False)
    c._enqueue_raw(q, (1, b"x"), "波形")
    assert c.get_dropped_count() == 3 and q.full()


@pytest.mark.parametrize("step", [0, -1, 65537, 2])
def test_corrupt_frames_resync_to_next_magic(step: int) -> None:
    """Reject a corrupt clock without publishing fragments."""
    c = RHXClient()
    c._num_channels = 1
    c._active_channels = [0]
    c._band_flags = {0: {"high": True}}
    c._rebuild_layout()
    arr = np.zeros(2, dtype=waveform_block_dtype(1))
    arr["magic"] = _WAVE_MAGIC
    ticks = arr["frames"]["timestamp"]
    ticks[:] = np.arange(128)
    if step == 2:
        ticks[0] *= 2
    else:
        ticks[0, 64:] = np.arange(63 + step, 127 + step)
    ticks[1] += 512
    c._consume_waveform(bytearray(arr.tobytes()))
    assert [b.timestamp_start for b in c.poll_waveform_blocks(256)] == [512]


@pytest.mark.parametrize("reply", [None, "-51"])
def test_threshold_retry_and_repeated_writes(reply: str | None) -> None:
    """Only a known pre-session threshold may be restored."""
    from unittest.mock import Mock

    from intan_realtime_sorter.io.rhx_client import RHXProtocolError

    c = RHXClient()
    c._connected = True
    c._num_channels = 1
    c._native_names = ["A-000"]
    c._query_one = Mock(return_value=reply, side_effect=None if reply else RHXProtocolError())
    c._send_commands = Mock()
    c.set_channel_threshold(0, -63)
    c.set_channel_threshold(0, -64)
    assert c._query_one.call_count == 1 and c._send_commands.call_count == 2
    assert list(c._restore.values()) == ([reply] if reply else [])


def test_restore_in_chunks_and_wait_for_runmode() -> None:
    """Drain even a long list through a final ordered marker."""
    from unittest.mock import Mock

    c = RHXClient()
    sock = c._command_sock = Mock()
    sock.recv.return_value = b"Return: RunMode Run"
    c._restore = {str(i): "-50" for i in range(1024)}
    c._restore_settings()
    writes = [call.args[0] for call in sock.sendall.call_args_list]
    assert max(b.count(b"set ") for b in writes) <= 16
    assert b"".join(writes).count(b"set ") == 1024
    assert writes[-1].endswith(b"get runmode;") and sock.recv.called


@pytest.mark.parametrize("readonly", [True, False])
def test_switch_failure_keeps_layout_or_stops(readonly: bool) -> None:
    """A failed switch cannot advertise a working empty or partial stream."""
    from dataclasses import replace
    from unittest.mock import Mock

    from intan_realtime_sorter.io.rhx_client import RHXProtocolError

    c = RHXClient()
    c.config = replace(c.config, read_only=readonly)
    c._connected = c._running = True
    c._active_channels = [0]
    c._num_channels = 2
    c._native_names = ["A-000", "A-001"]
    c._band_flags = {0: {"high": True}, 1: {"high": False}}
    c._send_commands = Mock()
    c._query_batch = Mock(return_value=["false", "false"])
    with pytest.raises(RHXProtocolError, match="HIGH"):
        c.set_active_waveform_channels([1])
    assert c.active_waveform_channels == (0,) and c._band_flags[0]["high"]
    if readonly:
        assert c._running and not c._send_commands.called
    else:
        assert not c._running and c.last_error


def test_worker_connects_when_all_threshold_reads_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing threshold reply cannot abort the control-mode worker handshake."""
    from intan_realtime_sorter.io.rhx_client import RHXProtocolError
    from intan_realtime_sorter.ui.state import UIStateStore
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    with _running_client(channels_per_port=(16,)) as (server, client):
        query = client._query_batch

        def without_thresholds(params: list[str]) -> list[str | None]:
            if any("spikethresholdmicrovolts" in name.lower() for name in params):
                raise RHXProtocolError("no threshold reply")
            return query(params)

        monkeypatch.setattr(client, "_query_batch", without_thresholds)
        worker = AcquisitionWorker(UIStateStore(1), global_threshold_uv=-72)
        try:
            worker.connect(client)
            assert worker.is_connected and _wait_until(lambda: server.thresholds[0] == -72)
            assert not any("threshold" in k.lower() for k in client._restore)
        finally:
            worker.disconnect()
