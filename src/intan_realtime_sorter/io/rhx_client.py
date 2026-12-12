"""Intan RHX 实时 TCP 客户端（``BaseDataSource`` 的硬件实现）。

三个端口的协议均以 Intan RHX 3.5.2 官方源码 ``Engine/Threads/tcpdataoutputthread.cpp``
与 ``GUI/Widgets/tcpdisplay.cpp`` 为准：

``5000`` 命令端口
    以 ``;`` 分隔的文本命令。``set <参数> <值>`` 成功时没有任何回执；``get <参数>``
    返回 ``Return: <参数> <值>``，且相邻回执之间**没有换行符**，因此只能按
    ``Return:`` 标记切分回执流。

``5001`` 波形端口
    每个数据块 = 4 字节魔数 ``0x2EF07A08`` + 128 帧；每帧 = 4 字节时间戳
    （uint32，逐采样点递增 1）+ 若干 2 字节采样字。采样字按 RHX 内部通道顺序
    （``A-000`` → ``H-127``，再往后才是辅助/数字通道）逐通道排列，同一通道内部按
    WIDE → LOW → HIGH → DC → STIM 的频段顺序排列，且只有被勾选输出的频段才会出现。
    采样值是原始 ADC 计数（uint16，零点 32768，标度 0.195 µV/count）。

``5002`` Spike 端口
    每个事件是 14 字节定长块 = 4 字节魔数 ``0x3AE2710F`` + 5 字节原生通道名
    （如 ``A-005``）+ 4 字节时间戳 + 1 字节 spike ID（0 表示该采样点无脉冲）。

线程红线（AGENTS.md 第 3 节）：接收线程只做三件事——``recv`` 原始字节、
``numpy.frombuffer`` 向量化解包、把结果推入 ``BoundedRingBuffer``。分选、文件写入、
日志落盘与任何 GUI 调用一律不在此线程中执行。
"""

from __future__ import annotations

import logging
import re
import socket
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.ring_buffer import BoundedRingBuffer
from ..core.types import AcquisitionMetadata, ChannelConfig, SpikeEvent, WaveformBlock
from .base import BaseDataSource

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intan RHX TCP 协议常量
# ---------------------------------------------------------------------------

RHX_FRAMES_PER_BLOCK = 128
RHX_WAVEFORM_MAGIC_NUMBER = 0x2EF07A08
RHX_SPIKE_MAGIC_NUMBER = 0x3AE2710F
RHX_SPIKE_ID_NONE = 0
RHX_SPIKE_CHUNK_BYTES = 14

RHX_WAVEFORM_MAGIC_BYTES = RHX_WAVEFORM_MAGIC_NUMBER.to_bytes(4, "little")
RHX_SPIKE_MAGIC_BYTES = RHX_SPIKE_MAGIC_NUMBER.to_bytes(4, "little")

#: RHX 内部每个放大器通道可单独开启的 TCP 频段；元组顺序即 5001 流内的字序。
RHX_BAND_ORDER: tuple[str, ...] = ("wide", "low", "high", "dc", "stim")

_BAND_ITEM_BY_NAME: dict[str, str] = {
    "wide": "tcpdataoutputenabled",
    "low": "tcpdataoutputenabledlow",
    "high": "tcpdataoutputenabledhigh",
    "dc": "tcpdataoutputenableddc",
    "stim": "tcpdataoutputenabledstim",
}
_SPIKE_ITEM_NAME = "tcpdataoutputenabledspike"
_THRESHOLD_ITEM_NAME = "spikethresholdmicrovolts"

#: 每个可独立开关的 TCP 输出项；``spike`` 不占 5001 流的采样字，但同样需要探测。
_SPIKE_FLAG = "spike"
_ITEM_BY_FLAG: dict[str, str] = {**_BAND_ITEM_BY_NAME, _SPIKE_FLAG: _SPIKE_ITEM_NAME}

#: 只有 RHS 刺激/记录控制器才存在 DC 与 STIM 两个频段。
_STIM_ONLY_BANDS: tuple[str, ...] = ("dc", "stim")

#: RHX 最多 8 个 SPI 端口（RHD Recording Controller）；实际端口数靠逐个探测，
#: 因为 Playback / Synthetic / 少端口控制器只会创建实际存在的端口状态项。
_MAX_SPI_PORTS = 8
_PORT_PROBE_TIMEOUT_S = 2.0
_STIM_CONTROLLER_TYPE = "ControllerStimRecord"

#: 命令端口按块发送：每条命令独立成段，避免 RHX 端按 ``;`` 切分时截断命令。
_COMMAND_CHUNK = 16
_COMMAND_PAUSE_S = 0.0005
#: 单次问询最多携带多少个参数；1024 通道的批量 ``get`` 会拆成多个子批次下发。
_COMMAND_BATCH_SIZE = 256
#: 单批回执超时：1024 通道真机上 RHX 在 Qt 主循环里串行处理命令，需要留足余量。
_COMMAND_READ_TIMEOUT_MIN_S = 3.0
_COMMAND_READ_TIMEOUT_PER_PARAM_S = 0.01

_RECV_CHUNK_BYTES = 1 << 18
_RECV_TIMEOUT_S = 0.02
_RECV_BUFFER_BYTES = 1 << 20
_RESYNC_WARNING_INTERVAL_S = 2.0
#: RHX 在客户端断开后要过一小会儿才会重新监听；连接失败时按这个节奏重试。
_CONNECT_RETRIES = 6
_CONNECT_RETRY_DELAY_S = 0.2
_CONNECT_ATTEMPT_TIMEOUT_S = 1.0
#: 连续多少个数据块都无法对齐就判定为“布局未知”，停止波形解析并给出可操作提示。
_MAX_WAVEFORM_RESYNC_STREAK = 100

#: 回执之间没有换行符，只能靠 ``Return:`` 标记切分：值取到下一个标记之前。
_RETURN_MARKER_RE = re.compile(r"Return:\s*(\S+)\s+(.*?)(?=Return:\s|\Z)", re.DOTALL)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

#: 5002 定长事件块：4 + 5 + 4 + 1 = 14 字节，无对齐填充。
_SPIKE_CHUNK_DTYPE = np.dtype(
    [
        ("magic", "<u4"),
        ("native_name", "S5"),
        ("timestamp", "<u4"),
        ("spike_id", "u1"),
    ]
)


class RHXConnectionError(RuntimeError):
    """无法建立或维持与 Intan RHX 的 TCP 连接。"""


class RHXProtocolError(RuntimeError):
    """收到与 Intan RHX TCP 协议约定不符的数据。"""


# ---------------------------------------------------------------------------
# 纯函数工具：命令格式化、通道名换算、帧布局
# ---------------------------------------------------------------------------


def format_enable_high_command(native_name: str, enabled: bool) -> str:
    """生成开关指定通道 HIGH 频段波形 TCP 输出的控制指令。"""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledhigh {flag}"


def format_enable_spike_command(native_name: str, enabled: bool) -> str:
    """生成开关指定通道 Spike 事件 TCP 输出的控制指令。"""
    flag = "true" if enabled else "false"
    return f"set {native_name}.tcpdataoutputenabledspike {flag}"


def format_set_threshold_command(native_name: str, threshold_uv: float) -> str:
    """生成设置指定通道 Spike 检测阈值（µV）的控制指令。"""
    return f"set {native_name}.{_THRESHOLD_ITEM_NAME} {int(round(threshold_uv))}"


def native_channel_name(channel_index: int) -> str:
    """把全局 0 基通道序号换算成 RHX 原生通道名（如 ``892`` -> ``G-124``）。"""
    if channel_index < 0:
        raise ValueError(f"通道索引不能为负数，实际为 {channel_index}")
    port = channel_index // RHX_FRAMES_PER_BLOCK
    if port >= 26:
        raise ValueError(f"通道索引 {channel_index} 超出 Intan 端口命名范围")
    return f"{chr(ord('A') + port)}-{channel_index % RHX_FRAMES_PER_BLOCK:03d}"


def channel_index_from_native_name(native_name: str) -> int:
    """把 RHX 原生通道名（如 ``A-005``）换算回全局 0 基通道序号。"""
    name = native_name.strip().upper()
    match = re.fullmatch(r"([A-Z])-(\d{3})", name)
    if match is None:
        raise ValueError(f"无法解析 Intan 原生通道名：{native_name!r}")
    port = ord(match.group(1)) - ord("A")
    number = int(match.group(2))
    if number >= RHX_FRAMES_PER_BLOCK:
        raise ValueError(f"通道号 {number} 超出单个端口的 0–127 范围：{native_name!r}")
    return port * RHX_FRAMES_PER_BLOCK + number


def adc_counts_to_uv(
    raw_counts: np.ndarray,
    adc_zero_offset: int = 32768,
    adc_to_uv_scale: float = 0.195,
) -> np.ndarray:
    """将 Intan RHX TCP 流中的 uint16 原始 ADC 计数转换为 float32 微伏（µV）。"""
    centered = raw_counts.astype(np.float32) - np.float32(adc_zero_offset)
    return (centered * np.float32(adc_to_uv_scale)).astype(np.float32)


def waveform_block_dtype(
    words_per_frame: int, frames_per_block: int = RHX_FRAMES_PER_BLOCK
) -> np.dtype:
    """构造 5001 波形数据块的 numpy 结构化 dtype（4 字节魔数 + 128 帧采样字）。

    每帧结构为 ``timestamp``（4 字节）紧跟 ``words``（``words_per_frame`` 个 2 字节字）；
    帧与帧之间没有填充，因此 ``dtype.itemsize == 4 + frames_per_block * (4 + 2 * words)``。
    """
    if words_per_frame < 0:
        raise ValueError(f"每帧采样字数不能为负数，实际为 {words_per_frame}")
    if frames_per_block <= 0:
        raise ValueError(f"每块帧数必须为正整数，实际为 {frames_per_block}")
    frame_dtype = np.dtype([("timestamp", "<u4"), ("words", "<u2", (words_per_frame,))])
    return np.dtype([("magic", "<u4"), ("frames", frame_dtype, (frames_per_block,))])


def _parse_bool(raw: str | None) -> bool:
    """解析 RHX 的布尔回执（``True`` / ``False``，允许尾部夹带错误文本）。"""
    if not raw:
        return False
    return raw.strip().lower().startswith("true")


def _parse_number(raw: str | None) -> float | None:
    """从回执中提取第一个数字，容忍尾部夹带的错误文本。"""
    if not raw:
        return None
    match = _NUMBER_RE.search(raw)
    if match is None:
        return None
    return float(match.group(0))


def _marker_matches(marker_name: str, expected: str) -> bool:
    """判断回执里的参数名是否对应期望参数。

    TCP 通信项的回执会把子参数拼进参数名（如 ``TCPWaveformDataSocket.status``），
    因此除完全相等外还接受 ``.<expected>`` 后缀。
    """
    lowered = marker_name.lower()
    return lowered == expected or lowered.endswith("." + expected)


# ---------------------------------------------------------------------------
# 连接配置与内部布局快照
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RHXConnectionConfig:
    """连接 Intan RHX TCP 服务的网络与标度转换参数。"""

    host: str = "127.0.0.1"
    command_port: int = 5000
    waveform_port: int = 5001
    spike_port: int = 5002
    block_size: int = 128
    adc_to_uv_scale: float = 0.195
    adc_zero_offset: int = 32768
    socket_timeout_s: float = 2.0
    waveform_buffer_capacity: int = 512
    spike_buffer_capacity: int = 16384
    waveform_timeout_s: float = 3.0


@dataclass(frozen=True, slots=True)
class _WaveformLayout:
    """某一时刻 5001 波形流的字布局快照（接收线程只读取该不可变对象）。"""

    words_per_frame: int
    high_slots: np.ndarray  # 形状 (C,)，每个活动通道 HIGH 采样字在帧内的下标
    active_channels: tuple[int, ...]  # 形状 (C,)，与 high_slots 一一对应


# ---------------------------------------------------------------------------
# RHXClient
# ---------------------------------------------------------------------------


class RHXClient(BaseDataSource):
    """Intan RHX 实时 TCP 客户端（5000 控制 / 5001 波形 / 5002 Spike）。

    典型用法::

        client = RHXClient()
        meta = client.connect()                      # 查询采样率、通道表与阈值
        client.set_active_waveform_channels([5, 33])  # 只拉取这两路的 HIGH 波形
        client.start_acquisition()                   # 开启全通道 Spike + 双接收线程
        ...
        blocks = client.poll_waveform_blocks()
        events = client.poll_spike_events()
        client.disconnect()

    ``start_acquisition()`` 会在开启数据端口前先做一次“布局探测”：逐个通道读取
    WIDE/LOW/HIGH/SPIKE（刺激控制器还包括 DC/STIM）的 TCP 输出开关，据此还原 5001
    流中每一帧的确切字序。这样即使实验员事先在 RHX 界面里勾选过别的频段或通道，
    采样字也不会错位；只有波形与 Spike 两类通道会被本类接管。
    """

    def __init__(self, config: RHXConnectionConfig | None = None) -> None:
        self.config = config or RHXConnectionConfig()
        if self.config.block_size != RHX_FRAMES_PER_BLOCK:
            raise ValueError(
                f"Intan RHX 每个数据块固定为 {RHX_FRAMES_PER_BLOCK} 帧，"
                f"block_size 不能设为 {self.config.block_size}"
            )

        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            self.config.waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(
            self.config.spike_buffer_capacity
        )

        self._connected = False
        self._running = False
        self._metadata: AcquisitionMetadata | None = None
        self._last_error: str | None = None

        # 命令通道：RLock 让 _send_commands() 可以安全地嵌套在 _query_batch() 的锁内，
        # 保证“下发 + 读回执 + 清缓冲”整段原子完成，不会被其它线程串包。
        self._command_sock: socket.socket | None = None
        self._command_lock = threading.RLock()
        self._command_rx = bytearray()

        # 采集配置与布局
        self._state_lock = threading.RLock()
        self._controller_type = ""
        self._num_channels = 0
        self._sample_rate_hz = 0.0
        self._native_names: list[str] = []
        self._name_to_index: dict[str, int] = {}
        self._raw_name_to_index: dict[bytes, int] = {}
        self._thresholds_uv: dict[int, float] = {}
        self._band_flags: dict[int, dict[str, bool]] = {}
        self._active_channels: list[int] = []
        self._layout: _WaveformLayout | None = None
        self._dtype_cache: dict[int, np.dtype] = {}
        self._resync_warning_time = 0.0
        self._waveform_resync_bytes = 0
        self._spike_resync_bytes = 0
        self._unknown_spike_names: set[bytes] = set()
        self._waveform_resync_streak = 0
        # 接收线程内绝不写日志（AGENTS.md 红线），异常与告警先入队，由消费线程输出。
        self._pending_warnings: list[str] = []
        self._warning_lock = threading.Lock()

        # 数据端口与接收线程
        self._waveform_sock: socket.socket | None = None
        self._spike_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._waveform_stop = threading.Event()
        self._waveform_thread: threading.Thread | None = None
        self._next_timestamp: int | None = None
        self._last_valid_block_s = 0.0
        self._stream_gaps = 0
        self._layout_switches = 0
        self._discarded_blocks = 0
        self._spike_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # BaseDataSource 契约
    # ------------------------------------------------------------------

    def connect(self) -> AcquisitionMetadata:
        """连接 5000 命令端口，读取采样率、控制器类型、通道表与检测阈值。"""
        if self._connected and self._metadata is not None:
            return self._metadata

        try:
            if self._command_sock is not None or self._waveform_thread is not None:
                self.disconnect()
            self._last_error = None
            self._next_timestamp = None
            self._stream_gaps = self._layout_switches = self._discarded_blocks = 0
            self._waveform_buffer = BoundedRingBuffer(self.config.waveform_buffer_capacity)
            self._spike_buffer = BoundedRingBuffer(self.config.spike_buffer_capacity)
            self._command_sock = self._connect_socket(self.config.command_port, "命令")
            self._command_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._command_sock.settimeout(self.config.socket_timeout_s)
            # 先把自己的断线策略改成 Pending，避免本次会话结束后 RHX 把端口关成 Disconnected。
            self._configure_socket_persistence()

            self._controller_type = (self._query_one("type") or "").strip()
            sample_rate = _parse_number(self._query_one("sampleratehertz"))
            if sample_rate is None or sample_rate <= 0:
                raise RHXProtocolError("无法从 RHX 读取采样率（get sampleratehertz）")
            self._sample_rate_hz = sample_rate
            self._read_channel_table()
            self._read_thresholds()

            channels = [
                ChannelConfig(
                    channel_index=index,
                    native_name=name,
                    port=name[0],
                    threshold_uv=self._thresholds_uv.get(index, -50.0),
                )
                for index, name in enumerate(self._native_names)
            ]
            self._metadata = AcquisitionMetadata(
                sample_rate_hz=self._sample_rate_hz,
                num_channels=self._num_channels,
                channels=channels,
                source_name="IntanRHX",
            )
            self._connected = True
            self._last_error = None
            default_active = list(range(min(16, self._num_channels)))
            with self._state_lock:
                self._active_channels = default_active
            logger.info(
                "已连接 Intan RHX：%s，%d 通道 @ %.0f Hz",
                self._controller_type or "未知控制器",
                self._num_channels,
                self._sample_rate_hz,
            )
            return self._metadata
        except Exception:
            self._close_command_socket()
            raise

    def disconnect(self) -> None:
        """停止接收线程、关闭全部 TCP 连接（不改动 RHX 的录盘与采集状态）。"""
        self.stop_acquisition()
        self._close_command_socket()
        self._connected = False
        with self._state_lock:
            self._layout = None
        self._metadata = None
        self._band_flags = {}

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        """开启全通道 Spike 输出与当前观察通道的 HIGH 输出，并启动两个接收线程。"""
        if not self._connected or self._metadata is None:
            raise RuntimeError("请先调用 connect() 连接 Intan RHX，再启动采集。")
        if self._running:
            return

        run_mode = (self._query_one("runmode") or "").strip()
        if "stop" in run_mode.lower():
            raise RHXProtocolError(
                "Intan RHX 当前处于 Stop 状态：请先在 RHX 中点击 Run 开始采集，"
                "再启动本程序的实时接收。"
            )

        # 整个“探测 → 下发 → 落库”过程持锁，避免与并发的切通道/改阈值请求交错。
        with self._command_lock, self._state_lock:
            # 1) 探测 RHX 当前实际的频段开关，得到 5001 流的真实字序。
            self._discover_band_flags()

            # 2) 计算差异命令：只保留观察通道的 HIGH，其余通道 HIGH 全部关闭，
            #    并开启全通道 Spike。发送成功前不改动本地状态。
            active = list(self._active_channels)
            active_set = set(active)
            commands: list[str] = []
            plan: list[tuple[int, str, bool]] = []
            for index, name in enumerate(self._native_names):
                flags = self._band_flags.get(index)
                if flags is None:
                    continue
                want_high = index in active_set
                if bool(flags.get("high")) != want_high:
                    commands.append(format_enable_high_command(name, want_high))
                    plan.append((index, "high", want_high))
                if not flags.get("spike"):
                    commands.append(format_enable_spike_command(name, True))
                    plan.append((index, "spike", True))

            # 3) 下发并排空；确认无异常后才把计划落的开关写回本地状态。
            self._send_commands(commands)
            self._verify_outputs(plan)
            for index, flag, value in plan:
                self._band_flags[index][flag] = value
            self._rebuild_layout()
            # RHX 的 5001/5002 只有在 GUI 里点过 Connect 才监听；这里用 5000 端口代劳。
            self._ensure_data_ports_listening()

        # 4) 依据最终开关打开数据端口并启动接收线程。
        self._waveform_buffer.clear()
        self._spike_buffer.clear()
        self._last_error = None
        self._waveform_resync_streak = 0
        try:
            self._open_data_sockets()
        except Exception:
            self._close_data_sockets()
            raise

        self._stop_event.clear()
        self._waveform_stop.clear()
        self._spike_thread = threading.Thread(
            target=self._spike_loop, name="RHXSpikeReader", daemon=True
        )
        self._running = True
        self._start_waveform_reader()
        self._spike_thread.start()
        logger.info(
            "已启动 RHX 实时接收：%d 路 HIGH 波形 + %d 通道 Spike 事件",
            len(self._layout.active_channels) if self._layout else 0,
            sum(1 for flags in self._band_flags.values() if flags.get("spike")),
        )

    def stop_acquisition(self) -> None:
        """停止两个接收线程并关闭 5001/5002 连接（保留连接与元数据状态）。"""
        self._stop_event.set()
        self._waveform_stop.set()
        self._running = False
        current = threading.current_thread()
        for thread in (self._waveform_thread, self._spike_thread):
            if thread is not None and thread is not current and thread.is_alive():
                thread.join(timeout=2.0)
        self._close_data_sockets()
        for thread in (self._waveform_thread, self._spike_thread):
            if thread is not None and thread is not current and thread.is_alive():
                raise RHXConnectionError("旧接收线程尚未退出，无法重新启动采集")
        self._waveform_thread = None
        self._spike_thread = None

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        """动态切换需要传输 HIGH 连续波形的通道子集（不中断 RHX 采集与录盘）。"""
        validated = [int(index) for index in channel_indices]
        if not self._connected:
            raise RuntimeError("请先调用 connect() 连接 Intan RHX，再设置观察通道。")
        if len(set(validated)) != len(validated):
            raise ValueError(f"活动波形通道存在重复索引：{validated}")
        for index in validated:
            if index < 0 or index >= self._num_channels:
                raise ValueError(f"通道索引 {index} 越界，合法范围为 [0, {self._num_channels})")

        if not validated:
            raise ValueError("激活波形通道不能为空")
        with self._command_lock, self._state_lock:
            if not self._connected:
                raise RHXConnectionError(self._last_error or "RHX 已断开")
            if self._running and validated == self._active_channels:
                return
            wanted = set(validated)
            plan = [
                (index, "high", index in wanted)
                for index in sorted(set(self._active_channels) | wanted)
                if bool(self._band_flags[index]["high"]) != (index in wanted)
            ]
            restart = self._running
            try:
                if restart:
                    # 5001 无通道 ID。同宽换组无法从魔数和时间戳区分旧包，必须隔离连接。
                    # 先终止唯一旧写者（含局部半包），再清队列，5002 保持接收。
                    self._retire_waveform_reader()
                self._send_commands(
                    [
                        format_enable_high_command(self._native_names[index], enabled)
                        for index, _, enabled in plan
                    ]
                )
                if restart:
                    # 除变更项外还需验证保留通道和其他频段，避免沿用过期槽位。
                    self._discover_band_flags()
                    actual = {i for i, flags in self._band_flags.items() if flags["high"]}
                    if actual != wanted:
                        raise RHXProtocolError("RHX 输出开关未生效，HIGH 通道集合与请求不同")
                    self._ensure_data_ports_listening(waveform_only=True)
                    self._waveform_sock = self._open_data_socket(self.config.waveform_port, "波形")
                    if not self._connected:
                        raise RHXConnectionError(self._last_error or "RHX 已断开")
                else:
                    self._verify_outputs(plan)
                    for index, flag, enabled in plan:
                        self._band_flags[index][flag] = enabled
                self._active_channels = validated
                self._rebuild_layout()
                if restart:
                    self._layout_switches += 1
                    self._start_waveform_reader()
            except Exception as exc:
                # 可能已有部分 set 生效；拒绝继续用旧布局解析，要求重新探测。
                self._record_error(f"切换波形通道失败，请重连：{exc}")
                self.disconnect()
                raise

    def _verify_outputs(self, plan: Sequence[tuple[int, str, bool]]) -> None:
        if not plan:
            return
        params = [f"{self._native_names[i]}.{_ITEM_BY_FLAG[f]}" for i, f, _ in plan]
        for param, (_, _, enabled), reply in zip(params, plan, self._query_batch(params)):
            if (reply or "").strip().lower() != str(enabled).lower():
                raise RHXProtocolError(
                    f"RHX 输出开关未生效：{param} 应为 {enabled}，收到 {reply!r}"
                )

    def _retire_waveform_reader(self) -> None:
        self._waveform_stop.set()
        thread = self._waveform_thread
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                raise RHXConnectionError("旧波形接收线程未退出")
        self._waveform_thread = None
        sock, self._waveform_sock = self._waveform_sock, None
        if sock is not None:
            sock.close()
        self._discarded_blocks += len(self._waveform_buffer.pop_all())

    def _start_waveform_reader(self) -> None:
        self._waveform_resync_streak = 0
        self._waveform_stop.clear()
        self._waveform_thread = threading.Thread(
            target=self._waveform_loop, name="RHXWaveformReader", daemon=True
        )
        self._waveform_thread.start()

    @staticmethod
    def normalize_threshold_uv(value: float) -> float:
        return float(round(value))

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        self.set_channel_thresholds([channel_index], threshold_uv)

    def set_channel_thresholds(self, channels: Sequence[int], threshold_uv: float) -> None:
        """批量写入并回读整数微伏值。部分写入失败时不再发布未确认的状态。"""
        target = int(self.normalize_threshold_uv(threshold_uv))
        with self._command_lock:
            if not self._connected:
                raise RuntimeError("请先调用 connect() 连接 Intan RHX，再设置检测阈值。")
            if any(ch < 0 or ch >= self._num_channels for ch in channels):
                raise ValueError(f"通道索引超出范围 [0, {self._num_channels})")
            names = [self._native_names[ch] for ch in channels]
            try:
                self._send_commands([format_set_threshold_command(name, target) for name in names])
                replies = self._query_batch([f"{name}.{_THRESHOLD_ITEM_NAME}" for name in names])
                for name, reply in zip(names, replies):
                    if _parse_number(reply) != target:
                        raise RHXProtocolError(f"RHX {name} 阈值回读不符，收到 {reply!r}")
            except Exception as exc:
                self._record_error(f"无法确认 RHX 阈值，请重连：{exc}")
                self.disconnect()
                raise
            for ch in channels:
                self._thresholds_uv[ch] = float(target)
                if self._metadata is not None:
                    self._metadata.channels[ch].threshold_uv = float(target)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        self._flush_warnings()
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        self._flush_warnings()
        return self._spike_buffer.pop_all(max_events)

    def get_drop_counts(self) -> tuple[int, int]:
        """返回波形块丢弃量和轻量事件覆盖量。"""
        blocks = self._waveform_buffer.dropped_count + self._discarded_blocks
        return blocks, self._spike_buffer.dropped_count

    def get_dropped_count(self) -> int:
        return sum(self.get_drop_counts())

    @property
    def stream_gaps(self) -> int:
        """时间戳跳变或坏块的次数，单独展示，不能等同于丢失的采样点数。"""
        return self._stream_gaps

    @property
    def layout_switches(self) -> int:
        return self._layout_switches

    @property
    def pending_waveform_blocks(self) -> int:
        return self._waveform_buffer.size

    # ------------------------------------------------------------------
    # 额外诊断接口
    # ------------------------------------------------------------------

    @property
    def last_error(self) -> str | None:
        """最近一次接收线程异常的描述；``None`` 表示当前无异常。"""
        return self._last_error

    @property
    def active_waveform_channels(self) -> tuple[int, ...]:
        """当前正在传输 HIGH 波形的通道元组（顺序与 ``WaveformBlock`` 一致）。"""
        layout = self._layout
        return layout.active_channels if layout is not None else tuple(self._active_channels)

    # ------------------------------------------------------------------
    # 命令通道（5000）
    # ------------------------------------------------------------------

    def _close_command_socket(self) -> None:
        sock, self._command_sock = self._command_sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        self._command_rx.clear()

    def _require_command_socket(self) -> socket.socket:
        if self._command_sock is None:
            raise RHXConnectionError("命令端口尚未连接，请先调用 connect()。")
        return self._command_sock

    def _send_commands(self, commands: Sequence[str]) -> None:
        """按小批次下发文本命令；``set`` 失败只会返回一段错误文本，本方法不等待回执。"""
        if not commands:
            return
        sock = self._require_command_socket()
        with self._command_lock:
            for start in range(0, len(commands), _COMMAND_CHUNK):
                chunk = commands[start : start + _COMMAND_CHUNK]
                payload = (";".join(chunk) + ";").encode("ascii")
                try:
                    sock.sendall(payload)
                except OSError as exc:
                    self._record_error(f"向 RHX 命令端口写入失败：{exc}")
                    self._close_command_socket()
                    raise RHXConnectionError(self._last_error) from exc
                time.sleep(_COMMAND_PAUSE_S)

    def _read_return_markers(self, count: int, deadline: float) -> list[tuple[str, str]]:
        """末尾 RunMode 必须完整；超时后关闭连接，避免迟到回执污染下一批。"""
        sock = self._require_command_socket()
        try:
            while True:
                matches = _RETURN_MARKER_RE.findall(self._command_rx.decode("latin-1"))
                if len(matches) >= count:
                    name, mode = matches[-1]
                    if _marker_matches(name, "runmode") and re.fullmatch(
                        r"(?:runmode\s+)?(?:run|stop|record|trigger)", mode.strip(), re.I
                    ):
                        return matches
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RHXProtocolError("RHX 命令超时，未收到完整回执和 RunMode 哨兵")
                try:
                    sock.settimeout(min(self.config.socket_timeout_s, remaining))
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise RHXConnectionError("RHX 命令端口连接已被对端关闭。")
                self._command_rx += chunk
        except (RHXConnectionError, RHXProtocolError, OSError) as exc:
            self._record_error(f"读取 RHX 命令端口失败：{exc}")
            self._close_command_socket()
            if isinstance(exc, OSError):
                raise RHXConnectionError(str(exc)) from exc
            raise
        finally:
            if self._command_sock is sock:
                sock.settimeout(self.config.socket_timeout_s)

    def _query_batch(self, params: Sequence[str]) -> list[str | None]:
        """批量 ``get``：按 ``_COMMAND_BATCH_SIZE`` 拆批，整段持锁保证收发原子完成。

        每个子批次都在参数列表末尾追加 ``get runmode`` 作为终止标记。终止标记保证最后
        一个待取值也一定被下一个 ``Return:`` 截断，从而不会读到半截回执。回执里的参数名
        是 RHX 内部项名，不含端口/通道前缀（例如阈值回执统一是
        ``Return: SpikeThresholdMicroVolts -70``），因此按“参数末段名 + 发送顺序”对齐；
        数量不符时抛错而不是静默错位。
        """
        batch = list(params)
        if not batch:
            return []
        values: list[str | None] = []
        with self._command_lock:
            for start in range(0, len(batch), _COMMAND_BATCH_SIZE):
                values.extend(self._query_batch_once(batch[start : start + _COMMAND_BATCH_SIZE]))
        return values

    def _query_batch_once(self, params: Sequence[str]) -> list[str | None]:
        """单个子批次的收发；调用方必须已持有 ``self._command_lock``。"""
        expected = [param.rsplit(".", 1)[-1].lower() for param in params]
        commands = [f"get {param}" for param in params]
        commands.append("get runmode")
        self._send_commands(commands)
        deadline = time.monotonic() + max(
            _COMMAND_READ_TIMEOUT_MIN_S, len(params) * _COMMAND_READ_TIMEOUT_PER_PARAM_S
        )
        try:
            matches = self._read_return_markers(len(params) + 1, deadline)
            replies = matches[:-1]
            if len(replies) != len(expected) or any(
                not _marker_matches(name, key) or not value.strip()
                for (name, value), key in zip(replies, expected)
            ):
                raise RHXProtocolError("RHX 命令回执数量、顺序或内容异常，拒绝按通道对齐")
            return [value.strip() for _, value in replies]
        finally:
            self._command_rx.clear()

    def _query_one(self, param: str) -> str | None:
        return self._query_batch([param])[0]

    # ------------------------------------------------------------------
    # 连接阶段的通道发现
    # ------------------------------------------------------------------

    def _read_channel_table(self) -> None:
        """逐个 SPI 端口探测放大器通道数，遇到不存在的端口即停止。

        RHX 在 Playback / Synthetic / 少端口控制器下只为实际存在的端口创建状态项，
        查询不存在的端口会返回 ``Unrecognized parameter``（没有 ``Return:`` 标记）。
        因此这里不能按控制器类型盲目批量查询，否则回执数量不足会误判为协议错误。
        """
        counts: list[int] = []
        for offset in range(_MAX_SPI_PORTS):
            count = self._probe_port_count(chr(ord("a") + offset))
            if count is None:
                break
            counts.append(count)

        native_names: list[str] = []
        for port, count in enumerate(counts):
            for number in range(max(0, min(count, RHX_FRAMES_PER_BLOCK))):
                native_names.append(f"{chr(ord('A') + port)}-{number:03d}")
        self._native_names = native_names
        self._num_channels = len(native_names)
        self._name_to_index = {name: index for index, name in enumerate(native_names)}
        self._raw_name_to_index = {
            name.encode("ascii"): index for index, name in enumerate(native_names)
        }
        self._band_flags = {
            index: {flag: False for flag in _ITEM_BY_FLAG} for index in range(len(native_names))
        }
        if self._num_channels == 0:
            raise RHXProtocolError(
                "RHX 报出的放大器通道数为 0：请确认 RHD 头级已连接且 RHX 中已识别到通道。"
            )

    def _probe_port_count(self, port_letter: str) -> int | None:
        """探测单个 SPI 端口是否存在及其放大器通道数；端口不存在时返回 ``None``。"""
        param = f"{port_letter}.numberamplifierchannels"
        expected_name = "numberamplifierchannels"
        with self._command_lock:
            self._send_commands([f"get {param}", "get runmode"])
            try:
                matches = self._read_return_markers(1, time.monotonic() + _PORT_PROBE_TIMEOUT_S)
                if len(matches) == 1:
                    # 不存在的 SPI 口没有 Return，仅带错误文本和完整哨兵。
                    if b"unrecognized" in self._command_rx.lower():
                        return None
                    raise RHXProtocolError(f"端口 {port_letter} 未返回通道数")
                name, value = matches[0]
                value = value.strip()
                if (
                    len(matches) != 2
                    or not _marker_matches(name, expected_name)
                    or not value.isdecimal()
                    or int(value) > RHX_FRAMES_PER_BLOCK
                ):
                    raise RHXProtocolError(f"端口 {port_letter} 的通道数回执无效")
                return int(value)
            finally:
                self._command_rx.clear()

    def _read_thresholds(self) -> None:
        """读取全通道当前 Spike 检测阈值（每个通道一条 ``get``，批量下发按序对齐）。"""
        self._thresholds_uv = {}
        if not self._native_names:
            return
        params = [f"{name}.{_THRESHOLD_ITEM_NAME}" for name in self._native_names]
        replies = self._query_batch(params)
        for index, reply in enumerate(replies):
            value = _parse_number(reply)
            if value is not None:
                self._thresholds_uv[index] = value

    def _discover_band_flags(self) -> None:
        """读取全部放大器通道的 TCP 频段/Spike 开关，还原 5001 流的字序。"""
        flags_to_query = list(_ITEM_BY_FLAG)
        if self._controller_type != _STIM_CONTROLLER_TYPE:
            flags_to_query = [flag for flag in flags_to_query if flag not in _STIM_ONLY_BANDS]
        for flag in flags_to_query:
            item = _ITEM_BY_FLAG[flag]
            params = [f"{name}.{item}" for name in self._native_names]
            replies = self._query_batch(params)
            for index, reply in enumerate(replies):
                if (reply or "").strip().lower() not in {"true", "false"}:
                    raise RHXProtocolError(f"无法确认 {params[index]} 的开关状态")
                self._band_flags[index][flag] = _parse_bool(reply)

    # ------------------------------------------------------------------
    # 布局重建
    # ------------------------------------------------------------------

    def _rebuild_layout(self) -> None:
        """根据当前频段开关生成不可变布局快照并原子替换。"""
        slots: list[tuple[int, str]] = []
        for index in range(self._num_channels):
            flags = self._band_flags.get(index, {})
            for band in RHX_BAND_ORDER:
                if flags.get(band):
                    slots.append((index, band))

        high_position = {
            channel: position for position, (channel, band) in enumerate(slots) if band == "high"
        }
        with self._state_lock:
            active = tuple(self._active_channels)
            missing = [channel for channel in active if channel not in high_position]
            if missing:
                logger.warning("以下通道的 HIGH 输出未生效，已从波形块中剔除：%s", missing)
            kept_active = tuple(channel for channel in active if channel in high_position)
            layout = _WaveformLayout(
                words_per_frame=len(slots),
                high_slots=np.array(
                    [high_position[channel] for channel in kept_active], dtype=np.intp
                ),
                active_channels=kept_active,
            )
            self._layout = layout

    def _block_dtype(self, words_per_frame: int) -> np.dtype:
        dtype = self._dtype_cache.get(words_per_frame)
        if dtype is None:
            dtype = waveform_block_dtype(words_per_frame, self.config.block_size)
            self._dtype_cache[words_per_frame] = dtype
        return dtype

    # ------------------------------------------------------------------
    # 数据端口与接收线程
    # ------------------------------------------------------------------

    def _connect_socket(self, port: int, label: str) -> socket.socket:
        """带退避重试地连接 RHX 端口。

        RHX 的数据/命令端口都是单客户端：上一个客户端断开后，GUI 事件循环要过一会儿
        才会重新 ``listen()``。若立即重连会撞上这个空窗，因此按固定节奏重试几次。
        """
        last_error: OSError | None = None
        for attempt in range(_CONNECT_RETRIES):
            try:
                return socket.create_connection(
                    (self.config.host, port),
                    timeout=min(self.config.socket_timeout_s, _CONNECT_ATTEMPT_TIMEOUT_S),
                )
            except OSError as exc:
                last_error = exc
                if attempt + 1 < _CONNECT_RETRIES:
                    time.sleep(_CONNECT_RETRY_DELAY_S)
        raise RHXConnectionError(
            f"无法连接 Intan RHX {label}端口 {self.config.host}:{port}"
            f"（重试 {_CONNECT_RETRIES} 次仍失败：{last_error}）。"
            "请确认 RHX 已启动并在 Network → Remote TCP Control 中打开该端口。"
        ) from last_error

    def _configure_socket_persistence(self) -> None:
        """让 RHX 在客户端断开后回到 Pending（继续监听），免去手工点 Connect。

        RHX 三个 TCP 通信项的 ``StatusOnClientDisconnect`` 默认是 ``Disconnected``：
        客户端一断，RHX 就关闭监听，下一次必须人工在 Remote TCP Control 里点 Connect。
        这里在连接成功时立即改成 ``Pending``，会话结束后端口会自动 ``listen()``。
        """
        sockets = ("TCPCommandSocket", "TCPWaveformDataSocket", "TCPSpikeDataSocket")
        self._send_commands([f"set {name}.StatusOnClientDisconnect Pending" for name in sockets])
        replies = self._query_batch([f"{name}.StatusOnClientDisconnect" for name in sockets])
        for name, reply in zip(sockets, replies):
            if (reply or "").strip().lower() != "pending":
                logger.warning("RHX %s 未能切到 Pending（当前返回 %r）", name, reply)

    def _ensure_data_ports_listening(self, *, waveform_only: bool = False) -> None:
        """确保 RHX 的 5001/5002 数据端口处于监听状态（等价于 GUI 里的 Connect 按钮）。

        ``set <socket>.status Pending`` 在 RHX 内部就是 ``attemptNewConnection()``；
        很多实验员只记得开 Command 端口，忘了点数据端口的 Connect，这里自动补上。
        """
        changed = False
        names = ["TCPWaveformDataSocket"]
        if not waveform_only:
            names.append("TCPSpikeDataSocket")
        for socket_name in names:
            status = (self._query_one(f"{socket_name}.status") or "").strip().lower()
            if status == "disconnected":
                self._send_commands([f"set {socket_name}.status pending"])
                changed = True
                logger.info("RHX %s 原本未监听，已自动切到 Pending", socket_name)
            elif status == "connected":
                logger.warning(
                    "RHX %s 当前处于 Connected 状态，可能已被其它客户端或残留连接占用",
                    socket_name,
                )
        if changed:
            self._query_one("runmode")

    def _open_data_socket(self, port: int, label: str) -> socket.socket:
        sock = self._connect_socket(port, label)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _RECV_BUFFER_BYTES)
            sock.settimeout(_RECV_TIMEOUT_S)
            return sock
        except Exception:
            sock.close()
            raise

    def _open_data_sockets(self) -> None:
        self._waveform_sock = self._open_data_socket(self.config.waveform_port, "波形")
        self._spike_sock = self._open_data_socket(self.config.spike_port, "Spike")

    def _close_data_sockets(self) -> None:
        for attr in ("_waveform_sock", "_spike_sock"):
            sock = getattr(self, attr)
            setattr(self, attr, None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()

    def _record_error(self, message: str) -> None:
        if not self._last_error:
            self._last_error = message
        self._connected = self._running = False
        self._stop_event.set()
        self._queue_warning(message)

    def _queue_warning(self, message: str) -> None:
        """接收线程只入队告警；真正的日志输出由消费线程完成。"""
        with self._warning_lock:
            if len(self._pending_warnings) < 16 and message not in self._pending_warnings:
                self._pending_warnings.append(message)

    def _flush_warnings(self) -> None:
        with self._warning_lock:
            pending, self._pending_warnings = self._pending_warnings, []
        for message in pending:
            logger.warning("Intan RHX：%s", message)

    def _waveform_loop(self) -> None:
        """5001 接收线程：只做 recv、frombuffer 批量解包、推入环形缓冲。"""
        sock = self._waveform_sock
        assert sock is not None
        buffer = bytearray()
        self._last_valid_block_s = time.monotonic()
        try:
            while not self._stop_event.is_set() and not self._waveform_stop.is_set():
                if time.monotonic() - self._last_valid_block_s > self.config.waveform_timeout_s:
                    raise RHXConnectionError(
                        f"超过 {self.config.waveform_timeout_s:g} 秒未收到有效波形，请检查 RHX "
                        "运行状态或回放是否结束后重连"
                    )
                try:
                    data = sock.recv(_RECV_CHUNK_BYTES)
                except socket.timeout:
                    continue
                if not data:
                    if not self._stop_event.is_set() and not self._waveform_stop.is_set():
                        self._record_error("RHX 波形端口连接被对端关闭。")
                    return
                buffer += data
                self._consume_waveform(buffer)
        except Exception as exc:  # 线程内任何异常都要留痕，否则界面会静默无数据
            if not self._stop_event.is_set() and not self._waveform_stop.is_set():
                self._record_error(f"波形接收线程异常退出：{exc}")

    def _spike_loop(self) -> None:
        """5002 接收线程：逐 14 字节事件块解包并推入 Spike 环形缓冲。"""
        sock = self._spike_sock
        assert sock is not None
        buffer = bytearray()
        try:
            while not self._stop_event.is_set():
                try:
                    data = sock.recv(_RECV_CHUNK_BYTES)
                except socket.timeout:
                    continue
                if not data:
                    if not self._stop_event.is_set():
                        self._record_error("RHX Spike 端口连接被对端关闭。")
                    return
                buffer += data
                self._consume_spikes(buffer)
        except Exception as exc:
            if not self._stop_event.is_set():
                self._record_error(f"Spike 接收线程异常退出：{exc}")

    def _consume_waveform(self, buffer: bytearray) -> None:
        """从字节缓冲中切出完整数据块：魔数对齐 + 128 个逐帧时间戳连续性校验。"""
        layout = self._layout
        if layout is None:
            buffer.clear()
            return
        dtype = self._block_dtype(layout.words_per_frame)
        block_bytes = dtype.itemsize
        while True:
            if len(buffer) < 4:
                return
            if not buffer.startswith(RHX_WAVEFORM_MAGIC_BYTES):
                self._resync_waveform(buffer)
                continue
            if len(buffer) < block_bytes:
                return
            plausible, timestamp_start, counts = self._decode_waveform_block(
                buffer, block_bytes, dtype, layout
            )
            if not plausible:
                # 布局切换、半截数据或其它来源的字干扰：丢弃当前魔数后重新对齐。
                self._waveform_resync_streak += 1
                self._discarded_blocks += 1
                self._stream_gaps += 1
                if self._waveform_resync_streak >= _MAX_WAVEFORM_RESYNC_STREAK:
                    raise RHXProtocolError(
                        "5001 波形流持续无法对齐：已停止波形解析。"
                        "请确认 RHX 中只输出了放大器通道（关闭 Analog In / Digital In 等非放大器"
                        "输出）后重新开始采集。"
                    )
                self._resync_waveform(buffer)
                continue
            self._waveform_resync_streak = 0

            expected = self._next_timestamp
            if expected is not None:
                timestamp_start = _unwrap_near(timestamp_start, expected)
                if timestamp_start < expected:
                    raise RHXProtocolError("波形时间戳回退或重复，请重连以重新建立时间轴")
                if timestamp_start != expected:
                    self._stream_gaps += 1
                    self._queue_warning(
                        f"波形时间戳跳变，缺少 {timestamp_start - expected} 个采样点"
                    )
            self._next_timestamp = timestamp_start + self.config.block_size
            self._last_valid_block_s = time.monotonic()
            if counts is not None:
                block = WaveformBlock(
                    timestamp_start=timestamp_start,
                    sample_rate_hz=self._sample_rate_hz,
                    channel_indices=np.array(layout.active_channels, dtype=np.int32),
                    samples_uv=adc_counts_to_uv(
                        counts, self.config.adc_zero_offset, self.config.adc_to_uv_scale
                    ),
                )
                self._waveform_buffer.push(block)
            del buffer[:block_bytes]

    @staticmethod
    def _decode_waveform_block(
        buffer: bytearray, block_bytes: int, dtype: np.dtype, layout: _WaveformLayout
    ) -> tuple[bool, int, np.ndarray | None]:
        """在 ``memoryview`` 上零拷贝解包单个数据块，返回的对象不引用原缓冲。"""
        view = memoryview(buffer)
        record = np.frombuffer(view[:block_bytes], dtype=dtype, count=1)
        frames = record["frames"][0]
        timestamps = frames["timestamp"]
        timestamp_start = int(timestamps[0])
        if not _timestamps_plausible(timestamps):
            return False, timestamp_start, None
        if not layout.high_slots.size:
            return True, timestamp_start, None
        # ascontiguousarray 会产生独立副本，函数返回后缓冲即可安全缩容。
        counts = np.ascontiguousarray(frames["words"][:, layout.high_slots].T)
        return True, timestamp_start, counts

    def _resync_waveform(self, buffer: bytearray) -> None:
        """丢掉当前对齐错误的字节，定位下一个波形魔数（保留 3 字节以防魔数被切断）。"""
        index = buffer.find(RHX_WAVEFORM_MAGIC_BYTES, 1)
        if index < 0:
            drop = max(0, len(buffer) - (len(RHX_WAVEFORM_MAGIC_BYTES) - 1))
        else:
            drop = index
        if drop:
            del buffer[:drop]
            self._waveform_resync_bytes += drop
            self._warn_resync("波形", self._waveform_resync_bytes)

    def _consume_spikes(self, buffer: bytearray) -> None:
        """按 14 字节定长块向量化解包，命中未知通道名时跳过并告警。"""
        while len(buffer) >= RHX_SPIKE_CHUNK_BYTES:
            if not buffer.startswith(RHX_SPIKE_MAGIC_BYTES):
                self._resync_spikes(buffer)
                continue
            consumed, events = self._decode_spike_chunks(
                buffer, len(buffer) // RHX_SPIKE_CHUNK_BYTES
            )
            if consumed == 0:
                self._resync_spikes(buffer)
                continue
            for timestamp, channel_index, spike_id in events:
                self._spike_buffer.push(
                    SpikeEvent(timestamp=timestamp, channel_index=channel_index, spike_id=spike_id)
                )
            del buffer[:consumed]

    def _decode_spike_chunks(
        self, buffer: bytearray, count: int
    ) -> tuple[int, list[tuple[int, int, int]]]:
        """在 ``memoryview`` 上零拷贝解析事件块，返回 ``(已消费字节数, 事件列表)``。"""
        view = memoryview(buffer)
        chunks = np.frombuffer(
            view[: count * RHX_SPIKE_CHUNK_BYTES], dtype=_SPIKE_CHUNK_DTYPE, count=count
        )
        valid = chunks["magic"] == RHX_SPIKE_MAGIC_NUMBER
        if not valid.all():
            count = int(np.argmax(~valid))
            if count == 0:
                return 0, []
            chunks = chunks[:count]

        events: list[tuple[int, int, int]] = []
        for chunk in chunks:
            spike_id = int(chunk["spike_id"])
            if spike_id == RHX_SPIKE_ID_NONE:
                continue
            raw_name = bytes(chunk["native_name"]).split(b"\x00", 1)[0]
            channel_index = self._raw_name_to_index.get(raw_name)
            if channel_index is None:
                if raw_name not in self._unknown_spike_names:
                    self._unknown_spike_names.add(raw_name)
                    self._queue_warning(f"收到未知通道的 Spike 事件并已丢弃：{raw_name!r}")
                continue
            timestamp = int(chunk["timestamp"])
            anchor = self._next_timestamp
            if anchor is not None:
                timestamp = _unwrap_near(timestamp, anchor)
            events.append((timestamp, channel_index, spike_id))
        return count * RHX_SPIKE_CHUNK_BYTES, events

    def _resync_spikes(self, buffer: bytearray) -> None:
        index = buffer.find(RHX_SPIKE_MAGIC_BYTES, 1)
        if index < 0:
            drop = max(0, len(buffer) - (len(RHX_SPIKE_MAGIC_BYTES) - 1))
        else:
            drop = index
        if drop:
            del buffer[:drop]
            self._spike_resync_bytes += drop
            self._warn_resync("Spike", self._spike_resync_bytes)

    def _warn_resync(self, stream: str, dropped_bytes: int) -> None:
        now = time.monotonic()
        if now - self._resync_warning_time < _RESYNC_WARNING_INTERVAL_S:
            return
        self._resync_warning_time = now
        self._queue_warning(
            f"{stream}流字节对齐失配，已丢弃累计 {dropped_bytes} 字节并重新同步"
            "（若持续出现，请检查 RHX 是否还开启了放大器以外的 TCP 输出）"
        )


def _unwrap_near(timestamp: int, anchor: int) -> int:
    """将 32 位时间戳放到距参考采样点最近的周期。"""
    return anchor + ((timestamp - anchor + (1 << 31)) % (1 << 32)) - (1 << 31)


def _timestamps_plausible(timestamps: np.ndarray) -> bool:
    """块契约只保留首个时间戳，因此每个间隔都必须为 1，允许 uint32 回绕。"""
    return bool(np.all(np.diff(timestamps.astype(np.uint32, copy=False)) == 1))
