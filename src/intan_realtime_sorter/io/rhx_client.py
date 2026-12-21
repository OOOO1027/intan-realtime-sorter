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
    （每端口放大器后跟 AUX/VDD，最后是板载模拟、数字通道）排列，同一放大器内部按
    WIDE → LOW → HIGH → DC → STIM 的频段顺序排列，且只有被勾选输出的频段才会出现。
    数字输入和输出各合为一字。HIGH 为 uint16，零点 32768，标度 0.195 µV/count。

``5002`` Spike 端口
    每个事件是 14 字节定长块 = 4 字节魔数 ``0x3AE2710F`` + 5 字节原生通道名
    （如 ``A-005``）+ 4 字节时间戳 + 1 字节 spike ID（0 表示该采样点无脉冲）。

线程红线（AGENTS.md 第 3 节）：接收线程只做三件事——``recv`` 原始字节、
``numpy.frombuffer`` 向量化解包、把结果推入 ``BoundedRingBuffer``。分选、文件写入、
日志落盘与任何 GUI 调用一律不在此线程中执行。
"""

from __future__ import annotations

import gc
import logging
import math
import os
import queue
import re
import select
import socket
import sys
import threading
import time
from bisect import bisect_left
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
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

_RECV_CHUNK_BYTES = 1 << 19
_RECV_TIMEOUT_S = 0.02
_WAVEFORM_STALL_S = 2.0
_READ_ONLY_GETS_PER_S = 80
_LAYOUT_SLICE = 24
_RAW_QUEUE_CHUNKS = 64
_RECV_BUFFER_BYTES = 1 << 22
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


# GC 和微软 OpenMP 均作用于本进程。多个接收会话共用，最后一个退出时恢复。
_receiver_lock = threading.Lock()
_receiver_count = 0
_restore_limits = ExitStack()


@contextmanager
def _receiver_limits() -> Iterator[None]:
    """仅在 Windows 实时接收期间减少小批计算抢核及批内反复回收。"""
    global _receiver_count
    if sys.platform != "win32":
        yield
        return

    with _receiver_lock:
        if not _receiver_count:
            if "OMP_NUM_THREADS" not in os.environ:
                try:
                    from threadpoolctl import ThreadpoolController

                    pool = ThreadpoolController().select(prefix="vcomp")
                    limit = pool.limit(limits=1)
                    _restore_limits.callback(limit.restore_original_limits)
                except Exception:
                    logger.warning("无法限制 OpenMP 并行度，沿用原设置", exc_info=True)
            # 一轮最多 4096 个事件，解码、标时及交接会产生多份短命对象。
            # 只调整默认阈值，自动回收一直开启，不增加队列容量。
            if gc.isenabled() and gc.get_threshold() == (700, 10, 10):
                gc.set_threshold(16384, 10, 10)

                def restore_gc() -> None:
                    if gc.get_threshold() == (16384, 10, 10):
                        gc.set_threshold(700, 10, 10)

                _restore_limits.callback(restore_gc)
        _receiver_count += 1
    try:
        yield
    finally:
        with _receiver_lock:
            _receiver_count -= 1
            if not _receiver_count:
                try:
                    _restore_limits.close()
                except Exception:
                    logger.warning("无法恢复接收前的运行库设置", exc_info=True)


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
    uv = raw_counts.astype(np.float32)
    uv -= np.float32(adc_zero_offset)
    uv *= np.float32(adc_to_uv_scale)
    return uv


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
    recv_buffer_bytes: int = 4 * 1024 * 1024
    waveform_buffer_capacity: int = 512
    spike_buffer_capacity: int = 16384
    read_only: bool = True
    layout_poll_interval_s: float = 0.15


@dataclass(frozen=True, slots=True)
class _WaveformLayout:
    """某一时刻 5001 波形流的字布局快照（接收线程只读取该不可变对象）。"""

    amplifier_slots: tuple[tuple[int, str], ...]
    words_per_frame: int
    high_slots: np.ndarray  # 形状 (C,)，每个活动通道 HIGH 采样字在帧内的下标
    raw_slots: np.ndarray | None
    wide_channels: tuple[int, ...]
    active_channels: tuple[int, ...]  # 形状 (C,)，与 high_slots 一一对应


# ---------------------------------------------------------------------------
# RHXClient
# ---------------------------------------------------------------------------


class _WaveformBytes(bytearray):
    """Keep partially decoded bytes tied to the original layout."""

    epoch: int


@dataclass(slots=True)
class _ClockedBlock(WaveformBlock):
    """Carry the decode-time clock through pending checks and channel changes."""

    clock_id: int
    raw_samples_uv: np.ndarray
    wide_channels: tuple[int, ...]
    rail_uv: tuple[float, float]


class RHXClient(BaseDataSource):
    """Intan RHX 实时 TCP 客户端（5000 控制 / 5001 波形 / 5002 Spike）。

    默认只读，仅查询并接收 RHX 已经打开的输出。可写连接须显式传入
    RHXConnectionConfig(read_only=False)，断开时逐项核对并恢复。
    5001 不含通道名，正式采集期间必须固定 RHX 的输出布局。
    """

    def __init__(self, config: RHXConnectionConfig | None = None) -> None:
        self.config = config or RHXConnectionConfig()
        self._recv_buffer_bytes = int(self.config.recv_buffer_bytes)
        if self.config.block_size != RHX_FRAMES_PER_BLOCK:
            raise ValueError(
                f"Intan RHX 每个数据块固定为 {RHX_FRAMES_PER_BLOCK} 帧，"
                f"block_size 不能设为 {self.config.block_size}"
            )

        self._waveform_buffer: BoundedRingBuffer[_ClockedBlock] = BoundedRingBuffer(
            self.config.waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[tuple[int | None, SpikeEvent]] = BoundedRingBuffer(
            self.config.spike_buffer_capacity
        )

        if not 0 < self.config.layout_poll_interval_s < math.inf:
            raise ValueError("布局检查间隔必须为正")
        self._connected = False
        self._running = False
        self._restore: dict[str, tuple[str, str]] = {}
        self._publish_lock = threading.Lock()
        self._layout_epoch = 0
        self._layout_thread: threading.Thread | None = None
        self._pending_blocks: BoundedRingBuffer[_ClockedBlock] = BoundedRingBuffer(
            self.config.waveform_buffer_capacity
        )
        self._metadata: AcquisitionMetadata | None = None
        self._last_error: str | None = None

        # 命令通道：RLock 让 _send_commands() 可以安全地嵌套在 _query_batch() 的锁内，
        # 保证“下发 + 读回执 + 清缓冲”整段原子完成，不会被其它线程串包。
        self._command_sock: socket.socket | None = None
        self._command_lock = threading.RLock()
        self._command_rx = bytearray()
        self._interrupted_replies = 0

        # 采集配置与布局
        self._state_lock = threading.RLock()
        self._controller_type = ""
        self._num_channels = 0
        self._sample_rate_hz = 0.0
        self._native_names: list[str] = []
        self._disabled: set[int] = set()
        self._nonamp_after: dict[str, int] = {}
        self._nonamp_outputs: tuple[str, ...] = ()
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
        self._waveform_resync_streak = 0
        # 接收线程内绝不写日志（AGENTS.md 红线），异常与告警先入队，由消费线程输出。
        self._pending_warnings: list[str] = []
        self._warning_lock = threading.Lock()

        # 数据端口与接收线程
        self._waveform_sock: socket.socket | None = None
        self._spike_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._waveform_thread: threading.Thread | None = None
        self._spike_thread: threading.Thread | None = None
        self._waveform_decoder_thread: threading.Thread | None = None
        self._spike_decoder_thread: threading.Thread | None = None
        self._waveform_raw_queue: queue.Queue[tuple[int, int, bytes]] = queue.Queue(
            maxsize=_RAW_QUEUE_CHUNKS
        )
        self._spike_raw_queue: queue.Queue[tuple[int, int, bytes]] = queue.Queue(
            maxsize=_RAW_QUEUE_CHUNKS
        )
        self._reset_diagnostics()

    def _reset_diagnostics(self) -> None:
        self._started_at = self._sample_time = 0.0
        self._lag_origin = self._lag_check = None
        self._lag_s = self._check_lag_s = 0.0
        self._slow_windows = 0
        self._last_error = None
        self._stream_errors: dict[int, str] = {}
        self._last_waveform_release = 0.0
        self._threshold_readbacks: dict[int, tuple[float, int, float | None]] = {}
        self._threshold_unconfirmed: set[int] = set()
        self._restore_failures: list[str] = []
        self._restore_skipped: list[str] = []
        self._raw_sequence = {"波形": 0, "Spike": 0}
        self._raw_dropped_bytes = {"波形": 0, "Spike": 0}
        self._waveform_resync_bytes = self._spike_resync_bytes = 0
        self._unknown_spike_names: set[bytes] = set()
        self._spike_unknown_events = 0
        self._waveform_baseline = self._waveform_buffer.dropped_count
        self._pending_dropped_blocks = 0
        self._spike_baseline = self._spike_buffer.dropped_count
        self._gap_intervals: list[tuple[int, int]] = []
        self._gap_samples = self._layout_gap_samples = 0
        self._layout_changes = 0
        self._next_sample: int | None = None
        self._max_spike_sample = -1
        self._spike_rewound = False
        self._spike_before_wave_reset: int | None = None
        self._clock_id = 0
        self._previous_end = 0
        self._layout_transition = False
        self._waveform_bytes_received = 0
        self._spike_bytes_received = 0
        self._waveform_chunks_received = 0
        self._spike_chunks_received = 0
        self._last_waveform_rx = 0.0
        self._last_spike_rx = 0.0
        self._last_spike_poll = 0.0
        self._last_waveform_loop = 0.0
        self._last_spike_loop = 0.0

    # ------------------------------------------------------------------
    # BaseDataSource 契约
    # ------------------------------------------------------------------

    def get_source_info(self) -> dict:
        """Describe the connection without changing the upstream filter or output."""
        if self._playback:
            mode = "playback"
        elif self._synthetic:
            mode = "simulation"
        elif self._playback is False and self._synthetic is False:
            mode = "live"
        else:
            mode = "unknown"
        return {
            "kind": "rhx", "mode": mode, "host": self.config.host,
            "command_port": self.config.command_port,
            "waveform_port": self.config.waveform_port,
            "spike_port": self.config.spike_port,
            "read_only": self.config.read_only, "version": self._version,
            "controller": self._controller_type, "rhx_settings": self._rhx_settings.copy(),
            "detection": {
                "provider": "RHX", "band": "HIGH", "highpass_hz": self._rhx_settings["highpass_hz"],
            },
            "rail_uv": self._rail_uv,
            "raw_policy": "WIDE where enabled, else received HIGH",
        }

    @property
    def _rail_uv(self) -> tuple[float, float]:
        zero, scale = self.config.adc_zero_offset, self.config.adc_to_uv_scale
        a, b = -zero * scale, (65535 - zero) * scale
        return min(a, b), max(a, b)

    def _identify_peer(self) -> None:
        # 首次只发一条只读请求。RunMode 的取值有限，无需再发命令截断回复。
        sock = self._require_command_socket()
        reply = bytearray()
        deadline = time.monotonic() + min(self.config.socket_timeout_s, 0.8)
        try:
            self._send_commands(["get runmode"])
            while len(reply) < 512 and (remaining := deadline - time.monotonic()) > 0:
                if not select.select([sock], [], [], remaining)[0]:
                    break
                part = sock.recv(512)
                if not part:
                    break
                reply.extend(part)
                if re.fullmatch(
                    rb"Return:\s*RunMode\s+(?:RunMode\s+)?(?:Run|Record|Trigger|Stop)",
                    reply.strip(), re.IGNORECASE,
                ):
                    return
        except (OSError, RHXConnectionError) as exc:
            logger.debug("RHX 握手中断：%s", exc)
        message = (
            f"命令端口 {self.config.host}:{self.config.command_port} 上的程序没有按 RHX 回答。"
            "请在 RHX 的 Network → Remote TCP Control → Commands 检查地址和端口，"
            "勾选 Remain Pending When Client Disconnects，点 Connect 等待连接。"
            "若端口被其他程序占用（Mac 常见隔空播放接收器），请在两边一起换端口。"
        )
        logger.warning("%s", message)
        raise RHXProtocolError(message)

    def connect(self) -> AcquisitionMetadata:
        """连接 5000 命令端口，读取采样率、控制器类型、通道表与检测阈值。"""
        if self._connected and self._metadata is not None:
            return self._metadata

        try:
            self._command_sock = self._connect_socket(self.config.command_port, "命令")
            self._command_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._command_sock.settimeout(self.config.socket_timeout_s)
            self._reset_diagnostics()
            self._identify_peer()
            self._waveform_buffer.clear()
            self._spike_buffer.clear()
            if not self.config.read_only:
                self._configure_socket_persistence()

            self._controller_type = (self._query_one("type") or "").strip()
            sample_rate = _parse_number(self._query_one("sampleratehertz"))
            if sample_rate is None or sample_rate <= 0:
                raise RHXProtocolError("无法从 RHX 读取采样率（get sampleratehertz）")
            self._sample_rate_hz = sample_rate
            # 每项都有 runmode 哨兵。旧版本不认识的字段保留空值。
            read = self._probe_parameter
            flags = {"true": True, "false": False}
            self._synthetic = flags.get((read("synthetic") or "").lower())
            self._playback = flags.get((read("playback") or "").lower())
            dsp = read("dspenabled")
            self._version = read("version")
            self._rhx_settings = {
                "dsp_enabled": flags.get((dsp or "").lower()),
                "dsp_cutoff_hz": _parse_number(read("actualdspcutofffreqhertz")),
                "lower_hz": _parse_number(read("actuallowerbandwidthhertz")),
                "upper_hz": _parse_number(read("actualupperbandwidthhertz")),
                "highpass_hz": _parse_number(read("highpassfiltercutofffreqhertz")),
                "highpass_order": _parse_number(read("highpassfilterorder")),
                "highpass_type": read("highpassfiltertype"),
                "notch_hz": _parse_number(read("notchfilterfreqhertz")),
            }
            self._read_channel_table()
            self._read_thresholds()

            channels = [
                ChannelConfig(
                    channel_index=index,
                    native_name=name,
                    port=name[0],
                    enabled=index not in self._disabled,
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
            default_active = [c.channel_index for c in channels if c.enabled][:16]
            with self._state_lock:
                self._active_channels = default_active
            logger.info(
                "已连接 Intan RHX：%s，%d 通道 @ %.0f Hz",
                self._controller_type or "未知控制器",
                self._num_channels,
                self._sample_rate_hz,
            )
            return self._metadata
        except Exception as exc:
            self._restore_settings()
            self._close_command_socket()
            if self._restore_failures or self._restore_skipped:
                raise RHXConnectionError(f"{exc}；{self._last_error}") from exc
            raise

    def disconnect(self) -> None:
        """停止接收线程、关闭全部 TCP 连接（不改动 RHX 的录盘与采集状态）。"""
        self.stop_acquisition()
        with self._command_lock:
            self._restore_settings()
            self._close_command_socket()
            self._connected = False
        with self._state_lock:
            self._layout = None
        self._metadata = None
        self._band_flags = {}

    def is_connected(self) -> bool:
        return self._connected and not self._stream_errors

    def start_acquisition(self) -> None:
        """Start receiving preconfigured outputs, or configure them in writable mode."""
        if not self._connected or self._metadata is None:
            raise RuntimeError("请先调用 connect() 连接 Intan RHX，再启动采集。")
        if self._running:
            return
        if self._stream_errors:
            raise RHXConnectionError("数据流已中断，请断开后重连。")
        with self._command_lock:
            self._band_flags = self._discover_band_flags()
            if self.config.read_only:
                self._select_available()
            else:
                self._set_outputs(set(self._active_channels), include_spikes=True)
            self._nonamp_outputs = self._read_nonamp_outputs()
            self._ensure_data_ports_listening()
            self._rebuild_layout()
            # 通流前先实测一次稳态查询，避免慢设备第一轮就把暂存队列写满。
            started = time.monotonic()
            if not self._layout_matches(self._layout_keys()):
                raise RHXProtocolError("启动核对期间 RHX 波形输出已变，请固定输出后重连")
            self._reserve_pending(time.monotonic() - started)

        self._last_waveform_release = 0.0
        # 重启接收不复用上次的两路时钟标签。
        if self._next_sample is not None or self._max_spike_sample >= 0:
            self._advance_clock()
        self._next_sample = None
        self._layout_transition = False
        self._pending_blocks.clear()
        self._waveform_buffer.clear()
        self._spike_buffer.clear()
        self._waveform_resync_streak = 0
        try:
            self._open_data_sockets()
        except Exception:
            self._close_data_sockets()
            raise

        self._stop_event = threading.Event()
        self._drain_raw_queues()
        self._last_waveform_rx = 0.0
        self._last_spike_rx = 0.0
        self._last_spike_poll = 0.0
        self._last_waveform_loop = 0.0
        self._last_spike_loop = 0.0
        self._waveform_thread = threading.Thread(
            target=self._waveform_loop, name="RHXWaveformReader", daemon=True
        )
        self._spike_thread = threading.Thread(
            target=self._spike_loop, name="RHXSpikeReader", daemon=True
        )
        self._waveform_decoder_thread = threading.Thread(
            target=self._waveform_decode_loop, name="RHXWaveformDecoder", daemon=True
        )
        self._spike_decoder_thread = threading.Thread(
            target=self._spike_decode_loop, name="RHXSpikeDecoder", daemon=True
        )
        self._started_at = time.monotonic()
        self._sample_time = 0.0
        self._lag_origin = self._lag_check = None
        self._lag_s = self._check_lag_s = 0.0
        self._slow_windows = 0
        self._running = True
        self._waveform_decoder_thread.start()
        self._spike_decoder_thread.start()
        self._waveform_thread.start()
        self._spike_thread.start()
        self._layout_thread = threading.Thread(
            target=self._layout_loop, name="RHXLayoutMonitor", daemon=True
        )
        self._layout_thread.start()
        logger.info(
            "已启动 RHX 实时接收：%d 路 HIGH 波形 + %d 通道 Spike 事件",
            len(self._layout.active_channels) if self._layout else 0,
            sum(1 for flags in self._band_flags.values() if flags.get("spike")),
        )

    def stop_acquisition(self) -> None:
        """停止接收/解码线程并关闭 5001/5002 连接（保留连接与元数据状态）。"""
        self._stop_event.set()
        self._running = False
        current = threading.current_thread()
        threads = (
            self._layout_thread,
            self._waveform_thread,
            self._spike_thread,
            self._waveform_decoder_thread,
            self._spike_decoder_thread,
        )
        for thread in threads:
            if thread is not None and thread is not current and thread.is_alive():
                thread.join()
        self._layout_thread = None
        self._waveform_thread = None
        self._spike_thread = None
        self._waveform_decoder_thread = None
        self._spike_decoder_thread = None
        self._close_data_sockets()
        self._drain_raw_queues()
        with self._publish_lock:
            self._discard_pending()

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        """动态切换需要传输 HIGH 连续波形的通道子集（不中断 RHX 采集与录盘）。"""
        validated = [int(index) for index in channel_indices]
        if not self._connected:
            raise RuntimeError("请先调用 connect() 连接 Intan RHX，再设置观察通道。")
        if len(set(validated)) != len(validated):
            raise ValueError(f"活动波形通道存在重复索引：{validated}")
        for index in validated:
            if index < 0 or index >= self._num_channels:
                raise ValueError(
                    f"通道索引 {index} 越界，合法范围为 [0, {self._num_channels})"
                )

        with self._command_lock:
            if not self._running:
                # 界面启动前会重新传入默认索引，不能把禁用道又选回来。
                self._active_channels = [i for i in validated if i not in self._disabled]
                if validated and not self._active_channels:
                    self._active_channels = [
                        i for i in range(self._num_channels) if i not in self._disabled
                    ][:len(validated)]
                self._layout = None
                return
            if self.config.read_only:
                validated = [ch for ch in validated if self._band_flags[ch]["high"]]
                if not validated:
                    raise RHXProtocolError("只读模式下所选通道均未开启 HIGH，保留原观察通道")
            if validated == self._active_channels:
                return
            try:
                # 只读仅在本地选行。可写改变物理输出时重开 5001，隔离旧连接在途字节。
                reopen = not self.config.read_only and set(validated) != set(self._active_channels)
                if reopen:
                    self._close_waveform_reader()
                    with self._publish_lock:
                        self._invalidate_layout()
                    self._set_outputs(set(validated), include_spikes=False)
                    self._nonamp_outputs = self._read_nonamp_outputs()
                self._active_channels = validated
                self._rebuild_layout()
                if reopen:
                    sock = self._connect_socket(self.config.waveform_port, "波形")
                    self._waveform_sock = sock
                    sock.settimeout(_RECV_TIMEOUT_S)
                    select.select([sock], [], [], 0.05)
                    self._waveform_thread = threading.Thread(
                        target=self._waveform_loop, name="RHXWaveformReader", daemon=True
                    )
                    self._waveform_thread.start()
            except Exception as exc:
                self._stream_failed(self.config.waveform_port, f"HIGH 换道失败：{exc}")
                raise

    def _close_waveform_reader(self) -> None:
        sock, self._waveform_sock = self._waveform_sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            if self._waveform_thread is not None:
                self._waveform_thread.join()
            sock.close()

    def _set_outputs(self, wanted: set[int], *, include_spikes: bool) -> None:
        updates = {}
        for i, name in enumerate(self._native_names):
            flags = self._band_flags[i]
            if flags["high"] != (i in wanted):
                updates[f"{name}.{_ITEM_BY_FLAG['high']}"] = str(i in wanted).lower()
            if include_spikes and i not in self._disabled and not flags["spike"]:
                updates[f"{name}.{_SPIKE_ITEM_NAME}"] = "true"
        self._write_verified(updates)
        # 重新读全表，不能假定没发命令的道仍沿用旧配置。
        self._band_flags = self._discover_band_flags()
        if {i for i, f in self._band_flags.items() if f["high"]} != wanted:
            raise RHXProtocolError("HIGH 通道切换读回不匹配")

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """更新指定通道的 Spike 检测阈值（µV），立即通过 5000 端口下发。"""
        if not self._connected:
            raise RuntimeError("请先调用 connect() 连接 Intan RHX，再设置检测阈值。")
        if channel_index < 0 or channel_index >= self._num_channels:
            raise ValueError(f"通道索引 {channel_index} 越界，合法范围为 [0, {self._num_channels})")
        if self.config.read_only:
            return
        with self._command_lock:
            key = f"{self._native_names[channel_index]}.{_THRESHOLD_ITEM_NAME}"
            rounded = int(round(threshold_uv))
            try:
                observed = self._write_verified({key: str(rounded)}, strict=False)[key]
            except (RHXProtocolError, RHXConnectionError) as exc:
                self._threshold_readbacks[channel_index] = (float(threshold_uv), rounded, None)
                self._threshold_unconfirmed.add(channel_index)
                self._record_error(f"{key} 无法核对阈值：{exc}")
                return
            actual = float(observed)
            self._threshold_readbacks[channel_index] = (float(threshold_uv), rounded, actual)
            self._remember_threshold(channel_index, actual)

    def _remember_threshold(self, channel: int, actual: float) -> None:
        self._thresholds_uv[channel] = actual
        if self._metadata is not None:
            self._metadata.channels[channel].threshold_uv = actual
        self._threshold_unconfirmed.discard(channel)

    def last_threshold(self, channel: int) -> float | None:
        """Return the latest verified value, never the metadata placeholder or a request."""
        return self._thresholds_uv.get(channel)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return [block for _, block in self.poll_clocked_waveforms(max_blocks)]

    def poll_clocked_waveforms(self, max_blocks: int = 32) -> list[tuple[int, WaveformBlock]]:
        """Return the clock assigned at decode, even after delayed layout checks."""
        self._flush_warnings()
        # 工作线程每轮最多取 4096 条事件。已有一至两批等候时，缩短本轮波形
        # 处理时间，余块仍留在原位置按序取走。停流后按请求一次取完尾部。
        if self._running:
            waiting = self._spike_buffer.size
            # 任一级波形队列已达半满时，优先按调用方请求取走波形。
            if (
                waiting >= 4096
                and self._waveform_buffer.size < self._waveform_buffer.capacity // 2
                and self._pending_blocks.size < self._pending_blocks.capacity // 2
            ):
                max_blocks = min(max_blocks, 8 if waiting >= 8192 else 16)
        return [(b.clock_id, b) for b in self._waveform_buffer.pop_all(max_blocks)]

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return [event for _, event in self.poll_clocked_events(max_events)]

    def poll_clocked_events(self, max_events: int = 4096) -> list[tuple[int | None, SpikeEvent]]:
        """Return events with ambiguous reset intervals explicitly unassigned."""
        self._flush_warnings()
        batch = self._spike_buffer.pop_all(max_events)
        if batch:
            self._last_spike_poll = time.monotonic()
        return batch

    def get_dropped_count(self) -> int:
        """Return both pending and confirmed waveform evictions, in blocks."""
        with self._publish_lock:
            return (
                self._waveform_buffer.dropped_count - self._waveform_baseline
                + self._pending_dropped_blocks
            )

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
        self._interrupted_replies = 0

    def _require_command_socket(self) -> socket.socket:
        if self._command_sock is None:
            raise RHXConnectionError("命令端口尚未连接，请先调用 connect()。")
        return self._command_sock

    def _send_commands(self, commands: Sequence[str]) -> None:
        """按小批次下发文本命令；``set`` 失败只会返回一段错误文本，本方法不等待回执。"""
        if not commands:
            return
        if self.config.read_only and any(
            re.fullmatch(r"get [A-Za-z0-9_.-]+", cmd) is None for cmd in commands
        ):
            raise RHXProtocolError("只读连接仅允许单条 get 查询")
        sock = self._require_command_socket()
        with self._command_lock:
            # 停止时不等慢回执。若连接将被复用（重启、恢复设置），必须先读完上一批。
            if self._interrupted_replies:
                deadline = time.monotonic() + _COMMAND_READ_TIMEOUT_MIN_S
                replies = self._read_return_markers(self._interrupted_replies, deadline)
                if len(replies) < self._interrupted_replies:
                    raise RHXConnectionError("上次布局核对回执未收齐，请断开重连")
                self._command_rx.clear()
                self._interrupted_replies = 0
            for start in range(0, len(commands), _COMMAND_CHUNK):
                chunk = commands[start : start + _COMMAND_CHUNK]
                payload = (";".join(chunk) + ";").encode("ascii")
                try:
                    sock.sendall(payload)
                except OSError as exc:
                    raise RHXConnectionError(f"向 RHX 命令端口写入失败：{exc}") from exc
                time.sleep(_COMMAND_PAUSE_S)

    def _read_return_markers(self, count: int, deadline: float) -> list[tuple[str, str]]:
        """读取 ``count`` 个 ``Return:`` 回执标记；``Return:`` 之间没有换行符，只能按标记切分。"""
        sock = self._require_command_socket()
        monitoring = threading.current_thread() is self._layout_thread
        while True:
            matches = _RETURN_MARKER_RE.findall(self._command_rx.decode("latin-1"))
            if len(matches) >= count:
                return matches
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return matches
            try:
                if monitoring:
                    if self._stop_event.is_set():
                        self._interrupted_replies = count
                        return matches
                    if not select.select([sock], [], [], min(remaining, 0.05))[0]:
                        continue
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            except OSError as exc:
                raise RHXConnectionError(f"读取 RHX 命令端口失败：{exc}") from exc
            if not chunk:
                raise RHXConnectionError("RHX 命令端口连接已被对端关闭。")
            self._command_rx += chunk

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
                if self._stop_event.is_set() and threading.current_thread() is self._layout_thread:
                    raise InterruptedError("停止核对波形布局")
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
            if len(matches) < len(params) + 1:
                raise RHXProtocolError(
                    f"RHX 命令回执不完整：期望 {len(params) + 1} 条，实际 {len(matches)} 条"
                    "（可能是 RHX 版本不支持某个参数，或命令端口被其它客户端占用）"
                )
            values: list[str | None] = []
            cursor = 0
            for name in expected:
                while cursor < len(matches) and not _marker_matches(matches[cursor][0], name):
                    cursor += 1
                if cursor >= len(matches):
                    values.append(None)
                    continue
                values.append(matches[cursor][1].strip())
                cursor += 1
            return values
        finally:
            if not self._interrupted_replies:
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
            count = self._probe_parameter(f"{chr(ord('a') + offset)}.numberamplifierchannels")
            if count is None:
                break
            counts.append(max(0, min(int(_parse_number(count) or 0), RHX_FRAMES_PER_BLOCK)))

        native_names: list[str] = []
        for port, count in enumerate(counts):
            for number in range(count):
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

        # 只在设备明确不支持 Enabled 时沿用全启用。TCP 输出开关仍逐项独立读取。
        self._disabled = set()
        if self._probe_parameter(f"{native_names[0]}.enabled") is not None:
            keys = [f"{name}.enabled" for name in native_names]
            values = self._read_settings(keys)
            self._disabled = {i for i, key in enumerate(keys) if values[key] == "false"}
        self._discover_nonamp_channels(counts)

    def _discover_nonamp_channels(self, counts: list[int]) -> None:
        """Record how many amplifier channels precede each optional output."""
        self._nonamp_after = {}
        self._nonamp_outputs = ()

        def probe(name: str, after: int) -> bool:
            if self._probe_parameter(f"{name}.tcpdataoutputenabled") is None:
                return False
            self._nonamp_after[name] = after
            return True

        # RHX 逐端口先排放大器，每片 RHD 再放三个 AUX 和一个 VDD。
        if self._controller_type != _STIM_CONTROLLER_TYPE:
            after = 0
            for port, count in enumerate(counts):
                if not count:
                    continue
                after += count
                prefix = chr(ord("A") + port)
                for chip in range(2):
                    for aux in range(1, 4):
                        probe(f"{prefix}-AUX{3 * chip + aux}", after)
                    probe(f"{prefix}-VDD{chip + 1}", after)

        # 无扩展板时只创建各方向前两路。USB2 从 00 起，其余从 1 / 01 起。
        usb2 = self._controller_type == "ControllerRecordUSB2"
        for group in ("ANALOG-IN", "ANALOG-OUT", "DIGITAL-IN", "DIGITAL-OUT"):
            if group == "ANALOG-OUT" and self._controller_type != _STIM_CONTROLLER_TYPE:
                continue
            digital = group.startswith("DIGITAL")
            for i in range(16 if digital else 8):
                suffix = str(i if usb2 else i + 1).zfill(2 if digital or usb2 else 1)
                if not probe(f"{group}-{suffix}", self._num_channels):
                    break

    def _probe_parameter(self, param: str) -> str | None:
        """Probe one optional setting without misaligning unlabelled replies."""
        expected_name = param.rsplit(".", 1)[-1].lower()
        with self._command_lock:
            self._send_commands([f"get {param}", "get runmode"])
            deadline = time.monotonic() + _PORT_PROBE_TIMEOUT_S
            try:
                while True:
                    text = self._command_rx.decode("latin-1")
                    matches = _RETURN_MARKER_RE.findall(text)
                    if any(
                        _marker_matches(name, "runmode") and value.strip()
                        for name, value in matches
                    ):
                        break
                    if time.monotonic() >= deadline:
                        raise RHXProtocolError(f"探测 {param} 回执超时")
                    try:
                        chunk = self._require_command_socket().recv(65536)
                    except socket.timeout:
                        continue
                    except OSError as exc:
                        raise RHXConnectionError(f"读取 RHX 命令端口失败：{exc}") from exc
                    if not chunk:
                        raise RHXConnectionError("RHX 命令端口连接已被对端关闭。")
                    self._command_rx += chunk

                text = self._command_rx.decode("latin-1")
                for name, value in _RETURN_MARKER_RE.findall(text):
                    if _marker_matches(name, expected_name):
                        return value.strip()
                if "unrecognized parameter" in text.lower():
                    return None
                raise RHXProtocolError(f"探测 {param} 回执无效")
            finally:
                # 哨兵 runmode 已在上方循环中收齐并随缓冲清空，避免残留在 socket 污染后续批量查询。
                self._command_rx.clear()

    def _read_thresholds(self) -> None:
        """读取全通道当前 Spike 检测阈值（每个通道一条 ``get``，批量下发按序对齐）。"""
        self._thresholds_uv = {}
        if not self._native_names:
            return
        params = [f"{name}.{_THRESHOLD_ITEM_NAME}" for name in self._native_names]
        try:
            replies = self._query_batch(params)
        except RHXProtocolError as exc:
            logger.warning("读取通道阈值失败，回退为默认 -50 µV：%s", exc)
            return
        for index, reply in enumerate(replies):
            value = _parse_number(reply)
            if value is not None:
                self._thresholds_uv[index] = value

    def _read_added_thresholds(self, channels: list[int]) -> None:
        # 在布局线程发布新 HIGH 之前核对。失败时保留旧读数，并明确标为未确认。
        if not channels:
            return
        keys = [f"{self._native_names[ch]}.{_THRESHOLD_ITEM_NAME}" for ch in channels]
        try:
            replies = self._query_batch(keys)
        except (RHXProtocolError, RHXConnectionError):
            replies = [None] * len(keys)
        for ch, raw in zip(channels, replies, strict=True):
            self._threshold_readbacks.pop(ch, None)
            if raw is None or not _NUMBER_RE.fullmatch(raw.strip()):
                self._threshold_unconfirmed.add(ch)
            else:
                self._remember_threshold(ch, float(raw))

    def _discover_band_flags(self) -> dict[int, dict[str, bool]]:
        """Read the complete word layout without mutating the active one mid-query."""
        flags = {i: {} for i in range(self._num_channels)}
        for flag, item in _ITEM_BY_FLAG.items():
            if self._controller_type != _STIM_CONTROLLER_TYPE and flag in _STIM_ONLY_BANDS:
                continue
            if flag == _SPIKE_FLAG and self._running:
                # Spike 有原生道名，不占 5001 采样字，运行中无需重复查询。
                for i in flags:
                    flags[i][flag] = self._band_flags[i][flag]
                continue
            keys = [f"{name}.{item}" for name in self._native_names]
            values = self._read_settings(keys)
            for index, key in enumerate(keys):
                flags[index][flag] = values[key] == "true"
        return flags

    def _read_nonamp_outputs(self) -> tuple[str, ...]:
        keys = [f"{name}.tcpdataoutputenabled" for name in self._nonamp_after]
        values = self._read_settings(keys)
        return tuple(name for name, key in zip(self._nonamp_after, keys) if values[key] == "true")

    def _available_high(self, flags: dict[int, dict[str, bool]]) -> list[int]:
        return [i for i, f in flags.items() if f["high"] and i not in self._disabled]

    def _select_available(self) -> None:
        enabled = self._available_high(self._band_flags)
        if not enabled:
            raise RHXProtocolError(f"{self.config.waveform_port} 请为已启用的放大器开启 HIGH 输出")
        selected = [i for i in self._active_channels if i in enabled]
        self._active_channels = selected or enabled[:len(self._active_channels) or 16]

    def _layout_keys(self) -> list[str]:
        # 同宽换道必关掉至少一个原采样字。未选中的 HIGH 或其它频段也会挤动列号。
        layout = self._layout
        if layout is None:
            return []
        keys = [
            f"{self._native_names[ch]}.{_BAND_ITEM_BY_NAME[band]}"
            for ch, band in layout.amplifier_slots
        ]
        keys.extend(f"{name}.tcpdataoutputenabled" for name in self._nonamp_outputs)
        return keys

    def _layout_matches(self, keys: Sequence[str]) -> bool:
        return bool(keys) and all(v == "true" for v in self._read_settings(keys).values())

    def _scan_plan(self) -> tuple[list[list[str]], float]:
        keys = self._layout_keys()
        if not self.config.read_only:
            return [keys], self.config.layout_poll_interval_s
        # 每批加一条 runmode，均分避免末批只有一两条。稳定时每秒至多 80 条。
        n = max(1, math.ceil(len(keys) / _LAYOUT_SLICE))
        delay = (math.ceil(len(keys) / n) + 1) / _READ_ONLY_GETS_PER_S
        return [keys[i::n] for i in range(n)], max(delay, self.config.layout_poll_interval_s)

    def _reserve_pending(self, scan_s: float) -> None:
        # 从首批查询开始到每个开关都核对一次，期间进入下一轮的块也要暂存。
        slices, delay = self._scan_plan()
        window = len(slices) * delay + (len(slices) + 1) * scan_s
        # 留足短时突发，含四倍速字节回放；每批只放行一个分批间隔内的块。
        capacity = math.ceil(4.5 * window * self._sample_rate_hz / RHX_FRAMES_PER_BLOCK)
        if capacity <= self._pending_blocks.capacity:
            return
        larger: BoundedRingBuffer[_ClockedBlock] = BoundedRingBuffer(capacity)
        for block in self._pending_blocks.pop_all():
            larger.push(block)
        self._pending_blocks = larger

    def _layout_loop(self) -> None:
        """Check RHX from a separate control thread, never from a socket reader."""
        # 每批记录发查询前的块序号。只有它之后核过所有原采样字，才能放行它之前的块。
        # 两次查询之间改后又改回、命令与数据端的传输延迟仍是盲区，正式试测必须固定输出。
        try:
            with _receiver_limits():
                boundaries: deque[int] = deque()
                groups, delay = self._scan_plan()
                index = 0
                epoch = self._layout_epoch
                next_tail_check = 0.0
                while not self._stop_event.wait(delay):
                    while not self._command_lock.acquire(timeout=0.05):
                        if self._stop_event.is_set():
                            return
                    try:
                        if self._stop_event.is_set() or self._stream_errors:
                            return
                        if epoch != self._layout_epoch:
                            epoch = self._layout_epoch
                            groups, delay = self._scan_plan()
                            boundaries.clear()
                            index = 0
                        boundaries.append(self._pending_blocks.total_pushed)
                        started = time.monotonic()
                        # 宽阵列的尾包可能仍要等十几秒。停发后补一次全查，不对空闲端口反复补查。
                        tail = (
                            self.config.read_only and len(groups) * delay > _WAVEFORM_STALL_S
                            and self._sample_time and started - self._sample_time > 0.6
                            and self._pending_blocks.size and started >= next_tail_check
                        )
                        if tail:
                            next_tail_check = started + 60
                            boundaries = deque([boundaries[-1]] * len(groups))
                        keys = self._layout_keys() if tail else groups[index]
                        changed = not self._layout_matches(keys)
                        index = (index + 1) % len(groups)
                        scan_s = time.monotonic() - started
                        if self._stop_event.is_set():
                            return
                        # 只增不减会改变帧宽，旧字间距读出的时间戳不再连续。
                        if changed or self._waveform_resync_streak:
                            flags = self._discover_band_flags()
                            nonamp = self._read_nonamp_outputs()
                            changed = (
                                changed or flags != self._band_flags
                                or nonamp != self._nonamp_outputs
                            )
                            if changed and not self._stop_event.is_set():
                                # 整表可能跨越一次换道，不能采用混合回复。
                                flags = self._discover_band_flags()
                                nonamp = self._read_nonamp_outputs()
                                if not self.config.read_only:
                                    active = set(self._active_channels)
                                    self._read_added_thresholds(
                                        [ch for ch in self._available_high(flags)
                                         if ch not in active]
                                    )
                            elif self._waveform_resync_streak >= _MAX_WAVEFORM_RESYNC_STREAK:
                                remove = "、".join(nonamp) or "除所需 HIGH 和 SPK 外的所有输出"
                                self._stream_failed(
                                    self.config.waveform_port,
                                    "波形流持续无法对齐，请在 Data Output "
                                    f"关闭{remove}后重新连接。",
                                )
                                return
                        with self._publish_lock:
                            if self._stop_event.is_set() or self._stream_errors:
                                return
                            if changed:
                                self._invalidate_layout()
                                self._layout_changes += 1
                                previous = set(self._available_high(self._band_flags))
                                enabled = self._available_high(flags)
                                self._nonamp_outputs = nonamp
                                # 原本观察全部输出时，同宽替换仍观察全部，不能只留下交集。
                                if (
                                    previous == set(self._active_channels)
                                    and len(previous) == len(enabled)
                                    and previous != set(enabled)
                                ):
                                    self._active_channels = enabled
                                self._band_flags = flags
                                self._select_available()
                                self._rebuild_layout()
                                self._queue_warning("RHX 输出通道已变，未确认波形已丢弃并标记缺口")
                            elif len(boundaries) == len(groups):
                                boundary = boundaries.popleft()
                                # 有界暂存若曾覆盖，边界之前被覆盖的块不能用新到的块补数。
                                newer = self._pending_blocks.total_pushed - boundary
                                count = self._pending_blocks.size - newer
                                # 尾包全查后分批转移，避免一次放行数千块覆盖已确认队列。
                                if self.config.read_only and len(groups) > 1:
                                    ring = self._waveform_buffer
                                    count = min(count, ring.capacity - ring.size)
                                for block in self._pending_blocks.pop_all(count):
                                    self._waveform_buffer.push(block)
                                if count > 0:
                                    self._last_waveform_release = time.monotonic()
                            before = self._pending_blocks.total_pushed
                            self._reserve_pending(scan_s)
                            # 扩容后环形队列的累计计数从搬入的块数起算。
                            offset = before - self._pending_blocks.total_pushed
                            if offset:
                                boundaries = deque(v - offset for v in boundaries)
                            self._update_lag()
                    finally:
                        self._command_lock.release()
        except Exception as exc:
            if self._stop_event.is_set():
                return
            with self._publish_lock:
                self._invalidate_layout()
            self._stream_failed(self.config.command_port, f"波形布局核对失败：{exc}")

    def _discard_pending(self, count: int | None = None) -> None:
        for block in self._pending_blocks.pop_all(count):
            self._record_gap(
                block.timestamp_start,
                block.timestamp_start + block.samples_uv.shape[1],
                layout=True,
            )

    def _invalidate_layout(self) -> None:
        self._layout_epoch += 1
        self._layout = None
        self._waveform_resync_streak = 0
        self._last_waveform_release = 0.0
        self._layout_transition = True
        self._discard_pending()
        while True:
            try:
                self._waveform_raw_queue.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    # 布局重建
    # ------------------------------------------------------------------

    def _rebuild_layout(self) -> None:
        """根据当前频段开关生成不可变布局快照并原子替换。"""
        # 禁用的放大器仍占字。板载数字线按方向打包，整组仅占一字。
        extras: dict[int, int] = {}
        digital_words = set()
        for name in self._nonamp_outputs:
            if name.startswith("DIGITAL-"):
                digital_words.add(name.rsplit("-", 1)[0])
            else:
                after = self._nonamp_after[name]
                extras[after] = extras.get(after, 0) + 1
        slots: list[tuple[int, str]] = []
        high_position = {}
        wide_position = {}
        offset = 0
        for index in range(self._num_channels):
            flags = self._band_flags.get(index, {})
            for band in RHX_BAND_ORDER:
                if flags.get(band):
                    if band == "wide":
                        wide_position[index] = len(slots) + offset
                    if band == "high":
                        high_position[index] = len(slots) + offset
                    slots.append((index, band))
            offset += extras.get(index + 1, 0)
        with self._state_lock:
            active = tuple(self._active_channels)
            missing = [channel for channel in active if channel not in high_position]
            if missing:
                logger.warning("以下通道的 HIGH 输出未生效，已从波形块中剔除：%s", missing)
            kept_active = tuple(channel for channel in active if channel in high_position)
            wide = tuple(ch for ch in kept_active if ch in wide_position)
            layout = _WaveformLayout(
                wide_channels=wide,
                raw_slots=np.array(
                    [wide_position.get(ch, high_position[ch]) for ch in kept_active], dtype=np.intp
                ) if wide else None,
                amplifier_slots=tuple(slots),
                words_per_frame=len(slots) + offset + len(digital_words),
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
        timeout = min(self.config.socket_timeout_s, _CONNECT_ATTEMPT_TIMEOUT_S)
        for attempt in range(_CONNECT_RETRIES):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                # Windows 在 connect 时协商 TCP 窗口缩放，SO_RCVBUF 必须在 connect 前设置。
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._recv_buffer_bytes)
                sock.settimeout(timeout)
                sock.connect((self.config.host, port))
                return sock
            except OSError as exc:
                last_error = exc
                sock.close()
                if attempt + 1 < _CONNECT_RETRIES:
                    time.sleep(_CONNECT_RETRY_DELAY_S)
        raise RHXConnectionError(
            f"无法连接 Intan RHX {label}端口 {self.config.host}:{port}"
            f"（重试 {_CONNECT_RETRIES} 次仍失败：{last_error}）。"
            "请确认 RHX 已启动并在 Network → Remote TCP Control 中打开该端口。"
        ) from last_error

    def _read_settings(self, keys: Sequence[str]) -> dict[str, str]:
        values = {}
        for key, raw in zip(keys, self._query_batch(keys), strict=True):
            value = (raw or "").strip().lower()
            if key.endswith(_THRESHOLD_ITEM_NAME):
                if not _NUMBER_RE.fullmatch(value):
                    raise RHXProtocolError(f"{key} 阈值读回无效：{raw!r}")
                value = f"{float(value):g}"
            elif key.startswith("TCP"):
                if value not in {"disconnected", "pending", "connected"}:
                    raise RHXProtocolError(f"{key} 状态读回无效：{raw!r}")
            elif value not in {"true", "false"}:
                raise RHXProtocolError(f"{key} 开关读回无效：{raw!r}")
            values[key] = value
        return values

    def _write_verified(
        self, updates: dict[str, str], *, strict: bool = True
    ) -> dict[str, str]:
        """Only change settings we can read, and remember the last confirmed write."""
        with self._command_lock:
            before = self._read_settings(list(updates))
            changed = {key: value for key, value in updates.items() if before[key] != value}
            if not changed:
                return before
            previous = self._restore.copy()
            for key, target in changed.items():
                original, last = previous.get(key, (before[key], before[key]))
                # 若其间有人改过，下一次主动写入以刚读到的值为恢复目标。
                self._restore[key] = (original if before[key] == last else before[key], target)
            self._send_commands([f"set {key} {value}" for key, value in changed.items()])
            after = self._read_settings(list(changed))
            errors = []
            for key, target in changed.items():
                if after[key] != target:
                    errors.append(f"{key} 请求 {target}，读回 {after[key]}")
                    if after[key] != before[key]:
                        # 设备改写了请求值，断开时应以实际读回值判断是否还能恢复。
                        self._restore[key] = (self._restore[key][0], after[key])
                    elif key in previous:
                        self._restore[key] = previous[key]
                    else:
                        self._restore.pop(key)
            if errors:
                message = "RHX 设置不匹配：" + "、".join(errors)
                self._record_error(message)
                if strict:
                    raise RHXProtocolError(message)
            return {**before, **after}

    def _restore_settings(self) -> None:
        if not self._restore:
            return
        # 按写入的逆序逐项比较、恢复、核对。某个无效回执不能挡住其它设置。
        keys = [k for k in reversed(self._restore) if self._restore[k][0] != self._restore[k][1]]
        port_deadline = time.monotonic() + 1.2
        for index, key in enumerate(keys):
            original, written = self._restore[key]
            try:
                current = self._read_settings([key])[key]
                # 关掉数据连接后，RHX 主循环可能要 0.2–1 秒才恢复监听。
                if key.endswith(".status") and written == "pending":
                    while current == "connected" and time.monotonic() < port_deadline:
                        time.sleep(0.05)
                        current = self._read_settings([key])[key]
                if current != written:
                    self._restore_skipped.append(key)
                else:
                    self._send_commands([f"set {key} {original}"])
                    if self._read_settings([key])[key] != original:
                        self._restore_failures.append(key)
            except RHXProtocolError as exc:
                self._restore_failures.append(key)
                logger.error("RHX 无法核对 %s：%s", key, exc)
            except (OSError, RHXConnectionError) as exc:
                self._restore_failures.extend(keys[index:])
                logger.error("RHX 恢复设置时通信异常：%s", exc)
                break
        self._restore.clear()
        messages = []
        if self._restore_failures:
            messages.append("恢复失败：" + "、".join(self._restore_failures))
        if self._restore_skipped:
            messages.append("当前值已变，跳过恢复：" + "、".join(self._restore_skipped))
        if messages:
            self._record_error("；".join(messages))
            self._flush_warnings()

    def _configure_socket_persistence(self) -> None:
        sockets = ("TCPCommandSocket", "TCPWaveformDataSocket", "TCPSpikeDataSocket")
        self._write_verified({f"{name}.StatusOnClientDisconnect": "pending" for name in sockets})

    def _ensure_data_ports_listening(self) -> None:
        for name, port in (
            ("TCPWaveformDataSocket", self.config.waveform_port),
            ("TCPSpikeDataSocket", self.config.spike_port),
        ):
            key = f"{name}.status"
            status = self._read_settings([key])[key]
            if status == "connected":
                raise RHXConnectionError(f"RHX {port} 已被占用，请检查数据端口")
            if status == "disconnected":
                if self.config.read_only:
                    raise RHXConnectionError(f"只读模式请先在 RHX 打开 {port} 端口")
                self._write_verified({key: "pending"})

    def _open_data_sockets(self) -> None:
        for port, label in (
            (self.config.waveform_port, "波形"),
            (self.config.spike_port, "Spike"),
        ):
            sock = self._connect_socket(port, label)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._recv_buffer_bytes)
            sock.settimeout(_RECV_TIMEOUT_S)
            if label == "波形":
                self._waveform_sock = sock
            else:
                self._spike_sock = sock

    def set_recv_buffer_bytes(self, value: int) -> bool:
        """设置 TCP 接收缓冲区（字节）；已打开的数据 socket 会尝试立即调整。"""
        value = max(64 * 1024, min(int(value), 16 * 1024 * 1024))
        self._recv_buffer_bytes = value
        success = True
        for sock in (self._waveform_sock, self._spike_sock):
            if sock is None:
                continue
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, value)
            except OSError:
                success = False
        return success

    def playback_seconds(self) -> float:
        """查询 RHX 当前回放时间，用于判断实际回放速度是否接近 1x。"""
        try:
            raw = self._query_one("currenttimeseconds")
            return float(str(raw).split()[-1])
        except (TypeError, ValueError, OSError, RuntimeError):
            return -1.0

    def _update_lag(self) -> None:
        # 在核对线程或消费端量已解码的样点，不把等待布局确认的时间算到上游。
        if not self._sample_time or self._next_sample is None or self._sample_rate_hz <= 0:
            return
        t = self._sample_time
        offset = t - self._next_sample / self._sample_rate_hz
        if (self._lag_origin is None or self._lag_clock != self._clock_id
                or t - self._lag_seen > _WAVEFORM_STALL_S):
            self._lag_origin = offset
            self._lag_check = t
            self._check_lag_s = 0.0
            self._slow_windows = 0
            self._lag_clock = self._clock_id
        self._lag_seen = t
        self._lag_origin = min(self._lag_origin, offset)
        self._lag_s = offset - self._lag_origin
        elapsed = t - self._lag_check
        if elapsed >= 1.0:
            growing = self._lag_s - self._check_lag_s >= 0.1 * elapsed
            self._slow_windows = self._slow_windows + 1 if growing else 0
            self._lag_check, self._check_lag_s = t, self._lag_s

    def _port_hint(self, now: float) -> str:
        if not self._running or not self._started_at or now - self._started_at < 5:
            return ""
        quiet = []
        if not self._sample_time and not self._last_waveform_release:
            quiet.append(f"{self.config.waveform_port} 未收到有效 HIGH 波形，请确认已运行或播放")
        if not self._last_spike_rx:
            quiet.append(f"{self.config.spike_port} 未收到 SPK（可能只是无事件）")
        if not quiet:
            return ""
        return "；".join(quiet) + (
            "。请在 RHX 的 Network → Remote TCP Control → Data Output 核对输出和端口，"
            "勾选 Remain Pending When Client Disconnects 并点 Connect。"
            "若被其他程序占用，请在两边一起换端口。"
        )

    @property
    def connection_state(self) -> str:
        """Return the live stream state, independent of whether any spikes occurred."""
        if not self._connected:
            return "已断开"
        if self._stream_errors:
            return "部分数据流中断"
        if not self._running:
            return "命令已连"
        if self._pending_dropped_blocks:
            return "部分数据流中断"
        if not self._last_waveform_release:
            return "等首包"
        if time.monotonic() - self._last_waveform_release > _WAVEFORM_STALL_S:
            return "部分数据流中断"
        return "正常"

    def rx_stats(self) -> dict:
        """返回接收线程/队列诊断快照，供 RX watchdog 判断哪一路停止排空。"""
        now = time.monotonic()

        def age(last: float) -> float:
            return (now - last) if last > 0.0 else -1.0

        thresholds = self._threshold_readbacks.copy()
        with self._publish_lock:
            connection = self.connection_state
            self._update_lag()
            lag = self._lag_s
            warning = ""
            if (self._running and connection != "部分数据流中断" and self._slow_windows >= 2
                    and lag >= 0.5 and now - self._sample_time <= _WAVEFORM_STALL_S):
                warning = (
                    f"RHX 发出的数据跟不上实时，已落后 {lag:.1f} 秒。"
                    "请在 RHX 的 Data Output 里减少输出的 HIGH 通道。"
                )
            pending_dropped = self._pending_dropped_blocks
            received_clock_id, received_sample = self._clock_id, self._next_sample
            confirmed_dropped = self._waveform_buffer.dropped_count - self._waveform_baseline
            gap_samples = self._gap_samples
            layout_gap_samples = self._layout_gap_samples
            gap_intervals = list(self._gap_intervals)
            layout_changes = self._layout_changes
            spike_channels = tuple(ch for ch, f in self._band_flags.items() if f.get("spike"))
        error = "；".join(self._stream_errors.copy().values())
        if connection == "部分数据流中断" and not error:
            reason = (
                f"待确认波形已覆盖 {pending_dropped} 块，请断开重连"
                if pending_dropped else "超过 2 秒没有新确认的波形"
            )
            error = f"{self.config.waveform_port} {reason}"
        unconfirmed = tuple(sorted(self._threshold_unconfirmed.copy()))
        mismatches = [f"{self._native_names[ch]} 阈值未确认" for ch in unconfirmed]
        mismatches.extend(
            f"{self._native_names[ch]} 阈值请求 {target}，读回 {actual}"
            for ch, (_, target, actual) in thresholds.items()
            if actual is not None and actual != target
        )
        return {
            "connection_state": connection,
            "port_hint": self._port_hint(now),
            "lag_s": lag,
            "lag_warning": warning,
            "received_clock_id": received_clock_id,
            "received_sample": received_sample,
            "threshold_warning": "、".join(mismatches),
            "stream_error": error,
            "waveform_port": self.config.waveform_port,
            "spike_port": self.config.spike_port,
            "spike_channels": spike_channels,
            "spike_stream_failed": self.config.spike_port in self._stream_errors,
            "threshold_readbacks": thresholds,
            "threshold_unconfirmed": unconfirmed,
            "restore_failures": list(self._restore_failures),
            "restore_skipped": list(self._restore_skipped),
            "waveform_raw_dropped_bytes": self._raw_dropped_bytes["波形"],
            "spike_raw_dropped_bytes": self._raw_dropped_bytes["Spike"],
            "waveform_resync_bytes": self._waveform_resync_bytes,
            "spike_resync_bytes": self._spike_resync_bytes,
            "waveform_dropped_blocks": confirmed_dropped,
            "pending_dropped_blocks": pending_dropped,
            "spike_unknown_events": self._spike_unknown_events,
            "spike_dropped_events": self._spike_buffer.dropped_count - self._spike_baseline,
            "gap_samples": gap_samples,
            "timestamp_gap_samples": gap_samples - layout_gap_samples,
            "layout_gap_samples": layout_gap_samples,
            "gap_intervals": gap_intervals,
            "layout_changes": layout_changes,
            "waveform_bytes": int(self._waveform_bytes_received),
            "spike_bytes": int(self._spike_bytes_received),
            "waveform_chunks": int(self._waveform_chunks_received),
            "spike_chunks": int(self._spike_chunks_received),
            "waveform_age_s": age(self._last_waveform_rx),
            "spike_age_s": age(self._last_spike_rx),
            "waveform_loop_age_s": age(self._last_waveform_loop),
            "spike_loop_age_s": age(self._last_spike_loop),
            "waveform_reader_alive": bool(
                self._waveform_thread is not None and self._waveform_thread.is_alive()
            ),
            "spike_reader_alive": bool(
                self._spike_thread is not None and self._spike_thread.is_alive()
            ),
            "waveform_decoder_alive": bool(
                self._waveform_decoder_thread is not None
                and self._waveform_decoder_thread.is_alive()
            ),
            "spike_decoder_alive": bool(
                self._spike_decoder_thread is not None
                and self._spike_decoder_thread.is_alive()
            ),
            "waveform_raw_queue": self._waveform_raw_queue.qsize(),
            "spike_raw_queue": self._spike_raw_queue.qsize(),
            "waveform_ring": self._waveform_buffer.size,
            "spike_ring": self._spike_buffer.size,
        }

    def get_recv_buffer_bytes(self) -> int:
        """读取当前 socket 实际生效的接收缓冲区大小（字节）。"""
        for sock in (self._waveform_sock, self._spike_sock):
            if sock is not None:
                try:
                    return int(sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
                except OSError:
                    continue
        return int(self._recv_buffer_bytes)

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

    def _stream_failed(self, port: int, reason: str) -> None:
        if self._stop_event.is_set():
            return
        message = f"{port} {reason}"
        self._stream_errors[port] = message
        self._running = False
        self._record_error(message)

    def _record_error(self, message: str) -> None:
        self._last_error = message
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
        """5001 专用接收线程：只做 recv + 入队，避免解码阻塞 socket 读取。"""
        sock = self._waveform_sock
        assert sock is not None
        try:
            stop = self._stop_event
            while sock is self._waveform_sock and not stop.is_set():
                epoch = self._layout_epoch
                self._last_waveform_loop = time.monotonic()
                try:
                    data = sock.recv(_RECV_CHUNK_BYTES)
                except socket.timeout:
                    continue
                except OSError:
                    if sock is self._waveform_sock and not stop.is_set():
                        self._stream_failed(self.config.waveform_port, "RHX 波形端口读取异常。")
                    return
                if not data:
                    if sock is self._waveform_sock and not stop.is_set():
                        self._stream_failed(self.config.waveform_port, "波形端口被对端关闭。")
                    return
                if self._waveform_sock is not sock or self._layout is None:
                    continue
                self._waveform_bytes_received += len(data)
                self._waveform_chunks_received += 1
                self._last_waveform_rx = time.monotonic()
                self._enqueue_raw(self._waveform_raw_queue, data, "波形", epoch)
        except Exception as exc:
            if sock is self._waveform_sock and not stop.is_set():
                self._stream_failed(self.config.waveform_port, f"波形接收线程异常退出：{exc}")

    def _waveform_decode_loop(self) -> None:
        """5001 解码线程：消费原始字节块，切帧并推入环形缓冲。"""
        buffer = _WaveformBytes()
        current = -1
        previous = 0
        try:
            stop = self._stop_event
            while not stop.is_set():
                try:
                    epoch, sequence, data = self._waveform_raw_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if epoch != self._layout_epoch:
                    continue
                if current != epoch:
                    buffer.clear()
                    current = epoch
                elif sequence != previous + 1:
                    self._waveform_resync_bytes += len(buffer)
                    buffer.clear()
                previous = sequence
                buffer.extend(data)
                buffer.epoch = epoch
                self._consume_waveform(buffer)
            # 停流时半包已离开队列，清队列时不会再计到。
            self._raw_dropped_bytes["波形"] += len(buffer)
        except Exception as exc:
            self._stream_failed(self.config.waveform_port, f"波形解码线程异常退出：{exc}")

    def _spike_loop(self) -> None:
        """5002 专用接收线程：只做 recv + 入队。"""
        sock = self._spike_sock
        assert sock is not None
        try:
            stop = self._stop_event
            while not stop.is_set():
                self._last_spike_loop = time.monotonic()
                try:
                    data = sock.recv(_RECV_CHUNK_BYTES)
                except socket.timeout:
                    continue
                except OSError:
                    if not self._stop_event.is_set():
                        self._stream_failed(self.config.spike_port, "RHX Spike 端口读取异常。")
                    return
                if not data:
                    if not self._stop_event.is_set():
                        self._stream_failed(self.config.spike_port, "Spike 端口被对端关闭。")
                    return
                self._spike_bytes_received += len(data)
                self._spike_chunks_received += 1
                self._last_spike_rx = time.monotonic()
                self._enqueue_raw(self._spike_raw_queue, data, "Spike")
        except Exception as exc:
            self._stream_failed(self.config.spike_port, f"Spike 接收线程异常退出：{exc}")

    def _spike_decode_loop(self) -> None:
        """5002 解码线程：消费原始字节块并推入 Spike 环形缓冲。"""
        buffer = bytearray()
        previous = 0
        try:
            stop = self._stop_event
            while not stop.is_set():
                try:
                    _, sequence, data = self._spike_raw_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if sequence != previous + 1:
                    self._spike_resync_bytes += len(buffer)
                    buffer.clear()
                previous = sequence
                buffer.extend(data)
                self._consume_spikes(buffer)
            # 停流时半包已离开队列，清队列时不会再计到。
            self._raw_dropped_bytes["Spike"] += len(buffer)
        except Exception as exc:
            self._stream_failed(self.config.spike_port, f"Spike 解码线程异常退出：{exc}")

    def _enqueue_raw(
        self, q: queue.Queue[tuple[int, int, bytes]], data: bytes, label: str, epoch: int = 0
    ) -> None:
        # 每个 recv 编序号。若覆盖造成断点，解码线程必须先丢掉上一个残包。
        self._raw_sequence[label] += 1
        chunk = (epoch, self._raw_sequence[label], data)
        try:
            q.put_nowait(chunk)
        except queue.Full:
            try:
                lost = q.get_nowait()
                self._raw_dropped_bytes[label] += len(lost[2])
            except queue.Empty:
                pass
            # 每个队列只有一个读 socket 的生产者，其余线程只取走数据。
            q.put_nowait(chunk)

    def _drain_raw_queues(self) -> None:
        # 读线程和解码线程均已退出，按实际长度记下未解码的尾块。
        for label, q in (("波形", self._waveform_raw_queue), ("Spike", self._spike_raw_queue)):
            while True:
                try:
                    _, _, data = q.get_nowait()
                    self._raw_dropped_bytes[label] += len(data)
                except queue.Empty:
                    break

    def _consume_waveform(self, buffer: bytearray) -> None:
        """从字节缓冲中切出完整数据块：魔数对齐 + 128 个逐帧时间戳连续性校验。"""
        epoch = getattr(buffer, "epoch", self._layout_epoch)
        layout = self._layout
        if layout is None or epoch != self._layout_epoch:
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
            ticks, cuts, high, raw = self._decode_waveform_block(buffer, dtype, layout)
            if cuts is None:
                # 布局切换、半截数据或其它来源的字干扰：丢弃当前魔数后重新对齐。
                self._waveform_resync_streak += 1
                self._resync_waveform(buffer)
                continue
            self._waveform_resync_streak = 0

            with self._publish_lock:
                # 本地选行不会改变帧宽或字序，已在解码的块仍带着原来的正确道号。
                if epoch != self._layout_epoch:
                    buffer.clear()
                    return
                self._publish_runs(ticks, cuts, high, layout, raw)
            del buffer[:block_bytes]

    def _expand_tick(self, tick: int, reference: int) -> tuple[int, bool]:
        # 先取有符号差，跨过 uint32 零点后继续使用展开的样点号。
        delta = (tick - reference + 2**31) % 2**32 - 2**31
        # 从高半区重置到零也可能算出正差。跨零且缺口超过断流时限时，
        # 不能据此补记巨量丢帧，按重置处理。此限制只用于正差跨零的情况。
        if tick < reference % 2**32 and delta > max(
            RHX_FRAMES_PER_BLOCK, _WAVEFORM_STALL_S * self._sample_rate_hz
        ):
            return tick, True
        return reference + delta, False

    def _mark_overlap(self) -> None:
        # 两路独立传输，旧段覆盖到哪一路更远就保护到哪一路，右端点不含。
        self._previous_end = max(
            self._previous_end, self._next_sample or 0, self._max_spike_sample + 1
        )

    def _advance_clock(self, start: int = 0) -> None:
        self._mark_overlap()
        # 新时钟从原始样点重新起算。只保留从该起点到旧段末尾最近一圈的重叠，
        # 否则先自然回绕、再重置时会把整个新一圈都判为待确认。
        if self._previous_end >= 2**32:
            overlap = (self._previous_end - start) % 2**32
            # 旧段恰好走完整圈时，余数为零仍有一圈重叠。
            self._previous_end = start + (overlap or 2**32)
        # 若 5001 先切段，保留旧事件参照，供迟到的 5002 识别同一次回退。
        # -1 表示旧段还没有事件，None 表示两路已同步。
        self._spike_before_wave_reset = None if self._spike_rewound else self._max_spike_sample
        if self._spike_before_wave_reset is not None and self._spike_before_wave_reset >= 2**32:
            self._spike_before_wave_reset %= 2**32
        self._max_spike_sample = -1
        self._spike_rewound = False
        self._clock_id += 1

    def _publish_runs(
        self, ticks: np.ndarray, cuts: np.ndarray, high: np.ndarray | None,
        layout: _WaveformLayout, raw: np.ndarray | None,
    ) -> None:
        # 只遍历连续区间，块内跳号不允许错误外推到后续样点。
        for lo, hi in zip([0, *cuts], [*cuts, len(ticks)]):
            start = int(ticks[lo])
            if self._next_sample is not None:
                expanded, reset = self._expand_tick(start, self._next_sample)
                if reset or expanded < self._next_sample:
                    self._advance_clock(start)
                else:
                    start = expanded
                    if start > self._next_sample:
                        self._record_gap(self._next_sample, start, layout=self._layout_transition)
            elif self._spike_rewound:
                # 首块波形到达前事件已回退，旧标签不能留给首块使用。
                self._advance_clock(start)
            elif self._max_spike_sample >= 0:
                # 5002 可能在首块波形到达前已经过零。
                expanded, reset = self._expand_tick(start, self._max_spike_sample)
                if reset:
                    self._advance_clock(start)
                else:
                    start = max(start, expanded)
            self._layout_transition = False
            self._next_sample = start + int(hi - lo)
            self._sample_time = time.monotonic()
            if high is not None:
                target = self._pending_blocks if self._connected else self._waveform_buffer
                if self._connected and target.size == target.capacity:
                    # 先取出将被覆盖的块，按其实际长度记缺口（时间戳跳号会切出短块）。
                    self._discard_pending(1)
                    self._pending_dropped_blocks += 1
                uv = np.ascontiguousarray(high[:, lo:hi])
                target.push(
                    _ClockedBlock(
                        start,
                        self._sample_rate_hz,
                        np.array(layout.active_channels, dtype=np.int32),
                        uv,
                        clock_id=self._clock_id,
                        raw_samples_uv=uv if raw is None else np.ascontiguousarray(raw[:, lo:hi]),
                        wide_channels=layout.wide_channels,
                        rail_uv=self._rail_uv,
                    )
                )

    def _record_gap(self, start: int, end: int, *, layout: bool) -> None:
        self._gap_samples += end - start
        if layout:
            self._layout_gap_samples += end - start
        # 暂存块被丢弃时，时间轴上更晚的跳号可能已经记过。向左右合并。
        gaps = self._gap_intervals
        left = bisect_left(gaps, (start,))
        if left and gaps[left - 1][1] >= start:
            left -= 1
            start = gaps[left][0]
        right = left
        while right < len(gaps) and gaps[right][0] <= end:
            end = max(end, gaps[right][1])
            right += 1
        gaps[left:right] = [(start, end)]
        if len(gaps) > 256:
            del gaps[:-256]

    def _decode_waveform_block(
        self, buffer: bytearray, dtype: np.dtype, layout: _WaveformLayout
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """解包并在取发布锁前转换电压。返回的数组均不引用原缓冲。"""
        frames = np.frombuffer(buffer, dtype=dtype, count=1)["frames"][0]
        ticks = frames["timestamp"].copy()
        # uint32 差值自然回绕。仍要求至少 95% 的相邻帧连续，复用跳点切段。
        cuts = np.flatnonzero(np.diff(ticks) != 1) + 1
        high = raw = None
        if len(cuts) * 20 > len(ticks) - 1:
            cuts = None
        elif layout.high_slots.size:
            zero, scale = self.config.adc_zero_offset, self.config.adc_to_uv_scale
            high = adc_counts_to_uv(frames["words"][:, layout.high_slots].T, zero, scale)
            if layout.raw_slots is not None:
                raw = adc_counts_to_uv(frames["words"][:, layout.raw_slots].T, zero, scale)
        # 调试器或采样器可能保留整个栈帧，必须先释放对可变字节缓冲的导出。
        del frames
        return ticks, cuts, high, raw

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

    def _stamp_spike(self, tick: int) -> tuple[int | None, int]:
        # 调用方按小批持有发布锁，仍按到达顺序逐条判定时钟回退。
        # 5001 还可能送来旧波形。即使新事件已超过旧段末尾，也不能归入旧段。
        if self._spike_rewound:
            return None, tick
        reference = max(self._max_spike_sample, self._next_sample or -1)
        timestamp, reset = (
            self._expand_tick(tick, reference) if reference >= 0 else (tick, False)
        )
        if timestamp < 0:
            # 早于本次可展开的起点，保留原始值待确认，不影响本轮边界。
            return None, tick
        # 5001 先切段时，5002 看到回退或走出重叠区才算追上。此前只更新旧参照。
        prior = self._spike_before_wave_reset
        if prior is not None and not reset:
            if timestamp < self._previous_end and timestamp + RHX_FRAMES_PER_BLOCK > prior:
                self._spike_before_wave_reset = max(prior, timestamp)
                return None, timestamp
            self._spike_before_wave_reset = None
        # 容许同一块内各道的事件乱序。跨块回退先隔离，段号只由波形推进。
        if reset or timestamp + RHX_FRAMES_PER_BLOCK <= self._max_spike_sample:
            self._mark_overlap()
            self._spike_rewound = True
            return None, timestamp
        self._max_spike_sample = max(self._max_spike_sample, timestamp)
        clock = None if timestamp < self._previous_end else self._clock_id
        return clock, timestamp

    def _stamp_batch(
        self, events: list[tuple[int, int, int]]
    ) -> list[tuple[int | None, SpikeEvent]]:
        # 时间戳是元组首项。两路都在首个半圈内时，有符号差不会跨圈。
        # 整批连同此前事件最大值都不可能触发 128 点回退，才可共用时钟。
        if events and not self._spike_rewound and self._spike_before_wave_reset is None:
            lo = min(events)[0]
            hi = max(self._max_spike_sample, max(events)[0])
            if (
                lo >= self._previous_end
                and hi < lo + RHX_FRAMES_PER_BLOCK
                and max(hi, self._next_sample or 0) < 2**31
            ):
                self._max_spike_sample = hi
                return [(self._clock_id, SpikeEvent(*event)) for event in events]
        batch = []
        for tick, channel_index, spike_id in events:
            clock, timestamp = self._stamp_spike(tick)
            batch.append((clock, SpikeEvent(timestamp, channel_index, spike_id)))
        return batch

    def _consume_spikes(self, buffer: bytearray) -> None:
        """按 14 字节定长块向量化解包，命中未知通道名时跳过并告警。"""
        while len(buffer) >= RHX_SPIKE_CHUNK_BYTES:
            if not buffer.startswith(RHX_SPIKE_MAGIC_BYTES):
                self._resync_spikes(buffer)
                continue
            consumed, events = self._decode_spike_chunks(
                buffer, min(len(buffer) // RHX_SPIKE_CHUNK_BYTES, RHX_FRAMES_PER_BLOCK)
            )
            if consumed == 0:
                self._resync_spikes(buffer)
                continue
            if events:
                # 消费者短暂停顿时只让解码线程等，读 socket 的线程始终照常入队。
                # 原始队列到四分之三或一秒无人取数就照常覆盖，避免反向堵住接收。
                ring = self._spike_buffer
                if self._running and len(events) <= ring.capacity < ring.size + len(events):
                    q = self._spike_raw_queue
                    deadline = self._last_spike_poll + 1.0
                    while (
                        self._running and not self._stop_event.is_set()
                        and q.qsize() * 4 < q.maxsize * 3 and time.monotonic() < deadline
                    ):
                        if self._stop_event.wait(0.002) or ring.size + len(events) <= ring.capacity:
                            break
                # 一次最多处理 128 条，避免大包长时间挡住波形时钟推进。
                with self._publish_lock:
                    self._spike_buffer.push_many(self._stamp_batch(events))
            del buffer[:consumed]

    def _decode_spike_chunks(
        self, buffer: bytearray, count: int
    ) -> tuple[int, list[tuple[int, int, int]]]:
        """在 ``memoryview`` 上零拷贝解析事件块，返回 ``(已消费字节数, 事件列表)``。"""
        chunks = np.frombuffer(buffer, dtype=_SPIKE_CHUNK_DTYPE, count=count)
        valid = chunks["magic"] == RHX_SPIKE_MAGIC_NUMBER
        if not valid.all():
            count = int(np.argmax(~valid))
            chunks = chunks[:count]

        # 一次转为原生字段，避免逐条构造 NumPy 标量，释放视图后即可缩容。
        rows = chunks.tolist()
        del chunks
        events: list[tuple[int, int, int]] = []
        for _, raw_name, tick, spike_id in rows:
            if spike_id == RHX_SPIKE_ID_NONE:
                continue
            raw_name = raw_name.split(b"\x00", 1)[0]
            channel_index = self._raw_name_to_index.get(raw_name)
            if channel_index is None:
                self._spike_unknown_events += 1
                if raw_name not in self._unknown_spike_names:
                    self._unknown_spike_names.add(raw_name)
                    self._queue_warning(f"收到未知通道的 Spike 事件并已丢弃：{raw_name!r}")
                continue
            events.append((tick, channel_index, spike_id))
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
            "（若持续出现，请固定 RHX 的 Data Output 设置后重新连接）"
        )
