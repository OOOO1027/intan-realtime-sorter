"""本地 Intan .rhd 文件离线回放数据源（支持 RHD v1–v3 与因果带通滤波）。"""

from __future__ import annotations

import os
import struct
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.signal import butter, sosfilt

from ..core.ring_buffer import BoundedRingBuffer
from ..core.types import AcquisitionMetadata, ChannelConfig, SpikeEvent, WaveformBlock
from .base import BaseDataSource

_RHD_MAGIC_NUMBER = 0xC6912702
_ADC_ZERO_OFFSET = 32768
_ADC_TO_UV_SCALE = 0.195


@dataclass(slots=True)
class RHDHeader:
    """从 Intan .rhd 文件头解析出的元数据与二进制块布局。"""

    version_major: int
    version_minor: int
    sample_rate_hz: float
    samples_per_block: int
    timestamp_signed: bool
    channels: list[ChannelConfig]
    num_aux: int
    num_vdd: int
    num_adc: int
    num_dig_in: int
    num_dig_out: int
    num_temp: int
    header_bytes: int
    bytes_per_block: int
    num_data_blocks: int


def _read_qstring(fid: BinaryIO) -> str:
    length, = struct.unpack("<I", fid.read(4))
    if length == 0xFFFFFFFF or length == 0:
        return ""
    raw = fid.read(length)
    return raw.decode("utf-16-le", errors="replace")


def read_rhd_header(path: str | Path) -> RHDHeader:
    """解析 Intan .rhd 文件头（兼容 v1.x / v2.x / v3.x 规范）。"""
    file_path = Path(path)
    filesize = os.path.getsize(file_path)

    with file_path.open("rb") as fid:
        magic, = struct.unpack("<I", fid.read(4))
        if magic != _RHD_MAGIC_NUMBER:
            raise ValueError(
                f"无效的 RHD 文件头魔数：0x{magic:08X}（期望 0x{_RHD_MAGIC_NUMBER:08X}）"
            )

        major, minor = struct.unpack("<hh", fid.read(4))
        samples_per_block = 128 if major > 1 else 60
        timestamp_signed = (major > 1) or (major == 1 and minor >= 2)

        sample_rate_hz, = struct.unpack("<f", fid.read(4))
        # 跳过 freq settings (26B) + notch (2B) + impedance freq (8B)
        fid.read(36)
        # 跳过 3 段笔记 QString
        for _ in range(3):
            _read_qstring(fid)

        num_temp = 0
        if (major == 1 and minor >= 1) or major > 1:
            num_temp, = struct.unpack("<h", fid.read(2))

        if (major == 1 and minor >= 3) or major > 1:
            fid.read(2)  # eval_board_mode

        if major > 1:
            _read_qstring(fid)  # reference_channel

        num_groups, = struct.unpack("<h", fid.read(2))
        channels: list[ChannelConfig] = []
        num_aux = 0
        num_vdd = 0
        num_adc = 0
        num_dig_in = 0
        num_dig_out = 0

        for _ in range(num_groups):
            group_name = _read_qstring(fid)
            group_prefix = _read_qstring(fid)
            group_enabled, group_n_ch, _ = struct.unpack("<hhh", fid.read(6))
            if group_n_ch <= 0 or group_enabled <= 0:
                continue

            port_letter = (group_prefix or group_name or "A")[0].upper()
            for _ in range(group_n_ch):
                native_name = _read_qstring(fid)
                _read_qstring(fid)  # custom_channel_name
                native_order, _custom_order, signal_type, ch_enabled, _chip_ch, _stream = (
                    struct.unpack("<hhhhhh", fid.read(12))
                )
                _trig_mode, trig_thr, _dig_ch, _dig_pol = struct.unpack("<hhhh", fid.read(8))
                fid.read(8)  # electrode impedance magnitude & phase
                if not ch_enabled:
                    continue
                if signal_type == 0:
                    ch_idx = len(channels)
                    thr_uv = float(trig_thr) if -5000 <= trig_thr < 0 else -50.0
                    channels.append(
                        ChannelConfig(
                            channel_index=ch_idx,
                            native_name=native_name or f"{port_letter}-{native_order:03d}",
                            port=port_letter,
                            threshold_uv=thr_uv,
                        )
                    )
                elif signal_type == 1:
                    num_aux += 1
                elif signal_type == 2:
                    num_vdd += 1
                elif signal_type == 3:
                    num_adc += 1
                elif signal_type == 4:
                    num_dig_in += 1
                elif signal_type == 5:
                    num_dig_out += 1

        header_bytes = fid.tell()

    num_amp = len(channels)
    bytes_per_block = (
        samples_per_block * 4
        + samples_per_block * num_amp * 2
        + (samples_per_block // 4) * num_aux * 2
        + num_vdd * 2
        + num_adc * samples_per_block * 2
        + (samples_per_block * 2 if num_dig_in > 0 else 0)
        + (samples_per_block * 2 if num_dig_out > 0 else 0)
        + num_temp * 2
    )
    if bytes_per_block <= 0:
        raise ValueError("RHD 文件数据块字节数异常为 0")
    num_data_blocks, trailing_bytes = divmod(filesize - header_bytes, bytes_per_block)
    if trailing_bytes:
        raise ValueError("RHD 文件末尾存在不完整的数据块")

    return RHDHeader(
        version_major=major,
        version_minor=minor,
        sample_rate_hz=float(sample_rate_hz),
        samples_per_block=samples_per_block,
        timestamp_signed=timestamp_signed,
        channels=channels,
        num_aux=num_aux,
        num_vdd=num_vdd,
        num_adc=num_adc,
        num_dig_in=num_dig_in,
        num_dig_out=num_dig_out,
        num_temp=num_temp,
        header_bytes=header_bytes,
        bytes_per_block=bytes_per_block,
        num_data_blocks=num_data_blocks,
    )


def _timestamp_runs(
    timestamps: np.ndarray, previous: int | None
) -> Iterator[tuple[int, slice]]:
    """恢复 32 位计数器回绕，并把缺采样点两侧划为独立的连续片段。"""
    if previous is None:
        previous = int(timestamps[0]) - 1
    # 首个时间戳保留文件指定的符号，后续按模 2**32 的增量展开。
    steps = np.diff(timestamps.astype(np.int64), prepend=previous) & 0xFFFFFFFF
    if np.any((steps == 0) | (steps >= 2**31)):
        raise ValueError("RHD 时间戳重复或回退，无法恢复连续采样时序")
    start = 0
    timestamp = previous + int(steps[0])
    for boundary in (np.flatnonzero(steps[1:] != 1) + 1).tolist():
        yield timestamp, slice(start, boundary)
        timestamp += boundary - start - 1 + int(steps[boundary])
        start = boundary
    yield timestamp, slice(start, len(timestamps))


class RHDReplaySource(BaseDataSource):
    """基于本地 Intan .rhd 文件的实时/高速回放数据源（自动实时因果带通滤波）。"""

    restart_resets_timeline = True

    def __init__(
        self,
        rhd_path: str | Path,
        active_channels: Sequence[int] | None = None,
        bandpass_hz: tuple[float, float] = (300.0, 6000.0),
        realtime: bool = True,
        loop: bool = True,
        waveform_buffer_capacity: int = 512,
        spike_buffer_capacity: int = 16384,
    ) -> None:
        self._path = Path(rhd_path)
        self._bandpass_hz = bandpass_hz
        self._realtime = realtime
        self._loop = loop
        self._initial_active = list(active_channels) if active_channels is not None else None

        self._header: RHDHeader | None = None
        self._active_channels: list[int] = []
        self._thresholds_uv: dict[int, float] = {}
        self._sos: np.ndarray | None = None

        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(spike_buffer_capacity)

        self._connected = False
        self._running = False
        self._eof = False
        self._stream_gaps = 0
        self._last_error: str | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    @property
    def header(self) -> RHDHeader | None:
        return self._header

    @property
    def stream_gaps(self) -> int:
        return self._stream_gaps

    @property
    def pending_waveform_blocks(self) -> int:
        return self._waveform_buffer.size

    @property
    def exhausted(self) -> bool:
        """非循环回放正常结束且两类缓冲均已读空。"""
        return self._eof and self._waveform_buffer.size == 0 and self._spike_buffer.size == 0

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def connect(self) -> AcquisitionMetadata:
        if self._running:
            raise RuntimeError("请先停止正在进行的 RHD 回放")
        if not self._path.is_file():
            raise FileNotFoundError(f"找不到 RHD 文件：{self._path}")
        hdr = read_rhd_header(self._path)
        num_ch = len(hdr.channels)
        if not num_ch or hdr.num_data_blocks <= 0:
            raise ValueError("RHD 文件没有可回放的放大器数据")
        self._header = hdr
        self._thresholds_uv = {ch.channel_index: ch.threshold_uv for ch in hdr.channels}
        if self._initial_active is not None:
            self._active_channels = [ch for ch in self._initial_active if 0 <= ch < num_ch]
        else:
            self._active_channels = list(range(min(16, num_ch)))

        low_hz, high_hz = self._bandpass_hz
        nyquist = 0.5 * hdr.sample_rate_hz
        safe_high = min(float(high_hz), 0.90 * nyquist)
        safe_low = min(float(low_hz), 0.50 * safe_high)
        self._sos = butter(
            4,
            [safe_low, safe_high],
            btype="bandpass",
            fs=hdr.sample_rate_hz,
            output="sos",
        )
        self._waveform_buffer = BoundedRingBuffer(self._waveform_buffer.capacity)
        self._spike_buffer = BoundedRingBuffer(self._spike_buffer.capacity)
        self._eof = False
        self._last_error = None
        self._connected = True
        return AcquisitionMetadata(
            sample_rate_hz=hdr.sample_rate_hz,
            num_channels=num_ch,
            channels=list(hdr.channels),
            source_name=f"RHDReplay:{self._path.name}",
        )

    def disconnect(self) -> None:
        self.stop_acquisition()
        self._connected = False
        self._waveform_buffer.clear()
        self._spike_buffer.clear()
        self._eof = False

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        if not self._connected or self._header is None:
            raise RuntimeError("请先调用 connect() 加载 RHD 文件，再启动回放。")
        if self._running:
            return
        if self._worker is not None:
            self.stop_acquisition()
        self._waveform_buffer = BoundedRingBuffer(self._waveform_buffer.capacity)
        self._spike_buffer = BoundedRingBuffer(self._spike_buffer.capacity)
        self._stream_gaps = 0
        self._last_error = None
        self._eof = False
        self._stop_event.clear()
        self._running = True
        self._worker = threading.Thread(
            target=self._run_loop, name="RHDReplayThread", daemon=True
        )
        self._worker.start()

    def stop_acquisition(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
            if self._worker.is_alive():
                raise TimeoutError("RHD 回放线程未能及时停止")
        self._worker = None

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        if self._header is None:
            raise RuntimeError("请先调用 connect() 加载 RHD 文件。")
        num_ch = len(self._header.channels)
        validated = [int(ch) for ch in channel_indices]
        for ch in validated:
            if ch < 0 or ch >= num_ch:
                raise ValueError(f"通道索引 {ch} 越界，合法范围为 [0, {num_ch})")
        with self._lock:
            if self._active_channels != validated:
                self._active_channels = validated
                self._waveform_buffer.clear()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        if self._header is None:
            raise RuntimeError("请先调用 connect() 加载 RHD 文件。")
        num_ch = len(self._header.channels)
        if channel_index < 0 or channel_index >= num_ch:
            raise ValueError(f"通道索引 {channel_index} 越界")
        with self._lock:
            self._thresholds_uv[channel_index] = float(threshold_uv)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        return self._waveform_buffer.pop_all(max_blocks)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        return self._spike_buffer.pop_all(max_events)

    def get_drop_counts(self) -> tuple[int, int]:
        """返回波形块丢弃量和轻量事件覆盖量。"""
        blocks = self._waveform_buffer.dropped_count
        return blocks, self._spike_buffer.dropped_count

    def get_dropped_count(self) -> int:
        return sum(self.get_drop_counts())

    def iter_filtered_blocks(self, max_blocks: int | None = None) -> Iterator[WaveformBlock]:
        """同步读取至多 max_blocks 个文件块。单个块遇到时间缺口时拆分为多个连续片段。"""
        if not self._connected:
            self.connect()
        assert self._header is not None
        hdr = self._header
        for timestamp, filtered in self._iter_segments(hdr, max_blocks):
            with self._lock:
                channels = np.asarray(self._active_channels, dtype=np.int32)
            if channels.size:
                yield WaveformBlock(
                    timestamp_start=timestamp,
                    sample_rate_hz=hdr.sample_rate_hz,
                    channel_indices=channels,
                    samples_uv=np.ascontiguousarray(filtered[channels]),
                )

    def _iter_segments(
        self, hdr: RHDHeader, max_blocks: int | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        """同步和后台回放共用解码逻辑，每次遍历有独立的滤波状态。"""
        assert self._sos is not None
        sos = self._sos
        num_amp = len(hdr.channels)
        spb = hdr.samples_per_block
        ts_dtype = "<i4" if hdr.timestamp_signed else "<u4"
        previous: int | None = None
        zi = np.zeros((len(sos), num_amp, 2), dtype=np.float64)
        limit = hdr.num_data_blocks if max_blocks is None else min(max_blocks, hdr.num_data_blocks)
        with self._path.open("rb") as fid:
            fid.seek(hdr.header_bytes)
            for _ in range(limit):
                data = fid.read(hdr.bytes_per_block)
                if len(data) != hdr.bytes_per_block:
                    raise ValueError("RHD 回放期间文件被截断")
                timestamps = np.frombuffer(data, dtype=ts_dtype, count=spb)
                counts = np.frombuffer(data, dtype="<u2", count=num_amp * spb, offset=spb * 4)
                raw_uv = (
                    counts.reshape(num_amp, spb).astype(np.float64) - _ADC_ZERO_OFFSET
                ) * _ADC_TO_UV_SCALE
                for timestamp, span in _timestamp_runs(timestamps, previous):
                    if previous is not None and timestamp != previous + 1:
                        zi.fill(0.0)
                    filtered, zi = sosfilt(sos, raw_uv[:, span], axis=1, zi=zi)
                    previous = timestamp + filtered.shape[1] - 1
                    yield timestamp, filtered.astype(np.float32)

    def _run_loop(self) -> None:
        assert self._header is not None
        try:
            self._stream(self._header)
        except Exception as exc:
            self._last_error = f"RHD 回放失败：{exc}"
        finally:
            self._running = False
            self._eof = (
                not self._loop and not self._stop_event.is_set() and self._last_error is None
            )

    def _stream(self, hdr: RHDHeader) -> None:
        loop_offset = 0
        stream_start_t = time.perf_counter()
        first_timestamp: int | None = None
        while not self._stop_event.is_set():
            previous_end: int | None = None
            prev_last: np.ndarray | None = None
            for timestamp, filtered in self._iter_segments(hdr):
                if self._stop_event.is_set():
                    return
                if first_timestamp is None:
                    first_timestamp = timestamp
                ts_start = timestamp + loop_offset
                if self._realtime:
                    # 按采样时钟调度，保留空档。长空档期间允许立即停止。
                    elapsed = (ts_start - first_timestamp) / hdr.sample_rate_hz
                    now = time.perf_counter()
                    delay = stream_start_t + elapsed - now
                    if delay > 0 and self._stop_event.wait(delay):
                        return
                    if delay < -0.5:
                        stream_start_t = now - elapsed
                if previous_end is not None and ts_start != previous_end:
                    self._stream_gaps += 1
                    prev_last = None
                self._emit_segment(hdr, ts_start, filtered, prev_last)
                previous_end = ts_start + filtered.shape[1]
                prev_last = filtered[:, -1].copy()
                if not self._realtime:
                    time.sleep(0.0002)
            if not self._loop:
                return
            assert previous_end is not None and first_timestamp is not None
            # previous_end 已含上一轮偏移量；只扣除一次文件的首时间戳。
            loop_offset = previous_end - first_timestamp

    def _emit_segment(
        self, hdr: RHDHeader, ts_start: int, filtered: np.ndarray, prev_last: np.ndarray | None
    ) -> None:
        with self._lock:
            thresholds = np.asarray(
                [self._thresholds_uv[ch] for ch in range(len(hdr.channels))], dtype=np.float32
            )

        # 仅对连续片段的边界判定首采样点过阈，绝不跨缺口拼接。
        if prev_last is not None:
            boundary = (filtered[:, 0] <= thresholds) & (prev_last > thresholds)
            for ch_idx in np.flatnonzero(boundary).tolist():
                self._spike_buffer.push(SpikeEvent(timestamp=ts_start, channel_index=ch_idx))
        crossings = (filtered[:, 1:] <= thresholds[:, None]) & (
            filtered[:, :-1] > thresholds[:, None]
        )
        sample_hits, ch_hits = np.nonzero(crossings.T)
        for s_idx, ch_idx in zip(sample_hits.tolist(), ch_hits.tolist()):
            self._spike_buffer.push(
                SpikeEvent(timestamp=ts_start + s_idx + 1, channel_index=ch_idx)
            )

        # 通道切换与入队共用同一把锁，避免切换确认后旧布局再次入队。
        with self._lock:
            if self._active_channels:
                channels = np.asarray(self._active_channels, dtype=np.int32)
                self._waveform_buffer.push(
                    WaveformBlock(
                        timestamp_start=ts_start,
                        sample_rate_hz=hdr.sample_rate_hz,
                        channel_indices=channels,
                        samples_uv=np.ascontiguousarray(filtered[channels]),
                    )
                )
