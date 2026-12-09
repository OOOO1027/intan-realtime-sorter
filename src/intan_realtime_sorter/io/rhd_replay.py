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
from scipy.signal import butter, sosfilt, sosfilt_zi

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
    num_data_blocks = max(0, (filesize - header_bytes) // bytes_per_block)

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


class RHDReplaySource(BaseDataSource):
    """基于本地 Intan .rhd 文件的实时/高速回放数据源（自动实时因果带通滤波）。"""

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
        self._zi: np.ndarray | None = None

        self._waveform_buffer: BoundedRingBuffer[WaveformBlock] = BoundedRingBuffer(
            waveform_buffer_capacity
        )
        self._spike_buffer: BoundedRingBuffer[SpikeEvent] = BoundedRingBuffer(spike_buffer_capacity)

        self._connected = False
        self._running = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    @property
    def header(self) -> RHDHeader | None:
        return self._header

    def connect(self) -> AcquisitionMetadata:
        if not self._path.is_file():
            raise FileNotFoundError(f"找不到 RHD 文件：{self._path}")
        hdr = read_rhd_header(self._path)
        self._header = hdr
        num_ch = len(hdr.channels)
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
        self._reset_filter_state()

        self._connected = True
        return AcquisitionMetadata(
            sample_rate_hz=hdr.sample_rate_hz,
            num_channels=num_ch,
            channels=list(hdr.channels),
            source_name=f"RHDReplay:{self._path.name}",
        )

    def _reset_filter_state(self) -> None:
        if self._header is None or self._sos is None:
            return
        num_ch = len(self._header.channels)
        base_zi = sosfilt_zi(self._sos) * 0.0
        # 形状: (n_sections, num_ch, 2)，兼容 sosfilt(..., axis=1, zi=zi)
        self._zi = np.repeat(base_zi[:, np.newaxis, :], max(1, num_ch), axis=1).astype(np.float64)

    def disconnect(self) -> None:
        self.stop_acquisition()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def start_acquisition(self) -> None:
        if not self._connected or self._header is None:
            raise RuntimeError("请先调用 connect() 加载 RHD 文件，再启动回放。")
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._worker = threading.Thread(
            target=self._run_loop, name="RHDReplayThread", daemon=True
        )
        self._worker.start()

    def stop_acquisition(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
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
            self._active_channels = validated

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

    def get_dropped_count(self) -> int:
        return self._waveform_buffer.dropped_count + self._spike_buffer.dropped_count

    def iter_filtered_blocks(self, max_blocks: int | None = None) -> Iterator[WaveformBlock]:
        """按顺序同步读取并返回带通滤波后的全部活跃通道 WaveformBlock（用于离线基准测试）。"""
        if not self._connected:
            self.connect()
        assert self._header is not None
        self._reset_filter_state()
        hdr = self._header
        num_amp = len(hdr.channels)
        spb = hdr.samples_per_block
        amp_bytes = spb * num_amp * 2
        ts_bytes = spb * 4
        tail_bytes = hdr.bytes_per_block - ts_bytes - amp_bytes

        limit = hdr.num_data_blocks if max_blocks is None else min(max_blocks, hdr.num_data_blocks)
        with self._path.open("rb") as fid:
            fid.seek(hdr.header_bytes)
            for _ in range(limit):
                ts_raw = fid.read(ts_bytes)
                amp_raw = fid.read(amp_bytes)
                if len(ts_raw) < ts_bytes or len(amp_raw) < amp_bytes:
                    break
                if tail_bytes > 0:
                    fid.seek(tail_bytes, os.SEEK_CUR)
                ts_dtype = "<i4" if hdr.timestamp_signed else "<u4"
                ts_start = int(np.frombuffer(ts_raw, dtype=ts_dtype)[0])
                filtered = self._filter_amplifier_block(amp_raw, num_amp, spb)
                with self._lock:
                    active = list(self._active_channels)
                if active:
                    ch_arr = np.asarray(active, dtype=np.int32)
                    yield WaveformBlock(
                        timestamp_start=ts_start,
                        sample_rate_hz=hdr.sample_rate_hz,
                        channel_indices=ch_arr,
                        samples_uv=np.ascontiguousarray(filtered[ch_arr], dtype=np.float32),
                    )

    def _filter_amplifier_block(self, amp_raw: bytes, num_amp: int, spb: int) -> np.ndarray:
        assert self._sos is not None and self._zi is not None
        counts = np.frombuffer(amp_raw, dtype="<u2").reshape(num_amp, spb)
        raw_uv = (counts.astype(np.float64) - _ADC_ZERO_OFFSET) * _ADC_TO_UV_SCALE
        filtered, self._zi = sosfilt(self._sos, raw_uv, axis=1, zi=self._zi)
        return filtered.astype(np.float32)

    def _run_loop(self) -> None:
        assert self._header is not None
        hdr = self._header
        num_amp = len(hdr.channels)
        spb = hdr.samples_per_block
        ts_bytes = spb * 4
        amp_bytes = spb * num_amp * 2
        tail_bytes = hdr.bytes_per_block - ts_bytes - amp_bytes

        loop_offset = 0
        stream_start_t = time.perf_counter()
        emitted_samples = 0
        with self._path.open("rb") as fid:
            while not self._stop_event.is_set():
                fid.seek(hdr.header_bytes)
                self._reset_filter_state()
                prev_last: np.ndarray | None = None
                last_ts_end = 0
                for blk_idx in range(hdr.num_data_blocks):
                    if self._stop_event.is_set():
                        return
                    ts_raw = fid.read(ts_bytes)
                    amp_raw = fid.read(amp_bytes)
                    if len(ts_raw) < ts_bytes or len(amp_raw) < amp_bytes:
                        break
                    if tail_bytes > 0:
                        fid.seek(tail_bytes, os.SEEK_CUR)

                    ts_arr = np.frombuffer(ts_raw, dtype="<i4" if hdr.timestamp_signed else "<u4")
                    ts_start = int(ts_arr[0]) + loop_offset
                    if blk_idx == hdr.num_data_blocks - 1:
                        last_ts_end = int(ts_arr[-1]) + 1

                    filtered = self._filter_amplifier_block(amp_raw, num_amp, spb)
                    with self._lock:
                        active = list(self._active_channels)
                        thresholds = np.asarray(
                            [self._thresholds_uv.get(ch, -50.0) for ch in range(num_amp)],
                            dtype=np.float32,
                        )

                    # 全通道轻量过阈值检测（补齐跨块边界 index 0，驱动全局热图发放率）
                    if prev_last is not None:
                        boundary_cross = (filtered[:, 0] <= thresholds) & (prev_last > thresholds)
                        for ch_idx in np.nonzero(boundary_cross)[0].tolist():
                            self._spike_buffer.push(
                                SpikeEvent(timestamp=ts_start, channel_index=ch_idx)
                            )

                    crossings = (filtered[:, 1:] <= thresholds[:, None]) & (
                        filtered[:, :-1] > thresholds[:, None]
                    )
                    ch_hits, sample_hits = np.nonzero(crossings)
                    for ch_idx, s_idx in zip(ch_hits.tolist(), sample_hits.tolist()):
                        self._spike_buffer.push(
                            SpikeEvent(timestamp=ts_start + s_idx + 1, channel_index=ch_idx)
                        )
                    prev_last = filtered[:, -1].copy()

                    if active:
                        ch_arr = np.asarray(active, dtype=np.int32)
                        self._waveform_buffer.push(
                            WaveformBlock(
                                timestamp_start=ts_start,
                                sample_rate_hz=hdr.sample_rate_hz,
                                channel_indices=ch_arr,
                                samples_uv=np.ascontiguousarray(filtered[ch_arr], dtype=np.float32),
                            )
                        )

                    emitted_samples += spb
                    if self._realtime:
                        target_t = stream_start_t + (emitted_samples / hdr.sample_rate_hz)
                        now = time.perf_counter()
                        sleep_s = target_t - now
                        if sleep_s > 0.001:
                            time.sleep(sleep_s)
                        elif sleep_s < -0.5:
                            # 防止休眠或长时间挂起恢复后瞬间突发追赶
                            stream_start_t = now - (emitted_samples / hdr.sample_rate_hz)
                    else:
                        time.sleep(0.0002)

                if not self._loop:
                    return
                loop_offset += max(spb * hdr.num_data_blocks, last_ts_end)
