"""Read-only, demand-paced Intan RHD playback."""

from __future__ import annotations

import hashlib
import struct
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from intan_realtime_sorter.core.types import (
    AcquisitionMetadata,
    ChannelConfig,
    SpikeEvent,
    WaveformBlock,
)
from intan_realtime_sorter.io.base import BaseDataSource


class _ClockedSource(BaseDataSource):
    def __init__(self, speed: float) -> None:
        self._lock = threading.RLock()
        self._connected = self._running = self._paused = False
        self._pos = 0
        self._next = 0.0
        self._active = np.empty(0, np.int32)
        self._zi = None
        self._impedances = {}
        self.set_speed(speed)

    def is_connected(self) -> bool:
        """Return whether metadata has been loaded."""
        return self._connected

    def disconnect(self) -> None:
        """Release source arrays."""
        with self._lock:
            self.stop_acquisition()
            self._connected = False
            self._amp = self._time = None
            self._zi = None

    def start_acquisition(self) -> None:
        """Start the sample clock."""
        if not self._connected:
            raise RuntimeError("Source is disconnected")
        self._running = True
        self.resume()

    def stop_acquisition(self) -> None:
        """Stop the sample clock."""
        with self._lock:
            self._running = False

    def pause(self) -> None:
        """Freeze at the next block."""
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        """Resume without replaying paused wall time."""
        with self._lock:
            self._paused = False
            self._next = time.monotonic()

    def set_speed(self, speed: float) -> None:
        """Set playback multiplier, with zero for unthrottled polling."""
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid playback speed")
        with self._lock:
            self.speed = float(speed)
            self._next = time.monotonic()

    def set_active_waveform_channels(self, channel_indices: Sequence[int]) -> None:
        """Select waveform rows in requested order."""
        ids = np.asarray(channel_indices, dtype=np.int32)
        if len(set(ids)) != len(ids) or np.any((ids < 0) | (ids >= self._meta.num_channels)):
            raise ValueError("Invalid channel selection")
        with self._lock:
            if not np.array_equal(ids, self._active):
                self._zi = None
                self._active = ids.copy()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """Store the local detection threshold."""
        self._meta.channels[channel_index].threshold_uv = float(threshold_uv)

    def get_channel_impedances(self) -> dict[int, tuple[float, float]]:
        """Return magnitude in ohms and phase in degrees."""
        return dict(self._impedances)

    def poll_spike_events(self, max_events: int = 4096) -> list[SpikeEvent]:
        """RHD waveform files have no independent event stream."""
        return []

    def get_dropped_count(self) -> int:
        """Pull-driven waveforms never overwrite queued blocks."""
        return 0

    def rx_stats(self) -> dict:
        """Return playback state."""
        return {
            "running": self._running,
            "paused": self._paused,
            "speed": self.speed,
            "samples": self._pos,
            "dropped": self.get_dropped_count(),
        }

    def get_source_info(self) -> dict:
        """Return non-identifying stream metadata."""
        return dict(
            speed=self.speed,
            source=self._meta.source_name,
            num_channels=self._meta.num_channels,
            sample_rate_hz=self._fs,
            block_size=self._size,
        )

    def playback_seconds(self) -> float:
        """Return the position in seconds."""
        return self._pos / self._fs

    def _filter(self, x: np.ndarray) -> np.ndarray:
        if self._sos is not None and len(x):
            if self._zi is None:
                self._zi = signal.sosfilt_zi(self._sos)[:, None, :] * x[None, :, :1]
            x, self._zi = signal.sosfilt(self._sos, x, zi=self._zi)
        return x.astype(np.float32, copy=False)

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        """Generate only due blocks, never sleep in the poller."""
        blocks = []
        with self._lock:
            now = time.monotonic()
            while self._running and not self._paused and len(blocks) < max_blocks:
                if self.speed and now < self._next:
                    break
                block = self._read_block()
                if block is None:
                    break
                blocks.append(block)
                if self.speed:
                    self._next += block.samples_uv.shape[1] / (self.speed * self._fs)
        return blocks


def _header(path: Path) -> tuple[float, list[str], dict, int, np.dtype, dict]:
    with path.open("rb") as f:

        def read(fmt: str) -> tuple:
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string() -> str:
            (n,) = read("I")
            if n == 0xFFFFFFFF:
                return ""
            if n > 1048576 or n % 2:
                raise ValueError("Invalid RHD string")
            return f.read(n).decode("utf-16le")

        magic, major, minor, fs = read("Ihhf")
        if magic != 0xC6912702 or major < 1 or not np.isfinite(fs) or fs <= 0:
            raise ValueError("Invalid RHD header")
        dsp, cutoff, low, high, want_dsp, want_low, want_high, notch, _, _ = read("h6fh2f")
        settings = {
            "file_version": f"{major}.{minor}", "dsp_enabled": bool(dsp),
            "dsp_cutoff_hz": cutoff, "lower_hz": low, "upper_hz": high,
            "desired_dsp_cutoff_hz": want_dsp, "desired_lower_hz": want_low,
            "desired_upper_hz": want_high, "notch_hz": {0: 0, 1: 50, 2: 60}.get(notch),
        }
        for key, value in settings.items():
            if isinstance(value, float) and not np.isfinite(value):
                settings[key] = None
        for _ in range(3):
            string()
        temp = read("h")[0] if (major, minor) >= (1, 1) else 0
        if (major, minor) >= (1, 3):
            read("h")
        if major >= 2:
            string()
        n = 128 if major >= 2 else 60
        names = []
        impedances = {}
        counts = [0] * 6
        for _ in range(read("h")[0]):
            string()
            string()
            enabled, count, _ = read("3h")
            for _ in range(count if enabled else 0):
                native = string()
                string()
                _, _, kind, on, _, _, mag, phase = read("6h8xff")
                if on:
                    counts[kind] += 1
                    if kind == 0:
                        impedances[len(names)] = (mag, phase)
                        names.append(native)
        if not names:
            raise ValueError("No enabled amplifiers")
        c, aux, supply, adc, din, dout = counts
        extra = aux * (n // 4) + supply + temp + n * (adc + bool(din) + bool(dout))
        dtype = np.dtype(
            [
                ("ts", "<i4" if (major, minor) >= (1, 2) else "<u4", n),
                ("amp", "<u2", (c, n)),
                ("extra", "<u2", (extra,)),
            ]
        )
        return fs, names, impedances, f.tell(), dtype, settings


def _identify(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _map_samples(path: Path, dtype: str) -> np.ndarray:
    if path.stat().st_size == 0:
        return np.empty(0, dtype=dtype)
    return np.memmap(path, mode="r", dtype=dtype)


@dataclass(slots=True)
class _ReplayBlock(WaveformBlock):
    """Retain ADC clipping positions that disappear in the replay bandpass."""

    raw_samples_uv: np.ndarray
    filter_reset_samples: int = 0
    rail_uv: tuple[float, float] = (-32768 * 0.195, 32767 * 0.195)


class RHDReplaySource(_ClockedSource):
    """Stream traditional or directory recordings through read-only memory maps."""

    fit_on_peak_count = True
    finish_read_on_stop = True

    def __init__(
        self, path: str | Path, speed: float = 1.0, loop: bool = False, bandpass: bool = True
    ) -> None:
        super().__init__(speed)
        self.path = Path(path)
        self.loop = loop
        self.ended = False
        self.replay_pass = 1
        self._received_clock_id = 0
        self._expected: int | None = None
        self.bandpass = bandpass

    def connect(self) -> AcquisitionMetadata:
        """Parse the header and open sample arrays without loading the recording."""
        header = self.path / "info.rhd" if self.path.is_dir() else self.path
        if not header.stat().st_size:
            raise ValueError("空 RHD 文件，缺少文件头")
        self._fs, names, self._impedances, offset, dtype, self._settings = _header(header)
        inputs = [header]
        self._size = dtype["ts"].shape[0]
        c = len(names)
        folder = header.parent
        self._traditional = header.stat().st_size > offset or not (
            (folder / "amplifier.dat").is_file() or any(folder.glob("amp-*.dat"))
        )
        if self._traditional:
            n_blocks = (header.stat().st_size - offset) // dtype.itemsize
            blocks = (
                np.memmap(header, mode="r", dtype=dtype, offset=offset, shape=(n_blocks,))
                if n_blocks
                else np.empty(0, dtype=dtype)
            )
            self._amp = blocks["amp"]
            self._time = blocks["ts"]
            self._length = len(blocks) * self._size
        else:
            if (folder / "amplifier.dat").is_file():
                inputs.append(folder / "amplifier.dat")
                self._amp = _map_samples(folder / "amplifier.dat", "<i2").reshape(-1, c).T
                self._length = self._amp.shape[1]
            else:
                if any("/" in name or "\\" in name for name in names):
                    raise ValueError("Invalid native name")
                inputs.extend(folder / f"amp-{name}.dat" for name in names)
                self._amp = [_map_samples(folder / f"amp-{name}.dat", "<i2") for name in names]
                self._length = len(self._amp[0])
                if any(len(row) != self._length for row in self._amp):
                    raise ValueError("Inconsistent amplifier lengths")
            clock = folder / "time.dat"
            if clock.exists():
                inputs.append(clock)
            self._time = _map_samples(clock, "<i4") if clock.exists() else None
            if self._time is not None and len(self._time) != self._length:
                raise ValueError("Inconsistent clock length")
        self._files = [_identify(path) for path in inputs]
        # 单向线性相位带通。匹配离线通带的幅频曲线，避免大负峰后相移产生第二个谷。
        self._delay = round(0.005 * self._fs) if self.bandpass else 0
        if self.bandpass:
            band = signal.butter(4, [300, 3000], fs=self._fs, btype="bandpass", output="sos")
            f, h = signal.sosfreqz(band, worN=np.linspace(0, self._fs / 2, 4097), fs=self._fs)
            size = 2 * self._delay + 1
            kernel = signal.firwin2(size, f, abs(h) ** 2, fs=self._fs, window="hann")
            window = np.hanning(size)
            self._kernel = kernel - kernel.sum() * window / window.sum()
        self._meta = AcquisitionMetadata(
            self._fs,
            c,
            [ChannelConfig(i, name, name[0]) for i, name in enumerate(names)],
            "RHD replay",
        )
        self.analyze_all = c <= 64
        self._active = np.arange(c, dtype=np.int32)
        self._connected = True
        self.seek_seconds(0)
        return self._meta

    def seek_seconds(self, seconds: float) -> None:
        """Seek within the file and reset causal filter state."""
        with self._lock:
            self._pos = max(0, min(round(seconds * self._fs), self._length))
            self.replay_pass = 1
            self._received_clock_id = 0
            self.ended = False
            self._expected = None
            self._zi = None
            self._next = time.monotonic()

    @property
    def at_pass_end(self) -> bool:
        """Do not read ahead into a different pass of the same file."""
        return self._pos == self._length

    def set_loop(self, enabled: bool) -> None:
        """Apply the development checkbox at the next file boundary."""
        with self._lock:
            self.loop = enabled

    def rx_stats(self) -> dict:
        """Expose the file position and pass independently of the sample clock."""
        with self._lock:
            return dict(
                super().rx_stats(),
                received_sample=self._expected,
                received_clock_id=self._received_clock_id,
                replay_pass=self.replay_pass,
                duration_s=self._length / self._fs,
                ended=self.ended,
            )

    def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
        """Keep every poll within one pass, including at unthrottled speed."""
        with self._lock:
            if self._running and not self._paused and self._pos == self._length:
                if self._length and self.loop:
                    if self.speed and time.monotonic() < self._next:
                        return []
                    self._pos = 0
                    self._zi = self._expected = None
                    self.replay_pass += 1
                    self._received_clock_id += 1
            blocks = super().poll_waveform_blocks(max_blocks)
            if self._pos == self._length and (not self._length or not self.loop):
                self._running = False
                self.ended = True
            return blocks

    def progress(self) -> float:
        """Return fraction of the present pass consumed."""
        return self._pos / self._length if self._length else 0.0

    def get_source_info(self) -> dict:
        """Include duration and filter configuration."""
        return dict(
            super().get_source_info(),
            duration_s=self._length / self._fs,
            loop=self.loop,
            kind="replay",
            rail_uv=(-32768 * 0.195, 32767 * 0.195),
            files=self._files,
            rhx_settings=self._settings,
            detection={
                "provider": "local", "band_hz": [300, 3000] if self.bandpass else None,
                "filter": "linear_phase_fir" if self.bandpass else None,
                "design_butterworth_order": 4 if self.bandpass else None,
                "taps": len(self._kernel) if self.bandpass else 0,
                "delay_samples": self._delay,
            },
            bandpass=self.bandpass,
            bandpass_delay_samples=self._delay,
            total_samples=self._length,
        )

    def _packet(self, i: int) -> tuple[int, np.ndarray]:
        block, col = divmod(i, self._size)
        end = min(self._length, i + self._size - col)
        if self._traditional:
            ticks = self._time[block, col:]
        else:
            ticks = np.arange(i, end) if self._time is None else self._time[i:end]
        gaps = np.flatnonzero(np.diff(ticks.astype(np.int64)) != 1)
        if gaps.size:
            end = i + int(gaps[0]) + 1
        start = int(ticks[0])
        ids = self._active
        if self._traditional:
            x = self._amp[block, ids, col : col + end - i].astype(np.float32) - 32768
        elif isinstance(self._amp, list):
            x = np.asarray([self._amp[ch][i:end] for ch in ids], np.float32).reshape(
                len(ids), end - i
            )
        else:
            x = self._amp[ids, i:end].astype(np.float32)
        return start, x * 0.195

    def _read_block(self) -> WaveformBlock | None:
        if self._pos == self._length:
            return None
        start, uv = self._packet(self._pos)
        n = uv.shape[1]
        end = self._pos + n
        raw = uv
        reset = 0
        if self._delay and len(uv):
            # 等够固定延迟的输入才交回原时间戳。缺口、换道、文件首尾只用本段边值。
            if self._zi is None or self._expected != start:
                reset = self._delay
                self._zi = np.repeat(uv[:, :1], self._delay, axis=1)
            parts = [self._zi, uv]
            cursor = end
            while cursor < min(end + self._delay, self._length):
                tick, tail = self._packet(cursor)
                if tick != start + cursor - self._pos:
                    break
                tail = tail[:, : end + self._delay - cursor]
                parts.append(tail)
                cursor += tail.shape[1]
            if cursor < end + self._delay:
                parts.append(np.repeat(parts[-1][:, -1:], end + self._delay - cursor, axis=1))
            x = np.hstack(parts)
            self._zi = x[:, n : n + self._delay].copy()
            uv = signal.fftconvolve(x, self._kernel[None, :], mode="valid", axes=1)
        if self._expected is not None and start < self._expected:
            self._received_clock_id += 1
        self._expected = start + n
        self._pos = end
        return _ReplayBlock(
            start,
            self._fs,
            self._active.copy(),
            uv.astype(np.float32, copy=False),
            raw, reset,
        )
