"""Sample-clock epochs. Only the active epoch owns mutable measurement buffers."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.signal import find_peaks

from ..sorting.online_sorter import estimate_noise_std_uv
from .types import ChannelConfig, SpikeEvent, SpikeSnippet, WaveformBlock

Span = tuple[int, int]


class Event(NamedTuple):
    source: str
    timestamp_sample: int
    channel_index: int
    unit_or_spike_id: int
    template_channel_index: int | None


class PendingEvent(NamedTuple):
    clock_id: int | None
    timestamp_sample: int
    channel_index: int
    spike_id: int
    reason: str


class Skip(NamedTuple):
    batch_id: int
    start_sample: int
    end_sample: int
    discarded_peaks: int
    reason: str


class UnitSummary(NamedTuple):
    channel_index: int
    unit_id: int
    n_spikes: int
    threshold_uv: float
    noise_sigma_uv: float | None
    ptp_uv: float
    ptp_snr: float | None
    pos_neg_symmetry_ratio: float | None
    grade_code: str
    grade_reason: str


@dataclass(frozen=True)
class EpochSnapshot:
    """All rows for one sample cut, detached from the live model and voltages."""

    epoch_id: int
    algorithm: str
    reason: str
    clock_id: int
    replay_pass: int
    start_sample: int
    end_sample: int
    spans: tuple[Span, ...]
    coverage: tuple[tuple[int, tuple[Span, ...]], ...]
    events: tuple[Event, ...]
    units: tuple[UnitSummary, ...]
    skips: tuple[Skip, ...]
    skipped_batches: int
    input_peaks: int
    losses: tuple[tuple[str, int], ...]
    sealed: bool

    @property
    def effective_samples(self) -> int:
        """Return processed samples, excluding both source gaps and skipped batches."""
        return sum(b - a for a, b in self.spans)

    @property
    def skipped_samples(self) -> int:
        """Return the number of unanalysed input samples, without filling gaps."""
        return sum(row.end_sample - row.start_sample for row in self.skips)

    @property
    def discarded_peaks(self) -> int:
        """Return known detections in failed batches, never estimates."""
        return sum(row.discarded_peaks for row in self.skips)


@dataclass(frozen=True)
class SessionSnapshot:
    """An immutable export cut shared by the confirmation dialog and writer."""

    session_id: int
    fs: float
    channel_names: tuple[str, ...]
    epochs: tuple[EpochSnapshot, ...]
    pending: tuple[PendingEvent, ...]


def _extend(spans: list[Span], start: int, end: int) -> None:
    if spans and spans[-1][1] == start:
        spans[-1] = (spans[-1][0], end)
    else:
        spans.append((start, end))


def _symmetry(x: np.ndarray, fs: float, threshold: float) -> float | None:
    neg = find_peaks(-x, height=threshold, distance=max(1, fs * 0.001))[0]
    pos = find_peaks(x, height=threshold, distance=max(1, fs * 0.001))[0]
    if not len(neg):
        return None
    left = np.searchsorted(neg, pos - round(0.0015 * fs))
    right = np.searchsorted(neg, pos + round(0.0003 * fs), "right")
    return float(np.sum(left == right) / len(neg))


@dataclass
class _Epoch:
    algorithm: str
    reason: str
    clock_id: int = 0
    replay_pass: int = 1
    start: int | None = None
    end: int = 0
    spans: list[Span] = field(default_factory=list)
    coverage: dict[int, list[Span]] = field(default_factory=lambda: defaultdict(list))
    events: list[Event] = field(default_factory=list)
    skips: list[Skip] = field(default_factory=list)
    skipped_batches: int = 0
    sums: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    traces: deque[WaveformBlock] = field(default_factory=deque)
    input_peaks: int = 0
    losses: Counter = field(default_factory=Counter)


class SessionStatisticsEngine:
    """Append data under the state lock and seal complete epochs exactly once."""

    def __init__(
        self, sample_rate: float, channels: Sequence[ChannelConfig], session_id: int, algorithm: str
    ) -> None:
        self.fs = float(sample_rate)
        self.names = tuple(c.native_name for c in channels)
        self.session_id = session_id
        self.current = _Epoch(algorithm, "start")
        self._sealed: list[EpochSnapshot] = []
        self._pending: list[PendingEvent] = []
        self._waiting: list[PendingEvent] = []
        self._loss_totals: Counter = Counter()

    @property
    def pending_count(self) -> int:
        """Count unresolved arrivals, excluding packets still awaiting their waveform."""
        return len(self._pending)

    def record_losses(self, stats: dict) -> None:
        """Keep ingress diagnostics separate by stream and unit."""
        for key in (
            "waveform_raw_dropped_bytes",
            "spike_raw_dropped_bytes",
            "waveform_resync_bytes",
            "spike_resync_bytes",
            "waveform_dropped_blocks",
            "pending_dropped_blocks",
            "spike_dropped_events",
            "timestamp_gap_samples",
            "layout_gap_samples",
        ):
            if key in stats:
                n = int(stats[key])
                self.current.losses[key] += n - self._loss_totals[key]
                self._loss_totals[key] = n

    def record_skipped_batch(
        self, blocks: Sequence[WaveformBlock], reason: str, count: int
    ) -> None:
        """Count one failed dispatch even when it contains gaps or layout changes."""
        self.current.skipped_batches += 1
        for i, block in enumerate(blocks):
            self.record_block(block, reason, count if i == 0 else 0)

    def record_block(self, block: WaveformBlock, skip: str = "", discarded: int = 0) -> None:
        """Track half-open input and per-channel analysis intervals independently."""
        e = self.current
        start = int(block.timestamp_start)
        end = start + block.samples_uv.shape[1]
        if e.start is None:
            e.start = start
        elif start < e.end:
            raise ValueError("时间回退应先切换时钟段")
        e.end = end
        if skip:
            e.input_peaks += discarded
            e.skips.append(Skip(e.skipped_batches, start, end, discarded, skip))
            for ch in block.channel_indices.tolist():
                e.coverage.setdefault(ch, [])
            return
        # 跳过的尾批不改变上次测量；只有下一段有效电压到达时才结束前一段连续波形。
        if e.spans and start != e.spans[-1][1]:
            e.traces.clear()
        _extend(e.spans, start, end)
        for ch in block.channel_indices.tolist():
            _extend(e.coverage[ch], start, end)
        e.traces.append(block)
        while len(e.traces) > 1 and e.traces[1].timestamp_start <= end - 2 * self.fs:
            e.traces.popleft()

    def record_snippets(
        self, snippets: Sequence[SpikeSnippet], template_channels: Sequence[int | None] | None
    ) -> None:
        """Save source electrodes, template electrodes and waveform sums before reset."""
        e = self.current
        e.input_peaks += len(snippets)
        for i, s in enumerate(snippets):
            ch, uid = int(s.channel_index), int(s.unit_id)
            template = None if template_channels is None else template_channels[i]
            e.events.append(Event("local", int(s.timestamp), ch, uid, template))
            if uid > 0:
                if (ch, uid) not in e.sums:
                    e.sums[ch, uid] = np.zeros_like(s.waveform_uv, dtype=float)
                e.sums[ch, uid] += s.waveform_uv
                e.counts[ch, uid] += 1

    def record_events(self, events: Sequence[tuple[int | None, SpikeEvent]]) -> list[SpikeEvent]:
        """Wait for delayed voltage coverage. Never reopen a sealed epoch."""
        self._waiting.extend(
            PendingEvent(clock, s.timestamp, s.channel_index, s.spike_id, "等待波形")
            for clock, s in events
        )
        accepted = []
        if not self._waiting:
            return accepted
        e = self.current
        waiting, self._waiting = self._waiting, []
        for row in waiting:
            clock, ts, ch, uid, _ = row
            if clock is None:
                self._pending.append(row._replace(reason="时钟归属不明"))
            elif clock < e.clock_id or (
                clock == e.clock_id and e.start is not None and ts < e.start
            ):
                self._pending.append(row._replace(reason="已封存或早于本段"))
            elif clock > e.clock_id or e.start is None or ts >= e.end:
                self._waiting.append(row)
            else:
                e.events.append(Event("rhx", ts, ch, uid, None))
                accepted.append(SpikeEvent(ts, ch, uid))
        return accepted

    def _units(self, thresholds: dict[int, float]) -> tuple[UnitSummary, ...]:
        e = self.current
        if not e.sums:
            return ()
        # 沿用分支的末两秒连续波形测量。没有依据时只记待评，不推断单元合格。
        chunks = defaultdict(list)
        for block in reversed(e.traces):
            ids = block.channel_indices.tolist()
            if chunks and ids != list(chunks):
                break
            for ch, row in zip(ids, block.samples_uv):
                chunks[ch].append(row)
        rows = []
        measurements = {}
        for (ch, uid), total in sorted(e.sums.items()):
            threshold = thresholds.get(ch, -50.0)
            if ch not in measurements:
                sigma = sym = None
                if ch in chunks:
                    x = np.concatenate(chunks[ch][::-1])[-round(2 * self.fs) :]
                    sigma = float(estimate_noise_std_uv(x))
                    sym = _symmetry(x, self.fs, abs(threshold))
                measurements[ch] = sigma, sym
            sigma, sym = measurements[ch]
            n = e.counts[ch, uid]
            ptp = float(np.ptp(total / n))
            snr = ptp / (2 * sigma) if sigma and sigma > 0 else None
            if sym is not None and sym > 0.5:
                grade, reason = "NOISE", "正负对称比 > 0.5"
            elif snr is None or sym is None:
                grade, reason = "PENDING", "缺少噪声或正负峰测量"
            else:
                grade, reason = "PENDING", "尚未完成单元质检"
            rows.append(UnitSummary(ch, uid, n, threshold, sigma, ptp, snr, sym, grade, reason))
        return tuple(rows)

    def _capture(self, thresholds: dict[int, float], sealed: bool) -> EpochSnapshot:
        e = self.current
        return EpochSnapshot(
            len(self._sealed),
            e.algorithm,
            e.reason,
            e.clock_id,
            e.replay_pass,
            e.start if e.start is not None else e.end,
            e.end,
            tuple(e.spans),
            tuple((ch, tuple(v)) for ch, v in sorted(e.coverage.items())),
            tuple(e.events),
            self._units(thresholds),
            tuple(e.skips),
            e.skipped_batches,
            e.input_peaks,
            tuple(sorted(e.losses.items())),
            sealed,
        )

    def new_epoch(
        self,
        thresholds: dict[int, float],
        algorithm: str,
        reason: str,
        clock_id: int | None = None,
        replay_pass: int | None = None,
    ) -> None:
        """Seal before evicting traces. Empty control changes do not invent sample ranges."""
        e = self.current
        if e.start is not None or e.events or any(e.losses.values()):
            self._sealed.append(self._capture(thresholds, sealed=True))
        self.current = _Epoch(
            algorithm,
            reason,
            e.clock_id if clock_id is None else clock_id,
            e.replay_pass if replay_pass is None else replay_pass,
        )
        if reason in ("stop", "end"):
            self._pending.extend(r._replace(reason="结束时未匹配波形") for r in self._waiting)
            self._waiting.clear()

    def snapshot(self, thresholds: dict[int, float]) -> SessionSnapshot:
        """Return detached immutable tables, sharing only already sealed rows."""
        epochs = tuple(self._sealed)
        e = self.current
        if e.start is not None or e.events or any(e.losses.values()):
            epochs += (self._capture(thresholds, sealed=False),)
        return SessionSnapshot(
            self.session_id,
            self.fs,
            self.names,
            epochs,
            tuple(self._pending) + tuple(self._waiting),
        )
