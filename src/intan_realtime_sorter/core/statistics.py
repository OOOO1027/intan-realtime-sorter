"""Sample-clock epochs. Only the active epoch owns mutable measurement buffers."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..sorting.online_sorter import estimate_noise_std_uv
from ..sorting.preprocessing import ProcessedBlock, classify_channel_impedance
from ..sorting.quality import GRADES, Span, grade_unit, polarity_counts, timing
from .types import ChannelConfig, SpikeEvent, SpikeSnippet, WaveformBlock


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
    local_rate_hz: float | None
    occupied_windows: int
    valid_windows: int
    occupancy_2ms: float | None
    isi_violations: int
    isi_pairs: int
    isi_violation_fraction: float | None
    isi_violation_ratio: float | None
    epoch_symmetry_ratio: float | None
    waveform_count: int


class ChannelSummary(NamedTuple):
    """Historical channel measurements, with explicit coverage and recency."""

    channel_index: int
    impedance_class: str
    waveform_checked: bool
    waveform_abnormal: bool
    persistent_waveform_fault: bool
    saturated_samples: int
    status: str
    stopped_sample: int | None
    local_candidates: int
    unassigned: int
    effective_samples: int
    local_rate_hz: float | None
    occupied_windows: int
    valid_windows: int
    occupancy_2ms: float | None
    isi_violations: int
    isi_pairs: int
    isi_violation_fraction: float | None
    rhx_events: int
    rhx_samples: int | None
    rhx_rate_hz: float | None
    rhx_status: str
    good: bool
    threshold_history: tuple[tuple[int, float], ...]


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
    channels: tuple[ChannelSummary, ...]
    reference_changes: tuple[tuple[int, tuple[int, ...]], ...]
    harmonic_changes: tuple[tuple[int, tuple[float, ...]], ...]
    grouping: str
    single_events: tuple[Event, ...]
    single_units: tuple[UnitSummary, ...]
    sample_rate_hz: float
    active_groups: int

    @property
    def grade_counts(self) -> dict[str, int]:
        """Return all six disjoint destinations of positive labels."""
        counts = Counter(u.grade_code for u in self.units)
        return {code: counts[code] for code in GRADES}

    @property
    def impedance_checked(self) -> int:
        """Count valid magnitude and phase pairs across all electrodes."""
        return sum(c.impedance_class != "untested" for c in self.channels)

    @property
    def impedance_abnormal(self) -> int:
        """Count open and short circuits separately from signal faults."""
        return sum(c.impedance_class in ("open", "short") for c in self.channels)

    @property
    def waveform_checked(self) -> int:
        """Count channels actually seen by the voltage checks."""
        return sum(c.waveform_checked for c in self.channels)

    @property
    def waveform_abnormal(self) -> int:
        """Count channels with evidence of a voltage fault, once per channel."""
        return sum(c.waveform_abnormal for c in self.channels)

    def summary(self) -> dict:
        """Keep historical exposure in the epoch, excluding unknowns from good totals."""
        result = dict(
            local_candidates=sum(c.local_candidates for c in self.channels),
            unassigned=sum(c.unassigned for c in self.channels),
            software_groups=len(self.units),
            active_groups=self.active_groups,
            impedance_checked=self.impedance_checked,
            impedance_abnormal=self.impedance_abnormal,
            waveform_checked=self.waveform_checked,
            waveform_abnormal=self.waveform_abnormal,
            **{f"groups_{k.lower()}": v for k, v in self.grade_counts.items()},
        )
        result.update(
            _rate_totals(
                [(r.local_candidates, r.effective_samples, r.good) for r in self.channels],
                self.sample_rate_hz,
            )
        )
        return result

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


def _rate_totals(values: list[tuple[int, int, bool]], fs: float) -> dict:
    result = {}
    for key in ("all", "good"):
        rows = [(n, samples) for n, samples, good in values if key == "all" or good]
        seconds = sum(samples for n, samples in rows) / fs
        n = sum(n for n, samples in rows)
        result[f"{key}_candidates"] = n
        result[f"{key}_channel_seconds"] = seconds
        result[f"{key}_rate_hz"] = n / seconds if seconds else None
    return result


def _extend(spans: list[Span], start: int, end: int) -> None:
    if spans and spans[-1][1] == start:
        spans[-1] = (spans[-1][0], end)
    else:
        spans.append((start, end))


@dataclass
class _Trace:
    """Keep two seconds of voltage and count older polarity evidence just once."""

    chunks: deque = field(default_factory=deque)
    history: list[tuple[int, float]] = field(default_factory=list)
    counted: int = 0
    pos: int = 0
    neg: int = 0

    def _thresholds(self, size: int) -> np.ndarray:
        # 回弹可能横跨两个判定线生效区间，每个样点沿用当时的值。
        limits = np.empty(size, dtype=np.float32)
        origin = self.chunks[-1][0] - size
        end = size
        for start, threshold in reversed(self.history):
            left = max(0, start - origin)
            limits[left:end] = threshold
            if not left:
                break
            end = left
        return limits

    def _counts(self, fs: float, end: int) -> tuple[int, int]:
        x = np.concatenate([row for _, row in self.chunks])
        origin = self.chunks[-1][0] - len(x)
        return polarity_counts(x, fs, self._thresholds(len(x)), self.counted - origin, end - origin)

    def _finish(self, fs: float, end: int) -> None:
        a, b = self._counts(fs, end)
        self.pos += a
        self.neg += b
        self.counted = end

    def append(self, start: int, row: np.ndarray, threshold: float, fs: float) -> None:
        """Accumulate polarity measurements without bridging a voltage gap."""
        if self.chunks and self.chunks[-1][0] != start:
            self._finish(fs, self.chunks[-1][0])
            self.chunks.clear()
        if not self.chunks:
            self.counted = start
        if not self.history or self.history[-1][1] != threshold:
            self.history.append((start, threshold))
        end = start + len(row)
        self.chunks.append((end, row.copy()))
        window = round(2 * fs)
        if end - self.counted >= window:
            self._finish(fs, end - round(fs))
        while self.chunks[0][0] <= end - window:
            self.chunks.popleft()

    def measure(self, fs: float) -> tuple[float, float | None, float | None]:
        """Return recent noise, recent polarity and full-epoch polarity."""
        x = np.concatenate([row for _, row in self.chunks])[-round(2 * fs) :]
        sigma = float(estimate_noise_std_uv(x))
        pos, neg = polarity_counts(x, fs, self._thresholds(len(x)))
        recent = pos / neg if neg else None
        a, b = self._counts(fs, self.chunks[-1][0])
        return sigma, recent, (self.pos + a) / (self.neg + b) if self.neg + b else None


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
    traces: dict[int, _Trace] = field(default_factory=lambda: defaultdict(_Trace))
    local: Counter = field(default_factory=Counter)
    rhx: Counter = field(default_factory=Counter)
    rhx_channels: frozenset[int] | None = None
    rhx_uncertain: set[int] = field(default_factory=set)
    rhx_loss: bool = False
    observed: set[int] = field(default_factory=set)
    stopped: dict[int, int] = field(default_factory=dict)
    masked: set[int] = field(default_factory=set)
    abnormal: set[int] = field(default_factory=set)
    persistent_faults: set[int] = field(default_factory=set)
    rail_counts: Counter = field(default_factory=Counter)
    references: list[tuple[int, tuple[int, ...]]] = field(default_factory=list)
    harmonics: list[tuple[int, tuple[float, ...]]] = field(default_factory=list)
    single_events: list[Event] = field(default_factory=list)
    single_sums: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    input_peaks: int = 0
    losses: Counter = field(default_factory=Counter)

    @property
    def joint(self) -> bool:
        """Return the ownership scope for a positive label."""
        return self.algorithm.endswith("_multichannel") or self.algorithm == "spatial_pca_gmm"


def _group_key(ch: int, uid: int, joint: bool) -> tuple[int, int]:
    return (ch // 4 if joint else ch), uid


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
        self._selection: set[int] | None = None
        self.classes: dict[int, str] = {}
        self.set_impedances({})

    def set_impedances(self, values: dict[int, tuple[float, float]]) -> None:
        """Initialize the metadata side table without modifying channel records."""
        self.classes = {
            ch: classify_channel_impedance(*values.get(ch, (0, 0))) for ch in range(len(self.names))
        }

    def select_channels(self, channels: Sequence[int]) -> None:
        """Stop historical rows at their last processed sample boundary."""
        e = self.current
        self._selection = set(channels)
        for ch in e.observed.difference(channels):
            e.stopped.setdefault(ch, e.end)

    def displayed_result(self) -> EpochSnapshot | None:
        """Return a finished result only while it still occupies the display."""
        if self.current.start is None and self._sealed and self.current.reason in ("stop", "end"):
            return self._sealed[-1]
        return None

    def excluded_channels(self) -> set[int]:
        """Return channels unsuitable for a current activity ranking."""
        e = self.current
        excluded = {ch for ch, kind in self.classes.items() if kind in ("open", "short")}
        if last := self.displayed_result():
            return excluded | {
                r.channel_index
                for r in last.channels
                if r.persistent_waveform_fault or r.status in ("已屏蔽", "已停止计算")
            }
        return excluded | e.masked | e.persistent_faults | e.stopped.keys()

    def active_group_count(self) -> int:
        """Count observed labels once per model without scanning the event history."""
        if last := self.displayed_result():
            return last.active_groups
        e = self.current
        joint = e.joint
        return len({_group_key(ch, uid, joint) for ch, uid in e.sums if ch not in e.stopped})

    def active_summary(self) -> dict:
        """Return current channel-seconds without re-grading waveforms on the UI thread."""
        e = self.current
        if last := self.displayed_result():
            rows = [
                (r.local_candidates, r.effective_samples, r.good)
                for r in last.channels
                if r.stopped_sample is None
            ]
        else:
            rows = [
                (
                    e.local[ch],
                    sum(b - a for a, b in spans),
                    self.classes[ch] == "normal" and ch not in e.persistent_faults,
                )
                for ch, spans in e.coverage.items()
                if ch not in e.stopped
            ]
        return dict(
            _rate_totals(rows, self.fs),
            software_groups=self.active_group_count(),
            bad=sum(k in ("open", "short") for k in self.classes.values()),
            checked=sum(k != "untested" for k in self.classes.values()),
        )

    def display_spans(self, ch: int) -> tuple[Span, ...]:
        """Read valid intervals from the displayed segment only."""
        e = self.current
        if last := self.displayed_result():
            return dict(last.coverage).get(ch, ())
        return tuple(e.coverage.get(ch, ()))

    def rates(self) -> np.ndarray:
        """Prefer independent source rates where observed, otherwise use local samples."""
        e = self.current
        result = np.zeros(len(self.names), dtype=float)
        if e.start is None:
            if last := self.displayed_result():
                for row in last.channels:
                    if row.stopped_sample is None and row.status != "已屏蔽":
                        result[row.channel_index] = (
                            row.rhx_rate_hz
                            if row.rhx_rate_hz is not None
                            else row.local_rate_hz or 0
                        )
            return result
        for ch in e.local.keys() | e.rhx.keys():
            if ch in e.masked or ch in e.stopped:
                continue
            samples, _ = self._event_duration(ch)
            if samples:
                result[ch] = e.rhx[ch] * self.fs / samples
            elif spans := e.coverage.get(ch):
                result[ch] = e.local[ch] * self.fs / sum(b - a for a, b in spans)
        return result

    def _event_duration(self, ch: int) -> tuple[int | None, str]:
        e = self.current
        if e.rhx_loss or ch in e.rhx_uncertain:
            return None, "事件缺失或输出变动，时长未知"
        if e.rhx_channels is not None and ch not in e.rhx_channels:
            return None, "未开启" if not e.rhx[ch] else "输出与事件不符"
        if e.start is None or (e.rhx_channels is None and not e.rhx[ch]):
            return None, "无独立事件覆盖"
        # 有事件输出的整段以采样时钟计时；5001 缺口和本地屏蔽均不缩短 5002。
        return e.end - e.start, "观察中" if e.rhx[ch] else "无事件"

    @property
    def pending_count(self) -> int:
        """Count unresolved arrivals, excluding packets still awaiting their waveform."""
        return len(self._pending)

    def record_losses(self, stats: dict) -> None:
        """Keep ingress diagnostics separate by stream and unit."""
        e = self.current
        if "spike_channels" in stats:
            channels = frozenset(stats["spike_channels"])
            if e.rhx_channels is not None:
                e.rhx_uncertain.update(channels ^ e.rhx_channels)
            e.rhx_channels = channels
        if stats.get("spike_stream_failed"):
            e.rhx_loss = True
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
                if key.startswith("spike_") and n > self._loss_totals[key]:
                    e.rhx_loss = True
                e.losses[key] += n - self._loss_totals[key]
                self._loss_totals[key] = n

    def record_skipped_batch(
        self, blocks: Sequence[WaveformBlock], reason: str, count: int
    ) -> None:
        """Count one failed dispatch even when it contains gaps or layout changes."""
        self.current.skipped_batches += 1
        for i, block in enumerate(blocks):
            self.record_block(block, reason, count if i == 0 else 0)

    def record_block(
        self,
        block: WaveformBlock,
        skip: str = "",
        discarded: int = 0,
        *,
        info: ProcessedBlock | None = None,
        thresholds: dict[int, float] | None = None,
    ) -> None:
        """Track half-open input and per-channel analysis intervals independently."""
        e = self.current
        start = int(block.timestamp_start)
        end = start + block.samples_uv.shape[1]
        if e.start is None:
            e.start = start
        elif start < e.end:
            raise ValueError("时间回退应先切换时钟段")
        ids = block.channel_indices.tolist()
        if not skip:
            for ch in e.observed.difference(ids):
                e.stopped.setdefault(ch, e.end)
        e.end = end
        if skip:
            e.input_peaks += discarded
            e.skips.append(Skip(e.skipped_batches, start, end, discarded, skip))
            for ch in ids:
                e.coverage.setdefault(ch, [])
            return
        _extend(e.spans, start, end)
        e.observed.update(ids)
        e.masked.difference_update(ids)
        if info is not None:
            e.abnormal.update(info.abnormal)
            e.persistent_faults.update(info.persistent_faults)
            e.masked.update(info.masked)
            e.rail_counts.update(info.saturated)
            if not e.references or e.references[-1][1] != info.reference:
                e.references.append((start, info.reference))
            if not e.harmonics or e.harmonics[-1][1] != info.harmonics:
                e.harmonics.append((start, info.harmonics))
        for ch, row in zip(ids, block.samples_uv):
            # GUI 已换道时，仍在途的旧布局只延长历史记录，不让该道重回活跃榜。
            if self._selection is not None and ch not in self._selection:
                e.stopped[ch] = end
            else:
                e.stopped.pop(ch, None)
            spans = e.coverage[ch]
            if ch in e.masked:
                continue
            _extend(spans, start, end)
            e.traces[ch].append(start, row, (thresholds or {}).get(ch, -50.0), self.fs)

    def record_snippets(
        self,
        snippets: Sequence[SpikeSnippet],
        template_channels: Sequence[int | None] | None,
        *,
        single: bool = False,
    ) -> None:
        """Save source electrodes, template electrodes and waveform sums before reset."""
        e = self.current
        events = e.single_events if single else e.events
        sums = e.single_sums if single else e.sums
        if not single:
            e.input_peaks += len(snippets)
        for i, s in enumerate(snippets):
            ch, uid = int(s.channel_index), int(s.unit_id)
            template = None if template_channels is None else template_channels[i]
            events.append(Event("local", int(s.timestamp), ch, uid, template))
            if not single:
                e.local[ch] += 1
            if uid > 0:
                if (ch, uid) not in sums:
                    sums[ch, uid] = np.zeros_like(s.waveform_uv, dtype=float)
                sums[ch, uid] += s.waveform_uv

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
                e.rhx[ch] += 1
                accepted.append(SpikeEvent(ts, ch, uid))
        return accepted

    def _units(
        self,
        events: Sequence[Event],
        sums: dict,
        joint: bool,
        measurements: dict,
    ) -> tuple[UnitSummary, ...]:
        e = self.current
        groups = defaultdict(list)
        for row in events:
            if row.source == "local" and row.unit_or_spike_id > 0:
                # 联合模型的组号属于四道一组的模型，不能按瞬时最深峰所在道拆组。
                key = _group_key(row.channel_index, row.unit_or_spike_id, joint)
                groups[key].append(row)
        rows = []
        for (_, uid), group in sorted(groups.items()):
            counts = Counter(r.channel_index for r in group)
            template = group[0].template_channel_index
            ch = template if template in counts else counts.most_common(1)[0][0]
            total = sums[ch, uid]
            if ch not in measurements:
                trace = e.traces.get(ch)
                measurements[ch] = trace.measure(self.fs) if trace else (None, None, None)
            sigma, recent, symmetry = measurements[ch]
            ptp = float(np.ptp(total / counts[ch]))
            snr = ptp / (2 * sigma) if sigma and sigma > 0 else None
            bad = any(
                self.classes[i] in ("open", "short") or i in e.persistent_faults for i in counts
            )
            spans = e.coverage.get(ch, [])
            if joint and len(counts) > 1:
                spans = []
                for a, b in sorted(span for i in counts for span in e.coverage.get(i, ())):
                    if spans and a <= spans[-1][1]:
                        spans[-1] = (spans[-1][0], max(spans[-1][1], b))
                    else:
                        spans.append((a, b))
            t = timing([r.timestamp_sample for r in group], spans, e.start or 0, self.fs)
            grade, reason = grade_unit(bad, len(group), symmetry, snr, t.isi_violation_ratio)
            threshold = e.traces[ch].history[-1][1] if ch in e.traces else -50.0
            rows.append(
                UnitSummary(
                    ch,
                    uid,
                    len(group),
                    threshold,
                    sigma,
                    ptp,
                    snr,
                    recent,
                    grade,
                    reason,
                    *t,
                    symmetry,
                    counts[ch],
                )
            )
        return tuple(rows)

    def _channels(self, units: tuple[UnitSummary, ...]) -> tuple[ChannelSummary, ...]:
        e = self.current
        local, unassigned = defaultdict(list), Counter()
        for row in e.events:
            if row.source == "local":
                local[row.channel_index].append(row.timestamp_sample)
                if not row.unit_or_spike_id:
                    unassigned[row.channel_index] += 1
        violations, pairs = Counter(), Counter()
        for u in units:
            violations[u.channel_index] += u.isi_violations
            pairs[u.channel_index] += u.isi_pairs
        result = []
        for ch, kind in self.classes.items():
            spans = e.coverage.get(ch, ())
            samples = sum(b - a for a, b in spans)
            t = timing(local[ch], spans, e.start or 0, self.fs)
            event_samples, event_status = self._event_duration(ch)
            if ch in e.stopped:
                status = "已停止计算"
            elif ch not in e.observed:
                status = "未观察"
            elif ch in e.masked:
                status = "已屏蔽"
            else:
                status = "观察中" if local[ch] else "无事件"
            result.append(
                ChannelSummary(
                    ch,
                    kind,
                    ch in e.observed,
                    ch in e.abnormal,
                    ch in e.persistent_faults,
                    e.rail_counts[ch],
                    status,
                    e.stopped.get(ch),
                    len(local[ch]),
                    unassigned[ch],
                    samples,
                    t.local_rate_hz,
                    t.occupied_windows,
                    t.valid_windows,
                    t.occupancy_2ms,
                    violations[ch],
                    pairs[ch],
                    violations[ch] / pairs[ch] if pairs[ch] else None,
                    e.rhx[ch],
                    event_samples,
                    e.rhx[ch] * self.fs / event_samples if event_samples else None,
                    event_status,
                    kind == "normal" and ch not in e.persistent_faults,
                    tuple(e.traces[ch].history) if ch in e.traces else (),
                )
            )
        return tuple(result)

    def _capture(self, sealed: bool) -> EpochSnapshot:
        e = self.current
        joint = e.joint
        measurements = {}
        units = self._units(e.events, e.sums, joint, measurements)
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
            units,
            tuple(e.skips),
            e.skipped_batches,
            e.input_peaks,
            tuple(sorted(e.losses.items())),
            sealed,
            self._channels(units),
            tuple(e.references),
            tuple(e.harmonics),
            "按编号相邻假定" if joint else "单通道独立",
            tuple(e.single_events),
            self._units(e.single_events, e.single_sums, False, measurements),
            self.fs,
            self.active_group_count(),
        )

    def new_epoch(
        self,
        algorithm: str,
        reason: str,
        clock_id: int | None = None,
        replay_pass: int | None = None,
    ) -> None:
        """Seal before evicting traces. Empty control changes do not invent sample ranges."""
        e = self.current
        if e.start is not None or e.events or any(e.losses.values()):
            self._sealed.append(self._capture(sealed=True))
        self.current = _Epoch(
            algorithm,
            reason,
            e.clock_id if clock_id is None else clock_id,
            e.replay_pass if replay_pass is None else replay_pass,
        )
        if reason in ("stop", "end"):
            self._pending.extend(r._replace(reason="结束时未匹配波形") for r in self._waiting)
            self._waiting.clear()

    def snapshot(self) -> SessionSnapshot:
        """Return detached immutable tables, sharing only already sealed rows."""
        epochs = tuple(self._sealed)
        e = self.current
        if e.start is not None or e.events or any(e.losses.values()):
            epochs += (self._capture(sealed=False),)
        return SessionSnapshot(
            self.session_id,
            self.fs,
            self.names,
            epochs,
            tuple(self._pending) + tuple(self._waiting),
        )
