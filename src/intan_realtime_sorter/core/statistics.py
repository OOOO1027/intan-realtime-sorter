"""Sample-clock epochs. Only the active epoch owns mutable measurement buffers."""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, combinations
from math import ceil
from types import MappingProxyType
from typing import NamedTuple, overload
from weakref import WeakValueDictionary

import numpy as np

from ..sorting.online_sorter import estimate_noise_std_uv
from ..sorting.preprocessing import ProcessedBlock, classify_channel_impedance
from ..sorting.quality import (
    GRADES,
    Exposure,
    PeakCounts,
    PeakTally,
    PolarityState,
    Span,
    grade_unit,
    polarity_counts,
    polarity_window,
)
from ..sorting.validity import Interval
from .channel_map import ChannelLayout
from .history import Event, History, HistoryWriter, PendingEvent
from .types import ChannelConfig, SpikeEvent, SpikeSnippet, WaveformBlock


class Skip(NamedTuple):
    batch_id: int
    start_sample: int
    end_sample: int
    discarded_peaks: int
    reason: str


class Discard(NamedTuple):
    timestamp_sample: int
    channel_index: int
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


@dataclass(frozen=True, eq=False)
class _ThresholdCut(Sequence[tuple[int, float]]):
    """Read only the prefix that existed when this append-only log was captured."""

    _history: Sequence[tuple[int, float]]
    _length: int

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> tuple[int, float]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[int, float], ...]: ...

    def __getitem__(self, index: int | slice) -> tuple[int, float] | tuple[tuple[int, float], ...]:
        prefix = range(self._length)
        if isinstance(index, slice):
            return tuple(self._history[i] for i in prefix[index])
        return self._history[prefix[index]]

    def __eq__(self, other: object) -> bool:
        return tuple(self) == other

    def __hash__(self) -> int:
        return hash(tuple(self))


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
    threshold_history: Sequence[tuple[int, float]]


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
    events: Sequence[Event]
    units: Sequence[UnitSummary]
    skips: tuple[Skip, ...]
    skipped_batches: int
    input_peaks: int
    losses: tuple[tuple[str, int], ...]
    sealed: bool
    channels: tuple[ChannelSummary, ...]
    reference_changes: tuple[tuple[int, tuple[int, ...]], ...]
    harmonic_changes: tuple[tuple[int, tuple[float, ...]], ...]
    grouping: str
    single_events: Sequence[Event]
    single_units: Sequence[UnitSummary]
    sample_rate_hz: float
    active_groups: int
    layout: ChannelLayout = ChannelLayout()
    settings: str = "{}"
    u0_counts: tuple[tuple[int, str, int], ...] = ()
    intervals: tuple[Interval, ...] = ()
    discards: tuple[Discard, ...] = ()
    warmup_remaining: int = 0
    suppressed_count: int = 0
    suppressed_samples: int = 0
    suppressed_peaks: int = 0
    voltage_inputs: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...] = ()
    valid_samples: int | None = None
    rhx_lag: tuple[float, float, str] | None = None

    _unit_index: Mapping[int, tuple[UnitSummary, ...]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def units_by_channel(self) -> Mapping[int, tuple[UnitSummary, ...]]:
        """Index this cut once, sharing joint groups across their four-channel scope."""
        if self._unit_index is not None:
            return self._unit_index
        groups = defaultdict(list)
        for unit in self.units:
            ch = unit.channel_index
            members = (ch,) if self.grouping == "单通道独立" else self.layout.members(
                ch, len(self.channels)
            )
            groups[members].append(unit)
        rows = {}
        for members, units in groups.items():
            group = tuple(units)
            for ch in members:
                rows[ch] = group
        result = MappingProxyType(rows)
        object.__setattr__(self, "_unit_index", result)
        return result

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
        if self.valid_samples is not None:
            return self.valid_samples
        return sum(b - a for a, b in self.spans)

    @property
    def skipped_samples(self) -> int:
        """Return the number of unanalysed input samples, without filling gaps."""
        return sum(row.end_sample - row.start_sample for row in self.skips)

    @property
    def discarded_peaks(self) -> int:
        """Count discarded detections and explicit unresolved threshold crossings."""
        return sum(row.discarded_peaks for row in self.skips)


@dataclass(frozen=True)
class SessionSnapshot:
    """An immutable export cut shared by the confirmation dialog and writer."""

    session_id: int
    fs: float
    channel_names: tuple[str, ...]
    epochs: tuple[EpochSnapshot, ...]
    pending: Sequence[PendingEvent]
    pending_channels: tuple[int, ...]
    source: str = "{}"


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


class _ThresholdHistory(Sequence[tuple[int, float]]):
    """Store exact doubles and one sample schedule per constant-cadence run."""

    def __init__(self) -> None:
        self._values = array("d")
        self._runs: list[tuple[int, int, int]] = []

    def __len__(self) -> int:
        return len(self._values)

    def append(self, entry: tuple[int, float]) -> None:
        """Retain irregular changes and gaps without rounding their sample times."""
        sample, value = entry
        n = len(self._values)
        if not n:
            self._runs.append((0, sample, 0))
        else:
            i, start, step = self._runs[-1]
            if start + (n - i) * step != sample:
                previous = start + (n - 1 - i) * step
                self._runs.append((n - 1, previous, sample - previous))
        self._values.append(value)

    @overload
    def __getitem__(self, index: int) -> tuple[int, float]: ...

    @overload
    def __getitem__(self, index: slice) -> list[tuple[int, float]]: ...

    def __getitem__(self, index: int | slice) -> tuple[int, float] | list[tuple[int, float]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        value = self._values[index]
        if index < 0:
            index += len(self)
        run = bisect_right(self._runs, (index + 1,)) - 1
        i, start, step = self._runs[run]
        return start + (index - i) * step, value


@dataclass
class _Trace:
    """Keep two seconds of voltage and count older polarity evidence just once."""

    chunks: deque = field(default_factory=deque)
    history: _ThresholdHistory | list[tuple[int, float]] = field(default_factory=_ThresholdHistory)
    counted: int = 0
    pos: int = 0
    neg: int = 0
    previous: PolarityState = PolarityState()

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

    def _counts(self, fs: float, end: int, *, advance: bool = False) -> tuple[int, int]:
        x = np.concatenate([row for _, row in self.chunks])
        origin = self.chunks[-1][0] - len(x)
        pos, neg, carry = polarity_window(
            x, fs, self._thresholds(len(x)), self.counted - origin, end - origin, self.previous
        )
        if advance:
            self.previous = carry
        return pos, neg

    def _finish(self, fs: float, end: int) -> None:
        a, b = self._counts(fs, end, advance=True)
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
            self.previous = PolarityState()
        if not self.history or self.history[-1][1] != threshold:
            self.history.append((start, threshold))
        end = start + len(row)
        self.chunks.append((end, row.copy()))
        window = round(2 * fs)
        if end - self.counted >= window:
            self._finish(fs, end - round(fs))
        # 未结算的峰可能在切点前过阈，正回弹也要回看前一个负峰。
        discard_before = min(end - window, self.counted - ceil(0.005 * fs))
        while self.chunks[0][0] <= discard_before:
            self.chunks.popleft()

    def capture(self) -> _Trace:
        """Freeze the bounded measurement window and its applicable thresholds."""
        # 入队时已复制电压，之后只增删整块。旧切片保留引用即可，不再拷贝样点。
        end, row = self.chunks[0]
        first = len(self.history) - 1
        while first > 0 and self.history[first][0] > end - len(row):
            first -= 1
        return replace(self, chunks=self.chunks.copy(), history=self.history[first:])

    def measure(self, fs: float) -> tuple[float, float | None, float | None]:
        """Return recent noise, recent polarity and full-epoch polarity."""
        x = np.concatenate([row for _, row in self.chunks])[-round(2 * fs) :]
        sigma = float(estimate_noise_std_uv(x))
        pos, neg = polarity_counts(x, fs, self._thresholds(len(x)))
        recent = pos / neg if neg else None
        a, b = self._counts(fs, self.chunks[-1][0])
        return sigma, recent, (self.pos + a) / (self.neg + b) if self.neg + b else None


@dataclass
class _Group:
    template: int | None
    # 四道联合模型的主道可能改变。先保留含首道的至多 8 种覆盖，
    # 后来出现别的主道时只要排除不可能的组合，不回扫历史峰。
    times: dict[tuple[int, ...], PeakCounts]
    counts: Counter = field(default_factory=Counter)

    def add_channel(self, ch: int) -> None:
        if self.counts and not self.counts[ch]:
            self.times = {ids: t for ids, t in self.times.items() if ch in ids}
        self.counts[ch] += 1


class _Evidence(NamedTuple):
    ch: int
    members: tuple[int, ...]
    n: int
    waveform_count: int
    ptp: float
    tally: PeakTally


@dataclass(frozen=True)
class _Measurements:
    """Share one quality calculation across both groupings at the same sample cut."""

    traces: dict[int, _Trace]
    fs: float

    _values: dict[int, tuple[float, float | None, float | None]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def values(self) -> dict[int, tuple[float, float | None, float | None]]:
        """Compute waveform quality only when a reader requests individual unit rows."""
        # 同份只读证据重复计算无害。只发布完整结果，避免不同快照等待同一把锁。
        if self._values is None:
            values = {ch: trace.measure(self.fs) for ch, trace in self.traces.items()}
            object.__setattr__(self, "_values", values)
        return self._values


@dataclass(frozen=True, eq=False)
class _UnitRows(Sequence[UnitSummary]):
    """Detached group evidence. Only a reader of individual rows needs all grades."""

    facts: Mapping[tuple[int, int], _Evidence]
    coverage: dict[tuple[int, ...], tuple[int, int]]
    measurements: _Measurements
    thresholds: dict[int, float]
    bad: set[int]
    fs: float

    _cache: tuple[UnitSummary, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __len__(self) -> int:
        return len(self.facts)

    @property
    def _rows(self) -> tuple[UnitSummary, ...]:
        if self._cache is not None:
            return self._cache
        rows = []
        for (_, uid), fact in sorted(self.facts.items()):
            ch, members, n, waveforms, ptp, tally = fact
            sigma, recent, symmetry = self.measurements.values.get(ch, (None, None, None))
            snr = ptp / (2 * sigma) if sigma and sigma > 0 else None
            t = tally.result(self.fs, *self.coverage[members])
            grade, reason = grade_unit(
                not self.bad.isdisjoint(members), n, symmetry, snr, t.isi_violation_ratio
            )
            rows.append(UnitSummary(
                ch, uid, n, self.thresholds.get(ch, -50.0), sigma, ptp, snr, recent,
                grade, reason, *t, symmetry, waveforms,
            ))
        result = tuple(rows)
        object.__setattr__(self, "_cache", result)
        return result

    @overload
    def __getitem__(self, index: int) -> UnitSummary: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[UnitSummary, ...]: ...

    def __getitem__(self, index: int | slice) -> UnitSummary | tuple[UnitSummary, ...]:
        return self._rows[index]

    def __eq__(self, other: object) -> bool:
        return self._rows == other


@dataclass
class _Groups:
    """Retain evidence per label and update channel interval counts by difference."""

    groups: dict[tuple[int, int], _Group] = field(default_factory=dict)
    sums: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    changed: set[tuple[int, int]] = field(default_factory=set)
    facts: dict[tuple[int, int], _Evidence] = field(default_factory=dict)
    readers: WeakValueDictionary[int, _UnitRows] = field(default_factory=WeakValueDictionary)
    pairs: Counter = field(default_factory=Counter)
    violations: Counter = field(default_factory=Counter)

    def refresh(self) -> None:
        """Only revisit changed groups and the last unfinished 2 ms windows."""
        # 只有尚在使用的旧切片才需要保留一份旧表。短暂取组数的读者不增加历史复制量。
        if self.changed and self.readers:
            self.facts = self.facts.copy()
            self.readers.clear()
        unfinished = set()
        for key in self.changed:
            group = self.groups[key]
            counts, template = group.counts, group.template
            ch = template if template in counts else counts.most_common(1)[0][0]
            members = tuple(sorted(counts))
            peaks = group.times[members]
            if peaks.open_window:
                unfinished.add(key)
            tally = peaks.tally()
            if old := self.facts.get(key):
                self.pairs[old.ch] -= old.tally.pairs
                self.violations[old.ch] -= old.tally.violations
            self.pairs[ch] += tally.pairs
            self.violations[ch] += tally.violations
            ptp = float(np.ptp(self.sums[ch, key[1]] / counts[ch]))
            self.facts[key] = _Evidence(ch, members, sum(counts.values()), counts[ch], ptp, tally)
        self.changed = unfinished


@dataclass
class _Epoch:
    algorithm: str
    reason: str
    events: History[Event]
    single_events: History[Event]
    clock_id: int = 0
    replay_pass: int = 1
    start: int | None = None
    end: int = 0
    spans: list[Span] = field(default_factory=list)
    coverage: dict[int, Exposure] = field(default_factory=dict)
    unions: dict[tuple[int, ...], Exposure] = field(default_factory=dict)
    channel_times: dict[int, PeakCounts] = field(default_factory=dict)
    main: _Groups = field(default_factory=_Groups)
    single: _Groups = field(default_factory=_Groups)
    unassigned: Counter = field(default_factory=Counter)
    u0: Counter = field(default_factory=Counter)
    windows: dict[tuple[str, int | None, bool], list[Span]] = field(default_factory=dict)
    discards: list[Discard] = field(default_factory=list)
    warmup_remaining: int = 0
    suppressed_count: int = 0
    suppressed_samples: int = 0
    suppressed_peaks: int = 0
    valid_samples: int = 0
    voltage_inputs: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)
    settled: list[SpikeSnippet] = field(default_factory=list)
    ahead: list[tuple[SpikeSnippet, int | None, bool]] = field(default_factory=list)
    skips: list[Skip] = field(default_factory=list)
    skipped_batches: int = 0
    traces: dict[int, _Trace] = field(default_factory=lambda: defaultdict(_Trace))
    local: Counter = field(default_factory=Counter)
    rhx: Counter = field(default_factory=Counter)
    rhx_channels: frozenset[int] | None = None
    rhx_uncertain: set[int] = field(default_factory=set)
    rhx_loss: bool = False
    rhx_paused: int = 0
    observed: set[int] = field(default_factory=set)
    stopped: dict[int, int] = field(default_factory=dict)
    masked: set[int] = field(default_factory=set)
    abnormal: set[int] = field(default_factory=set)
    persistent_faults: set[int] = field(default_factory=set)
    rail_counts: Counter = field(default_factory=Counter)
    references: list[tuple[int, tuple[int, ...]]] = field(default_factory=list)
    harmonics: list[tuple[int, tuple[float, ...]]] = field(default_factory=list)
    input_peaks: int = 0
    losses: Counter = field(default_factory=Counter)
    rhx_lag: tuple[float, float, str] | None = None
    layout: ChannelLayout = ChannelLayout()
    settings: str = "{}"

    @property
    def as_of_sample(self) -> int | None:
        """Return the exclusive cut only once this epoch has received data."""
        return self.end if self.start is not None else None

    @property
    def joint(self) -> bool:
        """Return the ownership scope for a positive label."""
        return self.algorithm.endswith("_multichannel") or self.algorithm == "spatial_pca_gmm"

    def exclusion(self, ch: int, sample: int) -> str:
        """Attribute an overlap once, preferring direct ADC evidence."""
        if self.windows:
            for kind, target in (
                ("近轨", ch), ("饱和", ch), ("预热", ch), ("预热", None), ("共模", None)
            ):
                spans = self.windows.get((kind, target, True))
                if spans:
                    i = bisect_right(spans, (sample, self.end)) - 1
                    if i >= 0 and sample < spans[i][1]:
                        return "近轨" if kind == "饱和" else kind
        return ""

    def group_key(self, ch: int, uid: int, joint: bool) -> tuple[int, int]:
        """Separate repeated labels across independent models."""
        if not joint:
            return ch, uid
        return (self.layout.groups[ch][0] if self.layout.groups else ch // 4), uid


def _excluded_spans(info: ProcessedBlock | None) -> dict[int | None, list[Span]]:
    cuts: dict[int | None, list[Span]] = defaultdict(list)
    if info:
        for w in info.intervals:
            if w.excluded:
                cuts[w.channel_index].append((w.start_sample, w.end_sample))
    return cuts


def _pieces(
    ch: int, start: int, end: int, cuts: dict[int | None, list[Span]]
) -> list[Span]:
    left = start
    pieces = []
    for a, b in sorted((*cuts.get(None, ()), *cuts.get(ch, ()))):
        if a > left:
            pieces.append((left, a))
        left = max(left, b)
    if left < end:
        pieces.append((left, end))
    return pieces


class SessionStatisticsEngine:
    """Append data under the state lock and seal complete epochs exactly once."""

    def __init__(
        self, sample_rate: float, channels: Sequence[ChannelConfig], session_id: int,
        algorithm: str, layout: ChannelLayout = ChannelLayout(),
    ) -> None:
        self.fs = float(sample_rate)
        self.names = tuple(c.native_name for c in channels)
        self.source = "{}"
        self.session_id = session_id
        self._writer = HistoryWriter()
        self.current = _Epoch(
            algorithm, "start", History(self._writer), History(self._writer), layout=layout
        )
        self._sealed: list[EpochSnapshot] = []
        self._pending = History[PendingEvent](self._writer)
        self._waiting: list[PendingEvent] = []
        self._unmatched: Counter[int] = Counter()
        self._latest_match = 0
        self._overflow = History[PendingEvent](self._writer)
        self._deferred: list[tuple[tuple[int, int], Sequence[PendingEvent]]] = []
        self._loss_totals: Counter = Counter()
        # 控制队列串行写阈值，起止点交替。按设备时钟比较，兼容先到的事件和滞后的波形。
        self._write_edges: list[tuple[int, int]] = []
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
                if r.persistent_waveform_fault
                or (not r.rhx_samples and (r.stopped_sample is not None or not r.effective_samples))
            }
        if e.start is None and not e.rhx_loss:
            # 未收到首包时，初选通道只按阻抗筛选。
            return excluded
        usable = self._covered_channels()
        usable.update(ch for ch, v in e.coverage.items() if v.samples and ch not in e.stopped)
        return excluded | e.persistent_faults | (self.classes.keys() - usable)

    def _covered_channels(self) -> set[int]:
        e = self.current
        if e.rhx_loss or e.start is None or e.end - e.start <= e.rhx_paused:
            return set()
        channels = e.rhx_channels if e.rhx_channels is not None else e.rhx.keys()
        return set(channels) - e.rhx_uncertain

    def active_group_count(self) -> int:
        """Count observed labels once per model without scanning the event history."""
        if last := self.displayed_result():
            return last.active_groups
        e = self.current
        if not e.stopped:
            return len(e.main.groups)
        joint = e.joint
        return len({e.group_key(ch, uid, joint) for ch, uid in e.main.sums if ch not in e.stopped})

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
                    spans.samples,
                    self.classes[ch] == "normal" and ch not in e.persistent_faults,
                )
                for ch, spans in e.coverage.items()
                if ch not in e.stopped
            ]
        return dict(
            as_of_sample=last.end_sample if last else e.as_of_sample,
            clock_id=last.clock_id if last else e.clock_id,
            **_rate_totals(rows, self.fs),
            software_groups=self.active_group_count(),
            bad=sum(k in ("open", "short") for k in self.classes.values()),
            checked=sum(k != "untested" for k in self.classes.values()),
        )

    def display_spans(self, ch: int) -> tuple[Span, ...]:
        """Read valid intervals from the displayed segment only."""
        e = self.current
        if last := self.displayed_result():
            return dict(last.coverage).get(ch, ())
        return tuple(e.coverage[ch].spans) if ch in e.coverage else ()

    def rates(self) -> np.ndarray:
        """Prefer independent source rates where observed, otherwise use local samples."""
        e = self.current
        result = np.zeros(len(self.names), dtype=float)
        if e.start is None:
            if last := self.displayed_result():
                for row in last.channels:
                    if row.rhx_rate_hz is not None:
                        result[row.channel_index] = row.rhx_rate_hz
                    elif not row.effective_samples:
                        result[row.channel_index] = np.nan
                    elif row.stopped_sample is None and row.status != "已屏蔽":
                        result[row.channel_index] = row.local_rate_hz or 0
            elif e.rhx_loss:
                result.fill(np.nan)
            return result
        # 无电压也无事件覆盖时没有分母。确实观察过但静默的道仍为 0 Hz。
        missing = self.classes.keys() - self._covered_channels()
        for ch in missing:
            if not (spans := e.coverage.get(ch)) or not spans.samples:
                result[ch] = np.nan
        for ch in e.local.keys() | e.rhx.keys():
            samples, _ = self._event_duration(ch)
            if samples:
                result[ch] = e.rhx[ch] * self.fs / samples
            elif ch in e.masked or ch in e.stopped:
                continue
            elif (spans := e.coverage.get(ch)) and spans.samples:
                result[ch] = e.local[ch] * self.fs / spans.samples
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
        duration = e.end - e.start - e.rhx_paused
        if not duration:
            return None, "阈值写入过渡"
        return duration, "观察中" if e.rhx[ch] else "无事件"

    def mark_threshold_edge(self, clock: int, sample: int | None) -> None:
        """Toggle event exclusion at the next received sample, even with queued voltage."""
        e = self.current
        # 尚未收到首包时没有可切的时刻。若整次操作都在首包前，两条边界相消。
        point = (clock, sample if sample is not None else -(1 << 63))
        if e.start is not None:
            point = max(point, (e.clock_id, e.end))
        edges = self._write_edges
        if edges and point == edges[-1]:
            edges.pop()
        else:
            edges.append(point)

    def _paused_samples(self, clock: int, start: int, end: int) -> int:
        # 仅扫描这批电压跨过的起止点。5001 缺口内的过渡也要从 5002 时长扣掉。
        edges = self._write_edges
        i = bisect_right(edges, (clock, start))
        paused = 0
        while i < len(edges) and edges[i] < (clock, end):
            cut = edges[i][1]
            if i % 2:
                paused += cut - start
            start = cut
            i += 1
        return paused + (end - start if i % 2 else 0)

    @property
    def pending_count(self) -> int:
        """Count unresolved arrivals, excluding packets still awaiting their waveform."""
        return len(self._pending)

    def record_losses(self, stats: dict) -> None:
        """Keep ingress diagnostics separate by stream and unit."""
        e = self.current
        if "lag_s" in stats:
            lag = float(stats["lag_s"])
            _, peak, warning = e.rhx_lag or (0.0, 0.0, "")
            e.rhx_lag = (lag, max(peak, lag), stats.get("lag_warning") or warning)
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
            "spike_unknown_events",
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

    def prepare_traces(
        self, blocks: Sequence[WaveformBlock], processed: Sequence[ProcessedBlock],
        thresholds: dict[int, float],
    ) -> dict[int, _Trace]:
        """Settle affected windows privately while readers still see the old batch."""
        if not blocks:
            return {}
        traces = self.current.traces
        first = blocks[0]
        ids = first.channel_indices.tolist()
        start = first.timestamp_start
        end = blocks[-1].timestamp_start + blocks[-1].samples_uv.shape[1]
        window = round(2 * self.fs)
        # 连续小批不复制历史。跨缺口、布局变化或剔除区间可能提前结算。
        interrupted = any(
            a.timestamp_start + a.samples_uv.shape[1] != b.timestamp_start
            or b.channel_indices.tolist() != ids for a, b in zip(blocks, blocks[1:])
        ) or any(
            p.masked != processed[0].masked or any(w.excluded for w in p.intervals)
            for p in processed
        )
        if interrupted:
            due = {ch for b in blocks for ch in b.channel_indices.tolist()}
        else:
            due = set()
            for ch in ids:
                if processed and ch in processed[0].masked:
                    continue
                tr = traces.get(ch)
                if tr and tr.chunks:
                    if tr.chunks[-1][0] != start or end - tr.counted >= window:
                        due.add(ch)
                elif end - start >= window:
                    due.add(ch)
        if not due:
            return {}
        copies = {}
        limits = thresholds.copy()
        for i, block in enumerate(blocks):
            info = processed[i] if processed else None
            a = block.timestamp_start
            b = a + block.samples_uv.shape[1]
            cuts = _excluded_spans(info)
            for ch, row in zip(block.channel_indices.tolist(), block.samples_uv):
                if ch not in due or (info and ch in info.masked):
                    continue
                if ch not in copies:
                    old = traces.get(ch)
                    copies[ch] = old.capture() if old and old.chunks else _Trace()
                tr = copies[ch]
                threshold = limits.get(ch, -50.0)
                if not tr.history or tr.history[-1][1] != threshold:
                    tr.history.append((a, threshold))
                for left, right in _pieces(ch, a, b, cuts):
                    tr.append(left, row[left-a:right-a], threshold, self.fs)
            if info:
                limits.update(info.updates)
        return copies

    def record_block(
        self,
        block: WaveformBlock,
        skip: str = "",
        discarded: int = 0,
        *,
        info: ProcessedBlock | None = None,
        thresholds: dict[int, float] | None = None,
        prepared: dict[int, _Trace] | None = None,
    ) -> None:
        """Track half-open input and per-channel analysis intervals independently."""
        e = self.current
        start = int(block.timestamp_start)
        end = start + block.samples_uv.shape[1]
        left = start if e.start is None else e.end
        if e.start is None:
            e.start = start
        elif start < e.end:
            raise ValueError("时间回退应先切换时钟段")
        if self._write_edges:
            e.rhx_paused += self._paused_samples(e.clock_id, left, end)
        ids = block.channel_indices.tolist()
        if not skip:
            for ch in e.observed.difference(ids):
                e.stopped.setdefault(ch, e.end)
        e.end = end
        if skip:
            e.input_peaks += discarded
            e.skips.append(Skip(e.skipped_batches, start, end, discarded, skip))
            self._settle_ahead()
            for ch in ids:
                if ch not in e.coverage:
                    e.coverage[ch] = Exposure(e.start, self.fs)
            return
        _extend(e.spans, start, end)
        e.observed.update(ids)
        # 本块饱和只扣除对应波形时长。单独保留实际开启的坏道屏蔽状态。
        invalid = info.masked if info is not None else ()
        e.masked.difference_update(ids)
        if info is not None:
            e.abnormal.update(info.abnormal)
            e.persistent_faults.update(info.persistent_faults)
            e.masked.update(info.masked_bad_channels)
            e.rail_counts.update(info.saturated)
            if not e.references or e.references[-1][1] != info.reference:
                e.references.append((start, info.reference))
            if not e.harmonics or e.harmonics[-1][1] != info.harmonics:
                e.harmonics.append((start, info.harmonics))
        cuts = _excluded_spans(info)
        if info is not None:
            e.warmup_remaining = info.warmup_remaining
            if info.wide_channels is not None:
                layout = (tuple(ids), info.wide_channels)
                if not e.voltage_inputs or e.voltage_inputs[-1][1:] != layout:
                    e.voltage_inputs.append((start, *layout))
            for w in info.intervals:
                key = (w.reason, w.channel_index, w.excluded)
                _extend(e.windows.setdefault(key, []), w.start_sample, w.end_sample)
                if w.excluded:
                    if w.reason == "共模":
                        e.suppressed_count = len(e.windows[key])
                        e.suppressed_samples += w.end_sample - w.start_sample
        valid: dict[int, list[Span]] = {}
        entire = [(start, end)]
        for ch, row in zip(ids, block.samples_uv):
            # GUI 已换道时，仍在途的旧布局只延长历史记录，不让该道重回活跃榜。
            if self._selection is not None and ch not in self._selection:
                e.stopped[ch] = end
            else:
                e.stopped.pop(ch, None)
            if ch not in e.coverage:
                e.coverage[ch] = Exposure(e.start, self.fs)
            if ch in invalid:
                continue
            # 阈值用于检测和追溯放弃峰；电压质量和峰统计只用有效时段。
            threshold = (thresholds or {}).get(ch, -50.0)
            trace = e.traces[ch]
            if not trace.history or trace.history[-1][1] != threshold:
                trace.history.append((start, threshold))
            pieces = _pieces(ch, start, end, cuts) if cuts else entire
            if pieces:
                valid[ch] = pieces
            for a, b in pieces:
                e.coverage[ch].extend(a, b)
                if not prepared or ch not in prepared:
                    trace.append(
                        a, row if pieces is entire else row[a-start:b-start], threshold, self.fs
                    )
        # 时钟有效时长用各道并集。发放率分母和整窗仍逐道计算。
        if valid:
            if not cuts:
                e.valid_samples += end - start
            else:
                left = start
                for a, b in sorted(chain.from_iterable(valid.values())):
                    e.valid_samples += max(0, b - max(left, a))
                    left = max(left, b)
        for members, exposure in e.unions.items():
            if not cuts:
                if not valid.keys().isdisjoint(members):
                    exposure.extend(start, end)
            else:
                for a, b in sorted(span for i in members for span in valid.get(i, ())):
                    exposure.extend(a, b)
        if e.ahead:
            self._settle_ahead()

    def _discard_peak(self, ch: int, sample: int, reason: str) -> None:
        # 只放弃一个峰，不扣除已分析电压的时长，也不虚增跳过的批数。
        e = self.current
        e.input_peaks += 1
        cause = e.exclusion(ch, sample)
        if cause:
            reason = f"明确放弃（{cause}）"
            if cause == "共模":
                e.suppressed_peaks += 1
        e.discards.append(Discard(sample, ch, reason))
        detail = f"{self.names[ch]} 样点 {sample} {reason}"
        e.skips.append(Skip(0, e.end, e.end, 1, detail))

    def _settle_ahead(self, *, seal: bool = False) -> None:
        e = self.current
        ahead, e.ahead = e.ahead, []
        for snip, template, single in sorted(ahead, key=lambda item: item[0].timestamp):
            ch, sample = int(snip.channel_index), int(snip.timestamp)
            spans = e.coverage[ch].spans if ch in e.coverage else ()
            if sample >= e.end and not seal:
                e.ahead.append((snip, template, single))
            elif any(a <= sample < b for a, b in reversed(spans)):
                accepted = self.record_snippets([snip], [template], single=single)
                if not single:
                    e.settled.extend(accepted)
            elif not single:
                self._discard_peak(ch, sample, "预读谷底未获有效波形确认")

    def _group(self, ch: int, template: int | None, joint: bool) -> _Group:
        e = self.current
        times = {(ch,): PeakCounts(e.coverage[ch])}
        if joint:
            others = [i for i in e.layout.members(ch, len(self.names)) if i != ch]
            for n in range(1, len(others) + 1):
                for subset in combinations(others, n):
                    ids = tuple(sorted((ch, *subset)))
                    if ids not in e.unions:
                        merged = Exposure(e.start or 0, self.fs)
                        for a, b in sorted(
                            span for i in ids if i in e.coverage for span in e.coverage[i].spans
                        ):
                            merged.extend(a, b)
                        e.unions[ids] = merged
                    times[ids] = PeakCounts(e.unions[ids])
        return _Group(template, times)

    def record_snippets(
        self,
        snippets: Sequence[SpikeSnippet],
        template_channels: Sequence[int | None] | None,
        *,
        single: bool = False,
    ) -> list[SpikeSnippet]:
        """Save source electrodes, template electrodes and waveform sums before reset."""
        e = self.current
        events = e.single_events if single else e.events
        table = e.single if single else e.main
        sums, groups = table.sums, table.groups
        joint = not single and e.joint
        confirmed = []
        for i, s in enumerate(snippets):
            ch, uid = int(s.channel_index), int(s.unit_id)
            template = None if template_channels is None else template_channels[i]
            if e.start is not None and s.timestamp >= e.end:
                # 整个峰一同等待，事件、组数和相邻间隔不能先后入账。
                e.ahead.append((s, template, single))
                continue
            if e.exclusion(ch, int(s.timestamp)):
                if not single:
                    self._discard_peak(ch, int(s.timestamp), "")
                continue
            confirmed.append(s)
            reason = "" if uid else getattr(s, "u0_reason", "") or "算法未说明"
            events.append(Event("local", int(s.timestamp), ch, uid, template, reason))
            if ch not in e.coverage:
                e.coverage[ch] = Exposure(e.start or 0, self.fs)
            if not single:
                e.input_peaks += 1
                e.local[ch] += 1
                if not uid:
                    e.unassigned[ch] += 1
                    e.u0[ch, reason] += 1
                if ch not in e.channel_times:
                    e.channel_times[ch] = PeakCounts(e.coverage[ch])
            if uid > 0:
                key = e.group_key(ch, uid, joint)
                if key not in groups:
                    groups[key] = self._group(ch, template, joint)
                groups[key].add_channel(ch)
                table.changed.add(key)
                if (ch, uid) not in sums:
                    sums[ch, uid] = np.zeros_like(s.waveform_uv, dtype=float)
                sums[ch, uid] += s.waveform_uv
        # 导出保留提交顺序。仅按批内时间顺序累计相邻间隔。
        for s in sorted(confirmed, key=lambda v: v.timestamp):
            ch, uid, ts = int(s.channel_index), int(s.unit_id), int(s.timestamp)
            if not single:
                e.channel_times[ch].add(ts)
            if uid > 0:
                for counts in groups[e.group_key(ch, uid, joint)].times.values():
                    counts.add(ts)
        return confirmed

    def _defer(self, rows: list[PendingEvent]) -> None:
        # 长时间只有 5002 时，按块记最早时钟与样点，电压尚未赶上就不读回。
        earliest = min((r.clock_id, r.timestamp_sample) for r in rows)
        for row in rows:
            self._overflow.append(row)
        self._deferred.append((earliest, self._overflow.cut(seal=True)))

    def record_events(self, events: Sequence[tuple[int | None, SpikeEvent]]) -> int:
        """Match delayed events, returning only the latest timestamp for the live window."""
        e = self.current
        self._latest_match = 0
        if self._deferred and e.start is not None:
            deferred, self._deferred = self._deferred, []
            for earliest, batch in deferred:
                if earliest >= (e.clock_id, e.end):
                    self._deferred.append((earliest, batch))
                else:
                    remaining = self._match(batch)
                    if remaining:
                        self._defer(remaining)
        if self._waiting and e.start is not None:
            self._waiting = self._match(self._waiting)
        if events:
            arrivals = [
                PendingEvent(clock, s.timestamp, s.channel_index, s.spike_id, "等待波形")
                for clock, s in events
            ]
            self._waiting.extend(self._match(arrivals, new=True))
            while len(self._waiting) >= 8192:
                self._defer(self._waiting[:4096])
                del self._waiting[:4096]
        return self._latest_match

    def _match(
        self, batch: Sequence[PendingEvent], *, new: bool = False
    ) -> list[PendingEvent]:
        e = self.current
        waiting = []
        for row in batch:
            clock, ts, ch, uid, _ = row
            if clock is None:
                self._pending.append(row._replace(reason="时钟归属不明"))
            elif clock < e.clock_id or (
                clock == e.clock_id and e.start is not None and ts < e.start
            ):
                self._pending.append(row._replace(reason="已封存或早于本段"))
            elif clock > e.clock_id or e.start is None or ts >= e.end:
                waiting.append(row)
            elif self._write_edges and bisect_right(self._write_edges, (clock, ts)) % 2:
                self._pending.append(row._replace(reason="阈值写入过渡"))
            else:
                e.events.append(Event("rhx", ts, ch, uid, None))
                e.rhx[ch] += 1
                self._latest_match = max(self._latest_match, ts)
                if not new:
                    self._unmatched[ch] -= 1
                continue
            if new:
                self._unmatched[ch] += 1
        return waiting

    def _channels(self) -> tuple[ChannelSummary, ...]:
        e = self.current
        violations, pairs = e.main.violations, e.main.pairs
        result = []
        for ch, kind in self.classes.items():
            spans = e.coverage.get(ch)
            samples = spans.samples if spans else 0
            t = e.channel_times[ch].result() if ch in e.channel_times else None
            valid = spans.valid if spans else 0
            event_samples, event_status = self._event_duration(ch)
            if ch in e.stopped:
                status = "已停止计算"
            elif ch not in e.observed:
                status = "未观察"
            elif ch in e.masked:
                status = "已屏蔽"
            elif not samples:
                status = "预热" if e.warmup_remaining and ch not in e.rail_counts else "已屏蔽"
            else:
                status = "观察中" if e.local[ch] else "无事件"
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
                    e.local[ch],
                    e.unassigned[ch],
                    samples,
                    t.local_rate_hz if t else (0.0 if samples else None),
                    t.occupied_windows if t else 0,
                    valid,
                    t.occupancy_2ms if t else (0.0 if valid else None),
                    violations[ch],
                    pairs[ch],
                    violations[ch] / pairs[ch] if pairs[ch] else None,
                    e.rhx[ch],
                    event_samples,
                    e.rhx[ch] * self.fs / event_samples if event_samples else None,
                    event_status,
                    kind == "normal" and ch not in e.persistent_faults,
                    _ThresholdCut(trace.history, len(trace.history))
                    if (trace := e.traces.get(ch)) is not None else (),
                )
            )
        return tuple(result)

    def _capture(self, sealed: bool) -> EpochSnapshot:
        e = self.current
        joint = e.joint
        e.main.refresh()
        e.single.refresh()
        coverage = {(ch,): (v.samples, v.valid) for ch, v in e.coverage.items()}
        coverage.update({ids: (v.samples, v.valid) for ids, v in e.unions.items()})
        # 封存会立即生成全部单元行，实时读数只需固定当前窗口，耗时的分级在锁外读行时算。
        traces = {ch: t for ch, t in e.traces.items() if t.chunks}
        if not sealed and (e.main.facts or e.single.facts):
            traces = {ch: trace.capture() for ch, trace in traces.items()}
        measurements = _Measurements(traces, self.fs)
        thresholds = {ch: trace.history[-1][1] for ch, trace in e.traces.items()}
        bad = {ch for ch, kind in self.classes.items() if kind in ("short", "open")}

        def units(table: _Groups) -> Sequence[UnitSummary]:
            if not table.facts:
                return ()
            rows = _UnitRows(
                MappingProxyType(table.facts), coverage, measurements, thresholds,
                bad | e.persistent_faults, self.fs,
            )
            if sealed:
                return tuple(rows)
            table.readers[id(rows)] = rows
            return rows

        return EpochSnapshot(
            len(self._sealed),
            e.algorithm,
            e.reason,
            e.clock_id,
            e.replay_pass,
            e.start if e.start is not None else e.end,
            e.end,
            tuple(e.spans),
            tuple((ch, tuple(v.spans)) for ch, v in sorted(e.coverage.items())),
            e.events.cut(sealed),
            units(e.main),
            tuple(e.skips),
            e.skipped_batches,
            e.input_peaks,
            tuple(sorted(e.losses.items())),
            sealed,
            self._channels(),
            tuple(e.references),
            tuple(e.harmonics),
            ("构型映射表" if e.layout.groups else "按编号相邻假定") if joint else "单通道独立",
            e.single_events.cut(sealed),
            units(e.single),
            self.fs,
            self.active_group_count(),
            e.layout,
            e.settings,
            tuple((ch, reason, n) for (ch, reason), n in e.u0.items()),
            tuple(
                Interval(kind, ch, a, b, excluded)
                for (kind, ch, excluded), spans in e.windows.items() for a, b in spans
            ),
            tuple(e.discards), e.warmup_remaining, e.suppressed_count,
            e.suppressed_samples, e.suppressed_peaks,
            tuple(e.voltage_inputs), e.valid_samples, e.rhx_lag,
        )

    def new_epoch(
        self,
        algorithm: str,
        reason: str,
        clock_id: int | None = None,
        replay_pass: int | None = None,
        layout: ChannelLayout | None = None,
        crossings: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Seal before evicting traces. Empty control changes do not invent sample ranges."""
        e = self.current
        if e.start is not None or e.events or any(e.losses.values()):
            for ch, sample in crossings:
                self._discard_peak(ch, sample, "换段时峰后窗不足，放弃越线")
            if e.ahead:
                self._settle_ahead(seal=True)
            self._sealed.append(self._capture(sealed=True))
        self.current = _Epoch(
            algorithm,
            reason,
            e.events,
            e.single_events,
            e.clock_id if clock_id is None else clock_id,
            e.replay_pass if replay_pass is None else replay_pass,
            layout=layout if layout is not None else e.layout,
        )
        if reason in ("stop", "end"):
            for r in chain(*(batch for _, batch in self._deferred), self._waiting):
                self._pending.append(r._replace(reason="结束时未匹配波形"))
            self._deferred.clear()
            self._waiting.clear()
            self._pending.flush()
            self._writer.finish()

    def display_epoch(self) -> EpochSnapshot | None:
        """Capture just the live counters or reuse the final sealed result."""
        if self.current.start is None:
            return self.displayed_result()
        return self._capture(sealed=False)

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
            self._pending.cut(
                extra=(*(batch for _, batch in self._deferred), tuple(self._waiting))
            ),
            tuple(ch for ch, n in self._unmatched.items() if n),
            self.source,
        )
