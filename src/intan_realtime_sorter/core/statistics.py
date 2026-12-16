"""Sample-clock statistics independent of rendering and display decimation."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import welch

from ..sorting.quality import UnitQualityMetrics, compute_unit_quality_metrics
from .types import ChannelConfig, SpikeEvent, SpikeSnippet, WaveformBlock


def _spectrum(x: np.ndarray, fs: float) -> dict:
    n = min(round(fs), x.shape[-1])
    if n < 2:
        return {k: np.empty(0) for k in ("frequency_hz", "power", "db")}
    f, p = welch(x.astype(float), fs=fs, window="hann", nperseg=n, noverlap=n // 2)
    p = np.median(np.atleast_2d(p), axis=0)
    return {"frequency_hz": f, "power": p, "db": 10 * np.log10(np.maximum(p, 1e-30))}


def compute_voltage_psd(trace_uv: np.ndarray, sample_rate: float) -> dict:
    """Welch voltage density in µV²/Hz, median across rows, ±4 Hz odd-line bands."""
    result = _spectrum(np.asarray(trace_uv), sample_rate)
    f, p = result["frequency_hz"], result["power"]
    if np.shape(trace_uv)[-1] < round(sample_rate):
        return dict(result, harmonics=[], harmonic_fraction=None)
    band = (f >= 300) & (f <= 3000)
    marks = []
    lines = np.zeros_like(band)
    for center in range(350, 3000, 100):
        idx = np.flatnonzero(abs(f - center) <= 4)
        if len(idx):
            lines[idx] = True
            i = idx[p[idx].argmax()]
            marks.append((float(f[i]), float(p[i])))
    total = p[band].sum()
    return dict(
        result, harmonics=marks, harmonic_fraction=float(p[lines].sum() / total) if total else 0.0
    )


def compute_event_rhythm_psd(timestamps_sample: Sequence[int], sample_rate: float) -> dict:
    """Estimate the spectrum of mean-centered 1 ms binned event rates in Hz."""
    ts = np.asarray(timestamps_sample, np.int64)
    if not ts.size:
        return _spectrum(np.empty(0), 1000)
    # 先裁最近 60 秒再做整数减法，避免跨度异常时溢出或分配巨型直方图。
    fs = round(sample_rate)
    ts = ts[ts > int(ts.max()) - 60 * fs]
    idx = (ts - ts.min()) * 1000 // fs
    rate = np.bincount(idx, minlength=1000) * 1000.0
    return _spectrum(rate - rate.mean(), 1000)


@dataclass(frozen=True)
class ChannelSummary:
    channel_index: int
    native_name: str
    port: str
    impedance_magnitude_ohm: float | None
    impedance_phase_deg: float | None
    health: str
    noise_sigma_uv: float | None
    harmonic_fraction: float | None
    rhx_count: int
    local_count: int
    rhx_rate_hz: float | None
    local_rate_hz: float | None
    software_groups: int
    sua_count: int
    subscribed: bool
    effective_samples: int
    occupied_windows: int
    valid_windows: int
    occupancy_2ms: float | None


@dataclass(frozen=True)
class UnitSummary:
    channel_index: int
    unit_id: int
    metrics: UnitQualityMetrics


@dataclass
class _Epoch:
    epoch_id: int
    algorithm: str
    spans: list = field(default_factory=list)
    coverage: dict = field(default_factory=lambda: defaultdict(list))
    events: list = field(default_factory=list)
    sums: dict = field(default_factory=dict)
    health: dict = field(default_factory=dict)
    saturated_samples: Counter = field(default_factory=Counter)
    total_samples: Counter = field(default_factory=Counter)
    local_counts: Counter = field(default_factory=Counter)
    subscribed: set = field(default_factory=set)
    visible: set = field(default_factory=set)
    observed: set = field(default_factory=set)
    suppressed: int = 0
    thresholds: dict = field(default_factory=dict)
    traces: deque = field(default_factory=deque)


def _extend(spans: list, start: int, end: int) -> None:
    if spans and spans[-1][1] == start:
        spans[-1] = (spans[-1][0], end)
    else:
        spans.append((start, end))


def _duration(spans: list) -> int:
    return sum(b - a for a, b in spans)


class SessionStatisticsEngine:
    """Append samples and events under the owner's lock, snapshot by epoch."""

    def __init__(
        self,
        sample_rate: float,
        channels: Sequence[ChannelConfig],
        session_id: int = 1,
        epoch_id: int = 0,
        impedances: dict | None = None,
        algorithm: str = "",
    ) -> None:
        self.fs = round(sample_rate)
        self.channels = list(channels)
        self.session_id = session_id
        self.impedances = impedances or {}
        self.epochs = [_Epoch(epoch_id, algorithm)]

    @property
    def current(self) -> _Epoch:
        """Return the active segment for the single writer."""
        return self.epochs[-1]

    def new_epoch(self, algorithm: str) -> None:
        """Seal the previous segment without carrying over labels or exposure."""
        old = self.current
        old.traces.clear()
        self.epochs.append(
            _Epoch(
                old.epoch_id + 1,
                algorithm,
                subscribed=old.subscribed.copy(),
                visible=old.visible.copy(),
                thresholds=old.thresholds.copy(),
            )
        )

    def set_coverage(self, subscribed: Sequence[int], visible: Sequence[int]) -> None:
        """Update display and subscription counts without changing measured exposure."""
        self.current.subscribed = set(subscribed)
        self.current.visible = set(visible)

    def record_block(self, block: WaveformBlock, health: dict | None = None) -> None:
        """Register contiguous available samples. Missing ranges never add exposure."""
        e = self.current
        start = block.timestamp_start
        end = start + block.samples_uv.shape[1]
        if e.spans and start < e.spans[-1][1]:
            raise ValueError("时间戳回退，需先切换分选段")
        gap = bool(e.spans and start > e.spans[-1][1])
        if gap:
            e.traces.clear()
        _extend(e.spans, start, end)
        if health:
            e.health.update(health)
        for row, ch in enumerate(block.channel_indices.tolist()):
            e.observed.add(ch)
            e.total_samples[ch] += end - start
            h = health.get(ch) if health else None
            saturated = h.saturated_samples if h else None
            if saturated is None:
                saturated = int(np.count_nonzero(np.abs(block.samples_uv[row]) >= 6000))
                if h and h.saturated and not saturated:
                    saturated = end - start
            e.saturated_samples[ch] += saturated
            if not (health and health[ch].masked):
                _extend(e.coverage[ch], start, end)
        e.traces.append(block)
        while len(e.traces) > 1 and e.traces[1].timestamp_start <= end - 2 * self.fs:
            e.traces.popleft()

    def record_events(self, events: Sequence[SpikeEvent]) -> None:
        """Append sparse full-array RHX events separately from local candidates."""
        self.current.events.extend(
            ("rhx", s.timestamp, s.channel_index, s.spike_id) for s in events
        )

    def record_snippets(self, snippets: Sequence[SpikeSnippet]) -> None:
        """Retain event keys and running waveform sums, including U0 events."""
        e = self.current
        for s in snippets:
            ch, u = s.channel_index, s.unit_id
            e.local_counts[ch] += 1
            e.events.append(("local", s.timestamp, ch, u))
            if u > 0:
                if (ch, u) not in e.sums:
                    e.sums[ch, u] = np.zeros_like(s.waveform_uv, dtype=float)
                e.sums[ch, u] += s.waveform_uv

    def traces(self, epoch: int = -1) -> dict[int, np.ndarray]:
        """Copy up to two seconds of the latest uninterrupted channel layout."""
        chunks = defaultdict(list)
        for b in reversed(self.epochs[epoch].traces):
            ids = b.channel_indices.tolist()
            if chunks and ids != list(chunks):
                break
            for ch, row in zip(ids, b.samples_uv):
                chunks[ch].append(row)
        return {ch: np.concatenate(rows[::-1])[-2 * self.fs :] for ch, rows in chunks.items()}

    def snapshot(self, epoch: int = -1) -> dict:
        """Compute detached tables and ratios for one segment."""
        from ..sorting.preprocessing import classify_channel_impedance

        e = self.epochs[epoch]
        start = e.spans[0][0] if e.spans else 0
        end = e.spans[-1][1] if e.spans else start
        gaps = [(a[1], b[0]) for a, b in zip(e.spans, e.spans[1:])]
        duration = _duration(e.spans)
        local = defaultdict(list)
        counts = Counter()
        groups = defaultdict(list)
        for kind, t, ch, u in e.events:
            if kind == "rhx":
                counts[ch] += 1
            else:
                local[ch].append(t)
                if u > 0:
                    groups[ch, u].append(t)
        traces = self.traces(epoch)
        by_ch = defaultdict(list)
        for (ch, uid), times in groups.items():
            by_ch[ch].append((uid, times))
        channels = []
        units = []
        grades = Counter()
        good = set()
        for config in self.channels:
            ch = config.channel_index
            spans = e.coverage.get(ch, [])
            samples = _duration(spans)
            ranges = [
                (((a - start) * 500 + self.fs - 1) // self.fs, (b - start) * 500 // self.fs)
                for a, b in spans
            ]
            valid = sum(max(0, b - a) for a, b in ranges)
            bins = np.unique((np.asarray(local[ch], np.int64) - start) * 500 // self.fs)
            occupied = sum(
                int(np.searchsorted(bins, b) - np.searchsorted(bins, a)) for a, b in ranges if b > a
            )
            mag, phase = self.impedances.get(ch, (None, None))
            h = e.health.get(ch)
            state = classify_channel_impedance(mag or 0, phase or 0)
            if e.saturated_samples[ch] * 100 > e.total_samples[ch]:
                state = "saturated"
            elif h and h.abnormal_noise and state not in ("open", "short"):
                state = "abnormal_noise"
            if state in ("normal", "untested") and ch in e.observed:
                good.add(ch)
            x = traces.get(ch)
            sigma = h.sigma_uv if h else None
            fraction = (
                compute_voltage_psd(x, self.fs)["harmonic_fraction"]
                if x is not None and samples > 0
                else None
            )
            sua = 0
            for uid, times in by_ch[ch]:
                m = compute_unit_quality_metrics(
                    times,
                    e.sums[ch, uid] / len(times),
                    self.fs,
                    sigma or np.nan,
                    samples / self.fs,
                    trace_uv=x,
                    threshold_uv=e.thresholds.get(ch, config.threshold_uv),
                    bad_channel=ch not in good,
                )
                units.append(UnitSummary(ch, uid, m))
                grades[m.grade_code] += 1
                sua += int(m.grade_code == "SUA")
            channels.append(
                ChannelSummary(
                    ch,
                    config.native_name,
                    config.port,
                    mag,
                    phase,
                    state,
                    sigma,
                    fraction,
                    counts[ch],
                    len(local[ch]),
                    counts[ch] * self.fs / duration if duration else None,
                    len(local[ch]) * self.fs / samples if samples else None,
                    len(by_ch[ch]),
                    sua,
                    ch in e.subscribed,
                    samples,
                    occupied,
                    valid,
                    occupied / valid if valid else None,
                )
            )
        occupied = sum(c.occupied_windows for c in channels)
        valid = sum(c.valid_windows for c in channels)
        n = sum(c.local_count for c in channels)
        exposure = sum(c.effective_samples for c in channels)
        summary = dict(
            session_id=self.session_id,
            epoch_id=e.epoch_id,
            algorithm=e.algorithm,
            sample_rate_hz=self.fs,
            start_sample=start,
            end_sample=end,
            effective_samples=duration,
            recognized=len(channels),
            with_data=len(e.observed | set(counts)),
            usable=len(good),
            sorting=len(set(e.coverage) & e.subscribed),
            subscribed=len(e.subscribed),
            visible=len(e.visible),
            rhx_events=sum(counts.values()),
            local_candidates=n,
            unassigned=n - sum(map(len, groups.values())),
            software_groups=len(groups),
            sua=grades["SUA"],
            mua=grades["MUA"],
            noise=grades["NOISE"],
            suppressed_artifacts=e.suppressed,
            occupied_windows=occupied,
            valid_windows=valid,
            occupancy_2ms=occupied / valid if valid else None,
            channel_samples=exposure,
            **self._rates(n, duration, exposure),
        )
        trend = self.rate_trend(epoch)
        return dict(
            summary=summary,
            channels=channels,
            units=units,
            events=list(e.events),
            gaps=gaps,
            trend=trend,
            histogram=dict(Counter(c.software_groups for c in channels if c.effective_samples)),
            coverage={ch: list(spans) for ch, spans in e.coverage.items()},
        )

    def _rates(self, count: int, duration: int, exposure: int) -> dict:
        total = count * self.fs / duration if duration else None
        return dict(
            rate_hz=total,  # 兼容旧导出，始终指全部观察道合计。
            total_rate_hz=total,
            mean_channel_rate_hz=count * self.fs / exposure if exposure else None,
        )

    def rate_trend(self, epoch: int = -1) -> list[dict]:
        """Count by trough time, including candidates delivered after a block boundary."""
        e = self.epochs[epoch]
        times = np.sort(
            np.fromiter((t for source, t, _, _ in e.events if source == "local"), np.int64)
        )
        points = deque(maxlen=3600)
        # 按每道实际覆盖的时间积分，换道或屏蔽只影响相交的秒窗。
        spans = sorted(span for intervals in e.coverage.values() for span in intervals)
        active = []
        cursor = 0
        for i, (a, b) in enumerate(e.spans):
            for lo in range(a, b, self.fs):
                hi = min(b, lo + self.fs)
                count = int(np.searchsorted(times, hi) - np.searchsorted(times, lo))
                while cursor < len(spans) and spans[cursor][0] < hi:
                    active.append(spans[cursor])
                    cursor += 1
                active = [(x, y) for x, y in active if y > lo]
                exposure = sum(min(y, hi) - max(x, lo) for x, y in active)
                points.append(
                    dict(
                        epoch_id=e.epoch_id,
                        start_sample=lo,
                        end_sample=hi,
                        **self._rates(count, hi - lo, exposure),
                        gap_after=hi == b and i + 1 < len(e.spans),
                    )
                )
        return list(points)

    def session_summary(self, summaries: list[dict] | None = None) -> dict:
        """Aggregate complete exposure across epochs, keeping unit identities separate."""
        if summaries is None:
            summaries = [self.snapshot(i)["summary"] for i in range(len(self.epochs))]
        total = {
            key: sum(row[key] for row in summaries)
            for key in (
                "effective_samples",
                "channel_samples",
                "local_candidates",
                "unassigned",
                "rhx_events",
                "software_groups",
                "sua",
                "mua",
                "noise",
                "suppressed_artifacts",
                "occupied_windows",
                "valid_windows",
            )
        }
        samples = total["effective_samples"]
        valid = total["valid_windows"]
        return dict(
            total,
            session_id=self.session_id,
            epochs=len(self.epochs),
            recognized=len(self.channels),
            with_data=len(
                set().union(
                    *(e.observed for e in self.epochs),
                    {ch for e in self.epochs for kind, _, ch, _ in e.events if kind == "rhx"},
                )
            ),
            usable=summaries[-1]["usable"],
            sorting=summaries[-1]["sorting"],
            visible=len(self.current.visible),
            subscribed=len(self.current.subscribed),
            **self._rates(total["local_candidates"], samples, total["channel_samples"]),
            occupancy_2ms=total["occupied_windows"] / valid if valid else None,
        )
