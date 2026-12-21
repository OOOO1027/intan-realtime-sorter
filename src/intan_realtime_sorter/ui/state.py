"""UI 状态存储、通道筛选/Top-N 逻辑与 NaN 波形拼接（零 Qt 依赖纯 Python 层）。"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.channel_map import MAP_COLUMNS, ChannelLayout
from ..core.statistics import EpochSnapshot, SessionSnapshot, SessionStatisticsEngine
from ..core.types import (
    AcquisitionMetadata,
    ChannelConfig,
    SpikeEvent,
    SpikeSnippet,
    UnitTemplate,
    WaveformBlock,
)
from ..sorting.preprocessing import ProcessedBlock

MAX_WAVEFORMS_PER_CHANNEL = 100
MAX_DETAIL_SNIPPETS = 600
MAX_RASTER_EVENTS = 20000
MAX_DISPLAY_UNITS = 6

_PORT_NAME_RE = re.compile(r"^(?:port[\s\-_]*)?([A-Za-z])$", re.IGNORECASE)
_NATIVE_NAME_RE = re.compile(r"^([A-Za-z])[\-_]?(\d+)$")
_RANGE_RE = re.compile(r"^(\d+)\s*(?:-|\.\.)\s*(\d+)$")


def format_raster_unit_label(channel_index: int, unit_id: int) -> str:
    """格式化 Raster Y 轴单元标签，如 Ch00-U1 或 Ch142-U2。"""
    prefix = f"Ch{channel_index:02d}"
    if unit_id <= 0:
        return f"{prefix}-Raw"
    return f"{prefix}-U{unit_id}"


def parse_channel_query_with_warnings(
    query: str,
    channels: Sequence[ChannelConfig],
    max_select: int | None = None,
) -> tuple[list[int], list[str]]:
    """解析通道筛选条件并优雅忽略越界通道，返回 ``(有效通道列表, 被忽略的越界描述)``。"""
    if not channels:
        raise ValueError("尚未加载通道元数据，无法解析通道筛选条件")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("请输入通道号或通道名称（如 0, 5, 17, 31 或 A-005, A-017）")

    normalized = re.sub(r"\bport\s+([A-Za-z])\b", r"port-\1", cleaned, flags=re.IGNORECASE)
    raw_tokens = [tok.strip() for tok in re.split(r"[,，;；\s]+", normalized) if tok.strip()]
    if not raw_tokens:
        raise ValueError("请输入有效的通道号或通道名称")

    num_channels = len(channels)
    exact_name_map: dict[str, int] = {
        ch.native_name.strip().lower(): ch.channel_index for ch in channels
    }
    canon_name_map: dict[tuple[str, int], int] = {}
    port_map: dict[str, list[int]] = defaultdict(list)
    for ch in channels:
        port_key = ch.port.strip().upper()
        port_map[port_key].append(ch.channel_index)
        match = _NATIVE_NAME_RE.match(ch.native_name.strip())
        if match:
            canon_name_map[(match.group(1).upper(), int(match.group(2)))] = ch.channel_index

    selected: list[int] = []
    seen: set[int] = set()
    ignored: list[str] = []

    def _add(idx: int) -> None:
        if idx not in seen:
            seen.add(idx)
            selected.append(idx)

    for token in raw_tokens:
        low = token.lower()
        if low in exact_name_map:
            _add(exact_name_map[low])
            continue

        if token.isdigit():
            idx = int(token)
            if 0 <= idx < num_channels:
                _add(idx)
            else:
                ignored.append(token)
            continue

        range_match = _RANGE_RE.match(token)
        if range_match:
            start_idx = int(range_match.group(1))
            end_idx = int(range_match.group(2))
            if start_idx > end_idx:
                raise ValueError(f"通道区间 {token} 起止顺序无效")
            clamped_start = max(0, start_idx)
            clamped_end = min(num_channels - 1, end_idx)
            if clamped_start > clamped_end:
                ignored.append(token)
                continue
            if clamped_start != start_idx or clamped_end != end_idx:
                ignored.append(f"{token}→{clamped_start}..{clamped_end}")
            for idx in range(clamped_start, clamped_end + 1):
                _add(idx)
            continue

        native_match = _NATIVE_NAME_RE.match(token)
        if native_match:
            key = (native_match.group(1).upper(), int(native_match.group(2)))
            if key in canon_name_map:
                _add(canon_name_map[key])
            else:
                ignored.append(token)
            continue

        port_match = _PORT_NAME_RE.match(token)
        if port_match:
            port_letter = port_match.group(1).upper()
            port_channels = port_map.get(port_letter)
            if not port_channels:
                ignored.append(token)
                continue
            limit = max_select if max_select is not None else 32
            for idx in port_channels[:limit]:
                _add(idx)
            continue

        raise ValueError(f"无法识别的通道标识：{token}")

    if not selected:
        raise ValueError(
            f"所选通道全部超出当前范围 [0, {num_channels - 1}]：{', '.join(ignored)}"
        )

    if max_select is not None and max_select > 0:
        return selected[:max_select], ignored
    return selected, ignored


def parse_channel_query(
    query: str,
    channels: Sequence[ChannelConfig],
    max_select: int | None = None,
) -> list[int]:
    """解析通道号、通道区间、原生通道名或 Port 简写为去重有序的通道索引列表（严格校验越界）。"""
    if not channels:
        raise ValueError("尚未加载通道元数据，无法解析通道筛选条件")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("请输入通道号或通道名称（如 0, 5, 33, 142 或 A-005, B-012）")

    normalized = re.sub(r"\bport\s+([A-Za-z])\b", r"port-\1", cleaned, flags=re.IGNORECASE)
    raw_tokens = [tok.strip() for tok in re.split(r"[,，;；\s]+", normalized) if tok.strip()]
    if not raw_tokens:
        raise ValueError("请输入有效的通道号或通道名称")

    num_channels = len(channels)
    exact_name_map: dict[str, int] = {
        ch.native_name.strip().lower(): ch.channel_index for ch in channels
    }
    canon_name_map: dict[tuple[str, int], int] = {}
    port_map: dict[str, list[int]] = defaultdict(list)
    for ch in channels:
        port_key = ch.port.strip().upper()
        port_map[port_key].append(ch.channel_index)
        match = _NATIVE_NAME_RE.match(ch.native_name.strip())
        if match:
            canon_name_map[(match.group(1).upper(), int(match.group(2)))] = ch.channel_index

    selected: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if idx not in seen:
            seen.add(idx)
            selected.append(idx)

    for token in raw_tokens:
        low = token.lower()
        if low in exact_name_map:
            _add(exact_name_map[low])
            continue

        if token.isdigit():
            idx = int(token)
            if idx < 0 or idx >= num_channels:
                raise ValueError(f"通道索引 {idx} 超出范围 [0, {num_channels - 1}]")
            _add(idx)
            continue

        range_match = _RANGE_RE.match(token)
        if range_match:
            start_idx = int(range_match.group(1))
            end_idx = int(range_match.group(2))
            if start_idx > end_idx:
                raise ValueError(f"通道区间 {token} 起止顺序无效")
            if start_idx < 0 or end_idx >= num_channels:
                raise ValueError(f"通道区间 {token} 超出范围 [0, {num_channels - 1}]")
            for idx in range(start_idx, end_idx + 1):
                _add(idx)
            continue

        native_match = _NATIVE_NAME_RE.match(token)
        if native_match:
            key = (native_match.group(1).upper(), int(native_match.group(2)))
            if key in canon_name_map:
                _add(canon_name_map[key])
                continue

        port_match = _PORT_NAME_RE.match(token)
        if port_match:
            port_letter = port_match.group(1).upper()
            port_channels = port_map.get(port_letter)
            if not port_channels:
                raise ValueError(f"未找到 Port {port_letter} 对应的通道")
            limit = max_select if max_select is not None else 32
            for idx in port_channels[:limit]:
                _add(idx)
            continue

        raise ValueError(f"无法识别的通道标识：{token}")

    if max_select is not None and max_select > 0:
        return selected[:max_select]
    return selected


def format_firing_rate(rate_hz: float) -> str:
    """Distinguish missing coverage from a measured zero on all channel displays."""
    return f"{rate_hz:.2f} Hz" if np.isfinite(rate_hz) else "未知"


def select_top_active_channels(firing_rates_hz: np.ndarray, top_n: int) -> list[int]:
    """按实时发放率从高到低筛选 Top N 通道（同速率按通道索引升序稳定打破平局）。"""
    if top_n <= 0 or firing_rates_hz.size == 0:
        return []
    count = min(int(top_n), int(firing_rates_hz.size))
    indices = np.arange(firing_rates_hz.size, dtype=np.int64)
    # lexsort 按最后一个键为主键：先排 index 升序，再排 -rate 升序（即 rate 降序）
    order = np.lexsort((indices, -firing_rates_hz))
    return [int(idx) for idx in order[:count]]


def select_sorted_channels(
    templates_by_channel: Mapping[int, Sequence[UnitTemplate]],
    observed_units_by_channel: Mapping[int, set[int]],
    max_count: int,
) -> list[int]:
    """返回已发现神经元单元（存在模板或已观测到 unit_id > 0）的通道索引列表。"""
    if max_count <= 0:
        return []
    matched: set[int] = set()
    for ch_idx, templates in templates_by_channel.items():
        if templates:
            matched.add(int(ch_idx))
    for ch_idx, unit_ids in observed_units_by_channel.items():
        if any(uid > 0 for uid in unit_ids):
            matched.add(int(ch_idx))
    return sorted(matched)[:max_count]


def build_nan_joined_curves(
    waveforms: Sequence[np.ndarray],
    x_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将多条等长波形向量化拼接为带 NaN 分隔的单条 (x, y) 曲线，供 connect='finite' 批量绘制。"""
    if not waveforms or x_axis.size == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty

    expected_len = int(x_axis.shape[0])
    valid_wfs = [
        np.asarray(wf, dtype=np.float32)
        for wf in waveforms
        if isinstance(wf, np.ndarray) and wf.ndim == 1 and wf.shape[0] == expected_len
    ]
    if not valid_wfs:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty

    n_curves = len(valid_wfs)
    stride = expected_len + 1

    y_block = np.full((n_curves, stride), np.nan, dtype=np.float32)
    y_block[:, :expected_len] = np.vstack(valid_wfs)

    x_block = np.full((n_curves, stride), np.nan, dtype=np.float32)
    x_block[:, :expected_len] = np.asarray(x_axis, dtype=np.float32)

    return x_block.reshape(-1), y_block.reshape(-1)


@dataclass(slots=True)
class ChannelRenderSnapshot:
    """单个通道网格小窗的只读渲染快照。"""

    channel_index: int
    version: int
    raw_waveforms: list[np.ndarray]
    unit_waveforms: dict[int, list[np.ndarray]]
    templates: list[UnitTemplate]
    unit_count: int
    sample_rate_hz: float
    result_label: str = ""
    unit_totals: dict[int, int] = field(default_factory=dict)


@dataclass(slots=True)
class ChannelDetailSnapshot:
    """通道详情弹窗所需的特征聚类坐标、模板与历史脉冲时间戳快照。"""

    channel_index: int
    channel_name: str
    sample_rate_hz: float
    firing_rate_hz: float
    templates: list[UnitTemplate]
    feature_coords_by_unit: dict[int, np.ndarray]
    timestamps_by_unit: dict[int, np.ndarray]
    spans: tuple[tuple[int, int], ...]


@dataclass(slots=True)
class RasterSnapshot:
    """多通道联合时间轴 Raster 视图快照。"""

    row_labels: list[str]
    row_unit_ids: list[int]
    x_seconds: np.ndarray
    y_rows: np.ndarray
    point_unit_ids: np.ndarray
    window_start_s: float
    window_end_s: float
    version: int = 0


@dataclass(slots=True)
class FocusedTraceSnapshot:
    """当前聚焦单通道的连续高通波形视图快照。"""

    channel_index: int
    channel_name: str
    sample_rate_hz: float
    samples_uv: np.ndarray
    duration_s: float
    version: int = 0


@dataclass(slots=True)
class StatusSnapshot:
    """底部状态栏及顶部校准进度展示快照。"""

    connected: bool = False
    running: bool = False
    sorter_name: str = "pca_gmm_online"
    sorter_display_name: str = "两阶段在线分选 (PCA + GMM)"
    is_calibrated: bool = False
    calibrating: bool = False
    calib_progress: int = 0
    calib_message: str = "未校准"
    as_of_sample: int | None = None
    clock_id: int = 0
    last_batch_latency_ms: float = 0.0
    avg_batch_latency_ms: float = 0.0
    dropped_count: int = 0
    pending_event_count: int = 0
    active_channel_count: int = 0
    total_channels: int = 1024
    calibrated_channel_count: int = 0
    total_unit_count: int = 0
    calibrated_template_count: int = 0
    suppressed_artifact_count: int = 0
    suppressed_intervals: int = 0
    suppressed_seconds: float = 0.0
    warmup_remaining: int = 0
    last_error: str = ""


class RollingRateTracker:
    """基于滑动时间桶的全通道（1024 通道）脉冲发放率追踪器。"""

    def __init__(
        self,
        num_channels: int = 1024,
        window_seconds: float = 2.0,
        bucket_seconds: float = 0.1,
    ) -> None:
        self._num_channels = max(1, int(num_channels))
        self._bucket_seconds = float(bucket_seconds)
        self._num_buckets = max(1, int(round(window_seconds / bucket_seconds)))
        self._window_seconds = self._num_buckets * self._bucket_seconds
        self._buckets = np.zeros((self._num_buckets, self._num_channels), dtype=np.int32)
        self._last_bucket_idx: int | None = None

    @property
    def num_channels(self) -> int:
        return self._num_channels

    def _advance(self, now_s: float) -> int:
        cur_idx = int(now_s / self._bucket_seconds)
        if self._last_bucket_idx is None:
            self._last_bucket_idx = cur_idx
            return cur_idx
        delta = cur_idx - self._last_bucket_idx
        if delta <= 0:
            return self._last_bucket_idx
        if delta >= self._num_buckets:
            self._buckets.fill(0)
        else:
            for step in range(1, delta + 1):
                slot = (self._last_bucket_idx + step) % self._num_buckets
                self._buckets[slot].fill(0)
        self._last_bucket_idx = cur_idx
        return cur_idx

    def add_events(self, events: Sequence[SpikeEvent], now_s: float | None = None) -> None:
        """批量累加轻量 SpikeEvent 到当前时间桶。"""
        ts = time.monotonic() if now_s is None else float(now_s)
        cur_idx = self._advance(ts)
        if not events:
            return
        slot = cur_idx % self._num_buckets
        ch_indices = np.fromiter(
            (ev.channel_index for ev in events if 0 <= ev.channel_index < self._num_channels),
            dtype=np.intp,
        )
        if ch_indices.size > 0:
            np.add.at(self._buckets[slot], ch_indices, 1)

    def get_rates_hz(self, now_s: float | None = None) -> np.ndarray:
        """返回全通道当前滑动窗口内的实时发放率（Hz，float32）。"""
        ts = time.monotonic() if now_s is None else float(now_s)
        self._advance(ts)
        counts = np.sum(self._buckets, axis=0, dtype=np.float32)
        return (counts / np.float32(self._window_seconds)).astype(np.float32)

    def clear(self) -> None:
        self._buckets.fill(0)
        self._last_bucket_idx = None


@dataclass
class ChannelSnippetBuffer:
    """单通道循环波形缓存，分别保存小窗渲染片段（<=100）与详情弹窗特征历史。"""

    grid_snippets: deque[SpikeSnippet] = field(
        default_factory=lambda: deque(maxlen=MAX_WAVEFORMS_PER_CHANNEL)
    )
    detail_snippets: deque[SpikeSnippet] = field(
        default_factory=lambda: deque(maxlen=MAX_DETAIL_SNIPPETS)
    )
    observed_units: set[int] = field(default_factory=set)
    totals: dict[int, int] = field(default_factory=dict)
    version: int = 0

    def append(self, snippet: SpikeSnippet) -> None:
        self.totals[snippet.unit_id] = self.totals.get(snippet.unit_id, 0) + 1
        self.grid_snippets.append(snippet)
        self.detail_snippets.append(snippet)
        if snippet.unit_id > 0:
            self.observed_units.add(snippet.unit_id)
        self.version += 1

    def clear_sorting_labels(self) -> None:
        """切换算法或重置分选时清空单元标注，只保留原始片段（unit_id=0）。"""
        self.grid_snippets = deque(
            (
                SpikeSnippet(
                    timestamp=s.timestamp,
                    channel_index=s.channel_index,
                    waveform_uv=s.waveform_uv,
                    unit_id=0,
                    feature_coords=None,
                )
                for s in self.grid_snippets
            ),
            maxlen=MAX_WAVEFORMS_PER_CHANNEL,
        )
        self.detail_snippets = deque(
            (
                SpikeSnippet(
                    timestamp=s.timestamp,
                    channel_index=s.channel_index,
                    waveform_uv=s.waveform_uv,
                    unit_id=0,
                    feature_coords=None,
                )
                for s in self.detail_snippets
            ),
            maxlen=MAX_DETAIL_SNIPPETS,
        )
        self.totals = {0: len(self.detail_snippets)}
        self.observed_units.clear()
        self.version += 1


class UIStateStore:
    """采集/分选后台线程与 PySide6 界面刷新定时器之间的线程安全共享状态仓。"""

    def __init__(self, num_channels: int = 1024, sample_rate_hz: float = 30000.0) -> None:
        self._lock = threading.RLock()
        # 串行化电压、阈值和换段写入。界面读快照只拿 _lock。
        self._trace_writer = threading.RLock()
        self._num_channels = num_channels
        self._sample_rate_hz = sample_rate_hz
        self._channels: list[ChannelConfig] = [
            ChannelConfig(
                channel_index=idx,
                native_name=f"{chr(65 + idx // 128)}-{idx % 128:03d}",
                port=chr(65 + idx // 128),
            )
            for idx in range(num_channels)
        ]
        self._active_channels: list[int] = list(range(min(16, num_channels)))
        self._rate_tracker = RollingRateTracker(num_channels=num_channels)
        self._future_arrivals: dict[int, RollingRateTracker] = {}
        self._channel_buffers: dict[int, ChannelSnippetBuffer] = {}
        self._templates_by_channel: dict[int, list[UnitTemplate]] = {}
        self._template_version: int = 0
        self._channel_thresholds: dict[int, float] = {}
        self._display_revision = 0
        self._raster_version: int = 0
        self._raster_events: deque[tuple[int, int, int]] = deque(maxlen=MAX_RASTER_EVENTS)
        self._latest_timestamp: int = 0
        self._trace_maxlen: int = 30000
        # 连续波形按通道缓存：TDT 面板是独立的单通道展示，不再依赖全局“聚焦通道”。
        self._trace_chunks: dict[int, deque[np.ndarray]] = {}
        self._trace_totals: dict[int, int] = {}
        self._trace_version: int = 0
        self._latency_window: deque[float] = deque(maxlen=30)
        self._status = StatusSnapshot(
            active_channel_count=len(self._active_channels),
            total_channels=num_channels,
        )

        self._all_waveforms = False
        self._statistics = SessionStatisticsEngine(
            sample_rate_hz, self._channels, 0, self._status.sorter_name
        )

    def set_signal_metadata(
        self,
        impedances: dict[int, tuple[float, float]],
        all_waveforms: bool,
    ) -> dict[int, str]:
        """Share one impedance classification between processing and reporting."""
        with self._lock:
            self._all_waveforms = all_waveforms
            self._statistics.set_impedances(impedances)
            return self._statistics.classes.copy()

    def excluded_channels(self) -> set[int]:
        """Return exclusions before any Top-N truncation."""
        with self._lock:
            return self._statistics.excluded_channels()

    @property
    def display_revision(self) -> int:
        """Invalidate cached results immediately on a new source, segment or final cut."""
        with self._lock:
            return self._display_revision

    @property
    def display_finished(self) -> bool:
        """Return whether the last sealed segment still occupies the display."""
        with self._lock:
            return self._statistics.displayed_result() is not None

    def display_epoch(self) -> EpochSnapshot | None:
        """Return just the displayed result, never an old epoch after clearing."""
        with self._lock:
            return self._statistics.display_epoch()

    def display_cut(self) -> tuple[int, list[ChannelConfig], EpochSnapshot | None]:
        """Pair names and sample evidence before a source can replace either."""
        with self._lock:
            return self._display_revision, self.channels, self.display_epoch()

    def statistics_copy(self) -> SessionSnapshot:
        """Capture all sealed segments and the latest fully committed batch."""
        with self._lock:
            return self._statistics.snapshot()

    def new_epoch(
        self, reason: str, algorithm: str | None = None,
        clock_id: int | None = None, replay_pass: int | None = None,
        layout: ChannelLayout | None = None,
        crossings: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Seal the current evidence before any detector or display reset."""
        with self._trace_writer, self._lock:
            self._display_revision += 1
            self._statistics.new_epoch(
                algorithm or self._status.sorter_name,
                reason,
                clock_id,
                replay_pass,
                layout,
                crossings,
            )
            if reason not in ("stop", "end", "rewind", "clear"):
                # 段内峰数与分组预览同步换段，连续波形流和已封存的统计不动。
                self._channel_buffers.clear()
                self._template_version += 1
            if reason == "rewind":
                self._clear_display()
                upcoming = self._future_arrivals.pop(self._statistics.current.clock_id, None)
                if upcoming is not None:
                    self._rate_tracker = upcoming

    def mark_threshold_edge(self, stats: dict) -> None:
        """Mark a serial RHX write boundary without locking the state during I/O."""
        with self._lock:
            self._statistics.mark_threshold_edge(
                stats["received_clock_id"], stats["received_sample"]
            )

    def record_settings(self, source: str, settings: str) -> None:
        """Bind immutable JSON to the first voltage batch of a segment."""
        with self._lock:
            self._statistics.source = source
            self._statistics.current.settings = settings

    def commit_batch(
        self,
        blocks: Sequence[WaveformBlock],
        snippets: Sequence[SpikeSnippet],
        events: Sequence[tuple[int | None, SpikeEvent]],
        template_channels: Sequence[int | None] | None,
        losses: dict,
        skip: str = "",
        *,
        processed: Sequence[ProcessedBlock] = (),
        single: Sequence[SpikeSnippet] = (),
    ) -> None:
        """Publish voltage coverage, both event streams and diagnostics atomically."""
        with self._trace_writer:
            prepared = {} if skip else self._statistics.prepare_traces(
                blocks, processed, self._channel_thresholds
            )
            with self._lock:
                self._statistics.record_losses(losses)
                if skip:
                    self._statistics.record_skipped_batch(blocks, skip, len(snippets))
                else:
                    self._append_blocks(blocks, processed, prepared)
                    self.record_snippets(snippets, template_channels)
                    if single:
                        self._statistics.record_snippets(single, None, single=True)
                # 到达时刻取本批收到事件的电脑时间。确认波形可能更晚，不能再计一次。
                if events:
                    now = time.monotonic()
                    current = self._statistics.current
                    arrivals: dict[int, list[SpikeEvent]] = defaultdict(list)
                    for clock, event in events:
                        if clock is not None and clock >= current.clock_id:
                            arrivals[clock].append(event)
                    for clock, group in arrivals.items():
                        if clock == current.clock_id:
                            tracker = self._rate_tracker
                        else:
                            if clock not in self._future_arrivals:
                                self._future_arrivals[clock] = RollingRateTracker(
                                    self._num_channels
                                )
                            tracker = self._future_arrivals[clock]
                        tracker.add_events(group, now_s=now)
                latest = self._statistics.record_events(events)
                self._latest_timestamp = max(self._latest_timestamp, latest)

    def channel_identity(self, index: int) -> str:
        """Describe wiring using only the layout associated with this display."""
        with self._lock:
            epoch = self._statistics.current
            layout = epoch.layout
            values = layout.fields(index)
            fields = [f"{k} {v}" for k, v in zip(MAP_COLUMNS, values)]
            if epoch.joint and 0 <= index < self._num_channels:
                basis = "构型映射表" if layout.groups else "按编号相邻假定"
                peers = layout.members(index, self._num_channels)
                names = "、".join(self._channels[i].native_name for i in peers)
                fields.append(f"{basis} · 同组 {names}")
            return "  ·  ".join(fields)

    def set_metadata(
        self, metadata: AcquisitionMetadata, layout: ChannelLayout = ChannelLayout()
    ) -> None:
        """Replace the channel table and its matched layout as one state change."""
        with self._trace_writer, self._lock:
            self._future_arrivals.clear()
            self._display_revision += 1
            self._num_channels = metadata.num_channels
            self._sample_rate_hz = metadata.sample_rate_hz
            if metadata.channels:
                self._channels = list(metadata.channels)
            else:
                self._channels = [
                    ChannelConfig(
                        channel_index=idx,
                        native_name=f"{chr(65 + idx // 128)}-{idx % 128:03d}",
                        port=chr(65 + idx // 128),
                    )
                    for idx in range(metadata.num_channels)
                ]
            if self._rate_tracker.num_channels != metadata.num_channels:
                self._rate_tracker = RollingRateTracker(num_channels=metadata.num_channels)
            else:
                self._rate_tracker.clear()
            self._status.total_channels = metadata.num_channels
            self._statistics = SessionStatisticsEngine(
                self._sample_rate_hz, self._channels, self._statistics.session_id + 1,
                self._status.sorter_name, layout,
            )
            self._channel_thresholds.clear()
            self._clear_display()

    def clear_data(self, crossings: Sequence[tuple[int, int]] = ()) -> None:
        """清空已累积的 Spike/模板/发放率/连续波形，保留连接、通道和运行状态。"""
        with self._trace_writer, self._lock:
            self.new_epoch("clear", crossings=crossings)
            self._future_arrivals.clear()
            self._clear_display()

    def _clear_display(self) -> None:
        with self._lock:
            self._raster_version += 1
            self._channel_buffers.clear()
            self._templates_by_channel.clear()
            self._template_version += 1
            self._raster_events.clear()
            # 连续波形（TDT 顶部 trace）必须一起清：否则清空后下一次刷新会把
            # 清空前缓存的旧波形原样画回来，看起来像“没清除”。
            self._trace_chunks.clear()
            self._trace_totals.clear()
            self._trace_version += 1
            self._latest_timestamp = 0
            self._latency_window.clear()
            self._rate_tracker.clear()
            self._status.last_batch_latency_ms = 0.0
            self._status.avg_batch_latency_ms = 0.0
            self._status.dropped_count = 0
            self._status.calibrated_channel_count = 0
            self._status.calibrated_template_count = 0
            self._status.is_calibrated = False
            self._status.calibrating = False
            self._status.calib_progress = 0
            self._status.calib_message = "已清除当前数据"
            self._status.last_error = ""

    @property
    def channels(self) -> list[ChannelConfig]:
        with self._lock:
            return list(self._channels)

    @property
    def sample_rate_hz(self) -> float:
        with self._lock:
            return self._sample_rate_hz

    def get_active_channels(self) -> list[int]:
        with self._lock:
            return list(self._active_channels)

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        with self._trace_writer, self._lock:
            self._channel_thresholds[int(channel_index)] = float(threshold_uv)

    def set_channel_thresholds(self, thresholds: dict[int, float]) -> None:
        with self._trace_writer, self._lock:
            self._channel_thresholds.update(
                {int(ch): float(thr) for ch, thr in thresholds.items()}
            )

    def get_channel_threshold(self, channel_index: int, fallback: float = -50.0) -> float:
        with self._lock:
            return float(self._channel_thresholds.get(int(channel_index), fallback))

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        with self._lock:
            self._active_channels = [int(ch) for ch in channel_indices]
            if not self._all_waveforms:
                self._statistics.select_channels(self._active_channels)
            self._status.active_channel_count = len(self._active_channels)
            # 只保留仍在激活列表内的连续波形，避免已移除通道的采样长期占用内存。
            keep = (
                set(range(self._num_channels))
                if self._all_waveforms
                else set(self._active_channels)
            )
            for ch in [c for c in self._trace_chunks if c not in keep]:
                self._trace_chunks.pop(ch, None)
                self._trace_totals.pop(ch, None)
                self._trace_version += 1

    def record_spike_events(
        self, events: Sequence[SpikeEvent], now_s: float | None = None
    ) -> None:
        with self._lock:
            self._rate_tracker.add_events(events, now_s=now_s)
            for ev in events:
                if ev.timestamp > self._latest_timestamp:
                    self._latest_timestamp = ev.timestamp

    def record_snippets(
        self, snippets: Sequence[SpikeSnippet],
        template_channels: Sequence[int | None] | None = None,
    ) -> None:
        """Store waveform evidence and update the bounded display buffers."""
        with self._lock:
            e = self._statistics.current
            if not snippets and not e.settled:
                return
            accepted = self._statistics.record_snippets(snippets, template_channels)
            self._store_confirmed([*e.settled, *accepted])
            e.settled.clear()

    def _store_confirmed(self, snippets: Sequence[SpikeSnippet]) -> None:
        if snippets:
            for snip in snippets:
                buf = self._channel_buffers.get(snip.channel_index)
                if buf is None:
                    buf = ChannelSnippetBuffer()
                    self._channel_buffers[snip.channel_index] = buf
                buf.append(snip)
                self._raster_events.append((snip.timestamp, snip.channel_index, snip.unit_id))
                if snip.timestamp > self._latest_timestamp:
                    self._latest_timestamp = snip.timestamp
            self._raster_version += 1

    def set_templates(self, templates: Sequence[UnitTemplate], is_calibrated: bool) -> None:
        with self._lock:
            grouped: dict[int, list[UnitTemplate]] = defaultdict(list)
            for tpl in templates:
                grouped[tpl.channel_index].append(tpl)
            for ch_list in grouped.values():
                ch_list.sort(key=lambda t: t.unit_id)
            self._templates_by_channel = dict(grouped)
            self._template_version += 1
            self._raster_version += 1
            for ch_idx in grouped:
                buf = self._channel_buffers.get(ch_idx)
                if buf is not None:
                    buf.version += 1
            self._status.is_calibrated = is_calibrated
            self._status.calibrated_channel_count = len(grouped)
            self._status.calibrated_template_count = sum(len(v) for v in grouped.values())

    def clear_sorting_state(self) -> None:
        with self._lock:
            self._templates_by_channel.clear()
            self._template_version += 1
            self._raster_version += 1
            for buf in self._channel_buffers.values():
                buf.clear_sorting_labels()
            self._raster_events = deque(
                ((ts, ch, 0) for ts, ch, _ in self._raster_events),
                maxlen=MAX_RASTER_EVENTS,
            )
            self._status.is_calibrated = False
            self._status.calibrated_channel_count = 0
            self._status.calibrated_template_count = 0

    def update_metrics(self, batch_latency_ms: float | None, dropped_count: int) -> None:
        with self._lock:
            if batch_latency_ms is not None:
                self._latency_window.append(float(batch_latency_ms))
                self._status.last_batch_latency_ms = float(batch_latency_ms)
                self._status.avg_batch_latency_ms = float(
                    sum(self._latency_window) / len(self._latency_window)
                )
            self._status.dropped_count = int(dropped_count)

    def reset_latency_metrics(self) -> None:
        with self._lock:
            self._latency_window.clear()
            self._status.last_batch_latency_ms = 0.0
            self._status.avg_batch_latency_ms = 0.0

    @property
    def raster_version(self) -> int:
        with self._lock:
            return self._raster_version

    def record_trace_blocks(
        self,
        blocks: Sequence[WaveformBlock],
        processed: Sequence[ProcessedBlock] = (),
    ) -> None:
        """按通道累积连续高通波形（每通道保留最近 ``_trace_maxlen`` 个采样）。"""
        if not blocks:
            return
        with self._trace_writer:
            prepared = self._statistics.prepare_traces(blocks, processed, self._channel_thresholds)
            with self._lock:
                self._append_blocks(blocks, processed, prepared)

    def _append_blocks(
        self, blocks: Sequence[WaveformBlock], processed: Sequence[ProcessedBlock], prepared: dict,
    ) -> None:
        appended = False
        for i, block in enumerate(blocks):
            info = processed[i] if processed else None
            self._statistics.record_block(
                block, info=info, thresholds=self._channel_thresholds, prepared=prepared,
            )
            if info and info.updates:
                self._channel_thresholds.update(info.updates)
            for row_idx, ch_raw in enumerate(block.channel_indices.tolist()):
                ch = int(ch_raw)
                row = block.samples_uv[row_idx].astype(np.float32, copy=True)
                chunks = self._trace_chunks.get(ch)
                if chunks is None:
                    chunks = deque()
                    self._trace_chunks[ch] = chunks
                    self._trace_totals[ch] = 0
                chunks.append(row)
                total = self._trace_totals[ch] + int(row.shape[0])
                while total > self._trace_maxlen and len(chunks) > 1:
                    total -= int(chunks.popleft().shape[0])
                self._trace_totals[ch] = total
                appended = True
        if appended:
            self._trace_version += 1

        # 长期阈值日志只追加，替换的仅是本轮已算完的电压和计数。
        traces = self._statistics.current.traces
        for ch, trace in prepared.items():
            trace.history = traces[ch].history
            traces[ch] = trace

    def spectral_window(self, channel: int) -> tuple[np.ndarray, np.ndarray]:
        """Copy the common, contiguous tail of voltage and local detections, before decimation."""
        with self._lock:
            spans = self._statistics.display_spans(channel)
            last = self._statistics.displayed_result()
            end = last.end_sample if last else self._statistics.current.end
            chunks = self._trace_chunks.get(channel)
            if not spans or spans[-1][1] != end or not chunks:
                return np.empty(0), np.empty(0)
            start = max(spans[-1][0], end - round(self._sample_rate_hz))
            buf = self._channel_buffers.get(channel)
            spikes = buf.detail_snippets if buf else ()
            if len(spikes) == MAX_DETAIL_SNIPPETS:
                start = max(start, spikes[0].timestamp + 1)
            if start >= end:
                return np.empty(0), np.empty(0)
            voltage = np.concatenate(list(chunks))[-(end - start):]
            start = end - len(voltage)
            ticks = [s.timestamp - start for s in spikes if start <= s.timestamp < end]
            return voltage, np.asarray(ticks)

    def get_channel_trace_snapshot(
        self, channel_index: int, max_points: int = 2400
    ) -> FocusedTraceSnapshot:
        """返回指定通道的连续波形快照（与其它面板的选中状态无关）。"""
        with self._lock:
            ch = int(channel_index)
            ch_name = (
                self._channels[ch].native_name
                if 0 <= ch < len(self._channels)
                else f"Ch-{ch:03d}"
            )
            sr = max(1.0, self._sample_rate_hz)
            chunks = self._trace_chunks.get(ch)
            if not chunks:
                return FocusedTraceSnapshot(
                    channel_index=ch,
                    channel_name=ch_name,
                    sample_rate_hz=sr,
                    samples_uv=np.empty(0, dtype=np.float32),
                    duration_s=0.0,
                    version=self._trace_version,
                )
            raw = np.concatenate(list(chunks))
            if raw.shape[0] > self._trace_maxlen:
                raw = raw[-self._trace_maxlen :]
            duration_s = float(raw.shape[0]) / sr

            if raw.shape[0] > max_points and max_points >= 4:
                bins = max_points // 2
                step = max(1, raw.shape[0] // bins)
                usable = (raw.shape[0] // step) * step
                reshaped = raw[:usable].reshape(-1, step)
                mins = np.min(reshaped, axis=1)
                maxs = np.max(reshaped, axis=1)
                samples = np.empty(mins.size * 2, dtype=np.float32)
                samples[0::2] = mins
                samples[1::2] = maxs
            else:
                samples = raw.astype(np.float32, copy=False)

            return FocusedTraceSnapshot(
                channel_index=ch,
                channel_name=ch_name,
                sample_rate_hz=sr,
                samples_uv=samples,
                duration_s=duration_s,
                version=self._trace_version,
            )

    def set_connection_state(self, connected: bool, running: bool) -> None:
        with self._lock:
            self._status.connected = connected
            self._status.running = running

    def set_sorter_info(
        self, sorter_name: str, sorter_display_name: str, is_calibrated: bool
    ) -> None:
        with self._lock:
            if self._statistics.current.start is None:
                self._statistics.current.algorithm = sorter_name
            self._status.sorter_name = sorter_name
            self._status.sorter_display_name = sorter_display_name
            self._status.is_calibrated = is_calibrated

    def set_calibration_status(
        self,
        calibrating: bool,
        progress: int,
        message: str,
        is_calibrated: bool | None = None,
    ) -> None:
        with self._lock:
            self._status.calibrating = calibrating
            self._status.calib_progress = max(0, min(100, int(progress)))
            self._status.calib_message = message
            if is_calibrated is not None:
                self._status.is_calibrated = is_calibrated

    def set_error(self, message: str) -> None:
        with self._lock:
            self._status.last_error = message

    def set_suppressed_artifact_count(self, count: int) -> None:
        with self._lock:
            self._status.suppressed_artifact_count = max(0, int(count))

    def channel_enabled(self, channel_index: int) -> bool:
        """Return the amplifier's Enabled flag independently of its HIGH output."""
        with self._lock:
            return (
                0 <= channel_index < len(self._channels) and self._channels[channel_index].enabled
            )

    def get_channel_name(self, channel_index: int) -> str:
        with self._lock:
            if 0 <= channel_index < len(self._channels):
                return self._channels[channel_index].native_name
            return f"Ch-{channel_index:03d}"

    def get_channel_version_and_unit_count(self, channel_index: int) -> tuple[int, int]:
        """O(1) 获取通道渲染版本号与单元数，避免版本号未变时拷贝全量波形。"""
        with self._lock:
            tpls = self._templates_by_channel.get(channel_index)
            buf = self._channel_buffers.get(channel_index)
            tpl_ver = self._template_version << 24
            if buf is None:
                return tpl_ver, (len(tpls) if tpls else 0)
            if not tpls:
                return buf.version + tpl_ver, len(buf.observed_units)
            unit_ids = {t.unit_id for t in tpls}
            for u in buf.observed_units:
                if u > 0:
                    unit_ids.add(u)
            return buf.version + tpl_ver, len(unit_ids)

    def active_summary(self) -> dict:
        """Return the live overview from a single completed batch."""
        with self._lock:
            return self._statistics.active_summary()

    def get_firing_rates(self) -> np.ndarray:
        """Return sample-clock rates unaffected by pausing or accelerated playback."""
        with self._lock:
            return self._statistics.rates()

    def get_arrival_rates(self, now_s: float | None = None) -> np.ndarray:
        """Return 5002 packet arrivals per computer second for diagnostics only."""
        with self._lock:
            return self._rate_tracker.get_rates_hz(now_s=now_s)

    def get_templates_map(self) -> dict[int, list[UnitTemplate]]:
        with self._lock:
            return {ch: list(tpls) for ch, tpls in self._templates_by_channel.items()}

    def get_observed_units_map(self) -> dict[int, set[int]]:
        with self._lock:
            return {ch: set(buf.observed_units) for ch, buf in self._channel_buffers.items()}

    def get_channel_unit_counts(self) -> dict[int, int]:
        with self._lock:
            counts: dict[int, int] = {}
            excluded = self._statistics.excluded_channels()
            for ch in range(self._num_channels):
                if ch in excluded:
                    continue
                tpls = self._templates_by_channel.get(ch)
                if tpls:
                    counts[ch] = len(tpls)
                else:
                    buf = self._channel_buffers.get(ch)
                    if buf and buf.observed_units:
                        counts[ch] = len(buf.observed_units)
            return counts

    def get_channel_snapshot(
        self, channel_index: int, *, detail: bool = False
    ) -> ChannelRenderSnapshot:
        """Use the larger bounded preview for rare units in the single-channel viewer."""
        with self._lock:
            buf = self._channel_buffers.get(channel_index)
            templates = list(self._templates_by_channel.get(channel_index, []))
            tpl_ver = self._template_version << 24
            label = ""
            last = self._statistics.displayed_result()
            if last and 0 <= channel_index < len(last.channels):
                row = last.channels[channel_index]
                if row.status in ("已屏蔽", "已停止计算", "未观察", "预热"):
                    label = row.status
                else:
                    good = sum(
                        u.grade_code == "SUA"
                        for u in last.units_by_channel.get(channel_index, ())
                    )
                    label = f"{row.local_candidates} 峰 · 未分组 {row.unassigned} · 良好分离 {good}"
            if buf is None:
                return ChannelRenderSnapshot(
                    channel_index=channel_index,
                    version=tpl_ver,
                    raw_waveforms=[],
                    unit_waveforms={},
                    templates=templates,
                    unit_count=len(templates),
                    sample_rate_hz=self._sample_rate_hz,
                    result_label=label,
                )

            raw_waveforms: list[np.ndarray] = []
            unit_waveforms: dict[int, list[np.ndarray]] = defaultdict(list)
            for snip in buf.detail_snippets if detail else buf.grid_snippets:
                raw_waveforms.append(snip.waveform_uv)
                unit_waveforms[snip.unit_id].append(snip.waveform_uv)

            unit_ids = {t.unit_id for t in templates} | {u for u in buf.observed_units if u > 0}
            return ChannelRenderSnapshot(
                channel_index=channel_index,
                version=buf.version + tpl_ver,
                raw_waveforms=raw_waveforms,
                unit_waveforms=dict(unit_waveforms),
                unit_totals=buf.totals.copy(),
                templates=templates,
                unit_count=len(unit_ids),
                sample_rate_hz=self._sample_rate_hz,
                result_label=label,
            )

    def get_channel_detail_snapshot(self, channel_index: int) -> ChannelDetailSnapshot:
        with self._lock:
            ch_name = (
                self._channels[channel_index].native_name
                if 0 <= channel_index < len(self._channels)
                else f"Ch-{channel_index:03d}"
            )
            rates = self._statistics.rates()
            rate_hz = float(rates[channel_index]) if 0 <= channel_index < rates.size else 0.0
            templates = list(self._templates_by_channel.get(channel_index, []))
            buf = self._channel_buffers.get(channel_index)

            coords_buckets: dict[int, list[np.ndarray]] = defaultdict(list)
            ts_buckets: dict[int, list[int]] = defaultdict(list)
            if buf is not None:
                for snip in buf.detail_snippets:
                    ts_buckets[snip.unit_id].append(snip.timestamp)
                    if snip.feature_coords is not None and snip.feature_coords.size >= 2:
                        coords_buckets[snip.unit_id].append(snip.feature_coords[:2])

            feature_coords_by_unit = {
                uid: np.vstack(arrs).astype(np.float32)
                for uid, arrs in coords_buckets.items()
                if arrs
            }
            timestamps_by_unit = {
                uid: np.asarray(ts_list, dtype=np.int64)
                for uid, ts_list in ts_buckets.items()
                if ts_list
            }
            return ChannelDetailSnapshot(
                channel_index=channel_index,
                channel_name=ch_name,
                sample_rate_hz=self._sample_rate_hz,
                firing_rate_hz=rate_hz,
                templates=templates,
                feature_coords_by_unit=feature_coords_by_unit,
                timestamps_by_unit=timestamps_by_unit,
                spans=self._statistics.display_spans(channel_index),
            )

    def get_raster_snapshot(
        self,
        active_channels: Sequence[int],
        window_seconds: float = 5.0,
        include_unsorted: bool = True,
        max_points: int = 2400,
    ) -> RasterSnapshot:
        with self._lock:
            sr = max(1.0, self._sample_rate_hz)
            win_samples = int(round(window_seconds * sr))
            end_ts = self._latest_timestamp
            start_ts = max(0, end_ts - win_samples)
            cutoff_ts = start_ts - (win_samples // 10)
            active_set = set(int(ch) for ch in active_channels)

            row_keys_set: set[tuple[int, int]] = set()
            for ch in active_channels:
                for tpl in self._templates_by_channel.get(ch, []):
                    row_keys_set.add((ch, tpl.unit_id))

            filtered_events: list[tuple[int, int, int]] = []
            for ts, ch, uid in reversed(self._raster_events):
                if ts < cutoff_ts:
                    break
                if ch not in active_set:
                    continue
                if ts < start_ts:
                    continue
                if uid == 0 and not include_unsorted:
                    continue
                filtered_events.append((ts, ch, uid))
                row_keys_set.add((ch, uid))
                if len(filtered_events) >= max_points:
                    break
            filtered_events.reverse()

            if not row_keys_set and active_channels:
                for ch in active_channels[: min(8, len(active_channels))]:
                    row_keys_set.add((ch, 0))

            # 对同一通道内把已分选单元排在未分选(0)前面，按 (ch, uid==0, uid) 排序
            sorted_keys = sorted(row_keys_set, key=lambda item: (item[0], item[1] == 0, item[1]))
            row_map = {key: idx for idx, key in enumerate(sorted_keys)}
            row_labels = [format_raster_unit_label(ch, uid) for ch, uid in sorted_keys]
            row_unit_ids = [uid for _, uid in sorted_keys]

            if not filtered_events:
                return RasterSnapshot(
                    row_labels=row_labels,
                    row_unit_ids=row_unit_ids,
                    x_seconds=np.empty(0, dtype=np.float64),
                    y_rows=np.empty(0, dtype=np.float32),
                    point_unit_ids=np.empty(0, dtype=np.int32),
                    window_start_s=start_ts / sr,
                    window_end_s=max(end_ts / sr, window_seconds),
                    version=self._raster_version,
                )

            x_sec = np.asarray([ts / sr for ts, _, _ in filtered_events], dtype=np.float64)
            y_rows = np.asarray(
                [row_map[(ch, uid)] for _, ch, uid in filtered_events], dtype=np.float32
            )
            p_uids = np.asarray([uid for _, _, uid in filtered_events], dtype=np.int32)
            win_end_s = max(end_ts / sr, window_seconds)
            win_start_s = max(0.0, win_end_s - window_seconds)

            return RasterSnapshot(
                row_labels=row_labels,
                row_unit_ids=row_unit_ids,
                x_seconds=x_sec,
                y_rows=y_rows,
                point_unit_ids=p_uids,
                window_start_s=win_start_s,
                window_end_s=win_end_s,
                version=self._raster_version,
            )

    def get_status_snapshot(self) -> StatusSnapshot:
        with self._lock:
            s = self._status
            last = self._statistics.displayed_result()
            e = self._statistics.current
            return StatusSnapshot(
                as_of_sample=last.end_sample if last else e.as_of_sample,
                clock_id=last.clock_id if last else e.clock_id,
                connected=s.connected,
                running=s.running,
                sorter_name=s.sorter_name,
                sorter_display_name=s.sorter_display_name,
                is_calibrated=s.is_calibrated,
                calibrating=s.calibrating,
                calib_progress=s.calib_progress,
                calib_message=s.calib_message,
                last_batch_latency_ms=s.last_batch_latency_ms,
                avg_batch_latency_ms=s.avg_batch_latency_ms,
                dropped_count=s.dropped_count,
                pending_event_count=self._statistics.pending_count,
                active_channel_count=s.active_channel_count,
                total_channels=s.total_channels,
                calibrated_channel_count=s.calibrated_channel_count,
                total_unit_count=self._statistics.active_group_count(),
                calibrated_template_count=s.calibrated_template_count,
                suppressed_artifact_count=(last or e).suppressed_peaks,
                suppressed_intervals=(last or e).suppressed_count,
                suppressed_seconds=(last or e).suppressed_samples / self._sample_rate_hz,
                warmup_remaining=(last or e).warmup_remaining,
                last_error=s.last_error,
            )
