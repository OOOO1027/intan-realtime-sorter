"""UI 状态存储、通道筛选/Top-N 逻辑与 NaN 波形拼接（零 Qt 依赖纯 Python 层）。"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.types import (
    AcquisitionMetadata,
    ChannelConfig,
    SpikeEvent,
    SpikeSnippet,
    UnitTemplate,
    WaveformBlock,
)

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
        raise ValueError(f"所选通道全部超出当前范围 [0, {num_channels - 1}]：{', '.join(ignored)}")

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
    event_count: int = 0  # 筛选后、抽样前的窗口内缓存事件数
    history_truncated: bool = False  # 环形缓存已覆盖窗口内的部分历史


def _sample_raster_events(
    by_row: dict[tuple[int, int], list[int]], total: int, limit: int
) -> list[tuple[int, tuple[int, int]]]:
    """按轨道保留首尾事件，其余名额按各轨道剩余事件数分配，避免周期抽样漏掉整行。"""
    endpoints = sum(min(2, len(ts)) for ts in by_row.values())
    if total <= limit or endpoints > limit:
        points = sorted((ts, key) for key, times in by_row.items() for ts in times)
        if total <= limit:
            return points
        # 预算不足以覆盖所有轨道首尾时，仍保证整个窗口均匀取点。
        if limit == 1:
            return points[-1:]
        return [points[i] for i in np.linspace(0, total - 1, limit, dtype=int)]

    remaining = limit - endpoints
    available = total - endpoints
    points = []
    for key, times in by_row.items():
        times.sort()
        minimum = min(2, len(times))
        extra = len(times) - minimum
        quota = remaining * extra // available if available else 0
        remaining -= quota
        available -= extra
        if quota == extra:
            points.extend((ts, key) for ts in times)
        else:
            indices = np.linspace(0, len(times) - 1, minimum + quota, dtype=int)
            points.extend((times[i], key) for i in indices)
    points.sort()
    return points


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
    last_batch_latency_ms: float = 0.0
    avg_batch_latency_ms: float = 0.0
    dropped_count: int = 0
    dropped_events: int | None = None
    stream_gaps: int = 0
    layout_switches: int = 0
    pending_waveform_blocks: int | None = None
    peak_block_latency_ms: float = 0.0
    fit_duration_ms: float = 0.0
    active_channel_count: int = 0
    total_channels: int = 1024
    calibrated_channel_count: int = 0
    total_unit_count: int = 0
    suppressed_artifact_count: int = 0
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
    version: int = 0

    def append(self, snippet: SpikeSnippet) -> None:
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
        self.observed_units.clear()
        self.version += 1


class UIStateStore:
    """采集/分选后台线程与 PySide6 界面刷新定时器之间的线程安全共享状态仓。"""

    def __init__(self, num_channels: int = 1024, sample_rate_hz: float = 30000.0) -> None:
        self._lock = threading.RLock()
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
        self._channel_buffers: dict[int, ChannelSnippetBuffer] = {}
        self._templates_by_channel: dict[int, list[UnitTemplate]] = {}
        self._template_version: int = 0
        self._raster_version: int = 0
        self._raster_events: deque[tuple[int, int, int]] = deque(maxlen=MAX_RASTER_EVENTS)
        self._raster_discarded_through: int | None = None
        self._latest_timestamp: int | None = None
        self._timeline_start = 0
        self._waveform_next_timestamp: int | None = None
        self._focused_channel: int = self._active_channels[0] if self._active_channels else 0
        self._trace_maxlen: int = 30000
        self._trace_chunks: deque[np.ndarray] = deque()
        self._trace_total_samples: int = 0
        self._trace_version: int = 0
        self._trace_next_timestamp: int | None = None
        self._latency_window: deque[float] = deque(maxlen=30)
        self._status = StatusSnapshot(
            active_channel_count=len(self._active_channels),
            total_channels=num_channels,
        )

    def reset_session(self) -> None:
        """保留用户选项，丢弃上一个数据源的所有样本、时间轴和计数。"""
        with self._lock:
            self._rate_tracker.clear()
            self._channel_buffers.clear()
            self._templates_by_channel.clear()
            self._template_version += 1
            self._raster_events.clear()
            self._raster_discarded_through = None
            self._raster_version += 1
            self._latest_timestamp = None
            self._timeline_start = 0
            self._waveform_next_timestamp = None
            self._trace_chunks.clear()
            self._trace_total_samples = 0
            self._trace_next_timestamp = None
            self._trace_version += 1
            self._latency_window.clear()
            self._status = StatusSnapshot(
                sorter_name=self._status.sorter_name,
                sorter_display_name=self._status.sorter_display_name,
                active_channel_count=len(self._active_channels),
                total_channels=self._num_channels,
            )

    def set_metadata(self, metadata: AcquisitionMetadata) -> None:
        with self._lock:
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
            self._rate_tracker = RollingRateTracker(num_channels=metadata.num_channels)
            active = [c for c in self._active_channels if 0 <= c < metadata.num_channels]
            self.set_active_channels(active or list(range(min(16, metadata.num_channels))))
            self.reset_session()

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

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        with self._lock:
            self._active_channels = [int(ch) for ch in channel_indices]
            self._status.active_channel_count = len(self._active_channels)
            if self._active_channels and self._focused_channel not in self._active_channels:
                self.set_focused_channel(self._active_channels[0])

    def record_spike_events(self, events: Sequence[SpikeEvent], now_s: float | None = None) -> None:
        with self._lock:
            self._rate_tracker.add_events(events, now_s=now_s)
            previous_ts = self._latest_timestamp
            for ev in events:
                if ev.timestamp < self._timeline_start:
                    self._timeline_start = ev.timestamp
                if self._latest_timestamp is None or ev.timestamp > self._latest_timestamp:
                    self._latest_timestamp = ev.timestamp
            if self._latest_timestamp != previous_ts:
                self._raster_version += 1

    def record_snippets(self, snippets: Sequence[SpikeSnippet]) -> None:
        if not snippets:
            return
        with self._lock:
            for snip in snippets:
                buf = self._channel_buffers.get(snip.channel_index)
                if buf is None:
                    buf = ChannelSnippetBuffer()
                    self._channel_buffers[snip.channel_index] = buf
                buf.append(snip)
                if len(self._raster_events) == self._raster_events.maxlen:
                    dropped = self._raster_events[0][0]
                    if (
                        self._raster_discarded_through is None
                        or dropped > self._raster_discarded_through
                    ):
                        self._raster_discarded_through = dropped
                self._raster_events.append((snip.timestamp, snip.channel_index, snip.unit_id))
                self._timeline_start = min(self._timeline_start, snip.timestamp)
                if self._latest_timestamp is None or snip.timestamp > self._latest_timestamp:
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
            self._status.total_unit_count = sum(len(v) for v in grouped.values())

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
            self._status.total_unit_count = 0

    def update_metrics(
        self, batch_latency_ms: float | None, dropped_count: int, dropped_events: int | None = None
    ) -> None:
        with self._lock:
            if batch_latency_ms is not None:
                self._latency_window.append(float(batch_latency_ms))
                self._status.last_batch_latency_ms = float(batch_latency_ms)
                self._status.avg_batch_latency_ms = float(
                    sum(self._latency_window) / len(self._latency_window)
                )
                self._status.peak_block_latency_ms = max(self._latency_window)
            self._status.dropped_count = int(dropped_count)
            self._status.dropped_events = dropped_events

    def set_stream_metrics(self, gaps: int, switches: int, pending_blocks: int | None) -> None:
        with self._lock:
            self._status.stream_gaps = gaps
            self._status.layout_switches = switches
            self._status.pending_waveform_blocks = pending_blocks

    def set_fit_duration(self, duration_ms: float) -> None:
        with self._lock:
            self._status.fit_duration_ms = duration_ms

    def reset_latency_metrics(self) -> None:
        with self._lock:
            self._latency_window.clear()
            self._status.last_batch_latency_ms = 0.0
            self._status.avg_batch_latency_ms = 0.0
            self._status.peak_block_latency_ms = 0.0

    @property
    def raster_version(self) -> int:
        with self._lock:
            return self._raster_version

    @property
    def focused_channel(self) -> int:
        with self._lock:
            return self._focused_channel

    def set_focused_channel(self, channel_index: int) -> None:
        ch = int(channel_index)
        with self._lock:
            if self._focused_channel != ch:
                self._focused_channel = ch
                self._trace_chunks.clear()
                self._trace_total_samples = 0
                self._trace_next_timestamp = None
                self._trace_version += 1

    def record_focused_trace(self, block: WaveformBlock) -> None:
        self.record_focused_trace_blocks((block,))

    def record_focused_trace_blocks(self, blocks: Sequence[WaveformBlock]) -> None:
        if not blocks:
            return
        with self._lock:
            focused = self._focused_channel
            previous_ts = self._latest_timestamp
            trace_changed = False
            for block in blocks:
                end = int(block.timestamp_start) + block.samples_uv.shape[1]
                self._timeline_start = min(self._timeline_start, int(block.timestamp_start))
                if self._latest_timestamp is None or end - 1 > self._latest_timestamp:
                    self._latest_timestamp = end - 1
                if (
                    self._waveform_next_timestamp is not None
                    and block.timestamp_start != self._waveform_next_timestamp
                ):
                    # 实时 ISI 与散点只使用最近连续采样段；历史栅格仍可显示缺口两侧。
                    for buf in self._channel_buffers.values():
                        buf.detail_snippets.clear()
                self._waveform_next_timestamp = end
                matches = np.nonzero(block.channel_indices == focused)[0]
                # 丢块、回跳或未订阅聚焦通道时，不把两段波形拼成连续记录。
                if self._trace_next_timestamp is not None and (
                    block.timestamp_start != self._trace_next_timestamp or not matches.size
                ):
                    self._trace_chunks.clear()
                    self._trace_total_samples = 0
                    self._trace_next_timestamp = None
                    trace_changed = True
                if matches.size == 0:
                    continue
                row = block.samples_uv[int(matches[0])].astype(np.float32, copy=True)
                self._trace_chunks.append(row)
                self._trace_total_samples += int(row.shape[0])
                self._trace_next_timestamp = end
                trace_changed = True
            # 无脉冲时也按波形时钟推动 Raster 窗口，避免旧事件一直滞留。
            if self._latest_timestamp != previous_ts:
                self._raster_version += 1
            if trace_changed:
                while (
                    self._trace_total_samples > self._trace_maxlen and len(self._trace_chunks) > 1
                ):
                    dropped = self._trace_chunks.popleft()
                    self._trace_total_samples -= int(dropped.shape[0])
                self._trace_version += 1

    def get_focused_trace_snapshot(self, max_points: int = 2400) -> FocusedTraceSnapshot:
        with self._lock:
            ch = self._focused_channel
            ch_name = (
                self._channels[ch].native_name if 0 <= ch < len(self._channels) else f"Ch-{ch:03d}"
            )
            sr = max(1.0, self._sample_rate_hz)
            if not self._trace_chunks:
                return FocusedTraceSnapshot(
                    channel_index=ch,
                    channel_name=ch_name,
                    sample_rate_hz=sr,
                    samples_uv=np.empty(0, dtype=np.float32),
                    duration_s=0.0,
                    version=self._trace_version,
                )
            raw = np.concatenate(list(self._trace_chunks))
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

    def get_firing_rates(self, now_s: float | None = None) -> np.ndarray:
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
            for ch in range(self._num_channels):
                tpls = self._templates_by_channel.get(ch)
                if tpls:
                    counts[ch] = len(tpls)
                else:
                    buf = self._channel_buffers.get(ch)
                    if buf and buf.observed_units:
                        counts[ch] = len(buf.observed_units)
            return counts

    def get_channel_snapshot(self, channel_index: int) -> ChannelRenderSnapshot:
        with self._lock:
            buf = self._channel_buffers.get(channel_index)
            templates = list(self._templates_by_channel.get(channel_index, []))
            tpl_ver = self._template_version << 24
            if buf is None:
                return ChannelRenderSnapshot(
                    channel_index=channel_index,
                    version=tpl_ver,
                    raw_waveforms=[],
                    unit_waveforms={},
                    templates=templates,
                    unit_count=len(templates),
                    sample_rate_hz=self._sample_rate_hz,
                )

            raw_waveforms: list[np.ndarray] = []
            unit_waveforms: dict[int, list[np.ndarray]] = defaultdict(list)
            for snip in buf.grid_snippets:
                raw_waveforms.append(snip.waveform_uv)
                unit_waveforms[snip.unit_id].append(snip.waveform_uv)

            unit_ids = {t.unit_id for t in templates} | {u for u in buf.observed_units if u > 0}
            return ChannelRenderSnapshot(
                channel_index=channel_index,
                version=buf.version + tpl_ver,
                raw_waveforms=raw_waveforms,
                unit_waveforms=dict(unit_waveforms),
                templates=templates,
                unit_count=len(unit_ids),
                sample_rate_hz=self._sample_rate_hz,
            )

    def get_channel_detail_snapshot(self, channel_index: int) -> ChannelDetailSnapshot:
        with self._lock:
            ch_name = (
                self._channels[channel_index].native_name
                if 0 <= channel_index < len(self._channels)
                else f"Ch-{channel_index:03d}"
            )
            rates = self._rate_tracker.get_rates_hz()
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
            )

    def get_raster_snapshot(
        self,
        active_channels: Sequence[int],
        window_seconds: float = 5.0,
        include_unsorted: bool = True,
        max_points: int = 2400,
    ) -> RasterSnapshot:
        if max_points < 1:
            raise ValueError("max_points 必须为正数")
        active_set = set(int(ch) for ch in active_channels)
        with self._lock:
            sr = max(1.0, self._sample_rate_hz)
            end_ts = self._latest_timestamp or 0
            start_ts = max(self._timeline_start, end_ts - int(round(window_seconds * sr)))
            version = self._raster_version
            truncated = (
                self._raster_discarded_through is not None
                and self._raster_discarded_through >= start_ts
            )
            # 拷贝有界缓存中的元组引用，耗时的筛选与抽样在锁外执行。
            history = tuple(self._raster_events)
            row_keys: set[tuple[int, int]] = set()
            for ch in active_set:
                for tpl in self._templates_by_channel.get(ch, []):
                    row_keys.add((ch, tpl.unit_id))
                buf = self._channel_buffers.get(ch)
                if buf is not None:
                    row_keys.update((ch, uid) for uid in buf.observed_units if uid > 0)

        # 跨通道的分选结果可能以任意顺序到达，不能看到旧时间戳就终止扫描。
        by_row: dict[tuple[int, int], list[int]] = defaultdict(list)
        for ts, ch, uid in history:
            if start_ts <= ts <= end_ts and ch in active_set and (include_unsorted or uid > 0):
                by_row[(ch, uid)].append(ts)
        event_count = sum(map(len, by_row.values()))
        row_keys.update(by_row)
        if not row_keys:
            row_keys.update((ch, 0) for ch in active_channels[:8])

        # 对同一通道内把已分选单元排在未分选(0)前面。
        keys = sorted(row_keys, key=lambda item: (item[0], item[1] == 0, item[1]))
        row_map = {key: idx for idx, key in enumerate(keys)}
        points = _sample_raster_events(by_row, event_count, max_points)
        return RasterSnapshot(
            row_labels=[format_raster_unit_label(ch, uid) for ch, uid in keys],
            row_unit_ids=[uid for _, uid in keys],
            x_seconds=np.asarray([ts / sr for ts, _ in points], dtype=np.float64),
            y_rows=np.asarray([row_map[key] for _, key in points], dtype=np.float32),
            point_unit_ids=np.asarray([key[1] for _, key in points], dtype=np.int32),
            window_start_s=start_ts / sr,
            window_end_s=start_ts / sr + window_seconds,
            version=version,
            event_count=event_count,
            history_truncated=truncated,
        )

    def get_status_snapshot(self) -> StatusSnapshot:
        with self._lock:
            return replace(self._status)
