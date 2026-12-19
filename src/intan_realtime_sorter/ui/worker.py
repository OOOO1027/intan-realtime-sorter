"""后台采集轮询、在线分选与模型校准工作线程。"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..core.channel_map import ChannelMap
from ..core.types import AcquisitionMetadata, ProbeGeometry, SpikeEvent, UnitTemplate, WaveformBlock
from ..io.base import BaseDataSource
from ..io.rhx_client import RHXClient
from ..sorting import BaseSpikeSorter, create_sorter
from ..sorting.catalog import algorithm_requires_calibration, describe_plugin, plugin_name_for
from ..sorting.online_models import FitProgress
from ..sorting.online_sorter import (
    begin_segment,
    detection_context,
    discard_incomplete_crossings,
    set_lookahead,
)
from ..sorting.preprocessing import OnlinePreprocessor
from ..sorting.validity import RawGuard
from .control import ControlQueue
from .state import UIStateStore


@dataclass(frozen=True)
class ThresholdPreset:
    """Global settings for the next stream, separate from the last detector values."""

    automatic: bool
    multiplier: float
    manual_uv: float


class AcquisitionWorker:
    """协调 BaseDataSource、BaseSpikeSorter 与 UIStateStore 的后台工作引擎。

    所有耗时的采集轮询、校准聚类（``calibrate``）与块级分选（``process_block``）
    均在后台线程执行，绝不阻塞 Qt 主线程。
    """

    def __init__(
        self,
        state: UIStateStore,
        sorter_name: str = "pca_gmm_online",
        global_threshold_uv: float | None = None,
        max_clusters: int = 4,
    ) -> None:
        self._state = state
        self._control_lock = threading.RLock()
        # 校准与界面调参统一先取控制锁，再取分选锁。后台拟合只操作副本，不取这两把锁。
        self._sorter_lock = threading.RLock()
        # 读取不占控制锁；从首次派发到整批提交与所有控制操作互斥。
        self._settings_pending = True
        self._clock_id = 0
        self._replay_pass = 1
        self._last_end: int | None = None
        self._prior_end: int | None = None
        self._ended = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._source: BaseDataSource | None = None
        self.controls: ControlQueue | None = None
        self._metadata: AcquisitionMetadata | None = None
        self._channel_map = ChannelMap()
        self._geometry: ProbeGeometry | None = None
        self._pending_source: tuple[AcquisitionMetadata, list[int]] | None = None
        self.disconnect_notice = ""
        self._active_channels: list[int] = list(state.get_active_channels())
        self._global_threshold_uv = (
            -50.0 if global_threshold_uv is None else float(global_threshold_uv)
        )
        self._state.set_channel_thresholds(
            dict.fromkeys(self._active_channels, self._global_threshold_uv)
        )
        self._max_clusters = max(1, int(max_clusters))
        self._auto_threshold_enabled = global_threshold_uv is None
        self._auto_threshold_multiplier = 4.5
        self._preset: ThresholdPreset | None = None
        self._auto_threshold_values: dict[int, float] = {}
        # 独立道重估时只预留目标，恢复跟随并读回后才算自动回执。
        self._auto_receipts: dict[int, float] = {}
        self._auto_targets: dict[int, float] = {}
        self._auto_fallback: set[int] = set()
        self._latest_noise: dict[int, float] = {}
        self._needs_initial_estimate = True
        self._needs_calibration_estimate = False
        self._overrides: dict[int, float] = {}
        self._all_waveforms = False
        self._pre = OnlinePreprocessor(state.sample_rate_hz, {})
        self._guard = RawGuard(state.sample_rate_hz)
        self._reject_coincident_artifacts = False

        self._sorter: BaseSpikeSorter = self._make_sorter(sorter_name, self._max_clusters)
        self._single = self._companion(self._sorter)
        for model in self._models():
            self._configure_model(model)
        self._state.set_sorter_info(
            self._sorter.name,
            self._sorter.display_name or self._sorter.name,
            self._sorter.is_calibrated,
        )

        # 校准状态仅受 _control_lock 保护
        self._calib_requested = False
        self._calib_start_t: float | None = None
        self._calib_duration_s: float = 2.5
        self._calib_min_blocks: int = 16
        self._calib_blocks: list[WaveformBlock] = []
        self._calib_pool: ThreadPoolExecutor | None = None
        self._calib_task: Future[list[UnitTemplate]] | None = None
        self._calib_model: BaseSpikeSorter | None = None
        self._calib_single: BaseSpikeSorter | None = None

    def _companion(self, sorter: BaseSpikeSorter) -> BaseSpikeSorter | None:
        key, mode = describe_plugin(sorter.name)
        if mode == "single":
            return None
        return self._make_sorter(plugin_name_for(key, "single"), self._max_clusters)

    def _models(self) -> tuple[BaseSpikeSorter, ...]:
        return (self._sorter, self._single) if self._single else (self._sorter,)

    def _new_epoch(self, reason: str, algorithm: str | None = None, **options) -> None:
        self._settings_pending = True
        self._state.new_epoch(
            reason, algorithm, crossings=discard_incomplete_crossings(self._sorter), **options
        )

    def _observed_channels(self) -> list[int]:
        if self._all_waveforms and self._metadata:
            return list(range(self._metadata.num_channels))
        return self._active_channels

    def _restart_preprocessing(self) -> None:
        self._latest_noise.clear()
        self._guard = RawGuard(self._state.sample_rate_hz)
        self._pre = OnlinePreprocessor(
            self._state.sample_rate_hz,
            self._pre.classes,
            harmonic_notch=self._pre.harmonic_notch,
            car=self._pre.car,
            mask_bad_channels=self._pre.mask_bad_channels,
        )

    def set_channel_map(self, path: str | Path | None) -> str:
        """Validate before switching. A finished session keeps its original wiring."""
        mapping = ChannelMap(path)
        meta = self._metadata
        layout = mapping.bind(meta) if meta else None
        with self._control_lock, self._sorter_lock:
            if meta is not self._metadata:
                raise ValueError("数据源已切换，请重新导入构型表")
            if self._channel_map.version == mapping.version:
                return "构型表未变化"
            if layout is None or not self.can_override:
                self._channel_map = mapping
                return "下次连接生效"
            geometry = layout.geometry()
            self._new_epoch("channel_map", layout=layout)
            self._channel_map = mapping
            self._geometry = geometry
            self._cancel_calibration()
            self._finish_fits(cancel=True)
            for model in self._models():
                context = detection_context(model)
                model.reset()
                self._configure_model(model)
                begin_segment(model, context)
            self._state.clear_sorting_state()
            self._state.set_calibration_status(
                False, 0, "构型已变更", is_calibrated=self._sorter.is_calibrated
            )
            return "已开始新段，之前的结果仍可导出"

    def set_preprocessing(
        self,
        *,
        mask_bad_channels: bool | None = None,
        harmonic_notch: bool | None = None,
        car: bool | None = None,
    ) -> None:
        """Seal before applying a changed mask, harmonic filter or reference policy."""
        with self._control_lock, self._sorter_lock:
            settings = {
                "mask_bad_channels": mask_bad_channels,
                "harmonic_notch": harmonic_notch,
                "car": car,
            }
            changes = {
                k: v for k, v in settings.items() if v is not None and getattr(self._pre, k) != v
            }
            if not changes:
                return
            self._new_epoch("preprocessing")
            self._cancel_calibration()
            self._finish_fits(cancel=True)
            for name, value in changes.items():
                setattr(self._pre, name, value)
            self._restart_preprocessing()
            self._auto_threshold_values.clear()
            for model in self._models():
                model.reset()
                self._configure_model(model)
            self._state.set_channel_thresholds(self._local_thresholds(self._observed_channels()))
            self._state.clear_sorting_state()

    def set_artifact_rejection(self, enabled: bool) -> None:
        """开/关跨通道同步伪迹抑制。"""
        flag = bool(enabled)
        with self._control_lock, self._sorter_lock:
            if flag != self._reject_coincident_artifacts and not self.thresholds_deferred:
                self._new_epoch("artifact_rejection")
            self._reject_coincident_artifacts = flag
            for model in self._models():
                self._apply_artifact_rejection_locked(model)

    def _apply_artifact_rejection_locked(self, sorter: BaseSpikeSorter) -> None:
        setter = getattr(sorter, "set_coincident_artifact_rejection", None)
        if callable(setter):
            setter(self._reject_coincident_artifacts)

    @staticmethod
    def _make_sorter(sorter_name: str, max_units: int) -> BaseSpikeSorter:
        """实例化分选器并注入“最大聚类数”；隐藏插件（如 SI 混合）不接受该参数时回退。"""
        try:
            return create_sorter(sorter_name, max_units=max_units)
        except TypeError:
            return create_sorter(sorter_name)

    @property
    def state(self) -> UIStateStore:
        return self._state

    @property
    def is_connected(self) -> bool:
        with self._control_lock:
            return self._source is not None and self._source.is_connected()

    @property
    def is_running(self) -> bool:
        with self._control_lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def active_channels(self) -> list[int]:
        with self._control_lock:
            return list(self._active_channels)

    @property
    def global_threshold_uv(self) -> float:
        with self._control_lock:
            return self._global_threshold_uv

    @property
    def auto_threshold_settings(self) -> tuple[bool, float]:
        """Read the committed mode and multiplier together after a control receipt."""
        with self._control_lock:
            return self._auto_threshold_enabled, self._auto_threshold_multiplier

    @property
    def auto_threshold_values(self) -> dict[int, float]:
        with self._control_lock:
            return dict(self._auto_threshold_values)

    def connect(
        self, source: BaseDataSource, *, defer_display: bool = False
    ) -> AcquisitionMetadata:
        """Prepare the source, optionally keeping the previous display until startup."""
        if self._source is not None:
            self.disconnect()
        with self._control_lock:
            self.disconnect_notice = ""
            meta = source.connect()
            self._source = source
            enabled = [c.channel_index for c in meta.channels if c.enabled]
            if not meta.channels:
                enabled = list(range(meta.num_channels))
            valid = [ch for ch in self._active_channels if ch in enabled] or enabled[:16]
            observed = (
                list(range(meta.num_channels)) if getattr(source, "analyze_all", False) else valid
            )
            try:
                source.set_active_waveform_channels(observed)
            except NotImplementedError:
                pass
            if isinstance(source, RHXClient) and not source.config.read_only:
                self.controls = ControlQueue()
        self._prepare_thresholds(observed, new_source=True)
        with self._control_lock:
            if defer_display:
                self._pending_source = (meta, valid)
            else:
                self._publish_source(meta, valid)
            return meta

    def _prepare_thresholds(self, channels: list[int], *, new_source: bool) -> None:
        # 此时还没开始接收，不给旧段加写入边界。等控制线程时不持控制锁。
        preset = self.threshold_settings
        source, controls = self._source, self.controls
        if controls:
            assert isinstance(source, RHXClient)
            if preset.automatic:
                # 等新的一秒电压再估计，首估前沿用设备原值。
                source._read_added_thresholds(
                    [ch for ch in channels if source.last_threshold(ch) is None]
                )
            else:
                following = [ch for ch in channels if ch not in self._overrides]

                def write() -> None:
                    for ch in following:
                        source.set_channel_threshold(ch, preset.manual_uv)

                controls.submit("threshold", write)
                if error := controls.wait_idle().get("threshold"):
                    raise RuntimeError(error)
                if following:
                    values = self._local_thresholds(following)
                    missing = source.rx_stats()["threshold_unconfirmed"]
                    default = self._manual_default(values, set(missing).intersection(following))
                    preset = replace(preset, manual_uv=default)
        with self._control_lock, self._sorter_lock:
            self._auto_threshold_enabled = preset.automatic
            self._auto_threshold_multiplier = preset.multiplier
            self._global_threshold_uv = preset.manual_uv
            self._preset = None
            # 按预设重新起采，旧自动值不属于这一次首估。独立值继续保留。
            self._auto_receipts.clear()
            self._auto_targets.clear()
            self._auto_threshold_values.clear()
            self._needs_initial_estimate = True
            if not controls:
                self._apply_threshold_to_source_locked(channels, preset.manual_uv)
            if not new_source:
                for model in self._models():
                    model.configure(self._state.sample_rate_hz, preset.manual_uv, self._geometry)
                self._sync_local_thresholds(self._local_thresholds(channels))

    def _publish_source(self, meta: AcquisitionMetadata, valid: list[int]) -> None:
        source = self._source
        self._pending_source = None
        self._metadata = meta
        self._settings_pending = True
        self._clock_id = 0
        self._replay_pass = 1
        self._last_end = self._prior_end = None
        self._ended = False
        self._stop_event.clear()
        self._overrides.clear()
        self._all_waveforms = getattr(source, "analyze_all", False)
        read = getattr(source, "get_channel_impedances", None)
        impedances = read() if read else {}
        layout = self._channel_map.bind(meta)
        self._geometry = layout.geometry()
        info = getattr(source, "get_source_info", None)
        self._source_info = info() if info else {"kind": "unknown", "source": meta.source_name}
        self._state.set_metadata(meta, layout)
        self._pre.classes = self._state.set_signal_metadata(impedances, self._all_waveforms)
        self._restart_preprocessing()
        if self._all_waveforms and self._pre.mask_bad_channels:
            excluded = self._state.excluded_channels()
            choices = dict.fromkeys([*valid, *range(meta.num_channels)])
            usable = [ch for ch in choices if ch not in excluded]
            valid = usable[: len(valid)] or valid
        self._active_channels = valid
        self._state.set_active_channels(valid)
        self._state.set_channel_thresholds(self._local_thresholds(self._observed_channels()))
        for model in self._models():
            model.reset()
            self._configure_model(model)
        self._state.set_connection_state(connected=True, running=False)
        self._state.set_error("")

    def disconnect(self) -> None:
        """Stop dispatch and disconnect without overwriting operator changes."""
        # 命令结束后才允许断开并恢复 RHX。等待期间不能持控制锁。
        if self.controls is not None:
            self.controls.close()
        # 工作线程退出前还需要控制锁，不能在持锁时等待它。
        self.stop_acquisition()
        with self._control_lock:
            source, self._source = self._source, None
            self.controls = None
            self._pending_source = None
            self._overrides.clear()
            self._auto_threshold_values.clear()
            self._auto_receipts.clear()
            self._auto_targets.clear()
            self._auto_fallback.clear()
            self._state.set_connection_state(connected=False, running=False)
        if source is not None:
            source.disconnect()
            if hasattr(source, "rx_stats"):
                stats = source.rx_stats()
                if stats.get("restore_failures") or stats.get("restore_skipped"):
                    self.disconnect_notice = source.last_error or "请核对 RHX 设置"
                    self._state.set_error(self.disconnect_notice)

    def fit_progress(self) -> FitProgress | None:
        """Report current online model work without waiting on the command socket."""
        progress = getattr(self._sorter, "fit_progress", None)
        return progress() if progress else None

    def _finish_fits(self, *, cancel: bool = False) -> None:
        for model in self._models():
            if cancel and hasattr(model, "cancel_fits"):
                model.cancel_fits()
            close = getattr(model, "close", None)
            if callable(close):
                close()

    def start_acquisition(self) -> AcquisitionMetadata | None:
        """启动底层采集并拉起后台轮询/分选工作线程。"""
        if not self.is_running and (controls := self.controls):
            # 同一连接快速重启时，上一次停止时在途的读回必须先处理完。
            controls.wait_idle()
        with self._control_lock:
            if self._source is None or not self._source.is_connected():
                raise RuntimeError("请先连接数据源，再开始采集。")
            if self._thread is not None and self._thread.is_alive():
                return
            pending = self._pending_source
            if pending is None:
                self._source.set_active_waveform_channels(self._observed_channels())
        if self._preset is not None:
            channels = pending[1] if pending else self._observed_channels()
            if pending and getattr(self._source, "analyze_all", False):
                channels = list(range(pending[0].num_channels))
            self._prepare_thresholds(channels, new_source=pending is not None)
        with self._control_lock:
            self._source.start_acquisition()
            # 设备已确认输出后才能替换上一次的波形、组和可导出的记录。
            if pending is not None:
                self._publish_source(*pending)
            self._ended = False
            for model in self._models():
                begin_segment(model, detection_context(model))
            self._sync_source_channels(self._source)
            self._restart_preprocessing()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="IntanSorterWorker",
                daemon=True,
            )
            self._state.set_connection_state(connected=True, running=False)
            self._state.set_error("")
            self._thread.start()
            return pending[0] if pending else None

    def stop_acquisition(self) -> None:
        """停止后台轮询工作线程并通知数据源停流。"""
        with self._control_lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None:
            thread.join()
        with self._control_lock:
            if self._thread is thread:
                self._thread = None

    def _finish_acquisition(self, source: BaseDataSource, ended: bool) -> None:
        # 轮询线程负责收尾，直到数据源、校准、在线拟合全部退出才报告结束。
        try:
            source.stop_acquisition()
        except NotImplementedError:
            pass
        except Exception as exc:
            self._state.set_error(f"停止采集失败：{exc}")
        if self._calib_pool is not None:
            self._calib_pool.shutdown(wait=True, cancel_futures=True)
            self._calib_pool = None
        with self._control_lock:
            self._cancel_calibration()
            self._finish_fits(cancel=True)
            if hasattr(source, "poll_clocked_events"):
                # 停止后不再派发新工作，逐项记明解码队列中剩余的已确认数据。
                stats = self.rx_stats()
                blocks = source.poll_clocked_waveforms(stats["waveform_ring"])
                events = source.poll_clocked_events(stats["spike_ring"])
                self._ingest(blocks, events, source, stopping=True)
            else:
                # 最后一次预读也可能产生事件。停流后再取完，不能把它们留到下次启动。
                while True:
                    try:
                        tail = source.poll_spike_events(max_events=4096)
                    except Exception as exc:
                        self._state.set_error(f"读取末尾事件异常：{exc}")
                        break
                    if tail:
                        self._ingest([], self._tag_events(tail, []), source, stopping=True)
                    if len(tail) < 4096:
                        break
            self._state.update_metrics(None, source.get_dropped_count())
            self._new_epoch("end" if ended else "stop")
            self._ended = ended
            key, _ = describe_plugin(self._sorter.name)
            needs_calibration = algorithm_requires_calibration(key)
            calibrated = needs_calibration and self._sorter.is_calibrated
            message = "已校准" if calibrated else "未校准"
            self._state.set_calibration_status(
                calibrating=False,
                progress=100 if calibrated else 0,
                message=message if needs_calibration else "无需校准",
                is_calibrated=calibrated,
            )
            self._state.set_connection_state(connected=source.is_connected(), running=False)

    def _local_thresholds(self, channels: Sequence[int]) -> dict[int, float]:
        source = self._source
        if isinstance(source, RHXClient) and not source.config.read_only:
            # 未确认时只沿用本次连接中最近读到的值。全无读数时用初值并保留警告。
            return {
                ch: value if (value := source.last_threshold(ch)) is not None else -50.0
                for ch in channels
            }
        return {ch: self._effective_threshold(ch, self._global_threshold_uv) for ch in channels}

    @contextmanager
    def _write_thresholds(
        self, requested: dict[int, float] | None, *, changing_channels: bool = False
    ) -> Iterator[set[int]]:
        # 只在两端取锁。网络往返期间照常处理电压，5002 的过渡时间另记。
        source = self._source
        if requested:
            assert isinstance(source, RHXClient)
            with self._control_lock:
                self._state.mark_threshold_edge(source.rx_stats())
            try:
                for ch, value in requested.items():
                    source.set_channel_threshold(ch, value)
            except Exception:
                with self._control_lock:
                    self._state.mark_threshold_edge(source.rx_stats())
                raise
        with self._control_lock, self._sorter_lock:
            if not requested:
                yield set()
                return
            stats = source.rx_stats()
            self._state.mark_threshold_edge(stats)
            missing = requested.keys() & stats["threshold_unconfirmed"]
            if not changing_channels and missing.issuperset(requested):
                raise RuntimeError(stats["threshold_warning"])
            yield missing

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        """Publish only channels confirmed by the active source."""
        total = self._metadata.num_channels if self._metadata is not None else 1024
        cleaned = list(dict.fromkeys(int(ch) for ch in channel_indices))
        for ch in cleaned:
            if not 0 <= ch < total:
                raise ValueError(f"通道索引 {ch} 超出范围 [0, {total - 1}]")
            if (self._metadata and self._metadata.channels
                    and not self._metadata.channels[ch].enabled):
                raise ValueError(f"{self._state.get_channel_name(ch)} 在 RHX 中已禁用")
        if not cleaned:
            raise ValueError("激活通道列表不能为空")

        requested = None
        source = self._source
        if self.controls is not None and source is not None:
            previous = set(self.active_channels)
            source.set_active_waveform_channels(cleaned)
            cleaned = list(source.active_waveform_channels)
            added = [ch for ch in cleaned if ch not in previous]
            if self._auto_threshold_enabled:
                # 选择波形输出不触发自动重估。新道与从 RHX 界面换进来的道一样先读。
                source._read_added_thresholds(added)
            else:
                requested = {
                    ch: self._overrides.get(ch, self._global_threshold_uv) for ch in added
                }
        with self._write_thresholds(requested, changing_channels=True):
            if self._all_waveforms:
                self._active_channels = cleaned
                self._state.set_active_channels(cleaned)
                return
            previous = set(self._active_channels)
            if self.controls is None and source is not None and source.is_connected():
                source.set_active_waveform_channels(cleaned)
                cleaned = list(getattr(source, "active_waveform_channels", cleaned))
                added = [ch for ch in cleaned if ch not in previous]
                if added:
                    self._apply_threshold_to_source_locked(added, self._global_threshold_uv)
            self._active_channels = cleaned
            self._state.set_active_channels(cleaned)
            self._sync_local_thresholds(self._local_thresholds(cleaned))

    def _sync_local_thresholds(self, values: dict[int, float]) -> None:
        if self.controls is not None:
            # 重新选中旧道时以新读数为准，避免校准完成后再套用该道上一次的值。
            for ch, value in values.items():
                if ch in self._overrides:
                    self._overrides[ch] = value
                elif ch in self._auto_threshold_values:
                    self._auto_threshold_values[ch] = value
        for model in self._models():
            for ch, threshold in values.items():
                model.set_channel_threshold(ch, threshold)
        self._state.set_channel_thresholds(values)

    def _manual_default(self, values: dict[int, float], missing: set[int]) -> float:
        # 各道不一致或有道未确认时，保留原全局默认值。
        if not missing and len(set(values.values())) == 1:
            return next(iter(values.values()))
        return self._global_threshold_uv

    def set_global_threshold(self, threshold_uv: float) -> None:
        """Apply a manual threshold at a batch boundary after device readback."""
        value = float(threshold_uv)
        with self._control_lock:
            if self.thresholds_deferred:
                self._preset = replace(self.threshold_settings, automatic=False, manual_uv=value)
                return
            requested = None
            if self.controls:
                requested = {ch: value for ch in self._active_channels if ch not in self._overrides}
        with self._write_thresholds(requested) as missing:
            active = self._observed_channels()
            values = self._local_thresholds(list(requested)) if requested is not None else {
                ch: value for ch in active if ch not in self._overrides
            }
            default = self._manual_default(values, missing) if requested else value
            if self._auto_threshold_enabled or default != self._global_threshold_uv or any(
                self._state.get_channel_threshold(ch) != thr for ch, thr in values.items()
            ):
                self._threshold_boundary("manual_threshold", default)
            self._auto_threshold_enabled = False
            self._auto_threshold_values.clear()
            self._global_threshold_uv = default
            if requested is None:
                self._apply_threshold_to_source_locked(active, value)
            self._sync_local_thresholds(values | self._overrides)

    def switch_sorter(self, sorter_name: str, max_units: int | None = None) -> BaseSpikeSorter:
        """运行中热切换 BaseSpikeSorter 插件并清空旧分选状态。"""
        with self._control_lock, self._sorter_lock:
            max_units = self._max_clusters if max_units is None else max(1, int(max_units))
            self._max_clusters = max_units
            new_sorter = self._make_sorter(sorter_name, max_units)
            self._configure_model(new_sorter)
            companion = self._companion(new_sorter)
            if companion:
                self._configure_model(companion)
            self._cancel_calibration()
            self._new_epoch("algorithm", new_sorter.name)
            self._finish_fits(cancel=True)
            begin_segment(new_sorter, detection_context(self._sorter))
            if companion:
                begin_segment(companion, detection_context(self._single or self._sorter))
            self._sorter, self._single = new_sorter, companion
            self._state.clear_sorting_state()
            self._state.set_sorter_info(
                new_sorter.name,
                new_sorter.display_name or new_sorter.name,
                new_sorter.is_calibrated,
            )
            self._state.set_calibration_status(
                calibrating=False,
                progress=0,
                message="已切换算法（未校准）",
                is_calibrated=new_sorter.is_calibrated,
            )
            return new_sorter

    def set_max_clusters(self, value: int) -> None:
        """更新最大聚类数；已选算法会按新参数重建（需重新校准）。"""
        value = max(1, int(value))
        with self._control_lock:
            if value == self._max_clusters:
                return
            sorter_name = self._sorter.name
        self.switch_sorter(sorter_name, max_units=value)

    def playback_seconds(self) -> float:
        with self._control_lock:
            source = self._source
        if source is not None and hasattr(source, "playback_seconds"):
            return float(source.playback_seconds())
        return -1.0

    def source_label(self) -> str:
        """Use only confirmed connection metadata when describing an RHX stream."""
        source = getattr(self, "_source_info", {})
        if source.get("kind") == "rhx":
            mode = source.get("mode")
            name = {"live": "实测", "simulation": "仿真", "playback": "回放"}
            return "RHX " + name.get(mode, "模式未知")
        return {"simulation": "仿真", "replay": "回放"}.get(source.get("kind"), "RHX")

    def detection_band(self) -> dict:
        """Return the connection-time band without a command from the UI."""
        return dict(getattr(self, "_source_info", {}).get("detection", {}))

    def read_only_outputs(self) -> set[int] | None:
        """Return enabled HIGH channels from the last RHX readback, without doing I/O."""
        with self._control_lock:
            source = self._source
            if not getattr(getattr(source, "config", None), "read_only", False):
                return None
            if not isinstance(source, RHXClient) or source._layout is None:
                return None
            return set(source._available_high(source._band_flags))

    def rx_stats(self) -> dict:
        with self._control_lock:
            source = self._source
            fallback = (
                self._auto_fallback | self._auto_targets.keys()
                if self._auto_threshold_enabled else None
            )
        if source is not None and hasattr(source, "rx_stats"):
            stats = dict(source.rx_stats())
            if fallback:
                # 全局值即使写入成功，也不能当成该道已确认的自动估计。
                missing = set(stats["threshold_unconfirmed"])
                warnings = [stats["threshold_warning"]] if stats["threshold_warning"] else []
                warnings.extend(
                    f"{self._state.get_channel_name(ch)} 自动阈值未确认"
                    for ch in sorted(fallback - missing)
                )
                stats["threshold_unconfirmed"] = tuple(sorted(missing | fallback))
                stats["threshold_warning"] = "、".join(warnings)
            if self._ended:
                stats["connection_state"] = "已结束"
            return stats
        return {}

    def get_recv_buffer_bytes(self) -> int:
        with self._control_lock:
            source = self._source
        if source is not None and hasattr(source, "get_recv_buffer_bytes"):
            return int(source.get_recv_buffer_bytes())
        return 0

    def set_recv_buffer_bytes(self, value: int) -> bool:
        """把接收缓冲区设置传给当前数据源；未连接时返回 True（下次连接生效）。"""
        with self._control_lock:
            source = self._source
        if source is not None and hasattr(source, "set_recv_buffer_bytes"):
            return bool(source.set_recv_buffer_bytes(int(value)))
        return True

    def _configure_model(self, model: BaseSpikeSorter) -> None:
        model.configure(self._state.sample_rate_hz, self._global_threshold_uv, self._geometry)
        if hasattr(model, "fit_on_peak_count"):
            model.fit_on_peak_count = getattr(self._source, "fit_on_peak_count", False)
        for ch, level in self._local_thresholds(self._observed_channels()).items():
            model.set_channel_threshold(ch, level)
        self._apply_artifact_rejection_locked(model)

    def _cancel_calibration(self) -> None:
        self._calib_requested = False
        self._needs_calibration_estimate = False
        self._calib_blocks.clear()
        if self._calib_task is not None:
            self._calib_task.cancel()
        self._calib_task = self._calib_model = self._calib_single = None

    def reset_data(self) -> None:
        """Seal completed results, clear the display and relearn automatic thresholds."""
        if controls := self.controls:
            controls.submit("clear", self._reset_data)
        else:
            self._reset_data()

    def _reset_data(self) -> None:
        requested = None
        estimated = {}
        deferred = self.thresholds_deferred
        if not deferred and self.controls is not None and self._auto_threshold_enabled:
            requested, estimated = self._auto_request(self._auto_threshold_multiplier)
        with self._write_thresholds(requested) as missing:
            self._settings_pending = True
            self._state.clear_data(discard_incomplete_crossings(self._sorter))
            self._cancel_calibration()
            self._finish_fits(cancel=True)
            self._restart_preprocessing()
            for model in self._models():
                context = detection_context(model)
                model.reset()
                begin_segment(model, context)
            self._sync_after_threshold_edit(estimated, missing)
            if not deferred and self._auto_threshold_enabled and requested is None:
                self._apply_threshold_to_source_locked(
                    self._observed_channels(), self._global_threshold_uv
                )
            source = self._source
            dropped = source.get_dropped_count() if source is not None else 0
            self._state.update_metrics(None, dropped)

    def request_calibration(self, duration_s: float = 2.5, min_blocks: int = 16) -> None:
        """预约后台线程攒取波形块并执行 sorter.calibrate(blocks)。"""
        with self._control_lock:
            if self._source is None or not self._source.is_connected() or not self.is_running:
                raise RuntimeError("请先连接数据源并开始采集，再执行校准分选。")
            self._cancel_calibration()
            self._calib_requested = True
            self._needs_calibration_estimate = (
                self.controls is not None and self._auto_threshold_enabled
            )
            self._calib_start_t = time.monotonic()
            self._calib_duration_s = max(0.1, float(duration_s))
            self._calib_min_blocks = max(1, int(min_blocks))
            self._calib_blocks = []
            self._state.set_calibration_status(
                calibrating=True,
                progress=5,
                message="正在收集校准波形...",
            )

    @property
    def threshold_overrides(self) -> dict[int, float]:
        """Return independent detector settings for this connection."""
        with self._control_lock:
            return self._overrides.copy()

    @property
    def threshold_settings(self) -> ThresholdPreset:
        """Return the editable preset or, without one, the committed settings."""
        with self._control_lock:
            return self._preset or ThresholdPreset(
                self._auto_threshold_enabled, self._auto_threshold_multiplier,
                self._global_threshold_uv,
            )

    @property
    def thresholds_deferred(self) -> bool:
        """Keep edits away from a stopped stream and a replacement awaiting startup."""
        with self._control_lock:
            return self._pending_source is not None or (
                self._metadata is not None and not self.can_override
            )

    @property
    def can_override(self) -> bool:
        """Allow initial configuration and live changes, never a change to a closed cut."""
        with self._control_lock:
            return (
                self.is_connected and self._pending_source is None
                and not self._ended and not self._stop_event.is_set()
                and (self.is_running or not self._state.display_finished)
            )

    def override_threshold(self, channel: int | None, value: float | None = None) -> None:
        """Set an independent threshold or restore one/all channels at a batch boundary."""
        with self._control_lock:
            if not self.can_override:
                return
            observed = set(self._observed_channels())
            if channel is not None and channel not in observed:
                raise ValueError("请先加入观察")
            if value is not None and (channel is None or not -500 <= value <= -5):
                raise ValueError("本道阈值范围为 −500 到 −5 µV")
            changed = list(self._overrides) if channel is None else [channel]
            if not changed or (channel is not None and self._overrides.get(channel) == value):
                return
            writable = self.controls is not None
            requested = {
                ch: value if value is not None else self._following_threshold(ch)
                for ch in changed if writable or ch in observed
            }
        with self._write_thresholds(requested if writable else None) as missing:
            self._threshold_boundary("channel_threshold")
            confirmed = self._local_thresholds(changed) if writable else None
            for ch in changed:
                if value is None:
                    self._overrides.pop(ch, None)
                    if confirmed is not None and self._auto_threshold_enabled:
                        if ch not in self._auto_targets and ch not in self._auto_receipts:
                            self._auto_fallback.add(ch)
                        elif ch not in missing:
                            self._remember_auto_receipts({ch: confirmed[ch]})
                else:
                    self._auto_fallback.discard(ch)
                    self._overrides[ch] = confirmed[ch] if confirmed is not None else value
            if confirmed is None:
                self._sync_thresholds(changed)
                self._apply_threshold_to_source_locked(list(requested), self._global_threshold_uv)
            else:
                self._sync_local_thresholds(confirmed)

    def _following_threshold(self, ch: int) -> float:
        if self._auto_threshold_enabled:
            if ch in self._auto_targets:
                return self._auto_targets[ch]
            values = self._auto_receipts if self.controls else self._auto_threshold_values
            return values.get(ch, self._global_threshold_uv)
        return self._global_threshold_uv

    def _sync_thresholds(self, channels: Sequence[int]) -> None:
        self._sync_local_thresholds({
            ch: self._effective_threshold(ch, self._global_threshold_uv) for ch in channels
        })

    def _effective_threshold(self, channel_index: int, fallback: float) -> float:
        if channel_index in self._overrides:
            return self._overrides[channel_index]
        if self._auto_threshold_enabled:
            return float(self._auto_threshold_values.get(int(channel_index), fallback))
        return float(fallback)

    def _apply_threshold_to_source_locked(
        self, channels: Sequence[int], threshold_uv: float
    ) -> None:
        if self._source is None or not self._source.is_connected():
            return
        for ch in channels:
            try:
                self._source.set_channel_threshold(ch, self._effective_threshold(ch, threshold_uv))
            except NotImplementedError:
                break

    def _auto_request(
        self, multiplier: float, noise: dict[int, float] | None = None
    ) -> tuple[dict[int, float], dict[int, float]]:
        with self._control_lock:
            # 主动重估用最近有效的一秒，首估和校准用采集线程交来的那一秒。
            levels = self._latest_noise if noise is None else noise
            following = [ch for ch in self._active_channels if ch not in self._overrides]
            estimates = {
                ch: -multiplier * levels[ch]
                for ch in self._overrides.keys() | set(following) if ch in levels
            }
            requested = {ch: estimates[ch] for ch in following if ch in estimates}
            if noise is None and not estimates:
                requested = self._local_thresholds(following)
            return requested, estimates

    def _sync_after_threshold_edit(self, estimated: dict[int, float], missing: set[int]) -> None:
        self._auto_threshold_values.clear()
        self._pre.reset_estimates()
        self._needs_initial_estimate = not estimated
        self._needs_calibration_estimate = False
        levels = self._local_thresholds(self._observed_channels())
        if self.controls and self._auto_threshold_enabled:
            self._record_estimate(estimated, missing)
        self._sync_local_thresholds(levels)

    def _record_estimate(
        self, estimated: dict[int, float], missing: set[int]
    ) -> dict[int, float]:
        # 新估计替代旧倍数的回执。没有噪声的独立道等恢复跟随时才用全局值。
        for ch in self._overrides:
            self._auto_receipts.pop(ch, None)
            self._auto_threshold_values.pop(ch, None)
            self._auto_targets.pop(ch, None)
            if ch in estimated:
                self._auto_targets[ch] = estimated[ch]
        confirmed = self._local_thresholds(
            [ch for ch in estimated if ch not in self._overrides and ch not in missing]
        )
        self._remember_auto_receipts(confirmed)
        return confirmed

    def _remember_auto_receipts(self, confirmed: dict[int, float]) -> None:
        for ch in confirmed:
            self._auto_targets.pop(ch, None)
        self._auto_receipts.update(confirmed)
        self._auto_fallback.difference_update(confirmed)
        self._auto_threshold_values.update(confirmed)

    def set_auto_threshold(self, enabled: bool, multiplier: float | None = None) -> None:
        """Switch detection mode at a batch boundary, keeping the manual value."""
        with self._control_lock, self._sorter_lock:
            k = self.threshold_settings.multiplier if multiplier is None else float(multiplier)
            if not np.isfinite(k) or k <= 0:
                raise ValueError("噪声倍数必须为正数")
            if self.thresholds_deferred:
                self._preset = replace(
                    self.threshold_settings, automatic=bool(enabled), multiplier=k
                )
                return
            if (
                bool(enabled) == self._auto_threshold_enabled
                and k == self._auto_threshold_multiplier
            ):
                return
        requested = None
        estimated = {}
        if self.controls:
            if enabled:
                requested, estimated = self._auto_request(k)
            else:
                requested = {
                    ch: self._global_threshold_uv
                    for ch in self.active_channels if ch not in self._overrides
                }
        with self._write_thresholds(requested) as missing:
            self._threshold_boundary("auto_on" if enabled else "auto_off")
            self._auto_threshold_enabled = bool(enabled)
            self._auto_threshold_multiplier = k
            self._sync_after_threshold_edit(estimated, missing)
            if requested is None:
                self._apply_threshold_to_source_locked(
                    self._observed_channels(), self._global_threshold_uv
                )

    def _sync_source_channels(self, source: BaseDataSource) -> None:
        # 只读连接只能选 RHX 实际在送的通道；上游改变后也以生效表为准。
        channels = getattr(source, "active_waveform_channels", None)
        if channels is not None and list(channels) != self._active_channels:
            previous = set(self._active_channels)
            self._active_channels = list(channels)
            self._state.set_active_channels(channels)
            added = [ch for ch in channels if ch not in previous]
            self._sync_local_thresholds(self._local_thresholds(added))

    def _threshold_boundary(self, reason: str, default_uv: float | None = None) -> None:
        # 控制线程等读回时可能已经停止。保留末段，只同步设备回执和检峰器。
        if self._ended or self._stop_event.is_set() or self._state.display_finished:
            if default_uv is not None:
                for model in self._models():
                    model.configure(self._state.sample_rate_hz, default_uv, self._geometry)
            return
        self._new_epoch(reason)
        for model in self._models():
            if hasattr(model, "cancel_fits"):
                model.cancel_fits()
        # 阈值改变后，不能再把上段尾部尚不完整的波形按新阈值记入下一段。
        for model in self._models():
            context = detection_context(model)
            if default_uv is not None:
                # 同时更新未出现通道的默认值。configure 会重建检峰器，随后恢复边界。
                model.configure(self._state.sample_rate_hz, default_uv, self._geometry)
            begin_segment(model, context)
        if self._calib_task is not None:
            self._cancel_calibration()
            self._state.set_calibration_status(False, 0, "阈值已变，请重新校准")

    def _run_loop(self) -> None:
        source = self._source
        assert source is not None
        ended = False
        upcoming = []
        clocked = hasattr(source, "poll_clocked_waveforms")
        read = source.poll_clocked_waveforms if clocked else source.poll_waveform_blocks
        try:
            while upcoming or not self._stop_event.is_set():
                if not upcoming and not source.is_connected():
                    self._state.set_error(getattr(source, "last_error", None) or "数据源已断开")
                    break
                connection = getattr(source, "connection_state", None)
                if connection is not None:
                    self._state.set_connection_state(connected=True, running=connection == "正常")
                    with self._control_lock, self._sorter_lock:
                        if self.controls is None or not self.controls.is_busy("channels"):
                            self._sync_source_channels(source)
                packet, upcoming = upcoming or read(max_blocks=32), []
                late = self._stop_event.is_set()
                blocks = packet if clocked else self._tag_waveforms(packet, source)
                try:
                    if hasattr(source, "poll_clocked_events"):
                        events = source.poll_clocked_events(max_events=4096)
                    else:
                        events = self._tag_events(source.poll_spike_events(max_events=4096), blocks)
                except Exception as exc:
                    self._state.set_error(f"读取事件异常：{exc}")
                    events = []
                # 预读一批真实波形。首尾不连续或已经到文件边界时绝不借用。
                lookahead = None
                future = []
                read_error = None
                if blocks and not getattr(source, "at_pass_end", False):
                    # RHX 要等下一批通过布局核对。慢放文件按采样时钟等足保护窗。
                    # 仅有处理后电压的外接块未携带原始数据流的运行信息。
                    timed = hasattr(source, "at_pass_end") or (
                        connection is not None and hasattr(blocks[-1][1], "raw_samples_uv")
                    )
                    speed = getattr(source, "speed", 1) or 1
                    idle = time.monotonic() + max(0.15, 0.03 / speed)
                    while not self._stop_event.is_set():
                        try:
                            upcoming.extend(read(max_blocks=32 - len(upcoming)))
                        except Exception as exc:
                            # 先交完已取到的批次，再报下一次读取失败。
                            read_error = exc
                            break
                        if upcoming:
                            future = (
                                [b for clock, b in upcoming if clock == blocks[-1][0]]
                                if clocked else upcoming
                            )
                            if (
                                len(upcoming) >= 32 or len(future) != len(upcoming)
                                or getattr(source, "at_pass_end", False)
                                or sum(b.samples_uv.shape[1] for b in future) >= self._guard.radius
                            ):
                                break
                        if not source.is_connected() or (
                            not timed and time.monotonic() >= idle
                        ) or getattr(source, "connection_state", None) == "部分数据流中断":
                            break
                        self._stop_event.wait(0.001)
                    if upcoming:
                        if not clocked:
                            lookahead = upcoming[0]
                        elif upcoming[0][0] == blocks[-1][0]:
                            lookahead = upcoming[0][1]
                with self._control_lock, self._sorter_lock:
                    stopping = self._stop_event.is_set()
                    if blocks and connection is None:
                        self._state.set_connection_state(connected=True, running=True)
                    if blocks or events:
                        self._ingest(blocks, events, source, late, lookahead, future)
                    if not blocks and (events or connection == "部分数据流中断"):
                        self._state.update_metrics(None, source.get_dropped_count())
                    ended = not upcoming and bool(getattr(source, "ended", False))
                    if ended or stopping or read_error is not None:
                        if upcoming:
                            rest = upcoming if clocked else self._tag_waveforms(upcoming, source)
                            self._ingest(rest, [], source, stopping=late)
                        if read_error is not None:
                            self._state.set_error(f"读取波形异常：{read_error}")
                        break
                    self._handle_calibration_step()
                if not blocks and not events:
                    self._stop_event.wait(0.005)
        except Exception as exc:
            self._state.set_error(f"采集异常：{exc}")
        finally:
            try:
                self._finish_acquisition(source, ended)
            except OSError as exc:
                # 临时文件写入失败不能显示采集中，或把不完整的历史标成成功。
                self._state.set_error(f"采集收尾失败：{exc}")
                self._state.set_connection_state(connected=source.is_connected(), running=False)

    def _tag_waveforms(
        self,
        blocks: Sequence[WaveformBlock],
        source: BaseDataSource,
    ) -> list[tuple[int, WaveformBlock]]:
        # 无独立时钟标签的拉取式数据源，必须按块切开同批中的多次回退。
        clock, end = self._clock_id, self._last_end
        new_pass = getattr(source, "replay_pass", 1) != self._replay_pass
        result = []
        for block in blocks:
            if new_pass or (end is not None and block.timestamp_start < end):
                clock += 1
                new_pass = False
                self._prior_end = max(self._prior_end or end, end) if end is not None else None
            result.append((clock, block))
            end = block.timestamp_start + block.samples_uv.shape[1]
        return result

    def _tag_events(
        self,
        events: Sequence[SpikeEvent],
        blocks: list[tuple[int, WaveformBlock]],
    ) -> list[tuple[int | None, SpikeEvent]]:
        clock = blocks[-1][0] if blocks else self._clock_id
        return [
            (None if self._prior_end is not None and ev.timestamp < self._prior_end else clock, ev)
            for ev in events
        ]

    def _ingest(
        self,
        blocks: list[tuple[int, WaveformBlock]],
        events: list[tuple[int | None, SpikeEvent]],
        source: BaseDataSource,
        stopping: bool,
        lookahead: WaveformBlock | None = None,
        future: Sequence[WaveformBlock] = (),
    ) -> None:
        from itertools import groupby

        stats = self.rx_stats()
        if not blocks:
            self._state.commit_batch([], [], events, None, stats)
        for clock, group in groupby(blocks, key=lambda pair: pair[0]):
            if clock != self._clock_id:
                # 新时钟的首批波形可能和仍可归入旧段的事件同轮到达。
                previous = [pair for pair in events if pair[0] == self._clock_id]
                if previous:
                    self._state.commit_batch([], [], previous, None, {})
                    events = [pair for pair in events if pair[0] != self._clock_id]
                self._clock_id = clock
                self._replay_pass = getattr(source, "replay_pass", 1)
                self._new_epoch("rewind", clock_id=clock, replay_pass=self._replay_pass)
                self._cancel_calibration()
                self._restart_preprocessing()
                self._auto_threshold_values.clear()
                self._finish_fits(cancel=True)
                for model in self._models():
                    model.reset()
                    self._configure_model(model)
                self._state.set_channel_thresholds(
                    self._local_thresholds(self._observed_channels())
                )
                self._state.set_calibration_status(False, 0, "时钟已重置")
            batch = [b for _, b in group]
            preview = lookahead if clock == blocks[-1][0] else None
            self._process_batch(
                batch, events, stats, source, stopping, preview,
                (future or [preview]) if preview else ()
            )
            events = []
            last = batch[-1]
            self._last_end = last.timestamp_start + last.samples_uv.shape[1]

    def _record_settings(self) -> None:
        sorter = self._sorter
        parameters = dict(getattr(sorter, "learning_parameters", {}))
        for name in (
            "max_units", "max_units_per_channel", "max_units_per_group", "pre_samples",
            "post_samples", "refractory_ms", "peak_search_window", "min_abs_threshold_uv",
            "max_group_size", "spatial_radius_um", "min_calib_spikes", "min_cosine_similarity",
            "rejection_sigma", "min_rejection_distance", "cluster_method", "use_spikeinterface",
            "max_abs_artifact_uv",
        ):
            if hasattr(sorter, "_" + name):
                parameters[name] = getattr(sorter, "_" + name)
        if hasattr(sorter, "cluster_method"):
            parameters["cluster_method"] = sorter.cluster_method
        threshold = (
            {"mode": "automatic", "multiplier": self._auto_threshold_multiplier,
             "window_samples": self._pre.window}
            if self._auto_threshold_enabled else
            {"mode": "manual", "manual_uv": self._global_threshold_uv}
        )
        settings = {
            "sorter": sorter.name, "parameters": parameters,
            "threshold": {**threshold, "overrides_uv": self._overrides},
            "filter": {
                "harmonic_notch": self._pre.harmonic_notch, "notch_width_hz": 4,
                "reference": "good_channel_median" if self._pre.car else "none",
                "mask_bad_channels": self._pre.mask_bad_channels,
                "suppress_synchronous": self._reject_coincident_artifacts,
                "rail_uv": getattr(self, "_source_info", {}).get("rail_uv", (-6390, 6390)),
                "saturated_fraction": 0.001, "rail_padding_ms": 10,
                "jump_uv_per_sample": 100, "bin_ms": 0.5,
                "minimum_channels": 8, "minimum_fraction": 0.5,
                "settling_fraction": 0.01,
            },
        }
        self._state.record_settings(
            json.dumps(getattr(self, "_source_info", {})), json.dumps(settings)
        )
        self._settings_pending = False

    def _process_batch(
        self,
        blocks: list[WaveformBlock],
        events: list[tuple[int | None, SpikeEvent]],
        stats: dict,
        source: BaseDataSource,
        stopping: bool,
        lookahead: WaveformBlock | None = None,
        future: Sequence[WaveformBlock] = (),
    ) -> None:
        started = time.perf_counter()
        if self._settings_pending:
            self._record_settings()
        snippets = []
        templates = None
        # 文件已读出的批次属于本圈。停止后只结清这些数据，不再读下一圈。
        stopping = stopping and not getattr(source, "finish_read_on_stop", False)
        skip = "停止后尚未派发" if stopping else ""
        parts, single = [], []
        if not stopping:
            try:
                self._pre.automatic = self._auto_threshold_enabled
                self._pre.manual = set(self._overrides)
                bad = {c for c, kind in self._pre.classes.items() if kind in ("open", "short")}
                for n, raw in enumerate(blocks):
                    windows = self._guard.inspect(
                        raw, [*blocks[n+1:], *future], bad | self._pre.abnormal_channels,
                        self._reject_coincident_artifacts,
                    )
                    self._pre.raw_jumps = tuple(w for w in windows if w.reason == "共模")
                    pieces = self._pre.process(raw)
                    for i, piece in enumerate(pieces):
                        if windows:
                            a = piece.block.timestamp_start
                            b = a + piece.block.samples_uv.shape[1]
                            clipped = tuple(
                                w._replace(start_sample=max(a, w.start_sample),
                                           end_sample=min(b, w.end_sample))
                                for w in windows if w.start_sample < b and w.end_sample > a
                            )
                            piece = replace(piece, intervals=(*piece.intervals, *clipped))
                        if raw is blocks[-1] and i == len(pieces) - 1 and lookahead is not None:
                            preview = self._pre.preview(lookahead)
                            for model in self._models():
                                set_lookahead(model, preview)
                        snippets.extend(self._sorter.process_block(piece.block))
                        if self._single:
                            single.extend(self._single.process_block(piece.block))
                        # 自动滚动属于同一分段，用样点记录每次生效。用户主动改设置才换段。
                        if piece.updates:
                            changes = self._apply_mad(piece.updates)
                            piece = replace(piece, updates=changes)
                        parts.append(piece)
                lookup = getattr(self._sorter, "template_channel_for", None)
                if lookup is not None:
                    templates = [lookup(s) for s in snippets]
            except Exception as exc:
                skip = f"分选失败：{exc}"
                self._state.set_error(skip)
        if not skip:
            blocks = [part.block for part in parts]
        self._state.commit_batch(
            blocks, snippets, events, templates, stats, skip, processed=parts, single=single
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        self._state.update_metrics(latency_ms, source.get_dropped_count())
        if skip:
            if not stopping:
                # 本批电压不入账，已用于检峰的自动阈值仍从下一有效块沿用。
                self._state.set_channel_thresholds(self._auto_threshold_values | self._overrides)
                self._restart_preprocessing()
                for model in self._models():
                    begin_segment(model)
            return
        if self._calib_requested:
            self._calib_blocks.extend(blocks)

    def _apply_mad(self, values: dict[int, float]) -> dict[int, float]:
        if self.controls is not None:
            # 预处理仍须每秒测噪声来识别异常。只在首估和校准时自动发一轮命令。
            self._latest_noise.update(values)
            if (
                self._auto_threshold_enabled
                and (self._needs_initial_estimate or self._needs_calibration_estimate)
                and not self.controls.is_busy("rolling")
            ):
                self.controls.submit("rolling", lambda: self._apply_auto_estimate(values))
            return {}
        if not self._auto_threshold_enabled:
            return {}
        thresholds = {ch: -self._auto_threshold_multiplier * v for ch, v in values.items()}
        self._auto_threshold_values.update(thresholds)
        # 保留自动估计，恢复跟随时可以直接用本秒估计值。
        for ch in self._overrides:
            thresholds.pop(ch, None)
        for model in self._models():
            for ch, thr in thresholds.items():
                model.set_channel_threshold(ch, thr)
        return thresholds

    def _apply_auto_estimate(self, noise: dict[int, float]) -> None:
        with self._control_lock:
            if self.thresholds_deferred or not self._auto_threshold_enabled or not (
                self._needs_initial_estimate or self._needs_calibration_estimate
            ):
                return
            requested, estimated = self._auto_request(self._auto_threshold_multiplier, noise)
            if not estimated:
                return
            # 读回失败也不能每秒重写。该道保留最后一次确认值，等用户下次重估。
            self._needs_initial_estimate = self._needs_calibration_estimate = False
        with self._write_thresholds(requested) as missing:
            confirmed = self._record_estimate(estimated, missing)
            self._sync_local_thresholds(confirmed)

    def _handle_calibration_step(self) -> None:
        if self._calib_task is not None:
            if self._calib_task.done():
                self._apply_calibration()
            return
        if not self._calib_requested:
            return
        elapsed = time.monotonic() - (self._calib_start_t or time.monotonic())
        enough = (
            elapsed >= self._calib_duration_s and len(self._calib_blocks) >= self._calib_min_blocks
        )
        if not enough and elapsed < self._calib_duration_s + 2.0:
            progress = 5 + int(75 * min(1.0, elapsed / self._calib_duration_s))
            self._state.set_calibration_status(
                True, progress, f"正在收集校准波形（已攒 {len(self._calib_blocks)} 块）..."
            )
            return
        if self.controls is not None and self.controls.is_busy("rolling"):
            # 等下一轮轮询再拟合，模型也要用读回值；采集线程不等网络。
            return
        self._calib_requested = False
        self._needs_calibration_estimate = False
        if not self._calib_blocks:
            self._state.set_calibration_status(False, 0, "校准失败：未采集到波形块")
            return
        # 拟合任务只持有独立模型和已取出的块。只有轮询线程可在整批提交后换模型。
        model = self._make_sorter(self._sorter.name, self._max_clusters)
        self._configure_model(model)
        if self._calib_pool is None:
            self._calib_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="IntanCalib")
        self._state.set_calibration_status(True, 85, "正在拟合特征与神经元模板...")
        self._calib_model = model
        companion = self._companion(model)
        if companion:
            self._configure_model(companion)
        self._calib_single = companion
        blocks = self._calib_blocks

        def fit() -> list[UnitTemplate]:
            """Fit both private copies without touching live models or Qt objects."""
            templates = model.calibrate(blocks)
            if companion:
                companion.calibrate(blocks)
            return templates

        self._calib_task = self._calib_pool.submit(fit)
        self._calib_blocks = []

    def _apply_calibration(self) -> None:
        model, task = self._calib_model, self._calib_task
        assert model is not None and task is not None
        companion = self._calib_single
        self._calib_model = self._calib_task = self._calib_single = None
        try:
            templates = task.result()
        except Exception as exc:
            self._state.set_calibration_status(False, 0, f"校准失败：{exc}")
            self._state.set_error(f"校准失败：{exc}")
            return
        self._new_epoch("calibration")
        self._finish_fits(cancel=True)
        begin_segment(model, detection_context(self._sorter))
        if companion:
            begin_segment(companion, detection_context(self._single or self._sorter))
        self._sorter, self._single = model, companion
        for active in self._models():
            self._apply_artifact_rejection_locked(active)
            for ch, value in (self._auto_threshold_values | self._overrides).items():
                active.set_channel_threshold(ch, value)
        self._state.clear_sorting_state()
        self._state.set_templates(templates, is_calibrated=model.is_calibrated)
        if templates:
            ch_count = len({tpl.channel_index for tpl in templates})
            msg = f"校准完成：已发现 {len(templates)} 个单元（{ch_count} 通道）"
        elif model.is_calibrated:
            msg = "校准完成（基线检波模式）"
        else:
            msg = "校准完成：有效 Spike 不足，暂未形成模板"
        self._state.set_calibration_status(
            False, 100 if model.is_calibrated else 0, msg, is_calibrated=model.is_calibrated
        )
