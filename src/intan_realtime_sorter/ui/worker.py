"""后台采集轮询、在线分选与模型校准工作线程。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

from ..core.types import AcquisitionMetadata, WaveformBlock
from ..io.base import BaseDataSource
from ..sorting import BaseSpikeSorter, create_sorter
from .state import UIStateStore


class AcquisitionWorker:
    """协调采集、在线分选和界面。控制锁保护单块处理，拟合独立模型时不持锁。"""

    def __init__(
        self,
        state: UIStateStore,
        sorter_name: str = "pca_gmm_online",
        global_threshold_uv: float = -50.0,
    ) -> None:
        self._state = state
        # 只有生命周期调用方持有此锁。join 时释放轮询线程所需的控制锁。
        self._lifecycle_lock = threading.RLock()
        self._control_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._fit_thread: threading.Thread | None = None
        self._source: BaseDataSource | None = None
        self._active_channels = state.get_active_channels()
        self._global_threshold_uv = float(global_threshold_uv)
        self._reject_coincident_artifacts = True
        self._layout_generation = 0
        self._discarded_blocks = 0
        self._sorter = self._new_sorter(sorter_name, state.sample_rate_hz)
        self._publish_sorter()
        self._calib_requested = False
        self._calib_generation = 0
        self._calib_start_t = 0.0
        self._calib_duration_s = 2.5
        self._calib_min_blocks = 16
        self._calib_blocks: list[WaveformBlock] = []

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
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def active_channels(self) -> list[int]:
        with self._control_lock:
            return list(self._active_channels)

    @property
    def calibration_backend(self) -> str | None:
        with self._control_lock:
            return getattr(self._sorter, "calibration_backend", None)

    @property
    def global_threshold_uv(self) -> float:
        with self._control_lock:
            return self._global_threshold_uv

    def _new_sorter(
        self, name: str, rate: float, threshold: float | None = None
    ) -> BaseSpikeSorter:
        sorter = create_sorter(name)
        sorter.configure(
            sample_rate_hz=rate,
            thresholds_uv=self._global_threshold_uv if threshold is None else threshold,
        )
        self._apply_artifact_rejection_locked(sorter)
        return sorter

    def _publish_sorter(self) -> None:
        sorter = self._sorter
        self._state.set_sorter_info(
            sorter.name, sorter.display_name or sorter.name, sorter.is_calibrated
        )

    def _cancel_calibration(self) -> None:
        self._calib_generation += 1
        self._calib_requested = False
        self._calib_blocks.clear()
        calibrated = self._sorter.is_calibrated
        self._state.set_calibration_status(
            False, 100 if calibrated else 0, "已校准" if calibrated else "未校准", calibrated
        )

    def connect(self, source: BaseDataSource) -> AcquisitionMetadata:
        """连接和配置全部成功后一次发布新会话。"""
        with self._lifecycle_lock:
            if self._source is not None:
                self.disconnect()
            with self._control_lock:
                try:
                    meta = source.connect()
                    if meta.num_channels <= 0 or meta.sample_rate_hz <= 0:
                        raise ValueError("无有效采集通道或采样率")
                    active = [c for c in self._active_channels if 0 <= c < meta.num_channels]
                    active = active or list(range(min(16, meta.num_channels)))
                    normalize = getattr(source, "normalize_threshold_uv", float)
                    threshold = normalize(self._global_threshold_uv)
                    sorter = self._new_sorter(self._sorter.name, meta.sample_rate_hz, threshold)
                    source.set_active_waveform_channels(active)
                    self._set_source_threshold(source, active, threshold)
                except Exception:
                    source.disconnect()
                    raise
                self._source = source
                self._global_threshold_uv = threshold
                self._active_channels = active
                self._layout_generation += 1
                self._discarded_blocks = 0
                self._sorter = sorter
                self._state.set_metadata(meta)
                self._state.set_active_channels(active)
                self._publish_sorter()
                self._state.set_connection_state(connected=True, running=False)
                return meta

    def disconnect(self) -> None:
        with self._lifecycle_lock:
            self.stop_acquisition()
            with self._control_lock:
                source, self._source = self._source, None
                self._layout_generation += 1
                self._sorter.reset()
                self._state.reset_session()
                if source is not None:
                    source.disconnect()

    def start_acquisition(self) -> None:
        with self._lifecycle_lock, self._control_lock:
            if self._source is None or not self._source.is_connected():
                raise RuntimeError("请先连接数据源，再开始采集。")
            if self._thread is not None and self._thread.is_alive():
                return
            try:
                self._source.start_acquisition()
            except Exception:
                self._state.set_connection_state(self._source.is_connected(), False)
                raise
            if getattr(self._source, "restart_resets_timeline", False):
                self._sorter.reset()
                self._state.reset_session()
                self._discarded_blocks = 0
                self._publish_sorter()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop, args=(self._source,), name="IntanSorterWorker", daemon=True
            )
            self._state.set_connection_state(connected=True, running=True)
            self._state.set_error("")
            self._thread.start()

    def stop_acquisition(self) -> None:
        with self._lifecycle_lock:
            with self._control_lock:
                self._stop_event.set()
                self._cancel_calibration()
                thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
                if thread.is_alive():
                    raise RuntimeError("采集轮询线程尚未退出，无法重用数据源")
            with self._control_lock:
                self._thread = None
                if self._source is not None:
                    self._source.stop_acquisition()
                self._state.set_connection_state(self.is_connected, False)

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        """先确认设备端订阅，再切换界面；失败时回滚，无法确认则断开。"""
        with self._control_lock:
            total = self._state.get_status_snapshot().total_channels
            cleaned = list(dict.fromkeys(map(int, channel_indices)))
            if not cleaned:
                raise ValueError("激活通道列表不能为空")
            if min(cleaned) < 0 or max(cleaned) >= total:
                raise ValueError(f"通道索引超出范围 [0, {total - 1}]")
            if cleaned == self._active_channels:
                return

            source = self._source
            if source is not None and source.is_connected():
                try:
                    source.set_active_waveform_channels(cleaned)
                    self._set_source_threshold(source, cleaned, self._global_threshold_uv)
                except Exception as exc:
                    if source.is_connected():
                        try:
                            source.set_active_waveform_channels(self._active_channels)
                        except Exception:
                            source.disconnect()
                    if not source.is_connected():
                        self._state.set_connection_state(False, False)
                    self._state.set_error(f"切换通道失败：{exc}")
                    raise

            self._cancel_calibration()
            self._layout_generation += 1
            if self._sorter.supports_multichannel and set(cleaned) != set(self._active_channels):
                self._sorter.reset()
                self._state.clear_sorting_state()
                self._state.set_calibration_status(False, 0, "通道组已变更，请重新校准", False)
            self._active_channels = cleaned
            for ch in cleaned:
                self._sorter.set_channel_threshold(ch, self._global_threshold_uv)
            self._state.set_active_channels(cleaned)
            self._state.set_error("")

    def set_global_threshold(self, threshold_uv: float) -> None:
        with self._control_lock:
            thr = float(threshold_uv)
            if self._source is not None and self._source.is_connected():
                normalize = getattr(self._source, "normalize_threshold_uv", float)
                thr = normalize(thr)
                try:
                    self._set_source_threshold(self._source, self._active_channels, thr)
                except Exception as exc:
                    self._state.set_connection_state(
                        self.is_connected, self.is_running and self.is_connected
                    )
                    self._state.set_error(f"更新阈值失败：{exc}")
                    raise
            self._cancel_calibration()
            self._global_threshold_uv = thr
            for ch in self._active_channels:
                self._sorter.set_channel_threshold(ch, thr)

    @staticmethod
    def _set_source_threshold(
        source: BaseDataSource, channels: Sequence[int], threshold_uv: float
    ) -> None:
        batch = getattr(source, "set_channel_thresholds", None)
        if callable(batch):
            batch(channels, threshold_uv)
            return
        for ch in channels:
            try:
                source.set_channel_threshold(ch, threshold_uv)
            except NotImplementedError:
                break

    def set_artifact_rejection(self, enabled: bool) -> None:
        with self._control_lock:
            self._cancel_calibration()
            self._reject_coincident_artifacts = bool(enabled)
            self._apply_artifact_rejection_locked(self._sorter)

    def _apply_artifact_rejection_locked(self, sorter: BaseSpikeSorter) -> None:
        setter = getattr(sorter, "set_coincident_artifact_rejection", None)
        if callable(setter):
            setter(self._reject_coincident_artifacts)

    def switch_sorter(self, sorter_name: str) -> BaseSpikeSorter:
        with self._control_lock:
            sorter = self._new_sorter(sorter_name, self._state.sample_rate_hz)
            self._sorter = sorter
            self._cancel_calibration()
            self._state.clear_sorting_state()
            self._state.set_suppressed_artifact_count(0)
            self._state.reset_latency_metrics()
            self._state.set_fit_duration(0.0)
            self._publish_sorter()
            return sorter

    def request_calibration(self, duration_s: float = 2.5, min_blocks: int = 16) -> None:
        with self._control_lock:
            if not self.is_connected or not self.is_running:
                raise RuntimeError("请先连接数据源并开始采集，再执行校准分选。")
            if self._fit_thread is not None and self._fit_thread.is_alive():
                raise RuntimeError("上一次模型拟合尚未结束，请稍后重试")
            self._calib_generation += 1
            self._calib_requested = True
            self._calib_start_t = time.monotonic()
            self._calib_duration_s = max(0.1, float(duration_s))
            self._calib_min_blocks = max(1, int(min_blocks))
            self._calib_blocks = []
            self._state.set_error("")
            self._state.set_calibration_status(True, 5, "正在收集校准波形...")

    def _update_metrics(self, source: BaseDataSource, block_ms: float | None) -> None:
        get_counts = getattr(source, "get_drop_counts", None)
        if get_counts is None:
            total, events = source.get_dropped_count(), None
        else:
            blocks, events = get_counts()
            total = blocks + events
        self._state.update_metrics(block_ms, total + self._discarded_blocks, events)

    def _run_loop(self, source: BaseDataSource) -> None:
        try:
            while not self._stop_event.is_set():
                with self._control_lock:
                    if self._stop_event.is_set():
                        return
                    error = getattr(source, "last_error", None)
                    if error or not source.is_connected():
                        raise RuntimeError(error or "数据源意外断开")
                    # 1024 路模拟源每 32 块约有 4600 个事件。积压时也要及时清空
                    # 全阵列事件队列，缩短两次读取之间连续处理波形的时间。
                    events = source.poll_spike_events(max_events=16384)
                    if events:
                        self._state.record_spike_events(events)
                    blocks = source.poll_waveform_blocks(max_blocks=8)
                    generation = self._layout_generation
                    active = self._active_channels
                    # 模拟源、回放源在换组瞬间可能还有旧布局块排队。
                    valid = [b for b in blocks if b.channel_indices.tolist() == active]
                    self._discarded_blocks += len(blocks) - len(valid)
                    self._handle_calibration_step(valid)
                    if not valid and not events and getattr(source, "exhausted", False):
                        self._cancel_calibration()
                        self._state.set_connection_state(source.is_connected(), False)
                        return

                for idx, block in enumerate(valid):
                    with self._control_lock:
                        if self._stop_event.is_set():
                            return
                        if generation != self._layout_generation:
                            self._discarded_blocks += len(valid) - idx
                            break
                        self._state.record_focused_trace(block)
                        t0 = time.perf_counter()
                        snippets = self._sorter.process_block(block)
                        block_ms = (time.perf_counter() - t0) * 1000
                        self._state.record_snippets(snippets)
                        self._update_metrics(source, block_ms)
                with self._control_lock:
                    self._state.set_suppressed_artifact_count(
                        int(getattr(self._sorter, "suppressed_artifact_count", 0))
                    )
                    self._state.set_stream_metrics(
                        getattr(source, "stream_gaps", 0),
                        getattr(source, "layout_switches", 0),
                        getattr(source, "pending_waveform_blocks", None),
                    )
                    if not valid:
                        self._update_metrics(source, None)
                if not blocks and not events:
                    self._stop_event.wait(0.003)
        except Exception as exc:
            with self._control_lock:
                if self._stop_event.is_set():
                    return
                self._stop_event.set()
                self._cancel_calibration()
                self._state.set_connection_state(False, False)
                self._state.set_error(f"采集已中止：{exc}")
                source.disconnect()

    def _handle_calibration_step(self, blocks: Sequence[WaveformBlock]) -> None:
        """持有控制锁时收集校准数据，拟合交给独立实例，继续消费在线数据。"""
        if not self._calib_requested:
            return
        self._calib_blocks.extend(blocks)
        elapsed = time.monotonic() - self._calib_start_t
        progress = 5 + int(75 * min(1.0, elapsed / self._calib_duration_s))
        if elapsed < self._calib_duration_s or (
            len(self._calib_blocks) < self._calib_min_blocks
            and elapsed < self._calib_duration_s + 2.0
        ):
            self._state.set_calibration_status(
                True, progress, f"正在收集校准波形（已攒 {len(self._calib_blocks)} 块）..."
            )
            return
        if len(self._calib_blocks) < self._calib_min_blocks:
            self._cancel_calibration()
            self._state.set_error("校准失败：未采集到足够的波形块")
            return
        self._calib_requested = False
        data, self._calib_blocks = self._calib_blocks, []
        candidate = self._new_sorter(self._sorter.name, self._state.sample_rate_hz)
        self._state.set_calibration_status(True, 85, "正在拟合特征与神经元模板...")
        self._fit_thread = threading.Thread(
            target=self._fit_model,
            args=(candidate, data, self._calib_generation),
            name="IntanCalibration",
            daemon=True,
        )
        self._fit_thread.start()

    def _fit_model(
        self, candidate: BaseSpikeSorter, blocks: list[WaveformBlock], generation: int
    ) -> None:
        t0 = time.perf_counter()
        try:
            templates = candidate.calibrate(blocks)
        except Exception as exc:
            with self._control_lock:
                if generation == self._calib_generation:
                    self._cancel_calibration()
                    self._state.set_error(f"校准失败：{exc}")
            return
        duration = (time.perf_counter() - t0) * 1000
        with self._control_lock:
            if generation != self._calib_generation or not self.is_running:
                return
            self._sorter = candidate
            self._state.clear_sorting_state()
            self._state.set_templates(templates, is_calibrated=candidate.is_calibrated)
            self._state.reset_latency_metrics()
            self._state.set_fit_duration(duration)
            self._publish_sorter()
            if templates:
                channels = len({tpl.channel_index for tpl in templates})
                msg = f"校准完成：已发现 {len(templates)} 个单元（{channels} 通道）"
            elif candidate.is_calibrated:
                msg = "校准完成（基线检波模式）"
            else:
                msg = "校准完成：有效 Spike 不足，暂未形成模板"
            backend = getattr(candidate, "calibration_backend", None)
            if backend:
                msg += f" · {backend}"
            self._state.set_calibration_status(
                False, 100 if candidate.is_calibrated else 0, msg, candidate.is_calibrated
            )
