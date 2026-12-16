"""后台采集轮询、在线分选与模型校准工作线程。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..core.export import export_session_bundle
from ..core.types import AcquisitionMetadata, WaveformBlock
from ..io.base import BaseDataSource
from ..sorting import BaseSpikeSorter, create_sorter
from ..sorting.preprocessing import OnlinePreprocessor
from .state import UIStateStore


class AcquisitionWorker:
    """协调 BaseDataSource、BaseSpikeSorter 与 UIStateStore 的后台工作引擎。

    所有耗时的采集轮询、校准聚类（``calibrate``）与块级分选（``process_block``）
    均在后台线程执行，绝不阻塞 Qt 主线程。
    """

    def __init__(
        self,
        state: UIStateStore,
        sorter_name: str = "pca_gmm_online",
        global_threshold_uv: float = -50.0,
        max_clusters: int = 4,
    ) -> None:
        self._state = state
        self._control_lock = threading.RLock()
        self._sorter_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._io_lock = threading.RLock()
        self._mode = "manual"
        self._manual = {}
        self._sent_thresholds = {}
        self._options = {}
        self._impedances = {}
        self._config_generation = 0
        self._pre = OnlinePreprocessor(state.sample_rate_hz)
        self._source: BaseDataSource | None = None
        self._metadata: AcquisitionMetadata | None = None
        self._active_channels: list[int] = list(state.get_active_channels())
        self._global_threshold_uv: float = float(global_threshold_uv)
        self._max_clusters = max(1, int(max_clusters))
        self._auto_threshold_enabled = False
        self._auto_threshold_multiplier = 3.5
        self._auto_threshold_min_uv = 18.0
        self._auto_threshold_values: dict[int, float] = {}
        self._auto_threshold_blocks: list[WaveformBlock] = []
        self._auto_threshold_done = False
        self._reject_coincident_artifacts = False

        self._sorter: BaseSpikeSorter = self._make_sorter(sorter_name, self._max_clusters)
        self._sorter.configure(
            sample_rate_hz=state.sample_rate_hz, thresholds_uv=self._global_threshold_uv
        )
        self._apply_artifact_rejection_locked(self._sorter)
        self._state.set_sorter_info(
            self._sorter.name,
            self._sorter.display_name or self._sorter.name,
            self._sorter.is_calibrated,
        )

        # 校准状态仅受 _control_lock 保护
        self._calib_requested = False
        self._calib_generation = 0
        self._calib_start_t: float | None = None
        self._calib_duration_s: float = 2.5
        self._calib_min_blocks: int = 16
        self._calib_blocks: list[WaveformBlock] = []

    @property
    def supports_artifact_rejection(self) -> bool:
        """Report the installed plugin capability."""
        return callable(getattr(self._sorter, "set_coincident_artifact_rejection", None))

    def control_replay(self, *, paused: bool | None = None, speed: float | None = None) -> None:
        """Change playback pacing without resetting the sample clock."""
        with self._io_lock:
            source = self._source
            if source is not None:
                if paused is not None:
                    source.pause() if paused else source.resume()
                if speed is not None:
                    source.set_speed(speed)

    def set_artifact_rejection(self, enabled: bool) -> None:
        """开/关跨通道同步伪迹抑制。"""
        flag = bool(enabled)
        with self._control_lock:
            self._reject_coincident_artifacts = flag
            with self._sorter_lock:
                self._apply_artifact_rejection_locked(self._sorter)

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
    def auto_threshold_values(self) -> dict[int, float]:
        with self._control_lock:
            return dict(self._auto_threshold_values)

    @property
    def session_id(self) -> int:
        """Current acquisition session."""
        return self._state.session_id

    @property
    def epoch_id(self) -> int:
        """Current algorithm epoch."""
        return self._state.epoch_id

    def _token(self) -> tuple:
        return self.session_id, self.epoch_id, self._config_generation

    def _configure(self, sorter: BaseSpikeSorter) -> None:
        sorter.configure(self._state.sample_rate_hz, self._global_threshold_uv)
        overrides = self._manual.copy()
        if self._auto_threshold_enabled:
            overrides.update(self._auto_threshold_values)
        overrides.update(self._values())
        for ch, thr in overrides.items():
            sorter.set_channel_threshold(ch, thr)
        self._apply_artifact_rejection_locked(sorter)

    def _values(self) -> dict:
        return {
            ch: self._effective_threshold(ch, self._global_threshold_uv)
            for ch in self._active_channels
        }

    def _sync_thresholds(self) -> None:
        # 网络串行化放在控制锁之外，写之前重新取最新配置。
        with self._io_lock:
            with self._control_lock:
                source = self._source
                values = self._values()
            if source is not None:
                for ch, thr in values.items():
                    try:
                        if self._sent_thresholds.get(ch) == thr:
                            continue
                        source.set_channel_threshold(ch, thr)
                        self._sent_thresholds[ch] = thr
                    except NotImplementedError:
                        break

    def _apply_values(self) -> None:
        values = self._values()
        with self._sorter_lock:
            for ch, thr in values.items():
                self._sorter.set_channel_threshold(ch, thr)
        self._state.set_channel_thresholds(values)

    def connect(self, source: BaseDataSource) -> AcquisitionMetadata:
        """Start a clean session after the source has been probed."""
        if self._source is not None:
            self.disconnect()
        meta = source.connect()
        try:
            active = [ch for ch in self.active_channels if ch < meta.num_channels]
            active = active or list(range(min(16, meta.num_channels)))
            source.set_active_waveform_channels(active)
            impedances = getattr(source, "get_channel_impedances", dict)()
            with self._control_lock:
                self._source = source
                self._metadata = meta
                self._active_channels = active
                self._manual.clear()
                self._sent_thresholds.clear()
                self._reset_auto()
                self._impedances = impedances
                self._pre = OnlinePreprocessor(meta.sample_rate_hz, impedances, **self._options)
                self._state.set_metadata(meta, impedances)
                self._state.set_active_channels(active)
                self._state.set_channel_thresholds(self._values())
                with self._sorter_lock:
                    self._sorter = self._make_sorter(self._sorter.name, self._max_clusters)
                    self._configure(self._sorter)
                self._state.set_connection_state(True, False)
            self._sync_thresholds()
            return meta
        except Exception:
            self._source = None
            self._state.set_connection_state(False, False)
            source.disconnect()
            raise

    def disconnect(self) -> None:
        """Stop polling before closing the source outside both processing locks."""
        try:
            self.stop_acquisition()
        finally:
            with self._control_lock:
                source, self._source = self._source, None
                self._metadata = None
                self._reset_auto()
                self._state.set_connection_state(False, False)
            if source is not None:
                with self._io_lock:
                    source.disconnect()

    def start_acquisition(self) -> None:
        """Start the source first and only report running after success."""
        with self._control_lock:
            source = self._source
            if self.is_running:
                return
        if source is None or not source.is_connected():
            raise RuntimeError("请先连接数据源")
        source.start_acquisition()
        with self._control_lock:
            if source is not self._source:
                return
            active = list(getattr(source, "active_waveform_channels", self._active_channels))
            if active != self._active_channels:
                self._active_channels = active
                self._state.set_active_channels(active)
                self._apply_values()
            self._auto_threshold_blocks.clear()
            self._auto_threshold_done = False
            self._stop_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(self._stop_event,),
                name="IntanSorterWorker",
                daemon=True,
            )
            self._state.set_connection_state(True, True)
            self._state.set_error("")
            self._thread.start()

    def stop_acquisition(self) -> None:
        """Cancel pending work before waiting without a control lock."""
        with self._control_lock:
            self._stop_event.set()
            self._calib_requested = False
            self._calib_blocks.clear()
            self._calib_generation += 1
            self._config_generation += 1
            source = self._source
            thread = self._thread
            self._thread = None
        if thread and thread is not threading.current_thread():
            thread.join(2.0)
        if source is not None:
            source.stop_acquisition()
        self._state.set_connection_state(source is not None, False)
        self._state.set_calibration_status(False, 0, "已停止")

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        """Publish a layout only after the source accepts the change."""
        cleaned = list(dict.fromkeys(map(int, channel_indices)))
        with self._io_lock:
            with self._control_lock:
                source = self._source
                total = self._metadata.num_channels if self._metadata else 1024
                if not cleaned or min(cleaned) < 0 or max(cleaned) >= total:
                    raise ValueError("激活通道列表为空或越界")
                if cleaned == self._active_channels:
                    return
            if source:
                source.set_active_waveform_channels(cleaned)
                cleaned = list(getattr(source, "active_waveform_channels", cleaned))
            with self._control_lock:
                self._config_generation += 1
                self._calib_generation += 1
                self._calib_blocks.clear()
                self._active_channels = cleaned
                self._auto_threshold_blocks.clear()
                self._auto_threshold_done = False
                self._state.set_active_channels(cleaned)
                self._apply_values()
            self._sync_thresholds()

    def set_global_threshold(self, threshold_uv: float) -> None:
        """Change the global default without replacing automatic values."""
        with self._control_lock:
            self._global_threshold_uv = float(threshold_uv)
            self._apply_values()
        self._sync_thresholds()

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        """Set a manual per-channel override."""
        with self._control_lock:
            self._manual[channel_index] = float(threshold_uv)
            self._apply_values()
        self._sync_thresholds()

    def switch_sorter(self, sorter_name: str, max_units: int | None = None) -> BaseSpikeSorter:
        """运行中热切换 BaseSpikeSorter 插件并清空旧分选状态。"""
        with self._control_lock:
            max_units = self._max_clusters if max_units is None else max(1, int(max_units))
            self._max_clusters = max_units
            new_sorter = self._make_sorter(sorter_name, max_units)
            self._calib_requested = False
            self._calib_blocks.clear()
            self._calib_generation += 1
            self._configure(new_sorter)
            with self._sorter_lock:
                self._sorter = new_sorter
            self._state.clear_sorting_state(new_sorter.name)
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

    def rx_stats(self) -> dict:
        with self._control_lock:
            source = self._source
        if source is not None and hasattr(source, "rx_stats"):
            return dict(source.rx_stats())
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

    def reset_data(self) -> None:
        """清空已累积的波形/Spike/模板与分选模型，保留采集连接和运行状态。"""
        with self._control_lock:
            self._calib_requested = False
            self._calib_generation += 1
            self._calib_blocks.clear()
            self._reset_auto()
            self.switch_sorter(self._sorter.name)
            self._state.clear_data()
            self._state.set_channel_thresholds(self._values())
        self._sync_thresholds()

    def set_preprocessing_options(
        self, *, harmonic_notch: bool = False, car: bool = False, mask_bad_channels: bool = False
    ) -> None:
        """Start a clean algorithm segment for the new filter chain."""
        with self._control_lock:
            self._options = dict(
                harmonic_notch=harmonic_notch, car=car, mask_bad_channels=mask_bad_channels
            )
            self._pre = OnlinePreprocessor(
                self._state.sample_rate_hz, self._impedances, **self._options
            )
            self._reset_auto()
            self.switch_sorter(self._sorter.name)
            self._state.set_channel_thresholds(self._values())
        self._sync_thresholds()

    def export_snapshot(self, output_dir: str | Path) -> Path:
        """Write all segments of the current session."""
        return export_session_bundle(output_dir, self._state.statistics_copy())

    def request_calibration(self, duration_s: float = 2.5, min_blocks: int = 16) -> None:
        """预约后台线程攒取波形块并执行 sorter.calibrate(blocks)。"""
        with self._control_lock:
            if self._source is None or not self._source.is_connected() or not self.is_running:
                raise RuntimeError("请先连接数据源并开始采集，再执行校准分选。")
            self._calib_generation += 1
            self._calib_requested = True
            self._calib_start_t = time.monotonic()
            self._calib_duration_s = max(0.1, float(duration_s))
            self._calib_min_blocks = max(1, int(min_blocks))
            self._calib_blocks = []
            self._state.set_calibration_status(
                calibrating=True,
                progress=5,
                message="正在收集校准波形...",
            )

    def _effective_threshold(self, channel_index: int, fallback: float) -> float:
        fallback = self._manual.get(channel_index, fallback)
        if self._auto_threshold_enabled:
            return self._auto_threshold_values.get(channel_index, fallback)
        return fallback

    def _reset_auto(self) -> None:
        self._auto_threshold_values.clear()
        self._auto_threshold_blocks.clear()
        self._auto_threshold_done = False
        self._config_generation += 1

    def clear_auto_thresholds(self) -> None:
        """Invalidate cached and in-flight automatic values."""
        with self._control_lock:
            self._reset_auto()
            self._apply_values()
        self._sync_thresholds()

    def set_auto_threshold(self, enabled: bool) -> None:
        """Compatibility toggle for single-pass automatic thresholds."""
        self.set_auto_threshold_mode("once" if enabled else "manual")

    def set_auto_threshold_mode(self, mode: str) -> None:
        """Select manual, one-time, or rolling noise estimation."""
        if mode not in ("manual", "once", "rolling"):
            raise ValueError("Invalid automatic threshold mode")
        with self._control_lock:
            if self._mode == mode:
                return
            self._mode = mode
            self._auto_threshold_enabled = mode != "manual"
            self._reset_auto()
            self._apply_values()
        self._sync_thresholds()

    @staticmethod
    def _robust_noise_sigma(samples: np.ndarray) -> float:
        """迭代剔除 Spike 后估计背景噪声（避免高发放率把 MAD 抬高）。"""
        x = np.asarray(samples, dtype=np.float64).ravel()
        if x.size == 0:
            return 1e-6
        med = float(np.median(x))
        sigma = float(1.4826 * np.median(np.abs(x - med)))
        for _ in range(3):
            if sigma <= 1e-6:
                break
            keep = np.abs(x - med) < 3.0 * sigma
            if int(keep.sum()) < max(64, x.size // 2):
                break
            x = x[keep]
            med = float(np.median(x))
            sigma = float(1.4826 * np.median(np.abs(x - med)))
        return max(sigma, 1e-6)

    def _compute_auto_thresholds(self, blocks: Sequence[WaveformBlock]) -> dict[int, float]:
        per_ch: dict[int, list[np.ndarray]] = {}
        for block in blocks:
            block.validate()
            for row_idx, ch_raw in enumerate(block.channel_indices):
                per_ch.setdefault(int(ch_raw), []).append(block.samples_uv[row_idx])
        thresholds: dict[int, float] = {}
        for ch_idx, chunks in per_ch.items():
            sigma = self._robust_noise_sigma(np.concatenate(chunks))
            thresholds[ch_idx] = float(
                -max(self._auto_threshold_multiplier * sigma, self._auto_threshold_min_uv)
            )
        return thresholds

    def _run_loop(self, stop: threading.Event) -> None:
        last_templates = 0.0
        try:
            while not stop.is_set():
                with self._control_lock:
                    source = self._source
                    token = self._token()
                    last_end = self._state.display_clock()[2]
                if source is None:
                    break
                if getattr(source, "last_error", None):
                    raise RuntimeError(source.last_error)
                raw = source.poll_waveform_blocks(max_blocks=32)
                events = source.poll_spike_events(max_events=4096)
                if stop.is_set():
                    break
                if not raw and not events:
                    self._handle_calibration_step([])
                    stop.wait(0.005)
                    continue
                # 同一轮轮询也可能跨段，先发布旧段片段，再重建模型和更新令牌。
                cuts = [0]
                for i in range(1, len(raw)):
                    prev = raw[i - 1]
                    if raw[i].timestamp_start < prev.timestamp_start + prev.samples_uv.shape[1]:
                        cuts.append(i)
                cuts.append(len(raw))
                for lo, hi in zip(cuts, cuts[1:]):
                    segment = raw[lo:hi]
                    with self._control_lock:
                        if token != self._token() or stop.is_set():
                            break
                        if lo or (segment and segment[0].timestamp_start < last_end):
                            self._auto_threshold_blocks.clear()
                            self.switch_sorter(self._sorter.name)
                            token = self._token()
                            last_templates = 0.0
                        sorter = self._sorter
                        pre = self._pre
                    batch_events = events
                    if hi < len(raw):
                        boundary = segment[0].timestamp_start
                        batch_events = [ev for ev in events if ev.timestamp >= boundary]
                        events = [ev for ev in events if ev.timestamp < boundary]
                    start = time.perf_counter()
                    blocks = []
                    health = []
                    for block in segment:
                        clean, h = pre.process(block)
                        blocks.append(clean)
                        health.append(h)
                    with self._control_lock:
                        if token != self._token() or stop.is_set():
                            continue
                        if batch_events:
                            self._state.record_spike_events(batch_events)
                        if blocks:
                            self._state.record_trace_blocks(blocks, health)
                    if not blocks:
                        continue
                    self._maybe_apply_auto_threshold(blocks, source, token)
                    self._handle_calibration_step(blocks, token)
                    snippets = []
                    templates = None
                    with self._sorter_lock:
                        if sorter is not self._sorter:
                            continue
                        for block in blocks:
                            snippets.extend(sorter.process_block(block))
                        if time.monotonic() - last_templates > 0.25:
                            templates = sorter.get_templates()
                            last_templates = time.monotonic()
                    dropped = source.get_dropped_count()
                    with self._control_lock:
                        if token != self._token() or stop.is_set():
                            continue
                        self._state.record_snippets(snippets)
                        if templates is not None:
                            self._state.set_templates(
                                templates, sorter.is_calibrated and bool(templates)
                            )
                        self._state.update_metrics((time.perf_counter() - start) * 1000, dropped)
                        self._state.set_suppressed_artifact_count(
                            getattr(sorter, "suppressed_artifact_count", 0)
                        )
        except Exception as exc:
            if not stop.is_set():
                self._state.set_error(f"采集处理异常：{exc}")
        finally:
            with self._control_lock:
                if self._stop_event is stop:
                    self._state.set_connection_state(self._source is not None, False)

    def _maybe_apply_auto_threshold(
        self, blocks: Sequence[WaveformBlock], source: BaseDataSource, token: tuple | None = None
    ) -> None:
        with self._control_lock:
            token = token or self._token()
            if (
                token != self._token()
                or not self._auto_threshold_enabled
                or self._auto_threshold_done
            ):
                return
            self._auto_threshold_blocks.extend(blocks)
            if (
                sum(b.samples_uv.shape[1] for b in self._auto_threshold_blocks)
                < 1.2 * self._state.sample_rate_hz
            ):
                return
            sample, self._auto_threshold_blocks = self._auto_threshold_blocks, []
        values = self._compute_auto_thresholds(sample)
        with self._control_lock:
            if token != self._token() or source is not self._source:
                return
            self._auto_threshold_values.update(values)
            self._auto_threshold_done = self._mode == "once"
            self._apply_values()
        self._sync_thresholds()

    def _handle_calibration_step(
        self, blocks: Sequence[WaveformBlock], token: tuple | None = None
    ) -> None:
        calib_blocks_to_fit: list[WaveformBlock] | None = None
        calib_gen = 0

        with self._control_lock:
            if not self._calib_requested or (token is not None and self._token() != token):
                return
            calib_gen = self._calib_generation
            if blocks:
                self._calib_blocks.extend(blocks)
            elapsed = time.monotonic() - (self._calib_start_t or time.monotonic())
            ratio = min(1.0, elapsed / self._calib_duration_s)
            progress = 5 + int(75 * ratio)

            if (
                elapsed >= self._calib_duration_s
                and len(self._calib_blocks) >= self._calib_min_blocks
            ):
                calib_blocks_to_fit = list(self._calib_blocks)
                self._calib_requested = False
                self._calib_blocks.clear()
                self._state.set_calibration_status(
                    calibrating=True,
                    progress=85,
                    message="正在拟合特征与神经元模板...",
                )
            elif elapsed >= self._calib_duration_s + 2.0 and not self._calib_blocks:
                self._calib_requested = False
                self._state.set_calibration_status(
                    calibrating=False,
                    progress=0,
                    message="校准失败：未采集到波形块",
                )
                return
            elif elapsed >= self._calib_duration_s + 2.0 and self._calib_blocks:
                calib_blocks_to_fit = list(self._calib_blocks)
                self._calib_requested = False
                self._calib_blocks.clear()
                self._state.set_calibration_status(
                    calibrating=True,
                    progress=85,
                    message="正在拟合特征与神经元模板...",
                )
            else:
                self._state.set_calibration_status(
                    calibrating=True,
                    progress=progress,
                    message=f"正在收集校准波形（已攒 {len(self._calib_blocks)} 块）...",
                )
                return

        if calib_blocks_to_fit is None:
            return

        with self._control_lock:
            if calib_gen != self._calib_generation:
                return
            candidate = self._make_sorter(self._sorter.name, self._max_clusters)
            self._configure(candidate)
        try:
            templates = candidate.calibrate(calib_blocks_to_fit)
        except Exception as exc:
            with self._control_lock:
                if calib_gen == self._calib_generation:
                    self._state.set_calibration_status(False, 0, f"校准失败：{exc}")
                    self._state.set_error(f"校准失败：{exc}")
            return
        with self._control_lock:
            if calib_gen != self._calib_generation:
                return
            with self._sorter_lock:
                self._sorter = candidate
                self._apply_values()
                self._apply_artifact_rejection_locked(candidate)
            self._state.clear_sorting_state(candidate.name)
            ready = candidate.is_calibrated
            self._state.set_templates(templates, ready)
            self._state.set_calibration_status(
                False, 100 if ready else 0, f"校准完成：已发现 {len(templates)} 个单元", ready
            )
