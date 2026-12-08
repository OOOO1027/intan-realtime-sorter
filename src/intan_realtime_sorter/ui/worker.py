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
    """协调 BaseDataSource、BaseSpikeSorter 与 UIStateStore 的后台工作引擎。

    所有耗时的采集轮询、校准聚类（``calibrate``）与块级分选（``process_block``）
    均在后台线程执行，绝不阻塞 Qt 主线程。
    """

    def __init__(
        self,
        state: UIStateStore,
        sorter_name: str = "pca_gmm_online",
        global_threshold_uv: float = -50.0,
    ) -> None:
        self._state = state
        self._control_lock = threading.RLock()
        self._sorter_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._source: BaseDataSource | None = None
        self._metadata: AcquisitionMetadata | None = None
        self._active_channels: list[int] = list(state.get_active_channels())
        self._global_threshold_uv: float = float(global_threshold_uv)
        self._reject_coincident_artifacts: bool = True

        self._sorter: BaseSpikeSorter = create_sorter(sorter_name)
        self._sorter.configure(sample_rate_hz=state.sample_rate_hz, thresholds_uv=-50.0)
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

    def connect(self, source: BaseDataSource) -> AcquisitionMetadata:
        """连接数据源并同步采样率、通道列表与阈值配置。"""
        with self._control_lock:
            if self._source is not None:
                self.disconnect()

            meta = source.connect()
            self._source = source
            self._metadata = meta
            self._state.set_metadata(meta)

            valid_active = [ch for ch in self._active_channels if 0 <= ch < meta.num_channels]
            if not valid_active:
                valid_active = list(range(min(16, meta.num_channels)))
            self._active_channels = valid_active
            self._state.set_active_channels(valid_active)

            try:
                source.set_active_waveform_channels(valid_active)
            except NotImplementedError:
                pass

            self._apply_threshold_to_source_locked(valid_active, self._global_threshold_uv)

            with self._sorter_lock:
                self._sorter.configure(
                    sample_rate_hz=meta.sample_rate_hz,
                    thresholds_uv=self._global_threshold_uv,
                )
                for ch in valid_active:
                    self._sorter.set_channel_threshold(ch, self._global_threshold_uv)

            self._state.set_connection_state(connected=True, running=False)
            self._state.set_error("")
            return meta

    def disconnect(self) -> None:
        """停止采集线程并安全断开数据源连接。"""
        with self._control_lock:
            self.stop_acquisition()
            if self._source is not None:
                try:
                    self._source.disconnect()
                finally:
                    self._source = None
            self._calib_requested = False
            self._calib_blocks.clear()
            self._calib_generation += 1
            self._state.set_connection_state(connected=False, running=False)

    def start_acquisition(self) -> None:
        """启动底层采集并拉起后台轮询/分选工作线程。"""
        with self._control_lock:
            if self._source is None or not self._source.is_connected():
                raise RuntimeError("请先连接数据源，再开始采集。")
            if self._thread is not None and self._thread.is_alive():
                return
            self._source.set_active_waveform_channels(self._active_channels)
            self._source.start_acquisition()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="IntanSorterWorker",
                daemon=True,
            )
            self._thread.start()
            self._state.set_connection_state(connected=True, running=True)
            self._state.set_error("")

    def stop_acquisition(self) -> None:
        """停止后台轮询工作线程并通知数据源停流。"""
        with self._control_lock:
            self._stop_event.set()
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._control_lock:
            if self._source is not None and self._source.is_connected():
                try:
                    self._source.stop_acquisition()
                except NotImplementedError:
                    pass
            self._calib_requested = False
            self._calib_blocks.clear()
            self._state.set_calibration_status(
                calibrating=False,
                progress=100 if self._sorter.is_calibrated else 0,
                message="已校准" if self._sorter.is_calibrated else "未校准",
            )
            self._state.set_connection_state(
                connected=self._source is not None and self._source.is_connected(),
                running=False,
            )

    def set_active_channels(self, channel_indices: Sequence[int]) -> None:
        """动态切换高通波形流激活通道列表（支持跨 Port 离散通道）。"""
        with self._control_lock:
            total = self._metadata.num_channels if self._metadata is not None else 1024
            cleaned: list[int] = []
            seen: set[int] = set()
            for raw_ch in channel_indices:
                ch = int(raw_ch)
                if ch < 0 or ch >= total:
                    raise ValueError(f"通道索引 {ch} 超出范围 [0, {total - 1}]")
                if ch not in seen:
                    seen.add(ch)
                    cleaned.append(ch)
            if not cleaned:
                raise ValueError("激活通道列表不能为空")

            self._active_channels = cleaned
            self._state.set_active_channels(cleaned)

            if self._source is not None and self._source.is_connected():
                self._source.set_active_waveform_channels(cleaned)
                self._apply_threshold_to_source_locked(cleaned, self._global_threshold_uv)

            with self._sorter_lock:
                for ch in cleaned:
                    self._sorter.set_channel_threshold(ch, self._global_threshold_uv)

    def set_global_threshold(self, threshold_uv: float) -> None:
        """同步调整当前分选器与数据源的全局检波阈值（µV）。"""
        thr = float(threshold_uv)
        with self._control_lock:
            self._global_threshold_uv = thr
            active = list(self._active_channels)
            self._apply_threshold_to_source_locked(active, thr)
            with self._sorter_lock:
                for ch in active:
                    self._sorter.set_channel_threshold(ch, thr)

    def set_artifact_rejection(self, enabled: bool) -> None:
        """动态开启或关闭分选器的跨通道同步伪迹屏蔽。"""
        flag = bool(enabled)
        with self._control_lock:
            self._reject_coincident_artifacts = flag
            with self._sorter_lock:
                self._apply_artifact_rejection_locked(self._sorter)

    def _apply_artifact_rejection_locked(self, sorter: BaseSpikeSorter) -> None:
        setter = getattr(sorter, "set_coincident_artifact_rejection", None)
        if callable(setter):
            setter(self._reject_coincident_artifacts)

    def switch_sorter(self, sorter_name: str) -> BaseSpikeSorter:
        """运行中热切换 BaseSpikeSorter 插件并清空旧分选状态。"""
        with self._control_lock:
            new_sorter = create_sorter(sorter_name)
            sr = self._metadata.sample_rate_hz if self._metadata is not None else 30000.0
            active = list(self._active_channels)
            thr = self._global_threshold_uv

            # 取消任何进行中的校准，防止旧校准回写覆盖新插件
            self._calib_requested = False
            self._calib_blocks.clear()
            self._calib_generation += 1

            with self._sorter_lock:
                new_sorter.configure(sample_rate_hz=sr, thresholds_uv=thr)
                self._apply_artifact_rejection_locked(new_sorter)
                for ch in active:
                    new_sorter.set_channel_threshold(ch, thr)
                self._sorter = new_sorter

            self._state.clear_sorting_state()
            self._state.set_suppressed_artifact_count(0)
            self._state.reset_latency_metrics()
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

    def _apply_threshold_to_source_locked(
        self, channels: Sequence[int], threshold_uv: float
    ) -> None:
        if self._source is None or not self._source.is_connected():
            return
        for ch in channels:
            try:
                self._source.set_channel_threshold(ch, threshold_uv)
            except NotImplementedError:
                break

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._control_lock:
                source = self._source

            if source is None or not source.is_connected():
                time.sleep(0.01)
                continue

            try:
                events = source.poll_spike_events(max_events=4096)
                if events:
                    self._state.record_spike_events(events, now_s=time.monotonic())

                blocks = source.poll_waveform_blocks(max_blocks=32)
            except Exception as exc:  # pragma: no cover - 运行时异常保护
                self._state.set_error(f"采集读取异常：{exc}")
                time.sleep(0.02)
                continue

            self._handle_calibration_step(blocks)

            if not blocks:
                if not events:
                    time.sleep(0.005)
                else:
                    self._state.update_metrics(None, source.get_dropped_count())
                continue

            self._state.record_focused_trace_blocks(blocks[-16:])

            t_start = time.perf_counter()
            collected_snippets = []
            with self._sorter_lock:
                sorter = self._sorter
                for block in blocks:
                    collected_snippets.extend(sorter.process_block(block))
                suppressed = int(getattr(sorter, "suppressed_artifact_count", 0))
            per_block_ms = ((time.perf_counter() - t_start) * 1000.0) / max(1, len(blocks))

            if collected_snippets:
                self._state.record_snippets(collected_snippets)
            self._state.set_suppressed_artifact_count(suppressed)
            self._state.update_metrics(per_block_ms, source.get_dropped_count())

    def _handle_calibration_step(self, blocks: Sequence[WaveformBlock]) -> None:
        calib_blocks_to_fit: list[WaveformBlock] | None = None
        calib_gen = 0

        with self._control_lock:
            if not self._calib_requested:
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

        try:
            with self._sorter_lock:
                with self._control_lock:
                    if calib_gen != self._calib_generation:
                        return
                templates = self._sorter.calibrate(calib_blocks_to_fit)
                is_cal = self._sorter.is_calibrated
                sorter_name = self._sorter.name
                sorter_display = self._sorter.display_name or sorter_name
        except Exception as exc:
            self._state.set_calibration_status(
                calibrating=False,
                progress=0,
                message=f"校准失败：{exc}",
            )
            self._state.set_error(f"校准失败：{exc}")
            return

        with self._control_lock:
            if calib_gen != self._calib_generation:
                return

        self._state.set_templates(templates, is_calibrated=is_cal)
        self._state.reset_latency_metrics()
        self._state.set_sorter_info(sorter_name, sorter_display, is_cal)
        if templates:
            ch_count = len({tpl.channel_index for tpl in templates})
            msg = f"校准完成：已发现 {len(templates)} 个单元（{ch_count} 通道）"
        elif is_cal:
            msg = "校准完成（基线检波模式）"
        else:
            msg = "校准完成：有效 Spike 不足，暂未形成模板"
        self._state.set_calibration_status(
            calibrating=False,
            progress=100 if is_cal else 0,
            message=msg,
            is_calibrated=is_cal,
        )
