"""后台采集轮询、在线分选与模型校准工作线程。"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import numpy as np

from ..core.types import AcquisitionMetadata, WaveformBlock
from ..io.base import BaseDataSource
from ..sorting import BaseSpikeSorter, create_sorter
from ..sorting.sharded_sorter import ShardedSorter
from .state import UIStateStore

# 通道分片粒度：每 N 个通道一个分选线程（0=不分片，单线程）。
# 实测：线程分片受 GIL 限制（逐 spike predict 是 Python 循环）+ 每块切分/线程池开销，
# 在中低负载下反而比单线程慢（128 通道单线程 ~0.69ms/块，分片 ~3.4ms/块）。
# 故默认 0；高发放率真要并行应改用多进程或向量化 predict，而非线程分片。
SORT_SHARD_SIZE = 0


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
        self._auto_threshold_start_t: float | None = None
        self._auto_threshold_done = False
        self._reject_coincident_artifacts = False
        self._sorter_name = sorter_name

        self._sorter: BaseSpikeSorter = self._make_sharded_sorter(
            state.get_status_snapshot().total_channels
        )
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

    def _make_sharded_sorter(self, num_channels: int) -> BaseSpikeSorter:
        """通道数超过分片粒度时用分片并行包装器，否则单分选器（避免小通道数白开销）。"""
        name = self._sorter_name
        max_units = self._max_clusters
        if SORT_SHARD_SIZE <= 0 or num_channels <= SORT_SHARD_SIZE:
            return self._make_sorter(name, max_units)
        return ShardedSorter(
            lambda: self._make_sorter(name, max_units), num_channels, SORT_SHARD_SIZE
        )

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

    def _all_waveform_channels(self) -> list[int]:
        """全部采集通道。

        波形订阅固定为全通道，与“激活通道”（只决定哪些通道进入分选）解耦：
        多通道展示/统计独立使用全通道数据，不随逐通道页的通道选择变化。
        """
        total = (
            self._metadata.num_channels
            if self._metadata is not None
            else self._state.num_channels
        )
        return list(range(int(total)))

    @property
    def global_threshold_uv(self) -> float:
        with self._control_lock:
            return self._global_threshold_uv

    @property
    def auto_threshold_values(self) -> dict[int, float]:
        with self._control_lock:
            return dict(self._auto_threshold_values)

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
                source.set_active_waveform_channels(self._all_waveform_channels())
            except NotImplementedError:
                pass

            self._apply_threshold_to_source_locked(valid_active, self._global_threshold_uv)
            self._state.set_global_threshold_uv(self._global_threshold_uv)
            self._state.set_channel_thresholds(
                {
                    ch: self._effective_threshold(ch, self._global_threshold_uv)
                    for ch in valid_active
                }
            )

            with self._sorter_lock:
                # 通道数此刻已知：按实际通道数重建分片（每 SORT_SHARD_SIZE 通道一线程）。
                if isinstance(self._sorter, ShardedSorter):
                    self._sorter.close()
                self._sorter = self._make_sharded_sorter(meta.num_channels)
                self._sorter.configure(
                    sample_rate_hz=meta.sample_rate_hz,
                    thresholds_uv=self._global_threshold_uv,
                )
                self._apply_artifact_rejection_locked(self._sorter)
                for ch in valid_active:
                    self._sorter.set_channel_threshold(ch, self._global_threshold_uv)

            self._state.set_connection_state(connected=True, running=False)
            self._state.set_error("")
            return meta

    def disconnect(self) -> None:
        """停止采集线程并安全断开数据源连接（自动阈值会先恢复为手动阈值）。"""
        with self._control_lock:
            self.stop_acquisition()
            if self._source is not None:
                if self._auto_threshold_enabled and self._source.is_connected():
                    for ch in self._active_channels:
                        try:
                            self._source.set_channel_threshold(ch, self._global_threshold_uv)
                        except NotImplementedError:
                            break
                    # 给 RHX 留出处理/回执时间，避免最后一条阈值命令随 socket 关闭丢失
                    time.sleep(0.2)
                try:
                    self._source.disconnect()
                finally:
                    self._source = None
                self._auto_threshold_values.clear()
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
            self._source.set_active_waveform_channels(self._all_waveform_channels())
            self._source.start_acquisition()
            self._auto_threshold_blocks.clear()
            self._auto_threshold_start_t = time.monotonic()
            self._auto_threshold_done = False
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

            previous = set(self._active_channels)
            self._active_channels = cleaned
            self._state.set_active_channels(cleaned)

            if self._source is not None and self._source.is_connected():
                # 波形订阅固定全通道，不随激活通道（分选范围）变化。
                self._source.set_active_waveform_channels(self._all_waveform_channels())
                # 只给新增通道补下阈值；已有通道的阈值不必每次点击都重发。
                added = [ch for ch in cleaned if ch not in previous]
                if added:
                    self._apply_threshold_to_source_locked(added, self._global_threshold_uv)

            with self._sorter_lock:
                for ch in cleaned:
                    self._sorter.set_channel_threshold(
                        ch, self._effective_threshold(ch, self._global_threshold_uv)
                    )
            self._state.set_channel_thresholds(
                {
                    ch: self._effective_threshold(ch, self._global_threshold_uv)
                    for ch in cleaned
                }
            )

    def set_global_threshold(self, threshold_uv: float) -> None:
        """同步调整当前分选器与数据源的全局检波阈值（µV）。"""
        thr = float(threshold_uv)
        with self._control_lock:
            self._global_threshold_uv = thr
            self._state.set_global_threshold_uv(thr)
            active = list(self._active_channels)
            self._apply_threshold_to_source_locked(active, thr)
            self._state.set_channel_thresholds({ch: thr for ch in active})
            with self._sorter_lock:
                for ch in active:
                    self._sorter.set_channel_threshold(ch, thr)

    def switch_sorter(
        self, sorter_name: str, max_units: int | None = None
    ) -> BaseSpikeSorter:
        """运行中热切换 BaseSpikeSorter 插件并清空旧分选状态。"""
        with self._control_lock:
            max_units = self._max_clusters if max_units is None else max(1, int(max_units))
            self._max_clusters = max_units
            self._sorter_name = sorter_name
            num_channels = (
                self._metadata.num_channels
                if self._metadata is not None
                else self._state.get_status_snapshot().total_channels
            )
            new_sorter = self._make_sharded_sorter(num_channels)
            sr = self._metadata.sample_rate_hz if self._metadata is not None else 30000.0
            active = list(self._active_channels)
            thr = self._global_threshold_uv

            # 取消任何进行中的校准，防止旧校准回写覆盖新插件
            self._calib_requested = False
            self._calib_blocks.clear()
            self._calib_generation += 1

            with self._sorter_lock:
                new_sorter.configure(sample_rate_hz=sr, thresholds_uv=thr)
                for ch in active:
                    new_sorter.set_channel_threshold(ch, thr)
                if isinstance(self._sorter, ShardedSorter):
                    self._sorter.close()
                self._sorter = new_sorter
                self._apply_artifact_rejection_locked(new_sorter)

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
            # 清除后按“全新开始”处理：自动阈值也重新采样，而不是沿用旧阈值。
            self._auto_threshold_values.clear()
            self._auto_threshold_blocks.clear()
            self._auto_threshold_start_t = None
            self._auto_threshold_done = False
            source = self._source
            if source is not None and source.is_connected():
                # 丢弃接收线程里尚未消费的旧帧，避免清除后立刻又冒出旧数据
                for _ in range(4):
                    try:
                        old_blocks = source.poll_waveform_blocks(max_blocks=10000)
                        old_events = source.poll_spike_events(max_events=10000)
                    except Exception:
                        break
                    if not old_blocks and not old_events:
                        break
            with self._sorter_lock:
                self._sorter.reset()
            self._state.clear_data()
            connected = source is not None and source.is_connected()
            self._state.set_connection_state(connected=connected, running=self.is_running)
            dropped = source.get_dropped_count() if source is not None else 0
            self._state.update_metrics(None, dropped)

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
                self._source.set_channel_threshold(
                    ch, self._effective_threshold(ch, threshold_uv)
                )
            except NotImplementedError:
                break

    def set_auto_threshold(self, enabled: bool) -> None:
        """开启/关闭逐通道噪声阈值；关闭时把手动阈值重新写回数据源与分选器。"""
        with self._control_lock:
            enabled = bool(enabled)
            if enabled == self._auto_threshold_enabled:
                return
            self._auto_threshold_enabled = enabled
            self._auto_threshold_blocks.clear()
            self._auto_threshold_start_t = time.monotonic()
            self._auto_threshold_done = False
            if enabled:
                return
            self._auto_threshold_values.clear()
            active = list(self._active_channels)
            self._apply_threshold_to_source_locked(active, self._global_threshold_uv)
            self._state.set_channel_thresholds(
                {ch: self._global_threshold_uv for ch in active}
            )
            with self._sorter_lock:
                for ch in active:
                    self._sorter.set_channel_threshold(ch, self._global_threshold_uv)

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

    def _filter_active_blocks(self, blocks: Sequence[WaveformBlock]) -> list[WaveformBlock]:
        """从全通道波形块中只挑出激活通道的行，供分选、校准和自动阈值使用。"""
        active = list(self._active_channels)
        if not active:
            return []
        active_arr = np.asarray(active, dtype=np.int32)
        out: list[WaveformBlock] = []
        for block in blocks:
            channels = block.channel_indices
            mask = np.isin(channels, active_arr)
            if not mask.any():
                continue
            if bool(mask.all()):
                out.append(block)
                continue
            out.append(
                WaveformBlock(
                    timestamp_start=block.timestamp_start,
                    sample_rate_hz=block.sample_rate_hz,
                    channel_indices=np.ascontiguousarray(channels[mask], dtype=np.int32),
                    samples_uv=np.ascontiguousarray(block.samples_uv[mask]),
                )
            )
        return out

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

            if blocks:
                self._state.record_trace_blocks(blocks[-16:])
                active_blocks = self._filter_active_blocks(blocks)
                self._maybe_apply_auto_threshold(active_blocks, source)
            else:
                active_blocks = []

            self._handle_calibration_step(active_blocks)

            if not blocks:
                if not events:
                    time.sleep(0.005)
                else:
                    self._state.update_metrics(None, source.get_dropped_count())
                continue

            t_start = time.perf_counter()
            collected_snippets = []
            with self._sorter_lock:
                sorter = self._sorter
                # 单一分选器分选全部通道，结果统一写入 state，三个页面共享读取。
                # 支持跨块批量者用 process_blocks（高负载向量化提速），否则逐块。
                if hasattr(sorter, "process_blocks"):
                    collected_snippets.extend(sorter.process_blocks(blocks))
                else:
                    for block in blocks:
                        collected_snippets.extend(sorter.process_block(block))
            latency_ms = (time.perf_counter() - t_start) * 1000.0

            if collected_snippets:
                self._state.record_snippets(collected_snippets)
            self._state.update_metrics(latency_ms, source.get_dropped_count())
            suppressed = int(getattr(self._sorter, "suppressed_artifact_count", 0))
            self._state.set_suppressed_artifact_count(suppressed)

    def _maybe_apply_auto_threshold(
        self, blocks: Sequence[WaveformBlock], source: BaseDataSource
    ) -> None:
        """采集开始后先攒约 1.2 s 波形，计算并应用逐通道噪声阈值（不依赖校准）。"""
        if not self._auto_threshold_enabled or self._auto_threshold_done:
            return
        if self._auto_threshold_start_t is None:
            self._auto_threshold_start_t = time.monotonic()
        self._auto_threshold_blocks.extend(blocks)
        elapsed = time.monotonic() - self._auto_threshold_start_t
        if elapsed < 1.2 or len(self._auto_threshold_blocks) < 12:
            return
        thresholds = self._compute_auto_thresholds(self._auto_threshold_blocks)
        self._auto_threshold_blocks.clear()
        if not thresholds:
            return
        with self._sorter_lock:
            for ch, thr in thresholds.items():
                self._sorter.set_channel_threshold(ch, thr)
            with self._control_lock:
                self._auto_threshold_values = dict(thresholds)
                self._state.set_channel_thresholds(thresholds)
                # 独立视图（多通道展示）读全局阈值：自动模式下取自动阈值中位数。
                self._state.set_global_threshold_uv(
                    float(np.median(list(thresholds.values())))
                )
                self._auto_threshold_done = True
                if source.is_connected():
                    for ch, thr in thresholds.items():
                        try:
                            source.set_channel_threshold(ch, thr)
                        except NotImplementedError:
                            break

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

        auto_thresholds: dict[int, float] = {}
        if self._auto_threshold_enabled and calib_blocks_to_fit:
            auto_thresholds = self._compute_auto_thresholds(calib_blocks_to_fit)

        try:
            with self._sorter_lock:
                with self._control_lock:
                    if calib_gen != self._calib_generation:
                        return
                    if auto_thresholds:
                        self._auto_threshold_values = dict(auto_thresholds)
                        for ch, thr in auto_thresholds.items():
                            self._sorter.set_channel_threshold(ch, thr)
                        if self._source is not None and self._source.is_connected():
                            for ch, thr in auto_thresholds.items():
                                try:
                                    self._source.set_channel_threshold(ch, thr)
                                except NotImplementedError:
                                    break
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
