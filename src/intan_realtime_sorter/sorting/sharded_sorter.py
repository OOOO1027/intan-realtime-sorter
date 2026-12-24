"""通道分片并行包装器：把全通道分选按固定通道数拆到多线程，并行化检波+逐spike预测。

这不是新分选算法，而是对已注册 ``BaseSpikeSorter`` 的并行包装：每片持有独立 sorter
实例（各自维护本片通道的滚动模型），片间无共享状态，故可安全并行。GMM 重拟合仍提交到
全局拟合执行器（多线程），不在此处额外开拟合线程。
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..core.types import ProbeGeometry, SpikeSnippet, UnitTemplate, WaveformBlock
from .base import BaseSpikeSorter


class ShardedSorter(BaseSpikeSorter):
    """按 ``shard_size`` 个通道一片，将 ``process_block`` 拆到线程池并行执行。"""

    supports_multichannel = False

    def __init__(self, factory, num_channels: int, shard_size: int = 64) -> None:
        self._factory = factory
        self._shard_size = max(1, int(shard_size))
        self._num_channels = max(1, int(num_channels))
        self._shards: list[tuple[BaseSpikeSorter, int, int]] = []
        self._sample_rate_hz = 30000.0
        self._thresholds_uv: dict[int, float] | float = -50.0
        self._probe_geometry: ProbeGeometry | None = None
        self._artifact_rejection = False
        self._build_shards()
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, len(self._shards)), thread_name_prefix="sort-shard"
        )

    def _build_shards(self) -> None:
        self._shards = []
        for lo in range(0, self._num_channels, self._shard_size):
            hi = min(lo + self._shard_size, self._num_channels)
            sorter = self._factory()
            sorter.configure(
                sample_rate_hz=self._sample_rate_hz,
                thresholds_uv=self._thresholds_uv,
                probe_geometry=self._probe_geometry,
            )
            self._apply_artifact(sorter)
            self._shards.append((sorter, lo, hi))

    def _apply_artifact(self, sorter: BaseSpikeSorter) -> None:
        setter = getattr(sorter, "set_coincident_artifact_rejection", None)
        if callable(setter):
            setter(self._artifact_rejection)

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    # ---- 基本信息（透传首片） ----
    @property
    def name(self) -> str:  # type: ignore[override]
        return self._shards[0][0].name

    @property
    def display_name(self) -> str:  # type: ignore[override]
        return self._shards[0][0].display_name

    @property
    def is_calibrated(self) -> bool:
        return any(s.is_calibrated for s, _lo, _hi in self._shards)

    @property
    def suppressed_artifact_count(self) -> int:
        return sum(int(getattr(s, "suppressed_artifact_count", 0)) for s, _lo, _hi in self._shards)

    def set_coincident_artifact_rejection(self, enabled: bool) -> None:
        self._artifact_rejection = bool(enabled)
        for s, _lo, _hi in self._shards:
            self._apply_artifact(s)

    # ---- 配置（透传所有片） ----
    def configure(
        self,
        sample_rate_hz: float,
        thresholds_uv: dict[int, float] | float = -50.0,
        probe_geometry: ProbeGeometry | None = None,
    ) -> None:
        self._sample_rate_hz = float(sample_rate_hz)
        self._thresholds_uv = (
            dict(thresholds_uv) if isinstance(thresholds_uv, dict) else float(thresholds_uv)
        )
        self._probe_geometry = probe_geometry
        for s, _lo, _hi in self._shards:
            s.configure(sample_rate_hz, thresholds_uv, probe_geometry)

    def _shard_for(self, channel_index: int) -> BaseSpikeSorter | None:
        for s, lo, hi in self._shards:
            if lo <= int(channel_index) < hi:
                return s
        return None

    def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
        s = self._shard_for(channel_index)
        if s is not None:
            s.set_channel_threshold(channel_index, threshold_uv)

    def reset(self) -> None:
        for s, _lo, _hi in self._shards:
            s.reset()

    def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
        if channel_index is not None:
            s = self._shard_for(channel_index)
            return s.get_templates(channel_index) if s is not None else []
        out: list[UnitTemplate] = []
        for s, _lo, _hi in self._shards:
            out.extend(s.get_templates())
        return out

    def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
        out: list[UnitTemplate] = []
        for s, lo, hi in self._shards:
            sub = [b for b in (_slice_block(b, lo, hi) for b in blocks) if b is not None]
            if sub:
                out.extend(s.calibrate(sub))
        return out

    # ---- 核心：分片并行 ----
    def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
        if len(self._shards) == 1:
            return self._shards[0][0].process_block(block)
        futures = []
        for s, lo, hi in self._shards:
            sub = _slice_block(block, lo, hi)
            if sub is not None:
                futures.append(self._pool.submit(s.process_block, sub))
        out: list[SpikeSnippet] = []
        for f in futures:
            out.extend(f.result())
        return out


def _slice_block(block: WaveformBlock, lo: int, hi: int) -> WaveformBlock | None:
    """取块中通道号落在 [lo, hi) 的行；无则 None，全有则原块。"""
    channels = block.channel_indices
    mask = (channels >= lo) & (channels < hi)
    if not bool(mask.any()):
        return None
    if bool(mask.all()):
        return block
    return WaveformBlock(
        timestamp_start=block.timestamp_start,
        sample_rate_hz=block.sample_rate_hz,
        channel_indices=np.ascontiguousarray(channels[mask], dtype=np.int32),
        samples_uv=np.ascontiguousarray(block.samples_uv[mask]),
    )
