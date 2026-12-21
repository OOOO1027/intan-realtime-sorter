"""Sample-clock validity of local detections, independent of rendering and RHX events."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, floor, log
from typing import NamedTuple

import numpy as np

from ..core.types import WaveformBlock


class Interval(NamedTuple):
    """Half-open diagnostic interval. None applies to all local channels."""

    reason: str
    channel_index: int | None
    start_sample: int
    end_sample: int
    excluded: bool = True


def settling_samples(sos: np.ndarray) -> int:
    """Bound the slowest decaying filter pole at 1% of its initial envelope."""
    radius = max(abs(p) for row in sos for p in np.roots(row[3:]))
    return ceil(log(0.01) / log(radius)) if 0 < radius < 1 else 0


def voltage(block: WaveformBlock) -> np.ndarray:
    """Use wideband voltage before any local filter if the source supplies it."""
    return getattr(block, "raw_samples_uv", block.samples_uv)


def at_rail(block: WaveformBlock, raw: np.ndarray) -> np.ndarray:
    """Use the converter endpoints, or the offline ±6.39 mV fallback."""
    low, high = getattr(block, "rail_uv", (-6390.0, 6390.0))
    return (raw <= np.float32(low)) | (raw >= np.float32(high))


def _runs(indices: np.ndarray, radius: int) -> list[tuple[int, int]]:
    start = previous = int(indices[0])
    out = []
    for pos in indices[np.flatnonzero(np.diff(indices) > 2 * radius + 1)]:
        previous = int(pos)
        out.append((start - radius, previous + radius + 1))
        start = int(indices[np.searchsorted(indices, previous) + 1])
    out.append((start - radius, int(indices[-1]) + radius + 1))
    return out


class RawGuard:
    """Inspect the contiguous raw neighborhood before notch or median subtraction."""

    def __init__(self, fs: float) -> None:
        self.fs = fs
        self.radius = floor(fs * 0.010)
        self._end: int | None = None
        self._ids: tuple[int, ...] = ()
        self._tail: np.ndarray | None = None

    def inspect(
        self,
        block: WaveformBlock,
        following: Sequence[WaveformBlock],
        bad: set[int],
        reject: bool,
    ) -> list[Interval]:
        """Identify both edges of rail windows and simultaneous distinct electrodes."""
        x = voltage(block)
        ids = tuple(block.channel_indices.tolist())
        start = block.timestamp_start
        end = start + x.shape[1]
        tail = self._tail if start == self._end and ids == self._ids else None
        left = 0 if tail is None else tail.shape[1]
        arrays = [x] if tail is None else [tail, x]
        self._ids, self._end = ids, end
        cursor = end
        for b in following:
            if cursor >= end + self.radius or b.timestamp_start != cursor:
                break
            if tuple(b.channel_indices.tolist()) != ids:
                break
            y = voltage(b)[:, : end + self.radius - cursor]
            arrays.append(y)
            cursor += y.shape[1]
        raw = np.hstack(arrays)
        self._tail = raw[:, max(0, left + x.shape[1] - self.radius) : left + x.shape[1]].copy()
        origin = start - left
        out = []
        rails = at_rail(block, raw)
        for row in np.flatnonzero(rails.any(axis=1)):
            for lo, hi in _runs(np.flatnonzero(rails[row]), self.radius):
                a, b = max(start, origin + lo), min(end, origin + hi)
                if a < b:
                    out.append(Interval("近轨", ids[row], a, b))
        good = [i for i, ch in enumerate(ids) if ch not in bad]
        if len(good) >= 8:
            # 原始电压含直流偏置；越线按相邻采样的电压变化，不能把持续偏置当作跳变。
            pad = ceil(self.fs / 1000) + 1
            lo = max(0, left - pad)
            view = raw[:, lo : left + x.shape[1] + pad]
            hits = np.abs(np.diff(view, axis=1)) >= 100
            if hits.any():
                rows, cols = np.nonzero(hits[good])
                bins: dict[int, set[int]] = {}
                for row, col in zip(rows.tolist(), cols.tolist()):
                    k = floor((origin + lo + col + 1) * 2000 / self.fs)
                    bins.setdefault(k, set()).add(row)
                minimum = max(8, ceil(len(good) / 2))
                marked = set()
                for k, members in bins.items():
                    if len(members) >= minimum:
                        marked.add(k)
                    if k - 1 in bins and len(members | bins[k - 1]) >= minimum:
                        marked.update((k - 1, k))
                for k in sorted(marked):
                    a = max(start, ceil(k * self.fs / 2000))
                    b = min(end, ceil((k + 1) * self.fs / 2000))
                    if a < b:
                        out.append(Interval("共模", None, a, b, reject))
        return out
