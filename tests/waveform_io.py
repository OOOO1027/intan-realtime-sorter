"""测试用波形录制/回放工具（不进打包的生产代码）。

录制：用 ``RecordingSource`` 包装任意数据源（RHX/mock），透传所有方法，
仅在 ``poll_waveform_blocks`` 时把波形块旁路录到 .npz；录满或停止/断开时写盘。
回放：``load_blocks`` 读回 .npz 重建 WaveformBlock，供离线复现/基准。

示例（录制真实 RHX 数据）::

    from intan_realtime_sorter.io.rhx_client import RHXClient
    from intan_realtime_sorter.ui.main_window import MainWindow
    from tests.waveform_io import RecordingSource

    win = MainWindow(source_factory=lambda key: RecordingSource(RHXClient(), "rec.npz"))
    win.show(); win.connect_source(); win.start_acquisition()
    # 回放/停止后自动落盘 rec.npz
"""

from __future__ import annotations

import numpy as np

from intan_realtime_sorter.core.types import WaveformBlock


def save_blocks(blocks: list[WaveformBlock], path: str, threshold_uv: float = -50.0) -> None:
    """把波形块列表写入 .npz（同布局堆叠，否则对象数组）。"""
    if not blocks:
        return
    shapes = {b.samples_uv.shape for b in blocks}
    chans = {tuple(b.channel_indices.tolist()) for b in blocks}
    if len(shapes) == 1 and len(chans) == 1:
        samples = np.stack([b.samples_uv for b in blocks])
        channel_indices = np.asarray(blocks[0].channel_indices)
    else:
        samples = np.array([b.samples_uv for b in blocks], dtype=object)
        channel_indices = np.array([b.channel_indices for b in blocks], dtype=object)
    np.savez_compressed(
        path,
        samples_uv=samples,
        channel_indices=channel_indices,
        timestamp_start=np.array([b.timestamp_start for b in blocks], dtype=np.int64),
        sample_rate_hz=np.float64(blocks[0].sample_rate_hz),
        threshold_uv=np.float64(threshold_uv),
    )


def load_blocks(path: str) -> tuple[list[WaveformBlock], float]:
    """读回 .npz 重建波形块列表与采样率。"""
    data = np.load(path, allow_pickle=True)
    samples = data["samples_uv"]
    channels = data["channel_indices"]
    ts = data["timestamp_start"]
    sr = float(data["sample_rate_hz"])
    blocks: list[WaveformBlock] = []
    if samples.dtype == object:
        for i in range(len(samples)):
            blocks.append(
                WaveformBlock(
                    timestamp_start=int(ts[i]),
                    sample_rate_hz=sr,
                    channel_indices=np.asarray(channels[i], dtype=np.int32),
                    samples_uv=np.asarray(samples[i], dtype=np.float32),
                )
            )
    else:
        ch = np.asarray(channels, dtype=np.int32)
        for i in range(samples.shape[0]):
            blocks.append(
                WaveformBlock(
                    timestamp_start=int(ts[i]),
                    sample_rate_hz=sr,
                    channel_indices=ch,
                    samples_uv=np.ascontiguousarray(samples[i], dtype=np.float32),
                )
            )
    return blocks, sr


class RecordingSource:
    """包装数据源，旁路录制波形块到 .npz（其余方法透传）。"""

    def __init__(self, inner, path: str, max_blocks: int = 15000) -> None:
        self._inner = inner
        self._path = path
        self._max_blocks = int(max_blocks)
        self._blocks: list[WaveformBlock] = []
        self._done = False

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def poll_waveform_blocks(self, max_blocks: int = 32):
        blocks = self._inner.poll_waveform_blocks(max_blocks)
        if not self._done and blocks:
            self._blocks.extend(blocks)
            if len(self._blocks) >= self._max_blocks:
                self._blocks = self._blocks[: self._max_blocks]
                self.flush()
        return blocks

    def stop_acquisition(self):
        self.flush()
        return self._inner.stop_acquisition()

    def disconnect(self):
        self.flush()
        return self._inner.disconnect()

    def flush(self) -> None:
        if self._done or not self._blocks:
            return
        save_blocks(self._blocks, self._path)
        self._done = True
        print(f"[record] 已录制 {len(self._blocks)} 块 → {self._path}", flush=True)
