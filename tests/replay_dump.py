"""离线回放录制的波形块（.npz），复现/基准分选性能（测试工具，不进打包）。

用法::

    python -m tests.replay_dump <录制.npz> [--threshold -20] [--sorter online_gmm]

录制见 tests/waveform_io.py（RecordingSource 包装数据源）。
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from intan_realtime_sorter.sorting import create_sorter
from tests.waveform_io import load_blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--sorter", default="online_gmm")
    args = ap.parse_args()

    blocks, sr = load_blocks(args.npz)
    data = np.load(args.npz, allow_pickle=True)
    thr = args.threshold if args.threshold is not None else float(data.get("threshold_uv", -50.0))
    nch = blocks[0].samples_uv.shape[0]
    print(f"块数={len(blocks)} 通道={nch} 采样率={sr} 阈值={thr}")

    sorter = create_sorter(args.sorter, max_units=4)
    sorter.configure(sample_rate_hz=sr, thresholds_uv=thr)
    for blk in blocks[: min(10, len(blocks))]:
        sorter.process_block(blk)
    t0 = time.perf_counter()
    n = 0
    per_ch: dict[int, int] = {}
    for blk in blocks:
        for s in sorter.process_block(blk):
            n += 1
            per_ch[s.channel_index] = per_ch.get(s.channel_index, 0) + 1
    dt = time.perf_counter() - t0
    dur = len(blocks) * blocks[0].samples_uv.shape[1] / sr
    print(f"检出spike={n}  回放耗时={dt*1000:.1f}ms  数据时长={dur:.2f}s")
    print(f"每块{dt/len(blocks)*1000:.2f}ms  实时倍率={dt/dur:.2f}x (>1 即跟不上实时)")
    if per_ch:
        rates = sorted(per_ch.values(), reverse=True)
        print(f"单通道spike数 top5={rates[:5]}  平均={n/len(per_ch):.0f}")


if __name__ == "__main__":
    main()
