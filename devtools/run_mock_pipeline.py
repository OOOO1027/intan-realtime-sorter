"""开发/测试专用：用离线 MockDataSource 跑一遍分选全链路，不随 release 打包。"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from devtools.mock_source import MockDataSource
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting import create_sorter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线 Mock 全链路验证（开发用）")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--sorter", default="online_gmm")
    args = parser.parse_args(argv)

    active_channels = list(range(args.channels))
    source = MockDataSource(
        num_channels=1024,
        active_channels=active_channels,
        spike_prob_per_block=0.35,
        realtime=False,
    )
    sorter = create_sorter(args.sorter)
    meta = source.connect()
    sorter.configure(sample_rate_hz=meta.sample_rate_hz, thresholds_uv=-50.0)
    source.start_acquisition()

    calib_seconds = min(args.seconds * 0.5, 1.0)
    online_seconds = max(0.2, args.seconds - calib_seconds)
    calib_blocks: list[WaveformBlock] = []
    total_blocks = 0
    total_events = 0
    sorted_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    latencies: list[float] = []

    try:
        deadline = time.perf_counter() + calib_seconds
        while time.perf_counter() < deadline:
            blocks = source.poll_waveform_blocks(max_blocks=64)
            total_blocks += len(blocks)
            total_events += len(source.poll_spike_events(max_events=4096))
            calib_blocks.extend(blocks)
            time.sleep(0.01)
        sorter.calibrate(calib_blocks)

        deadline = time.perf_counter() + online_seconds
        while time.perf_counter() < deadline:
            blocks = source.poll_waveform_blocks(max_blocks=64)
            total_blocks += len(blocks)
            total_events += len(source.poll_spike_events(max_events=4096))
            if not blocks:
                time.sleep(0.005)
                continue
            started = time.perf_counter()
            for block in blocks:
                for snip in sorter.process_block(block):
                    sorted_counts[snip.channel_index][snip.unit_id] += 1
            latencies.append((time.perf_counter() - started) * 1000.0)
    finally:
        dropped = source.get_dropped_count()
        source.disconnect()

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"数据源: {meta.source_name} ({meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz)")
    print(f"分选插件: {sorter.display_name} [{sorter.name}]")
    print(f"已处理波形块: {total_blocks} | 全局 Spike 事件: {total_events}")
    print(f"缓冲丢弃数: {dropped}")
    print(f"在线分选平均批次延迟: {avg_latency:.3f} ms")
    for ch in active_channels:
        print(f"  通道 {ch:02d}: 分类计数={dict(sorted(sorted_counts[ch].items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
