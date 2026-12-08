"""命令行入口：支持离线模拟全链路验证及后续图形界面启动。"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from .core.types import SpikeSnippet
from .io.mock_source import MockDataSource
from .sorting.online_sorter import ChannelOnlineSorter, detect_spikes_in_block


def run_mock_pipeline(seconds: float = 1.5, num_active_channels: int = 8) -> int:
    """基于 MockDataSource 运行完整的“校准 + 实时分选”端到端验证流程。"""
    active_channels = list(range(num_active_channels))
    source = MockDataSource(
        num_channels=1024,
        active_channels=active_channels,
        spike_prob_per_block=0.35,
        realtime=False,
    )
    meta = source.connect()
    source.start_acquisition()

    calib_seconds = min(seconds * 0.5, 1.0)
    online_seconds = max(0.2, seconds - calib_seconds)

    calib_snippets: dict[int, list[SpikeSnippet]] = defaultdict(list)
    total_blocks = 0
    total_events = 0

    try:
        deadline = time.perf_counter() + calib_seconds
        while time.perf_counter() < deadline:
            blocks = source.poll_waveform_blocks(max_blocks=64)
            events = source.poll_spike_events(max_events=4096)
            total_blocks += len(blocks)
            total_events += len(events)
            for block in blocks:
                for snip in detect_spikes_in_block(block, thresholds_uv=-50.0):
                    calib_snippets[snip.channel_index].append(snip)
            time.sleep(0.01)

        sorters: dict[int, ChannelOnlineSorter] = {}
        for ch in active_channels:
            snips = calib_snippets.get(ch, [])
            if len(snips) >= 12:
                sorter = ChannelOnlineSorter(channel_index=ch)
                sorter.fit_calibration(snips)
                sorters[ch] = sorter

        sorted_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        online_latencies_ms: list[float] = []
        deadline = time.perf_counter() + online_seconds
        while time.perf_counter() < deadline:
            blocks = source.poll_waveform_blocks(max_blocks=64)
            events = source.poll_spike_events(max_events=4096)
            total_blocks += len(blocks)
            total_events += len(events)
            if not blocks:
                time.sleep(0.005)
                continue

            t_start = time.perf_counter()
            per_ch: dict[int, list[SpikeSnippet]] = defaultdict(list)
            for block in blocks:
                for snip in detect_spikes_in_block(block, thresholds_uv=-50.0):
                    per_ch[snip.channel_index].append(snip)
            for ch, snips in per_ch.items():
                sorter = sorters.get(ch)
                predicted = sorter.predict_batch(snips) if sorter is not None else snips
                for item in predicted:
                    sorted_counts[ch][item.unit_id] += 1
            online_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
    finally:
        dropped = source.get_dropped_count()
        source.disconnect()

    avg_lat = (
        sum(online_latencies_ms) / len(online_latencies_ms) if online_latencies_ms else 0.0
    )
    print(f"数据源: {meta.source_name} ({meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz)")
    print(f"已处理波形块: {total_blocks} | 全局 Spike 事件: {total_events}")
    print(f"完成校准通道: {len(sorters)}/{num_active_channels} | 缓冲丢弃数: {dropped}")
    print(f"在线分选平均批次延迟: {avg_lat:.3f} ms")
    for ch in active_channels:
        units = len(sorters[ch].templates) if ch in sorters else 0
        counts_str = dict(sorted(sorted_counts[ch].items()))
        print(f"  通道 {ch:02d}: 发现 {units} 个单元 | 在线分类计数={counts_str}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="intan-realtime-sorter",
        description="面向 Intan RHX 的实时多通道 Spike 分选伴侣程序",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="使用 MockDataSource 运行离线端到端模拟验证",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=1.5,
        help="启用 --mock 时的模拟运行时长（秒，默认 1.5）",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=8,
        help="模拟运行时启用的高通波形通道数（默认 8）",
    )
    args = parser.parse_args(argv)

    if args.mock:
        return run_mock_pipeline(seconds=args.seconds, num_active_channels=args.channels)

    print("交互式图形界面正在 Issue #4 中开发。可先使用 `--mock` 运行全链路模拟验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
