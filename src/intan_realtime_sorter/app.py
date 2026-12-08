"""命令行入口：支持通过算法注册表热切换分选插件、离线模拟全链路验证与界面启动。"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from .core.types import WaveformBlock
from .io.mock_source import MockDataSource
from .sorting import create_sorter, list_sorters


def run_mock_pipeline(
    seconds: float = 1.5,
    num_active_channels: int = 8,
    sorter_name: str = "pca_gmm_online",
) -> int:
    """基于 MockDataSource 与 BaseSpikeSorter 插件运行端到端模拟验证。"""
    active_channels = list(range(num_active_channels))
    source = MockDataSource(
        num_channels=1024,
        active_channels=active_channels,
        spike_prob_per_block=0.35,
        realtime=False,
    )
    sorter = create_sorter(sorter_name)
    meta = source.connect()
    sorter.configure(sample_rate_hz=meta.sample_rate_hz, thresholds_uv=-50.0)
    source.start_acquisition()

    calib_seconds = min(seconds * 0.5, 1.0)
    online_seconds = max(0.2, seconds - calib_seconds)

    calib_blocks: list[WaveformBlock] = []
    total_blocks = 0
    total_events = 0

    try:
        deadline = time.perf_counter() + calib_seconds
        while time.perf_counter() < deadline:
            blocks = source.poll_waveform_blocks(max_blocks=64)
            events = source.poll_spike_events(max_events=4096)
            total_blocks += len(blocks)
            total_events += len(events)
            calib_blocks.extend(blocks)
            time.sleep(0.01)

        sorter.calibrate(calib_blocks)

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
            for block in blocks:
                for snip in sorter.process_block(block):
                    sorted_counts[snip.channel_index][snip.unit_id] += 1
            online_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
    finally:
        dropped = source.get_dropped_count()
        source.disconnect()

    avg_lat = (
        sum(online_latencies_ms) / len(online_latencies_ms) if online_latencies_ms else 0.0
    )
    calibrated_channels = {tpl.channel_index for tpl in sorter.get_templates()}
    print(f"数据源: {meta.source_name} ({meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz)")
    print(f"分选插件: {sorter.display_name} [{sorter.name}]")
    print(f"已处理波形块: {total_blocks} | 全局 Spike 事件: {total_events}")
    print(f"完成校准通道: {len(calibrated_channels)}/{num_active_channels} | 缓冲丢弃数: {dropped}")
    print(f"在线分选平均批次延迟: {avg_lat:.3f} ms")
    for ch in active_channels:
        units = len(sorter.get_templates(channel_index=ch))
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
    parser.add_argument(
        "--sorter",
        default="pca_gmm_online",
        help="从算法注册表选择要使用的在线分选插件名（默认 pca_gmm_online）",
    )
    parser.add_argument(
        "--list-sorters",
        action="store_true",
        help="列出所有已注册的可插拔分选算法并退出",
    )
    parser.add_argument(
        "--source",
        choices=["mock", "rhx"],
        default="mock",
        help="图形界面默认数据源（mock 或 rhx，默认 mock）",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="启动图形界面后自动开始实时采集",
    )
    parser.add_argument(
        "--no-auto-connect",
        action="store_true",
        help="启动图形界面时不自动连接数据源",
    )
    args = parser.parse_args(argv)

    if args.list_sorters:
        print("当前已注册分选算法插件：")
        for info in list_sorters():
            mode = "多通道联合" if info["supports_multichannel"] else "单通道独立"
            print(f"  - {info['name']}: {info['display_name']}（{mode}）")
        return 0

    if args.mock:
        return run_mock_pipeline(
            seconds=args.seconds,
            num_active_channels=args.channels,
            sorter_name=args.sorter,
        )

    try:
        from .ui.main_window import launch_gui
    except ImportError as exc:
        print(f"缺少图形界面依赖（{exc}）。请运行 `uv sync --extra ui` 安装 PySide6 与 pyqtgraph。")
        return 1

    grid_size = 32 if args.channels >= 32 else 16
    return launch_gui(
        default_source=args.source,
        default_sorter=args.sorter,
        default_grid_size=grid_size,
        auto_connect=not args.no_auto_connect,
        auto_start=args.auto_start,
    )


if __name__ == "__main__":
    raise SystemExit(main())
