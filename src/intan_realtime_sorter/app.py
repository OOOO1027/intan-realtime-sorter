"""命令行入口：支持通过算法注册表热切换分选插件、离线/RHD 基准测试与界面启动。"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

from .core.types import WaveformBlock
from .io.mock_source import MockDataSource
from .io.rhd_replay import RHDReplaySource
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


def run_rhd_benchmark(
    rhd_path: str,
    seconds: float = 20.0,
    num_active_channels: int = 32,
    sorter_name: str = "pca_gmm_online",
) -> int:
    """基于真实 .rhd 文件离线高速基准测试指定 BaseSpikeSorter 插件的性能与分选结果。"""
    source = RHDReplaySource(rhd_path=rhd_path, realtime=False, loop=False)
    meta = source.connect()
    hdr = source.header
    assert hdr is not None

    use_channels = min(num_active_channels, meta.num_channels)
    active_channels = list(range(use_channels))
    source.set_active_waveform_channels(active_channels)

    blocks_per_sec = meta.sample_rate_hz / hdr.samples_per_block
    total_target_blocks = min(hdr.num_data_blocks, max(4, int(seconds * blocks_per_sec)))
    calib_block_count = max(2, min(total_target_blocks // 2, int(6.0 * blocks_per_sec)))

    all_blocks = list(source.iter_filtered_blocks(max_blocks=total_target_blocks))
    calib_blocks = all_blocks[:calib_block_count]
    online_blocks = all_blocks[calib_block_count:]

    sorter = create_sorter(sorter_name)
    sorter.configure(sample_rate_hz=meta.sample_rate_hz, thresholds_uv=-50.0)

    t_cal0 = time.perf_counter()
    templates = sorter.calibrate(calib_blocks)
    calib_ms = (time.perf_counter() - t_cal0) * 1000.0

    online_latencies_ms: list[float] = []
    sorted_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    total_spikes = 0
    for block in online_blocks:
        t0 = time.perf_counter()
        snips = sorter.process_block(block)
        online_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_spikes += len(snips)
        for snip in snips:
            sorted_counts[snip.channel_index][snip.unit_id] += 1

    avg_lat = (
        sum(online_latencies_ms) / len(online_latencies_ms) if online_latencies_ms else 0.0
    )
    p95_lat = (
        float(sorted(online_latencies_ms)[int(0.95 * (len(online_latencies_ms) - 1))])
        if online_latencies_ms
        else 0.0
    )
    isi_rates = [
        float(tpl.extra["isi_violation_rate"])
        for tpl in templates
        if "isi_violation_rate" in tpl.extra
    ]
    mean_isi = (sum(isi_rates) / len(isi_rates)) * 100.0 if isi_rates else 0.0
    calibrated_channels = {tpl.channel_index for tpl in templates}

    print(
        f"RHD 样本: {meta.source_name} (v{hdr.version_major}.{hdr.version_minor}, "
        f"{meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz, 总块数={hdr.num_data_blocks})"
    )
    print(f"分选插件: {sorter.display_name} [{sorter.name}] (测试通道数={use_channels})")
    print(
        f"校准耗时: {calib_ms:.1f} ms ({len(calib_blocks)} 块) | "
        f"发现单元: {len(templates)} 个（覆盖 {len(calibrated_channels)} 通道）"
    )
    print(
        f"在线阶段 ({len(online_blocks)} 块): 检出脉冲 {total_spikes} 个 | "
        f"均值延迟 {avg_lat:.3f} ms | P95 {p95_lat:.3f} ms | 平均 ISI 违规率 {mean_isi:.2f}%"
    )
    for ch in active_channels:
        units = len(sorter.get_templates(channel_index=ch))
        counts_str = dict(sorted(sorted_counts[ch].items()))
        if units > 0 or counts_str:
            print(f"  通道 {ch:02d}: {units} 单元 | 在线计数={counts_str}")
    return 0


def _ensure_utf8_streams() -> None:
    """在非 UTF-8 控制台（如英文 Windows cp1252）下安全重配标准流编码。"""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_streams()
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
        "--rhd",
        default=None,
        help="指定本地 Intan .rhd 文件路径用于离线基准测试或界面回放",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="配合 --rhd 运行无界面基准测试并输出性能与分选指标",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=1.5,
        help="模拟或基准运行时长（秒，默认 1.5）",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=8,
        help="默认启用的波形通道数（默认 8）",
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
        choices=["mock", "rhx", "rhd"],
        default="mock",
        help="图形界面默认数据源（mock / rhx / rhd，默认 mock）",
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

    if args.rhd and args.benchmark:
        bench_ch = args.channels if args.channels != 8 else 32
        bench_sec = args.seconds if args.seconds != 1.5 else 20.0
        return run_rhd_benchmark(
            rhd_path=args.rhd,
            seconds=bench_sec,
            num_active_channels=bench_ch,
            sorter_name=args.sorter,
        )

    try:
        from .ui.main_window import launch_gui
    except ImportError as exc:
        print(f"缺少图形界面依赖（{exc}）。请运行 `uv sync --extra ui` 安装 PySide6 与 pyqtgraph。")
        return 1

    default_source = "rhd" if args.rhd else args.source
    grid_size = 32 if args.channels >= 32 else 16
    return launch_gui(
        default_source=default_source,
        default_sorter=args.sorter,
        default_grid_size=grid_size,
        auto_connect=not args.no_auto_connect,
        auto_start=args.auto_start,
        rhd_path=args.rhd,
    )


if __name__ == "__main__":
    raise SystemExit(main())
