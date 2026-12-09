"""命令行入口：启动 Intan RHX 实时分选界面。"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

from .io.rhd_replay import RHDReplaySource
from .sorting import create_sorter
from .sorting.catalog import ALGORITHM_CATALOG, algorithm_requires_calibration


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
        description="面向 Intan RHX 的实时多通道 Spike 分选与可视化伴侣程序",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=32,
        help="界面网格通道数（16 或 32，默认 32）",
    )
    parser.add_argument(
        "--sorter",
        default="online_gmm",
        help="在线分选插件名（默认 online_gmm）",
    )
    parser.add_argument(
        "--list-sorters",
        action="store_true",
        help="列出所有已注册的可插拔分选算法并退出",
    )
    parser.add_argument(
        "--rhd",
        default=None,
        help="本地 .rhd 文件路径（配合 --benchmark 使用）",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="对 --rhd 文件运行离线高速基准测试",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=20.0,
        help="--rhd 基准测试时长（秒，默认 20）",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="启动图形界面后自动开始实时采集",
    )
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=4,
        help="最大聚类数（每通道/每组，1-8）",
    )
    parser.add_argument(
        "--auto-connect",
        action="store_true",
        help="启动后自动连接数据源（默认不连接，需手动点“连接”）",
    )
    parser.add_argument(
        "--no-auto-connect",
        action="store_true",
        help="兼容旧参数；现在默认就不自动连接",
    )
    args = parser.parse_args(argv)

    if args.list_sorters:
        print("当前分选算法（算法 × 模式）：")
        for item in ALGORITHM_CATALOG:
            needs_calib = algorithm_requires_calibration(str(item["key"]))
            calib = "需要校准" if needs_calib else "在线，无需校准"
            print(
                f"  - {item['label']}: 单通道={item['single']}，"
                f"四通道={item['multichannel']}（{calib}）"
            )
        return 0

    if args.rhd and args.benchmark:
        return run_rhd_benchmark(
            rhd_path=args.rhd,
            seconds=args.seconds,
            num_active_channels=args.channels,
            sorter_name=args.sorter,
        )

    try:
        from .ui.main_window import launch_gui
    except ImportError as exc:
        print(
            f"缺少图形界面依赖（{exc}）。请运行 `uv sync --extra ui` "
            "安装 PySide6 与 pyqtgraph。"
        )
        return 1

    grid_size = 32 if args.channels >= 32 else 16
    return launch_gui(
        default_source="rhx",
        default_sorter=args.sorter,
        default_grid_size=grid_size,
        auto_connect=args.auto_connect or args.auto_start,
        auto_start=args.auto_start,
        max_clusters=args.max_clusters,
    )


if __name__ == "__main__":
    raise SystemExit(main())
