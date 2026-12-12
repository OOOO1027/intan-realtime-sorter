"""命令行入口：支持通过算法注册表热切换分选插件、离线/RHD 基准测试与界面启动。"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from . import __version__
from .core.types import WaveformBlock
from .io.mock_source import MockDataSource
from .io.rhd_replay import RHDReplaySource
from .sorting import BaseSpikeSorter, create_sorter, list_sorters


def _sorter_description(sorter: BaseSpikeSorter) -> str:
    backend = getattr(sorter, "calibration_backend", None)
    label = f"{sorter.display_name} [{sorter.name}]"
    if backend:
        label += f" | 校准后端={backend}"
    return label


def run_mock_pipeline(
    seconds: float = 1.5,
    num_active_channels: int = 8,
    sorter_name: str = "pca_gmm_online",
) -> int:
    """基于 MockDataSource 与 BaseSpikeSorter 插件运行端到端模拟验证。"""
    if not 1 <= num_active_channels <= 1024:
        raise ValueError("模拟通道数必须在 1 到 1024 之间")
    active_channels = list(range(num_active_channels))
    source = MockDataSource(
        num_channels=1024,
        active_channels=active_channels,
        spike_prob_per_block=0.35,
        realtime=True,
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

        # 拟合期间持续消费两条数据流，单独报告尚无模型可用的波形块。
        fitting_blocks = 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            fit = pool.submit(sorter.calibrate, calib_blocks)
            while not fit.done():
                fitting_blocks += len(source.poll_waveform_blocks(max_blocks=64))
                total_events += len(source.poll_spike_events(max_events=4096))
                time.sleep(0.003)
            fit.result()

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

            for block in blocks:
                t_start = time.perf_counter()
                snippets = sorter.process_block(block)
                online_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
                for snip in snippets:
                    sorted_counts[snip.channel_index][snip.unit_id] += 1
    finally:
        dropped = source.get_dropped_count()
        source.disconnect()

    avg_lat = sum(online_latencies_ms) / len(online_latencies_ms) if online_latencies_ms else 0.0
    calibrated_channels = {tpl.channel_index for tpl in sorter.get_templates()}
    print(f"数据源: {meta.source_name} ({meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz)")
    print(f"分选插件: {_sorter_description(sorter)}")
    print(
        f"已处理波形块: {total_blocks} | 拟合期间未分类块: {fitting_blocks} | "
        f"全局 Spike 事件: {total_events}"
    )
    print(f"完成校准通道: {len(calibrated_channels)}/{num_active_channels} | 缓冲丢弃数: {dropped}")
    print(f"在线分选平均单块计算耗时: {avg_lat:.3f} ms")
    for ch in active_channels:
        units = len(sorter.get_templates(channel_index=ch))
        counts_str = dict(sorted(sorted_counts[ch].items()))
        print(f"  通道 {ch:02d}: 发现 {units} 个单元 | 在线分类计数={counts_str}")
    return 0


def _benchmark_windows(
    blocks: Iterable[WaveformBlock], calib_samples: int, total_samples: int
) -> tuple[list[WaveformBlock], list[WaveformBlock]]:
    """按实际样点数划界。一个 RHD 物理块遇到时间戳跳变时可能拆成多个连续段。"""
    calibration: list[WaveformBlock] = []
    online: list[WaveformBlock] = []
    seen = 0
    for block in blocks:
        offset = 0
        width = block.samples_uv.shape[1]
        while offset < width and seen < total_samples:
            calibrating = seen < calib_samples
            end = calib_samples if calibrating else total_samples
            count = min(width - offset, end - seen)
            part = block
            if count != width:
                part = replace(
                    block,
                    timestamp_start=block.timestamp_start + offset,
                    samples_uv=np.ascontiguousarray(block.samples_uv[:, offset : offset + count]),
                )
            (calibration if calibrating else online).append(part)
            offset += count
            seen += count
        if seen >= total_samples:
            break
    if seen != total_samples:
        raise ValueError(f"回放数据不完整，期望 {total_samples} 个采样点，实际读取 {seen} 个。")
    return calibration, online


def run_rhd_benchmark(
    rhd_path: str,
    seconds: float = 20.0,
    num_active_channels: int = 32,
    sorter_name: str = "pca_gmm_online",
) -> int:
    """基于真实 .rhd 文件离线高速基准测试指定 BaseSpikeSorter 插件的性能与分选结果。"""
    source = RHDReplaySource(rhd_path=rhd_path, realtime=False, loop=False)
    meta = source.connect()
    try:
        hdr = source.header
        assert hdr is not None
        use_channels = min(num_active_channels, meta.num_channels)
        active_channels = list(range(use_channels))
        source.set_active_waveform_channels(active_channels)
        total_samples = min(
            hdr.num_data_blocks * hdr.samples_per_block, int(seconds * meta.sample_rate_hz)
        )
        if total_samples < 2:
            raise ValueError("基准时长过短，校准和在线阶段都至少需要一个采样点。")
        calib_samples = min(total_samples // 2, int(6.0 * meta.sample_rate_hz))
        max_blocks = math.ceil(total_samples / hdr.samples_per_block)
        calib_blocks, online_blocks = _benchmark_windows(
            source.iter_filtered_blocks(max_blocks=max_blocks), calib_samples, total_samples
        )
    finally:
        source.disconnect()

    sorter = create_sorter(sorter_name)
    sorter.configure(sample_rate_hz=meta.sample_rate_hz, thresholds_uv=-50.0)

    t_cal0 = time.perf_counter()
    templates = sorter.calibrate(calib_blocks)
    calib_ms = (time.perf_counter() - t_cal0) * 1000.0

    online_latencies_ms: list[float] = []
    sorted_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    total_spikes = 0
    # 不跨通道、单元或记录缺口拼接 ISI。U0 为未分选脉冲，不计入单元质量。
    timestamps: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    segment = 0
    next_timestamp = None
    for block in online_blocks:
        if next_timestamp is not None and block.timestamp_start != next_timestamp:
            segment += 1
        next_timestamp = block.timestamp_start + block.samples_uv.shape[1]
        t0 = time.perf_counter()
        snips = sorter.process_block(block)
        online_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_spikes += len(snips)
        for snip in snips:
            sorted_counts[snip.channel_index][snip.unit_id] += 1
            if snip.unit_id > 0:
                timestamps[segment, snip.channel_index, snip.unit_id].append(snip.timestamp)

    avg_lat = float(np.mean(online_latencies_ms))
    p95_lat, p99_lat = np.percentile(online_latencies_ms, [95, 99])
    missed_budget = sum(
        latency > block.samples_uv.shape[1] * 1000.0 / meta.sample_rate_hz
        for latency, block in zip(online_latencies_ms, online_blocks)
    )
    isi_rates = [
        float(tpl.extra["isi_violation_rate"])
        for tpl in templates
        if "isi_violation_rate" in tpl.extra
    ]
    calib_isi = f"{np.mean(isi_rates):.2%}" if isi_rates else "—"
    n_intervals = violations = 0
    for times in timestamps.values():
        intervals = np.diff(np.sort(times)) * (1000.0 / meta.sample_rate_hz)
        n_intervals += intervals.size
        violations += int(np.count_nonzero(intervals < 1.5))
    online_isi = (
        f"{violations / n_intervals:.2%}（{violations}/{n_intervals} 个间隔）"
        if n_intervals
        else "—（无有效间隔）"
    )
    calibrated_channels = {tpl.channel_index for tpl in templates}

    print(
        f"RHD 样本: {meta.source_name} (v{hdr.version_major}.{hdr.version_minor}, "
        f"{meta.num_channels} 通道 @ {meta.sample_rate_hz:.0f} Hz, 总块数={hdr.num_data_blocks})"
    )
    print(f"分选插件: {_sorter_description(sorter)} (测试通道数={use_channels})")
    print(
        f"校准耗时: {calib_ms:.1f} ms ({len(calib_blocks)} 块，{calib_samples} 点) | "
        f"发现单元: {len(templates)} 个（覆盖 {len(calibrated_channels)} 通道） | "
        f"校准期 ISI 违规率（模板均值）{calib_isi}"
    )
    print(
        f"在线阶段 ({len(online_blocks)} 块，{total_samples - calib_samples} 点): "
        f"检出脉冲 {total_spikes} 个 | "
        f"分选均值 {avg_lat:.3f} ms | P95 {p95_lat:.3f} ms | P99 {p99_lat:.3f} ms | "
        f"超采样预算={missed_budget}/{len(online_blocks)} | "
        f"在线 ISI 违规率（< 1.5 ms）{online_isi}"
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
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--smoke-ui",
        action="store_true",
        help="仅用合成数据离屏验证图形界面、校准和关闭流程，完成后退出",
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
        help="运行时长（秒，默认模拟 1.5，RHD 基准 20）",
    )
    parser.add_argument(
        "--channels",
        type=int,
        help="波形通道数（默认模拟 8，RHD 基准 32，界面 1–64 路，默认 16）",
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
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds 必须是有限正数")
    if args.channels is not None and args.channels <= 0:
        parser.error("--channels 必须是正整数")
    if args.benchmark and not args.rhd:
        parser.error("--benchmark 需要指定 --rhd")

    if args.smoke_ui:
        if args.mock or args.rhd or args.benchmark or args.source != "mock" or args.list_sorters:
            parser.error("--smoke-ui 是独立的模拟界面检查，请单独使用")
        from .ui.smoke import run_ui_smoke

        return run_ui_smoke()

    if args.list_sorters:
        print("当前已注册分选算法插件：")
        for info in list_sorters():
            mode = "多通道联合" if info["supports_multichannel"] else "单通道独立"
            print(f"  - {info['name']}: {info['display_name']}（{mode}）")
        return 0

    if args.sorter not in {info["name"] for info in list_sorters()}:
        parser.error("未知分选算法，请用 --list-sorters 查询可用选项")
    if args.mock and (args.rhd or args.benchmark or args.source != "mock"):
        parser.error("--mock 只运行命令行模拟，不能同时指定回放或其他数据源")
    if args.rhd and args.source == "rhx":
        parser.error("--rhd 与 --source rhx 不能同时使用")
    if args.mock:
        if args.channels is not None and args.channels > 1024:
            parser.error("模拟源最多支持 1024 通道")
        return run_mock_pipeline(
            seconds=args.seconds if args.seconds is not None else 1.5,
            num_active_channels=args.channels if args.channels is not None else 8,
            sorter_name=args.sorter,
        )

    if args.rhd and args.benchmark:
        return run_rhd_benchmark(
            rhd_path=args.rhd,
            seconds=args.seconds if args.seconds is not None else 20.0,
            num_active_channels=args.channels if args.channels is not None else 32,
            sorter_name=args.sorter,
        )

    if args.auto_start and args.no_auto_connect:
        parser.error("--auto-start 需要自动连接，请移除 --no-auto-connect")
    if args.channels is not None and args.channels > 64:
        parser.error("图形界面最多可同时观察 64 路波形")
    try:
        from .ui.main_window import launch_gui
    except ImportError as exc:
        print(f"缺少图形界面依赖（{exc}）。请运行 `uv sync --extra ui` 安装 PySide6 与 pyqtgraph。")
        return 1

    default_source = "rhd" if args.rhd else args.source
    channel_count = args.channels or 16
    grid_size = next(size for size in (16, 32, 64) if channel_count <= size)
    return launch_gui(
        default_source=default_source,
        default_sorter=args.sorter,
        default_grid_size=grid_size,
        initial_channel_count=channel_count,
        auto_connect=not args.no_auto_connect,
        auto_start=args.auto_start,
        rhd_path=args.rhd,
    )


if __name__ == "__main__":
    raise SystemExit(main())
