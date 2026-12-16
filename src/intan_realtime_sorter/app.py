"""命令行入口：启动 Intan RHX 实时分选界面。"""

from __future__ import annotations

import argparse
import sys

from .sorting.catalog import ALGORITHM_CATALOG, algorithm_requires_calibration


def _ensure_utf8_streams() -> None:
    """在非 UTF-8 控制台（如英文 Windows cp1252）下安全重配标准流编码。"""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Launch the requested source and GUI configuration."""
    _ensure_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="intan-realtime-sorter",
        description="面向 Intan RHX 的实时多通道 Spike 分选与可视化伴侣程序",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=32,
        help="界面网格通道数（16、32 或 64，默认 32）",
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
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--rhx-host", default="127.0.0.1")
    parser.add_argument("--demo-channels", type=int, choices=(32, 64, 128, 1024))
    parser.add_argument(
        "--demo-scenario",
        choices=("standard_2unit", "harmonic_50hz", "stim_artifact_and_bad_ch", "pure_noise"),
    )
    parser.add_argument("--replay", metavar="PATH")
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

    try:
        from .ui.main_window import launch_gui
    except ImportError as exc:
        print(f"缺少图形界面依赖（{exc}）。请运行 `uv sync --extra ui` 安装 PySide6 与 pyqtgraph。")
        return 1

    demo = args.demo_channels or args.demo_scenario or args.mock
    source = "replay" if args.replay else "demo" if demo else "rhx"
    start = args.auto_start or (source != "rhx" and not args.no_auto_connect)
    grid_size = 64 if args.channels >= 64 else 32 if args.channels >= 32 else 16
    return launch_gui(
        default_source=source,
        demo_channels=args.demo_channels or 64,
        demo_scenario=args.demo_scenario or "standard_2unit",
        replay=args.replay or "",
        rhx_host=args.rhx_host,
        default_sorter=args.sorter,
        default_grid_size=grid_size,
        auto_connect=args.auto_connect or start,
        auto_start=start,
        max_clusters=args.max_clusters,
    )


if __name__ == "__main__":
    raise SystemExit(main())
