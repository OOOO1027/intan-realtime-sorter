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
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="启动主窗口并自动关闭，不连接数据源",
    )
    parser.add_argument("--host", "--rhx-host", help="RHX 地址或主机名")
    parser.add_argument("--command-port", type=int, help="RHX 命令端口（默认 5000）")
    parser.add_argument("--waveform-port", type=int, help="RHX 波形端口（默认 5001）")
    parser.add_argument("--spike-port", type=int, help="RHX 事件端口（默认 5002）")
    args = parser.parse_args(argv)
    values = {
        key: getattr(args, key)
        for key in ("host", "command_port", "waveform_port", "spike_port")
        if getattr(args, key) is not None
    }
    endpoint = None
    if values:
        from .ui.app_settings import rhx_endpoint

        try:
            endpoint = rhx_endpoint(values)
        except ValueError as exc:
            parser.error(str(exc))
    if args.smoke_test and (args.auto_connect or args.auto_start or args.list_sorters):
        parser.error("--smoke-test 不能与自动连接、自动采集或列出算法同时使用")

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
        smoke_test=args.smoke_test,
        **({"rhx_endpoint": endpoint} if endpoint else {}),
    )


if __name__ == "__main__":
    raise SystemExit(main())
