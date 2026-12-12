"""生成适合联调反馈的本地摘要，只写入列出的设置和计数。"""

from __future__ import annotations

import platform

from .. import __version__
from .state import StatusSnapshot


def session_report(
    status: StatusSnapshot,
    *,
    source: str,
    sample_rate_hz: float,
    threshold_uv: float,
    artifact_filter: bool,
    fps: float,
    grid_size: int,
    calibration_seconds: float,
    backend: str | None,
) -> str:
    """不导出原始记录、设备标识、文件名、主机名、路径及可能含上述信息的日志。"""
    sources = {"mock": "合成模拟", "rhx": "RHX 网络流", "rhd": "本地 RHD 回放"}
    mode = "运行中" if status.running else ("已停止" if status.connected else "连接已中断")
    fit = "校准中" if status.calibrating else ("已校准" if status.is_calibrated else "未校准")
    pending = status.pending_waveform_blocks
    rows = [
        ("版本", __version__),
        ("环境", f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"),
        ("数据源", sources[source]),
        ("采集状态", mode),
        ("采样率", f"{sample_rate_hz:g} Hz"),
        ("激活 / 总通道", f"{status.active_channel_count} / {status.total_channels}"),
        ("网格上限", grid_size),
        ("分选插件", status.sorter_name),
        ("校准后端", backend or "未单独报告"),
        ("当前阈值", f"{threshold_uv:g} µV"),
        ("同步伪迹开关", "开启" if artifact_filter else "关闭"),
        ("当前校准时长设置", f"{calibration_seconds:g} 秒"),
        ("校准状态", fit),
        ("拟合耗时", f"{status.fit_duration_ms:.2f} ms" if status.fit_duration_ms else "—"),
        ("模板单元 / 已校准通道", f"{status.total_unit_count} / {status.calibrated_channel_count}"),
        ("界面刷新估计", f"{fps:.1f} 帧/秒" if fps else "—"),
        ("最近 30 块分选均值", f"{status.avg_batch_latency_ms:.3f} ms"),
        ("最近 30 块分选峰值", f"{status.peak_block_latency_ms:.3f} ms"),
        ("排队波形块", pending if pending is not None else "—"),
        ("丢弃条目合计", status.dropped_count),
        (
            "丢弃波形块",
            status.dropped_count - status.dropped_events
            if status.dropped_events is not None
            else "—",
        ),
        ("丢弃事件", status.dropped_events if status.dropped_events is not None else "—"),
        ("时间轴异常或坏块", status.stream_gaps),
        ("波形连接换组", status.layout_switches),
        ("已屏蔽伪迹", status.suppressed_artifact_count),
        ("存在错误提示", "是" if status.last_error else "否"),
    ]
    return (
        "# Intan 联调记录\n\n"
        "以下为导出时刻的界面快照。分选耗时仅计单块计算。丢弃条目包含缓冲覆盖及换组丢弃。\n\n"
        "| 项目 | 当前值 |\n|---|---|\n"
        + "".join(f"| {label} | {value} |\n" for label, value in rows)
        + "\n## 现场补充\n\n"
        "- RHX 版本与工作模式（回放或真机）\n"
        "- 连续运行时长和工作站配置\n"
        "- 操作顺序、预期结果与实测现象\n"
        "- 原始录盘连续性与重连情况\n\n"
        "分享前请核对以上信息，移除个人信息、样本名称、路径和原始信号。\n"
    )
