"""Deterministic UTF-8 export of a single immutable session cut."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from .. import __version__
from ..sorting.validity import Interval
from .channel_map import MAP_COLUMNS
from .statistics import (
    ChannelSummary,
    Discard,
    EpochSnapshot,
    Event,
    PendingEvent,
    SessionSnapshot,
    Skip,
    UnitSummary,
)


def _commit() -> str | None:
    try:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).with_name("commit.txt").read_text("ascii").strip()
        root = Path(__file__).resolve().parents[3]
        if (root / ".git").exists():
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


# 程序启动时取一次，导出旧分段时不再读工作树。
_COMMIT = _commit()


def _channel_lists(report: SessionSnapshot, epoch: EpochSnapshot) -> tuple[list[str], list[str]]:
    waveform = [report.channel_names[ch] for ch, _ in epoch.coverage]
    events = [r.channel_index for r in epoch.channels if r.rhx_events or r.rhx_samples]
    return waveform, [report.channel_names[ch] for ch in events]


def describe_export(report: SessionSnapshot) -> str:
    """Show every interval and its measured channels from the exact cut being saved."""
    lines = ["导出整个会话，含已封存分段。样点范围含起点、不含终点。"]
    for e in report.epochs:
        wave, events = _channel_lists(report, e)
        extra = sorted(set(events) - set(wave))
        lines.append(
            f"分段 {e.epoch_id} · 时钟 {e.clock_id} · 第 {e.replay_pass} 圈"
            f" · [{e.start_sample}, {e.end_sample}) 样点"
            f" · [{e.start_sample / report.fs:.6f}, {e.end_sample / report.fs:.6f}) 秒"
            f"\n波形通道 {', '.join(wave) or '无'}"
        )
        if extra:
            lines.append("仅事件通道 " + ", ".join(extra))
        if e.skips:
            lines.append(f"未分析 {e.skipped_samples} 样点，放弃 {e.discarded_peaks} 个已检峰")
    if report.pending:
        names = sorted({report.channel_names[ch] for ch in report.pending_channels})
        lines.append(f"待确认事件 {len(report.pending)} 条，单列通道 " + ", ".join(names))
    return "\n".join(lines)


def export_session_bundle(output_dir: str | Path, report: SessionSnapshot) -> Path:
    """Write all segments without timestamps, live lookups or path-dependent metadata."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    summaries = []
    ids = ["session_id", "epoch_id", "clock_id", "replay_pass"]
    columns = {
        "events": Event._fields,
        "intervals": Interval._fields,
        "discards": Discard._fields,
        "channels": (
            "native_name", *ChannelSummary._fields, "exposure_intervals", *MAP_COLUMNS,
            "map_sha256", "joint_channels",
        ),
        "units": UnitSummary._fields,
        "skips": Skip._fields,
        "gaps": ("start_sample", "end_sample"),
    }
    if any(e.grouping != "单通道独立" for e in report.epochs):
        columns.update(single_events=Event._fields, single_units=UnitSummary._fields)
    with ExitStack() as stack:

        def writer(name: str, header: list[str]) -> csv.writer:
            f = stack.enter_context(
                (path / f"{name}.csv").open("w", encoding="utf-8-sig", newline="")
            )
            stream = csv.writer(f)
            stream.writerow(header)
            return stream

        writers = {name: writer(name, [*ids, *fields]) for name, fields in columns.items()}
        pending = writer("pending_events", ["session_id", "status", *PendingEvent._fields])
        pending.writerows((report.session_id, "待确认", *row) for row in report.pending)
        for e in report.epochs:
            prefix = (report.session_id, e.epoch_id, e.clock_id, e.replay_pass)
            if "single_events" in writers:
                writers["single_events"].writerows((*prefix, *row) for row in e.single_events)
                writers["single_units"].writerows((*prefix, *row) for row in e.single_units)
            writers["intervals"].writerows((*prefix, *row) for row in e.intervals)
            writers["discards"].writerows((*prefix, *row) for row in e.discards)
            writers["events"].writerows((*prefix, *row) for row in e.events)
            writers["units"].writerows((*prefix, *row) for row in e.units)
            writers["skips"].writerows((*prefix, *row) for row in e.skips)
            spans = sorted([*e.spans, *((s.start_sample, s.end_sample) for s in e.skips
                                        if s.start_sample < s.end_sample)])
            writers["gaps"].writerows(
                (*prefix, a[1], b[0]) for a, b in zip(spans, spans[1:]) if a[1] < b[0]
            )
            coverage = dict(e.coverage)
            channels = []
            for row in e.channels:
                ch = row.channel_index
                if ch in coverage or row.local_candidates or row.rhx_events or row.rhx_samples:
                    channels.append(ch)
                writers["channels"].writerow(
                    (
                        *prefix,
                        report.channel_names[ch],
                        *row[:-1],
                        json.dumps(tuple(row.threshold_history)),
                        json.dumps(coverage.get(ch, ())),
                        *e.layout.fields(ch),
                        e.layout.version,
                        json.dumps(e.layout.members(ch, len(e.channels)))
                        if e.grouping != "单通道独立" else "",
                    )
                )
            wave, events = _channel_lists(report, e)
            common = [w for w in e.intervals if w.reason == "共模"]
            summaries.append(
                dict(
                    zip(ids, prefix),
                    algorithm=e.algorithm,
                    settings=json.loads(e.settings),
                    observed_channels=wave,
                    voltage_inputs=[
                        {"sample": t, "channels": list(ids), "wide_channels": list(wide)}
                        for t, ids, wide in e.voltage_inputs
                    ],
                    common_mode_count=len(common),
                    common_mode_seconds=sum(w.end_sample-w.start_sample for w in common)/report.fs,
                    suppressed_count=e.suppressed_count,
                    suppressed_seconds=e.suppressed_samples / report.fs,
                    suppressed_peaks=e.suppressed_peaks,
                    u0_counts=list(e.u0_counts),
                    reason=e.reason,
                    sealed=e.sealed,
                    repeated=e.replay_pass > 1,
                    start_sample=e.start_sample,
                    end_sample=e.end_sample,
                    start_s=e.start_sample / report.fs,
                    end_s=e.end_sample / report.fs,
                    channels=[report.channel_names[i] for i in channels],
                    waveform_channels=wave,
                    event_channels=events,
                    effective_samples=e.effective_samples,
                    skipped_samples=e.skipped_samples,
                    skipped_batches=e.skipped_batches,
                    input_peaks=e.input_peaks,
                    discarded_peaks=e.discarded_peaks,
                    rhx_events=sum(c.rhx_events for c in e.channels),
                    grouping=e.grouping,
                    single_channel_candidates=len(e.single_events),
                    reference_changes=list(e.reference_changes),
                    harmonic_changes=list(e.harmonic_changes),
                    **e.summary(),
                    losses=dict(e.losses),
                )
            )
        if any(e.rhx_lag is not None for e in report.epochs):
            for row, e in zip(summaries, report.epochs, strict=True):
                row["rhx_lag"] = (
                    dict(zip(("last_s", "max_s", "warning"), e.rhx_lag)) if e.rhx_lag else {}
                )
        if summaries:
            summary = writer("summary", list(summaries[0]))
            for item in summaries:
                summary.writerow(
                    [
                        json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for v in item.values()
                    ]
                )
    totals = {
        key: sum(row[key] for row in summaries if not row["repeated"])
        for key in (
            "effective_samples",
            "skipped_samples",
            "skipped_batches",
            "input_peaks",
            "discarded_peaks",
            "local_candidates",
            "unassigned",
            "rhx_events",
            "common_mode_count",
            "common_mode_seconds",
            "suppressed_count",
            "suppressed_seconds",
            "suppressed_peaks",
            "software_groups",
            "all_candidates",
            "good_candidates",
            "all_channel_seconds",
            "good_channel_seconds",
            *(key for key in (summaries[0] if summaries else {}) if key.startswith("groups_")),
        )
    }
    for scope in ("all", "good"):
        seconds = totals[f"{scope}_channel_seconds"]
        totals[f"{scope}_rate_hz"] = totals[f"{scope}_candidates"] / seconds if seconds else None
    manifest = dict(
        software={"version": __version__, "commit": _COMMIT},
        source=json.loads(report.source),
        rate_definition="按样点。全部候选含未屏蔽坏道，好道限阻抗正常且无持续波形异常。临时饱和只扣对应区间。各除以相应通道秒。",
        rhx_definition="独立事件按段内事件输出时长。事件丢失、输出变动或未确认覆盖时留空。",
        quality_definition=(
            "开路短路优先排除，少于50峰为样本不足。全段正负对称比>0.5为噪声，"
            "排除负峰前0.3到后1.5毫秒的正峰。pos_neg_symmetry_ratio为最近两秒，"
            "分级使用epoch_symmetry_ratio。均值波形峰峰值/(2×噪声)≥4且"
            "组内<2ms间隔比例/(1-exp(-0.002×组发放率))≤0.5为良好分离。"
            "U0仅计入检出，独立单道副表不重复计入联合结果。"
        ),
        session_id=report.session_id,
        sample_rate_hz=report.fs,
        epochs=summaries,
        intervals="[start_sample,end_sample)",
        session=totals,
        session_scope="First pass only. All passes are itemized by epoch.",
        pending_events=len(report.pending),
        pending_channels=sorted({report.channel_names[ch] for ch in report.pending_channels}),
        pending_status="待确认",
    )
    (path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    return path
