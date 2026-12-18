"""Deterministic UTF-8 export of a single immutable session cut."""

from __future__ import annotations

import csv
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .statistics import EpochSnapshot, Event, PendingEvent, SessionSnapshot, Skip, UnitSummary


def _channel_lists(report: SessionSnapshot, epoch: EpochSnapshot) -> tuple[list[str], list[str]]:
    waveform = [report.channel_names[ch] for ch, _ in epoch.coverage]
    events = sorted({r.channel_index for r in epoch.events if r.source == "rhx"})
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
        names = sorted({report.channel_names[r.channel_index] for r in report.pending})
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
        "channels": (
            "channel_index",
            "native_name",
            "local_candidates",
            "unassigned",
            "rhx_events",
            "effective_samples",
            "exposure_intervals",
        ),
        "units": UnitSummary._fields,
        "skips": Skip._fields,
        "gaps": ("start_sample", "end_sample"),
    }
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
            writers["events"].writerows((*prefix, *row) for row in e.events)
            writers["units"].writerows((*prefix, *row) for row in e.units)
            writers["skips"].writerows((*prefix, *row) for row in e.skips)
            spans = sorted([*e.spans, *((s.start_sample, s.end_sample) for s in e.skips)])
            writers["gaps"].writerows(
                (*prefix, a[1], b[0]) for a, b in zip(spans, spans[1:]) if a[1] < b[0]
            )
            local, unassigned, rhx = Counter(), Counter(), Counter()
            for row in e.events:
                if row.source == "rhx":
                    rhx[row.channel_index] += 1
                else:
                    local[row.channel_index] += 1
                    if row.unit_or_spike_id == 0:
                        unassigned[row.channel_index] += 1
            coverage = dict(e.coverage)
            channels = sorted(set(coverage) | set(local) | set(rhx))
            for ch in channels:
                intervals = coverage.get(ch, ())
                writers["channels"].writerow(
                    (
                        *prefix,
                        ch,
                        report.channel_names[ch],
                        local[ch],
                        unassigned[ch],
                        rhx[ch],
                        sum(b - a for a, b in intervals),
                        json.dumps(intervals),
                    )
                )
            wave, events = _channel_lists(report, e)
            summaries.append(
                dict(
                    zip(ids, prefix),
                    algorithm=e.algorithm,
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
                    local_candidates=sum(local.values()),
                    unassigned=sum(unassigned.values()),
                    software_groups=len(e.units),
                    rhx_events=sum(rhx.values()),
                    losses=dict(e.losses),
                )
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
        )
    }
    manifest = dict(
        session_id=report.session_id,
        sample_rate_hz=report.fs,
        epochs=summaries,
        intervals="[start_sample,end_sample)",
        session=totals,
        session_scope="First pass only. All passes are itemized by epoch.",
        pending_events=len(report.pending),
        pending_channels=sorted({report.channel_names[r.channel_index] for r in report.pending}),
        pending_status="待确认",
    )
    (path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    return path
