"""Portable UTF-8 session exports."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from ..sorting.quality import UnitQualityMetrics
from .statistics import ChannelSummary, SessionStatisticsEngine


def _finite(v: object) -> object:
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _value(v: object) -> object:
    if isinstance(v, np.ndarray):
        return json.dumps(_finite(v.tolist()), allow_nan=False)
    return _finite(v)


def export_session_bundle(output_dir: str | Path, engine: SessionStatisticsEngine) -> Path:
    """Export all epochs with half-open sample intervals and one row per event."""
    from contextlib import ExitStack

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "session_id": engine.session_id,
        "sample_rate_hz": engine.fs,
        "epochs": [],
        "intervals": "[start_sample,end_sample)",
        "window_ms": 2,
        "rates": "Hz",
        "rate_hz": "alias for total_rate_hz (local candidates per effective second)",
        "mean_channel_rate_hz": "local candidates per exposed channel-second",
        "occupancy": "sum of occupied channel bins / full exposed channel bins",
    }
    ids = ["session_id", "epoch_id"]
    columns = {
        "channels": [f.name for f in fields(ChannelSummary)],
        "units": ["channel_index", "unit_id", *[f.name for f in fields(UnitQualityMetrics)]],
        "windows_2ms": [
            "channel_index",
            "occupied_windows",
            "valid_windows",
            "occupancy_2ms",
            "exposure_intervals",
        ],
        "events": ["source", "timestamp_sample", "channel_index", "unit_or_spike_id"],
        "gaps": ["start_sample", "end_sample"],
    }
    with ExitStack() as stack:
        writers = {}
        for i in range(len(engine.epochs)):
            snap = engine.snapshot(i)
            summary = snap["summary"]
            if not writers:
                columns["summary"] = [k for k in summary if k not in ids]
                for name, cols in columns.items():
                    f = stack.enter_context(
                        (path / f"{name}.csv").open("w", encoding="utf-8-sig", newline="")
                    )
                    writers[name] = csv.writer(f)
                    writers[name].writerow(ids + cols)
            prefix = [summary[k] for k in ids]
            manifest["epochs"].append(summary)
            writers["summary"].writerow(prefix + [_value(summary[k]) for k in columns["summary"]])
            for c in snap["channels"]:
                writers["channels"].writerow(prefix + [_value(v) for v in asdict(c).values()])
                writers["windows_2ms"].writerow(
                    prefix
                    + [
                        c.channel_index,
                        c.occupied_windows,
                        c.valid_windows,
                        c.occupancy_2ms,
                        json.dumps(snap["coverage"].get(c.channel_index, [])),
                    ]
                )
            for unit in snap["units"]:
                writers["units"].writerow(
                    prefix
                    + [unit.channel_index, unit.unit_id]
                    + [_value(v) for v in asdict(unit.metrics).values()]
                )
            for name in ("events", "gaps"):
                writers[name].writerows(prefix + list(row) for row in snap[name])
    manifest["session"] = engine.session_summary(manifest["epochs"])
    (path / "manifest.json").write_text(
        json.dumps(_finite(manifest), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    return path
