import csv
import json
from pathlib import Path

import numpy as np

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.statistics import (
    SessionStatisticsEngine,
    compute_event_rhythm_psd,
    compute_voltage_psd,
)
from intan_realtime_sorter.core.types import ChannelConfig, SpikeEvent, SpikeSnippet, WaveformBlock


def test_sample_clock_gaps_window_and_csv(tmp_path: Path) -> None:
    e = SessionStatisticsEngine(
        30000, [ChannelConfig(0, "F-000", "F"), ChannelConfig(1, "F-001", "F")]
    )
    e.set_coverage([0, 1], [0])
    for a, b in [(100, 220), (280, 410)]:
        e.record_block(
            WaveformBlock(a, 30000, np.arange(2, dtype=np.int32), np.ones((2, b - a), np.float32))
        )
    e.record_events([SpikeEvent(101, 1)])
    e.record_snippets(
        [
            SpikeSnippet(t, ch, np.ones(60, np.float32), uid)
            for t, ch, uid in [(100, 0, 1), (130, 0, 1), (160, 0, 0), (280, 1, 0), (405, 0, 0)]
        ]
    )
    s = e.snapshot()
    assert s["gaps"] == [(220, 280)]
    assert s["summary"]["effective_samples"] == 250
    assert s["summary"]["occupied_windows"] == 3 and s["summary"]["valid_windows"] == 8
    assert s["summary"]["occupancy_2ms"] == 3 / 8
    assert s["channels"][0].local_rate_hz == 480
    assert s["channels"][1].rhx_rate_hz == 120
    assert s["units"][0].metrics.n_spikes == 2
    e.new_epoch("online_gmm")
    export_session_bundle(tmp_path, e)
    assert {p.name for p in tmp_path.iterdir()} == {
        "manifest.json",
        "summary.csv",
        "channels.csv",
        "units.csv",
        "events.csv",
        "windows_2ms.csv",
        "gaps.csv",
    }
    assert len(json.loads((tmp_path / "manifest.json").read_text())["epochs"]) == 2

    def rows(name):
        with (tmp_path / (name + ".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    assert len(rows("events")) == 6
    assert sum(int(r["occupied_windows"]) for r in rows("windows_2ms")) == 3
    assert int(rows("summary")[0]["effective_samples"]) == 250
    assert int(rows("gaps")[0]["end_sample"]) == 280
    assert rows("units")[0]["grade_code"] == "INSUFFICIENT"


def test_voltage_and_rhythm_spectra() -> None:
    x = np.sin(2 * np.pi * 450 * np.arange(60000) / 30000)
    v = compute_voltage_psd(np.stack([x, x]), 30000)
    assert v["frequency_hz"][v["power"].argmax()] == 450
    assert v["harmonic_fraction"] > 0.99 and np.isfinite(v["db"]).all()
    r = compute_event_rhythm_psd(np.arange(0, 60000, 300), 30000)
    assert r["frequency_hz"][-1] == 500 and r["power"][100] > 100 * r["power"][50]


def test_partial_window_gap_and_channel_exposure() -> None:
    e = SessionStatisticsEngine(20000, [ChannelConfig(i, str(i), "A") for i in range(3)])
    for a, b, ch in [(0, 45, 0), (46, 100, 0), (100, 160, 1)]:
        e.record_block(
            WaveformBlock(a, 20000, np.array([ch], np.int32), np.zeros((1, b - a), np.float32))
        )
    x = e.snapshot()["channels"]
    assert [row.valid_windows for row in x] == [1, 1, 0]
    assert x[2].local_rate_hz is None and x[2].occupancy_2ms is None
    assert x[0].effective_samples == 99


def test_delayed_candidates_trend_and_session_totals() -> None:
    e = SessionStatisticsEngine(30000, [ChannelConfig(0, "F-000", "F")])
    for t in (0, 30000):
        e.record_block(
            WaveformBlock(t, 30000, np.array([0], np.int32), np.zeros((1, 30000), np.float32))
        )
    e.record_snippets([SpikeSnippet(t, 0, np.ones(60, np.float32)) for t in [100, 200, 31000]])
    assert [r["rate_hz"] for r in e.snapshot()["trend"]] == [2, 1]
    e.new_epoch("online_kmeans")
    e.record_block(
        WaveformBlock(60000, 30000, np.array([0], np.int32), np.zeros((1, 30000), np.float32))
    )
    assert e.session_summary()["effective_samples"] == 90000
    assert e.session_summary()["rate_hz"] == 1
    assert e.snapshot()["summary"]["local_candidates"] == 0
