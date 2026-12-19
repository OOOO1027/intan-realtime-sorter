"""Lag is measured on receipt of sample clocks, never on delayed layout release."""

import json
from pathlib import Path

import numpy as np
import pytest

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.io import rhx_client
from intan_realtime_sorter.ui.state import UIStateStore


def test_lag_growth_and_stall_are_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure from a nonzero timestamp and reset after silence and clock changes."""
    now = 100.0
    monkeypatch.setattr(rhx_client.time, "monotonic", lambda: now)
    c = rhx_client.RHXClient()
    c._running = c._connected = True
    c._sample_rate_hz = 30000
    for i in range(11):
        c._last_waveform_rx = c._last_waveform_release = c._sample_time = now
        c._next_sample = 600000 + i * 15000
        stats = c.rx_stats()
        assert not stats.get("lag_warning")
        now += 0.5
    for i in range(1, 7):
        c._last_waveform_rx = c._last_waveform_release = c._sample_time = now
        c._next_sample = 750000 + i * 9000
        stats = c.rx_stats()
        assert stats["connection_state"] == "正常"
        now += 0.5
    assert stats.get("lag_s") == pytest.approx(1.2)
    assert "1.2" in stats["lag_warning"] and "HIGH" in stats["lag_warning"]
    now += 2.1
    stats = c.rx_stats()
    assert stats["stream_error"] and not stats["lag_warning"]
    c._last_waveform_rx = c._last_waveform_release = c._sample_time = now
    c._next_sample += 128
    assert c.rx_stats()["lag_s"] == 0
    now += 0.5
    c._advance_clock()
    c._last_waveform_rx = c._last_waveform_release = c._sample_time = now
    c._next_sample = 128
    assert c.rx_stats()["lag_s"] == 0


def test_export_remembers_peak_and_warning_after_recovery(tmp_path: Path) -> None:
    """Stopping or catching up cannot erase the earlier alert from a sealed segment."""
    state = UIStateStore(1)
    for i, lag in enumerate([0.0, 1.2, 0.0]):
        b = WaveformBlock(i * 128, 30000, np.array([0], "i"), np.zeros((1, 128), "f"))
        stats = {"lag_s": lag, "lag_warning": "减少 HIGH" if lag else ""}
        state.commit_batch([b], [], [], None, stats)
    state.new_epoch("stop")
    out = export_session_bundle(tmp_path, state.statistics_copy())
    e = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["epochs"][0]
    assert e.get("rhx_lag") == {"last_s": 0.0, "max_s": 1.2, "warning": "减少 HIGH"}
    assert "减少 HIGH" in (out / "summary.csv").read_text(encoding="utf-8")
