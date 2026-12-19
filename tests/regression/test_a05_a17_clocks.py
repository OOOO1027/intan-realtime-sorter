"""A-05, A-17. Sample exposure and event delivery have independent clocks."""

import csv
from pathlib import Path

import numpy as np
import pytest
from test_rhx_client import _make_client, _running_client

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore


def _block(start: int, n: int, fs: int = 30000) -> WaveformBlock:
    return WaveformBlock(start, fs, np.array([0], np.int32), np.zeros((1, n), np.float32))


def _peak(t: int, uid: int = 1) -> SpikeSnippet:
    return SpikeSnippet(t, 0, np.zeros(60, np.float32), uid)


def _gap() -> UIStateStore:
    st = UIStateStore(1)
    events = [(0, SpikeEvent(i, 0)) for i in range(0, 90000, 3000)]
    st.commit_batch(
        [_block(0, 30000), _block(60000, 30000)],
        [_peak(i) for i in (20, 40, 60, 60100)],
        events,
        None,
        {},
    )
    return st


def test_voltage_gap_does_not_raise_rhx_rate(tmp_path: Path) -> None:
    """All thirty events are in scope, including ten without voltage."""
    st = _gap()
    path = export_session_bundle(tmp_path, st.statistics_copy())
    with (path / "channels.csv").open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert row["rhx_events"] == "30" and row["effective_samples"] == "60000"
    assert row.get("rhx_samples") == "90000"
    assert float(row["rhx_rate_hz"]) == 10 and float(row["local_rate_hz"]) == 2
    assert (int(row["occupied_windows"]), int(row["valid_windows"])) == (3, 1000)
    assert "arrival" not in str(row)


@pytest.mark.parametrize(
    "loss",
    [
        "spike_dropped_events",
        "spike_raw_dropped_bytes",
        "spike_resync_bytes",
        "spike_stream_failed",
    ],
)
def test_missing_event_coverage_is_unknown(loss: str) -> None:
    """No precise event duration follows from a loss counter alone."""
    st = _gap()
    st.commit_batch([], [], [], None, {loss: 1})
    epoch = st.statistics_copy().epochs[0]
    assert hasattr(epoch, "channels")
    row = epoch.channels[0]
    assert row.rhx_rate_hz is None and row.rhx_samples is None
    assert row.local_rate_hz == 2 and row.rhx_events == 30


def test_enabled_silent_rhx_channel_has_exposure() -> None:
    """A connected silent 5002 channel differs from a disabled output."""
    with _running_client(channels_per_port=(3,), pre_enable=((0, "high"), (1, "spike"))) as (s, _):
        client = _make_client(s)
        try:
            client.connect()
            client.start_acquisition()
            stats = client.rx_stats()
            assert stats.get("spike_channels") == (1,)
            assert not stats["spike_stream_failed"]
        finally:
            client.disconnect()
    st = UIStateStore(3)
    st.commit_batch([_block(0, 30000)], [], [], None, stats)
    a, b, c = st.statistics_copy().epochs[0].channels
    assert a.rhx_rate_hz is c.rhx_rate_hz is None
    assert b.rhx_rate_hz == 0 and b.rhx_samples == 30000 and b.local_rate_hz is None


def test_arrivals_age_out_experimental_rate_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast playback then pause never changes sample-based measurements."""
    monkeypatch.setattr("intan_realtime_sorter.ui.state.time.monotonic", lambda: 20.0)
    st = _gap()
    assert st.get_firing_rates()[0] == 10
    assert st.get_arrival_rates(now_s=20)[0] == 15
    assert st.get_arrival_rates(now_s=23)[0] == 0
    assert st.get_firing_rates()[0] == 10
    assert st.get_channel_detail_snapshot(0).firing_rate_hz == 10


@pytest.mark.parametrize("fs,width", [(20000, 40), (30000, 60)])
def test_only_complete_valid_windows(fs: int, width: int) -> None:
    """A single excluded sample invalidates a whole window for channel and unit."""
    st = UIStateStore(1, fs)
    a = 73
    blocks = [_block(a, 2 * width + 5, fs), _block(a + 2 * width + 6, 3 * width - 5, fs)]
    peaks = [
        _peak(a + t) for t in (width - 1, width, width + 1, 2 * width + 4, 3 * width + 3, 5 * width)
    ]
    st.commit_batch(blocks, peaks, [], None, {})
    epoch = st.statistics_copy().epochs[0]
    assert hasattr(epoch.units[0], "occupied_windows")
    for row in (epoch.units[0], epoch.channels[0]):
        assert (row.occupied_windows, row.valid_windows) == (3, 4)
        assert row.occupancy_2ms == 0.75


def test_nonintegral_width_does_not_drift() -> None:
    """At 22050 Hz the 500th window starts at 22050, not 22000."""
    st = UIStateStore(1, 22050)
    st.commit_batch([_block(100, 22095, 22050)], [_peak(22149), _peak(22150)], [], None, {})
    row = st.statistics_copy().epochs[0].units[0]
    assert getattr(row, "occupied_windows", None) == 2
    assert row.valid_windows == 501


def test_event_arrival_does_not_wait_for_voltage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A delayed voltage confirmation cannot make a three-second-old arrival live again."""
    st = UIStateStore(1)
    monkeypatch.setattr("intan_realtime_sorter.ui.state.time.monotonic", lambda: 20.0)
    st.commit_batch([], [], [(0, SpikeEvent(45000, 0))], None, {})
    assert st.get_arrival_rates()[0] == 0.5 and st.get_firing_rates()[0] == 0
    monkeypatch.setattr("intan_realtime_sorter.ui.state.time.monotonic", lambda: 23.0)
    st.commit_batch([_block(0, 60000)], [], [], None, {})
    assert st.get_arrival_rates()[0] == 0 and st.get_firing_rates()[0] == 0.5


def test_silent_output_listed_in_export(tmp_path: Path) -> None:
    """A silent 5002 output is observed even if 5001 covers another channel."""
    import json

    from intan_realtime_sorter.core.export import describe_export

    st = UIStateStore(2)
    st.commit_batch([_block(0, 30000)], [], [], None, {"spike_channels": (1,)})
    report = st.statistics_copy()
    path = export_session_bundle(tmp_path, report)
    e = json.loads((path / "manifest.json").read_text())["epochs"][0]
    assert e["event_channels"] == ["A-001"]
    assert e["channels"] == ["A-000", "A-001"]
    assert "仅事件通道 A-001" in describe_export(report)


@pytest.mark.parametrize("algorithm", ["online_gmm", "online_gmm_multichannel"])
def test_file_fit_uses_peak_count_not_poll_timing(tmp_path: Path, algorithm: str) -> None:
    """The sixteenth peak trains the model even when the next arrives in the same call."""
    from test_b07_replay import _recording
    from test_rhx_client import _wait_until

    from devtools.replay_source import RHDReplaySource
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    folder = _recording(tmp_path)
    x = np.random.default_rng(100).normal(0, 8, 20 * 128).astype("<i2")
    times = np.arange(20) * 128 + 50
    times[15] += 60  # 峰后窗越过包尾，第 16 和 17 个峰可能在同一包完成检测。
    x[times] -= 510
    x.tofile(folder / "amplifier.dat")
    np.arange(x.size, dtype="<i4").tofile(folder / "time.dat")
    for speed in (0, 1):
        worker = AcquisitionWorker(
            UIStateStore(1), algorithm, max_clusters=1, global_threshold_uv=-50
        )
        try:
            worker.connect(RHDReplaySource(folder, speed=speed, bandpass=False))
            worker.start_acquisition()
            assert _wait_until(lambda: not worker.is_running, timeout=3)
            (e,) = worker.state.statistics_copy().epochs
            assert [row.timestamp_sample for row in e.events] == times.tolist()
            assert [row.unit_or_spike_id for row in e.events] == [0] * 16 + [1] * 4
            if algorithm.endswith("multichannel"):
                assert [row.unit_or_spike_id for row in e.single_events] == [0] * 16 + [1] * 4
        finally:
            worker.disconnect()
