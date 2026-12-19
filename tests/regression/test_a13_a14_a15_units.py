"""A-13/14/15 and B-09. Evidence for grading and for joint-channel decisions."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from test_a03_batch import _ManualSource
from test_a05_a17_clocks import _block, _peak

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_interval_denominator_is_pairs() -> None:
    """One of two adjacent pairs is less than two milliseconds."""
    st = UIStateStore(1)
    st.commit_batch([_block(0, 30000)], [_peak(i) for i in (0, 30, 120)], [], None, {})
    unit = st.statistics_copy().epochs[0].units[0]
    assert getattr(unit, "isi_violations", None) == 1
    assert unit.isi_pairs == 2 and unit.isi_violation_fraction == 0.5
    assert unit.isi_violation_ratio == pytest.approx(0.5 / (1 - math.exp(-0.006)))


def test_do_not_merge_neighbor_units_or_bridge_missing_voltage() -> None:
    """Interleaving and one missing sample must not create new pairs."""
    st = UIStateStore(1)
    blocks = [_block(0, 200), _block(201, 200)]
    peaks = [
        _peak(i + delta, uid) for i in (120, 180, 210, 270) for uid, delta in [(1, 0), (2, 10)]
    ]
    st.commit_batch(blocks, peaks, [], None, {})
    epoch = st.statistics_copy().epochs[0]
    assert len(epoch.units) == 2
    for row in epoch.units:
        assert getattr(row, "isi_pairs", None) == 2
        assert row.isi_violation_fraction == row.isi_violation_ratio == 0
    assert epoch.channels[0].isi_pairs == 4
    assert epoch.channels[0].isi_violation_fraction == 0


@pytest.mark.parametrize(
    "n,offset,amplitude,close,expected",
    [
        (20, 140, 125, False, "INSUFFICIENT"),
        (49, 9, 125, False, "INSUFFICIENT"),
        (50, -9, 125, False, "SUA"),
        (50, 45, 125, False, "SUA"),
        (50, 46, 125, False, "NOISE"),
        (50, -10, 125, False, "NOISE"),
        (50, 45, 55, False, "MUA"),
        (50, 45, 125, True, "MUA"),
    ],
)
def test_unit_rules(n: int, offset: int, amplitude: int, close: bool, expected: str) -> None:
    """Compare isolated positives with both closed edges of the rebound interval."""
    st = UIStateStore(1)
    data = _block(0, 30000)
    x = data.samples_uv[0]
    x[:] = np.random.default_rng(255).normal(0, 10, len(x))
    peaks = []
    for i in range(n):
        t = 100 + 500 * i - (465 if close and i % 2 else 0)
        x[t] = -amplitude
        if not close:
            x[t + offset] = 90
        wave = np.zeros(60, np.float32)
        wave[20] = -amplitude
        peaks.append(SpikeSnippet(t, 0, wave, 1))
    st.commit_batch([data], peaks, [], None, {})
    epoch = st.statistics_copy().epochs[0]
    unit = epoch.units[0]
    assert unit.grade_code == expected and unit.grade_reason
    assert epoch.grade_counts[expected] == 1
    assert unit.ptp_snr == pytest.approx(amplitude / (2 * unit.noise_sigma_uv))
    assert unit.local_rate_hz == n


@pytest.mark.parametrize("sorter", ["online_gmm", "online_kmeans", "online_bayes"])
def test_pure_noise_rejected_after_online_fit(sorter: str) -> None:
    """Force actual classification on held-out Gaussian noise, with a fixed −35 μV cut."""
    st = UIStateStore(1)
    worker = AcquisitionWorker(st, sorter, max_clusters=1)
    worker.set_auto_threshold(False)
    worker.set_global_threshold(-35)
    src = _ManualSource()
    rng = np.random.default_rng(2718)
    try:
        for i in range(12):
            block = _block(i * 60000, 60000)
            block.samples_uv[:] = rng.normal(0, 10, block.samples_uv.shape)
            worker._ingest([(0, block)], [], src, False)
            worker._finish_fits()
        epoch = st.statistics_copy().epochs[0]
        assert epoch.units and any(u.n_spikes >= 50 for u in epoch.units)
        assert hasattr(epoch, "grade_counts")
        assert epoch.grade_counts["SUA"] == 0
        assert {u.grade_code for u in epoch.units} <= {"NOISE", "PENDING", "INSUFFICIENT"}
    finally:
        worker._finish_fits()


def test_every_positive_group_has_one_destination(tmp_path: Path) -> None:
    """U0 counts as a detection but cannot occupy one of the six bins."""
    st = UIStateStore(1)
    st.commit_batch([_block(0, 30000)], [_peak(i * 90, i % 3) for i in range(180)], [], None, {})
    report = st.statistics_copy()
    epoch = report.epochs[0]
    assert getattr(epoch, "grade_counts", None) == {
        "SUA": 0,
        "MUA": 0,
        "NOISE": 0,
        "INSUFFICIENT": 0,
        "PENDING": 2,
        "BAD_CHANNEL": 0,
    }
    path = export_session_bundle(tmp_path, report)
    with (path / "summary.csv").open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert sum(int(row[f"groups_{key.lower()}"]) for key in epoch.grade_counts) == 2
    assert (row["local_candidates"], row["unassigned"], row["software_groups"]) == (
        "180",
        "60",
        "2",
    )


@pytest.mark.parametrize("name", ["online_gmm_multichannel", "spatial_pca_gmm"])
def test_joint_results_keep_independent_detections(name: str, tmp_path: Path) -> None:
    """Two simultaneous independent injections cannot silently disappear."""
    st = UIStateStore(4)
    worker = AcquisitionWorker(st, name, global_threshold_uv=-50)
    x = np.zeros((4, 128), np.float32)
    x[0, 50], x[3, 51] = -90, -130
    worker._ingest(
        [(0, WaveformBlock(0, 30000, np.arange(4, dtype=np.int32), x))], [], _ManualSource(), False
    )
    report = st.statistics_copy()
    (epoch,) = report.epochs
    assert [s.channel_index for s in epoch.events] == [3]
    assert getattr(epoch, "grouping", "") == "按编号相邻假定"
    assert [(s.channel_index, s.timestamp_sample) for s in epoch.single_events] == [
        (0, 50),
        (3, 51),
    ]
    path = export_session_bundle(tmp_path, report)
    assert "按编号相邻假定" in (path / "summary.csv").read_text()
    with (path / "single_events.csv").open(encoding="utf-8-sig") as f:
        assert [row["channel_index"] for row in csv.DictReader(f)] == ["0", "3"]


def test_joint_label_does_not_split_when_winner_moves() -> None:
    """One tetrode model owns this ID, even though the largest trough changes rows."""
    st = UIStateStore(4)
    st.set_sorter_info("online_gmm_multichannel", "joint", True)
    data = WaveformBlock(0, 30000, np.arange(4, dtype=np.int32), np.zeros((4, 6000), np.float32))
    peaks = [
        SpikeSnippet(i * 100, int(i % 3 == 0), np.array([-100 - 10 * (i % 3 == 0), 0], "f"), 1)
        for i in range(60)
    ]
    st.commit_batch([data], peaks, [], None, {})
    epoch = st.statistics_copy().epochs[0]
    assert len(epoch.units) == 1
    (u,) = epoch.units
    assert u.n_spikes == 60 and u.isi_pairs == 59 and u.ptp_uv == 100


def test_detail_has_no_cross_unit_or_cross_gap_pairs(qapp: object) -> None:
    """The visible histogram and label must use the same four within-unit intervals."""
    from intan_realtime_sorter.ui.channel_detail_dialog import ChannelDetailDialog

    st = UIStateStore(1)
    peaks = [
        _peak(i + delta, uid) for i in (120, 180, 210, 270) for uid, delta in [(1, 0), (2, 10)]
    ]
    st.commit_batch([_block(0, 200), _block(201, 200)], peaks, [], None, {})
    dlg = ChannelDetailDialog(0, st)
    try:
        assert "0.00%" in dlg.isi_stats_label.text()
        assert "2 ms" in dlg.isi_stats_label.text()
        assert sum(dlg.isi_bars.opts["height"]) == 4
    finally:
        dlg.close()


def test_constructor_threshold_matches_quality_before_connect() -> None:
    """A simulated batch bypassing hardware connection still uses one cutoff."""
    w = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-35)
    b = _block(0, 30000)
    b.samples_uv[0, 100] = -40
    w._ingest([(0, b)], [], _ManualSource(), False)
    e = w.state.statistics_copy().epochs[0]
    assert e.channels[0].local_candidates == 1
    assert e.channels[0].threshold_history == ((0, -35),)


def test_polarity_counts_crossings_not_local_ripples() -> None:
    """Two troughs without a return above the threshold are a single negative event."""
    st = UIStateStore(1)
    b = _block(0, 30000)
    b.samples_uv[0, 100:180] = -55
    b.samples_uv[0, [120, 160, 300]] = [-95, -80, 70]
    st.commit_batch([b], [_peak(120)], [], None, {})
    u = st.statistics_copy().epochs[0].units[0]
    assert u.epoch_symmetry_ratio == 1


def test_rebound_spanning_threshold_refresh_is_not_noise() -> None:
    """The negative peak and its rebound must each use the threshold at their own tick."""
    st = UIStateStore(1)
    a, b = _block(0, 30000), _block(30000, 30000)
    a.samples_uv[0, 29990] = -35
    b.samples_uv[0, [10, 5000]] = [70, -80]
    st.set_channel_threshold(0, -20)
    st.commit_batch([a], [_peak(29990)], [], None, {})
    st.set_channel_threshold(0, -50)
    st.commit_batch([b], [_peak(35000)], [], None, {})
    u = st.statistics_copy().epochs[0].units[0]
    assert u.epoch_symmetry_ratio == 0
