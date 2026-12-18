"""B-09. The current software group count must agree with the six grade bins."""

import csv
from pathlib import Path

import numpy as np

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore


def test_all_six_grades_and_unassigned_in_one_cut(tmp_path: Path) -> None:
    """Check live status, sealed result and exported table against the same 300 peaks."""
    state = UIStateStore(6)
    state.set_sorter_info("online_gmm", "online", False)
    z = {i: (200000, -35) for i in range(6)}
    z[5] = (2e6, -70)
    state.set_signal_metadata(z, False)
    x = np.random.default_rng(917).normal(0, 10, (6, 30000)).astype("f")
    x[4] = 0
    snippets = []
    for ch in range(6):
        for i in range(49 if ch == 3 else 50):
            t = 100 + i * 500
            if ch != 4:
                x[ch, t] = -55 if ch == 1 else -125
            if ch == 2:
                x[ch, t + 100] = 90
            snippets.append(SpikeSnippet(t, ch, x[ch, t - 20 : t + 40], 1))
    snippets.append(SpikeSnippet(29000, 0, x[0, 28980:29040], 0))
    block = WaveformBlock(0, 30000, np.arange(6, dtype=np.int32), x)
    state.commit_batch([block], snippets, [], None, {})
    assert state.get_status_snapshot().total_unit_count == 6
    state.new_epoch("stop")
    assert state.get_status_snapshot().total_unit_count == 6
    cut = state.statistics_copy()
    (epoch,) = cut.epochs
    assert [u.grade_code for u in epoch.units] == [
        "SUA",
        "MUA",
        "NOISE",
        "INSUFFICIENT",
        "PENDING",
        "BAD_CHANNEL",
    ]
    fields = [f"groups_{key.lower()}" for key in epoch.grade_counts]
    with (export_session_bundle(tmp_path, cut) / "summary.csv").open(encoding="utf-8-sig") as f:
        (saved,) = csv.DictReader(f)
    for row in (epoch.summary(), saved):
        assert int(row["local_candidates"]) == 300 and int(row["unassigned"]) == 1
        assert int(row["good_candidates"]) == 250
        assert [int(row[name]) for name in fields] == [1] * 6
        assert sum(int(row[name]) for name in fields) == int(row["software_groups"]) == 6
    state.clear_data()
    assert state.get_status_snapshot().total_unit_count == 0


def test_joint_status_counts_each_model_label_once() -> None:
    """A group with alternating winner channels is one group in the live display too."""
    state = UIStateStore(8)
    state.set_sorter_info("online_gmm_multichannel", "joint", True)
    block = WaveformBlock(0, 30000, np.arange(8, dtype=np.int32), np.zeros((8, 1000), "f"))
    spikes = [SpikeSnippet(100 + 100 * c, c, np.zeros(60, "f"), 1) for c in (0, 1, 2, 3, 4, 7)]
    state.commit_batch([block], spikes, [], None, {})
    assert state.get_status_snapshot().total_unit_count == 2
    state.set_active_channels([0, 1])
    assert state.get_status_snapshot().total_unit_count == 1
    state.new_epoch("stop")
    assert state.get_status_snapshot().total_unit_count == 1
    assert len(state.statistics_copy().epochs[0].units) == 2


def test_online_model_ready_is_not_a_calibrated_template() -> None:
    """A learned online group has no calibration templates or calibration percentage."""
    from devtools.demo_source import SyntheticDemoSource
    from intan_realtime_sorter.ui.worker import AcquisitionWorker

    state = UIStateStore(1)
    worker = AcquisitionWorker(state, "online_gmm", global_threshold_uv=-50, max_clusters=1)
    src = SyntheticDemoSource(1, "pure_noise")
    try:
        worker.connect(src)
        x = np.random.default_rng(407).normal(0, 5, (1, 12000)).astype("f")
        x[0, 100::200] -= 120
        for i in (0, 12000):
            block = WaveformBlock(i, 30000, np.array([0], dtype=np.int32), x)
            worker._ingest([(0, block)], [], src, False)
            worker._finish_fits()
        worker._finish_acquisition(src, ended=True)
        status = state.get_status_snapshot()
        assert status.total_unit_count == 1
        assert not status.is_calibrated and "无需校准" in status.calib_message
        assert status.calib_progress == 0 and status.calibrated_template_count == 0
    finally:
        worker.disconnect()
