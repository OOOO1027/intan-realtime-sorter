"""Preserve candidate accounting and temporal ownership across real segment cuts."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pytest
from test_a03_batch import _block, _ManualSource
from test_rhx_client import _wait_until

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting import create_sorter
from intan_realtime_sorter.sorting.online_sorter import set_lookahead
from intan_realtime_sorter.sorting.quality import Exposure, PeakCounts
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_n1_late_voltage_at_a_cut(tmp_path: Path) -> None:
    """Compare identical packets, with and without an algorithm change in an 80 ms gap."""
    for switch in (False, True):
        source = _ManualSource()
        worker = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
        worker.connect(source)
        a, b = _block(0), _block(128)
        a.samples_uv[0, 105] = -100
        source.blocks = [a]
        try:
            worker.start_acquisition()
            assert _wait_until(lambda: worker.state.get_channel_trace_snapshot(0).samples_uv.size)
            if switch:
                worker.switch_sorter("online_kmeans")
            time.sleep(0.08)
            source.blocks = [b]
            assert _wait_until(
                lambda: worker.state.get_channel_trace_snapshot(0).samples_uv.size == 256
            )
            worker.stop_acquisition()
            report = worker.state.statistics_copy()
            peaks = [row.timestamp_sample for e in report.epochs for row in e.events]
            folder = export_session_bundle(tmp_path / str(switch), report)
            total = json.loads((folder / "manifest.json").read_text())["session"]
            print("N1 switch", switch, peaks, "discarded", total["discarded_peaks"])
            assert total["effective_samples"] == 256 and total["skipped_samples"] == 0
            assert total["input_peaks"] == len(peaks) + total["discarded_peaks"] == 3
            if switch:
                assert peaks == [50, 178] and report.epochs[0].discarded_peaks == 1
                assert "105" in (folder / "skips.csv").read_text()
            else:
                assert peaks == [50, 105, 178]
        finally:
            worker.disconnect()


def _boundary() -> tuple[WaveformBlock, WaveformBlock]:
    a, b = _block(0), _block(128)
    a.samples_uv[0, 125:] = -60
    b.samples_uv[0, :6] = -70
    b.samples_uv[0, 5] = -100
    return a, b


def test_n2_builtin_preview_and_switch() -> None:
    """A trough five samples inside the next voltage block belongs there."""
    worker = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
    source = _ManualSource()
    worker.connect(source)
    a, b = _boundary()
    try:
        worker._ingest([(0, a)], [], source, False, b)
        worker.switch_sorter("online_kmeans")
        worker._ingest([(0, b)], [], source, False)
        first, second = worker.state.statistics_copy().epochs
        times = [[r.timestamp_sample for r in e.events] for e in (first, second)]
        print("N2 built-in", times)
        assert times == [[50], [133, 178]]
    finally:
        worker.disconnect()


@pytest.mark.parametrize("outcome", ["switch", "skip", "accept"])
def test_n2_settle_a_reported_preview_peak(tmp_path: Path, outcome: str) -> None:
    """Deliver a full-window detection with only the first 128 points confirmed."""
    worker = AcquisitionWorker(UIStateStore(1), "threshold_only")
    source = _ManualSource()
    worker.connect(source)
    a, b = _boundary()
    joined = WaveformBlock(0, 30000, a.channel_indices, np.hstack([a.samples_uv, b.samples_uv]))
    try:
        early = [s for s in worker._sorter.process_block(joined) if s.timestamp < 140]
        assert [s.timestamp for s in early] == [50, 133]
        worker.state.commit_batch([a], early, [], None, {})
        if outcome != "switch":
            worker.state.commit_batch([b], [], [], None, {}, "跳过" if outcome == "skip" else "")
        worker.switch_sorter("online_kmeans")
        report = worker.state.statistics_copy()
        export_session_bundle(tmp_path, report)
        with (tmp_path / "channels.csv").open(encoding="utf-8-sig") as file:
            row = next(csv.DictReader(file))
        e = report.epochs[0]
        rate_count = float(row["local_rate_hz"]) * int(row["effective_samples"]) / 30000
        print("N2 commit", outcome, row["local_candidates"], rate_count, e.discarded_peaks)
        assert rate_count == pytest.approx(int(row["local_candidates"]))
        assert e.input_peaks == 2 and e.discarded_peaks == int(outcome != "accept")
        assert [r.timestamp_sample for r in e.events] == (
            [50, 133] if outcome == "accept" else [50]
        )
    finally:
        worker.disconnect()


@pytest.mark.parametrize("sorter", ["spatial_pca_gmm", "online_gmm_multichannel"])
def test_n3_joint_cross_batch_winners(sorter: str) -> None:
    """One firing at 126 and 129 should not create a second event or an ISI violation."""
    model = create_sorter(sorter)
    model.configure(30000, -50)
    ids = np.arange(4, dtype=np.int32)
    a, b = [WaveformBlock(t, 30000, ids, np.zeros((4, 128), np.float32)) for t in (0, 128)]
    a.samples_uv[0, 126] = -120
    b.samples_uv[1, 1] = -100
    b.samples_uv[2, 72] = -100
    set_lookahead(model, b)
    peaks = [s.timestamp for packet in (a, b) for s in model.process_block(packet)]
    exposure = Exposure(0, 30000)
    exposure.extend(0, 256)
    counts = PeakCounts(exposure)
    for sample in peaks:
        counts.add(sample)
    print("N3", sorter, peaks, counts.tally())
    assert peaks == [126, 200] and counts.tally().violations == 0
    model.reset()
    set_lookahead(model, b)
    assert [s.timestamp for s in model.process_block(a)] == [126]


def test_n3_negative_interval_is_not_a_violation() -> None:
    """Reject reversed times before modifying any interval counters."""
    exposure = Exposure(0, 30000)
    exposure.extend(0, 256)
    counts = PeakCounts(exposure)
    counts.add(133)
    with pytest.raises(ValueError):
        counts.add(130)
    assert counts.tally().pairs == counts.tally().violations == 0
