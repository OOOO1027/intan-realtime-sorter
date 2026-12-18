"""A-04. Noise evidence belongs to each continuous channel, not a selection."""

import csv
from pathlib import Path

import numpy as np
import pytest

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore


def _record(state: UIStateStore, start: int, channels: list[int], length: int) -> None:
    x = np.zeros((len(channels), length), np.float32)
    if 0 in channels:
        row = x[channels.index(0)]
        amplitude = 6 if start == 0 else 2
        row[::2], row[1::2] = -amplitude, amplitude
        if start == 0:
            # 最早的负峰在追加 128 点后应离开两秒窗，窗内只剩一对正负峰。
            row[[50, 500, 651]] = [-100, -100, 100]
    state.record_trace_blocks([WaveformBlock(start, 30000, np.array(channels, np.int32), x)])
    if start == 0:
        state.record_snippets([SpikeSnippet(500, 0, x[channels.index(0), 480:540], 1)])


@pytest.mark.parametrize("before,after", [([0], [1, 0]), ([1, 0], [0]), ([0, 1], [1, 0])])
def test_other_channels_do_not_shorten_noise_window(before: list[int], after: list[int]) -> None:
    """Only samples older than two seconds may leave the surviving channel's trace."""
    state = UIStateStore(2)
    _record(state, 0, before, 60000)
    assert state.statistics_copy().epochs[0].units[0].pos_neg_symmetry_ratio == 0.5
    _record(state, 60000, after, 128)
    (epoch,) = state.statistics_copy().epochs
    (unit,) = epoch.units
    assert unit.pos_neg_symmetry_ratio == 1
    assert unit.noise_sigma_uv == pytest.approx(6 / 0.67448975)
    assert unit.n_spikes == 1 and unit.epoch_symmetry_ratio == 0.5
    assert unit.grade_code == "INSUFFICIENT"


def test_departed_channel_keeps_last_measurement_in_sealed_export(tmp_path: Path) -> None:
    """Another channel can run for over two seconds before sealing this segment."""
    state = UIStateStore(2)
    _record(state, 0, [0], 60000)
    _record(state, 60000, [0], 128)
    before = state.statistics_copy().epochs[0].units[0]
    assert before.grade_code == "INSUFFICIENT" and before.pos_neg_symmetry_ratio == 1
    _record(state, 60128, [1], 60000)
    _record(state, 120128, [1], 128)
    state.new_epoch("stop")
    report = state.statistics_copy()
    assert report.epochs[0].sealed
    path = export_session_bundle(tmp_path, report)
    with (path / "units.csv").open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert row["channel_index"] == "0" and row["grade_code"] == "INSUFFICIENT"
    assert float(row["pos_neg_symmetry_ratio"]) == 1
    assert float(row["noise_sigma_uv"]) == before.noise_sigma_uv
    assert report.epochs[0].units == (before,)


def test_reselected_channel_does_not_bridge_missing_voltage() -> None:
    """Re-entry starts a fresh trace even when the rest of the epoch has no gap."""
    state = UIStateStore(2)
    _record(state, 0, [0], 60000)
    _record(state, 60000, [1], 128)
    _record(state, 60128, [0, 1], 128)
    (epoch,) = state.statistics_copy().epochs
    assert dict(epoch.coverage)[0] == ((0, 60000), (60128, 60256))
    assert epoch.units[0].noise_sigma_uv == pytest.approx(2 / 0.67448975)
    assert epoch.units[0].pos_neg_symmetry_ratio is None
    assert epoch.units[0].grade_code == "INSUFFICIENT"
