"""Reviews 2–4. Keep polarity evidence, voltage masks and event coverage separate."""

import numpy as np
import pytest
from test_a03_batch import _ManualSource
from test_a05_a17_clocks import _block, _peak

from intan_realtime_sorter.core.statistics import _Trace
from intan_realtime_sorter.core.types import SpikeEvent, SpikeSnippet, WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import OnlinePreprocessor
from intan_realtime_sorter.sorting.quality import polarity_counts
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker

FS = 30000


@pytest.mark.parametrize("size", [128, 16])
def test_rebound_across_counting_boundary(size: int) -> None:
    """A positive rebound after either whole second belongs to the previous dip."""
    data = np.tile(np.array([-3, 3], np.float32), 2 * FS)
    for boundary in (FS, 2 * FS):
        if size == 128:
            data[boundary - 50 : boundary - 30] = -60
        data[boundary - 30] = -100
        data[boundary + 5] = 70
    pre = OnlinePreprocessor(FS, {0: "normal"})
    trace = _Trace()
    rows = []
    for start in range(0, len(data), size):
        block = WaveformBlock(start, FS, np.array([0], np.int32), data[None, start : start + size])
        for part in pre.process(block):
            row = part.block.samples_uv[0]
            rows.append(row)
            trace.append(part.block.timestamp_start, row, -50, FS)
    x = np.concatenate(rows)
    assert polarity_counts(x, FS, np.full_like(x, -50)) == (0, 2)
    pos, neg = trace._counts(FS, len(x))
    assert (trace.pos + pos, trace.neg + neg) == (0, 2)
    assert trace.measure(FS)[2] == 0


def test_negative_peak_after_counting_boundary() -> None:
    """A crossing before the cut can reach its minimum after the cut."""
    trace = _Trace()
    data = np.zeros(3 * FS, np.float32)
    data[FS - 30 : FS + 1] = -60
    data[FS + 1] = -100
    for start in range(0, len(data), 16):
        trace.append(start, data[start : start + 16], -50, FS)
    assert trace.measure(FS)[2] == 0
    assert (trace.pos, trace.neg) == (0, 1)


@pytest.mark.parametrize("peaks", [1, 0])
@pytest.mark.parametrize("sealed", [False, True])
def test_clipped_tail_keeps_valid_voltage_rate(peaks: int, sealed: bool) -> None:
    """Clipping removes the final packet and the overlapping 10 ms guard."""
    state = UIStateStore(1)
    state.set_signal_metadata({0: (200000, -35)}, False)
    worker = AcquisitionWorker(state, "threshold_only", global_threshold_uv=-50)
    first, last = _block(0, 29952), _block(29952, 128)
    rng = np.random.default_rng(604)
    for block in (first, last):
        block.samples_uv[:] = rng.normal(0, 5, block.samples_uv.shape)
    if peaks:
        first.samples_uv[0, 100] = -120
    last.samples_uv[0, 80:82] = -6390
    worker._ingest([(0, first), (0, last)], [], _ManualSource(), False)
    if sealed:
        state.new_epoch("end")
    row = state.statistics_copy().epochs[0].channels[0]
    assert row.saturated_samples == 2 and row.waveform_abnormal
    assert row.good and not row.persistent_waveform_fault
    assert row.effective_samples == 29732 and row.local_candidates == peaks
    assert row.local_rate_hz == pytest.approx(peaks * FS / 29732)
    assert row.status == ("观察中" if peaks else "无事件")
    assert state.get_firing_rates()[0] == pytest.approx(peaks * FS / 29732)
    assert 0 not in state.excluded_channels()


def test_clipped_voltage_keeps_independent_events() -> None:
    """An entirely clipped voltage block cannot invalidate independent source events."""
    state = UIStateStore(1)
    classes = state.set_signal_metadata({0: (200000, -35)}, False)
    block = _block(0, 300)
    block.samples_uv[0, :4] = 6390
    parts = OnlinePreprocessor(FS, classes).process(block)
    state.commit_batch([parts[0].block], [], [(0, SpikeEvent(50, 0))], None, {}, processed=parts)
    for stage in ("live", "end"):
        if stage == "end":
            state.new_epoch(stage)
        row = state.statistics_copy().epochs[0].channels[0]
        assert row.effective_samples == 0 and row.saturated_samples == 4
        assert row.rhx_rate_hz == state.get_firing_rates()[0] == 100
        assert 0 not in state.excluded_channels()


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("clipped", [False, True])
def test_persistent_fault_stays_out_of_rankings(mask: bool, clipped: bool) -> None:
    """Earlier valid samples must not override a sustained flat signal mask."""
    state = UIStateStore(1)
    classes = state.set_signal_metadata({0: (200000, -35)}, False)
    pre = OnlinePreprocessor(FS, classes, mask_bad_channels=mask)
    block = _block(0, FS + 128)
    if clipped:
        block.samples_uv[0, -2:] = 6390
    parts = pre.process(block)
    state.commit_batch([p.block for p in parts], [_peak(20)], [], None, {}, processed=parts)
    for stage in ("live", "stop"):
        if stage == "stop":
            state.new_epoch(stage)
        row = state.statistics_copy().epochs[0].channels[0]
        assert row.effective_samples >= FS and row.persistent_waveform_fault
        assert row.status == ("已屏蔽" if mask else "观察中")
        assert state.get_firing_rates()[0] == (0 if mask else row.local_rate_hz)
        assert 0 in state.excluded_channels()


@pytest.mark.parametrize("sealed", [False, True])
def test_stopped_voltage_keeps_covered_rhx_channels(sealed: bool) -> None:
    """Keep even silent enabled outputs, excluding changed, absent and bad rows."""
    state = UIStateStore(1024)
    state.set_signal_metadata({0: (200000, -35), 4: (2e6, -70), 5: (100, -3)}, False)
    for start, ch in ((0, 0), (FS, 16)):
        ids = np.arange(ch, ch + 16, dtype=np.int32)
        state.set_active_channels(ids.tolist())
        block = WaveformBlock(start, FS, ids, np.zeros((16, FS), np.float32))
        events = [
            (0, SpikeEvent(t, i))
            for t in range(start, start + FS, 3000)
            for i in (0, 32)
        ]
        peaks = [] if ch else [SpikeSnippet(50, i, np.zeros(60, np.float32), 1) for i in range(4)]
        outputs = set(range(1024)) - ({2, 3} if ch else {3})
        state.commit_batch([block], peaks, events, None, {"spike_channels": outputs})
    if sealed:
        state.new_epoch("stop")
    rows = state.statistics_copy().epochs[0].channels
    assert rows[0].status == "已停止计算" and rows[0].stopped_sample == FS
    assert rows[0].local_rate_hz == 1 and rows[0].rhx_events == 20
    assert rows[0].rhx_rate_hz == rows[32].rhx_rate_hz == 10
    assert rows[1].rhx_rate_hz == 0 and rows[2].rhx_rate_hz is rows[3].rhx_rate_hz is None
    rates = state.get_firing_rates()
    assert rates[[0, 1, 2, 3, 32]].tolist() == [10, 0, 0, 0, 10]
    assert state.excluded_channels() == {2, 3, 4, 5}
