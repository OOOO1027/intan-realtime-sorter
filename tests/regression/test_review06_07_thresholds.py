"""Review 6–7. Keep the detector, channel state and quality history in sync."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_a03_batch import _ManualSource
from test_a05_a17_clocks import _block

from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _manual_worker() -> AcquisitionWorker:
    state = UIStateStore(4)
    state.set_active_channels([0])
    w = AcquisitionWorker(state, "online_gmm_multichannel")
    w.set_global_threshold(-70)
    return w


def test_global_threshold_for_unseen_channel() -> None:
    """An incoming channel can precede the next source layout notification."""
    w = _manual_worker()
    x = np.zeros((1, 256), dtype=np.float32)
    x[0, [50, 150]] = [-60, -80]
    block = WaveformBlock(0, 30000, np.array([2], np.int32), x)
    for model in w._models():
        assert [s.timestamp for s in model.process_block(block)] == [150]


def test_read_only_new_high_channel() -> None:
    """A source-only layout change must install the user's threshold locally."""
    w = _manual_worker()
    source = SimpleNamespace(active_waveform_channels=[0, 3])
    w._sync_source_channels(source)
    assert w.active_channels == [0, 3]
    assert w.state.get_channel_threshold(3) == -70
    for model in w._models():
        assert model._thresholds_uv[3] == -70
    block = WaveformBlock(0, 30000, np.array([3], np.int32), np.zeros((1, 128), np.float32))
    w._ingest([(0, block)], [], _ManualSource(), False)
    assert w.state.statistics_copy().epochs[-1].channels[3].threshold_history == ((0, -70),)


def test_skip_after_threshold_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure after a valid MAD update must not split the next batch's threshold."""
    w = AcquisitionWorker(UIStateStore(1), "online_gmm_multichannel")
    process = w._sorter.process_block

    def fail_second(block: WaveformBlock) -> list[SpikeSnippet]:
        if block.timestamp_start == 30000:
            raise ValueError("second block")
        return process(block)

    monkeypatch.setattr(w._sorter, "process_block", fail_second)
    first = _block(0, 30000)
    first.samples_uv[0, ::2], first.samples_uv[0, 1::2] = -4, 4
    source = _ManualSource()
    w._ingest([(0, first), (0, _block(30000, 128))], [], source, False)
    epoch = w.state.statistics_copy().epochs[-1]
    assert epoch.skips and not epoch.effective_samples
    learned = w.auto_threshold_values[0]
    assert learned == pytest.approx(-4.5 * 4 / 0.6745)
    for model in w._models():
        assert model._thresholds_uv[0] == learned
    assert w.state.get_channel_threshold(0) == learned
    following = _block(30128, 128)
    following.samples_uv[0, 55] = -40
    w._ingest([(0, following)], [], source, False)
    epoch = w.state.statistics_copy().epochs[-1]
    assert epoch.channels[0].threshold_history == ((30128, learned),)
    assert not epoch.events and epoch.effective_samples == 0
    assert [(r.timestamp_sample, r.reason) for r in epoch.discards] == [
        (30183, "明确放弃（预热）")
    ]
