"""Mixture and spatial classification regressions."""

from types import SimpleNamespace

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.sorting.online_models import (
    OnlineGMMSpatialSorter,
    _FitQueue,
    _RollingModel,
)


@pytest.mark.parametrize("method", ["gmm", "bayes"])
def test_merged_confidence_and_reversed_pulse(method: str) -> None:
    """Equal probability between two nearby subcomponents supports the same unit."""
    m = _RollingModel(method)
    m._model = object()
    m._pca_mean = np.array([-100.0], np.float32)
    m._pca_components = np.eye(1)
    m._means = np.array([[-1], [1]])
    m._variances = np.ones((2, 1))
    m._log_bias = np.zeros(2)
    m._max_norm = 200
    m._unit_centers = {1: np.array([-100.0]), 2: np.array([-100.0])}
    m._comp_uid = {0: 1, 1: 2}
    assert m.predict(np.array([-100]))[0] == 0
    m._comp_uid[1] = 1
    assert m.predict(np.array([-100]))[0] == 1
    assert m.predict(np.array([100]))[0] == 0


def test_spatial_fit_banks() -> None:
    """Cover four banks for automatic negative group indices."""
    queue = _FitQueue()
    for gid in range(-256, 0):
        queue.offer(gid, SimpleNamespace(pending=True, ready=False))
    assert [len(q) for q in queue.queues[0]] == [64] * 4


def test_spatial_main_channel_and_waveform_snr() -> None:
    """A neighboring winner reports on the template channel, without spatial SNR bias."""
    sorter = OnlineGMMSpatialSorter(max_units=1)
    sorter.configure(30000)
    sorter._group_channels[-1] = [0, 1, 2, 3]
    x = np.random.default_rng(7).normal(size=(32, 60)).astype("f")
    x[:, 20] -= 100
    features = np.column_stack([x, np.tile([-20, -260, -15, -10], (32, 1))]).astype("f")
    block = WaveformBlock(0, 30000, np.arange(4, dtype=np.int32), np.zeros((4, 128), "f"))
    winner = SpikeSnippet(60, 0, x[0])
    sorter._extract_group_events = lambda *_: {-1: ([winner], features[:1])}
    sorter.process_block(block)
    m = sorter._group_models[-1]
    for row in features[1:]:
        m.add(row)
    assert m.fit()
    tpl, = sorter.get_templates()
    hit, = sorter.process_block(block)
    assert hit.unit_id == tpl.unit_id and hit.channel_index == tpl.channel_index == 1
    noise = np.median(abs(x - x.mean(0))) / 0.6745
    assert tpl.extra["snr"] == pytest.approx(np.ptp(x.mean(0)) / (2 * noise))


@pytest.mark.parametrize("method", ["gmm", "bayes"])
def test_opposite_pulse_outside_pca_axes(method: str) -> None:
    """PCA can discard a constant peak, so validate polarity in waveform space too."""
    x = np.zeros((64, 60), "f")
    x[:, :3] = np.random.default_rng(9).normal(size=(64, 3))
    x[:, 20] = -100
    model = _RollingModel(method, 1)
    for v in x:
        model.add(v)
    assert model.fit()
    mean = x.mean(0)
    assert model.predict(mean)[0] == 1
    assert model.predict(-mean)[0] == 0
