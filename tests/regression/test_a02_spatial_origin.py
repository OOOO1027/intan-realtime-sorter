"""A-02. A template's main channel need not win the current event."""

import numpy as np
import pytest
from test_rhx_client import _wait_until

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting import create_sorter


@pytest.mark.parametrize(
    "name",
    [
        "spatial_pca_gmm",
        "pca_kmeans_multichannel",
        "pca_bayes_multichannel",
        "online_gmm_multichannel",
        "online_kmeans_multichannel",
        "online_bayes_multichannel",
    ],
)
def test_spatial_waveforms_are_from_reported_channel(name: str) -> None:
    """Compare every point to its original electrode, including rejected spikes."""
    rng = np.random.default_rng(349)
    t = np.arange(60) - 20
    wave = np.exp(-0.5 * (t / 3) ** 2) - 0.35 * np.exp(-0.5 * ((t - 10) / 4) ** 2)
    blocks = []
    for i in range(640):
        x = rng.normal(0, 4, (4, 256)).astype(np.float32)
        a, b = (120, 112) if i % 3 else (112, 120)
        x[0, 40:100] -= a * wave
        x[1, 40:100] -= b * wave
        blocks.append(WaveformBlock(i * 256, 30000, np.arange(4, dtype=np.int32), x))

    model = create_sorter(name, max_units=1)
    model.configure(30000, -50)
    online = name.startswith("online")
    if online:
        for block in blocks[:320]:
            model.process_block(block)
        assert _wait_until(lambda: model.is_calibrated, timeout=5)
    else:
        templates = model.calibrate(blocks[:320])
        assert [t.channel_index for t in templates] == [0]

    matches = []
    wrong = 0
    for block in blocks[320:]:
        for spike in model.process_block(block):
            start = spike.timestamp - block.timestamp_start - 20
            raw = block.samples_uv[spike.channel_index, start : start + 60]
            wrong += not np.array_equal(raw, spike.waveform_uv)
            if spike.unit_id:
                matches.append(spike)
    assert len(matches) > 100
    assert wrong == 0, f"{wrong} wrong waveforms among {len(matches)} classified spikes"
    assert {s.channel_index for s in matches} == {0, 1}
    if not online:
        assert all(model.template_channel_for(s) == 0 for s in matches)


def test_template_does_not_average_other_electrodes_into_primary() -> None:
    """Only waveforms from the template electrode can define its voltage and SNR."""
    from intan_realtime_sorter.core.types import SpikeSnippet
    from intan_realtime_sorter.sorting.spatial_sorter import _SpatialGroupModel

    model = _SpatialGroupModel(0, [0, 1, 2, 3])
    snippets = [
        SpikeSnippet(i * 200, int(i % 3 == 0), np.full(60, -120 if i % 3 == 0 else -90, "f"))
        for i in range(30)
    ]
    features = np.random.default_rng(349).normal(size=(30, 64)).astype(np.float32)
    (template,) = model.fit(snippets, features, max_units=1, per_ch_noise={0: 5, 1: 10})
    assert template.channel_index == 0
    np.testing.assert_array_equal(template.mean_waveform_uv, np.full(60, -90))
    assert template.extra["snr"] == 18
