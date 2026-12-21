"""Full preprocessing must not estimate each second twice on lookahead."""

import numpy as np
import pytest

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import OnlinePreprocessor


def test_preview_and_commit_share_one_128_channel_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check one spectral search and MAD across the third one-second boundary."""
    p = OnlinePreprocessor(30000, dict.fromkeys(range(128), "normal"))
    x = np.random.default_rng(21).normal(0, 8, (128, 30080)).astype("f")
    x += 20 * np.sin(2 * np.pi * 350 * np.arange(x.shape[1]) / 30000)
    ids = np.arange(128, dtype=np.int32)
    for start in (0, 30000):
        p.process(WaveformBlock(start, 30000, ids, x[:, :30000]))
    p.process(WaveformBlock(60000, 30000, ids, x[:, :-128]))
    block = WaveformBlock(89952, 30000, ids, x[:, -128:])
    calls = []
    detect = p.notch.detect

    def measure(data: np.ndarray) -> list[float]:
        calls.append(data.shape)
        return detect(data)

    monkeypatch.setattr(p.notch, "detect", measure)
    ahead = p.preview(block)
    assert ahead is not None and not p.notch.harmonics
    a, b = p.process(block)
    np.testing.assert_array_equal(
        ahead.samples_uv, np.hstack([a.block.samples_uv, b.block.samples_uv])
    )
    assert len(a.updates) == len(a.reference) == 128 and 350 in b.harmonics
    assert calls == [(128, 30000)]
