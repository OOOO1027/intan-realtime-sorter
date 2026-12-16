import numpy as np
import pytest

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import (
    CommonAverageReference,
    HarmonicNotchFilter,
    OnlinePreprocessor,
    classify_channel_impedance,
    detect_saturated_channels,
)
from intan_realtime_sorter.sorting.quality import (
    compute_combined_isi_stats,
    compute_unit_quality_metrics,
)


def test_impedance_saturation_car_and_mad() -> None:
    assert [
        classify_channel_impedance(*x)
        for x in [(1.98e6, -57), (2e6, -61), (9000, 10), (0, 0), (np.nan, 5)]
    ] == ["normal", "open", "short", "untested", "untested"]
    x = np.array([[2, 5], [1, 6], [4, 1], [6300, -6300]], np.float32)
    bad = detect_saturated_channels(x)
    assert bad.tolist() == [False] * 3 + [True]
    np.testing.assert_array_equal(CommonAverageReference().process(x, bad)[0], 0)
    np.testing.assert_array_equal(CommonAverageReference().process(x[:2], bad[:2]), x[:2])
    p = OnlinePreprocessor(30000, impedances={1: (1000, 0)}, mask_bad_channels=True)
    x = np.random.default_rng(2).normal(0, 10, (2, 12000)).astype(np.float32)
    b, h = p.process(WaveformBlock(0, 30000, np.arange(2, dtype=np.int32), x))
    b.validate()
    assert h[0].sigma_uv == pytest.approx(10, abs=0.5) and h[1].bad
    assert np.all(b.samples_uv[1] == 0)


def test_notch_guard_and_stream_continuity() -> None:
    t = np.arange(30000) / 30000
    x = np.sin(2 * np.pi * 350 * t)[None, :].astype(np.float32)
    f = HarmonicNotchFilter(30000)
    assert f.detect(x) == [350]
    pulse = np.zeros_like(x)
    pulse[:, ::6000] = 1000
    assert not f.detect(pulse)
    f.set_harmonics([350])
    y = np.hstack([f.process(z) for z in np.array_split(x, 100, axis=1)])
    g = HarmonicNotchFilter(30000)
    g.set_harmonics([350])
    np.testing.assert_allclose(y, g.process(x), atol=1e-5)
    assert y[:, 15000:].std() < 0.01


def test_isi_keeps_units_separate() -> None:
    result = compute_combined_isi_stats({1: [0, 300], 2: [1, 301]}, 30000)
    assert result.isi_valid_pairs == 2 and result.isi_violation_rate == 0


def test_quality_grades_shape_and_acg() -> None:
    x = np.arange(60) - 20
    w = -120 * np.exp(-0.5 * (x / 3) ** 2) + 40 * np.exp(-0.5 * ((x - 12) / 3) ** 2)

    def metrics(n=40, sigma=10, interval=300, **kw):
        return compute_unit_quality_metrics(np.arange(n) * interval, w, 30000, sigma, 1.0, **kw)

    m = metrics()
    assert m.grade_code == "SUA" and m.waveform_type == "RS"
    assert 230 < m.fwhm_us < 240 and m.trough_to_peak_ms == 0.4
    assert m.ptp_snr == pytest.approx(8, abs=0.01) and m.peak_snr == pytest.approx(12, abs=0.01)
    assert m.isi_poisson_chance == pytest.approx(1 - np.exp(-0.08))
    assert m.isi_poisson_ratio == 0 and m.firing_rate_hz == 40
    assert m.acg_counts.sum() == 2 * sum(range(35, 40))
    assert metrics(bad_channel=True).grade_code == "BAD_CHANNEL"
    assert metrics(n=2).grade_code == "INSUFFICIENT"
    assert metrics(sigma=40).grade_code == "NOISE"
    assert metrics(interval=40).grade_code == "MUA"
    trace = np.zeros(30000)
    trace[100::300] = -100
    trace[120::300] = 100
    assert metrics(trace_uv=trace).pos_neg_symmetry_ratio == 0
    trace[220::300] = 100
    assert metrics(trace_uv=trace).grade_code == "NOISE"


def test_adaptive_notch_uses_only_past_samples() -> None:
    raw = np.sin(2 * np.pi * 350 * np.arange(60000) / 30000)[None].astype(np.float32) * 10
    p = OnlinePreprocessor(30000, harmonic_notch=True)
    blocks = [
        p.process(WaveformBlock(i, 30000, np.array([0], np.int32), raw[:, i : i + 3000]))[0]
        for i in range(0, 60000, 3000)
    ]
    y = np.hstack([b.samples_uv for b in blocks])
    np.testing.assert_array_equal(y[:, :30000], raw[:, :30000])
    assert y[:, 45000:].std() < 0.1
