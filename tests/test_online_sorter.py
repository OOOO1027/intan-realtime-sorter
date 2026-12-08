"""Tests for spike detection, ISI violation calculation, and two-stage online sorting."""

from __future__ import annotations

import time

import numpy as np

from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.io.mock_source import _build_synthetic_templates
from intan_realtime_sorter.sorting.online_sorter import (
    ChannelOnlineSorter,
    compute_isi_violation_rate,
    detect_spikes_in_block,
)


def _make_labeled_snippets(
    n_per_unit: int = 80, seed: int = 123
) -> tuple[list[SpikeSnippet], list[int]]:
    rng = np.random.default_rng(seed)
    t1, t2 = _build_synthetic_templates(rng)
    snippets: list[SpikeSnippet] = []
    gt_labels: list[int] = []
    ts = 100
    for idx in range(n_per_unit * 2):
        true_unit = 1 if idx % 2 == 0 else 2
        base = t1 if true_unit == 1 else t2
        wf = (base + rng.normal(0.0, 6.0, size=base.shape)).astype(np.float32)
        snippets.append(SpikeSnippet(timestamp=ts, channel_index=0, waveform_uv=wf))
        gt_labels.append(true_unit)
        ts += 150
    return snippets, gt_labels


def test_detect_spikes_in_block() -> None:
    rng = np.random.default_rng(7)
    t1, _ = _build_synthetic_templates(rng)
    samples = rng.normal(0.0, 5.0, size=(2, 256)).astype(np.float32)
    samples[0, 40:100] += t1
    samples[1, 120:180] += t1

    block = WaveformBlock(
        timestamp_start=1000,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0, 5], dtype=np.int32),
        samples_uv=samples,
    )
    snippets = detect_spikes_in_block(block, thresholds_uv=-50.0)
    assert len(snippets) == 2
    assert {s.channel_index for s in snippets} == {0, 5}
    for snip in snippets:
        snip.validate()
        assert snip.waveform_uv.shape == (60,)


def test_isi_violation_rate() -> None:
    # 30 kHz -> 1.5 ms is 45 samples. Intervals: [20 (viol), 100, 30 (viol), 200] -> 2/4 = 0.5
    ts = np.array([100, 120, 220, 250, 450], dtype=np.int64)
    rate = compute_isi_violation_rate(ts, sample_rate_hz=30000.0, refractory_ms=1.5)
    assert np.isclose(rate, 0.5)


def test_two_stage_online_sorter_separates_units_and_runs_fast() -> None:
    calib_snips, _ = _make_labeled_snippets(n_per_unit=60, seed=10)
    test_snips, gt_labels = _make_labeled_snippets(n_per_unit=50, seed=99)

    sorter = ChannelOnlineSorter(channel_index=0)
    templates = sorter.fit_calibration(calib_snips, max_units=4)
    assert sorter.is_calibrated
    assert len(templates) == 2

    t0 = time.perf_counter()
    predicted = sorter.predict_batch(test_snips)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_labels = np.array([s.unit_id for s in predicted])
    gt = np.array(gt_labels)
    assert np.all(pred_labels > 0)

    # Check purity independent of arbitrary label permutation (1<->2)
    acc_direct = float(np.mean(pred_labels == gt))
    acc_swapped = float(np.mean(pred_labels == (3 - gt)))
    purity = max(acc_direct, acc_swapped)
    assert purity > 0.90, f"Expected >90% cluster purity, got {purity:.3f}"
    assert elapsed_ms < 50.0, f"Expected <50ms batch prediction, took {elapsed_ms:.2f}ms"
