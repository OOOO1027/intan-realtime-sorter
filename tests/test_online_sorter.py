"""Spike 检波、ISI 不应期计算、两阶段分选及可插拔注册表测试。"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from intan_realtime_sorter.core.types import (
    ProbeGeometry,
    SpikeSnippet,
    UnitTemplate,
    WaveformBlock,
)
from intan_realtime_sorter.io.mock_source import _build_synthetic_templates
from intan_realtime_sorter.sorting import (
    BaseSpikeSorter,
    ChannelOnlineSorter,
    compute_isi_violation_rate,
    create_sorter,
    detect_spikes_in_block,
    list_sorters,
    register_sorter,
)
from intan_realtime_sorter.sorting.registry import _SORTER_REGISTRY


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


def _make_synthetic_blocks(n_blocks: int = 60, seed: int = 21) -> list[WaveformBlock]:
    rng = np.random.default_rng(seed)
    t1, t2 = _build_synthetic_templates(rng)
    blocks: list[WaveformBlock] = []
    for idx in range(n_blocks):
        samples = rng.normal(0.0, 6.0, size=(2, 128)).astype(np.float32)
        template = t1 if idx % 2 == 0 else t2
        samples[0, 20:80] += template
        samples[1, 20:80] += t1 if idx % 3 == 0 else t2
        blocks.append(
            WaveformBlock(
                timestamp_start=idx * 128,
                sample_rate_hz=30000.0,
                channel_indices=np.array([0, 1], dtype=np.int32),
                samples_uv=samples,
            )
        )
    return blocks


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
    # 30 kHz 下 1.5 ms 对应 45 个采样点。间隔分别为 [20(违规), 100, 30(违规), 200] -> 2/4 = 0.5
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
    assert templates[0].feature_center is not None
    assert "isi_violation_rate" in templates[0].extra

    t0 = time.perf_counter()
    predicted = sorter.predict_batch(test_snips)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_labels = np.array([s.unit_id for s in predicted])
    gt = np.array(gt_labels)
    assert np.all(pred_labels > 0)
    assert predicted[0].feature_coords is not None
    predicted[0].validate()

    # 聚类标签编号可能与真值 1<->2 对调，取最大匹配纯度
    acc_direct = float(np.mean(pred_labels == gt))
    acc_swapped = float(np.mean(pred_labels == (3 - gt)))
    purity = max(acc_direct, acc_swapped)
    assert purity > 0.90, f"聚类纯度应大于 90%，实际为 {purity:.3f}"
    assert elapsed_ms < 50.0, f"批量预测耗时应小于 50ms，实际耗时 {elapsed_ms:.2f}ms"


def test_sorter_registry_and_pluggable_interface() -> None:
    registered_names = {item["name"] for item in list_sorters()}
    assert {"pca_gmm_online", "threshold_only"}.issubset(registered_names)

    blocks = _make_synthetic_blocks(n_blocks=50)
    sorter = create_sorter("pca_gmm_online")
    assert isinstance(sorter, BaseSpikeSorter)
    sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    assert not sorter.is_calibrated

    # 未校准前仍可返回原始检波片段（unit_id=0）
    pre_snips = sorter.process_block(blocks[0])
    assert len(pre_snips) == 2
    assert all(s.unit_id == 0 for s in pre_snips)

    templates = sorter.calibrate(blocks[:40])
    assert sorter.is_calibrated
    assert len(templates) >= 2

    post_snips = sorter.process_block(blocks[45])
    assert len(post_snips) == 2
    assert all(s.unit_id > 0 and s.feature_coords is not None for s in post_snips)

    # 切换到基线插件验证热插拔
    baseline = create_sorter("threshold_only")
    baseline.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    baseline.calibrate(blocks[:10])
    base_snips = baseline.process_block(blocks[45])
    assert len(base_snips) == 2
    assert all(s.unit_id == 0 for s in base_snips)

    # 验证自定义第三方分选插件可动态注册并调用
    @register_sorter
    class DummyCustomSorter(BaseSpikeSorter):
        name = "_dummy_test_sorter"
        display_name = "测试自定义插件"
        supports_multichannel = True

        def __init__(self) -> None:
            self._ready = False

        @property
        def is_calibrated(self) -> bool:
            return self._ready

        def configure(
            self,
            sample_rate_hz: float,
            thresholds_uv: dict[int, float] | float = -50.0,
            probe_geometry: ProbeGeometry | None = None,
        ) -> None:
            pass

        def set_channel_threshold(self, channel_index: int, threshold_uv: float) -> None:
            pass

        def calibrate(self, blocks: Sequence[WaveformBlock]) -> list[UnitTemplate]:
            self._ready = True
            return []

        def process_block(self, block: WaveformBlock) -> list[SpikeSnippet]:
            return []

        def get_templates(self, channel_index: int | None = None) -> list[UnitTemplate]:
            return []

        def reset(self) -> None:
            self._ready = False

    try:
        custom = create_sorter("_dummy_test_sorter")
        assert custom.supports_multichannel is True
        custom.calibrate([])
        assert custom.is_calibrated is True
    finally:
        _SORTER_REGISTRY.pop("_dummy_test_sorter", None)
