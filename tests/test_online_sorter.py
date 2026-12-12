"""Spike 检波、ISI 不应期计算、两阶段分选及可插拔注册表测试。"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pytest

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
    HybridTemplateMatchSorter,
    PCAGMMOnlineSorter,
    SpatialMultiChannelSorter,
    compute_isi_violation_rate,
    create_sorter,
    detect_spikes_in_block,
    estimate_detection_threshold_uv,
    estimate_noise_std_uv,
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


def test_mad_and_rms_noise_threshold_estimation() -> None:
    rng = np.random.default_rng(101)
    samples = rng.normal(0.0, 10.0, size=(4, 4000)).astype(np.float32)
    # 注入少数大幅值尖峰，验证 MAD 对脉冲污染的稳健性显著优于 RMS
    samples[0, [100, 500, 900, 1300]] = -250.0

    mad_sigma = estimate_noise_std_uv(samples, method="mad")
    rms_sigma = estimate_noise_std_uv(samples, method="rms")
    assert mad_sigma.shape == (4,)
    assert mad_sigma.dtype == np.float32
    assert np.all((mad_sigma > 8.5) & (mad_sigma < 11.5))
    assert rms_sigma[0] > mad_sigma[0]

    thr_1d = estimate_detection_threshold_uv(samples[1], multiplier=4.5, method="mad")
    assert thr_1d.dtype == np.float32
    assert -55.0 < float(thr_1d) < -35.0

    thr_floor = estimate_detection_threshold_uv(
        np.zeros(200, dtype=np.float32), multiplier=4.5, min_abs_threshold_uv=22.0
    )
    assert np.isclose(float(thr_floor), -22.0)

    with pytest.raises(ValueError):
        estimate_noise_std_uv(samples, method="unknown")


def test_pca_gmm_adaptive_mad_threshold_quality_and_outlier_rejection() -> None:
    blocks = _make_synthetic_blocks(n_blocks=50, seed=303)
    sorter = PCAGMMOnlineSorter(
        auto_threshold_mode="mad",
        threshold_multiplier=4.5,
        min_abs_threshold_uv=20.0,
        rejection_sigma=3.5,
    )
    sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-120.0)
    templates = sorter.calibrate(blocks)

    assert sorter.is_calibrated
    assert len(templates) >= 2
    assert isinstance(sorter.thresholds_uv, dict)
    assert -40.0 <= sorter.thresholds_uv[0] <= -20.0

    for tpl in templates:
        assert tpl.feature_center is not None
        assert "isi_violation_rate" in tpl.extra
        assert "snr" in tpl.extra
        assert tpl.extra["snr"] > 3.0

    # 正常块应产出带 feature_coords 的已分选单元
    normal_snips = sorter.process_block(blocks[10])
    assert any(s.unit_id > 0 and s.feature_coords is not None for s in normal_snips)

    # 构造远高于正常波形幅值的离群伪迹脉冲，应被拒识为 unit_id == 0
    outlier_samples = np.zeros((1, 128), dtype=np.float32)
    t_axis = np.arange(60, dtype=np.float32) - 20.0
    outlier_samples[0, 20:80] = -850.0 * np.exp(-0.5 * (t_axis / 12.0) ** 2)
    outlier_block = WaveformBlock(
        timestamp_start=999000,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0], dtype=np.int32),
        samples_uv=outlier_samples,
    )
    outlier_snips = sorter.process_block(outlier_block)
    assert len(outlier_snips) == 1
    assert outlier_snips[0].unit_id == 0


def test_spatial_multichannel_sorter_probe_geometry_and_dedup() -> None:
    rng = np.random.default_rng(77)
    t1, t2 = _build_synthetic_templates(rng)

    # 构建 4 通道四极电极空间几何（距离 <= 40 µm，不显式传入 group_ids，验证自动空间分组）
    geom = ProbeGeometry(
        channel_indices=np.array([0, 1, 2, 3], dtype=np.int32),
        positions_um=np.array(
            [[0.0, 0.0], [25.0, 0.0], [0.0, 25.0], [25.0, 25.0]], dtype=np.float32
        ),
    )

    blocks: list[WaveformBlock] = []
    for idx in range(50):
        samples = rng.normal(0.0, 6.0, size=(4, 128)).astype(np.float32)
        if idx % 2 == 0:
            # 单元 1 主导通道为 Ch 0，在邻近通道 Ch 1 有 0.55x 串扰同步放电
            samples[0, 20:80] += t1
            samples[1, 21:81] += 0.55 * t1
        else:
            # 单元 2 主导通道为 Ch 2，在邻近通道 Ch 3 有 0.50x 串扰同步放电
            samples[2, 20:80] += t2
            samples[3, 21:81] += 0.50 * t2
        blocks.append(
            WaveformBlock(
                timestamp_start=idx * 128,
                sample_rate_hz=30000.0,
                channel_indices=np.array([0, 1, 2, 3], dtype=np.int32),
                samples_uv=samples,
            )
        )

    sorter = SpatialMultiChannelSorter(spatial_radius_um=50.0, coincidence_samples=8)
    sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-45.0, probe_geometry=geom)
    templates = sorter.calibrate(blocks[:40])

    assert sorter.is_calibrated
    assert len(templates) >= 2
    assert all(tpl.feature_center is not None for tpl in templates)
    assert all("isi_violation_rate" in tpl.extra for tpl in templates)
    assert all(tpl.extra["group_channels"] == [0, 1, 2, 3] for tpl in templates)

    # 在线处理单块，共发双通道串扰事件应被去重为 1 个主通道 SpikeSnippet
    online_snips = sorter.process_block(blocks[42])
    assert len(online_snips) == 1
    assert online_snips[0].unit_id > 0
    assert online_snips[0].feature_coords is not None

    # 验证无 ProbeGeometry 时也可直接热切换使用
    sorter_no_geom = create_sorter("spatial_pca_gmm")
    sorter_no_geom.configure(sample_rate_hz=30000.0, thresholds_uv=-45.0)
    fallback = sorter_no_geom.calibrate(blocks[:36])
    assert fallback
    assert all(t.extra["grouping_source"] == "channel_index_fallback" for t in fallback)
    assert all(t.extra["grouping_source"] == "probe_geometry" for t in templates)


def test_spatial_predictions_require_same_calibration_channels_even_if_reordered() -> None:
    rng = np.random.default_rng(0)
    template = _build_synthetic_templates(rng)[0]

    def block(idx: int, channels: list[int]) -> WaveformBlock:
        samples = rng.normal(0.0, 5.0, (len(channels), 128)).astype(np.float32)
        samples[0, 35:95] += template * rng.uniform(0.91, 1.09)
        return WaveformBlock(idx * 128, 30000.0, np.array(channels, dtype=np.int32), samples)

    sorter = SpatialMultiChannelSorter()
    sorter.configure(30000.0)
    fitted = sorter.calibrate([block(i, [0, 1, 2, 3]) for i in range(100)])
    assert fitted and all(t.extra["calibration_channels"] == [0, 1, 2, 3] for t in fitted)

    def online(start: int, channels: list[int]) -> list[SpikeSnippet]:
        return [
            snip for i in range(start, start + 30)
            for snip in sorter.process_block(block(i, channels))
        ]

    missing_primary = online(100, [1, 2, 3])
    assert len(missing_primary) == 30
    assert all(
        s.channel_index == 1 and s.unit_id == 0 and s.feature_coords is None
        for s in missing_primary
    )
    restored = online(130, [0, 3, 1, 2])
    assert sum(s.channel_index == 0 and s.unit_id > 0 for s in restored) >= 28
    assert all(s.unit_id == 0 for s in online(160, [0, 1, 2]))

    # 校准时就只使用部分电极，成员相同的重排可复用，等宽换电极和增加电极均不可。
    subset = sorter.calibrate([block(i, [0, 2, 3]) for i in range(100)])
    assert subset and all(t.extra["calibration_channels"] == [0, 2, 3] for t in subset)
    original_blocks = [block(i, [0, 2, 3]) for i in range(100, 130)]
    original = [s for b in original_blocks for s in sorter.process_block(b)]
    assert any(s.unit_id > 0 for s in original)
    permutation = [2, 0, 1]
    reordered: list[SpikeSnippet] = []
    for b in original_blocks:
        permuted = WaveformBlock(
            b.timestamp_start, b.sample_rate_hz,
            b.channel_indices[permutation], b.samples_uv[permutation],
        )
        reordered.extend(sorter.process_block(permuted))
    assert [(s.timestamp, s.channel_index, s.unit_id) for s in reordered] == [
        (s.timestamp, s.channel_index, s.unit_id) for s in original
    ]
    for start, channels in [(130, [0, 1, 3]), (160, [0, 1, 2, 3])]:
        changed = online(start, channels)
        assert len(changed) == 30
        assert all(s.channel_index == 0 and s.unit_id == 0 for s in changed)


def test_spatial_mixed_calibration_skips_only_the_changed_group() -> None:
    blocks = _make_synthetic_blocks(n_blocks=50)
    # Ch0 所在组在校准中增加了 Ch2，Ch4 所在组不受影响。
    for i, block in enumerate(blocks):
        block.channel_indices = np.array([0, 4], dtype=np.int32)
        if i >= 25:
            block.channel_indices = np.array([0, 4, 2], dtype=np.int32)
            block.samples_uv = np.vstack([block.samples_uv, np.zeros(128, dtype=np.float32)])
    sorter = SpatialMultiChannelSorter()
    sorter.configure(30000.0)
    templates = sorter.calibrate(blocks)
    assert templates and all(t.channel_index == 4 for t in templates)
    out = sorter.process_block(blocks[0])
    assert any(s.channel_index == 0 and s.unit_id == 0 for s in out)
    assert any(s.channel_index == 4 and s.unit_id > 0 for s in out)


def test_partial_geometry_fallback_never_overwrites_a_known_group() -> None:
    geom = ProbeGeometry(
        channel_indices=np.array([0], dtype=np.int32),
        positions_um=np.array([[0.0, 0.0]], dtype=np.float32),
        group_ids=np.array([-1], dtype=np.int32),
    )
    sorter = SpatialMultiChannelSorter()
    sorter.configure(30000.0, probe_geometry=geom)
    # 两通道均有同步信号。Ch0 已配置显式组号 -1，Ch1 需单独回退。
    templates = sorter.calibrate(_make_synthetic_blocks(n_blocks=40))
    assert {t.channel_index for t in templates} == {0, 1}
    assert all(
        t.extra["group_channels"] == ([0] if t.channel_index == 0 else [1, 2, 3])
        for t in templates
    )


def test_hybrid_template_match_sorter_and_external_calibrator_hook() -> None:
    blocks = _make_synthetic_blocks(n_blocks=48, seed=55)

    # 1. 内建 SVD + 混合模板匹配回退模式
    sorter = HybridTemplateMatchSorter()
    sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    assert sorter.calibration_backend is None
    templates = sorter.calibrate(blocks[:36])
    assert sorter.calibration_backend == "builtin_svd_fallback"
    assert "SpikeInterface" not in sorter.display_name
    assert sorter.is_calibrated
    assert len(templates) >= 2
    for tpl in templates:
        assert tpl.feature_center is not None
        assert "isi_violation_rate" in tpl.extra
        assert tpl.extra["calibration_backend"] == "builtin_svd_fallback"

    matched = sorter.process_block(blocks[40])
    assert len(matched) == 2
    assert all(s.unit_id > 0 and s.feature_coords is not None for s in matched)

    # 2. 验证外部校准器钩子（模拟 SpikeInterface / Kilosort 离线模板注入）
    rng = np.random.default_rng(12)
    t1, t2 = _build_synthetic_templates(rng)
    hook_called = False

    def fake_si_calibrator(calib_blocks, sr_hz, thr_uv):
        nonlocal hook_called
        hook_called = True
        return [
            UnitTemplate(
                channel_index=0,
                unit_id=1,
                mean_waveform_uv=t1,
                extra={"isi_violation_rate": 0.002, "calibration_backend": "mock_si"},
            ),
            UnitTemplate(
                channel_index=0,
                unit_id=2,
                mean_waveform_uv=t2,
                extra={"isi_violation_rate": 0.004, "calibration_backend": "mock_si"},
            ),
        ]

    ext_sorter = HybridTemplateMatchSorter(external_calibrator=fake_si_calibrator)
    ext_sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    ext_tpls = ext_sorter.calibrate(blocks[:10])
    assert hook_called is True
    assert ext_sorter.calibration_backend == "external_templates"
    assert all(tpl.extra["calibration_backend"] == "mock_si" for tpl in ext_tpls)
    assert len(ext_tpls) == 2
    assert all(tpl.feature_center is not None for tpl in ext_tpls)
    ext_out = ext_sorter.process_block(blocks[40])
    assert any(s.channel_index == 0 and s.unit_id > 0 for s in ext_out)
    ext_sorter.reset()
    assert ext_sorter.calibration_backend is None
    loaded = ext_sorter.load_templates([UnitTemplate(0, 1, t1)])
    assert loaded[0].extra["calibration_backend"] == "external_templates"
    assert "isi_violation_rate" not in loaded[0].extra
    with pytest.warns(RuntimeWarning, match="内置 SVD/GMM"):
        HybridTemplateMatchSorter(use_spikeinterface=True)


def test_all_registered_sorters_hotswap_and_32_64ch_latency_under_5ms() -> None:
    registered = {item["name"] for item in list_sorters()}
    assert {
        "pca_gmm_online",
        "threshold_only",
        "spatial_pca_gmm",
        "spikeinterface_hybrid",
    }.issubset(registered)

    rng = np.random.default_rng(2025)
    t1, t2 = _build_synthetic_templates(rng)

    for num_ch in (32, 64):
        ch_indices = np.arange(num_ch, dtype=np.int32)
        geom = ProbeGeometry(
            channel_indices=ch_indices,
            positions_um=np.column_stack(
                [(ch_indices % 4) * 20.0, (ch_indices // 4) * 50.0]
            ).astype(np.float32),
            group_ids=(ch_indices // 4).astype(np.int32),
        )
        blocks: list[WaveformBlock] = []
        for idx in range(180):
            samples = rng.normal(0.0, 8.0, size=(num_ch, 128)).astype(np.float32)
            active_rows = rng.random(size=num_ch) < 0.16
            for row in np.nonzero(active_rows)[0].tolist():
                tpl = t1 if rng.random() < 0.5 else t2
                samples[row, 20:80] += tpl
            blocks.append(
                WaveformBlock(
                    timestamp_start=idx * 128,
                    sample_rate_hz=30000.0,
                    channel_indices=ch_indices.copy(),
                    samples_uv=samples,
                )
            )

        calib_blocks = blocks[:130]
        online_blocks = blocks[130:]

        for name in sorted(registered):
            sorter = create_sorter(name)
            sorter.configure(
                sample_rate_hz=30000.0,
                thresholds_uv=-50.0,
                probe_geometry=geom,
            )
            templates = sorter.calibrate(calib_blocks)
            assert sorter.is_calibrated is True

            latencies_ms: list[float] = []
            emitted: list[SpikeSnippet] = []
            for blk in online_blocks:
                t0 = time.perf_counter()
                out = sorter.process_block(blk)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                emitted.extend(out)

            mean_ms = float(np.mean(latencies_ms))
            p95_ms = float(np.percentile(latencies_ms, 95))
            max_ms = float(np.max(latencies_ms))
            assert mean_ms < 5.0 and p95_ms < 5.0 and max_ms < 5.0, (
                f"{name} 在 {num_ch} 通道下延迟超限："
                f"均值={mean_ms:.3f}, P95={p95_ms:.3f}, 最大={max_ms:.3f} ms"
            )

            if name != "threshold_only":
                assert len(templates) > 0
                assert all(
                    tpl.feature_center is not None and "isi_violation_rate" in tpl.extra
                    for tpl in templates
                )
                assert any(s.unit_id > 0 and s.feature_coords is not None for s in emitted)


def test_chunked_streaming_matches_whole_signal_detection_128_positions() -> None:
    rng = np.random.default_rng(19)
    t1, _ = _build_synthetic_templates(rng)
    chunk_size = 128
    stride = 257  # 与 128 互素，覆盖 [0..127] 全部块内相位
    total_len = ((200 + 128 * stride + 256 + chunk_size - 1) // chunk_size) * chunk_size

    trace = np.zeros((1, total_len), dtype=np.float32)
    for k in range(128):
        peak_pos = 200 + k * stride
        trace[0, peak_pos - 20 : peak_pos + 40] += t1

    ch = np.array([0], dtype=np.int32)
    whole_block = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=ch,
        samples_uv=trace.copy(),
    )
    chunked_blocks = [
        WaveformBlock(
            timestamp_start=start,
            sample_rate_hz=30000.0,
            channel_indices=ch.copy(),
            samples_uv=trace[:, start : start + chunk_size].copy(),
        )
        for start in range(0, total_len, chunk_size)
    ]

    for info in list_sorters():
        name = info["name"]
        sorter_whole = create_sorter(name)
        sorter_whole.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        ts_whole = [s.timestamp for s in sorter_whole.process_block(whole_block)]

        sorter_chunk = create_sorter(name)
        sorter_chunk.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        ts_chunk: list[int] = []
        for blk in chunked_blocks:
            ts_chunk.extend(s.timestamp for s in sorter_chunk.process_block(blk))

        assert len(ts_whole) == 128, f"{name} 整段输入检出数应为 128，实际 {len(ts_whole)}"
        assert ts_chunk == ts_whole, (
            f"{name} 分块流式输入检出 {len(ts_chunk)}/128，与整段时间戳不一致"
        )


def test_pca_gmm_avoids_over_splitting_two_templates() -> None:
    rng = np.random.default_rng(42)
    t1, t2 = _build_synthetic_templates(rng)
    num_ch = 32
    ch_indices = np.arange(num_ch, dtype=np.int32)
    blocks: list[WaveformBlock] = []
    for idx in range(420):
        samples = rng.normal(0.0, 8.0, size=(num_ch, 128)).astype(np.float32)
        active = rng.random(size=num_ch) < 0.14
        for row in np.nonzero(active)[0].tolist():
            tpl = t1 if rng.random() < 0.5 else t2
            amp = float(rng.uniform(0.92, 1.08))
            samples[row, 20:80] += tpl * amp
        blocks.append(
            WaveformBlock(
                timestamp_start=idx * 128,
                sample_rate_hz=30000.0,
                channel_indices=ch_indices.copy(),
                samples_uv=samples,
            )
        )

    for mode in ("manual", "mad"):
        sorter = PCAGMMOnlineSorter(auto_threshold_mode=mode)
        sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        sorter.calibrate(blocks)
        unit_counts = [len(sorter.get_templates(channel_index=ch)) for ch in range(num_ch)]
        under_split_channels = sum(1 for count in unit_counts if count < 2)
        assert under_split_channels == 0, f"{mode} 未分出两个单元：{unit_counts}"
        over_split_channels = sum(1 for count in unit_counts if count > 2)
        assert over_split_channels / num_ch <= 0.10, (
            f"mode={mode} 过分裂通道过多：{over_split_channels}/{num_ch} ({unit_counts})"
        )


def test_hybrid_sorter_low_snr_20khz_real_like_recall_and_artifact_rejection() -> None:
    """复现 20 kHz 低信噪比真实波形（噪声 MAD≈10.5 µV、峰值 -52 µV）下混合匹配召回率。"""
    rng = np.random.default_rng(2026)
    t_axis = np.arange(60, dtype=np.float32) - 20.0
    low_snr_tpl = (
        -52.0 * np.exp(-0.5 * (t_axis / 2.2) ** 2)
        + 20.0 * np.exp(-0.5 * ((t_axis - 6.0) / 3.2) ** 2)
    ).astype(np.float32)

    def _make_blocks(n_blocks: int, offset: int) -> list[WaveformBlock]:
        blocks: list[WaveformBlock] = []
        for idx in range(n_blocks):
            samples = rng.normal(0.0, 10.5, size=(1, 128)).astype(np.float32)
            amp = float(rng.uniform(0.88, 1.15))
            samples[0, 20:80] += low_snr_tpl * amp
            blocks.append(
                WaveformBlock(
                    timestamp_start=(offset + idx) * 128,
                    sample_rate_hz=20000.0,
                    channel_indices=np.array([0], dtype=np.int32),
                    samples_uv=samples,
                )
            )
        return blocks

    calib_blocks = _make_blocks(48, offset=0)
    test_blocks = _make_blocks(40, offset=48)

    sorter = HybridTemplateMatchSorter()
    sorter.configure(sample_rate_hz=20000.0, thresholds_uv=-35.0)
    templates = sorter.calibrate(calib_blocks)
    assert sorter.is_calibrated
    assert len(templates) >= 1

    online_snips: list[SpikeSnippet] = []
    for blk in test_blocks:
        online_snips.extend(sorter.process_block(blk))
    # 每块注入一次，按 ±5 点做一对一匹配。漏检、误检和拒识都影响评分。
    assigned = [s.timestamp for s in online_snips if s.unit_id > 0]
    truth = [blk.timestamp_start + 40 for blk in test_blocks]
    matched = sum(any(abs(ts - peak) <= 5 for ts in assigned) for peak in truth)
    recall = matched / len(truth)
    precision = matched / max(len(assigned), 1)
    assert recall >= 0.80, f"低信噪比召回率过低：{recall:.3f}"
    assert precision >= 0.85, f"低信噪比精确率过低：{precision:.3f}"

    # 巨幅异常伪迹脉冲仍应被拒识为 unit_id == 0
    art_samples = np.zeros((1, 128), dtype=np.float32)
    art_samples[0, 20:80] = -450.0 * np.exp(-0.5 * (t_axis / 14.0) ** 2)
    art_blk = WaveformBlock(
        timestamp_start=999000,
        sample_rate_hz=20000.0,
        channel_indices=np.array([0], dtype=np.int32),
        samples_uv=art_samples,
    )
    art_out = sorter.process_block(art_blk)
    assert len(art_out) == 1 and art_out[0].unit_id == 0


def test_coincident_artifact_rejection_blocks_r08_style_stim_and_preserves_neural_units() -> None:
    """验证 32 通道同步刺激伪迹拦截，且独立神经单元与 threshold_only 不受影响。"""
    rng = np.random.default_rng(88)
    t1, t2 = _build_synthetic_templates(rng)
    t_ax = np.arange(60, dtype=np.float32) - 20.0
    stim_wf = (
        110.0 * np.exp(-0.5 * ((t_ax + 3.0) / 1.5) ** 2)
        - 85.0 * np.exp(-0.5 * (t_ax / 1.5) ** 2)
    ).astype(np.float32)

    num_ch = 32
    ch_indices = np.arange(num_ch, dtype=np.int32)
    blocks: list[WaveformBlock] = []
    for idx in range(90):
        samples = rng.normal(0.0, 6.0, size=(num_ch, 128)).astype(np.float32)
        # 通道 0 和 通道 4 注入互相错开时刻的真实神经元 Spike
        if idx % 2 == 0:
            samples[0, 10:70] += t1
        else:
            samples[4, 45:105] += t2
        # 每 3 块注入一次跨越 17/32 通道（~53%，处于 0.50 门限附近）的同步刺激伪迹
        if idx % 3 == 0:
            for row in range(15, num_ch):
                shift = row % 3
                samples[row, 35 + shift : 95 + shift] += stim_wf
        blocks.append(
            WaveformBlock(
                timestamp_start=idx * 128,
                sample_rate_hz=30000.0,
                channel_indices=ch_indices.copy(),
                samples_uv=samples,
            )
        )

    calib_blocks = blocks[:60]
    online_blocks = blocks[60:]

    for name in ("pca_gmm_online", "spatial_pca_gmm", "spikeinterface_hybrid"):
        sorter = create_sorter(name)
        sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        templates = sorter.calibrate(calib_blocks)
        assert sorter.is_calibrated
        # 真实单元通道 0/4 保留单元模板，纯同步刺激通道（15..31）不应建出伪迹模板
        assert any(t.channel_index in (0, 4) for t in templates)
        assert not any(t.channel_index >= 15 for t in templates), (
            f"{name} 仍在纯伪迹通道上建出了模板：{templates}"
        )

        online_out: list[SpikeSnippet] = []
        for blk in online_blocks:
            online_out.extend(sorter.process_block(blk))
        assert sorter.suppressed_artifact_count > 0
        assert not any(s.channel_index >= 15 and s.unit_id > 0 for s in online_out)

        # 关闭同步伪迹抑制后，同一组纯刺激通道会检出并分类伪迹
        sorter.set_coincident_artifact_rejection(False)
        off_out: list[SpikeSnippet] = []
        for blk in online_blocks:
            off_out.extend(sorter.process_block(blk))
        assert any(s.channel_index >= 15 for s in off_out)

    # threshold_only 基线默认关闭伪迹过滤，保持全量原始过阈输出
    baseline = create_sorter("threshold_only")
    baseline.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    base_out = baseline.process_block(blocks[60])
    assert any(s.channel_index >= 15 for s in base_out)


_CLUSTERING = ("pca_gmm_online", "spatial_pca_gmm", "spikeinterface_hybrid")


@pytest.mark.parametrize("name", (*_CLUSTERING, "threshold_only"))
def test_channel_override_preserves_global_threshold_and_configure_resets(name: str) -> None:
    sorter = create_sorter(name)
    sorter.configure(30000.0, thresholds_uv=-80.0)
    sorter.calibrate(_make_synthetic_blocks(n_blocks=40))
    assert sorter.is_calibrated
    sorter.configure(20000.0, thresholds_uv=-80.0)
    assert not sorter.is_calibrated
    assert not sorter.get_templates()
    sorter.set_channel_threshold(0, -55.0)
    samples = np.zeros((2, 128), dtype=np.float32)
    samples[:, 40] = -60.0
    block = WaveformBlock(0, 20000.0, np.array([0, 5], dtype=np.int32), samples)
    assert [s.channel_index for s in sorter.process_block(block)] == [0]


@pytest.mark.parametrize("name", _CLUSTERING)
def test_coincident_rejection_and_group_dedup_match_whole_at_all_phases(name: str) -> None:
    channels = np.arange(32, dtype=np.int32)
    phases = 75 + 257 * np.arange(128)
    trace = np.zeros((32, 128 * 259), dtype=np.float32)
    trace[:8, phases] = -100.0
    trace[8:16, phases + 2] = -110.0
    # 同组双通道脉冲与前面的共模伪迹相隔足够远，检验有效信号不会随窗口丢失。
    trace[20, phases + 38] = -90.0
    trace[21, phases + 41] = -120.0
    trace[24, phases + 40] = -105.0  # 另一组更早胜出，不应被 Ch21 抢先发布

    def detect(chunk_size: int) -> list[tuple[int, int]]:
        sorter = create_sorter(name)
        sorter.configure(30000.0)
        output = []
        for start in range(0, trace.shape[1], chunk_size):
            block = WaveformBlock(start, 30000.0, channels, trace[:, start : start + chunk_size])
            output.extend((s.timestamp, s.channel_index) for s in sorter.process_block(block))
        assert sorter.suppressed_artifact_count == len(phases) * 16
        return output

    expected = [(peak + 41, 21) for peak in phases]
    expected += [(peak + 40, 24) for peak in phases]
    if name != "spatial_pca_gmm":
        expected += [(peak + 38, 20) for peak in phases]
    expected.sort()
    assert detect(trace.shape[1]) == expected
    assert detect(128) == expected


@pytest.mark.parametrize("name", _CLUSTERING)
def test_overlapping_artifact_windows_count_each_event_once(name: str) -> None:
    sorter = create_sorter(name)
    sorter.configure(30000.0)
    channels = np.arange(32, dtype=np.int32)
    trace = np.zeros((32, 256), dtype=np.float32)
    # 共发窗为 18 点，中间一组同时属于左右两窗，分块后仍应参与第二个窗。
    trace[:8, 57] = -100.0
    trace[8:16, 75] = -100.0
    trace[16:24, 93] = -100.0
    for start in (0, 128):
        block = WaveformBlock(start, 30000.0, channels, trace[:, start : start + 128])
        assert not sorter.process_block(block)
    assert sorter.suppressed_artifact_count == 24


@pytest.mark.parametrize("name", _CLUSTERING)
@pytest.mark.parametrize("change", ["timestamp", "channels", "reset"])
def test_pending_candidates_do_not_cross_discontinuities(name: str, change: str) -> None:
    sorter = create_sorter(name)
    sorter.configure(30000.0)
    channels = np.arange(32, dtype=np.int32)
    samples = np.zeros((32, 128), dtype=np.float32)
    samples[0, 75] = -100.0
    if name == "spatial_pca_gmm":
        samples[1, 55] = -100.0  # 已通过共模判定，待组内去重
    assert not sorter.process_block(WaveformBlock(0, 30000.0, channels, samples))
    if change == "reset":
        sorter.reset()
    if change == "channels":
        channels = channels[::-1]
    ts = 129 if change == "timestamp" else 128
    assert not sorter.process_block(WaveformBlock(ts, 30000.0, channels, np.zeros_like(samples)))


@pytest.mark.parametrize("name", _CLUSTERING)
def test_rare_separated_unit_survives_calibration_and_matches_heldout_spikes(name: str) -> None:
    rng = np.random.default_rng(134)
    templates = _build_synthetic_templates(rng)
    channels = np.array([0], dtype=np.int32)

    def event(idx: int, label: int) -> WaveformBlock:
        samples = rng.normal(0.0, 3.0, size=(1, 128)).astype(np.float32)
        samples[0, 20:80] += templates[label]
        return WaveformBlock(idx * 128, 30000.0, channels, samples)

    sorter = create_sorter(name)
    sorter.configure(30000.0)
    rare = set(rng.choice(200, size=15, replace=False))
    fitted = sorter.calibrate([event(i, int(i in rare)) for i in range(200)])
    assert len(fitted) == 2
    predictions = np.zeros((2, 50), dtype=np.int32)
    for idx in range(100):
        out = sorter.process_block(event(200 + idx, idx % 2))
        assert len(out) == 1 and abs(out[0].timestamp - (200 + idx) * 128 - 40) <= 5
        predictions[idx % 2, idx // 2] = out[0].unit_id
    # 固定全局标签置换后逐类验收，拒识不计为正确。
    assert max(
        min(np.mean(predictions[0] == a), np.mean(predictions[1] == b))
        for a, b in ((1, 2), (2, 1))
    ) >= 0.95
    # 同一单元波形的微小随机扰动不应被当作低占比新单元。
    assert len(sorter.calibrate([event(i, 0) for i in range(200)])) == 1
