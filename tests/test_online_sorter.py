"""Spike 检波、ISI 不应期计算、两阶段分选及可插拔注册表测试。"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pytest

from devtools.mock_source import _build_synthetic_templates
from intan_realtime_sorter.core.types import (
    ProbeGeometry,
    SpikeSnippet,
    UnitTemplate,
    WaveformBlock,
)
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
    assert {"pca_gmm_online", "pca_kmeans", "pca_bayes"}.issubset(registered_names)
    # SpikeInterface 混合插件保留注册但默认隐藏；threshold_only 已移除
    assert "spikeinterface_hybrid" not in registered_names
    assert "spikeinterface_hybrid" in {
        item["name"] for item in list_sorters(include_hidden=True)
    }
    assert "threshold_only" not in {
        item["name"] for item in list_sorters(include_hidden=True)
    }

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

    # 未校准的 K-means 插件同样只返回 unit_id=0 的原始片段（基线语义）
    baseline = create_sorter("pca_kmeans")
    baseline.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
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
    assert len(sorter_no_geom.calibrate(blocks[:36])) >= 1


def test_hybrid_template_match_sorter_and_external_calibrator_hook() -> None:
    blocks = _make_synthetic_blocks(n_blocks=48, seed=55)

    # 1. 内建 SVD + 混合模板匹配回退模式
    sorter = HybridTemplateMatchSorter()
    sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
    templates = sorter.calibrate(blocks[:36])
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
    assert len(ext_tpls) == 2
    assert all(tpl.feature_center is not None for tpl in ext_tpls)
    ext_out = ext_sorter.process_block(blocks[40])
    assert any(s.channel_index == 0 and s.unit_id > 0 for s in ext_out)


def test_all_registered_sorters_hotswap_and_32_64ch_latency_under_5ms() -> None:
    registered = {item["name"] for item in list_sorters()}
    assert {
        "pca_gmm_online",
        "spatial_pca_gmm",
        "pca_kmeans",
        "pca_kmeans_multichannel",
        "pca_bayes",
        "pca_bayes_multichannel",
        "online_gmm",
        "online_gmm_multichannel",
        "online_kmeans",
        "online_kmeans_multichannel",
        "online_bayes",
        "online_bayes_multichannel",
    } == registered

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
            if name.startswith("online_"):
                # 在线增量算法没有校准阶段，直接消费在线块
                for blk in online_blocks:
                    sorter.process_block(blk)
                # 等后台重拟合线程收尾，避免影响后续模板算法的延迟断言
                time.sleep(0.5)
                continue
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
    assert len(online_snips) >= 25
    matched_ratio = sum(1 for s in online_snips if s.unit_id > 0) / len(online_snips)
    assert matched_ratio >= 0.80, f"低信噪比条件下混合匹配召回率过低：{matched_ratio:.3f}"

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


@pytest.mark.parametrize(
    "name",
    ["online_gmm", "threshold_only", "spatial_pca_gmm", "pca_gmm_online", "spikeinterface_hybrid"],
)
def test_partial_threshold_preserves_default(name: str) -> None:
    sorter = create_sorter(name)
    sorter.configure(30000, -80.0)
    sorter.set_channel_threshold(0, -40)
    x = np.zeros((2, 256), np.float32)
    x[:, 40] = -60
    assert [
        s.channel_index
        for s in sorter.process_block(WaveformBlock(0, 30000, np.arange(2, dtype=np.int32), x))
    ] == [0]


@pytest.mark.parametrize(
    "name",
    ["online_gmm", "online_kmeans", "online_bayes", "spatial_pca_gmm", "online_gmm_multichannel"],
)
def test_split_artifact_rejection(name: str) -> None:
    sorter = create_sorter(name)
    sorter.configure(30000)
    sorter.set_coincident_artifact_rejection(True)
    x = np.zeros((16, 256), np.float32)
    x[:8, 75] = -100
    x[8:, 76] = -100
    for t in (0, 128):
        assert not sorter.process_block(
            WaveformBlock(t, 30000, np.arange(16, dtype=np.int32), x[:, t : t + 128])
        )
    assert sorter.suppressed_artifact_count == 16


@pytest.mark.parametrize("name", ["spatial_pca_gmm", "online_gmm_multichannel"])
def test_spatial_split_keeps_deepest(name: str) -> None:
    for pos in range(65, 90):
        sorter = create_sorter(name)
        sorter.configure(30000)
        x = np.zeros((2, 256), np.float32)
        x[0, pos] = -80
        x[1, pos + 1] = -110
        hits = []
        for t in (0, 128):
            hits.extend(
                sorter.process_block(
                    WaveformBlock(t, 30000, np.arange(2, dtype=np.int32), x[:, t : t + 128])
                )
            )
        assert [(s.channel_index, s.timestamp) for s in hits] == [(1, pos + 1)]


def test_rolling_two_templates_and_bayes_rejection() -> None:
    from intan_realtime_sorter.sorting.online_models import _RollingModel

    for method in ("bayes", "gmm"):
        model = _RollingModel(method, 8)
        for seed in range(4):
            snips, _ = _make_labeled_snippets(96, seed)
            for i, s in enumerate(snips):
                model.add(np.roll(s.waveform_uv, (i // 2) % 2))
            assert model.fit()
            assert set(model._comp_uid.values()) == {1, 2}
            assert model.predict(snips[0].waveform_uv * 20)[0] == 0
            for s in snips[:20]:
                uid, p = model.predict(s.waveform_uv)
                proba = model._model.predict_proba(p[None])[0]
                assert uid == (
                    model._comp_uid.get(int(proba.argmax()), 0) if proba.max() >= 0.55 else 0
                )


def test_online_mean_and_fair_first_fits() -> None:
    sorter = create_sorter("online_gmm")
    sorter.configure(30000)
    x = np.zeros((1024, 128), np.float32)
    rng = np.random.default_rng(2)
    tpl, _ = _build_synthetic_templates(rng)
    x[:, 20:80] = tpl
    for i in range(25):
        sorter.process_block(
            WaveformBlock(
                i * 128,
                30000,
                np.arange(1024, dtype=np.int32),
                x + rng.normal(size=x.shape).astype(np.float32),
            )
        )
    until = time.monotonic() + 3
    while time.monotonic() < until:
        templates = sorter.get_templates()
        if len({t.channel_index // 256 for t in templates}) == 4:
            break
        time.sleep(0.01)
    assert {t.channel_index // 256 for t in templates} == set(range(4))
    assert all(
        t.extra["is_online_mean"] and t.extra["n_spikes"] >= 16 and t.extra["snr"] > 3
        for t in templates
    )


def test_online_gmm_stable_during_five_second_stream() -> None:
    sorter = create_sorter("online_gmm", max_units=8)
    sorter.configure(30000)
    blocks = _make_synthetic_blocks(1172)
    for i, block in enumerate(blocks):
        sorter.process_block(block)
        if i % 50 == 0:
            time.sleep(0.015)
        if i in (470, 700, 950, 1171):
            assert {t.unit_id for t in sorter.get_templates(0)} == {1, 2}


def test_band_limited_noise_no_false_sua() -> None:
    from intan_realtime_sorter.io import SyntheticDemoSource
    from intan_realtime_sorter.sorting.online_models import _RollingModel
    from intan_realtime_sorter.sorting.quality import compute_unit_quality_metrics

    src = SyntheticDemoSource(32, "pure_noise", speed=0)
    src.connect()
    src.start_acquisition()
    sorter = create_sorter("online_gmm")
    blocks = src.poll_waveform_blocks(1200)
    x = np.hstack([b.samples_uv for b in blocks])
    sigma = np.std(x, axis=1)
    sorter.configure(30000, {i: -3.5 * s for i, s in enumerate(sigma)})
    events = []
    for block in blocks:
        events.extend(sorter.process_block(block))
    assert len(events) > 100
    assert not any(s.unit_id for s in events)
    tested = 0
    for ch in range(16):
        hits = [s for s in events if s.channel_index == ch]
        if len(hits) < 20:
            continue
        model = _RollingModel("gmm")
        for hit in hits:
            model.add(hit.waveform_uv)
        assert model.fit()
        assert not model.templates(ch, 60)
        m = compute_unit_quality_metrics(
            [s.timestamp for s in hits],
            np.stack([s.waveform_uv for s in hits]),
            30000,
            sigma[ch],
            5.12,
            trace_uv=x[ch],
        )
        assert m.grade_code == "NOISE"
        tested += 1
    assert tested >= 4
    src.disconnect()


def test_bayes_ambiguous_features_match_sklearn() -> None:
    from intan_realtime_sorter.sorting.online_models import _RollingModel

    rng = np.random.default_rng(9)
    x = rng.normal(0, 5, (64, 60)).astype("f")
    x[:, 20] -= 100
    x[:32, 30] += 25
    m = _RollingModel("bayes", 4)
    for row in x:
        m.add(row)
    assert m.fit()
    y = rng.normal(0, 5, (3000, 60)).astype("f")
    y[:, 20] -= 100
    y[:, 30] += rng.uniform(0, 25, len(y))
    p = m._model.predict_proba((y - m._pca_mean) @ m._pca_components.T)
    expected = [m._comp_uid.get(i, 0) if v >= 0.55 else 0 for i, v in zip(p.argmax(1), p.max(1))]
    assert expected == [m.predict(row)[0] for row in y]
