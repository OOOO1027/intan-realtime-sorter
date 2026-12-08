"""32 / 64 通道在线分选延迟、跨块连续性（128 相位）与两模板过分裂率压测脚本。"""

from __future__ import annotations

import argparse
import time

import numpy as np

from intan_realtime_sorter.core.types import ProbeGeometry, WaveformBlock
from intan_realtime_sorter.io.mock_source import _build_synthetic_templates
from intan_realtime_sorter.sorting import create_sorter, list_sorters


def build_benchmark_dataset(
    num_channels: int,
    num_calib_blocks: int = 360,
    num_online_blocks: int = 200,
    block_size: int = 128,
    sample_rate_hz: float = 30000.0,
    spike_prob_per_block: float = 0.14,
    seed: int = 42,
) -> tuple[ProbeGeometry, list[WaveformBlock], list[WaveformBlock]]:
    """生成带探针空间分组信息的合成校准与在线压测数据块。"""
    rng = np.random.default_rng(seed)
    t1, t2 = _build_synthetic_templates(rng)

    ch_indices = np.arange(num_channels, dtype=np.int32)
    group_ids = (ch_indices // 4).astype(np.int32)
    positions = np.column_stack(
        [
            (ch_indices % 4) * 20.0,
            (ch_indices // 4) * 50.0,
        ]
    ).astype(np.float32)
    geometry = ProbeGeometry(
        channel_indices=ch_indices,
        positions_um=positions,
        group_ids=group_ids,
    )
    geometry.validate()

    def _make_blocks(count: int, ts_offset: int) -> list[WaveformBlock]:
        blocks: list[WaveformBlock] = []
        peak_offset = min(40, block_size - 42)
        for idx in range(count):
            samples = rng.normal(0.0, 8.0, size=(num_channels, block_size)).astype(np.float32)
            firing_mask = rng.random(size=num_channels) < spike_prob_per_block
            for row_idx in np.nonzero(firing_mask)[0].tolist():
                tpl = t1 if (rng.random() < 0.5) else t2
                amp = float(rng.uniform(0.92, 1.08))
                samples[row_idx, peak_offset - 20 : peak_offset + 40] += tpl * amp
            blocks.append(
                WaveformBlock(
                    timestamp_start=ts_offset + idx * block_size,
                    sample_rate_hz=sample_rate_hz,
                    channel_indices=ch_indices.copy(),
                    samples_uv=samples,
                )
            )
        return blocks

    calib_blocks = _make_blocks(num_calib_blocks, ts_offset=0)
    online_blocks = _make_blocks(num_online_blocks, ts_offset=num_calib_blocks * block_size)
    return geometry, calib_blocks, online_blocks


def run_cross_block_check(chunk_size: int = 128) -> bool:
    """验证 128 个块内相位的脉冲在整段输入与 128 点分块流式输入下检出完全一致。"""
    print(f"\n=== 跨块边界连续性检验（128 个相位置，整段 vs {chunk_size} 点分块）===")
    rng = np.random.default_rng(7)
    t1, _ = _build_synthetic_templates(rng)

    # 步长 257 与 128 互素，确保 128 个脉冲峰值精确落遍 mod 128 的全部 [0..127] 相位
    stride = 257
    total_len = ((200 + 128 * stride + 256 + chunk_size - 1) // chunk_size) * chunk_size
    trace = np.zeros((1, total_len), dtype=np.float32)
    for k in range(128):
        peak_pos = 200 + k * stride
        trace[0, peak_pos - 20 : peak_pos + 40] += t1

    ch = np.array([0], dtype=np.int32)
    whole_blk = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=30000.0,
        channel_indices=ch,
        samples_uv=trace.copy(),
    )
    chunk_blks = [
        WaveformBlock(
            timestamp_start=start,
            sample_rate_hz=30000.0,
            channel_indices=ch.copy(),
            samples_uv=trace[:, start : start + chunk_size].copy(),
        )
        for start in range(0, total_len, chunk_size)
    ]

    all_ok = True
    for info in list_sorters():
        name = info["name"]
        s_whole = create_sorter(name)
        s_whole.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        ts_whole = [s.timestamp for s in s_whole.process_block(whole_blk)]

        s_chunk = create_sorter(name)
        s_chunk.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0)
        ts_chunk: list[int] = []
        for blk in chunk_blks:
            ts_chunk.extend(s.timestamp for s in s_chunk.process_block(blk))

        matched = len(ts_whole) == 128 and ts_whole == ts_chunk
        if not matched:
            all_ok = False
        tag = "PASS" if matched else "FAIL"
        print(
            f"  [{tag}] {name:22s} | 整段检出={len(ts_whole):3d}/128 | "
            f"分块检出={len(ts_chunk):3d}/128 | 时间戳完全一致={ts_whole == ts_chunk}"
        )
    return all_ok


def run_oversplit_check() -> bool:
    """评测 32 通道两模板合成数据下的过分裂率（>2 单元通道比例）。"""
    print("\n=== 32 通道两模板过分裂率评测（期望每通道发现 2 个单元）===")
    geometry, calib_blocks, _ = build_benchmark_dataset(num_channels=32, num_calib_blocks=420)
    configs = [
        ("pca_gmm_online (manual)", "pca_gmm_online", {}),
        ("pca_gmm_online (MAD)", "pca_gmm_online", {"auto_threshold_mode": "mad"}),
        ("spikeinterface_hybrid", "spikeinterface_hybrid", {}),
    ]

    all_ok = True
    for label, name, kwargs in configs:
        sorter = create_sorter(name, **kwargs)
        sorter.configure(sample_rate_hz=30000.0, thresholds_uv=-50.0, probe_geometry=geometry)
        sorter.calibrate(calib_blocks)
        unit_counts = [len(sorter.get_templates(channel_index=ch)) for ch in range(32)]
        exact_2 = sum(1 for c in unit_counts if c == 2)
        over_2 = sum(1 for c in unit_counts if c > 2)
        under_2 = sum(1 for c in unit_counts if c < 2)
        over_rate = over_2 / 32.0
        if over_rate > 0.10:
            all_ok = False
        tag = "PASS" if over_rate <= 0.10 else "FAIL"
        print(
            f"  [{tag}] {label:25s} | 精确2单元={exact_2:2d}/32 | "
            f"过分裂(>2)={over_2:2d}/32 ({over_rate * 100:4.1f}%) | 欠分裂(<2)={under_2:2d}/32"
        )
    return all_ok


def run_benchmark(channel_counts: tuple[int, ...] = (32, 64), sla_ms: float = 5.0) -> int:
    """运行所有已注册插件在指定通道数下的校准与在线延迟压测。"""
    sorters = list_sorters()
    all_passed = run_cross_block_check()
    all_passed = run_oversplit_check() and all_passed

    for n_ch in channel_counts:
        print(
            f"\n=== {n_ch} 通道基准压测"
            f"（block_size=128 @ 30 kHz, 均值/P95/最大 SLA < {sla_ms:.1f} ms）==="
        )
        geometry, calib_blocks, online_blocks = build_benchmark_dataset(num_channels=n_ch)
        for info in sorters:
            name = info["name"]
            sorter = create_sorter(name)
            sorter.configure(
                sample_rate_hz=30000.0,
                thresholds_uv=-50.0,
                probe_geometry=geometry,
            )

            t0 = time.perf_counter()
            templates = sorter.calibrate(calib_blocks)
            calib_ms = (time.perf_counter() - t0) * 1000.0

            latencies: list[float] = []
            total_snips = 0
            snips_with_feat = 0
            for blk in online_blocks:
                ts0 = time.perf_counter()
                out = sorter.process_block(blk)
                latencies.append((time.perf_counter() - ts0) * 1000.0)
                total_snips += len(out)
                snips_with_feat += sum(1 for s in out if s.feature_coords is not None)

            mean_ms = float(np.mean(latencies))
            p95_ms = float(np.percentile(latencies, 95))
            max_ms = float(np.max(latencies))
            passed = mean_ms < sla_ms and p95_ms < sla_ms and max_ms < sla_ms
            if not passed:
                all_passed = False

            tpl_ok = all(
                tpl.feature_center is not None and "isi_violation_rate" in tpl.extra
                for tpl in templates
            )
            status = "PASS" if passed else "FAIL"
            print(
                f"  [{status}] {name:22s} | 校准={calib_ms:7.1f} ms | "
                f"模板={len(templates):3d} (质量={tpl_ok}) | "
                f"均值={mean_ms:5.3f} ms | P95={p95_ms:5.3f} ms | "
                f"最大={max_ms:5.3f} ms | 片段={total_snips} (含特征={snips_with_feat})"
            )

    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="压测 32/64 通道在线分选延迟、跨块连续性与过分裂率"
    )
    parser.add_argument("--sla-ms", type=float, default=5.0, help="在线单批延迟上限（ms）")
    args = parser.parse_args()
    return run_benchmark(sla_ms=args.sla_ms)


if __name__ == "__main__":
    raise SystemExit(main())
