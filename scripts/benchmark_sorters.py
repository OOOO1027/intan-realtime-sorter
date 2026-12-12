"""32 / 64 通道在线分选延迟、跨块连续性（128 相位）与两模板单元数检查。"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from intan_realtime_sorter import __version__
from intan_realtime_sorter.core.types import ProbeGeometry, WaveformBlock
from intan_realtime_sorter.io.mock_source import _build_synthetic_templates
from intan_realtime_sorter.sorting import create_sorter, get_sorter_class, list_sorters

_RATE_HZ = 30000.0
_THRESHOLD_UV = -50.0
_BLOCK_SIZE = 128
_CALIB_BLOCKS = 360
_QUALITY_BLOCKS = 420
_MIN_EXACT_RATIO = 0.90
_CROSS_STRIDE = 257
_SEED = 42
_CROSS_SEED = 7
_SPIKE_PROBABILITY = 0.14
_NOISE_STD_UV = 8.0
_AMPLITUDE_SCALE = (0.92, 1.08)
_GROUP_SIZE = 4
_X_STEP_UM, _Y_STEP_UM = 20.0, 50.0


def _environment() -> dict:
    # scikit-learn 已依赖 threadpoolctl。只记录数值线程配置，避免导出库路径或主机名。
    from threadpoolctl import threadpool_info

    thread_keys = (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    )
    return {
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        "thread_limits": {
            k: int(os.environ[k]) for k in thread_keys if os.environ.get(k, "").isdecimal()
        },
        "thread_pools": [
            {k: pool.get(k) for k in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
        ],
    }


def _plugin_defaults(name: str) -> dict:
    """提取注册插件的标量构造参数，不导出模型对象、回调或加载路径。"""
    return {
        key: p.default
        for key, p in inspect.signature(get_sorter_class(name)).parameters.items()
        if p.default is None
        or isinstance(p.default, (bool, float, int))
        or (key == "auto_threshold_mode" and p.default in ("manual", "mad", "rms"))
    }


def build_benchmark_dataset(
    num_channels: int,
    num_calib_blocks: int = _CALIB_BLOCKS,
    num_online_blocks: int = 200,
    block_size: int = _BLOCK_SIZE,
    sample_rate_hz: float = _RATE_HZ,
    spike_prob_per_block: float = _SPIKE_PROBABILITY,
    seed: int = _SEED,
) -> tuple[ProbeGeometry, list[WaveformBlock], list[WaveformBlock]]:
    """生成带探针空间分组信息的合成校准与在线压测数据块。"""
    rng = np.random.default_rng(seed)
    t1, t2 = _build_synthetic_templates(rng)

    ch_indices = np.arange(num_channels, dtype=np.int32)
    group_ids = (ch_indices // _GROUP_SIZE).astype(np.int32)
    positions = np.column_stack(
        [
            (ch_indices % _GROUP_SIZE) * _X_STEP_UM,
            (ch_indices // _GROUP_SIZE) * _Y_STEP_UM,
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
            samples = rng.normal(0.0, _NOISE_STD_UV, size=(num_channels, block_size)).astype(
                np.float32
            )
            firing_mask = rng.random(size=num_channels) < spike_prob_per_block
            for row_idx in np.nonzero(firing_mask)[0].tolist():
                tpl = t1 if (rng.random() < 0.5) else t2
                amp = float(rng.uniform(*_AMPLITUDE_SCALE))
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


def run_cross_block_check(
    chunk_size: int = _BLOCK_SIZE, *, results: list[dict] | None = None
) -> bool:
    """验证 128 个块内相位的脉冲在整段输入与 128 点分块流式输入下检出完全一致。"""
    print(f"\n=== 跨块边界连续性检验（128 个相位置，整段 vs {chunk_size} 点分块）===")
    rng = np.random.default_rng(_CROSS_SEED)
    t1, _ = _build_synthetic_templates(rng)

    # 步长 257 与 128 互素，确保 128 个脉冲峰值精确落遍 mod 128 的全部 [0..127] 相位
    stride = _CROSS_STRIDE
    total_len = ((200 + 128 * stride + 256 + chunk_size - 1) // chunk_size) * chunk_size
    trace = np.zeros((1, total_len), dtype=np.float32)
    for k in range(128):
        peak_pos = 200 + k * stride
        trace[0, peak_pos - 20 : peak_pos + 40] += t1

    ch = np.array([0], dtype=np.int32)
    whole_blk = WaveformBlock(
        timestamp_start=0,
        sample_rate_hz=_RATE_HZ,
        channel_indices=ch,
        samples_uv=trace.copy(),
    )
    chunk_blks = [
        WaveformBlock(
            timestamp_start=start,
            sample_rate_hz=_RATE_HZ,
            channel_indices=ch.copy(),
            samples_uv=trace[:, start : start + chunk_size].copy(),
        )
        for start in range(0, total_len, chunk_size)
    ]

    all_ok = True
    for info in list_sorters():
        name = info["name"]
        s_whole = create_sorter(name)
        s_whole.configure(sample_rate_hz=_RATE_HZ, thresholds_uv=_THRESHOLD_UV)
        ts_whole = [s.timestamp for s in s_whole.process_block(whole_blk)]

        s_chunk = create_sorter(name)
        s_chunk.configure(sample_rate_hz=_RATE_HZ, thresholds_uv=_THRESHOLD_UV)
        ts_chunk: list[int] = []
        for blk in chunk_blks:
            ts_chunk.extend(s.timestamp for s in s_chunk.process_block(blk))

        matched = len(ts_whole) == 128 and ts_whole == ts_chunk
        if results is not None:
            results.append(
                {
                    "sorter": name,
                    "whole_count": len(ts_whole),
                    "chunk_count": len(ts_chunk),
                    "timestamps_equal": ts_whole == ts_chunk,
                    "passed": matched,
                }
            )
        if not matched:
            all_ok = False
        tag = "PASS" if matched else "FAIL"
        print(
            f"  [{tag}] {name:22s} | 整段检出={len(ts_whole):3d}/128 | "
            f"分块检出={len(ts_chunk):3d}/128 | 时间戳完全一致={ts_whole == ts_chunk}"
        )
    return all_ok


def run_oversplit_check(*, results: list[dict] | None = None) -> bool:
    """同时约束单元数过多和过少的通道，仅检查数量，不代表分类准确率。"""
    print("\n=== 32 通道两模板单元数检查（至少 90% 的通道检出 2 个单元）===")
    geometry, calib_blocks, _ = build_benchmark_dataset(
        num_channels=32, num_calib_blocks=_QUALITY_BLOCKS
    )
    configs = [
        ("pca_gmm_online (manual)", "pca_gmm_online", {}),
        ("pca_gmm_online (MAD)", "pca_gmm_online", {"auto_threshold_mode": "mad"}),
        ("spikeinterface_hybrid", "spikeinterface_hybrid", {}),
    ]

    all_ok = True
    for label, name, kwargs in configs:
        sorter = create_sorter(name, **kwargs)
        sorter.configure(
            sample_rate_hz=_RATE_HZ, thresholds_uv=_THRESHOLD_UV, probe_geometry=geometry
        )
        sorter.calibrate(calib_blocks)
        unit_counts = [len(sorter.get_templates(channel_index=ch)) for ch in range(32)]
        exact_2 = sum(1 for c in unit_counts if c == 2)
        over_2 = sum(1 for c in unit_counts if c > 2)
        under_2 = sum(1 for c in unit_counts if c < 2)
        over_rate = over_2 / 32.0
        passed = exact_2 / len(unit_counts) >= _MIN_EXACT_RATIO
        if results is not None:
            results.append(
                {
                    "sorter": name,
                    "overrides": kwargs,
                    "exact_two": exact_2,
                    "over_two": over_2,
                    "under_two": under_2,
                    "passed": passed,
                }
            )
        all_ok &= passed
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [{tag}] {label:25s} | 精确2单元={exact_2:2d}/32 | "
            f"过分裂(>2)={over_2:2d}/32 ({over_rate * 100:4.1f}%) | "
            f"疑似合并或漏检(<2)={under_2:2d}/32"
        )
    return all_ok


def run_benchmark(
    channel_counts: tuple[int, ...] = (32, 64),
    sla_ms: float = 5.0,
    online_blocks_count: int = 200,
    *,
    json_path: Path | None = None,
) -> int:
    """运行所有已注册插件在指定通道数下的校准与在线延迟压测。"""
    sorters = list_sorters()
    cross_block: list[dict] = []
    two_templates: list[dict] = []
    timings: list[dict] = []
    if json_path is None:
        all_passed = run_cross_block_check()
        all_passed = run_oversplit_check() and all_passed
    else:
        all_passed = run_cross_block_check(results=cross_block)
        all_passed = run_oversplit_check(results=two_templates) and all_passed

    for n_ch in channel_counts:
        geometry, calib_blocks, online_blocks = build_benchmark_dataset(
            num_channels=n_ch, num_online_blocks=online_blocks_count
        )
        first = online_blocks[0]
        block_ms = first.samples_uv.shape[1] * 1000.0 / first.sample_rate_hz
        print(
            f"\n=== {n_ch} 通道基准压测"
            f"（仅计 process_block，共 {len(online_blocks)} 块，"
            f"通过标准为最大耗时 < {sla_ms:g} ms，单块采样预算 {block_ms:.3f} ms）==="
        )
        for info in sorters:
            name = info["name"]
            sorter = create_sorter(name)
            sorter.configure(
                sample_rate_hz=_RATE_HZ,
                thresholds_uv=_THRESHOLD_UV,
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
            p95_ms, p99_ms = np.percentile(latencies, [95, 99])
            max_ms = float(np.max(latencies))
            missed_budget = sum(ms > block_ms for ms in latencies)
            missed_sla = sum(ms >= sla_ms for ms in latencies)
            passed = max_ms < sla_ms
            if not passed:
                all_passed = False

            complete = sum(
                tpl.feature_center is not None and "isi_violation_rate" in tpl.extra
                for tpl in templates
            )
            backend = getattr(sorter, "calibration_backend", None)
            if json_path is not None:
                timings.append(
                    {
                        "channels": n_ch,
                        "sorter": name,
                        "calibration_backend": backend,
                        "calibration_ms": calib_ms,
                        "templates": len(templates),
                        "templates_with_features_and_isi": complete,
                        "snippets": total_snips,
                        "snippets_with_features": snips_with_feat,
                        "online_blocks": len(latencies),
                        "block_budget_ms": block_ms,
                        "mean_ms": mean_ms,
                        "p95_ms": float(p95_ms),
                        "p99_ms": float(p99_ms),
                        "max_ms": max_ms,
                        "over_budget": missed_budget,
                        "missed_sla": missed_sla,
                        "passed": passed,
                    }
                )
            backend_text = f" | 后端={backend}" if backend else ""
            status = "PASS" if passed else "FAIL"
            print(
                f"  [{status}] {name:22s} | 校准={calib_ms:7.1f} ms | "
                f"模板={len(templates):3d} (含特征中心和 ISI={complete}) | "
                f"均值={mean_ms:5.3f} ms | P95={p95_ms:5.3f} ms | "
                f"P99={p99_ms:5.3f} ms | 最大={max_ms:5.3f} ms | "
                f"超采样预算={missed_budget}/{len(latencies)} | "
                f"未达标={missed_sla}/{len(latencies)} | "
                f"片段={total_snips} (含特征={snips_with_feat}){backend_text}"
            )

    if json_path is not None:
        # 在全部计时结束后生成报告。未达标也保留原始结果，退出码仍为 1。
        report = {
            "schema_version": 1,
            "app_version": __version__,
            "environment": _environment(),
            "synthetic": {
                "seed": _SEED,
                "sample_rate_hz": _RATE_HZ,
                "block_size": _BLOCK_SIZE,
                "threshold_uv": _THRESHOLD_UV,
                "noise_std_uv": _NOISE_STD_UV,
                "spike_probability_per_block": _SPIKE_PROBABILITY,
                "amplitude_scale": _AMPLITUDE_SCALE,
                "channels_per_group": _GROUP_SIZE,
                "x_step_um": _X_STEP_UM,
                "y_step_um": _Y_STEP_UM,
                "calibration_blocks": _CALIB_BLOCKS,
                "calibration_duration_s": _CALIB_BLOCKS * _BLOCK_SIZE / _RATE_HZ,
                "online_duration_s": online_blocks_count * _BLOCK_SIZE / _RATE_HZ,
            },
            "plugin_defaults": {s["name"]: _plugin_defaults(s["name"]) for s in sorters},
            "cross_block": {
                "seed": _CROSS_SEED,
                "channels": 1,
                "noise_std_uv": 0,
                "phases": 128,
                "stride_samples": _CROSS_STRIDE,
                "results": cross_block,
            },
            "two_templates": {
                "channels": 32,
                "calibration_blocks": _QUALITY_BLOCKS,
                "calibration_duration_s": _QUALITY_BLOCKS * _BLOCK_SIZE / _RATE_HZ,
                "min_exact_ratio": _MIN_EXACT_RATIO,
                "results": two_templates,
            },
            "sla_ms": sla_ms,
            "timings": timings,
            "passed": all_passed,
        }
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="压测 32/64 通道在线分选延迟、跨块连续性与单元数")
    parser.add_argument("--sla-ms", type=float, default=5.0, help="在线单块分选耗时上限（ms）")
    parser.add_argument("--online-blocks", type=int, default=200, help="每项测试在线块数")
    parser.add_argument("--json", type=Path, metavar="PATH", help="另存可复现的 JSON 报告")
    args = parser.parse_args()
    if args.online_blocks < 1 or not np.isfinite(args.sla_ms) or args.sla_ms <= 0:
        parser.error("--online-blocks 和 --sla-ms 必须为有限正数")
    if args.json and args.json.exists() and args.json.suffix.lower() != ".json":
        parser.error("拒绝覆盖已有的非 JSON 文件")
    try:
        return run_benchmark(
            sla_ms=args.sla_ms, online_blocks_count=args.online_blocks, json_path=args.json
        )
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
