"""合成基准报告的可复现性、隐私边界与退出码。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from intan_realtime_sorter import __version__


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_sorters

    return benchmark_sorters


def test_report_keeps_failure_and_reproduction_settings(bench, tmp_path, monkeypatch):
    import threadpoolctl

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "/private/mock-path")
    monkeypatch.setattr(bench.platform, "node", lambda: "private-machine")
    monkeypatch.setattr(
        threadpoolctl,
        "threadpool_info",
        lambda: [{"filepath": "/private/mock-path", "num_threads": 2, "internal_api": "blas"}],
    )
    monkeypatch.setattr(bench, "list_sorters", lambda: [{"name": "threshold_only"}])
    # 为单测只生成 2 个校准块，单元数检查固定不达标，同时保留完整的跨块验证。
    monkeypatch.setattr(bench, "_CALIB_BLOCKS", 2)
    monkeypatch.setattr(bench, "_QUALITY_BLOCKS", 2)
    path = tmp_path / "synthetic.json"
    monkeypatch.setattr(sys, "argv", ["bench", "--json", str(path), "--online-blocks", "2"])
    # 两个通道规模都模拟 1、6 ms 的在线耗时。
    clock = iter([0, 0.1, 0.1, 0.101, 0.2, 0.206] * 2)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=clock.__next__))
    assert bench.main() == 1
    text = path.read_text(encoding="utf-8")
    assert "private" not in text and str(tmp_path) not in text
    report = json.loads(text)
    assert report["schema_version"] == 1 and report["app_version"] == __version__
    assert report["passed"] is False
    env = report["environment"]
    assert env["thread_limits"]["OMP_NUM_THREADS"] == 2
    assert env["thread_pools"][0]["num_threads"] == 2
    assert env["packages"]["numpy"] == np.__version__
    data = report["synthetic"]
    assert data["seed"] == 42 and data["threshold_uv"] == -50
    assert data["online_duration_s"] == pytest.approx(2 * 128 / 30000)
    assert data["calibration_duration_s"] == data["online_duration_s"]
    assert report["cross_block"]["seed"] == 7
    assert report["cross_block"]["results"][0]["chunk_count"] == 128
    quality = report["two_templates"]["results"]
    assert len(quality) == 3 and all(r["under_two"] == 32 for r in quality)
    assert quality[1]["overrides"] == {"auto_threshold_mode": "mad"}
    assert [r["channels"] for r in report["timings"]] == [32, 64]
    for row in report["timings"]:
        assert row["passed"] is False and row["missed_sla"] == row["over_budget"] == 1
        assert row["p99_ms"] == pytest.approx(5.95)
        assert row["max_ms"] == pytest.approx(6.0)


def test_generator_and_registered_defaults(bench):
    left = bench.build_benchmark_dataset(8, num_calib_blocks=1, num_online_blocks=2)
    right = bench.build_benchmark_dataset(8, num_calib_blocks=1, num_online_blocks=2)
    assert left[0].group_ids.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    np.testing.assert_array_equal(left[0].positions_um[[1, 4]], [[20, 0], [0, 50]])
    for a, b in zip(left[1] + left[2], right[1] + right[2]):
        np.testing.assert_array_equal(a.samples_uv, b.samples_uv)
    defaults = bench._plugin_defaults("spatial_pca_gmm")
    assert defaults["auto_threshold_mode"] == "manual"
    assert defaults["reject_coincident_artifacts"] is True
