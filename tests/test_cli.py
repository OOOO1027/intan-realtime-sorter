"""命令行参数、回放样点划界与基准报告的合成数据回归测试。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from intan_realtime_sorter import app
from intan_realtime_sorter.core.types import (
    AcquisitionMetadata,
    SpikeSnippet,
    UnitTemplate,
    WaveformBlock,
)


@pytest.mark.parametrize(
    ("args", "seconds", "channels"),
    [
        ([], 20.0, 32),
        (["--channels", "8", "--seconds", "1.5"], 1.5, 8),
        (["--channels", "8"], 20.0, 8),
        (["--seconds", "1.5"], 1.5, 32),
    ],
)
def test_benchmark_respects_explicit_arguments(monkeypatch, args, seconds, channels):
    run = Mock(return_value=0)
    monkeypatch.setattr(app, "_ensure_utf8_streams", lambda: None)
    monkeypatch.setattr(app, "run_rhd_benchmark", run)
    assert app.main(["--rhd", "synthetic.rhd", "--benchmark", *args]) == 0
    run.assert_called_once_with(
        rhd_path="synthetic.rhd",
        seconds=seconds,
        num_active_channels=channels,
        sorter_name="pca_gmm_online",
    )


def test_mock_defaults(monkeypatch):
    run = Mock(return_value=0)
    monkeypatch.setattr(app, "_ensure_utf8_streams", lambda: None)
    monkeypatch.setattr(app, "run_mock_pipeline", run)
    assert app.main(["--mock"]) == 0
    run.assert_called_once_with(seconds=1.5, num_active_channels=8, sorter_name="pca_gmm_online")


def _block(start, length):
    return WaveformBlock(
        timestamp_start=start,
        sample_rate_hz=30000.0,
        channel_indices=np.array([0, 1], dtype=np.int32),
        samples_uv=np.zeros((2, length), dtype=np.float32),
    )


def test_benchmark_uses_sample_counts_after_timestamp_gap():
    blocks = [_block(0, 64), _block(96, 64), _block(160, 128), _block(288, 128)]
    calib, online = app._benchmark_windows(blocks, calib_samples=150, total_samples=300)
    assert [(b.timestamp_start, b.samples_uv.shape[1]) for b in calib] == [
        (0, 64),
        (96, 64),
        (160, 22),
    ]
    assert [(b.timestamp_start, b.samples_uv.shape[1]) for b in online] == [(182, 106), (288, 44)]
    with pytest.raises(ValueError, match="回放数据不完整"):
        app._benchmark_windows(blocks, calib_samples=150, total_samples=385)


def test_benchmark_reports_distinct_online_isi_and_backend(monkeypatch, capsys):
    source = Mock()
    source.connect.return_value = AcquisitionMetadata(sample_rate_hz=30000.0, num_channels=2)
    source.header = SimpleNamespace(
        version_major=3, version_minor=2, samples_per_block=128, num_data_blocks=8
    )
    source.iter_filtered_blocks.return_value = [_block(0, 512), _block(512, 320), _block(834, 192)]
    monkeypatch.setattr(app, "RHDReplaySource", lambda **kwargs: source)
    sorter = Mock(calibration_backend="builtin_svd_fallback")
    waveform = np.zeros(60, dtype=np.float32)
    sorter.calibrate.return_value = [
        UnitTemplate(0, 1, waveform, extra={"isi_violation_rate": 0.25})
    ]
    sorter.get_templates.return_value = sorter.calibrate.return_value
    # 同一通道 U1 有 3 个间隔（1 次违规），U2 有 2 个间隔（无违规）。
    # 第二通道、未分选 U0、缺口后紧邻的 U1 都不能额外贡献间隔。
    sorter.process_block.side_effect = [
        [
            SpikeSnippet(ts, ch, waveform, uid)
            for ch, uid, times in [
                (0, 1, [600, 700, 800, 801]),
                (0, 2, [620, 720, 820]),
                (1, 1, [802]),
                (0, 0, [805, 806]),
            ]
            for ts in times
        ],
        [SpikeSnippet(835, 0, waveform, 1)],
    ]
    monkeypatch.setattr(app, "create_sorter", lambda _: sorter)
    assert app.run_rhd_benchmark("synthetic.rhd") == 0
    report = capsys.readouterr().out
    assert "校准后端=builtin_svd_fallback" in report
    assert "校准期 ISI 违规率（模板均值）25.00%" in report
    assert "在线 ISI 违规率（< 1.5 ms）20.00%（1/5 个间隔）" in report
    source.disconnect.assert_called_once()

    sorter.calibrate.return_value = []
    sorter.get_templates.return_value = []
    sorter.process_block.side_effect = [[SpikeSnippet(550, 0, waveform, 0)], []]
    assert app.run_rhd_benchmark("synthetic.rhd") == 0
    assert "在线 ISI 违规率（< 1.5 ms）—（无有效间隔）" in capsys.readouterr().out


def test_two_template_check_fails_when_all_units_merge(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_sorters

    sorter = Mock()
    sorter.get_templates.return_value = [object()]
    monkeypatch.setattr(benchmark_sorters, "create_sorter", lambda *args, **kw: sorter)
    monkeypatch.setattr(benchmark_sorters, "build_benchmark_dataset", lambda **kw: (None, [], []))
    assert not benchmark_sorters.run_oversplit_check()
    assert "疑似合并或漏检(<2)=32/32" in capsys.readouterr().out


def test_tail_latency_separates_sampling_budget_from_sla(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_sorters as bench

    sorter = Mock(calibration_backend=None)
    sorter.calibrate.return_value = []
    sorter.process_block.return_value = []
    blocks = [_block(0, 128), _block(128, 128), _block(256, 128)]
    monkeypatch.setattr(bench, "run_cross_block_check", lambda: True)
    monkeypatch.setattr(bench, "run_oversplit_check", lambda: True)
    monkeypatch.setattr(bench, "build_benchmark_dataset", lambda **kw: (None, [], blocks))
    monkeypatch.setattr(bench, "list_sorters", lambda: [{"name": "synthetic"}])
    monkeypatch.setattr(bench, "create_sorter", lambda _: sorter)
    # 模拟在线块分别耗时 1、4.5、6 ms。两块超过采样预算，仅一块超过 5 ms。
    clock = Mock(side_effect=[0, 0.1, 0.1, 0.101, 0.2, 0.2045, 0.3, 0.306])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=clock))
    assert bench.run_benchmark(channel_counts=(2,), online_blocks_count=3) == 1
    report = capsys.readouterr().out
    assert "P99=5.970 ms" in report
    assert "超采样预算=2/3" in report
    assert "未达标=1/3" in report


def test_development_version_matches_metadata_and_lock(monkeypatch, capsys):
    import re

    from intan_realtime_sorter import __version__

    root = Path(__file__).resolve().parents[1]
    for name in ("pyproject.toml", "uv.lock"):
        metadata = (root / name).read_text(encoding="utf-8")
        found = re.search(r'^name = "intan-realtime-sorter"\nversion = "([^"]+)"', metadata, re.M)
        assert found and found[1] == __version__
    monkeypatch.setattr(app, "_ensure_utf8_streams", lambda: None)
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"intan-realtime-sorter {__version__}"


@pytest.mark.parametrize(
    ("args", "source", "count", "grid", "connect"),
    [
        ([], "mock", 16, 16, True),
        (["--channels", "8", "--source", "rhd"], "rhd", 8, 16, True),
        (["--channels", "24", "--rhd", "测试 文件.rhd"], "rhd", 24, 32, True),
        (["--channels", "64", "--source", "rhx", "--no-auto-connect"], "rhx", 64, 64, False),
    ],
)
def test_gui_launch_parameters(monkeypatch, args, source, count, grid, connect):
    main_window = pytest.importorskip("intan_realtime_sorter.ui.main_window")
    launch = Mock(return_value=0)
    monkeypatch.setattr(app, "_ensure_utf8_streams", lambda: None)
    monkeypatch.setattr(main_window, "launch_gui", launch)
    assert app.main(args) == 0
    launch.assert_called_once_with(
        default_source=source,
        default_sorter="pca_gmm_online",
        default_grid_size=grid,
        initial_channel_count=count,
        auto_connect=connect,
        auto_start=False,
        rhd_path="测试 文件.rhd" if "--rhd" in args else None,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--channels", "65"],
        ["--rhd", "demo.rhd", "--source", "rhx"],
        ["--source", "rhx", "--smoke-ui"],
        ["--mock", "--rhd", "demo.rhd"],
        ["--no-auto-connect", "--auto-start"],
        ["--sorter", "unknown"],
    ],
)
def test_invalid_launch_parameters_do_not_open_a_source(monkeypatch, args):
    monkeypatch.setattr(app, "_ensure_utf8_streams", lambda: None)
    with pytest.raises(SystemExit) as exit_info:
        app.main(args)
    assert exit_info.value.code == 2
