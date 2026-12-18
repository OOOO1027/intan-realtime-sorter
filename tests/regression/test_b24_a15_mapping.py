"""Exercise electrode identity, actual joint detections and per-epoch exports."""

import csv
from hashlib import sha256
from pathlib import Path

import pytest
from test_b01_b25_ui import MainWindow, QFileDialog, QLabel, _block, _display, _peak

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import AcquisitionMetadata

pytest_plugins = ("test_b01_b25_ui",)

_HEADER = (
    "原生通道名,器件,版号,丝号,触点编号,x,y,"
    "是否中心绝缘,点径或环宽,材料,共用线编号,并线关系,来源"
)


def _map(folder: Path, device: str = "样件甲") -> Path:
    path = folder / "构型.csv"
    path.write_text(
        _HEADER + "\n"
        "A-003,样件乙,V2,03,04,3,4,否,12,金,,,合成\n"
        f"A-000,{device},V1,01,02,0,0,是,8,铂,L1,A-006,接线图甲\n"
        "A-001,样件丙,V3,07,05,200,0,否,12,金,,,合成\n"
        "A-006,样件丁,V4,08,06,500,0,是,8,铂,L1,,合成\n",
        encoding="utf-8-sig",
    )
    return path


def _load(w: MainWindow, path: Path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(path), ""))
        actions = [a for a in w.prep_btn.menu().actions() if "导入构型" in a.text()]
        assert actions, "预处理菜单缺少构型表导入入口"
        actions[0].trigger()
    _display(w)


def _labels(panel: object) -> str:
    return " ".join(x.text() for x in panel.findChildren(QLabel) if x.isVisible())


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_b24_unknown_before_import(window: MainWindow, tmp_path: Path) -> None:
    """An acquisition name must not be mistaken for a mapped contact."""
    w = window
    w.worker.switch_sorter("online_gmm_multichannel")
    w.state.commit_batch([_block([0])], [], [], None, {})
    report = w.state.statistics_copy()
    assert report.epochs[0].grouping == "按编号相邻假定"
    row = _read(export_session_bundle(tmp_path, report) / "channels.csv")[0]
    assert row["native_name"] == "A-000"
    assert all(row.get(k) == "未知" for k in [*_HEADER.split(","), "map_sha256"])
    w._open_snaps(0)
    w._open_channel_detail(0)
    for panel in (w.snaps_panel, w._detail_dialogs[0]):
        assert _labels(panel).count("未知") >= 13


def test_b24_views_are_independent(window: MainWindow, tmp_path: Path) -> None:
    """The focused Snaps channel and the open detail each resolve their own wiring."""
    w = window
    w._open_snaps(6)
    w._open_channel_detail(0)
    _load(w, _map(tmp_path))
    detail = _labels(w._detail_dialogs[0])
    snaps = _labels(w.snaps_panel)
    for field in _HEADER.split(","):
        assert field in detail and field in snaps
    for value in ("样件甲", "V1", "01", "02", "是", "铂", "L1", "A-006", "接线图甲"):
        assert value in detail
    assert "样件丁" in snaps and "A-000" in snaps and "样件甲" not in snaps
    w._open_snaps(2)
    assert _labels(w.snaps_panel).count("未知") >= 13


@pytest.mark.parametrize("model", ["online_gmm_multichannel", "spatial_pca_gmm"])
def test_a15_detect_by_map(window: MainWindow, tmp_path: Path, model: str) -> None:
    """A distant consecutive electrode survives, a linked and a close electrode merge."""
    w = window
    w.worker.switch_sorter(model)
    _load(w, _map(tmp_path))
    w.worker.set_global_threshold(-55)
    block = _block([0, 1, 2, 3, 6], n=512)
    block.samples_uv.fill(0)
    block.samples_uv[:, 120] = [-120, -110, -90, -180, -155]
    peaks = w.worker._sorter.process_block(block)
    assert sorted(p.channel_index for p in peaks) == [1, 2, 3]
    assert len(w.worker._single.process_block(block)) == 5


def test_a15_joint_scope_and_history(window: MainWindow, tmp_path: Path) -> None:
    """Shared units, coverage and independent comparisons follow the same map."""
    w = window
    _load(w, _map(tmp_path))
    w.worker.switch_sorter("online_kmeans_multichannel")
    s = w.state
    peaks = [_peak(150, 0), _peak(250, 6), _peak(300, 1)]
    s.commit_batch([_block([0, 1, 3, 6])], peaks, [], None, {}, single=peaks)
    s.set_active_channels([1, 3, 6])
    epoch = s.statistics_copy().epochs[0]
    assert epoch.grouping == "构型映射表"
    assert epoch.active_groups == 2
    assert [u.n_spikes for u in epoch.units_by_channel[3]] == [2]
    assert epoch.units_by_channel[6] == epoch.units_by_channel[0]
    assert [u.n_spikes for u in epoch.units_by_channel[1]] == [1]
    assert 2 not in epoch.units_by_channel
    assert epoch.units_by_channel[0][0].local_rate_hz == 2
    assert len(epoch.single_units) == 3
    export_session_bundle(tmp_path, s.statistics_copy())
    assert len(_read(tmp_path / "single_events.csv")) == 3
    assert len(_read(tmp_path / "single_units.csv")) == 3


def test_b24_export_pins_map_per_epoch(window: MainWindow, tmp_path: Path) -> None:
    """Changing the file, loading another version or removing it cannot rewrite history."""
    w = window
    first = _map(tmp_path)
    first_hash = sha256(first.read_bytes()).hexdigest()
    _load(w, first)
    w.state.commit_batch([_block([0])], [], [], None, {})
    second = _map(tmp_path, "改版")
    second_hash = sha256(second.read_bytes()).hexdigest()
    _load(w, second)
    w.state.commit_batch([_block([0], 30000)], [], [], None, {})
    second.write_text("改坏的表", encoding="utf-8")
    with pytest.raises(ValueError, match="缺列"):
        w.worker.set_channel_map(second)
    assert len(w.state.statistics_copy().epochs) == 2
    w.worker.set_channel_map(None)
    w.state.commit_batch([_block([0], 60000)], [], [], None, {})
    export_session_bundle(tmp_path, w.state.statistics_copy())
    rows = _read(tmp_path / "channels.csv")
    assert [(r["器件"], r["map_sha256"]) for r in rows if r["native_name"] == "A-000"] == [
        ("样件甲", first_hash), ("改版", second_hash), ("未知", "未知")
    ]
    assert rows[0]["触点编号"] == "02" and rows[0]["并线关系"] == "A-006"
    assert rows[2]["器件"] == "未知" and rows[2]["map_sha256"] == first_hash


def test_b24_placeholder_is_not_a_native_name(window: MainWindow, tmp_path: Path) -> None:
    """A source without a channel table must not inherit identities from placeholder labels."""
    w = window
    _load(w, _map(tmp_path))
    w.worker._publish_source(AcquisitionMetadata(30000, 4), [0, 1, 2, 3])
    sorter = w.worker.switch_sorter("online_gmm_multichannel")
    assert sorter._resolve_group(0)[1] == [0]
    w._open_snaps(0)
    assert "样件甲" not in _labels(w.snaps_panel)
    assert _labels(w.snaps_panel).count("未知") >= 13


def test_a15_crowded_group_reserves_parallel_link(window: MainWindow, tmp_path: Path) -> None:
    """An earlier neighbour cannot consume one end of a distant parallel pair."""
    path = tmp_path / "密集.csv"
    path.write_text(
        _HEADER + "\n" + "".join(
            f"A-{i:03},件,V1,1,{i},{x},0,是,5,银,,{link},合成\n"
            for i, (x, link) in enumerate([
                (10, ""), (0, "A-005"), (5, ""), (25, ""), (31, ""), (300, "")
            ])
        ),
        encoding="utf-8",
    )
    _load(window, path)
    model = window.worker.switch_sorter("online_gmm_multichannel")
    assert model._resolve_group(1)[1] == [0, 1, 2, 5]
    assert model._resolve_group(4)[1] == [3, 4]
    assert model._resolve_group(6)[1] == [6]
    window.worker.set_channel_map(None)
    assert window.worker._sorter._resolve_group(1)[1] == [0, 1, 2, 3]
