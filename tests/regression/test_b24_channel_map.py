"""B-24 / A-15: physical identity must come from the supplied wiring table."""

import csv
import hashlib
import io
from pathlib import Path

import pytest

from intan_realtime_sorter.core.channel_map import ChannelMap, write_channel_map

HEADER = (
    "原生通道名,器件,版号,丝号,触点编号,x,y,是否中心绝缘,"
    "点径或环宽,材料,共用线编号,并线关系,来源"
)
DATA = (
    'A-000,甲,V1,01,08,0,0,是,12,金,L1,B-002,"合成,图纸"\n'
    "A-001,甲,V1,01,09,100,0,否,8,铂,,,合成\n"
    "B-002,甲,V1,02,10,200,0,否,8,铂,L1,,合成\n"
    "A-003,甲,V1,03,11,3,4,否,8,铂,,,合成\n"
)
NAMES = {3: "A-003", 0: "A-000", 1: "A-001", 2: "B-002", 4: "A-004"}


def _table(tmp_path: Path, data: str = DATA, header: str = HEADER) -> Path:
    path = tmp_path / "构型.csv"
    path.write_bytes((header + "\n" + data).encode("utf-8-sig"))
    return path


def test_no_map_marks_identity_unknown_and_groups_by_number() -> None:
    """An absent map must never turn a port or an array offset into a position."""
    table = ChannelMap()
    for name in ("A-000", "Z-123"):
        assert table.lookup(name) == dict.fromkeys(HEADER.split(","), "未知")
    assert table.version == "未知"
    result = table.neighbors(3, NAMES, radius_um=5)
    assert result.grouping == "按编号相邻假定"
    assert result.indices == (0, 1, 2)
    assert table.neighbors(4, NAMES, radius_um=5).indices == ()


def test_geometry_and_parallel_wires_override_numbering(tmp_path: Path) -> None:
    """A 3-4-5 triangle includes the boundary, and a distant wire works both ways."""
    table = ChannelMap(_table(tmp_path))
    result = table.neighbors(0, NAMES, radius_um=5)
    assert result.grouping == "构型映射表"
    assert result.indices == (2, 3)
    assert table.neighbors(0, NAMES, radius_um=4.99).indices == (2,)
    assert table.lookup("B-002")["并线关系"] == "A-000"
    assert table.neighbors(2, NAMES, radius_um=0).indices == (0,)
    assert table.neighbors(1, NAMES, radius_um=5).indices == ()
    assert table.neighbors(3, {3: "A-003", 8: "a-000"}, radius_um=5).indices == (8,)


def test_partial_map_never_guesses_missing_channels(tmp_path: Path) -> None:
    """An unmapped input and candidate both stay outside physical groups."""
    table = ChannelMap(_table(tmp_path))
    assert table.lookup("A-004") == dict.fromkeys(HEADER.split(","), "未知")
    result = table.neighbors(4, {**NAMES, 5: "A-005"}, radius_um=500)
    assert result.indices == ()
    assert result.grouping == "未知"
    assert table.neighbors(0, NAMES, radius_um=500).indices == (1, 2, 3)


@pytest.mark.parametrize("radius", [-1, float("inf"), float("nan")])
def test_invalid_distance(tmp_path: Path, radius: float) -> None:
    """An invalid radius must not quietly merge or separate all channels."""
    with pytest.raises(ValueError, match="radius_um"):
        ChannelMap(_table(tmp_path)).neighbors(0, NAMES, radius_um=radius)


@pytest.mark.parametrize(
    ("header", "data", "message"),
    [
        (HEADER.removesuffix(",来源"), DATA, "缺.*来源"),
        (HEADER + ",器件", DATA, "重复.*器件"),
        (HEADER, DATA.replace("A-001", " a-000 "), "3.*重复.*a-000"),
        (HEADER, DATA.replace("A-001", ""), "3.*原生通道名"),
        (HEADER, DATA.replace("100,0", "远,0"), "3.*x.*远"),
        (HEADER, DATA.replace("3,4", "3,NaN"), "5.*y.*NaN"),
        (HEADER, DATA.replace("3,4", "inf,4"), "5.*x.*inf"),
        (HEADER, DATA.replace("100,0", "100,"), "3.*y"),
        (HEADER, DATA.replace("B-002,", "B-002;A-999,", 1), "2.*并线.*A-999"),
        (HEADER, DATA.replace("合成\n", "合成,多余\n"), "3.*列"),
        (HEADER, DATA.replace(",,,合成", ",,合成"), "3.*列"),
        (HEADER, DATA.replace("B-002,", "A-000,", 1), "2.*并线.*自身"),
        (HEADER, DATA + '"A-007', "CSV"),
        (HEADER, "", "数据"),
    ],
)
def test_invalid_csv(tmp_path: Path, header: str, data: str, message: str) -> None:
    """Report the offending field or reference instead of skipping a bad record."""
    with pytest.raises(ValueError, match=message):
        ChannelMap(_table(tmp_path, data, header))


def test_file_version_tracks_exact_bytes(tmp_path: Path) -> None:
    """The stored digest must describe the bytes actually parsed, including the BOM."""
    path = _table(tmp_path)
    original = ChannelMap(path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes().replace(b"V1", b"V2"))
    updated = ChannelMap(path)
    assert original.version == expected
    assert updated.version == hashlib.sha256(path.read_bytes()).hexdigest() != expected
    assert original.lookup("A-000")["版号"] == "V1"
    assert updated.lookup("A-000")["版号"] == "V2"


def test_write_and_read_all_columns(tmp_path: Path) -> None:
    """Preserve text IDs, quoted commas, multiple references and optional metadata."""
    rows = list(csv.DictReader(io.StringIO(HEADER + "\n" + DATA)))
    rows[0]["并线关系"] = "B-002;A-001"
    path = tmp_path / "新表.csv"
    write_channel_map(path, rows)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream)) == rows
    table = ChannelMap(path)
    assert table.lookup("A-000") == rows[0]
    assert table.lookup("A-003")["共用线编号"] == "未知"
    assert table.neighbors(0, NAMES, radius_um=0).indices == (1, 2)


def test_invalid_write_preserves_previous_file(tmp_path: Path) -> None:
    """Validate all references before replacing a good file."""
    path = _table(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="并线.*B-002"):
        write_channel_map(path, [ChannelMap(path).lookup("A-000")])
    assert path.read_bytes() == before


def test_missing_column_on_write(tmp_path: Path) -> None:
    """A missing key must not silently become an empty CSV field."""
    row = next(csv.DictReader(io.StringIO(HEADER + "\n" + DATA)))
    del row["材料"]
    with pytest.raises(ValueError, match="缺.*材料"):
        write_channel_map(tmp_path / "bad.csv", [row])
