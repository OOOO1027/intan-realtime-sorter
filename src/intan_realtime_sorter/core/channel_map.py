"""Optional electrode metadata and adjacency by native Intan channel name."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .types import AcquisitionMetadata, ProbeGeometry

SPATIAL_RADIUS_UM = 75.0
MAP_COLUMNS = (
    "原生通道名", "器件", "版号", "丝号", "触点编号", "x", "y",
    "是否中心绝缘", "点径或环宽", "材料", "共用线编号", "并线关系", "来源",
)
_UNKNOWN = "未知"


@dataclass(frozen=True)
class ChannelLayout:
    """Keep identity and joint membership together across source and epoch changes."""

    version: str = _UNKNOWN
    rows: tuple[tuple[str, ...], ...] = ()
    groups: tuple[tuple[int, ...], ...] = ()

    def fields(self, index: int) -> tuple[str, ...]:
        """Return values in CSV column order without deriving names from indices."""
        return self.rows[index] if 0 <= index < len(self.rows) else (_UNKNOWN,) * len(MAP_COLUMNS)

    def members(self, index: int, count: int) -> tuple[int, ...]:
        """Return the same non-overlapping neighbourhood as the spatial model."""
        if self.groups:
            return self.groups[index]
        start = index // 4 * 4
        return tuple(range(start, min(start + 4, count)))

    def geometry(self) -> ProbeGeometry | None:
        """Pass explicit group IDs, including singleton rows with unknown positions."""
        if not self.groups:
            return None
        positions = np.full((len(self.rows), 2), np.nan, dtype=np.float32)
        x, y = MAP_COLUMNS.index("x"), MAP_COLUMNS.index("y")
        for i, row in enumerate(self.rows):
            if row[0] != _UNKNOWN:
                positions[i] = (float(row[x]), float(row[y]))
        return ProbeGeometry(
            np.arange(len(self.rows), dtype=np.int32), positions,
            np.array([group[0] for group in self.groups], dtype=np.int32),
        )


class Neighbors(NamedTuple):
    """Adjacent acquisition indices (excluding the query) and their grouping basis."""

    indices: tuple[int, ...]
    grouping: str


def _check_columns(columns: list[str], line: int) -> None:
    for field in MAP_COLUMNS:
        if field not in columns:
            raise ValueError(f"第 {line} 行缺列：{field}")
    for field in columns:
        if field not in MAP_COLUMNS:
            raise ValueError(f"第 {line} 行多余列：{field}")
        if columns.count(field) > 1:
            raise ValueError(f"第 {line} 行重复列：{field}")


def _coordinate(value: str, axis: str, line: int) -> float:
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"第 {line} 行 {axis} 坐标必须是有限数值，收到 {value!r}")
    return number


class ChannelMap:
    """Load one CSV snapshot, or use ChannelMap() for an unconfigured session."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._rows: dict[str, dict[str, str]] = {}
        self._positions: dict[str, tuple[float, float]] = {}
        self._links: dict[str, dict[str, None]] = {}
        self.version = _UNKNOWN
        if path is not None:
            data = Path(path).read_bytes()
            self._parse(data)
            self.version = hashlib.sha256(data).hexdigest()

    def _parse(self, data: bytes) -> None:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        references: list[tuple[int, str, str]] = []
        try:
            header = [field.strip() for field in next(reader, [])]
            _check_columns(header, 1)
            for values in reader:
                line = reader.line_num
                if len(values) != len(header):
                    raise ValueError(f"第 {line} 行应有 {len(header)} 列，收到 {len(values)} 列")
                row = dict(zip(header, (value.strip() for value in values)))
                name = row["原生通道名"]
                key = name.casefold()
                if not name or name == _UNKNOWN:
                    raise ValueError(f"第 {line} 行缺少原生通道名")
                if key in self._rows:
                    raise ValueError(f"第 {line} 行重复原生通道名：{name}")
                self._rows[key] = row
                self._positions[key] = (
                    _coordinate(row["x"], "x", line),
                    _coordinate(row["y"], "y", line),
                )
                self._links[key] = {}
                if row["并线关系"] not in ("", _UNKNOWN):
                    for target in row["并线关系"].split(";"):
                        references.append((line, key, target.strip()))
        except csv.Error as exc:
            raise ValueError(f"第 {reader.line_num} 行 CSV 格式错误：{exc}") from exc
        if not self._rows:
            raise ValueError("映射表没有数据行")

        # 允许引用后面的行，一侧登记即可双向查询。
        for line, key, target in references:
            other = target.casefold()
            if other not in self._rows:
                raise ValueError(f"第 {line} 行并线引用的通道不存在：{target!r}")
            if other == key:
                raise ValueError(f"第 {line} 行并线引用自身：{target}")
            self._links[key][other] = None
        # 保留本行填写的顺序，再补上只在对端登记的并线。
        for _, key, target in references:
            self._links[target.casefold()][key] = None

    def lookup(self, native_name: str) -> dict[str, str]:
        """Return all display fields, including reverse links and explicit unknowns."""
        key = native_name.strip().casefold()
        row = self._rows.get(key)
        if row is None:
            return dict.fromkeys(MAP_COLUMNS, _UNKNOWN)
        result = {field: value or _UNKNOWN for field, value in row.items()}
        if self._links[key]:
            result["并线关系"] = ";".join(
                self._rows[other]["原生通道名"] for other in self._links[key]
            )
        return result

    def bind(self, metadata: AcquisitionMetadata) -> ChannelLayout:
        """Resolve only source-supplied names and reserve linked contacts before proximity."""
        if not self._rows:
            return ChannelLayout()
        names = {c.channel_index: c.native_name.strip().casefold() for c in metadata.channels}
        rows = []
        groups = [(i,) for i in range(metadata.num_channels)]
        for i in range(metadata.num_channels):
            record = self.lookup(names.get(i, ""))
            rows.append(tuple(record[k] for k in MAP_COLUMNS))

        # 用全阵列固定分组。观察范围改变时，保留同一模型的输入槽位和组号。
        remaining = {
            c.channel_index: names[c.channel_index] for c in metadata.channels
            if c.enabled and names[c.channel_index] in self._rows
        }
        available = set(remaining.values())
        linked = {i for i, key in remaining.items() if available.intersection(self._links[key])}
        for i in sorted(remaining, key=lambda ch: (ch not in linked, ch)):
            if i not in remaining:
                continue
            key = names[i]
            links = self._links[key]
            adjacent = self.neighbors(i, remaining, radius_um=SPATIAL_RADIUS_UM).indices
            # 先并线，再按到当前道的距离取最近的道。不抢占另一组的并线端点。
            candidates = (j for j in adjacent if names[j] in links or j not in linked)
            peers = sorted(candidates, key=lambda j: (
                names[j] not in links, math.dist(self._positions[key], self._positions[names[j]]), j
            ))
            members = tuple(sorted([i, *peers[:3]]))
            for ch in members:
                groups[ch] = members
                del remaining[ch]
        return ChannelLayout(self.version, tuple(rows), tuple(groups))

    def neighbors(
        self, channel_index: int, native_names: Mapping[int, str], *, radius_um: float
    ) -> Neighbors:
        """Find direct neighbors among supplied channels, using a shared µm coordinate frame."""
        if not math.isfinite(radius_um) or radius_um < 0:
            raise ValueError("radius_um 必须为非负有限数值")
        if channel_index not in native_names:
            raise ValueError(f"通道编号不在候选表中：{channel_index}")
        if not self._rows:
            # 沿用四道联合的编号分组，只返回当前存在的通道。
            peers = (i for i in native_names if i != channel_index and i // 4 == channel_index // 4)
            return Neighbors(tuple(sorted(peers)), "按编号相邻假定")

        key = native_names[channel_index].strip().casefold()
        if key not in self._rows:
            return Neighbors((), _UNKNOWN)
        adjacent = []
        for index, name in native_names.items():
            other = name.strip().casefold()
            if other == key or other not in self._rows:
                continue
            if other in self._links[key] or math.dist(
                self._positions[key], self._positions[other]
            ) <= radius_um:
                adjacent.append(index)
        return Neighbors(tuple(sorted(adjacent)), "构型映射表")


def write_channel_map(path: str | Path, rows: Iterable[Mapping[str, str]]) -> None:
    """Validate the complete CSV before writing a UTF-8 file with a BOM."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MAP_COLUMNS)
    writer.writeheader()
    for line, row in enumerate(rows, start=2):
        _check_columns(list(row), line)
        writer.writerow(row)
    data = buffer.getvalue().encode("utf-8-sig")
    ChannelMap()._parse(data)
    Path(path).write_bytes(data)
