"""合成波形验证紧凑画布的实际像素、点击映射、增量刷新与模式切换。"""

from __future__ import annotations

import os

import numpy as np
import pytest

from intan_realtime_sorter.core.types import SpikeSnippet, UnitTemplate
from intan_realtime_sorter.ui.state import UIStateStore


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture
def grid(qapp):
    from intan_realtime_sorter.ui.channel_grid import ChannelComparisonGrid

    widget = ChannelComparisonGrid()
    widget.resize(960, 400)
    widget.set_channels(range(64))
    widget.show()
    qapp.processEvents()
    try:
        yield widget
    finally:
        widget.close()
        qapp.processEvents()


def _pixels(canvas):
    from PySide6.QtGui import QImage

    image = canvas.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), -1)
    rgb = data[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, :3]
    return rgb.copy(), image.devicePixelRatio()


def test_compact_grid_shows_all_raw_and_sorted_waveforms_and_refreshes_changes(grid):
    state = UIStateStore(num_channels=64)
    wave = np.array([0, -15, -95, -30, 35, 5, 0], dtype=np.float32)
    state.record_snippets([SpikeSnippet(ch, ch, wave, 1) for ch in range(64)])
    state.set_templates([UnitTemplate(63, 2, -wave)], True)
    rates = np.arange(64, dtype=np.float32)
    grid.set_channels_metadata(state.channels)
    grid.set_calibrated(True)
    grid.refresh_from_state(state, rates)
    canvas = grid._compact
    assert canvas.isVisible() and all(tile.isHidden() for tile in grid._tiles)
    assert len(grid._tiles) <= 32
    assert grid.verticalScrollBar().maximum() == grid.horizontalScrollBar().maximum() == 0
    rgb, dpr = _pixels(canvas)
    for index in range(64):
        cell = canvas.cell_rect(index)
        assert canvas.rect().contains(cell)
        x1, x2 = round((cell.left() + 4) * dpr), round((cell.right() - 4) * dpr)
        y1, y2 = round((cell.top() + 18) * dpr), round((cell.bottom() - 3) * dpr)
        middle = round(cell.center().x() * dpr)
        raw, sorted_ = rgb[y1:y2, x1:middle], rgb[y1:y2, middle:x2]
        assert (raw.min(axis=-1) > 85).any(), f"通道 {index} 的原始曲线不可见"
        red, green, blue = sorted_.transpose(2, 0, 1)
        assert ((red > 200) & (green > 160) & (blue < 90)).any(), f"通道 {index} 未显示单元 1"
    assert ((red > 200) & (green < 90) & (blue < 90)).any(), "末通道未显示单元 2 模板"

    before = canvas._snapshots.copy()
    state.record_snippets([SpikeSnippet(200, 63, wave / 2, 1)])
    rates[5] = 42.0
    grid.refresh_from_state(state, rates)
    assert canvas._snapshots[63] is not before[63]
    assert canvas._snapshots[5] is before[5] and canvas._rates[5] == 42
    assert not np.array_equal(_pixels(canvas)[0], rgb)


def test_compact_grid_maps_reordered_channels_and_restores_scrolling_tiles(grid, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    state = UIStateStore(num_channels=64)
    canvas = grid._compact
    selected, details = [], []
    grid.channelSelected.connect(selected.append)
    grid.channelDoubleClicked.connect(details.append)
    grid.set_channels_metadata(state.channels)
    grid.set_channels(range(63, -1, -1))
    assert canvas._names[0] == state.channels[63].native_name
    for index in [0, 7, 8, 63]:
        QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.cell_rect(index).center())
        assert canvas.selected == 63 - index
    QTest.mouseDClick(canvas, Qt.LeftButton, pos=canvas.cell_rect(63).center())
    assert selected == [63, 56, 55, 0] and details == [0]

    grid.set_channels(range(33))
    QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.cell_rect(39).center())
    assert selected[-1] == 0 and len(selected) == 4
    grid.set_selected_channel(3)
    grid.set_display_mode("tdt")
    grid.set_threshold_uv(-38)
    grid.set_y_scale(120)
    wave = np.array([0, -80, 10, 0], dtype=np.float32)
    state.record_snippets([SpikeSnippet(300, 3, wave, 0)])
    grid.refresh_from_state(state, np.zeros(64))
    hidden, _ = _pixels(canvas)
    grid.set_show_unsorted_in_sort(True)
    shown, _ = _pixels(canvas)
    assert not np.array_equal(hidden, shown)
    grid.set_display_mode("overlay")
    assert not np.array_equal(_pixels(canvas)[0], shown)

    grid.set_channels(range(32))
    qapp.processEvents()
    tile = grid._tiles[3]
    assert canvas.isHidden() and not canvas._snapshots
    assert grid.verticalScrollBar().maximum() > 0
    assert tile.isVisible() and tile.property("selected")
    assert tile.display_mode == "overlay" and tile._show_unsorted_in_sort
    assert tile._y_scale == 120 and tile._threshold_uv == -38
    grid.set_channels(range(64))
    qapp.processEvents()
    assert canvas.isVisible() and canvas.selected == 3 and canvas.mode == "overlay"
    assert grid.verticalScrollBar().maximum() == 0
