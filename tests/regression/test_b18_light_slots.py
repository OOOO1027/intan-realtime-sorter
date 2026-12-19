"""Check display isolation and reusing a plot for different units."""

from unittest.mock import patch

from test_b01_b25_ui import MainWindow, _display

pytest_plugins = ("test_b01_b25_ui",)


def test_b18_recycled_row_removes_retired_plots(window: MainWindow) -> None:
    """A retired group must leave neither waveforms nor scatter points behind."""
    row = next(iter(window.spike_panel._rows.values()))
    row._ensure_units([1, 2])
    curve, scatter = row._unit_curves[2], row._scatters[2]
    curve.setData([0, 1], [1, 2])
    scatter.setData([1], [1])
    scatter.show()
    row._ensure_units([1])
    assert curve.xData is None or not curve.xData.size
    assert not scatter.isVisible() and not len(scatter.points())
    row._ensure_units([1, 3])
    assert row._unit_curves[3] is curve and row._scatters[3] is scatter


def test_b18_snaps_does_not_refresh_hidden_heatmap(window: MainWindow) -> None:
    """Only the rows tab should update the heatmap, even with a shared summary."""
    with patch.object(window.heatmap_panel, "update_heatmap") as update:
        window.right_tabs.setCurrentWidget(window.snaps_panel)
        _display(window)
        update.assert_not_called()
        window.right_tabs.setCurrentWidget(window.row_view_page)
        window._on_ui_tick()
        assert update.called


def test_b18_snaps_rebound_button_selects_current_unit(window: MainWindow) -> None:
    """A reused title button must highlight its current group and marker."""
    panel = window.snaps_panel
    panel._ensure_units({1, 2})
    button = panel.snap_headers[2]
    panel._ensure_units({1, 3})
    assert panel.snap_headers[3] is button
    button.click()
    assert panel._selected == 3
    assert panel.pca_scatters[3].opts["symbol"] == "t1"
