"""A2/A9/A10/D5/E4. Check the actual offscreen widgets on a compact desktop."""

from test_b01_b25_ui import MainWindow, _block, _display, _peak

pytest_plugins = ("test_b01_b25_ui",)


def test_spectra_show_axis_units(window: MainWindow) -> None:
    """The two grids should stay interpretable without opening a tooltip."""
    p = window.snaps_panel
    for plot in (p.voltage_plot, p.event_plot):
        assert "Hz" in plot.getAxis("bottom").label.toPlainText()
        assert "dB" in plot.getAxis("left").label.toPlainText()


def test_preview_total(window: MainWindow) -> None:
    """More than the preview buffer still counts in the selected epoch."""
    peaks = [_peak(i * 60, uid=1) for i in range(1, 241)] + [_peak(20000, uid=0)]
    window.state.commit_batch([_block([0])], peaks, [], None, {})
    row = window.spike_panel._rows[0]
    row.update_from_state(window.state, 241, window.state.display_epoch())
    assert "预览 30 条 / 共 240 条" in row._panes[1].title.text()
    assert "预览 1 条 / 共 1 条" in row._panes[0].title.text()


def test_u0_breakdown(window: MainWindow) -> None:
    """Show the reason next to U0 even while a classifier is learning."""
    window.worker.set_global_threshold(-50)
    b = _block([0], n=512)
    b.samples_uv.fill(0)
    b.samples_uv[0, [100, 300]] = -120
    window.worker._ingest([(0, b)], [], window.worker._source, False)
    window.right_tabs.setCurrentWidget(window.snaps_panel)
    _display(window)
    assert "学习中 2" in window.snaps_panel.snap_headers[0].text()


def test_display_band_and_warmup(window: MainWindow) -> None:
    """Receipt gaps must not include warmup, even when all channels wait for MAD."""
    window.worker._ingest([(0, _block([0], n=15000))], [], window.worker._source, False)
    _display(window)
    assert "仿真" in window.source_label.text()
    assert "缺口 0 点" in window.source_label.text()
    assert "检测频带" in window.band_label.text() and "300–3000 Hz" in window.band_label.text()
    assert "0.50 s" in window.warmup_label.text()
    assert window.heatmap_panel._canvas.badge(0) == "预"


def test_artifact_time_and_count(window: MainWindow) -> None:
    """The count of rejected peaks is distinct from the duration of a shared interval."""
    w = window.worker
    w.set_global_threshold(-50)
    w.set_preprocessing(car=False)
    window.artifact_reject_check.setChecked(True)
    b = _block(list(range(8)), n=512)
    b.samples_uv.fill(0)
    b.samples_uv[:, 100] = -150
    w._ingest([(0, b)], [], w._source, False)
    _display(window)
    text = window.artifact_label.text()
    assert "0.50 ms" in text and "1 次" in text and "8 峰" in text
    assert "预热已结束" in window.warmup_label.text()


def test_preview_count_and_data_have_one_cut(window: MainWindow) -> None:
    """The live grid can update before the summary. A delayed summary cannot freeze totals."""
    state = window.state
    state.commit_batch([_block([0])], [_peak(i * 60) for i in range(10)], [], None, {})
    first = state.display_epoch()
    state.commit_batch(
        [_block([0], 30000)], [_peak(30000 + i * 60) for i in range(30)], [], None, {}
    )
    row = window.spike_panel._rows[0]
    row.update_from_state(state, 40, first)
    assert "预览 30 条 / 共 40 条" in row._panes[1].title.text()
    row.update_from_state(state, 40, state.display_epoch())
    assert "预览 30 条 / 共 40 条" in row._panes[1].title.text()


def test_warmup_legend_fits_compact_display(window: MainWindow) -> None:
    """The last selection marker must survive the 353 px content width of the short screen."""
    from PySide6.QtWidgets import QLabel

    legend = next(
        label for label in window.heatmap_panel.findChildren(QLabel) if "斜纹" in label.text()
    )
    assert "预热" in legend.text() and "已选" in legend.text()
    legend.setFixedWidth(353)
    window.grab()
    assert legend.sizeHint().width() <= 353 or (
        legend.wordWrap() and legend.heightForWidth(353) <= legend.height()
    )
