"""B-06. The preview and the files must refer to one sample cut."""

import json
from pathlib import Path

import pytest
from test_a03_batch import _block
from test_rhx_client import _wait_until


def test_toolbar_exports_confirmed_cut(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advance the stream during confirmation and inspect the actual manifest."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton

    from intan_realtime_sorter.ui.main_window import MainWindow

    window = MainWindow()
    texts = []

    def confirm(parent: object, title: str, text: str, *args: object) -> object:
        """Deliver another block while the dialog is open."""
        texts.append(text)
        window.state.record_trace_blocks([_block(900)])
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    try:
        window.state.record_trace_blocks([_block(0)])
        window.worker.reset_data()
        window.state.record_trace_blocks([_block(300)])
        buttons = [b for b in window.findChildren(QPushButton) if b.text() == "导出"]
        assert len(buttons) == 1, "no export control"
        buttons[0].click()
        assert len(texts) == 1
        assert all(t in texts[0] for t in ("段 0", "段 1", "[300, 428)", "0.01", "秒", "A-000"))
        assert _wait_until(lambda: (qapp.processEvents() or window.export_btn.isEnabled()), 3)
        (path,) = tmp_path.rglob("manifest.json")
        rows = json.loads(path.read_text())["epochs"]
        assert [(r["start_sample"], r["end_sample"]) for r in rows] == [(0, 128), (300, 428)]
        assert rows[1]["start_s"] == 0.01 and rows[1]["end_s"] == 428 / 30000
        assert rows[1]["channels"] == ["A-000"]
    finally:
        window.close()


@pytest.mark.parametrize("save", [False, True], ids=["cancel", "save"])
def test_scrollable_export_dialog(
    qapp: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save: bool
) -> None:
    """Click both real dialog actions and verify the preview cut against the files."""
    import numpy as np
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import (
        QApplication,
        QDialog,
        QDialogButtonBox,
        QFileDialog,
        QPlainTextEdit,
    )

    from intan_realtime_sorter.core.types import WaveformBlock
    from intan_realtime_sorter.ui.main_window import MainWindow

    window = MainWindow()
    previews = []
    folders = []

    def choose(*args: object) -> str:
        folders.append(tmp_path)
        return str(tmp_path)

    def respond() -> None:
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, QDialog):
            return
        try:
            preview = dialog.findChild(QPlainTextEdit)
            buttons = dialog.findChild(QDialogButtonBox)
            if preview is None or buttons is None:
                return
            kind = QDialogButtonBox.StandardButton
            button = buttons.button(kind.Save if save else kind.Cancel)
            if button is None or not button.isVisible() or not preview.isReadOnly():
                return
            previews.append(preview.toPlainText())
            window.state.record_trace_blocks([_block(256)])
            button.click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose)
    try:
        ids = np.arange(64, dtype=np.int32)
        for start in (0, 128):
            if start:
                window.worker.reset_data()
            block = WaveformBlock(start, 30000, ids, np.zeros((64, 128), np.float32))
            window.state.record_trace_blocks([block])
        QTimer.singleShot(0, respond)
        window.export_btn.click()
        (text,) = previews
        channels = [f"A-{i:03}" for i in range(64)]
        assert text.count(", ".join(channels)) == 2
        assert "[0, 128)" in text and "[128, 256)" in text
        assert window.state.statistics_copy().epochs[-1].end_sample == 384
        if save:
            assert folders == [tmp_path]
            assert _wait_until(lambda: (qapp.processEvents() or window.export_btn.isEnabled()), 3)
            (manifest,) = tmp_path.rglob("manifest.json")
            rows = json.loads(manifest.read_text())["epochs"]
            assert [(r["start_sample"], r["end_sample"]) for r in rows] == [(0, 128), (128, 256)]
            assert [r["channels"] for r in rows] == [channels, channels]
        else:
            assert not folders and not list(tmp_path.iterdir())
    finally:
        window.close()
