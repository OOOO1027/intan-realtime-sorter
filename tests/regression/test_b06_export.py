"""B-06. The preview and the files must refer to one sample cut."""

import json
from pathlib import Path

import pytest
from test_a03_batch import _block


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
        (path,) = tmp_path.rglob("manifest.json")
        rows = json.loads(path.read_text())["epochs"]
        assert [(r["start_sample"], r["end_sample"]) for r in rows] == [(0, 128), (300, 428)]
        assert rows[1]["start_s"] == 0.01 and rows[1]["end_s"] == 428 / 30000
        assert rows[1]["channels"] == ["A-000"]
    finally:
        window.close()
