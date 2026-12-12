"""发行包界面自检应能嵌入现有 Qt 会话，且失败时同样退出采集。"""

from __future__ import annotations

import os
import threading

import pytest

from intan_realtime_sorter.ui import smoke


@pytest.fixture(scope="module")
def app():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return widgets.QApplication.instance() or widgets.QApplication(
        ["smoke", "-platform", "offscreen"]
    )


def _workers():
    names = {"MockDataSourceThread", "IntanSorterWorker", "IntanCalibration"}
    return {thread for thread in threading.enumerate() if thread.name in names}


def test_smoke_renders_mock_data_and_preserves_existing_app(app, capsys, monkeypatch):
    from intan_realtime_sorter.ui.main_window import MainWindow

    monkeypatch.setenv("QT_QPA_PLATFORM", "original-platform")
    existing = set(app.topLevelWidgets())
    workers = _workers()
    assert smoke.run_ui_smoke() == 0
    assert "UI smoke passed" in capsys.readouterr().out
    assert os.environ["QT_QPA_PLATFORM"] == "original-platform"
    assert app.instance() is app
    assert not any(isinstance(w, MainWindow) for w in set(app.topLevelWidgets()) - existing)
    assert not (_workers() - workers)


def test_smoke_acquisition_error_is_fatal_and_cleans_up(app, capsys, monkeypatch):
    workers = _workers()

    def fail(self, max_blocks):
        raise RuntimeError("模拟读取失败")

    monkeypatch.setattr(smoke.MockDataSource, "poll_waveform_blocks", fail)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    assert smoke.run_ui_smoke() == 1
    result = capsys.readouterr()
    assert "UI smoke failed" in result.err and "模拟读取失败" in result.err
    assert "UI smoke passed" not in result.out
    assert "QT_QPA_PLATFORM" not in os.environ
    assert not (_workers() - workers)


def test_smoke_timeout_returns_nonzero(app, capsys, monkeypatch):
    monkeypatch.setattr(smoke, "_TIMEOUT_S", 0)
    assert smoke.run_ui_smoke() == 1
    assert "TimeoutError" in capsys.readouterr().err
