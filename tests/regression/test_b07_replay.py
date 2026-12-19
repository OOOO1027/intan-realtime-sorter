"""B-07. Default playback ends once and repeated passes keep original ticks."""

import json
import struct
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from test_rhx_client import _wait_until

from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _recording(tmp_path: Path) -> Path:
    name = "F-000".encode("utf-16le")
    (tmp_path / "info.rhd").write_bytes(
        struct.pack("<Ihhf", 0xC6912702, 2, 0, 30000.0)
        + bytes(56)
        + struct.pack("<h", 1)
        + bytes(8)
        + struct.pack("<hhhI", 1, 1, 1, len(name))
        + name
        + bytes(4)
        + struct.pack("<10hff", 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 123456, -50)
    )
    x = np.zeros(128, "<i2")
    x[79] = -510
    x.tofile(tmp_path / "amplifier.dat")
    np.arange(500, 628, dtype="<i4").tofile(tmp_path / "time.dat")
    return tmp_path


def test_default_end_in_window(qapp, tmp_path: Path) -> None:
    """Stop after a single pass, show completion and include the tail peak."""
    assert find_spec("devtools.replay_source"), "missing one-shot RHD reader"
    from devtools.replay_source import RHDReplaySource
    from intan_realtime_sorter.ui.main_window import MainWindow

    source = RHDReplaySource(_recording(tmp_path), speed=0, bandpass=False)
    win = MainWindow(source_factory=lambda _: source)
    try:
        assert win.connect_source()
        win.worker.set_global_threshold(-50)
        assert win.start_acquisition()
        assert _wait_until(lambda: not win.worker.is_running, timeout=2)
        win._on_ui_tick()
        assert "已结束" in win.connection_label.text()
        assert not win.state.get_status_snapshot().running
        (first,) = win.state.statistics_copy().epochs
        assert [s.timestamp_sample for s in first.events] == [579]
        assert first.replay_pass == 1 and first.sealed
    finally:
        win.close()


def test_repeat_is_separate_and_not_new_data(tmp_path: Path) -> None:
    """A loop over a single block must not invent a continuous file clock."""
    assert find_spec("devtools.replay_source"), "no explicit repeat opt-in"
    from devtools.replay_source import RHDReplaySource
    from intan_realtime_sorter.core.export import export_session_bundle

    source = RHDReplaySource(_recording(tmp_path), speed=1, loop=True, bandpass=False)
    worker = AcquisitionWorker(UIStateStore(1), global_threshold_uv=-50)
    try:
        worker.connect(source)
        worker.start_acquisition()
        assert _wait_until(lambda: worker.rx_stats()["replay_pass"] >= 3, timeout=2)
        worker.stop_acquisition()
        path = export_session_bundle(tmp_path / "out", worker.state.statistics_copy())
        manifest = json.loads((path / "manifest.json").read_text())
        epochs = manifest["epochs"]
        assert [e["replay_pass"] for e in epochs] == list(range(1, len(epochs) + 1))
        assert [e["clock_id"] for e in epochs] == list(range(len(epochs)))
        assert len(epochs) >= 2
        assert all((e["start_sample"], e["end_sample"]) == (500, 628) for e in epochs)
        assert all(e["local_candidates"] == 1 for e in epochs)
        assert manifest["session"]["local_candidates"] == 1
        assert manifest["session"]["effective_samples"] == 128
    finally:
        worker.disconnect()


def test_devtools_launches_both_sources(qapp, tmp_path: Path) -> None:
    """The development entry point injects its source without changing the app."""
    assert find_spec("devtools.run_gui"), "no devtools GUI entry point"
    from devtools.run_gui import create_window

    for args, count in (
        (["--demo", "32", "pure_noise"], 32),
        (["--replay", str(_recording(tmp_path))], 1),
    ):
        win = create_window(args)
        try:
            assert win.connect_source() and len(win.state.channels) == count
            assert win.start_acquisition()
            assert _wait_until(lambda: win.worker.playback_seconds() > 0, timeout=1)
        finally:
            win.close()


def test_loop_checkbox_changes_source_without_reconnect(qapp, tmp_path: Path) -> None:
    """The opt-in control must end the current pass when unchecked."""
    from PySide6.QtWidgets import QCheckBox

    assert find_spec("devtools.run_gui")
    from devtools.run_gui import create_window

    win = create_window(["--replay", str(_recording(tmp_path))])
    try:
        (checkbox,) = [c for c in win.findChildren(QCheckBox) if "循环" in c.text()]
        assert not checkbox.isChecked()
        checkbox.setChecked(True)
        assert win.connect_source()
        win.worker.set_global_threshold(-50)
        assert win.start_acquisition()
        assert _wait_until(lambda: win.worker.rx_stats()["replay_pass"] >= 2, timeout=2)
        win._on_ui_tick()
        assert "圈" in win.connection_label.text()
        checkbox.setChecked(False)
        assert _wait_until(lambda: not win.worker.is_running, timeout=2)
        win._on_ui_tick()
        assert "已结束" in win.connection_label.text()
    finally:
        win.close()
