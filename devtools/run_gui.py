"""Run a development source through the production MainWindow."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication, QCheckBox

from intan_realtime_sorter.ui.main_window import MainWindow

from .demo_source import SyntheticDemoSource
from .replay_source import RHDReplaySource


def create_window(argv: Sequence[str]) -> MainWindow:
    """Build the development window with one injected, user-selected source."""
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--replay", type=Path, metavar="FILE_OR_DIRECTORY")
    choice.add_argument("--demo", nargs=2, metavar=("CHANNELS", "SCENARIO"))
    options = parser.parse_args(argv)
    if options.replay:
        source = RHDReplaySource(options.replay)
        label = "回放 · " + options.replay.name
    else:
        count, scenario = options.demo
        source = SyntheticDemoSource(int(count), scenario)
        label = f"仿真 · {count} 道 · {scenario}"
    win = MainWindow(source_factory=lambda _: source)
    win.source_combo.setItemText(0, label)
    win.source_combo.setItemData(0, "devtools")
    win.access_combo.hide()
    if isinstance(source, RHDReplaySource):
        repeat = QCheckBox("循环回放", win)
        repeat.toggled.connect(source.set_loop)
        win.statusBar().addPermanentWidget(repeat)
    return win


def main() -> int:
    """Start playback or simulation without adding sources to the release."""
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    app = QApplication([sys.argv[0]])
    window = create_window(sys.argv[1:])
    window.show()
    window._on_acquire_clicked()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
