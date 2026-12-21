"""Exercise the production CLI in a clean Qt process."""

import os
import subprocess
import sys

import pytest


def test_release_smoke() -> None:
    """The packaged entry point must be able to open and close the UI unattended."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    result = subprocess.run(
        [sys.executable, "-m", "intan_realtime_sorter.app", "--smoke-test"],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert "GUI smoke test passed" in result.stdout
