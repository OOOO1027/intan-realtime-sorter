"""Step 5c. The fixed-width status area must fit even with many missing receipts."""

import pytest
from test_b01_b25_ui import MainWindow, _display
from test_rhx_client import _running_client, _wait_until
from test_step4c_a1_a2_a4_a6_controls import _lose_reads


@pytest.mark.parametrize("size", [(1366, 768), (1920, 1080)])
def test_unconfirmed_receipts_fit_status(qapp: object, size: tuple[int, int]) -> None:
    """Keep all unconfirmed names discoverable without overflowing the status bar."""
    with _running_client(channels_per_port=(16,)) as (_, client):
        w = MainWindow(source_factory=lambda _: client)
        try:
            w.resize(*size)
            w.access_combo.setCurrentText("可写")
            w.show()
            assert w.connect_source()
            controls = w.worker.controls
            assert _wait_until(lambda: not controls.is_busy("channels"), 3)
            missing = set(range(15))
            _lose_reads(client, missing)
            w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
            assert _wait_until(lambda: not controls.is_busy("threshold"), 3)
            _display(w)
            w.statusBar().clearMessage()
            qapp.processEvents()
            label = w.connection_label
            assert label.isVisible() and "未确认" in label.text()
            assert label.sizeHint().width() <= label.width()
            assert all(f"A-{ch:03d} 阈值未确认" in label.toolTip() for ch in missing)
            assert "滚动" not in w.auto_threshold_label.text()
            assert tuple(w.size().toTuple()) == size
        finally:
            w.worker.disconnect()
            w.close()
