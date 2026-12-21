"""Release regression windows on the Qt thread before the next acquisition."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest
import test_ui

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication


_shared_qapp = test_ui.qapp


@pytest.fixture
def qapp(_shared_qapp: "QApplication") -> Iterator["QApplication"]:
    """Drain closed windows here so worker allocation cannot finalize their widgets."""
    import gc

    from PySide6.QtCore import QEvent

    yield _shared_qapp
    # 完成窗口及信号引用环的回收，再启动下一例的采集线程。
    gc.collect()
    _shared_qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
