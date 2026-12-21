"""Review 5. Registered classifiers retain their own calibration and comparison."""

import numpy as np
import pytest
from test_a03_batch import _ManualSource

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting import describe_plugin, get_sorter_class, list_sorters
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker

_PLUGINS = [s["name"] for s in list_sorters(include_hidden=True)]


@pytest.mark.parametrize("name", _PLUGINS)
def test_companion_matches_classifier(name: str) -> None:
    """Each joint classifier needs its own single-channel equivalent."""
    w = AcquisitionWorker(UIStateStore(4), name)
    if w._sorter.supports_multichannel:
        single = (
            "pca_gmm_online" if name == "spatial_pca_gmm" else name.removesuffix("_multichannel")
        )
        assert type(w._single) is get_sorter_class(single)
    else:
        assert w._single is None


@pytest.mark.parametrize("name", _PLUGINS + ["threshold_only"])
def test_finish_preserves_calibration(name: str) -> None:
    """Finish with real fitted templates for every calibration-based plugin."""
    w = AcquisitionWorker(UIStateStore(4), name, global_threshold_uv=-50)
    needs = name != "threshold_only" and not name.startswith("online_")
    if needs:
        x = np.random.default_rng(304).normal(0, 3, (4, 30000)).astype("f")
        x[0, 100::300] -= 100
        block = WaveformBlock(0, 30000, np.arange(4, dtype=np.int32), x)
        assert w._sorter.calibrate([block])
        assert w._sorter.is_calibrated
        w.state.set_calibration_status(False, 100, "已校准", is_calibrated=True)
    w._finish_acquisition(_ManualSource(), ended=True)
    status = w.state.get_status_snapshot()
    assert status.is_calibrated == needs
    assert status.calib_progress == (100 if needs else 0)
    assert status.calib_message == ("已校准" if needs else "无需校准")


def test_unknown_plugin_is_rejected() -> None:
    """A spelling error must not select another classifier."""
    with pytest.raises(KeyError, match="missing_plugin"):
        describe_plugin("missing_plugin")


def test_unknown_window_plugin_is_rejected(qapp: object) -> None:
    """The GUI startup path must report an unknown plugin too."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    with pytest.raises(KeyError, match="missing_plugin"):
        win = MainWindow(default_sorter="missing_plugin")
        win.close()


@pytest.mark.parametrize("name", ["pca_kmeans_multichannel", "pca_bayes_multichannel"])
def test_window_keeps_requested_plugin(qapp: object, name: str) -> None:
    """Explicitly selected calibrated plugins keep the same algorithm in the window."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow(default_sorter=name)
    try:
        assert win.worker._sorter.name == name
        assert win._current_requires_calibration()
        assert win.sorter_combo.currentData() == win._algorithm_key
    finally:
        win.close()
