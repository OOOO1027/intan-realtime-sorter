import threading
import time
from pathlib import Path

import numpy as np

from intan_realtime_sorter.core.types import SpikeSnippet
from intan_realtime_sorter.io import SyntheticDemoSource
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_switch_preserves_auto_and_reconnect_clears_session() -> None:
    state = UIStateStore(4)
    w = AcquisitionWorker(state, "online_gmm")
    src = SyntheticDemoSource(32, speed=0)
    w.connect(src)
    old = w.session_id
    w.set_auto_threshold_mode("once")
    w._auto_threshold_values = {0: -25, 1: -31}
    state.record_snippets([SpikeSnippet(1, 0, np.zeros(60, np.float32), 7)])
    s = w.switch_sorter("online_kmeans")
    assert s._channel_thresholds[1] == -31
    assert not state.get_channel_unit_counts()
    assert state.get_global_kpis()["unassigned"] == 0
    assert len(state.get_epoch_history()) == 2
    w.connect(SyntheticDemoSource(64))
    assert w.session_id > old and not w.auto_threshold_values
    assert len(state.get_epoch_history()) == 1
    w.disconnect()


def test_concurrent_control_and_running_snapshot(tmp_path: Path) -> None:
    state = UIStateStore(4)
    w = AcquisitionWorker(state, "online_gmm")
    w.connect(SyntheticDemoSource(32, speed=2))
    w.set_preprocessing_options(harmonic_notch=True, car=True, mask_bad_channels=True)
    w.start_acquisition()
    try:

        def controls() -> None:
            for _ in range(20):
                w.set_auto_threshold(True)
                w.set_global_threshold(-45)
                w.set_auto_threshold(False)

        t = threading.Thread(target=controls, daemon=True)
        t.start()
        for i in range(20):
            w.switch_sorter(("online_gmm", "online_kmeans")[i % 2])
        t.join(3)
        assert not t.is_alive() and w.is_running
        w.set_auto_threshold_mode("rolling")
        until = time.monotonic() + 4
        while not w.auto_threshold_values and time.monotonic() < until:
            time.sleep(0.02)
        assert w.auto_threshold_values and state.get_channel_health()
        assert state.get_global_kpis()["effective_samples"] > 0
        assert len(state.get_spectra(0)["voltage"]["power"]) > 1
        w.export_snapshot(tmp_path)
        assert (tmp_path / "events.csv").is_file()
    finally:
        w.disconnect()


def test_old_inflight_batch_cannot_publish_to_new_epoch() -> None:
    state = UIStateStore(2)
    w = AcquisitionWorker(state, "online_gmm")
    src = SyntheticDemoSource(32)
    w.connect(src)
    entered = threading.Event()
    release = threading.Event()

    def delayed(block):
        entered.set()
        release.wait(2)
        return [SpikeSnippet(block.timestamp_start, 0, np.zeros(60, np.float32), 7)]

    w._sorter.process_block = delayed
    w.start_acquisition()
    try:
        assert entered.wait(2)
        t = threading.Thread(target=w.switch_sorter, args=("threshold_only",))
        t.start()
        time.sleep(0.02)
        release.set()
        t.join(2)
        time.sleep(0.05)
        assert not t.is_alive() and w.is_running
        assert 7 not in state.get_observed_units_map().get(0, set())
        assert not state.get_unit_summaries()
    finally:
        release.set()
        w.disconnect()


def test_start_error_is_never_reported_as_connected() -> None:
    from types import SimpleNamespace

    from intan_realtime_sorter.ui.main_window import MainWindow

    class Fail(SyntheticDemoSource):
        def start_acquisition(self) -> None:
            raise RuntimeError("start failed")

    replies = []
    target = SimpleNamespace(
        _worker=AcquisitionWorker(UIStateStore(4)),
        _source_factory=lambda key: Fail(),
        connect_finished=SimpleNamespace(emit=lambda *args: replies.append(args)),
    )
    MainWindow._connect_worker(target, 7, "rhx", 0)
    assert replies == [(7, False, None, "start failed")]
    assert not target._worker.is_connected


def test_state_eviction_and_epoch_snapshot_are_independent() -> None:
    from intan_realtime_sorter.ui.state import MAX_DETAIL_SNIPPETS

    state = UIStateStore(1)
    state.record_snippets(
        [
            SpikeSnippet(i, 0, np.zeros(60, np.float32), 7 if i == 0 else 1)
            for i in range(MAX_DETAIL_SNIPPETS + 1)
        ]
    )
    assert state.get_observed_units_map() == {0: {1}}
    old = state.statistics_copy()
    state.clear_sorting_state("new")
    assert len(old.current.events) == MAX_DETAIL_SNIPPETS + 1
    assert state.get_global_kpis()["local_candidates"] == 0
