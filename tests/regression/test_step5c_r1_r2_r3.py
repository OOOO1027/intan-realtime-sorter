"""Step 5c. Exercise the selection and threshold controls on synthetic sources."""

from pathlib import Path

import numpy as np
import pytest
from test_b01_b25_ui import MainWindow, _block, _display, _peak
from test_b07_replay import _recording
from test_rhx_client import _wait_until
from test_step4_review_03_05_06_controls import _window
from test_step4c_a1_a2_a4_a6_controls import _noise_second

from devtools.replay_source import RHDReplaySource

pytestmark = pytest.mark.usefixtures("qapp")
pytest_plugins = ("test_b01_b25_ui",)


@pytest.mark.parametrize("disabled", [True, False])
def test_r1_sorted_only_uses_joint_primary(window: MainWindow, disabled: bool) -> None:
    """Event-only neighbours share the unit display but are not local sorting results."""
    w = window
    w._apply_active_channels([4, 8])
    w.state.channels[6].enabled = not disabled
    w.state.new_epoch("algorithm", "spatial_pca_gmm")
    # 四道均开独立事件输出，只有 4 号道收到波形。独立事件覆盖不能当作分选过。
    w.state.commit_batch(
        [_block([4])], [_peak(70, 4)], [], [4], {"spike_channels": (4, 5, 6, 7)}
    )
    _display(w)
    assert [u.channel_index for u in w._epoch.units] == [4]
    assert w._epoch.channels[5].effective_samples == 0
    w.heatmap_panel.sorted_only_btn.click()
    assert w.worker.active_channels == [4]
    hint = w.heatmap_panel.filter_hint_label.text()
    assert "已禁用" not in hint and "符合 1 道" in hint
    w._open_snaps(5)
    assert set(w.snaps_panel.snap_headers) == {1}


@pytest.mark.parametrize("disconnect", [False, True])
@pytest.mark.parametrize("entry", ["manual", "auto", "worker"])
def test_r2_global_controls_keep_last_cut(tmp_path: Path, disconnect: bool, entry: str) -> None:
    """Even a late signal or direct call cannot replace the final replay evidence."""
    source = RHDReplaySource(_recording(tmp_path), speed=0, bandpass=False)
    w = MainWindow(source_factory=lambda _: source)
    try:
        assert w.connect_source()
        w.auto_threshold_check.setChecked(False)
        w._open_snaps(0)
        assert w.start_acquisition() and _wait_until(lambda: not w.worker.is_running, 2)
        if disconnect:
            w.disconnect_source()
        _display(w)
        last = w._epoch
        assert last.sealed and last.end_sample == 628 and last.channels[0].local_candidates == 1
        trace = w.state.get_channel_trace_snapshot(0).samples_uv.copy()
        assert trace.size and w.state.get_channel_snapshot(0).raw_waveforms
        if entry == "manual":
            w.threshold_spin.setValue(-60)
        elif entry == "auto":
            w.auto_threshold_check.setChecked(True)
            w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
        else:
            w.worker.set_global_threshold(-60)
            w.worker.set_auto_threshold(True, 3.5)
        _display(w)
        assert w._epoch is last
        assert w.state.get_channel_snapshot(0).raw_waveforms
        np.testing.assert_array_equal(w.state.get_channel_trace_snapshot(0).samples_uv, trace)
        assert w.auto_threshold_check.isEnabled() and not w.snaps_panel.plus_btn.isEnabled()
        assert w.threshold_spin.isEnabled() == (not w.auto_threshold_check.isChecked())
        assert w.multiplier_combo.isEnabled() == w.auto_threshold_check.isChecked()
        assert w.worker.auto_threshold_settings == (False, 4.5)
        assert w.worker.global_threshold_uv == -50
    finally:
        w.close()


def _receipt(w: MainWindow, action: str) -> None:
    assert _wait_until(lambda: not w.worker.controls.is_busy(action), 3)
    _display(w)
    assert not w.state.get_status_snapshot().last_error


@pytest.mark.parametrize("follow_all", [False, True])
def test_r3_restore_last_confirmed_auto(follow_all: bool) -> None:
    """Use the last receipt unless the operator explicitly requests a fresh estimate."""
    with _window() as (w, server, client):
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        assert server.thresholds == {0: -27, 1: -27}
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        assert server.thresholds == {0: -22, 1: -27}
        _noise_second(w.worker, client, 1, 8)
        if follow_all:
            w.multiplier_combo.setCurrentIndex(w.multiplier_combo.findData(3.5))
            _receipt(w, "threshold")
            assert server.thresholds == {0: -22, 1: -42}
            w.overrides_btn.click()
        else:
            w.snaps_panel.follow_btn.click()
        _receipt(w, "override")
        assert not w.worker.threshold_overrides
        expected = -42 if follow_all else -27
        assert server.thresholds == {0: expected, 1: expected}
        assert w.state.get_channel_threshold(0) == w.snaps_panel.trace_thr_line.value() == expected
        assert all(model._thresholds_uv[0] == expected for model in w.worker._models())


def test_r3_restore_before_auto_receipt_is_unconfirmed() -> None:
    """A verified global fallback is not yet an automatic estimate."""
    with _window() as (w, server, client):
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        assert server.thresholds[0] == -45
        w.snaps_panel.follow_btn.click()
        _receipt(w, "override")
        assert server.thresholds[0] == w.state.get_channel_threshold(0) == -50
        assert "A-000" in w.connection_label.toolTip() and "未确认" in w.connection_label.toolTip()
        assert "未确认" in w.auto_threshold_label.text()
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        assert server.thresholds[0] == w.state.get_channel_threshold(0) == -27
        assert "未确认" not in w.connection_label.toolTip()


def test_r3_follow_all_restores_an_override_outside_current_selection() -> None:
    """Changing the visible HIGH list does not undo an independent device setting."""
    with _window() as (w, server, client):
        _noise_second(w.worker, client, 0, 4)
        _receipt(w, "rolling")
        w._open_snaps(0)
        w.snaps_panel.plus_btn.click()
        _receipt(w, "override")
        w._apply_active_channels([1])
        _receipt(w, "channels")
        assert w.worker.active_channels == [1] and server.thresholds[0] == -22
        w.overrides_btn.click()
        _receipt(w, "override")
        assert not w.worker.threshold_overrides
        assert server.thresholds == {0: -27, 1: -27}
