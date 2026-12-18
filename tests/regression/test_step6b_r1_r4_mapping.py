"""Check the interaction of channel maps with joint displays and threshold presets."""

import threading
from pathlib import Path

import pytest
from test_b01_b25_ui import MainWindow, _block, _display, _peak
from test_b24_a15_mapping import _load, _map
from test_rhx_client import _wait_until
from test_step4_review_03_05_06_controls import _window
from test_step5c_r1_r2_r3 import _receipt

from intan_realtime_sorter.core.export import export_session_bundle

pytest_plugins = ("test_b01_b25_ui",)


def test_r1_mapped_display_and_primary_filter(window: MainWindow, tmp_path: Path) -> None:
    """Share two units with distant channel 6 but keep channel 1's own unit separate."""
    w = window
    _load(w, _map(tmp_path))
    w.worker.switch_sorter("spatial_pca_gmm")
    peaks = [_peak(100, 0, 7), _peak(200, 6, 7), _peak(300, 0), _peak(400, 1, 7)]
    w.state.commit_batch([_block([0, 1, 2, 3, 6])], peaks, [], [0, 0, 0, 1], {})
    _display(w)
    assert "3 组" in w.groups_btn.text()
    h = w.heatmap_panel
    assert "1 组" in h._canvas.badge(1)
    assert "组" not in h._canvas.badge(2)
    for ch in (3, 6):
        assert "2 组" in h._canvas.badge(ch)
        h._on_channel_hovered(ch)
        assert "2 组" in h._hover_label.text()
        row = w.spike_panel._rows[ch]
        row.update_from_state(w.state, 1.0, w._epoch)
        assert "2 单元组" in row.header.text()
        w._open_channel_detail(ch)
        assert "2 组" in w._detail_dialogs[ch].summary_label.text()
        w._open_snaps(ch)
        assert set(w.snaps_panel.snap_headers) == {1, 7}
    h.sorted_only_btn.click()
    assert w.worker.active_channels == [0, 1]


def test_r3_late_readback_keeps_mapped_detectors(qapp: object, tmp_path: Path) -> None:
    """A receipt after stop must not merge two distant electrodes on resume."""
    with _window() as (w, server, client):
        w.worker.switch_sorter("online_gmm_multichannel")
        _load(w, _map(tmp_path))
        assert w.start_acquisition()
        w.auto_threshold_check.click()
        _receipt(w, "threshold")
        entered, release = threading.Event(), threading.Event()
        send = client.set_channel_threshold

        def hold(ch: int, value: float) -> None:
            send(ch, value)
            if ch == 1:
                entered.set()
                assert release.wait(5)

        client.set_channel_threshold = hold
        try:
            w.threshold_spin.setValue(-70)
            assert entered.wait(2)
            w.stop_acquisition()
        finally:
            release.set()
        _receipt(w, "threshold")
        assert server.thresholds == {0: -70, 1: -70}
        block = _block([0, 1], n=512)
        block.samples_uv.fill(0)
        block.samples_uv[:, 120] = [-120, -110]
        block.samples_uv[:, 320] = -60
        frames = iter([[(0, block)]])
        client.poll_clocked_waveforms = lambda max_blocks: next(frames, [])
        client.poll_clocked_events = lambda max_events: []
        assert w.start_acquisition()
        assert _wait_until(lambda: (e := w.state.display_epoch()) and not e.sealed, 2)
        w.stop_acquisition()
        epoch = w.state.display_epoch()
        assert epoch.channels[0].threshold_history[0][1] == -70
        assert sorted(p.channel_index for p in epoch.events) == [0, 1]


@pytest.mark.parametrize("model", ["online_gmm_multichannel", "spatial_pca_gmm"])
def test_r4_map_waits_for_reconnect_but_threshold_for_restart(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """Resuming applies the preset to the old wiring. Reconnecting uses the new wiring."""
    w = window
    w.worker.switch_sorter(model)
    w.worker.set_preprocessing(harmonic_notch=False, car=False)
    _load(w, _map(tmp_path))
    w.auto_threshold_check.click()
    w._open_snaps(0)

    def capture(start: int) -> list[int]:
        block = _block([0, 1, 2, 6], start, 512)
        block.samples_uv.fill(0)
        block.samples_uv[:, 120] = [-120, -110, 0, -155]
        block.samples_uv[2, 320] = -60
        frames = iter([[block]])
        monkeypatch.setattr(
            w.worker._source, "poll_waveform_blocks", lambda max_blocks: next(frames, [])
        )
        assert w.start_acquisition()
        end = start + 512
        assert _wait_until(lambda: (e := w.state.display_epoch()) and e.end_sample == end, 2)
        w.stop_acquisition()
        _display(w)
        return sorted(p.channel_index for p in w._epoch.events)

    assert capture(0) == [1, 2, 6]
    last = w._epoch
    before = export_session_bundle(tmp_path / "before", w.state.statistics_copy())
    w.threshold_spin.setValue(-70)
    # 新表把 1 移到 0 旁边，原表的 0、3、6 仍在一起。
    new = _map(tmp_path, "改版")
    new.write_text(new.read_text().replace("200,0", "10,0"), encoding="utf-8")
    _load(w, new)
    assert w.threshold_spin.isEnabled() and w.threshold_spin.value() == -70
    assert w._epoch is last and last.sealed and w.snaps_panel.trace_thr_line.value() == -50
    after = export_session_bundle(tmp_path / "after", w.state.statistics_copy())
    assert {p.name: p.read_bytes() for p in before.iterdir()} == {
        p.name: p.read_bytes() for p in after.iterdir()
    }
    assert capture(512) == [1, 6]
    assert w._epoch.channels[0].threshold_history[0][1] == -70
    assert "样件甲" in w.state.channel_identity(0)
    w.disconnect_source()
    assert w.connect_source()
    assert capture(0) == [6]
    assert "改版" in w.state.channel_identity(0)
