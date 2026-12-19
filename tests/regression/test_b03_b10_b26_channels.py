"""B-03/10/26. Distinguish diagnostic candidates, health and observation."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_a05_a17_clocks import _block, _peak

from devtools.demo_source import SyntheticDemoSource
from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _source() -> SyntheticDemoSource:
    src = SyntheticDemoSource(6)
    src._impedances.update({1: (2e6, -70), 2: (100, -3), 4: (0, 0)})
    return src


def _samples() -> WaveformBlock:
    x = np.random.default_rng(512).normal(0, 4, (5, 30000)).astype(np.float32)
    x[0, 100] = -120
    x[1, 100::3000] = -120
    x[4, :500] = 6390
    return WaveformBlock(0, 30000, np.array([0, 1, 3, 4, 5], np.int32), x)


def test_bad_channel_does_not_pollute_good_rate_even_unmasked(tmp_path: Path) -> None:
    """One good hit in two good channel-seconds, ten extra hits on an open row."""
    w = AcquisitionWorker(UIStateStore(6), "threshold_only")
    src = _source()
    try:
        w.connect(src)
        assert hasattr(w, "set_preprocessing")
        w.set_preprocessing(mask_bad_channels=False)
        w.set_auto_threshold(False)
        w._ingest([(0, _samples())], [], src, False)
        # 在最后一个坏道峰后 5 个样点追加，保持提交时间递增。
        w.state.record_snippets([SpikeSnippet(27105, 1, np.zeros(60, np.float32), 1)])
        path = export_session_bundle(tmp_path, w.state.statistics_copy())
        summary = json.loads((path / "manifest.json").read_text())["epochs"][0]
        assert summary["good_candidates"] == 1 and summary["all_candidates"] == 12
        assert summary["good_channel_seconds"] == 2 and summary["all_channel_seconds"] == 4
        assert summary["good_rate_hz"] == 0.5 and summary["all_rate_hz"] == 3
        assert summary["groups_bad_channel"] == 1 and summary["groups_sua"] == 0
    finally:
        w.disconnect()


def test_mask_silence_and_absence_are_different() -> None:
    """An unwatched shorted channel differs from an observed but excluded open one."""
    w = AcquisitionWorker(UIStateStore(6), "threshold_only", global_threshold_uv=-50)
    src = _source()
    try:
        w.connect(src)
        w._ingest([(0, _samples())], [], src, False)
        epoch = w.state.statistics_copy().epochs[0]
        assert [e.channel_index for e in epoch.events] == [0]
        a, b, c, d, e, f = epoch.channels
        assert [r.status for r in (a, b, c, d, e, f)] == [
            "观察中",
            "已屏蔽",
            "未观察",
            "无事件",
            "无事件",
            "已屏蔽",
        ]
        assert b.local_rate_hz is c.local_rate_hz is None
        assert d.local_rate_hz == 0 and e.impedance_class == "untested"
    finally:
        w.disconnect()


def test_screening_uses_independent_denominators() -> None:
    """Impedances cover five channels and waveforms a different five."""
    w = AcquisitionWorker(UIStateStore(6), "threshold_only", global_threshold_uv=-50)
    src = _source()
    try:
        w.connect(src)
        w._ingest([(0, _samples())], [], src, False)
        epoch = w.state.statistics_copy().epochs[0]
        assert getattr(epoch, "impedance_checked", None) == 5
        assert (epoch.impedance_abnormal, epoch.waveform_checked, epoch.waveform_abnormal) == (
            2,
            5,
            1,
        )
    finally:
        w.disconnect()


def test_switch_marks_history_stopped_immediately() -> None:
    """The out-of-selection result has a sample cutoff even before the next input."""
    st = UIStateStore(2)
    st.commit_batch([_block(100, 30000)], [_peak(120)], [], None, {})
    st.set_active_channels([1])
    epoch = st.statistics_copy().epochs[0]
    assert hasattr(epoch, "channels")
    assert epoch.channels[0].status == "已停止计算" and epoch.channels[0].stopped_sample == 30100
    assert epoch.channels[0].local_rate_hz == 1 and st.get_firing_rates()[0] == 0
    assert 0 not in st.get_channel_unit_counts()


@pytest.mark.parametrize("choice", ["top16", "top32", "sorted"])
def test_bad_channels_cannot_win_filters(qapp: object, choice: str) -> None:
    """Filtering out bad rows must happen before truncation."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    src = SyntheticDemoSource(40, "pure_noise")
    src._impedances.update({0: (2e6, -70), 1: (100, -3)})
    win = MainWindow(source_factory=lambda _: src)
    try:
        assert win.connect_source()
        win.worker.set_active_channels(list(range(40)))
        block = WaveformBlock(
            0, 30000, np.arange(40, dtype=np.int32), np.zeros((40, 30000), np.float32)
        )
        snippets = [
            SpikeSnippet(20 + 300 * j, ch, np.zeros(60, np.float32), 1)
            for ch in range(40)
            for j in range(100 if ch < 2 else 1)
        ]
        win.state.commit_batch([block], snippets, [], None, {})
        rates = win.state.get_firing_rates()
        assert np.all(rates[:2] == 100) and np.all(rates[2:] == 1)
        win._refresh_rate_summary()
        if choice == "sorted":
            win._on_sorted_only_requested()
        else:
            win._on_top_n_requested(int(choice[-2:]))
        assert win.worker.active_channels == list(range(2, 34 if choice == "top32" else 18))
    finally:
        win.close()


def test_automatic_default_and_manual_option(qapp: object) -> None:
    """Manual mode can still be selected without changing its initial value."""
    from intan_realtime_sorter.ui.main_window import MainWindow

    win = MainWindow()
    try:
        assert win.auto_threshold_check.isChecked()
        assert win.worker._auto_threshold_enabled and not win.threshold_spin.isEnabled()
        assert "4.5" in win.auto_threshold_label.text()
        win.auto_threshold_check.setChecked(False)
        assert win.threshold_spin.isEnabled() and win.threshold_spin.value() == -50
    finally:
        win.close()


def test_replay_keeps_offscreen_channels_available_for_search(qapp: object, tmp_path: Path) -> None:
    """An out-of-view channel is computed during playback and searchable after EOF."""
    import struct

    from test_rhx_client import _wait_until

    from devtools.run_gui import create_window

    n = 24
    head = (
        struct.pack("<Ihhf", 0xC6912702, 2, 0, 30000.0)
        + bytes(56)
        + struct.pack("<h", 1)
        + bytes(8)
        + struct.pack("<hhh", 1, n, n)
    )
    for i in range(n):
        name = f"F-{i:03d}".encode("utf-16le")
        mag, phase = (2e6, -75) if i == 0 else (300000, -25)
        head += (
            struct.pack("<I", len(name))
            + name
            + bytes(4)
            + struct.pack("<10hff", i, i, 0, 1, 0, 0, 0, 0, 0, 0, mag, phase)
        )
    (tmp_path / "info.rhd").write_bytes(head)
    x = np.random.default_rng(456).normal(0, 20, (30000, n))
    x[200::300, 23] -= 2400
    x[:, 0] *= 20
    x.astype("<i2").tofile(tmp_path / "amplifier.dat")
    win = create_window(["--replay", str(tmp_path)])
    try:
        assert win.connect_source()
        win.worker.set_global_threshold(-50)
        assert win.start_acquisition()
        assert win.worker.active_channels == list(range(1, 17))
        assert _wait_until(lambda: not win.worker.is_running, timeout=5)
        win._on_ui_tick()
        win.heatmap_panel.search_input.setText("F-023")
        win.heatmap_panel.apply_search_query()
        win._on_ui_tick()
        assert win.spike_panel.active_channels == [23]
        assert win.state.get_channel_snapshot(23).unit_count > 0
        epoch = win.state.statistics_copy().epochs[0]
        assert epoch.channels[23].local_candidates == 100
        assert epoch.channels[0].effective_samples == 0
        assert "通道秒" in win.heatmap_panel.rate_summary.text()
        assert epoch.channels[23].effective_samples == 29850
        assert win.state.get_firing_rates()[23] == pytest.approx(100 * 30000 / 29850)
    finally:
        win.close()


def test_short_rail_mask_preserves_good_seconds_on_both_sides() -> None:
    """Transient clipping is a voltage flag, only the clipped interval loses exposure."""
    w = AcquisitionWorker(UIStateStore(1), "threshold_only", global_threshold_uv=-50)
    src = SyntheticDemoSource(1, "pure_noise")
    try:
        w.connect(src)
        blocks = [_block(start, 512) for start in (0, 512, 1024)]
        for i, x in enumerate(blocks):
            x.samples_uv[0, 255:257] = -6390 if i == 1 else -100
        w._ingest([(0, x) for x in blocks], [], src, False)
        e = w.state.statistics_copy().epochs[0]
        assert dict(e.coverage)[0] == ((0, 467), (1069, 1536))
        assert e.waveform_abnormal == 1 and e.channels[0].effective_samples == 934
        assert e.summary()["good_channel_seconds"] == 934 / 30000
        assert e.summary()["good_candidates"] == 2
    finally:
        w.disconnect()


def test_final_flat_second_already_counts_as_abnormal() -> None:
    """Closing the file just after the first full voltage check must keep that result."""
    w = AcquisitionWorker(UIStateStore(1), "threshold_only")
    src = SyntheticDemoSource(1, "pure_noise")
    try:
        w.connect(src)
        w._ingest([(0, _block(0, 30000))], [], src, False)
        epoch = w.state.statistics_copy().epochs[0]
        assert epoch.waveform_checked == epoch.waveform_abnormal == 1
        assert not epoch.channels[0].good
        assert epoch.summary()["good_channel_seconds"] == 0
        assert 0 in w.state.excluded_channels()
    finally:
        w.disconnect()


def test_old_layout_already_in_flight_stays_historical() -> None:
    """An old packet read before switching may be committed after the GUI change."""
    st = UIStateStore(2)
    st.commit_batch([_block(0, 128)], [_peak(65)], [], None, {})
    st.set_active_channels([1])
    st.commit_batch([_block(128, 128)], [_peak(180)], [], None, {})
    row = st.statistics_copy().epochs[0].channels[0]
    assert row.status == "已停止计算" and row.stopped_sample == 256
    assert row.local_candidates == 2 and st.get_firing_rates()[0] == 0
    assert 0 not in st.get_channel_unit_counts()
    assert st.active_summary()["all_channel_seconds"] == 0
    st.set_active_channels([0])
    st.commit_batch([_block(256, 128)], [_peak(310)], [], None, {})
    assert st.statistics_copy().epochs[0].channels[0].stopped_sample is None
