"""E4/E6. Use device samples, including the opposite side of block boundaries."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from test_a03_batch import _ManualSource

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.preprocessing import OnlinePreprocessor
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def _block(x: np.ndarray, start: int = 0) -> WaveformBlock:
    return WaveformBlock(start, 30000, np.arange(len(x), dtype=np.int32), x)


def _worker(n: int, *, auto: bool = False) -> AcquisitionWorker:
    w = AcquisitionWorker(UIStateStore(n), "threshold_only", None if auto else -50)
    w.set_preprocessing(car=False, harmonic_notch=False)
    return w


def test_wait_for_first_valid_estimate_and_reset(tmp_path: Path) -> None:
    """An unusable first second delays only its channel. A gap resets estimation."""
    w = _worker(2, auto=True)
    x = np.random.default_rng(108).normal(0, 7, (2, 60300)).astype("f")
    x[0, 500] = 900
    x[:, [90, 30200, 60100]] = -100
    w._ingest([(0, _block(x)), (0, _block(x[:, :300], 70000))], [], _ManualSource(), False)
    w.state.new_epoch("end")
    cut = w.state.statistics_copy()
    (e,) = cut.epochs
    assert dict(e.coverage) == {0: ((60000, 60300),), 1: ((30000, 60300),)}
    assert [c.valid_windows for c in e.channels] == [5, 505]
    assert e.discarded_peaks == 5
    assert e.input_peaks == len(e.events) + e.discarded_peaks
    export_session_bundle(tmp_path, cut)
    with (tmp_path / "intervals.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert all(r["reason"] == "预热" and r["excluded"] == "True" for r in rows)
    assert len(rows) == 4
    assert sum("预热" in s.reason for s in e.skips) == 5


def test_new_notch_has_settling_interval() -> None:
    """A newly initialized 4 Hz-wide IIR takes longer to settle than one block."""
    w = _worker(1)
    w.set_preprocessing(harmonic_notch=True)
    t = np.arange(120000) / 30000
    x = np.random.default_rng(52).normal(0, 4, (1, 120000)).astype("f")
    x += 30 * np.sin(2 * np.pi * 350 * t)
    w._ingest([(0, _block(x))], [], _ManualSource(), False)
    (e,) = w.state.statistics_copy().epochs
    assert e.harmonic_changes[1][1] == (350,)
    spans = dict(e.coverage)[0]
    assert len(spans) == 2 and spans[0] == (0, 90000)
    assert 100990 <= spans[1][0] <= 101000 and spans[1][1] == 120000


@pytest.mark.parametrize("level,expected", [(6389, 0), (6390, 1), (-6390, 1)])
def test_rail_one_per_thousand(level: int, expected: int) -> None:
    """Use the inclusive threshold for both polarities, before any reference."""
    x = np.zeros((1, 1000), "f")
    x[0, 480] = level
    (piece,) = OnlinePreprocessor(30000, {}).process(_block(x))
    assert piece.saturated.get(0, 0) == expected
    assert (0 in piece.masked) is bool(expected)


def test_rail_both_sides_cross_packets(tmp_path: Path) -> None:
    """One rail in a long packet removes ±300 inclusive, without masking a neighbor."""
    w = _worker(2)
    x = np.zeros((2, 2400), "f")
    x[0, 1150] = 6390
    x[:, [805, 850, 1450, 1490]] = -100
    w._ingest(
        [(0, _block(x[:, :1000])), (0, _block(x[:, 1000:], 1000))], [], _ManualSource(), False
    )
    cut = w.state.statistics_copy()
    (e,) = cut.epochs
    assert dict(e.coverage) == {0: ((0, 850), (1451, 2400)), 1: ((0, 2400),)}
    assert [r.local_candidates for r in e.channels] == [2, 4]
    assert e.discarded_peaks == 2 and all("近轨" in s.reason for s in e.skips)
    assert e.channels[0].valid_windows == 29
    export_session_bundle(tmp_path, cut)
    with (tmp_path / "discards.csv").open(encoding="utf-8-sig") as stream:
        assert [int(r["timestamp_sample"]) for r in csv.DictReader(stream)] == [850, 1450]


@pytest.mark.parametrize("reject", [False, True])
def test_common_jump_crosses_bins_and_packets(reject: bool, tmp_path: Path) -> None:
    """Two sets of four distinct channels in adjacent bins form one 1 ms interval."""
    w = _worker(16)
    w.set_artifact_rejection(reject)
    x = np.zeros((16, 360), "f")
    x[:4, 112] = -160
    x[4:8, 131] = -160
    x[:7, 220] = -160
    w._ingest([(0, _block(x[:, :120])), (0, _block(x[:, 120:], 120))], [], _ManualSource(), False)
    cut = w.state.statistics_copy()
    (e,) = cut.epochs
    assert e.channels[0].effective_samples == (330 if reject else 360)
    assert len(e.events) == (7 if reject else 15)
    assert e.discarded_peaks == (8 if reject else 0)
    export_session_bundle(tmp_path, cut)
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["epochs"][0]
    assert m.get("common_mode_count") == 1 and m["common_mode_seconds"] == 0.001
    assert m["suppressed_seconds"] == (0.001 if reject else 0)
    assert m["suppressed_peaks"] == (8 if reject else 0)


def test_raw_jump_freezes_noise_and_discard_is_not_a_gap(tmp_path: Path) -> None:
    """A jump erased by filtering still invalidates MAD, without inventing packet gaps."""
    from devtools.replay_source import _ReplayBlock

    w = _worker(8, auto=True)
    x = np.random.default_rng(12).normal(0, 5, (8, 30300)).astype("f")
    raw = x.copy()
    raw[:, 40] += 200
    x[0, [120, 30200]] = -100
    b = _ReplayBlock(0, 30000, np.arange(8, dtype=np.int32), x, raw)
    w._ingest([(0, b)], [], _ManualSource(), False)
    cut = w.state.statistics_copy()
    export_session_bundle(tmp_path, cut)
    assert not w.auto_threshold_values
    assert len(cut.epochs[0].discards) == 2
    assert len((tmp_path / "gaps.csv").read_text().splitlines()) == 1


def test_source_filter_warmup_follows_actual_resets(tmp_path: Path) -> None:
    """Use one contiguous RHD file, two source blocks and manual detection."""
    from test_b07_replay import _recording

    from devtools.replay_source import RHDReplaySource

    root = _recording(tmp_path)
    np.zeros(384, "<i2").tofile(root / "amplifier.dat")
    np.arange(384, dtype="<i4").tofile(root / "time.dat")
    src = RHDReplaySource(root, speed=0)
    w = _worker(1)
    try:
        w.connect(src)
        src.start_acquisition()
        raw = src.poll_waveform_blocks(3)
        assert len(raw) == 3
        assert [block.filter_reset_samples for block in raw] == [150, 0, 0]
        w._ingest([(0, b) for b in raw[:2]], [], src, False)
        w.set_preprocessing(car=True)
        w._ingest([(0, raw[2])], [], src, False)
        before, after = w.state.statistics_copy().epochs
        assert before.effective_samples == 106 and after.effective_samples == 128
    finally:
        w.disconnect()


def test_slow_source_guards_before_rail(tmp_path: Path) -> None:
    """A 0.05x file keeps the same ±10 ms guard as unthrottled playback."""
    from test_b07_replay import _recording
    from test_rhx_client import _wait_until

    from devtools.replay_source import RHDReplaySource

    root = _recording(tmp_path)
    x = np.zeros(512, "<i2")
    x[65] = -600
    x[292] = 32767
    x.tofile(root / "amplifier.dat")
    np.arange(len(x), dtype="<i4").tofile(root / "time.dat")
    w = _worker(1)
    try:
        w.connect(RHDReplaySource(root, speed=0.05, bandpass=False))
        w.start_acquisition()
        assert _wait_until(lambda: not w.is_running, 3)
        (e,) = w.state.statistics_copy().epochs
        assert not e.skipped_samples and not e.effective_samples
        assert e.discards[0].timestamp_sample == 65 and "近轨" in e.discards[0].reason
    finally:
        w.disconnect()


@pytest.mark.parametrize("first", [4, 8])
def test_guard_when_one_bin_alone_is_sufficient(first: int) -> None:
    """An independently sufficient bin cannot hide the earlier side of a jump."""
    w = _worker(16)
    w.set_artifact_rejection(True)
    x = np.zeros((16, 256), "f")
    x[:first, 108] = -150
    x[first:12, 121] = -150
    w._ingest([(0, _block(x))], [], _ManualSource(), False)
    (e,) = w.state.statistics_copy().epochs
    assert e.suppressed_samples == 30 and e.suppressed_count == 1
    assert e.suppressed_peaks == 12 and not e.events


def test_buffer_survives_lookahead_failure() -> None:
    """Do not lose a borrowed packet if reading the rest of its guard fails."""
    from test_rhx_client import _wait_until

    source = _ManualSource()
    w = _worker(1)
    packets = iter([[_block(np.zeros((1, 128), "f"), i)] for i in (0, 128)])

    def poll(max_blocks: int) -> list[WaveformBlock]:
        """Fail while building the future neighborhood of the first packet."""
        if sample := next(packets, None):
            return sample
        raise OSError("guard interrupted")

    source.poll_waveform_blocks = poll
    try:
        w.connect(source)
        w.start_acquisition()
        assert _wait_until(lambda: not w.is_running, 3)
        (epoch,) = w.state.statistics_copy().epochs
        assert "guard interrupted" in w.state.get_status_snapshot().last_error
        assert epoch.end_sample == epoch.effective_samples == 256
    finally:
        w.disconnect()


def test_replay_uses_signed_adc_endpoints(tmp_path: Path) -> None:
    """Only the extreme ADC codes reach the two slightly asymmetric rails."""
    from test_b07_replay import _recording

    from devtools.replay_source import RHDReplaySource

    root = _recording(tmp_path)
    data = np.zeros(128, "<i2")
    data[2:6] = [-32768, -32767, 32766, 32767]
    data.tofile(root / "amplifier.dat")
    source = RHDReplaySource(root, speed=0, bandpass=False)
    try:
        source.connect()
        source.start_acquisition()
        b = source.poll_waveform_blocks(1)[0]
        assert OnlinePreprocessor(30000, {}).process(b)[0].saturated == {0: 2}
    finally:
        source.disconnect()
