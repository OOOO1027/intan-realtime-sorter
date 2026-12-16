import struct
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from intan_realtime_sorter.io import RHDReplaySource, SyntheticDemoSource


def _header(version: int) -> bytes:
    name = "F-000".encode("utf-16le")
    return (
        struct.pack("<Ihhf", 0xC6912702, version, 0, 30000.0)
        + bytes(36 + 12)
        + (bytes(8) if version == 2 else b"")
        + struct.pack("<h", 1)
        + bytes(8)
        + struct.pack("<hhhI", 1, 1, 1, len(name))
        + name
        + bytes(4)
        + struct.pack("<10hff", 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 123456, -50)
    )


@pytest.mark.parametrize("version,n", [(1, 60), (2, 128)])
def test_replay_filter_pause_seek_loop(tmp_path: Path, version: int, n: int) -> None:
    file = tmp_path / "sample.rhd"
    raw = np.arange(n * 3, dtype="<u2") + 32768
    file.write_bytes(
        _header(version)
        + b"".join(
            np.arange(i, i + n, dtype="<i4").tobytes() + raw[i : i + n].tobytes()
            for i in range(0, n * 3, n)
        )
    )
    src = RHDReplaySource(file, speed=0)
    assert src.connect().channels[0].native_name == "F-000"
    assert src.get_channel_impedances() == {0: (123456, -50)}
    src.start_acquisition()
    src.pause()
    assert not src.poll_waveform_blocks()
    src.set_speed(2)
    src.resume()
    src.set_speed(0)
    blocks = src.poll_waveform_blocks(3)
    out = np.hstack([b.samples_uv for b in blocks])
    sos = signal.butter(4, [300, 3000], fs=30000, btype="bandpass", output="sos")
    np.testing.assert_allclose(out[0], signal.sosfilt(sos, np.arange(3 * n) * 0.195), atol=2e-5)
    assert src.poll_waveform_blocks(1)[0].timestamp_start == 3 * n
    src.seek_seconds(n / 30000)
    assert src.progress() == pytest.approx(1 / 3)
    src.disconnect()


@pytest.mark.parametrize("name", ["amplifier.dat", "amp-F-000.dat"])
def test_directory_signed_voltage_and_clock(tmp_path: Path, name: str) -> None:
    (tmp_path / "info.rhd").write_bytes(_header(2))
    np.array([-10, 0, 10], "<i2").tofile(tmp_path / name)
    np.array([10, 11, 20], "<i4").tofile(tmp_path / "time.dat")
    src = RHDReplaySource(tmp_path, speed=0, loop=False, bandpass=False)
    src.connect()
    src.start_acquisition()
    a, b = src.poll_waveform_blocks()
    assert (a.timestamp_start, b.timestamp_start) == (10, 20)
    np.testing.assert_allclose(a.samples_uv, [[-1.95, 0]])
    assert not src.poll_waveform_blocks()


@pytest.mark.parametrize(
    "scenario", ["standard_2unit", "harmonic_50hz", "stim_artifact_and_bad_ch", "pure_noise"]
)
def test_demo_all_ports_and_scenarios(scenario: str) -> None:
    src = SyntheticDemoSource(1024, scenario=scenario, speed=0)
    assert src.connect().num_channels == 1024
    src.set_active_waveform_channels(range(16))
    src.start_acquisition()
    x = np.hstack([b.samples_uv for b in src.poll_waveform_blocks(240)])
    assert x.shape == (16, 30720) and x.dtype == np.float32
    events = src.read_spike_events(100000)
    if scenario == "pure_noise":
        assert not events and 7 < x.std() < 13
    else:
        assert {e.channel_index // 128 for e in events} == set(range(8))
    if scenario == "harmonic_50hz":
        assert abs(np.fft.rfft(x[0, :30000])[350]) > 50000
    if scenario == "stim_artifact_and_bad_ch":
        assert (x < -80).sum(axis=0).max() >= 12
    src.disconnect()


def test_double_speed_uses_sample_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from intan_realtime_sorter.io import replay_source

    clock = [0.0]
    monkeypatch.setattr(replay_source.time, "monotonic", lambda: clock[0])
    (tmp_path / "info.rhd").write_bytes(_header(2))
    np.arange(1280, dtype="<i2").tofile(tmp_path / "amplifier.dat")
    src = RHDReplaySource(tmp_path, speed=2, loop=False, bandpass=False)
    src.connect()
    src.start_acquisition()
    assert len(src.poll_waveform_blocks()) == 1
    clock[0] = 0.002
    assert not src.poll_waveform_blocks()
    clock[0] = 0.0022
    assert len(src.poll_waveform_blocks()) == 1
    src.pause()
    clock[0] = 60
    src.resume()
    assert len(src.poll_waveform_blocks()) == 1
    src.disconnect()


@pytest.mark.parametrize("blocks", [0, 1])
def test_partial_tail_is_not_a_block(tmp_path: Path, blocks: int) -> None:
    """Ignore an incomplete trailing record even with no complete data."""
    path = tmp_path / "partial.rhd"
    data = np.arange(128, dtype="<i4").tobytes() + bytes(256)
    path.write_bytes(_header(2) + data * blocks + b"x")
    src = RHDReplaySource(path, speed=0, loop=False)
    src.connect()
    src.start_acquisition()
    assert len(src.poll_waveform_blocks()) == blocks
    assert src.progress() == blocks
    src.disconnect()


def test_directory_with_empty_amplifier(tmp_path: Path) -> None:
    """A header without samples should never enter a replay loop."""
    (tmp_path / "info.rhd").write_bytes(_header(2))
    (tmp_path / "amplifier.dat").write_bytes(b"")
    src = RHDReplaySource(tmp_path)
    src.connect()
    src.start_acquisition()
    assert src.progress() == 0 and src.poll_waveform_blocks() == []
    src.disconnect()
