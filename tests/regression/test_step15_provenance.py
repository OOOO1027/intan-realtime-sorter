"""A10–A12/E1. Provenance must follow the export cut through later edits."""

import hashlib
import json
import struct
from pathlib import Path

from test_b07_replay import _recording
from test_rhx_client import _wait_until

from devtools.demo_source import SyntheticDemoSource
from devtools.replay_source import RHDReplaySource
from intan_realtime_sorter import __version__
from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_replay_header_and_all_inputs(tmp_path: Path) -> None:
    """Trust actual bandwidth, not requested values, and identify each data file."""
    header = _recording(tmp_path) / "info.rhd"
    with header.open("r+b") as stream:
        stream.seek(12)
        stream.write(struct.pack("<h6fh2f", 1, 1.25, 0.125, 7604, 1, 0.1, 7500, 1, 0, 0))
    source = RHDReplaySource(tmp_path, speed=0)
    source.connect()
    try:
        info = source.get_source_info()
        assert "rhx_settings" in info
        settings = info["rhx_settings"]
        assert (settings["lower_hz"], settings["upper_hz"]) == (0.125, 7604)
        assert settings["dsp_enabled"] and settings["dsp_cutoff_hz"] == 1.25
        assert settings["notch_hz"] == 50
        assert info["detection"]["taps"] == 301
        assert {r["name"]: (r["bytes"], r["sha256"]) for r in info["files"]} == {
            p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in tmp_path.iterdir()
        }
    finally:
        source.disconnect()


def test_export_freezes_source_filters_and_parameters(tmp_path: Path) -> None:
    """A later edit must not rewrite the previous detector configuration."""
    worker = AcquisitionWorker(UIStateStore(2), max_clusters=3)
    source = SyntheticDemoSource(2, "pure_noise", seed=89)
    try:
        worker.connect(source)
        worker.start_acquisition()
        assert _wait_until(lambda: worker.playback_seconds() > 0.06)
        worker.set_auto_threshold(False)
        worker.set_global_threshold(-61)
        assert _wait_until(lambda: worker.playback_seconds() > 0.3)
        worker.stop_acquisition()
        cut = worker.state.statistics_copy()
    finally:
        worker.disconnect()
    source.scenario = "standard_2unit"
    folder = export_session_bundle(tmp_path, cut)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert "software" in manifest
    assert manifest["software"]["version"] == __version__
    assert len(manifest["software"]["commit"]) == 40
    origin = manifest["source"]
    assert origin["kind"] == "simulation"
    assert "samples" not in origin and "running" not in origin
    assert origin["scenario"] == "pure_noise" and origin["seed"] == 89
    assert origin["detection"]["band_hz"] == [300, 3000]
    first, last = manifest["epochs"][0], manifest["epochs"][-1]
    assert first["settings"]["threshold"]["multiplier"] == 4.5
    assert first["settings"]["filter"]["reference"] == "good_channel_median"
    assert first["settings"]["filter"]["harmonic_notch"]
    assert first["settings"]["parameters"]["max_units_per_channel"] == 3
    assert first["observed_channels"] == ["A-000", "A-001"]
    assert last["settings"]["threshold"]["manual_uv"] == -61
