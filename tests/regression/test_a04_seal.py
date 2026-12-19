"""A-04. Preserve the evidence behind the original noise grade."""

import csv
from pathlib import Path

import numpy as np

from intan_realtime_sorter.core.types import SpikeSnippet, WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_noise_grade_survives_switch_clear_and_reexport(tmp_path: Path) -> None:
    """An equal number of isolated positive and negative peaks precludes promotion."""
    st = UIStateStore(1)
    worker = AcquisitionWorker(st)
    t = np.arange(60) - 20
    wave = -125 * np.exp(-0.5 * (t / 3) ** 2) + 45 * np.exp(-0.5 * ((t - 10) / 4) ** 2)
    wave = wave.astype(np.float32)
    x = np.random.default_rng(23).normal(0, 9, 30000).astype(np.float32)
    times = np.arange(60) * 490 + 80
    for p in times:
        x[p - 20 : p + 40] += wave
        x[p + 140] = 115
    st.record_trace_blocks([WaveformBlock(0, 30000, np.array([0], np.int32), x[None])])
    st.record_snippets([SpikeSnippet(int(p), 0, wave, 1) for p in times])
    assert hasattr(st, "statistics_copy"), "no epoch grade or evidence survives cache eviction"
    from intan_realtime_sorter.core.export import export_session_bundle

    def read(stage: str) -> dict:
        """Read actual exported values independently of any render cache."""
        path = export_session_bundle(tmp_path / stage, st.statistics_copy())
        with (path / "units.csv").open(encoding="utf-8-sig") as f:
            return next(csv.DictReader(f))

    before = read("live")
    assert before["grade_code"] == "NOISE" and before["grade_reason"]
    assert float(before["pos_neg_symmetry_ratio"]) == 1
    assert float(before["ptp_snr"]) > 4
    worker.switch_sorter("online_gmm")
    x.fill(0)
    worker.reset_data()
    assert read("sealed") == before
    st.record_trace_blocks([WaveformBlock(30000, 30000, np.array([0], np.int32), x[None])])
    assert read("later") == before


def test_skipped_tail_does_not_destroy_measured_evidence() -> None:
    """A late, undispatched poll contains no new analysis, so keep the last real trace."""
    state = UIStateStore(1)
    x = np.random.default_rng(287).normal(0, 6, (1, 256)).astype(np.float32)
    x[0, [50, 150]] = [-100, 100]
    ids = np.array([0], np.int32)
    state.record_trace_blocks([WaveformBlock(0, 30000, ids, x)])
    state.record_snippets([SpikeSnippet(50, 0, x[0, 30:90], 1)])
    assert hasattr(state, "statistics_copy")
    before = state.statistics_copy().epochs[0].units
    assert before[0].pos_neg_symmetry_ratio == 1
    state.commit_batch([WaveformBlock(256, 30000, ids, x)], [], [], None, {}, "stopping")
    state.new_epoch("stop")
    assert state.statistics_copy().epochs[0].units == before


def test_spatial_export_preserves_origin_and_template(tmp_path: Path) -> None:
    """A fitted spatial template must still be identifiable after a model switch."""
    from test_a03_batch import _ManualSource

    state = UIStateStore(4)
    worker = AcquisitionWorker(state, "spatial_pca_gmm", max_clusters=1, global_threshold_uv=-50)
    blocks = []
    wave = np.exp(-0.5 * ((np.arange(60) - 20) / 3) ** 2)
    rng = np.random.default_rng(349)
    for i in range(160):
        x = rng.normal(0, 4, (4, 256)).astype(np.float32)
        a, b = (120, 112) if i % 3 else (112, 120)
        x[0, 40:100] -= a * wave
        x[1, 40:100] -= b * wave
        blocks.append(WaveformBlock(i * 256, 30000, np.arange(4, dtype=np.int32), x))
    assert [t.channel_index for t in worker._sorter.calibrate(blocks[:120])] == [0]
    assert hasattr(worker, "_ingest")
    from intan_realtime_sorter.core.export import export_session_bundle

    worker._ingest([(0, b) for b in blocks[120:]], [], _ManualSource(), False)
    worker.switch_sorter("pca_bayes")
    path = export_session_bundle(tmp_path, state.statistics_copy())
    with (path / "events.csv").open(encoding="utf-8-sig") as f:
        assigned = [row for row in csv.DictReader(f) if row["unit_or_spike_id"] != "0"]
    assert {row["channel_index"] for row in assigned} == {"0", "1"}
    assert {row["template_channel_index"] for row in assigned} == {"0"}
