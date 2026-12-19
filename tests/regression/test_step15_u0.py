"""A9. Classifier decisions survive both the bounded buffer and the spool."""

import csv
from pathlib import Path

import numpy as np
import pytest

from intan_realtime_sorter.core.export import export_session_bundle
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting import create_sorter
from intan_realtime_sorter.ui.state import UIStateStore


@pytest.mark.parametrize(
    "name,reason",
    [
        ("online_gmm", "学习中"),
        ("online_kmeans_multichannel", "学习中"),
        ("spikeinterface_hybrid", "未校准"),
        ("pca_gmm_online", "未校准"),
        ("spatial_pca_gmm", "未校准"),
        ("threshold_only", "仅检峰"),
    ],
)
def test_reason_survives_export(name: str, reason: str, tmp_path: Path) -> None:
    """The same isolated trough must explain its actual path into U0."""
    sorter = create_sorter(name)
    sorter.configure(30000, -50)
    x = np.zeros((4, 128), np.float32)
    x[0, 52] = -90
    block = WaveformBlock(0, 30000, np.arange(4, dtype=np.int32), x)
    snippets = sorter.process_block(block)
    assert len(snippets) == 1 and not snippets[0].unit_id
    state = UIStateStore(4)
    state.commit_batch([block], snippets, [], None, {})
    state.new_epoch("end")
    cut = state.statistics_copy()
    export_session_bundle(tmp_path, cut)
    with (tmp_path / "events.csv").open(encoding="utf-8-sig") as stream:
        (row,) = csv.DictReader(stream)
    assert row.get("u0_reason") == reason
    assert cut.epochs[0].u0_counts == ((0, reason, 1),)


def test_reason_in_spooled_chunk() -> None:
    """More than 4096 records must keep their individual rejection causes."""
    from intan_realtime_sorter.core.history import Event, History, HistoryWriter

    writer = HistoryWriter()
    history = History(writer)
    assert "u0_reason" in Event._fields
    for n in range(4200):
        history.append(Event("local", n, 0, 0, None, "置信度低" if n % 2 else "模板不匹配"))
    cut = history.cut(True)
    writer.finish()
    assert [r.u0_reason for r in cut] == ["模板不匹配", "置信度低"] * 2100
