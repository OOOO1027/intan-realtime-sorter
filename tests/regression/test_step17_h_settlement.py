"""Keep complete old snapshots readable while a voltage window is being counted."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from intan_realtime_sorter.core import statistics
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore


@pytest.mark.parametrize("start", [30000, 30020])
def test_snapshot_during_settlement(monkeypatch: pytest.MonkeyPatch, start: int) -> None:
    """A regular cut or a gap must not make a reader wait for polarity counting."""
    state = UIStateStore(2)
    ids = np.arange(2, dtype=np.int32)
    x = np.random.default_rng(31).normal(0, 7, (2, 30000)).astype("f")
    x[:, 40::500] = -100
    state.commit_batch([WaveformBlock(0, 30000, ids, x)], [], [], None, {})
    entered, resume = Event(), Event()
    count = statistics.polarity_window

    def paused(*args, **kwargs) -> tuple:
        """Hold actual computation until the independent reader finishes."""
        entered.set()
        resume.wait(4)
        return count(*args, **kwargs)

    monkeypatch.setattr(statistics, "polarity_window", paused)
    with ThreadPoolExecutor(2) as pool:
        block = WaveformBlock(start, 30000, ids, x)
        writer = pool.submit(state.commit_batch, [block], [], [], None, {})
        try:
            assert entered.wait(1)
            old = pool.submit(state.statistics_copy).result(timeout=1)
            assert old.epochs[-1].end_sample == 30000
        finally:
            resume.set()
        writer.result(timeout=2)
        assert state.statistics_copy().epochs[-1].end_sample == start + 30000
        assert old.epochs[-1].end_sample == 30000
        assert all(t.neg == 60 for t in state._statistics.current.traces.values())
