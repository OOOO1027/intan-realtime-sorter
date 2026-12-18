"""Check exact history, immutable prefixes and memory under hourly local updates."""

import gc
import tracemalloc

from intan_realtime_sorter.core.statistics import _Trace


def _hour(reference: bool) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        histories = [[] if reference else _Trace().history for _ in range(128)]
        for second in range(3600):
            sample = second * 30000
            for ch, history in enumerate(histories):
                history.append((sample, -4.5 * (4 + ch / 50 + second / 3600)))
        size = tracemalloc.get_traced_memory()[0] - before
        for ch, history in enumerate(histories):
            assert len(history) == 3600
            for i in (0, 1, 500, 2113, 3599):
                assert history[i] == (i * 30000, -4.5 * (4 + ch / 50 + i / 3600))
        return size
    finally:
        tracemalloc.stop()


def test_n4_hourly_threshold_storage() -> None:
    """Charge all 460800 values but share each timestamp as the acquisition worker does."""
    baseline = _hour(True)
    actual = _hour(False)
    print("N4 list_bytes", baseline, "history_bytes", actual, "ratio", actual / baseline)
    assert actual * 10 <= baseline
