"""Review 1. Check each occupied window on the exact input sample clock."""

from fractions import Fraction
from math import ceil

import pytest

from intan_realtime_sorter.sorting.quality import timing


@pytest.mark.parametrize("fs", [3333.3333333333335, 16666.67, 30000.0])
def test_hour_window_ids_match_exact_fractions(fs: float) -> None:
    """Isolate each peak in the one complete window given by rational arithmetic."""
    origin = 2**32 + 37
    width = Fraction(fs) / 500
    peaks = []
    ids = set()
    for boundary in (1, 4500, 1_800_000, 1_800_001, 3_600_000):
        for offset in (-1, 0, 1):
            delta = ceil(boundary * width) + offset
            index = delta // width
            start = origin + ceil(index * width)
            end = origin + ceil((index + 1) * width)
            peak = origin + delta
            result = timing([peak], [(start, end)], origin, fs)
            assert (result.valid_windows, result.occupied_windows) == (1, 1), (peak, index)
            peaks.append(peak)
            ids.add(index)
    full = timing(peaks, [(origin, origin + ceil(3_600_001 * width))], origin, fs)
    assert full.occupied_windows == len(ids)
    assert full.occupancy_2ms == len(ids) / 3_600_001
