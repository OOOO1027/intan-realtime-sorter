"""Step 4c B1. Compare every peak of a refractory chain across a sample cut."""

import numpy as np
import pytest

from intan_realtime_sorter.core.statistics import _Trace
from intan_realtime_sorter.sorting.quality import polarity_counts

FS = 30_000


@pytest.mark.parametrize("offset,count", [(180, 9), (170, 8)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_chain_matches_each_whole_trace_peak(offset: int, count: int, sign: int) -> None:
    """The first spike falls outside the retained 5 ms. Later choices must not flip."""
    x = np.zeros(3 * FS, np.float32)
    spikes = FS - offset + np.arange(count) * 25
    x[spikes] = sign * (200 - np.arange(count) * 10)
    levels = np.full_like(x, -50)
    column = int(sign < 0)
    whole = [
        int(t) for t in spikes if polarity_counts(x, FS, levels, t, t + 1)[column]
    ]
    assert whole == spikes[::2].tolist()

    trace = _Trace()
    incremental = []
    for start in range(0, len(x), 16):
        trace.append(start, x[start : start + 16], -50, FS)
        if start + 16 in (2 * FS - 16, 3 * FS - 16):
            cut = trace.capture()
            for t in spikes[(spikes >= cut.counted) & (spikes < start + 32 - FS)]:
                if cut._counts(FS, t + 1)[column] > cut._counts(FS, t)[column]:
                    incremental.append(int(t))
    assert incremental == whole
    assert (trace.pos, trace.neg) == polarity_counts(x, FS, levels)
