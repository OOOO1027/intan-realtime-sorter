"""A-10. Do not copy the full group history when refreshing the active epoch."""

import pytest
from test_a05_a17_clocks import _block, _peak

from intan_realtime_sorter.ui.state import UIStateStore


@pytest.mark.parametrize("single", [False, True])
def test_reuse_group_evidence_unless_a_reader_still_needs_it(single: bool) -> None:
    """Share unchanged cuts and detach before publishing changes to either grouping."""
    state = UIStateStore(1)
    engine = state._statistics
    state.record_trace_blocks([_block(0, 120000)])
    engine.record_snippets([_peak(i, i + 1) for i in range(2000)], None, single=single)
    table = engine.current.single if single else engine.current.main
    copies = []

    class Measured(dict):
        def copy(self) -> dict:
            copies.append(len(self))
            return super().copy()

    table.facts = Measured(table.facts)

    def units():
        epoch = state.statistics_copy().epochs[0]
        return epoch.single_units if single else epoch.units

    assert len(units()) == 2000
    engine.record_snippets([_peak(3000, 1)], None, single=single)
    assert len(units()) == 2000
    assert not copies, "each count copied all historical groups after the reader left"

    first = units()
    # 同时持有旧读者，较新的读者先结束，更新时仍须保留较早的证据。
    assert len(units()) == 2000 and not copies
    engine.record_snippets([_peak(4000, 1), _peak(4200, 2001)], None, single=single)
    next_cut = units()
    assert len(next_cut) == 2001 and next_cut[0].n_spikes == 3
    assert len(first) == 2000 and first[0].n_spikes == 2
    assert first[-1].unit_id == 2000 and next_cut[-1].unit_id == 2001
    assert copies == [2000]
