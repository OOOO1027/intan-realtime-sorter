"""Step 4c A5. Account for the time the device applies one threshold at a time."""

import threading

import pytest
from test_a05_a17_clocks import _block
from test_rhx_client import _running_client, _wait_until

from intan_realtime_sorter.core.types import SpikeEvent
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


@pytest.mark.parametrize("edit", ["manual", "auto", "clear"])
def test_events_during_write_are_separate(edit: str) -> None:
    """Hold one receipt, then release with more received voltage still queued."""
    with _running_client(channels_per_port=(2,)) as (server, client):
        state = UIStateStore(2)
        worker = AcquisitionWorker(state, global_threshold_uv=-50 if edit == "auto" else None)
        entered, release = threading.Event(), threading.Event()
        try:
            worker.connect(client)
            controls = worker.controls
            send = client.set_channel_threshold

            def pause(ch: int, value: float) -> None:
                send(ch, value)
                entered.set()
                assert release.wait(4)

            def commit(start: int, size: int, times: list[int]) -> None:
                with worker._control_lock:
                    state.commit_batch(
                        [_block(start, size)], [], [(0, SpikeEvent(t, 0)) for t in times],
                        None, {"spike_channels": (0, 1)},
                    )

            client.set_channel_threshold = pause
            server.thresholds[0] = -40
            client._next_sample = 128
            commit(0, 128, [25])
            if edit == "clear":
                worker.reset_data()
            elif edit == "auto":
                controls.submit("threshold", lambda: worker.set_auto_threshold(True))
            else:
                controls.submit("threshold", lambda: worker.set_global_threshold(-82))
            assert entered.wait(2)
            # 写入时 5001 已收到 384 点，只交到第 256 点。270 先到，310 后到。
            client._next_sample = 384
            commit(128, 128, [128, 150, 270])
            release.set()
            action = "clear" if edit == "clear" else "threshold"
            assert _wait_until(lambda: not controls.is_busy(action), 2)
            assert controls.results()[action] == ""
            client._next_sample = 512
            commit(256, 256, [310, 383, 384])
            state.new_epoch("stop")
            report = state.statistics_copy()
            old, new = report.epochs
            assert [e.timestamp_sample for e in old.events] == [25]
            assert [e.timestamp_sample for e in new.events] == [384]
            assert sorted(e.timestamp_sample for e in report.pending) == [128, 150, 270, 310, 383]
            assert all("过渡" in e.reason for e in report.pending)
            for epoch in (old, new):
                assert epoch.channels[0].rhx_samples == epoch.channels[1].rhx_samples == 128
                assert epoch.channels[0].rhx_rate_hz == 30000 / 128
        finally:
            release.set()
            worker.disconnect()
