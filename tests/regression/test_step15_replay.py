"""Step 15. Stopping must finish a file pass already read into memory."""

from pathlib import Path
from threading import Event

from test_b07_replay import _recording

from devtools.replay_source import RHDReplaySource
from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.ui.state import UIStateStore
from intan_realtime_sorter.ui.worker import AcquisitionWorker


def test_stop_after_loop_read_commits_final_pass(tmp_path: Path) -> None:
    """Stop after the last read, before dispatch, keeping the file clock intact."""
    worker = AcquisitionWorker(UIStateStore(1), global_threshold_uv=-50)
    fourth = Event()

    class Replay(RHDReplaySource):
        def poll_waveform_blocks(self, max_blocks: int = 32) -> list[WaveformBlock]:
            """Reproduce a stop in the gap between reading and sorting."""
            blocks = super().poll_waveform_blocks(max_blocks)
            if self.replay_pass == 4:
                fourth.set()
                assert worker._stop_event.wait(3)
            return blocks

    worker.connect(Replay(_recording(tmp_path), speed=0, loop=True, bandpass=False))
    try:
        worker.start_acquisition()
        assert fourth.wait(2)
        worker.stop_acquisition()
        epochs = worker.state.statistics_copy().epochs
        assert [e.replay_pass for e in epochs] == [1, 2, 3, 4]
        assert [e.skipped_samples for e in epochs] == [0] * 4
        assert [[s.timestamp_sample for s in e.events] for e in epochs] == [[579]] * 4
    finally:
        worker.disconnect()
