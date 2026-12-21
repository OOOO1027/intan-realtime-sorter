"""A-01. Voltages encode channel identity independently of client labels."""

import threading
import time

import numpy as np
from test_rhx_client import _collect_blocks, _expected_uv, _make_client, _running_client


def test_delayed_decoder_never_relabels_old_bytes() -> None:
    """Hold the previous frame inside the decoder until after a local switch."""
    with _running_client(channels_per_port=(16,)) as (_, client):
        client.connect()
        client.set_active_waveform_channels([0])
        entered, release = threading.Event(), threading.Event()
        consume = client._consume_waveform

        def delay(buf: bytearray) -> None:
            """Simulate an in-flight decode, including bytes outside the queue."""
            entered.set()
            release.wait(4)
            consume(buf)

        client._consume_waveform = delay
        client.start_acquisition()
        try:
            assert entered.wait(2)
            client.set_active_waveform_channels([1])
        finally:
            release.set()
        blocks = _collect_blocks(client, 8, timeout=3)
        assert len(blocks) >= 8
        for block in blocks:
            assert block.channel_indices.tolist() == [1]
            np.testing.assert_allclose(block.samples_uv, _expected_uv(1), atol=0.001)


def test_external_switch_quarantines_every_unconfirmed_block() -> None:
    """A same-width swap must leave a gap before the next verified selection."""
    with _running_client(channels_per_port=(16,), pre_enable=((0, "high"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([0])
            client.start_acquisition()
            before = _collect_blocks(client, 4, timeout=3)
            assert before and before[-1].channel_indices.tolist() == [0]
            with server.lock:
                server.flags[0, "high"] = False
                server.flags[1, "high"] = True

            received = []
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                for block in client.poll_waveform_blocks(4096):
                    ch = int(block.channel_indices[0])
                    np.testing.assert_allclose(block.samples_uv, _expected_uv(ch), atol=0.001)
                    received.append(block)
                if received and received[-1].channel_indices.tolist() == [1]:
                    break
                time.sleep(0.005)
            assert received and received[-1].channel_indices.tolist() == [1]
            all_blocks = before + received
            starts = [b.timestamp_start for b in all_blocks]
            skipped = sum(b - a - 128 for a, b in zip(starts, starts[1:]))
            stats = client.rx_stats()
            assert skipped > 0
            assert stats["layout_gap_samples"] == skipped
            assert stats["gap_samples"] == skipped
        finally:
            client.disconnect()


def test_overlapping_swap_when_following_all_outputs() -> None:
    """Swapping only one electrode must keep the other one and include the replacement."""
    enabled = ((0, "high"), (1, "high"))
    with _running_client(channels_per_port=(4,), pre_enable=enabled) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([0, 1])
            client.start_acquisition()
            assert _collect_blocks(client, 1, timeout=2)
            with server.lock:
                server.flags[0, "high"] = False
                server.flags[2, "high"] = True
            after = _collect_blocks(client, 8, timeout=2)
            assert after and after[-1].channel_indices.tolist() == [1, 2]
            for b in after:
                for ch, row in zip(b.channel_indices, b.samples_uv, strict=True):
                    np.testing.assert_allclose(row, _expected_uv(int(ch)), atol=0.001)
        finally:
            client.disconnect()


def test_switch_mid_scan_cannot_leave_a_torn_channel_table() -> None:
    """One scan can see both the old and new channel turned off."""
    with _running_client(channels_per_port=(3,), pre_enable=((1, "high"),)) as (server, _):
        client = _make_client(server)
        try:
            client.connect()
            client.set_active_waveform_channels([1])
            client.start_acquisition()
            assert _collect_blocks(client, timeout=2)
            reply = server._reply_for_channel
            changed = threading.Event()

            def switch_between_replies(channel: int, item: str) -> str:
                """Turn on 0 and turn off 2 just after returning 0's old state."""
                value = reply(channel, item)
                if channel == 0 and item == "tcpdataoutputenabledhigh" and not changed.is_set():
                    with server.lock:
                        server.flags[0, "high"] = True
                        server.flags[2, "high"] = False
                    changed.set()
                return value

            server._reply_for_channel = switch_between_replies
            # 先换到 2 触发重查，重查读过 0 后又从 2 换到 0，整表会短暂全关。
            with server.lock:
                server.flags[1, "high"] = False
                server.flags[2, "high"] = True
            assert changed.wait(2)
            blocks = _collect_blocks(client, timeout=1.5)
            assert blocks and blocks[-1].channel_indices.tolist() == [0], client.last_error
            assert client.rx_stats()["layout_gap_samples"] > 0
            for block in blocks:
                np.testing.assert_allclose(block.samples_uv, _expected_uv(0), atol=0.001)
        finally:
            client.disconnect()
