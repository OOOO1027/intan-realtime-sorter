"""本地 .rhd 文件头解析与 RHDReplaySource 契约测试（使用临时合成 v3.2 RHD 文件）。"""

from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np

from intan_realtime_sorter.io.base import BaseDataSource
from intan_realtime_sorter.io.rhd_replay import RHDReplaySource, read_rhd_header


def _write_qstring(buf: bytearray, text: str) -> None:
    if not text:
        buf.extend(struct.pack("<I", 0xFFFFFFFF))
        return
    encoded = text.encode("utf-16-le")
    buf.extend(struct.pack("<I", len(encoded)))
    buf.extend(encoded)


def _build_synthetic_rhd(
    path: Path,
    num_channels: int = 4,
    num_blocks: int = 8,
    spike_slices: list[tuple[int, int, int]] | None = None,
) -> None:
    buf = bytearray()
    buf.extend(struct.pack("<I", 0xC6912702))
    buf.extend(struct.pack("<hh", 3, 2))
    buf.extend(struct.pack("<f", 20000.0))
    # freq settings (26B) + notch (2B) + impedance (8B)
    buf.extend(b"\x00" * 36)
    for _ in range(3):
        _write_qstring(buf, "")
    buf.extend(struct.pack("<hh", 0, 0))  # num_temp=0, eval_board_mode=0
    _write_qstring(buf, "none")

    # 1 个信号组：Port A
    buf.extend(struct.pack("<h", 1))
    _write_qstring(buf, "Port A")
    _write_qstring(buf, "A")
    buf.extend(struct.pack("<hhh", 1, num_channels, num_channels))
    for ch in range(num_channels):
        name = f"A-{ch:03d}"
        _write_qstring(buf, name)
        _write_qstring(buf, name)
        buf.extend(struct.pack("<hhhhhh", ch, ch, 0, 1, ch, 0))
        buf.extend(struct.pack("<hhhh", 0, -50, 0, 0))
        buf.extend(struct.pack("<ff", 100000.0, 0.0))

    spb = 128
    rng = np.random.default_rng(11)
    injections = (
        spike_slices
        if spike_slices is not None
        else [(blk, 45, 51) for blk in range(num_blocks)]
    )
    for blk in range(num_blocks):
        ts = np.arange(blk * spb, (blk + 1) * spb, dtype="<i4")
        buf.extend(ts.tobytes())
        amp = np.full((num_channels, spb), 32768, dtype="<u2")
        noise = rng.integers(-25, 25, size=(num_channels, spb))
        amp = (amp.astype(np.int32) + noise).astype("<u2")
        for b_idx, start_i, end_i in injections:
            if b_idx == blk:
                # 通道 0 注入明显的负向尖峰 (~ -200 uV -> ~ -1025 counts)
                amp[0, start_i:end_i] = 32768 - 1025
        buf.extend(amp.tobytes())

    path.write_bytes(bytes(buf))


def test_read_rhd_header_and_replay_source_contract(tmp_path: Path) -> None:
    rhd_file = tmp_path / "synthetic_test.rhd"
    _build_synthetic_rhd(rhd_file, num_channels=4, num_blocks=10)

    hdr = read_rhd_header(rhd_file)
    assert (hdr.version_major, hdr.version_minor) == (3, 2)
    assert hdr.sample_rate_hz == 20000.0
    assert hdr.samples_per_block == 128
    assert len(hdr.channels) == 4
    assert hdr.num_data_blocks == 10

    source = RHDReplaySource(rhd_path=rhd_file, realtime=False, loop=True)
    assert isinstance(source, BaseDataSource)
    meta = source.connect()
    assert meta.num_channels == 4
    assert meta.sample_rate_hz == 20000.0

    # 验证同步迭代器
    sync_blocks = list(source.iter_filtered_blocks(max_blocks=4))
    assert len(sync_blocks) == 4
    sync_blocks[0].validate()

    source.start_acquisition()
    try:
        time.sleep(0.05)
        blocks = source.poll_waveform_blocks(max_blocks=32)
        events = source.poll_spike_events(max_events=1024)
        assert len(blocks) > 0
        assert len(events) > 0
        for blk in blocks:
            blk.validate()

        source.set_active_waveform_channels([1, 3])
        deadline = time.monotonic() + 2.0
        found_switched = False
        while time.monotonic() < deadline:
            for blk in source.poll_waveform_blocks(max_blocks=256):
                if list(blk.channel_indices) == [1, 3]:
                    found_switched = True
                    break
            if found_switched:
                break
            time.sleep(0.01)
        assert found_switched is True
    finally:
        source.disconnect()
        assert source.is_connected() is False


def test_rhd_replay_catches_block_boundary_sample_zero_crossing(tmp_path: Path) -> None:
    # 通过扫描不同跨块偏移，构造一个滤波后恰好在块 2 首样点（index 0）发生向下过阈的 .rhd 文件
    target_rhd: Path | None = None
    expected_boundary_ts: list[int] = []
    for raw_start in range(120, 129):
        cand_path = tmp_path / f"boundary_{raw_start}.rhd"
        injections = []
        if raw_start + 6 <= 128:
            injections.append((1, raw_start, raw_start + 6))
        else:
            injections.append((1, raw_start, 128))
            injections.append((2, 0, raw_start + 6 - 128))
        _build_synthetic_rhd(cand_path, num_channels=2, num_blocks=4, spike_slices=injections)
        probe = RHDReplaySource(rhd_path=cand_path, active_channels=[0], realtime=False, loop=False)
        probe.connect()
        blks = list(probe.iter_filtered_blocks())
        probe.disconnect()

        all_ch0 = np.concatenate([b.samples_uv[0] for b in blks])
        crossings = np.nonzero((all_ch0[1:] <= -50.0) & (all_ch0[:-1] > -50.0))[0] + 1
        boundary_hits = [int(ts) for ts in crossings.tolist() if ts % 128 == 0]
        if boundary_hits:
            target_rhd = cand_path
            expected_boundary_ts = boundary_hits
            break

    assert target_rhd is not None and expected_boundary_ts

    source = RHDReplaySource(rhd_path=target_rhd, active_channels=[0], realtime=False, loop=False)
    source.connect()
    source.start_acquisition()
    try:
        collected_ts: set[int] = set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            for ev in source.poll_spike_events(max_events=256):
                if ev.channel_index == 0:
                    collected_ts.add(ev.timestamp)
            if all(ts in collected_ts for ts in expected_boundary_ts):
                break
            time.sleep(0.01)
        assert all(ts in collected_ts for ts in expected_boundary_ts), (
            f"未检出块边界首样点过阈 {expected_boundary_ts}，实收={sorted(collected_ts)}"
        )
    finally:
        source.disconnect()


def test_rhd_replay_realtime_clock_accuracy(tmp_path: Path) -> None:
    rhd_file = tmp_path / "timing_test.rhd"
    # 60 块 * 128 样本 / 20000 Hz = 0.384 s
    _build_synthetic_rhd(rhd_file, num_channels=2, num_blocks=60, spike_slices=[])

    source = RHDReplaySource(rhd_path=rhd_file, realtime=True, loop=False)
    source.connect()
    t0 = time.perf_counter()
    source.start_acquisition()
    try:
        received = 0
        deadline = t0 + 2.0
        while received < 60 and time.perf_counter() < deadline:
            blks = source.poll_waveform_blocks(max_blocks=64)
            received += len(blks)
            if received < 60:
                time.sleep(0.005)
        elapsed_s = time.perf_counter() - t0
        assert received == 60
        assert 0.33 <= elapsed_s <= 0.50, f"实时回放速度异常：耗时 {elapsed_s:.3f}s（理论 0.384s）"
    finally:
        source.disconnect()
