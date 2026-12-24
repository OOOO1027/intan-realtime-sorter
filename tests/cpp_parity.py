"""C++ 检波器对拍工具：导出波形块二进制 + Python 参考检波 + 比对 C++ 输出。

用法::

    python -m tests.cpp_parity export <npz> <bindir> --threshold -20
    # 编译并运行 C++: parity_detect <bindir>/blocks.bin <bindir>/cpp_spikes.bin
    python -m tests.cpp_parity compare <bindir>
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from intan_realtime_sorter.core.types import WaveformBlock
from intan_realtime_sorter.sorting.online_sorter import _StreamingBlockDetector

BLOCK_MAGIC = 0x534F5254
SPIKE_MAGIC = 0x5350494B


def load_blocks(path: str):
    data = np.load(path, allow_pickle=True)
    samples = data["samples_uv"]
    channels = data["channel_indices"]
    ts = data["timestamp_start"]
    sr = float(data["sample_rate_hz"])
    blocks = []
    if samples.dtype == object:
        for i in range(len(samples)):
            blocks.append(WaveformBlock(int(ts[i]), sr,
                                        np.asarray(channels[i], dtype=np.int32),
                                        np.asarray(samples[i], dtype=np.float32)))
    else:
        ch = np.asarray(channels, dtype=np.int32)
        for i in range(samples.shape[0]):
            blocks.append(WaveformBlock(int(ts[i]), sr, ch,
                                        np.ascontiguousarray(samples[i], dtype=np.float32)))
    return blocks, sr


def export(npz: str, bindir: str, threshold: float) -> None:
    blocks, sr = load_blocks(npz)
    C = blocks[0].samples_uv.shape[0]
    T = blocks[0].samples_uv.shape[1]
    channels = blocks[0].channel_indices.astype(np.int32)
    out = Path(bindir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "blocks.bin", "wb") as f:
        f.write(struct.pack("<iiiii", BLOCK_MAGIC, 1, len(blocks), C, T))
        f.write(struct.pack("<dd", sr, threshold))
        f.write(channels.tobytes())
        for b in blocks:
            f.write(struct.pack("<q", int(b.timestamp_start)))
            f.write(np.ascontiguousarray(b.samples_uv, dtype=np.float32).tobytes())

    det = _StreamingBlockDetector()
    thr = {int(c): threshold for c in channels}
    ref = []
    for b in blocks:
        snips, _, _ = det.process_block(b, thresholds_uv=thr)
        ref.extend(snips)
    with open(out / "ref_spikes.bin", "wb") as f:
        f.write(struct.pack("<ii", SPIKE_MAGIC, len(ref)))
        for s in ref:
            f.write(struct.pack("<qi", int(s.timestamp), int(s.channel_index)))
            f.write(np.asarray(s.waveform_uv, dtype=np.float32).tobytes())
    print(f"export: blocks={len(blocks)} C={C} T={T} thr={threshold} ref_spikes={len(ref)}")


def _read_spikes(path: Path):
    data = path.read_bytes()
    magic, count = struct.unpack_from("<ii", data, 0)
    assert magic == SPIKE_MAGIC, "bad spike magic"
    off = 8
    spikes = []
    for _ in range(count):
        ts, ch = struct.unpack_from("<qi", data, off)
        off += 12
        wf = np.frombuffer(data, dtype=np.float32, count=60, offset=off).copy()
        off += 60 * 4
        spikes.append((ts, ch, wf))
    return spikes


def compare(bindir: str) -> None:
    out = Path(bindir)
    ref = _read_spikes(out / "ref_spikes.bin")
    cpp = _read_spikes(out / "cpp_spikes.bin")
    print(f"ref={len(ref)} cpp={len(cpp)}")
    if len(ref) != len(cpp):
        print("FAIL: spike 数量不一致")
        return
    mism_ts = mism_wf = 0
    max_wf_err = 0.0
    for (rts, rch, rwf), (cts, cch, cwf) in zip(ref, cpp):
        if rts != cts or rch != cch:
            mism_ts += 1
        err = float(np.max(np.abs(rwf - cwf))) if rwf.shape == cwf.shape else 1e9
        max_wf_err = max(max_wf_err, err)
        if err > 1e-3:
            mism_wf += 1
    print(f"时间戳/通道不一致={mism_ts}  波形不一致={mism_wf}  最大波形误差={max_wf_err:.6f}µV")
    print("PASS" if mism_ts == 0 and mism_wf == 0 else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "compare"])
    ap.add_argument("npz", nargs="?")
    ap.add_argument("bindir")
    ap.add_argument("--threshold", type=float, default=-20.0)
    args = ap.parse_args()
    if args.mode == "export":
        export(args.npz, args.bindir, args.threshold)
    else:
        compare(args.bindir)


if __name__ == "__main__":
    main()
