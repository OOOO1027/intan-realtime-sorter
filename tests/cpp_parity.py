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


PRED_MAGIC = 0x50524544
UID_MAGIC = 0x55494453


def export_predict(npz: str, bindir: str, threshold: float) -> None:
    from intan_realtime_sorter.sorting.online_models import _RollingModel

    blocks, sr = load_blocks(npz)
    det = _StreamingBlockDetector()
    per_ch: dict[int, list] = {}
    for b in blocks:
        snips, _, _ = det.process_block(b, thresholds_uv=threshold)
        for s in snips:
            per_ch.setdefault(int(s.channel_index), []).append(s.waveform_uv)
    ch = max(per_ch, key=lambda c: len(per_ch[c]))
    waves = per_ch[ch]
    model = _RollingModel("gmm", max_units=4)
    for w in waves:
        model.add(w)
    model.fit()
    assert model.ready, "模型未拟合成功"
    W = model._pca_mean.shape[0]
    D = model._pca_components.shape[0]
    K = model._means.shape[0]
    comp_uid = [int(model._comp_uid.get(k, 0)) for k in range(K)]
    feats = np.asarray(waves, dtype=np.float32)
    ref_uids = [int(model.predict(w)[0]) for w in waves]

    out = Path(bindir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pred_input.bin", "wb") as f:
        f.write(struct.pack("<iiiiii", PRED_MAGIC, 0, W, D, K, 1))
        f.write(struct.pack("<ff", float(model.confidence), float(model._reject_radius)))
        f.write(model._pca_mean.astype(np.float32).tobytes())
        f.write(model._pca_components.astype(np.float32).tobytes())
        f.write(model._means.astype(np.float32).tobytes())
        f.write(model._variances.astype(np.float32).tobytes())
        f.write(model._weights.astype(np.float32).tobytes())
        f.write(np.asarray(model._centers, dtype=np.float32).tobytes())
        f.write(np.asarray(comp_uid, dtype=np.int32).tobytes())
        f.write(struct.pack("<i", len(feats)))
        f.write(feats.tobytes())
    with open(out / "ref_uids.bin", "wb") as f:
        f.write(struct.pack("<ii", UID_MAGIC, len(ref_uids)))
        f.write(np.asarray(ref_uids, dtype=np.int32).tobytes())
    print(f"export_predict: ch={ch} W={W} D={D} K={K} feats={len(feats)} "
          f"units={sorted(set(ref_uids))}")


def compare_predict(bindir: str) -> None:
    out = Path(bindir)
    rd = out.joinpath("ref_uids.bin").read_bytes()
    cd = out.joinpath("cpp_uids.bin").read_bytes()
    rmagic, rn = struct.unpack_from("<ii", rd, 0)
    cmagic, cn = struct.unpack_from("<ii", cd, 0)
    assert rmagic == UID_MAGIC and cmagic == UID_MAGIC
    ref = np.frombuffer(rd, dtype=np.int32, count=rn, offset=8)
    cpp = np.frombuffer(cd, dtype=np.int32, count=cn, offset=8)
    mism = int(np.sum(ref != cpp))
    print(f"ref={rn} cpp={cn} unit_id不一致={mism}")
    print("PASS" if mism == 0 else "FAIL")


FIT_MAGIC = 0x4649544D


def _busiest_channel_waves(npz: str, threshold: float, pick: str = "busiest", channel: int = -1):
    blocks, sr = load_blocks(npz)
    det = _StreamingBlockDetector()
    per_ch: dict[int, list] = {}
    for b in blocks:
        snips, _, _ = det.process_block(b, thresholds_uv=threshold)
        for s in snips:
            per_ch.setdefault(int(s.channel_index), []).append(s.waveform_uv)
    if channel >= 0:
        ch = channel
    elif pick == "median":
        counts = sorted(len(v) for v in per_ch.values())
        target = counts[len(counts) // 2]
        ch = min(per_ch, key=lambda c: abs(len(per_ch[c]) - target))
    else:
        ch = max(per_ch, key=lambda c: len(per_ch[c]))
    return ch, per_ch[ch]


def export_fit(
    npz: str, bindir: str, threshold: float, pick: str = "busiest", channel: int = -1
) -> None:
    from intan_realtime_sorter.sorting.online_models import _RollingModel

    ch, waves = _busiest_channel_waves(npz, threshold, pick, channel)
    model = _RollingModel("gmm", max_units=4)
    for w in waves:
        model.add(w)
    model.fit()
    feats = np.asarray(waves, dtype=np.float32)
    ref_uids = [int(model.predict(w)[0]) for w in waves]
    N, W = feats.shape
    out = Path(bindir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "fit_input.bin", "wb") as f:
        f.write(struct.pack("<iiiii", FIT_MAGIC, N, W, 4, 0))
        f.write(feats.tobytes())
    with open(out / "ref_uids.bin", "wb") as f:
        f.write(struct.pack("<ii", UID_MAGIC, N))
        f.write(np.asarray(ref_uids, dtype=np.int32).tobytes())
    print(f"export_fit: ch={ch} N={N} W={W} ref_units={sorted(set(ref_uids))}")


def compare_fit(bindir: str) -> None:
    from sklearn.metrics import adjusted_rand_score

    out = Path(bindir)
    rd = out.joinpath("ref_uids.bin").read_bytes()
    cd = out.joinpath("cpp_uids.bin").read_bytes()
    _, rn = struct.unpack_from("<ii", rd, 0)
    _, cn = struct.unpack_from("<ii", cd, 0)
    ref = np.frombuffer(rd, dtype=np.int32, count=rn, offset=8)
    cpp = np.frombuffer(cd, dtype=np.int32, count=cn, offset=8)
    ari = adjusted_rand_score(ref, cpp)
    print(f"ref={rn} cpp={cn} ref簇数={len(set(ref))} cpp簇数={len(set(cpp))} ARI={ari:.4f}")
    print("PASS" if ari >= 0.80 else "FAIL")


def _read_sorter_spikes(path: Path):
    data = path.read_bytes()
    magic, count = struct.unpack_from("<ii", data, 0)
    assert magic == SPIKE_MAGIC
    off = 8
    ts = np.empty(count, dtype=np.int64)
    ch = np.empty(count, dtype=np.int32)
    uid = np.empty(count, dtype=np.int32)
    wf = np.empty((count, 60), dtype=np.float32)
    for i in range(count):
        ts[i], ch[i], uid[i] = struct.unpack_from("<qii", data, off)
        off += 16
        wf[i] = np.frombuffer(data, dtype=np.float32, count=60, offset=off)
        off += 240
    return ts, ch, uid, wf


def export_sorter(bindir: str, batch: int = 0) -> None:
    from intan_realtime_sorter.sorting import create_sorter

    out = Path(bindir)
    data = (out / "blocks.bin").read_bytes()
    magic, ver, nblocks, C, T = struct.unpack_from("<iiiii", data, 0)
    sr, thr = struct.unpack_from("<dd", data, 20)
    off = 36 + 4 * C
    blocks = []
    channels = np.frombuffer(data, dtype=np.int32, count=C, offset=36)
    for b in range(nblocks):
        ts = struct.unpack_from("<q", data, off)[0]
        off += 8
        samples = np.frombuffer(data, dtype=np.float32, count=C * T, offset=off).reshape(C, T)
        off += 4 * C * T
        blocks.append(WaveformBlock(ts, sr, channels, np.ascontiguousarray(samples)))
    sorter = create_sorter("online_gmm", max_units=4)
    sorter.configure(sample_rate_hz=sr, thresholds_uv=thr)
    import time
    t0 = time.perf_counter()
    ref = []
    if batch > 0:
        for i in range(0, nblocks, batch):
            ref.extend(sorter.process_blocks(blocks[i:i + batch]))
    else:
        for blk in blocks:
            ref.extend(sorter.process_block(blk))
    py_ms = (time.perf_counter() - t0) * 1000
    with open(out / "ref_sorter_spikes.bin", "wb") as f:
        f.write(struct.pack("<ii", SPIKE_MAGIC, len(ref)))
        for s in ref:
            f.write(struct.pack("<qii", int(s.timestamp), int(s.channel_index), int(s.unit_id)))
            f.write(np.asarray(s.waveform_uv, dtype=np.float32).tobytes())
    print(f"export_sorter: blocks={nblocks} thr={thr} spikes={len(ref)} python_time={py_ms:.1f}ms")


def compare_sorter(bindir: str) -> None:
    from sklearn.metrics import adjusted_rand_score

    out = Path(bindir)
    rts, rch, ruid, rwf = _read_sorter_spikes(out / "ref_sorter_spikes.bin")
    cts, cch, cuid, cwf = _read_sorter_spikes(out / "cpp_spikes.bin")
    print(f"ref={len(rts)} cpp={len(cts)}")
    if len(rts) != len(cts):
        print("FAIL: spike 数量不一致")
        return
    det_mism = int(np.sum((rts != cts) | (rch != cch)))
    wf_err = float(np.max(np.abs(rwf - cwf)))
    ari = adjusted_rand_score(ruid, cuid)
    print(f"检波(ts/ch)不一致={det_mism} 最大波形误差={wf_err:.6f}µV unit_ARI={ari:.4f}")
    print("PASS" if det_mism == 0 and wf_err < 1e-3 else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "compare", "export_predict", "compare_predict",
                                     "export_fit", "compare_fit", "export_sorter",
                                     "compare_sorter"])
    ap.add_argument("npz", nargs="?")
    ap.add_argument("bindir")
    ap.add_argument("--threshold", type=float, default=-20.0)
    ap.add_argument("--pick", choices=["busiest", "median"], default="busiest")
    ap.add_argument("--channel", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "export":
        export(args.npz, args.bindir, args.threshold)
    elif args.mode == "compare":
        compare(args.bindir)
    elif args.mode == "export_predict":
        export_predict(args.npz, args.bindir, args.threshold)
    elif args.mode == "compare_predict":
        compare_predict(args.bindir)
    elif args.mode == "export_fit":
        export_fit(args.npz, args.bindir, args.threshold, args.pick, args.channel)
    elif args.mode == "compare_fit":
        compare_fit(args.bindir)
    elif args.mode == "export_sorter":
        export_sorter(args.bindir, args.batch)
    else:
        compare_sorter(args.bindir)


if __name__ == "__main__":
    main()
