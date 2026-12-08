# Collaboration & Agent Guidelines

This document defines strict engineering boundaries for both human contributors and AI coding agents working in `intan-realtime-sorter`.

## 1. Module Ownership

- **`@OOOO1027`**:
  - `src/intan_realtime_sorter/core/`
  - `src/intan_realtime_sorter/io/base.py`
  - `src/intan_realtime_sorter/io/mock_source.py`
  - `src/intan_realtime_sorter/sorting/`
  - `src/intan_realtime_sorter/ui/`
  - `src/intan_realtime_sorter/app.py`
  - `tests/`
  - `.github/workflows/`
- **`@hllwlc`**:
  - `src/intan_realtime_sorter/io/rhx_client.py`
  - `scripts/check_rhx.py`
  - `docs/hardware-profile.md`
  - `docs/user-guide.md`

Stay within your assigned directory when implementing features unless a change is explicitly coordinated in a PR.

## 2. Frozen Data Contracts

- Do **not** alter dataclass field names, units (`µV`), array shapes (`(C, T)` for `WaveformBlock`, `(W,)` for `SpikeSnippet`), or dtypes (`np.int32`, `np.float32`) in `src/intan_realtime_sorter/core/types.py`.
- Do **not** alter method names, parameter types, or return types in `src/intan_realtime_sorter/io/base.py` (`BaseDataSource`) without explicit PR review and approval from `@OOOO1027`.

## 3. Real-Time Threading & TCP Safety Rules

- In `src/intan_realtime_sorter/io/` (especially `rhx_client.py`), the TCP receive loop must **only**:
  1. Read bytes from sockets,
  2. Unpack buffers using vectorized `numpy.frombuffer`,
  3. Push unpacked objects into `BoundedRingBuffer`.
- `BoundedRingBuffer` automatically drops the oldest items when full so slow downstream consumers **never** back-pressure Intan RHX's internal FIFO or interrupt disk recording.
- **Never** run spike sorting, scikit-learn calls, file logging, or GUI operations inside the TCP receive thread.

## 4. Data & Privacy Hygiene

- **Never** commit real electrophysiology recordings (`.rhd`, `.rhs`, `.dat`, `.bin`, `.nwb`, `.npy`, `.npz`, `.h5`, `.mat`) or real names / private lab logs to this repository.
- Use small synthetic data or local ignored directories (`local_samples/`, `data/`) for offline playback testing.

## 5. Pre-PR Verification

Before opening any Pull Request against `main`, run and verify both checks pass locally:

```bash
ruff check src tests
pytest -v
```
