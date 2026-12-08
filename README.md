# Intan Realtime Sorter

Real-time multi-channel spike sorting and two-level visualization companion for **1024-channel Intan RHD** setups running **Intan RHX**.

> Keep Intan RHX unmodified as the stable GPU-accelerated acquisition & `.rhd` recording engine, while streaming lightweight spike events and on-demand HIGH-pass channel subsets over TCP to a decoupled sorting & visualization companion.

---

## Architecture Overview

```text
[1024-ch Intan RHD Controller] --(USB 3.0)--> [Intan RHX (Unmodified, OpenCL GPU)]
                                                 │
         ┌── 5000 Command  (switch subset/thr) ◄─┤
         ├── 5001 Waveform (selected 16-64ch)  ──┼──► [BaseDataSource / RHXClient]
         └── 5002 Spike    (1024ch events)     ──┘            │
                                                               ▼
                                                    [BoundedRingBuffer]
                                                               │
                                         ┌─────────────────────┴─────────────────────┐
                                         ▼                                           ▼
                         [Two-Stage Online Spike Sorter]              [1024ch Activity Overview]
                         (1. Calibrate PCA+GMM templates)             (Click region -> switch
                         (2. Real-time vectorized match)               active 5001 subset)
                                         │                                           │
                                         └─────────────────────┬─────────────────────┘
                                                               ▼
                                             [Multi-Channel Raw vs Sorted Grid UI]
```

## Quickstart (Local Simulation)

Requires Python `>=3.10` and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
uv run intan-realtime-sorter --mock --seconds 2.0 --channels 8
```

## Repository Layout & Ownership

| Path | Responsibility | Primary Owner |
|---|---|---|
| `src/intan_realtime_sorter/core/` | Frozen data contracts (`types.py`) & `BoundedRingBuffer` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/base.py` | Abstract `BaseDataSource` interface | `@OOOO1027` |
| `src/intan_realtime_sorter/io/mock_source.py` | 1024-ch offline synthetic simulator | `@OOOO1027` |
| `src/intan_realtime_sorter/io/rhx_client.py` | Live Intan RHX TCP client (`5000`/`5001`/`5002`) | `@hllwlc` |
| `src/intan_realtime_sorter/sorting/` | Spike detection, PCA+GMM calibration, fast matching | `@OOOO1027` |
| `src/intan_realtime_sorter/ui/` | `PySide6 + pyqtgraph` two-level multi-channel GUI | `@OOOO1027` |
| `scripts/check_rhx.py` | Zero-dependency Intan RHX TCP connectivity probe | `@hllwlc` |
| `docs/` | Hardware profile checklist & lab user guide | `@hllwlc` |
| `tests/` & `.github/workflows/` | Contract/sorter tests, CI, Windows `.zip` releases | `@OOOO1027` |

## Collaboration Workflow

1. Create a feature branch from `main` (e.g., `feat/rhx-tcp-client`).
2. Never modify `core/types.py` or `io/base.py` contracts without coordinating via PR.
3. Run `uv run ruff check src tests` and `uv run pytest -v` before opening a Pull Request.
4. Tagged releases (`v*`) automatically package a standalone Windows executable `.zip` via GitHub Actions under **Releases** for lab members.
