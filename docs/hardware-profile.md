# Lab Hardware & Intan RHX Profile

Primary owner: `@hllwlc` (Issue #1)

Please fill in the verified setup details from the lab acquisition workstation before finalizing TCP parsing and UI defaults.

## 1. Hardware & Probe Setup

- **Controller model**: e.g. Intan RHD Recording Controller (1024-ch)
- **Active headstage ports**: e.g. Ports A–H (or subset)
- **Total active amplifier channels**: `____`
- **Sample rate (Hz)**: `____` (e.g. `30000` or `20000`)
- **Probe geometry / channel grouping**: Single electrodes / Tetrodes / Linear silicon probe (`__` shanks x `__` sites)

## 2. Workstation Environment

- **OS**: Windows 10 / 11 / Linux
- **CPU**: `____`
- **RAM**: `____`
- **GPU (OpenCL)**: `____`
- **Intan RHX version**: `____`

## 3. Existing Spike Data & TCP Probe Notes

- **Format of existing sample recordings**: `.rhd` / One File Per Channel / Open Ephys
- **Recommended default active subset size for grid view**: `16` / `32` / `64` channels
- **`scripts/check_rhx.py` output summary**:
  - Command port (`5000`) sample rate response: `____`
  - Waveform port (`5001`) header / packet notes: `____`
  - Spike port (`5002`) header / packet notes: `____`
