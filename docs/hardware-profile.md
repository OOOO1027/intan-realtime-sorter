# 实验室硬件与 Intan RHX 环境档案

主要负责人：`@hllwlc`（对应 Issue #1）

请在正式编写 TCP 协议解析与界面默认布局前，结合实验室采集主机实测情况填写以下基础信息。

## 1. 硬件与探针配置

- **采集控制器型号**：例如 Intan RHD Recording Controller（1024 通道）
- **当前启用的 Headstage 端口**：例如 Ports A–H（或实际使用的端口）
- **实际同时采集通道总数**：`____`
- **采样率（Hz）**：`____`（例如 `30000` 或 `20000`）
- **探针几何排布与分组方式**：单通道电极 / 四极电极（Tetrode）/ 高密度线性硅探针（`__` shank × `__` 位点）

## 2. 采集工作站配置

- **操作系统**：Windows 10 / 11 / Linux
- **CPU 型号**：`____`
- **内存大小**：`____`
- **GPU（OpenCL 加速卡）**：`____`
- **Intan RHX 软件版本**：`____`

## 3. 已有 Spike 数据格式与 TCP 探测记录

- **现有样本数据格式**：`.rhd` / One File Per Channel / Open Ephys
- **多通道主网格建议默认同屏通道数**：`16` / `32` / `64` 通道
- **`scripts/check_rhx.py` 实测输出摘要**（基于 Intan RHX 3.5.2 Playback 回放模式，`ControllerRecordUSB3`，A 端口 32 通道 @ `20000` Hz，全通道阈值 `-70 µV`）：
  - Command 端口（`5000`）采样率与状态返回：`get sampleratehertz` -> `Return: SampleRateHertz 20000`；`get runmode` -> `Return: RunMode RunMode Run`；回放文件仅包含 A 端口（32 通道），B–D 报 `0`，E–H 报 `Unrecognized parameter`（客户端已改为逐端口探测）。
  - Waveform 端口（`5001`）首包头信息与格式备注：收到 1024 字节，前 16 字节 hex `087af02e004e2f00018020802580847f`；魔数 `0x2EF07A08`（小端 `TCPWaveformMagicNumber`），时间戳 `0x002F4E00`（`3,100,160`），采样字在 `32768`（`0 µV`，`0.195 µV/count`）附近；每帧 = 4 B 时间戳 + 2 B × 启用通道数，每块 = 4 B 魔数 + 128 帧。
  - Spike 端口（`5002`）首包头信息与格式备注：收到 14 字节，hex `0f71e23a412d303138395e2f0001`；魔数 `0x3AE2710F`（`TCPSpikeMagicNumber`）+ 5 B ASCII 通道名 `A-018` + 4 B 时间戳 `0x002F5E39` + 1 B `spike_id = 1`，与源码 14 字节定长结构一致。
  - 端到端连续采集验证（32 路 HIGH + 32 路 Spike，10.0 s）：实收 `1550` 块（`154.9` 块/s ≈ `20000 / 128`），形状 `(32, 128)` `float32`，跨块时间戳零跳变，采样范围 `-78.58 … 77.81 µV`，收到 `9` 个 Spike 事件（`spike_id` 1–4），`dropped_count == 0`、`last_error is None`。（注：1024 通道全量 Spike 接收仍待实验室 1024 通道真机控制器补测。）
