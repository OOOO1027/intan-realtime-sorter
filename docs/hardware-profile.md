# 实验室硬件与 Intan RHX 环境档案

主要负责人：`@hllwlc`（对应 Issue #1）

以下基础信息已按实验室采集主机实测填写，供 TCP 协议解析与界面默认布局参考。

> 实测环境：Intan RHX 3.5.2 **Playback 回放**（`F02_0403.rhd`），控制器 `ControllerRecordUSB3`，仅 A 端口 32 通道 @ `20000` Hz。1024 通道全量真机数据仍待实验室补测（见 §3）。

## 1. 硬件与探针配置

- **采集控制器型号**：Intan RHD Recording Controller（`ControllerRecordUSB3`）
- **当前启用的 Headstage 端口**：仅 Port A（B/C/D 通道数为 0，E–H 报 `Unrecognized parameter`）
- **实际同时采集通道总数**：`32`
- **采样率（Hz）**：`20000`
- **探针几何排布与分组方式**：待确认（本次为 `.rhd` 回放，文件未包含探针几何元数据；文件另含 `A-AUX1..3` 辅助通道）

## 2. 采集工作站配置

- **操作系统**：Windows 10 专业版 10.0.19045（64-bit）
- **CPU 型号**：AMD Ryzen 5 3600 6-Core
- **内存大小**：32 GB
- **GPU（OpenCL 加速卡）**：未启用（本程序 `pyqtgraph useOpenGL=False`，由 CPU 渲染；RHX 侧滤波与录盘不受影响）
- **Intan RHX 软件版本**：3.5.2

## 3. 已有 Spike 数据格式与 TCP 探测记录

- **现有样本数据格式**：`.rhd`（RHD 2.3，`F02_0403.rhd`，约 79.5 MB，时间范围 `00:02:00–00:03:00`）
- **多通道主网格建议默认同屏通道数**：`16`（32 通道真机时 `32` 亦可）
- **`scripts/check_rhx.py` 实测输出摘要**（Intan RHX 3.5.2 Playback 回放模式，`ControllerRecordUSB3`，A 端口 32 通道 @ `20000` Hz，全通道阈值 `-70 µV`）：
  - Command 端口（`5000`）：`get sampleratehertz` -> `Return: SampleRateHertz 20000`；`get runmode` -> `Return: RunMode Run`；`get type` -> `Return: Type ControllerRecordUSB3`；`a.numberamplifierchannels` -> `32`，`b/c/d` -> `0`，`e–h` 报 `Unrecognized parameter`（客户端已改为逐端口探测）。
  - 数据端口（`5001`/`5002`）：默认 `Disconnected`，需在 `Data Output` 页点 `Connect`，或由客户端下发 `set <socket>.Status Pending`；当时设置为 `StatusOnClientDisconnect=Pending`，断开后端口自动回到监听状态。当前版本默认只读，不会自动设置这两项，连接步骤见[使用手册](user-guide.md)。
  - Waveform 端口（`5001`）首包头信息与格式备注：收到 1024 字节，前 16 字节 hex `087af02e004e2f00018020802580847f`；魔数 `0x2EF07A08`（小端 `TCPWaveformMagicNumber`），时间戳 `0x002F4E00`（`3,100,160`），采样字在 `32768`（`0 µV`，`0.195 µV/count`）附近；32 路 `HIGH` 时为 `2177` words/block（`68` B/帧 = 4 B 时间戳 + 32 × uint16），每块 = 4 B 魔数 + 128 帧。
  - Spike 端口（`5002`）首包头信息与格式备注：收到 14 字节，hex `0f71e23a412d303138395e2f0001`；魔数 `0x3AE2710F`（`TCPSpikeMagicNumber`）+ 5 B ASCII 通道名 `A-018` + 4 B 时间戳 `0x002F5E39` + 1 B `spike_id = 1`，与源码 14 字节定长结构一致。
  - 端到端连续采集验证（32 路 HIGH + 32 路 Spike，10.0 s）：实收 `1550` 块（`154.9` 块/s ≈ `20000 / 128`），形状 `(32, 128)` `float32`，跨块时间戳零跳变，采样范围 `-78.58 … 77.81 µV`，收到 `9` 个 Spike 事件（`spike_id` 1–4），`dropped_count == 0`、`last_error is None`。（注：1024 通道全量 Spike 接收仍待实验室 1024 通道真机控制器补测。）
