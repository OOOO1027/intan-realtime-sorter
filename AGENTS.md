# 协作开发与 AI Agent 工程规范

本规范同时约束人类协作者与双方使用的 AI 编程助手，确保并行开发不冲突、实时采集不掉帧。

## 1. 目录与模块所有权

- **`@OOOO1027` 负责**：
  - `src/intan_realtime_sorter/core/`
  - `src/intan_realtime_sorter/io/base.py`
  - `src/intan_realtime_sorter/io/mock_source.py`
  - `src/intan_realtime_sorter/sorting/`
  - `src/intan_realtime_sorter/ui/`
  - `src/intan_realtime_sorter/app.py`
  - `tests/`
  - `.github/workflows/`
- **`@hllwlc` 负责**：
  - `src/intan_realtime_sorter/io/rhx_client.py`
  - `scripts/check_rhx.py`
  - `docs/hardware-profile.md`
  - `docs/user-guide.md`

开发时请严格在各自负责的目录内修改；如需跨模块调整，请先在 PR 中说明。

## 2. 冻结的数据与插件契约

- **严禁私自修改** `src/intan_realtime_sorter/core/types.py` 中的 dataclass 字段名、单位（`µV`）、数组形状（`WaveformBlock` 为 `(C, T)`，`SpikeSnippet` 为 `(W,)`，`ProbeGeometry` 为 `(N, 2)`）和数据类型（`np.int32`、`np.float32`）。
- 未经 `@OOOO1027` 评审确认，**严禁修改** `src/intan_realtime_sorter/io/base.py`（`BaseDataSource`）和 `src/intan_realtime_sorter/sorting/base.py`（`BaseSpikeSorter`）的方法签名、参数或返回值类型。
- 新增分选算法必须通过 `sorting/registry.py` 中的 `@register_sorter` 注册，禁止绕过 `BaseSpikeSorter` 在 `ui/` 或 `app.py` 中硬编码算法细节。

## 3. 实时线程与 TCP 通信安全红线

- 在 `src/intan_realtime_sorter/io/`（尤其是 `rhx_client.py`）中，TCP 接收线程**只允许做三件事**：
  1. 从 socket 读取原始字节；
  2. 使用向量化 `numpy.frombuffer` 批量解包（禁止 Python 逐采样点 `for` 循环）；
  3. 将解包结果推入 `BoundedRingBuffer`。
- `BoundedRingBuffer` 在缓冲区满时会自动覆盖丢弃最旧的显示帧，确保下游处理变慢时**绝不反向阻塞 Intan RHX 内部 FIFO**、绝不影响原始 `.rhd` 录盘。
- **严禁**在 TCP 接收线程中执行 Spike 分选、scikit-learn 计算、文件写日志或调用任何 GUI 接口。

## 4. 数据与隐私安全边界

- **严禁**将真实神经电生理记录文件（`.rhd`、`.rhs`、`.dat`、`.bin`、`.nwb`、`.npy`、`.npz`、`.h5`、`.mat`）以及真实个人姓名、私人聊天记录提交到本公开仓库。
- 离线回放与测试样本请放在被 `.gitignore` 忽略的 `local_samples/` 或 `data/` 目录中。

## 5. 提交 PR 前必检命令

每次向 `main` 提交 Pull Request 前，必须先在本地确认以下两项检查全部通过：

```bash
ruff check src tests
pytest -v
```
