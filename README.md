# Intan 实时分选与多通道可视化伴侣程序

面向 **1024 通道 Intan RHD** 硬件与 **Intan RHX** 软件的实时多通道 Spike 分选与两级联动可视化工具。

> 保持官方原版 **Intan RHX** 不做源码修改，继续作为稳定的 GPU 加速采集与 `.rhd` 录盘底座；本程序通过 TCP 按需拉取轻量全局 Spike 事件和选中通道组的高通滤波波形，在独立进程中完成实时分选与多通道同屏展示。

---

## 整体架构

```text
[1024 通道 Intan RHD 控制器] --(USB 3.0)--> [Intan RHX 原版（OpenCL GPU 滤波与录盘）]
                                                  │
        ┌── 5000 Command  (动态切通道/调阈值)  ◄──┤
        ├── 5001 Waveform (仅推选中 16–64 通道) ──┼──► [BaseDataSource / RHXClient]
        └── 5002 Spike    (1024 通道轻量事件)  ──┘            │
                                                              ▼
                                                    [BoundedRingBuffer]
                                                   （满则丢旧帧，绝不阻塞 RHX）
                                                              │
                                        ┌─────────────────────┴─────────────────────┐
                                        ▼                                           ▼
                        [两阶段在线 Spike 分选引擎]                   [1024 通道活跃度总览图]
                        (1. 短时校准 PCA+GMM 建模板)                  (点击活跃区域一键切换
                        (2. 毫秒级向量化模板匹配打 ID)                 5001 波形观察通道组)
                                        │                                           │
                                        └─────────────────────┬─────────────────────┘
                                                              ▼
                                            [多通道网格视图：原始 Spike vs 分选结果对比]
```

## 快速上手（本地离线模拟）

需要 Python `>=3.10` 和 [`uv`](https://docs.astral.sh/uv/)：

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
uv run intan-realtime-sorter --mock --seconds 2.0 --channels 8
```

## 目录结构与模块分工

| 路径 | 职责说明 | 主要负责人 |
|---|---|---|
| `src/intan_realtime_sorter/core/` | 冻结的数据契约（`types.py`）与无阻塞环形缓冲 `BoundedRingBuffer` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/base.py` | 抽象数据源接口 `BaseDataSource` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/mock_source.py` | 1024 通道离线合成信号模拟推流器 | `@OOOO1027` |
| `src/intan_realtime_sorter/io/rhx_client.py` | Intan RHX 实时 TCP 客户端（`5000`/`5001`/`5002` 端口） | `@hllwlc` |
| `src/intan_realtime_sorter/sorting/` | 阈值检波、PCA+GMM 校准建模板、向量化实时匹配 | `@OOOO1027` |
| `src/intan_realtime_sorter/ui/` | `PySide6 + pyqtgraph` 两级联动多通道实时界面 | `@OOOO1027` |
| `scripts/check_rhx.py` | 零第三方依赖的 Intan RHX TCP 端口连通性探针 | `@hllwlc` |
| `docs/` | 实验室硬件参数档案与面向实验员的使用手册 | `@hllwlc` |
| `tests/` 与 `.github/workflows/` | 接口契约与分选测试、CI 检查、Windows 打包自动发布 | `@OOOO1027` |

## 协作开发流程

1. 所有新功能从 `main` 拉出独立分支（例如 `feat/rhx-tcp-client`），不要直接向 `main` 强推。
2. 未经 PR 评审同意，不要修改 `core/types.py` 或 `io/base.py` 的接口契约。
3. 提交 Pull Request 前，务必本地跑通 `uv run ruff check src tests` 与 `uv run pytest -v`。
4. 打 `v*` 版本标签后，GitHub Actions 会自动编译打包 Windows 免安装 `.zip` 并挂载到仓库 **Releases**，供实验室其他同学直接下载运行。
