# Intan 实时分选与多通道可视化伴侣程序

面向 **1024 通道 Intan RHD** 硬件与 **Intan RHX** 软件的实时多通道 Spike 分选与两级联动可视化工具。

> 保持官方原版 **Intan RHX** 不做源码修改，继续作为稳定的 GPU 加速采集与 `.rhd` 录盘底座；本程序通过 TCP 按需拉取轻量全局 Spike 事件和选中通道组的高通滤波波形，在独立进程中完成可插拔实时分选与多通道联合展示。

---

## 整体架构

```text
[1024 通道 Intan RHD 控制器] --(USB 3.0)--> [Intan RHX 原版（OpenCL GPU 滤波与录盘）]
                                                  │
        ┌── 5000 Command  (动态切通道/调阈值)  ◄──┤
        ├── 5001 Waveform (任意选中 16–64 通道) ──┼──► [BaseDataSource / RHXClient]
        └── 5002 Spike    (1024 通道轻量事件)  ──┘            │
                                                              ▼
                                                    [BoundedRingBuffer]
                                                   （满则丢旧帧，绝不阻塞 RHX）
                                                              │
                                        ┌─────────────────────┴─────────────────────┐
                                        ▼                                           ▼
                       [可插拔 BaseSpikeSorter 引擎]                 [1024 通道全局总览 + 搜索筛选]
                       (算法注册表支持热切换：PCA+GMM /              (支持跨区搜通道 / Top N 活跃
                        多通道空间算法 / SpikeInterface 混合校准)     通道一键拉流联合展示)
                                        │                                           │
                                        └─────────────────────┬─────────────────────┘
                                                              ▼
                                    [多通道对比网格 + 跨通道联合时间轴 Raster 视图]
```

## 快速上手（本地离线模拟）

需要 Python `>=3.10` 和 [`uv`](https://docs.astral.sh/uv/)：

```bash
uv sync --extra dev
uv run ruff check src tests scripts/check_rhx.py
uv run pytest -v
uv run intan-realtime-sorter --list-sorters
uv run intan-realtime-sorter --mock --seconds 2.0 --channels 8 --sorter pca_gmm_online
```

> **Windows 提示**：若默认 `%LOCALAPPDATA%\uv\cache` 遇到权限拒绝（`os error 5`），可临时指定工作区缓存目录：`set UV_CACHE_DIR=.uv-cache`（PowerShell 为 `$env:UV_CACHE_DIR=".uv-cache"`）。

## 扩展接入新分选算法包

所有分选算法均通过 [sorting/base.py](src/intan_realtime_sorter/sorting/base.py) 中的 `BaseSpikeSorter` 与 [sorting/registry.py](src/intan_realtime_sorter/sorting/registry.py) 热插拔，**无需改动 `core/`、`io/` 或 `ui/`**：

1. 继承 `BaseSpikeSorter` 并实现 `configure`、`calibrate(blocks)`、`process_block(block)`；
2. 加上 `@register_sorter` 装饰器即可自动出现在 CLI 与 UI 算法下拉菜单中；
3. 支持三类算法路线：轻量单通道算法（如内置 `pca_gmm_online`）、多通道联合算法（利用 `ProbeGeometry`）、以及“重型离线开源包（如 `SpikeInterface` / `MountainSort5` / `Kilosort4`）校准建模板 + 实时模板匹配”的混合模式。

## 目录结构与模块分工

| 路径 | 职责说明 | 主要负责人 |
|---|---|---|
| `src/intan_realtime_sorter/core/` | 冻结的数据契约（`types.py` 含 `ProbeGeometry`）与无阻塞缓冲 `BoundedRingBuffer` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/base.py` | 抽象数据源接口 `BaseDataSource` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/mock_source.py` | 1024 通道离线合成信号模拟推流器 | `@OOOO1027` |
| `src/intan_realtime_sorter/io/rhx_client.py` | Intan RHX 实时 TCP 客户端（`5000`/`5001`/`5002` 端口） | `@hllwlc` |
| `src/intan_realtime_sorter/sorting/` | `BaseSpikeSorter` 插件契约、注册表与默认在线分选实现 | `@OOOO1027` |
| `src/intan_realtime_sorter/ui/` | `PySide6 + pyqtgraph` 两级联动多通道实时界面（含搜索联合展示与 Raster） | `@OOOO1027` |
| `scripts/check_rhx.py` | 零第三方依赖的 Intan RHX TCP 端口连通性探针 | `@hllwlc` |
| `docs/` | 实验室硬件参数档案与面向实验员的使用手册 | `@hllwlc` |
| `tests/` 与 `.github/workflows/` | 接口契约与分选测试、CI 检查、Windows 打包自动发布 | `@OOOO1027` |

## 协作开发流程

1. 所有新功能从 `main` 拉出独立分支（例如 `feat/rhx-tcp-client`），不要直接向 `main` 强推。
2. 未经 PR 评审同意，不要修改 `core/types.py`、`io/base.py` 或 `sorting/base.py` 的接口契约。
3. 提交 Pull Request 前，务必本地跑通 `uv run ruff check src tests` 与 `uv run pytest -v`。
4. 打 `v*` 版本标签后，GitHub Actions 会自动编译打包 Windows 免安装 `.zip` 并挂载到仓库 **Releases**，供实验室其他同学直接下载运行。
