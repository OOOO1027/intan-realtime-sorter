# Intan 实时分选

Intan RHX 负责采集与 `.rhd` 录盘。本软件在另一进程读取尖峰事件和高通波形，显示全阵列活动、逐道波形、软件分组和质量统计。默认**只读**。识别到的道数、收到事件的道数和实际计算波形的道数可以不同，使用时请核对本段覆盖范围。

[使用手册](docs/user-guide.md) · [构型映射表](docs/channel-mapping.md) · [RHX 台架对照](docs/lab-bench-checklist.md) · [实验员试用](docs/trial-checklist.md)

## 快速上手

1. 在 RHX 的 **Network → Remote TCP Control → Data Output** 选择需要的放大器 HIGH 高通波形和 SPK 尖峰事件。命令、波形、事件端口默认为 5000、5001、5002。确认处于 Pending。Add All 一起选入的 AUX、VDD、模拟和数字通道也能接收，会跳过这些附加列。
2. 解压整个 Windows 包，启动 `IntanRealtimeSorter.exe`。如有接线 CSV，在“预处理 → 导入构型映射表”选文件。保持**只读**，点“连接”。采集、录盘或正式回放由 RHX 控制。首次收到核对过的波形后再看状态和滞后。
3. 左侧点选或搜索通道，双击右侧通道行开详情。点“在 Snaps 打开”进入独立单道页。两处显示器件、版号、丝号、触点、并线等 13 项。未导入或未匹配时显示“未知”。四通道联合优先按明确并线和物理邻道分组，缺行单列。无表时标“按编号相邻假定”。
4. 点“导出”核对分段和通道，选择目录。导出覆盖整个会话，含“清除数据”之前的分段。换源或重连前先导出。通道表保留原生名、构型、文件指纹 `map_sha256` 和联合组成员。另有事件、单元、分段汇总、缺口、跳过、待确认事件及 JSON 清单。联合模式还导出独立单道事件和单元供对照。

## 模式与阈值

热图、通道行、前五和 Top16/Top32 全表只用一种速率。只要本段有一道具备有效的独立事件覆盖，全表就用事件率。没有事件覆盖的道即使有 HIGH 波形，也显示“未知”，不参加排名。全表都没有有效事件覆盖时，统一用本地检峰率。只读模式下，若只给部分道开了 SPK，请在 RHX 里给要看的道都开 SPK，或都不开，只用 HIGH 波形做本地检峰。

- 只读只查询 RHX，选道限已开 HIGH。预处理默认开启坏道屏蔽、50 Hz 奇次谐波陷波和好道中位数参考，关闭同步伪迹抑制。自动阈值默认取噪声的 −4.5 倍，可选 −3.5 倍或手动设置。只读时每秒按有效噪声更新，只影响本软件检峰。
- 可写限授权联调，会调整 RHX 输出、端口和阈值。默认自动模式连接时保留设备原有阈值。仅在首次有效估计、打开自动、改倍数、清除数据或校准时自动写入，其间固定。可写手动模式会应用所设阈值。
- 播完、停止或断开后仍可改全局阈值。软件只记下预设，下次开始时生效，不清空末段画面，也不改已保存的结果。此时更换构型表要到下次连接才生效。
- “未确认”表示尚未取得可靠的设备回读，沿用最近确认值。“未知”表示缺少构型或有效测量依据。写阈值期间的 5002 事件在 `pending_events.csv` 单列为“阈值写入过渡”，不计入前后两段。

## 源码运行

项目要求 Python ≥3.10，打包使用 3.11。在仓库根目录用 [uv](https://docs.astral.sh/uv/) 安装依赖。Windows 中文检出路径请先设 `PYTHONPATH`，以免 Python 3.11 误读可编辑安装的目录。以下为 PowerShell 命令。

```powershell
uv sync --python 3.11 --extra dev --extra ui --extra build
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONUTF8 = "1"
uv run intan-realtime-sorter-cli --list-sorters
uv run intan-realtime-sorter --channels 32 --sorter online_gmm
```

以下两条从源码启动开发窗口，任选一条。正式包不含 devtools。

```powershell
uv run python -m devtools.run_gui --demo 64 standard_2unit
uv run python -m devtools.run_gui --replay "本地目录\样例.rhd"
```

离屏测试用虚拟窗口。请在另一个终端执行，或执行后关闭该终端。

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "$env:WINDIR\Fonts"
uv run python -m pytest -q -p no:cacheprovider
uv run ruff check src tests devtools scripts
uv run intan-realtime-sorter-cli --smoke-test
```

## 分选插件

实现 [BaseSpikeSorter](src/intan_realtime_sorter/sorting/base.py) 的配置、校准和分选接口，在[注册表](src/intan_realtime_sorter/sorting/registry.py)注册，再在算法目录中声明界面可用的单道和联合模式。联合分选通过 `ProbeGeometry.group_ids` 取得分组。

## 内置分选算法（算法 × 模式）

界面把“聚类算法”和“单通道独立 / 四通道联合”拆成两个下拉框，组合由
[sorting/catalog.py](src/intan_realtime_sorter/sorting/catalog.py) 统一映射：

| 算法 | 单通道 | 四通道联合 | 工作方式 |
|---|---|---|---|
| PCA + GMM | online_gmm | online_gmm_multichannel | PCA + 在线滚动 GMM，**无需校准** |
| PCA + K-means | online_kmeans | online_kmeans_multichannel | PCA + 在线滚动 K-means，**无需校准** |
| PCA + Bayesian EM | online_bayes | online_bayes_multichannel | PCA + 在线滚动贝叶斯 GMM，**无需校准** |
| 模板匹配（校准） | pca_gmm_online | spatial_pca_gmm | 校准建均值波形模板 + 在线距离匹配 |

前三种算法在线学习。U0 表示未分组，计入检出总数，不计入组数。选择模板匹配后可点“校准分选”。K-means 可设置最大聚类数，范围 1–8，默认 4。

四通道联合时，同一联合组的各道都显示该组分出的单元组数。导入构型表后按表确定同组通道。每个单元组在总数里只计一次。“已分选”只选这些单元组的主道。

## 目录结构与模块分工

| 路径 | 职责说明 | 主要负责人 |
|---|---|---|
| `src/intan_realtime_sorter/core/` | 冻结的数据契约（`types.py` 含 `ProbeGeometry`）与无阻塞缓冲 `BoundedRingBuffer` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/base.py` | 抽象数据源接口 `BaseDataSource` | `@OOOO1027` |
| `src/intan_realtime_sorter/io/rhx_client.py` | Intan RHX 实时 TCP 客户端（`5000`/`5001`/`5002` 端口） | `@hllwlc` |
| `src/intan_realtime_sorter/sorting/` | `BaseSpikeSorter` 插件契约、注册表与默认在线分选实现 | `@OOOO1027` |
| `src/intan_realtime_sorter/ui/` | `PySide6 + pyqtgraph` 多通道实时界面（逐通道视图、TDT Snaps、搜索联合展示） | `@OOOO1027` |
| `scripts/check_rhx.py` | 零第三方依赖的 Intan RHX TCP 端口连通性探针 | `@hllwlc` |
| `docs/` | 实验室硬件参数档案与面向实验员的使用手册 | `@hllwlc` |
| `devtools/` | 仅开发/测试使用：MockDataSource 与离线全链路脚本，不随 release 打包 | `@OOOO1027` |
| `tests/` 与 `.github/workflows/` | 接口契约与分选测试、CI 检查、Windows 打包自动发布 | `@OOOO1027` |

## 协作开发流程

1. 所有新功能从 `main` 拉出独立分支（例如 `feat/rhx-tcp-client`），不要直接向 `main` 强推。
2. 未经 PR 评审同意，不要修改 `core/types.py`、`io/base.py` 或 `sorting/base.py` 的接口契约。
3. 提交 Pull Request 前，务必本地跑通 `uv run ruff check src tests devtools scripts` 与 `uv run pytest -v`。
4. 打 `v*` 版本标签后，GitHub Actions 会自动编译打包 Windows 免安装 `.zip` 并挂载到仓库 **Releases**，供实验室其他同学直接下载运行。
