# Intan 实时分选与多通道可视化

在一台电脑上查看多通道放电活动、比较原始脉冲与分选模板，并检查单元的时间分布。可以从合成信号开始，也可以直接打开本地 `.rhd` 文件，或连接 Intan RHX（官方采集软件）。原始数据录制仍由 RHX 管理。

**先确认版本。** 本文对应 `0.2.0.dev0` 开发版。旧版下载包可能缺少文件选择、64 路紧凑视图和联调导出。请用窗口标题或 `--version` 核对。当前开发版尚未发布，1024 通道控制器仍待实测。

![合成信号演示。左侧为全阵列热图，右上为原始与分选波形，右下为单通道工作台](docs/images/workbench.png)

## 第一次运行

**Windows 免安装包**　拿到对应版本的 `IntanRealtimeSorter-v*-win64.zip` 后，完整解压，保留 `_internal`，双击 `IntanRealtimeSorter.exe`。正式版可在 [Releases（版本发布页）](https://github.com/OOOO1027/intan-realtime-sorter/releases)核对。找不到对应版本时请使用源码方式。

**从源码运行**　安装 [uv（Python 环境管理工具）](https://docs.astral.sh/uv/)，进入含 `pyproject.toml` 的仓库根目录。建议使用 Python 3.11。

```bash
uv sync --locked --python 3.11 --extra ui --extra dev
uv run --no-sync intan-realtime-sorter --version
uv run --no-sync intan-realtime-sorter
```

默认已连接「离线模拟」。点击 **开始采集**，看到灰白波形后点击 **校准分选**。等待采样及模型拟合完成，观察彩色单元并双击通道查看详情。用 **导出联调记录** 保存本地摘要。

| 目标 | 操作 | 应看到的结果 |
|---|---|---|
| 播放本地记录 | 停止采集，点「打开回放…」，选择经授权的单文件 `.rhd`，点「开始回放」 | 标题显示文件的通道数、采样率。无需开启 RHX |
| 连接官方软件 | 先断开模拟源，按[使用手册](docs/user-guide.md)核对阈值和端口 | 「Intan RHX」连接后开始采集，观察实际通道数 |
| 对比更多通道 | 选「网格通道」或「Top 64」 | 超过 32 路切换为 8 列紧凑网格，最多显示 64 路波形 |
| 检查本机环境 | 运行 `uv run --no-sync intan-realtime-sorter --smoke-ui` | 使用合成信号离屏检测界面、校准、绘图及退出，成功时输出 `UI smoke passed` |

**连接 RHX 会修改所选通道的阈值和网络输出。** 先核对采集方案，避免在正式记录中首次试用。切换通道组可能短暂中断波形。界面丢弃计数、分选计算时间和 RHX 录盘连续性需要分别检查。

## 实验室验收与性能

- [使用手册](docs/user-guide.md)涵盖安装、两种回放方式、连接、校准、通道选择和故障排查。
- [联调清单](docs/lab-checklist.md)列出现场测试步骤、记录口径及未验证项。请单独保存硬件档案和现场记录，不要将其随包分发。
- [基准说明](docs/benchmark.md)与[完整示例报告](docs/benchmark-example.json)记录合成数据生成条件、依赖和单块耗时。示例中 8 组有 2 组未通过严格的 5 毫秒门槛，不能据此承诺硬实时性能或真实分选准确率。

## 开发、测试与打包

```bash
uv run --no-sync intan-realtime-sorter --list-sorters
uv run --no-sync intan-realtime-sorter --mock --seconds 2 --channels 8
uv run --no-sync ruff check src tests scripts
uv run --no-sync pytest -v
```

分选插件继承 `BaseSpikeSorter`，实现配置、校准和逐块处理等接口，用 `@register_sorter` 注册，并在 `sorting/__init__.py` 导入插件模块。新增实现须通过插件列表和回归测试。冻结的数据和抽象接口变更需经评审。真实记录、样本名称和本机路径请勿提交。

在 **64 位 Windows** 电脑的源码目录运行以下命令。构建脚本检查解压后的程序版本、插件、模拟采集和界面自检。通过后生成 `dist/IntanRealtimeSorter-v<版本>-win64.zip`，已有同名文件时可用 `--output-dir` 指定其他目录。

```powershell
uv run --locked --python 3.11 --extra ui --extra build python scripts/build_windows.py
```

向主分支发起拉取请求后，可在 GitHub Actions（自动化工作流）的 Windows Bundle 任务中下载通过验证的临时测试包，保留 7 天。该任务只有仓库读取权限，不会创建正式发布版本。
