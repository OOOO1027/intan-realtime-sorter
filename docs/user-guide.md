# 实验室使用手册（草稿）

主要负责人：`@hllwlc`

## 快速使用步骤（面向实验操作同学）

1. 打开本 GitHub 仓库右侧 **Releases** 页面，下载最新版的 `IntanRealtimeSorter-*-win64.zip` 并解压到任意文件夹。
2. 照常打开 **Intan RHX** 软件，完成硬件连接与探针配置，并在菜单中开启 **Network / TCP Server**（默认端口 `5000`、`5001`、`5002`）。
3. 双击运行解压目录中的 `IntanRealtimeSorter.exe`，点击界面左上角的 **连接（Connect）**。
4. 在左侧 **32 块通道总览**中点击有神经元发放的方块，选择 **分选算法** 与 **单通道 / 多通道模式**（必要时调整“最大聚类数”）。PCA + GMM / K-means / Bayesian EM 是**在线算法**，开始采集后自动学习、无需校准；只有选择 **模板匹配（校准）** 时才会出现“校准分选”和自动校准开关。右侧每一行对应一个通道，依次展示叠加 Spike 波形、PCA 特征空间与该通道各分类的波形小窗（可横向滑动）。

*（待 Issue #4 界面完成后，将补充 Intan RHX TCP 设置截图与软件界面操作标注图。）*

## 联调与回放常见问题

1. **数据端口（5001 / 5002）自动拉起**：Intan RHX 中 `TCPWaveformDataSocket` 和 `TCPSpikeDataSocket` 默认为 `Disconnected`。本程序连接后会自动把断线策略设为 `Pending`，并在启动采集时通过 `5000` 命令端口将 `5001/5002` 切到 `Pending` 状态，一般无需逐个手动点击 Connect。
2. **回放模式（Playback）播到文件末尾**：若回放指针已停在文件末尾，远程下发运行指令会立即遇到 EOF 并报错（`Board must be running in order to stop`）。请先在 Intan RHX 界面点击 **Jump to Start** 回到起点后再点击 **Run**。
3. **重连节奏与端口占用排查**：旧客户端断开后，Intan RHX 约需 `0.2–1` 秒重新进入监听状态，本程序已内置自动退避重试；若日志提示数据端口当前处于 `Connected` 状态，说明端口正被其它客户端或未关闭的残留连接占用，请先关闭其它连接或在 RHX 的 **Remote TCP Control** 中复位对应端口。
