# 实验室使用手册（草稿）

主要负责人：`@hllwlc`

## 快速使用步骤（面向实验操作同学）

1. 打开本 GitHub 仓库右侧 **Releases** 页面，下载最新版的 `IntanRealtimeSorter-*-win64.zip` 并解压到任意文件夹。
2. 照常打开 **Intan RHX** 软件，完成硬件连接与探针配置，并在菜单中开启 **Network / TCP Server**（默认端口 `5000`、`5001`、`5002`）。
3. 双击运行解压目录中的 `IntanRealtimeSorter.exe`，点击界面左上角的 **连接（Connect）**。
4. 在左侧 **1024 通道全局热图**中点击有神经元发放的电极区域，点击 **校准分选（Calibrate Sort）**，即可在右侧主网格中同屏对比查看原始 Spike 与分选后的各神经元波形。

*（待 Issue #4 界面完成后，将补充 Intan RHX TCP 设置截图与软件界面操作标注图。）*
