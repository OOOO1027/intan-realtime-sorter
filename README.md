# Intan 实时 Spike 分选系统（C++/Qt）

面向 **1024 通道 Intan RHD** 硬件与 **Intan RHX** 软件的实时多通道 Spike 分选与可视化。
**纯 C++/Qt6 实现**，无 Python 依赖，独立编译运行。

> 保持官方原版 **Intan RHX** 作为采集与 `.rhd` 录盘底座；本程序通过 TCP（5000 命令 /
> 5001 波形 / 5002 Spike）拉取数据，在独立进程完成在线分选与多通道展示。

---

## 架构

```text
[Intan RHD 控制器] --USB3--> [Intan RHX 原版（GPU 滤波与录盘）]
                                  │
        ┌── 5000 Command  ◄───────┤
        ├── 5001 Waveform  ───────┼──► [app::RhxClient (Winsock TCP)]
        └── 5002 Spike     ───────┘            │
                                               ▼
                                  [app::Worker 采集线程]
                                               │
                                               ▼
                          [sorter::OnlineSorter (C++ 分选核心)]
                          检波 -> PCA+GMM/KMeans 滚动模型 -> unit 对齐
                          （异步拟合线程池，无 GIL，真并行）
                                               │
                                               ▼
                                  [app::StateStore 线程安全状态仓]
                                               │
                            ┌──────────────────┴──────────────────┐
                            ▼                                      ▼
              [多通道视图：8x8 分页网格]                [单通道视图：叠加波形+统计]
              每页 64 通道，右下角翻页                  通道选择 + 按 unit 上色
```

## 构建（Windows / MSVC / Qt6）

依赖：Visual Studio 2022+（MSVC）、Qt 6.x（msvc2022_64）、CMake、Ninja。
Eigen 3.4.0 已 vendored 于 `cpp/third_party/eigen`（header-only）。

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cd cpp\app
cmake -G Ninja -B build -DCMAKE_PREFIX_PATH=D:\Qt\6.10.1\msvc2022_64 -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\intan_sorter_gui.exe
```

> Qt DLL 需在 PATH（`D:\Qt\6.10.1\msvc2022_64\bin`）或用 `windeployqt` 部署。

## 运行

- 启动后默认连接本机 Intan RHX（127.0.0.1:5000）。RHX 需在回放/采集状态且有通道。
- RHX 不可用（空闲/无通道）时**自动回退 mock 合成数据**，便于无硬件演示。
- 标题栏显示当前数据源（RHX 控制器型号 / Mock）。

## 目录结构

| 路径 | 职责 |
|---|---|
| `cpp/include/sorter/` + `cpp/src/` | C++ 分选核心：`detector`（流式检波）、`rolling_model`（predict）、`model_fit`（PCA+GMM/KMeans+unit对齐）、`online_sorter`（组装）、`thread_pool`（异步拟合） |
| `cpp/app/` | Qt6 界面与采集：`rhx_client`（RHX TCP）、`mock_source`、`state_store`、`worker`、`multi_channel_panel`（分页网格）、`single_channel_panel`、`main` |
| `cpp/tests/` | C++ 对拍程序：`parity_detect/predict/fit/sorter`（与 Python 参考逐位/功能对拍） |
| `cpp/third_party/eigen/` | vendored Eigen 3.4.0 |

## 性能

C++ 分选核心相对原 Python 实现（同一真实录制数据对拍）：

| 数据 | Python | C++ | 加速 |
|---|---|---|---|
| 真实 -20 高负载（30350 spike） | 2632ms | 118ms | **22×** |
| 干净合成（600 spike） | 48ms | 1.1ms | **43×** |

检波与 predict 与 Python **逐位一致**；fit 为功能等价（干净数据 unit ARI=1.0）。

## 对拍验证

C++ 对拍程序（`cpp/tests/parity_*.cpp`）读取参考二进制数据验证一致性。参考数据由
Python 参考实现生成（Python 原型保留在 `main` 等分支）；干净合成数据可独立验证。

## 许可证

GPLv3（见 LICENSE）。集成进 Intan RHX（ also GPLv3）时许可证兼容。
