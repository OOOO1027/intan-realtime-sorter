# 协作开发与 AI Agent 工程规范（C++/Qt）

本分支为**纯 C++/Qt6** 实现（无 Python）。规范约束人类协作者与 AI 编程助手。

## 1. 目录与模块

- `cpp/include/sorter/` + `cpp/src/`：分选核心（检波/PCA/GMM/KMeans/异步拟合/unit对齐/组装）。
- `cpp/app/`：Qt6 界面、RHX TCP 客户端、mock 源、状态仓、工作线程。
- `cpp/tests/`：C++ 对拍程序。
- `cpp/third_party/eigen/`：vendored Eigen（勿改）。

## 2. 数据契约（冻结）

- `sorter/types.h`：`WaveformBlock` 样本 `(C, T)` 行优先、`SpikeSnippet` 波形 `(W,)`、
  单位 **µV**、`int32_t` 通道索引、`float` 采样。修改字段/形状/单位须评审。
- 检波器与 predict 须与 Python 参考**逐位一致**（行优先扫描、argmin 取首个、按通道不应期、
  float32）；fit 为功能等价（干净数据 unit ARI≥0.8）。

## 3. 实时线程安全红线

- RHX TCP 接收线程（`rhx_client.cpp::recv_loop`）只做：recv 原始字节、向量化解包、
  推入有界缓冲。缓冲满则丢旧帧，**绝不反向阻塞 RHX**、不影响 `.rhd` 录盘。
- 禁止在接收线程做分选拟合、文件写日志或调用 GUI。
- 分选拟合在 `ThreadPool` 异步执行；状态仓 `StateStore` 用 mutex 保护跨线程访问。

## 4. 数据与隐私

- **严禁**将真实神经记录（`.rhd/.rhs/.dat/.bin/.nwb/.npy/.npz/.h5/.mat`）与真实姓名、
  私人聊天提交到公开仓库。离线样本放被 `.gitignore` 忽略的 `local_samples/` 或 `.scratch/`。

## 5. 构建与提交前必检

```bat
:: MSVC + Qt6 + CMake/Ninja
cmake -G Ninja -B build -DCMAKE_PREFIX_PATH=<Qt msvc2022_64> -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

- 提交前确保 C++ 构建通过、对拍程序验证一致。
- MSVC 须 `/utf-8`（源码含中文注释）与 `NOMINMAX`（winsock min/max 宏）。

## 6. 协作流程

- 新功能从 `main` 拉独立分支，不直接强推 `main`。
- 修改冻结契约须 PR 评审。
- Python 参考实现保留在 `main` 等分支，作为算法规范与对拍基准。
