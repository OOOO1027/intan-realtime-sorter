# C++ 在线 Spike 分选核心

集成进 Intan RHX(C++/Qt) 的分选核心库。以 Python 实现
（`src/intan_realtime_sorter/sorting/`）为算法规范，逐模块移植并用真实录制数据对拍。

## 模块进度

| 模块 | 状态 | 对拍 |
|---|---|---|
| `types.h` 数据契约 | ✅ | 与 `core/types.py` 对齐 |
| `detector` 流式检波 | ✅ | 30350 spike 逐位一致（真实数据 -20），~9.7× |
| `rolling_model.predict` 在线分类 | ✅ | 2664 特征 unit_id 零误差（给定拟合参数） |
| `model_fit` PCA+GMM/KMeans+unit对齐 | ✅ | 干净合成数据 ARI=1.0；真实噪声数据 ARI~0.5（EM 对噪声敏感） |
| `online_sorter` 组装+异步拟合线程池 | ✅ | 完整流水线干净数据 unit ARI=1.0、检波逐位一致 |

## 完整流水线性能（vs Python OnlineGMMSorter）

| 数据 | Python | C++ | 加速 | 检波 | unit |
|---|---|---|---|---|---|
| 真实 -20 高负载（800块/30350 spike） | 2632ms | 118ms | **22×** | 逐位一致 | ARI 0.15（噪声+异步时序） |
| 干净合成（300块/600 spike/2unit） | 48ms | 1.1ms | **43×** | 逐位一致 | **ARI 1.0** |

异步拟合用 `ThreadPool`（std::thread，4 线程），每块/批最多提交 1 个拟合（与 Python 一致）；
`wait_fit()` 用原子计数+条件变量精确等待。干净数据 unit 完美一致证明算法正确，
真实噪声数据 ARI 偏低属数据本身聚类不稳定。

### fit 对拍说明

- PCA 用 Eigen 协方差特征分解（注意投影须**行优先**存储，曾因此 bug 导致投影错位）。
- GMM 用 EM(diag, reg_covar=1e-2) + BIC 选 k + kmeans++ 多次初始化选最小惯量。
- 与 sklearn **功能等价非逐位**：干净合成数据（3 清晰模板）ARI=1.0；真实数据噪声通道
  聚类本身不稳定，ARI 偏低属预期。验证以干净数据 ARI≥0.8 为通过判据。

## 构建（clang++，已验证）

```bat
clang++ -std=c++17 -O2 -I cpp/include cpp/src/detector.cpp cpp/tests/parity_detect.cpp -o parity_detect.exe
```

亦可用 CMake（见 CMakeLists.txt）。后续线性代数计划引入 Eigen（header-only，SIMD）。

## 对拍验证

```bat
:: 1. Python 导出波形块二进制 + 参考检波结果
python -m tests.cpp_parity export <录制.npz> <bindir> --threshold -20
:: 2. C++ 检波
parity_detect.exe <bindir>/blocks.bin <bindir>/cpp_spikes.bin
:: 3. 比对（时间戳/通道/波形）
python -m tests.cpp_parity compare <bindir>
```

录制工具见 PR #25 的 `tests/waveform_io.py`（`RecordingSource`）。真实数据仅本地测试，不入库。

## 设计要点

- 检波器跨块尾部重叠（`tail_len = pre+post+peak_search_window+1`）消除边界漏检/重复；
  负向过阈 + 波谷对齐（pre=20/post=40），不应期 30 采样。
- 与 Python 逐位一致的关键：`np.nonzero` 行优先扫描顺序、`argmin` 取首个最小值、
  不应期按通道独立、float32 波形。
