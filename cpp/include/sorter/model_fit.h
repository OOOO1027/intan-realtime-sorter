// 滚动模型拟合（PCA + GMM/KMeans + unit 对齐），移植自 Python _RollingModel._fit_snapshot。
// 与 sklearn 为功能等价（非逐位）：PCA 用 Eigen 协方差特征分解，GMM 用 EM(diag)+BIC 选 k。
#ifndef SORTER_MODEL_FIT_H
#define SORTER_MODEL_FIT_H

#include <cstdint>
#include <utility>
#include <vector>

#include "sorter/rolling_model.h"

namespace sorter {

using UnitCenter = std::pair<int32_t, std::vector<float>>;  // uid -> 原始波形空间中心 (W,)

struct FitResult {
    bool ok = false;
    ModelParams params;
    std::vector<UnitCenter> unit_centers;
    int32_t next_uid = 1;
    std::vector<float> projected;  // (N*D,) 调试/对拍用 PCA 投影
};

// features (N*W,) 行优先。prev_centers 上一轮单元中心（用于 unit_id 稳定对齐）。
FitResult fit_model(const std::vector<float>& features, int N, int W,
                    ClusterMethod method, int max_units,
                    const std::vector<UnitCenter>& prev_centers, int32_t next_uid,
                    float confidence = 0.55f);

}  // namespace sorter

#endif  // SORTER_MODEL_FIT_H
