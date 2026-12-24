// 滚动 PCA + 聚类模型的在线分类（predict 热路径，移植自 Python _RollingModel.predict）。
// 给定与 Python 相同的拟合参数时，predict 逐位一致。拟合（PCA/GMM 训练）另行移植。
#ifndef SORTER_ROLLING_MODEL_H
#define SORTER_ROLLING_MODEL_H

#include <cstdint>
#include <vector>

namespace sorter {

enum class ClusterMethod { Gmm = 0, Kmeans = 1, Bayes = 2 };

// 拟合后的模型参数（由拟合阶段产出；对拍时从 Python 导出）。
struct ModelParams {
    ClusterMethod method = ClusterMethod::Gmm;
    int W = 0;                 // 波形长度
    int D = 0;                 // PCA 维数
    int K = 0;                 // 分量数
    bool ready = false;
    std::vector<float> pca_mean;        // (W,)
    std::vector<float> pca_components;  // (D*W,) 行优先
    std::vector<float> means;           // (K*D,) GMM
    std::vector<float> variances;       // (K*D,) GMM
    std::vector<float> weights;         // (K,)   GMM
    std::vector<float> centers;         // (K*D,) KMeans
    std::vector<int32_t> comp_uid;      // (K,) 分量->unit_id
    float confidence = 0.55f;
    float reject_radius = 1.0f;
};

class RollingModel {
public:
    void set_params(const ModelParams& p) { p_ = p; }
    const ModelParams& params() const { return p_; }

    // 返回 unit_id（0=未分选/拒绝）。projected_out 可选输出 PCA 投影 (D,)。
    int32_t predict(const float* feature, std::vector<float>* projected_out = nullptr) const;

private:
    ModelParams p_;
};

}  // namespace sorter

#endif  // SORTER_ROLLING_MODEL_H
