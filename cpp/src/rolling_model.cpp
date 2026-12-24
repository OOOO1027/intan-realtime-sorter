#include "sorter/rolling_model.h"

#include <algorithm>
#include <cmath>

namespace sorter {

int32_t RollingModel::predict(const float* feature, std::vector<float>* projected_out) const {
    const ModelParams& p = p_;
    if (!p.ready || p.pca_mean.empty() || p.pca_components.empty()) return 0;
    const int W = p.W, D = p.D, K = p.K;

    // PCA 投影 projected = (vec - pca_mean) @ pca_components.T  （float32，与 numpy 一致）
    std::vector<float> proj(D);
    for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        const float* comp = p.pca_components.data() + static_cast<size_t>(d) * W;
        for (int w = 0; w < W; ++w) acc += (feature[w] - p.pca_mean[w]) * comp[w];
        proj[d] = acc;
    }
    if (projected_out) *projected_out = proj;

    if (p.method == ClusterMethod::Kmeans) {
        if (p.centers.empty()) return 0;
        int best = 0;
        float best_dist = 1e30f;
        for (int k = 0; k < K; ++k) {
            float s = 0.0f;
            const float* c = p.centers.data() + static_cast<size_t>(k) * D;
            for (int d = 0; d < D; ++d) { float diff = c[d] - proj[d]; s += diff * diff; }
            float dist = std::sqrt(s);
            if (dist < best_dist) { best_dist = dist; best = k; }
        }
        if (best_dist > p.reject_radius) return 0;
        return p.comp_uid[best];
    }

    if (p.means.empty() || p.variances.empty() || p.weights.empty()) return 0;
    const float two_pi = 6.283185307179586f;
    std::vector<float> logp(K);
    float max_logp = -1e30f;
    for (int k = 0; k < K; ++k) {
        const float* mean = p.means.data() + static_cast<size_t>(k) * D;
        const float* var = p.variances.data() + static_cast<size_t>(k) * D;
        float s = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = std::max(var[d], 1e-6f);
            float diff = proj[d] - mean[d];
            s += diff * diff / v + std::log(two_pi * v);
        }
        float lp = -0.5f * s + std::log(std::max(p.weights[k], 1e-12f));
        logp[k] = lp;
        max_logp = std::max(max_logp, lp);
    }
    float sum = 0.0f;
    int best = 0;
    float best_proba = -1.0f;
    for (int k = 0; k < K; ++k) {
        float pr = std::exp(logp[k] - max_logp);
        logp[k] = pr;
        sum += pr;
    }
    for (int k = 0; k < K; ++k) {
        float pr = logp[k] / sum;
        if (pr > best_proba) { best_proba = pr; best = k; }
    }
    if (best_proba < p.confidence) return 0;
    return p.comp_uid[best];
}

}  // namespace sorter
