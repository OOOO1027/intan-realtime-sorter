// 四通道空间联合在线分选（移植自 Python _OnlineSpatialBase + SpatialMultiChannelSorter）。
// 连续 max_group_size 通道为一组（无几何时），组内共发去重保留负峰最深主通道，
// 联合特征 = [波形, 组内各通道峰值幅值]，每组独立 PCA+GMM 滚动模型（复用 ChannelModel）。
#ifndef SORTER_SPATIAL_SORTER_H
#define SORTER_SPATIAL_SORTER_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "sorter/detector.h"
#include "sorter/online_sorter.h"
#include "sorter/sorter_base.h"
#include "sorter/thread_pool.h"
#include "sorter/types.h"

namespace sorter {

struct SpatialConfig {
    ClusterMethod method = ClusterMethod::Gmm;
    int max_units_per_group = 6;
    int max_group_size = 4;
    int coincidence_samples = 8;
    int n_components = 3;
    SorterConfig model;          // 每组滚动模型参数（window/refit 等）
    DetectorParams detector;
};

class SpatialSorter : public ISorter {
public:
    explicit SpatialSorter(const SpatialConfig& cfg = {});
    ~SpatialSorter() override;

    void reset() override;
    std::vector<SpikeSnippet> process_block(
        const WaveformBlock& block, const std::vector<float>& thresholds) override;
    void wait_fit() override;
    void set_artifact_threshold(float uv) override { detector_.set_artifact_threshold(uv); }
    int64_t artifacts_suppressed() const override { return detector_.artifacts_suppressed(); }

private:
    int group_of(int ch) const { return ch / cfg_.max_group_size; }
    std::vector<int> group_channels(int gid, int num_channels) const;
    void request_one_fit();

    SpatialConfig cfg_;
    StreamingDetector detector_;
    std::mutex models_mtx_;
    std::map<int, std::unique_ptr<ChannelModel>> group_models_;
    ThreadPool fit_pool_;
    std::atomic<int> active_fits_{0};
    std::mutex wait_mtx_;
    std::condition_variable wait_cv_;
};

}  // namespace sorter

#endif  // SORTER_SPATIAL_SORTER_H
