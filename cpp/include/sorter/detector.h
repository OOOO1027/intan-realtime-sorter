// 跨块连续 Spike 检波器（移植自 Python online_sorter._StreamingBlockDetector）。
// 通过尾部重叠缓存消除块边界漏检与重复触发；负向过阈 + 波谷对齐截取片段。
#ifndef SORTER_DETECTOR_H
#define SORTER_DETECTOR_H

#include <cstdint>
#include <atomic>
#include <unordered_map>
#include <vector>

#include "sorter/types.h"

namespace sorter {

struct DetectorParams {
    int pre_samples = 20;
    int post_samples = 40;
    int refractory_samples = 30;
    int peak_search_window = 12;
    float max_abs_artifact_uv = -1.0f;  // <0 表示不启用伪迹幅值剔除
};

// 检波完整输出：片段 + 拼接缓冲（供空间分选提取跨通道幅值）。
struct DetectionOutput {
    std::vector<SpikeSnippet> snippets;
    std::vector<float> combined;        // (C*comb_len,) 行优先（tail+block 拼接）
    int64_t combined_ts_start = 0;
    int comb_len = 0;
    int num_channels = 0;
    std::vector<int32_t> channel_indices;
};

class StreamingDetector {
public:
    explicit StreamingDetector(const DetectorParams& params = {});

    void reset();

    // 处理单个连续块，返回检出片段（unit_id=0）。thresholds 为每通道阈值（µV）。
    std::vector<SpikeSnippet> process_block(
        const WaveformBlock& block, const std::vector<float>& thresholds_uv);

    // 同 process_block，但额外返回拼接缓冲与时间基准（空间分选用）。
    DetectionOutput process_block_ex(
        const WaveformBlock& block, const std::vector<float>& thresholds_uv);

    void set_artifact_threshold(float uv) { p_.max_abs_artifact_uv = uv; }
    int64_t artifacts_suppressed() const { return artifacts_suppressed_.load(); }

private:
    DetectorParams p_;
    std::atomic<int64_t> artifacts_suppressed_{0};
    int search_window_;
    int tail_len_;
    std::vector<float> tail_;             // (C*tail_len,) 行优先
    int tail_channels_ = 0;
    int tail_len_actual_ = 0;
    int64_t tail_ts_start_ = 0;
    int64_t tail_end_ts_ = 0;
    int64_t next_cross_ts_ = 0;
    std::vector<int32_t> channel_indices_;
    std::unordered_map<int32_t, int64_t> next_allowed_ts_;
};

}  // namespace sorter

#endif  // SORTER_DETECTOR_H
