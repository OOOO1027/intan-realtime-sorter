#include "sorter/detector.h"

#include <algorithm>
#include <cmath>

namespace sorter {

StreamingDetector::StreamingDetector(const DetectorParams& params) : p_(params) {
    search_window_ = std::max(1, std::min(p_.peak_search_window, p_.post_samples));
    tail_len_ = p_.pre_samples + p_.post_samples + search_window_ + 1;
}

void StreamingDetector::reset() {
    tail_.clear();
    tail_channels_ = 0;
    tail_len_actual_ = 0;
    tail_ts_start_ = 0;
    tail_end_ts_ = 0;
    next_cross_ts_ = 0;
    channel_indices_.clear();
    next_allowed_ts_.clear();
}

std::vector<SpikeSnippet> StreamingDetector::process_block(
    const WaveformBlock& block, const std::vector<float>& thresholds_uv) {
    return process_block_ex(block, thresholds_uv).snippets;
}

DetectionOutput StreamingDetector::process_block_ex(
    const WaveformBlock& block, const std::vector<float>& thresholds_uv) {
    const int C = block.num_channels;
    const int T = block.block_len;
    DetectionOutput out;
    out.num_channels = C;
    out.channel_indices = block.channel_indices;
    std::vector<SpikeSnippet> snippets;
    if (C == 0 || T == 0) return out;

    const bool contiguous =
        !tail_.empty() && !channel_indices_.empty() &&
        block.timestamp_start == tail_end_ts_ &&
        block.channel_indices == channel_indices_;

    // 拼接 combined = tail + block（沿时间轴）。
    int64_t combined_ts_start;
    int min_cross_idx;
    int comb_len;
    std::vector<float> combined;
    if (contiguous) {
        comb_len = tail_len_actual_ + T;
        combined_ts_start = tail_ts_start_;
        min_cross_idx = std::max(
            p_.pre_samples, static_cast<int>(next_cross_ts_ - combined_ts_start));
        combined.resize(static_cast<size_t>(C) * comb_len);
        for (int ch = 0; ch < C; ++ch) {
            float* dst = combined.data() + static_cast<size_t>(ch) * comb_len;
            const float* trow = tail_.data() + static_cast<size_t>(ch) * tail_len_actual_;
            std::copy(trow, trow + tail_len_actual_, dst);
            std::copy(block.row(ch), block.row(ch) + T, dst + tail_len_actual_);
        }
    } else {
        next_allowed_ts_.clear();
        comb_len = T;
        combined_ts_start = block.timestamp_start;
        min_cross_idx = p_.pre_samples;
        combined = block.samples_uv;
    }

    const int safe_cross_end =
        std::max(min_cross_idx, comb_len - p_.post_samples - search_window_);

    if (safe_cross_end > min_cross_idx && comb_len >= p_.pre_samples + p_.post_samples) {
        // 逐通道、idx 升序扫描过阈点（与 np.nonzero 行优先顺序一致）。
        for (int ch = 0; ch < C; ++ch) {
            const float* trace = combined.data() + static_cast<size_t>(ch) * comb_len;
            const float thr = thresholds_uv[ch];
            const int32_t ch_idx = block.channel_indices[ch];
            for (int idx = min_cross_idx; idx < safe_cross_end; ++idx) {
                if (!(trace[idx] <= thr && trace[idx - 1] > thr)) continue;
                const int64_t cross_ts = combined_ts_start + idx;
                auto it = next_allowed_ts_.find(ch_idx);
                const int64_t allowed = (it != next_allowed_ts_.end()) ? it->second : combined_ts_start;
                if (cross_ts < allowed) continue;

                const int local_end = std::min(comb_len - p_.post_samples, idx + search_window_);
                int peak_idx = idx;
                float min_val = trace[idx];
                for (int k = idx + 1; k < local_end; ++k) {
                    if (trace[k] < min_val) { min_val = trace[k]; peak_idx = k; }
                }
                const int64_t peak_ts = combined_ts_start + peak_idx;
                next_allowed_ts_[ch_idx] = peak_ts + p_.refractory_samples;

                const int start = peak_idx - p_.pre_samples;
                const int end = peak_idx + p_.post_samples;
                if (start < 0 || end > comb_len) continue;
                SpikeSnippet snip;
                snip.timestamp = peak_ts;
                snip.channel_index = ch_idx;
                snip.waveform_uv.assign(trace + start, trace + end);
                snip.unit_id = 0;
                if (p_.max_abs_artifact_uv >= 0.0f) {
                    float mx = 0.0f;
                    for (float v : snip.waveform_uv) mx = std::max(mx, std::fabs(v));
                    if (mx > p_.max_abs_artifact_uv) { artifacts_suppressed_++; continue; }
                }
                snippets.push_back(std::move(snip));
            }
        }
    }

    // 更新尾部缓存。
    const int keep_len = std::min(comb_len, tail_len_);
    tail_channels_ = C;
    tail_len_actual_ = keep_len;
    tail_.resize(static_cast<size_t>(C) * keep_len);
    for (int ch = 0; ch < C; ++ch) {
        const float* src = combined.data() + static_cast<size_t>(ch) * comb_len + (comb_len - keep_len);
        float* dst = tail_.data() + static_cast<size_t>(ch) * keep_len;
        std::copy(src, src + keep_len, dst);
    }
    tail_ts_start_ = combined_ts_start + (comb_len - keep_len);
    tail_end_ts_ = combined_ts_start + comb_len;
    next_cross_ts_ = combined_ts_start + safe_cross_end;
    channel_indices_ = block.channel_indices;

    out.snippets = std::move(snippets);
    out.combined = std::move(combined);
    out.combined_ts_start = combined_ts_start;
    out.comb_len = comb_len;
    return out;
}

}  // namespace sorter
