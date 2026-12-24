// 在线 Spike 分选核心数据类型（与 Python core/types.py 契约对齐）。
// WaveformBlock 样本形状 (C, T) 行优先；SpikeSnippet 波形 (W,)；单位 µV。
#ifndef SORTER_TYPES_H
#define SORTER_TYPES_H

#include <cstdint>
#include <vector>

namespace sorter {

struct WaveformBlock {
    int64_t timestamp_start = 0;
    double sample_rate_hz = 30000.0;
    std::vector<int32_t> channel_indices;   // (C,)
    std::vector<float> samples_uv;          // (C*T,) 行优先
    int num_channels = 0;
    int block_len = 0;

    float* row(int ch) { return samples_uv.data() + static_cast<size_t>(ch) * block_len; }
    const float* row(int ch) const {
        return samples_uv.data() + static_cast<size_t>(ch) * block_len;
    }
};

struct SpikeSnippet {
    int64_t timestamp = 0;
    int32_t channel_index = 0;
    std::vector<float> waveform_uv;         // (W,)
    int32_t unit_id = 0;
    std::vector<float> feature_coords;      // (D,) PCA 特征坐标（可空）
};

}  // namespace sorter

#endif  // SORTER_TYPES_H
