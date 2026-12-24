#include "mock_source.h"

#include <cmath>

namespace app {

MockSource::MockSource(int num_channels, double sample_rate, int block_len)
    : C_(num_channels), sr_(sample_rate), T_(block_len) {
    // 两个合成 spike 模板（60 采样）：窄双相 / 宽三相。
    std::vector<float> t1(60), t2(60);
    for (int i = 0; i < 60; ++i) {
        float x = static_cast<float>(i);
        t1[i] = -130.0f * std::exp(-((x - 20) * (x - 20)) / 9.0f)
                + 38.0f * std::exp(-((x - 30) * (x - 30)) / 50.0f);
        t2[i] = -220.0f * std::exp(-((x - 22) * (x - 22)) / 49.0f)
                + 60.0f * std::exp(-((x - 12) * (x - 12)) / 18.0f)
                + 30.0f * std::exp(-((x - 38) * (x - 38)) / 80.0f);
    }
    templates_ = {t1, t2};
}

void MockSource::start() { running_ = true; }
void MockSource::stop() { running_ = false; }

sorter::WaveformBlock MockSource::next_block() {
    sorter::WaveformBlock blk;
    blk.timestamp_start = ts_;
    blk.sample_rate_hz = sr_;
    blk.num_channels = C_;
    blk.block_len = T_;
    blk.channel_indices.resize(C_);
    blk.samples_uv.assign(static_cast<size_t>(C_) * T_, 0.0f);
    std::normal_distribution<float> noise(0.0f, 8.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    int block_idx = static_cast<int>(ts_ / T_);
    for (int ch = 0; ch < C_; ++ch) {
        blk.channel_indices[ch] = ch;
        float* row = blk.row(ch);
        for (int t = 0; t < T_; ++t) row[t] = noise(rng_);
        // 每通道约每 3 块注入一条 spike（模板交替）。
        if ((block_idx + ch) % 3 == 0 && T_ >= 90) {
            const auto& tpl = templates_[(ch % 2)];
            for (int i = 0; i < 60; ++i) row[30 + i] += tpl[i];
        }
    }
    ts_ += T_;
    return blk;
}

}  // namespace app
