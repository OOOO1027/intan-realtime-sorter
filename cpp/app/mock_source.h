// C++ 模拟数据源（对应 Python MockDataSource）：合成模板 + 噪声生成波形块。
#ifndef APP_MOCK_SOURCE_H
#define APP_MOCK_SOURCE_H

#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

#include "block_source.h"
#include "sorter/types.h"

namespace app {

class MockSource : public BlockSource {
public:
    MockSource(int num_channels, double sample_rate = 30000.0, int block_len = 128);

    bool start(std::string& err) override;
    void stop() override;
    bool running() const { return running_; }
    int num_channels() const override { return C_; }
    double sample_rate() const override { return sr_; }
    int64_t dropped() const override { return 0; }
    int block_len() const { return T_; }

    // 按实时节奏产出块（poll 形式，供统一 Worker 循环）。
    std::vector<sorter::WaveformBlock> poll_waveform_blocks(int max_blocks) override;

    // 生成下一块（实时节奏由调用方控制）；timestamp 递增。
    sorter::WaveformBlock next_block();

private:
    int C_;
    double sr_;
    int T_;
    int64_t ts_ = 0;
    bool running_ = false;
    std::mt19937 rng_{7};
    std::vector<std::vector<float>> templates_;  // 2 个 spike 模板 (60,)
    std::chrono::steady_clock::time_point last_emit_;
};

}  // namespace app

#endif  // APP_MOCK_SOURCE_H
