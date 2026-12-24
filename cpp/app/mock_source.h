// C++ 模拟数据源（对应 Python MockDataSource）：合成模板 + 噪声生成波形块。
#ifndef APP_MOCK_SOURCE_H
#define APP_MOCK_SOURCE_H

#include <cstdint>
#include <random>
#include <vector>

#include "sorter/types.h"

namespace app {

class MockSource {
public:
    MockSource(int num_channels, double sample_rate = 30000.0, int block_len = 128);

    void start();
    void stop();
    bool running() const { return running_; }
    int num_channels() const { return C_; }
    double sample_rate() const { return sr_; }
    int block_len() const { return T_; }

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
};

}  // namespace app

#endif  // APP_MOCK_SOURCE_H
