// 线程安全状态仓（对应 Python UIStateStore 的多通道视图所需子集）。
#ifndef APP_STATE_STORE_H
#define APP_STATE_STORE_H

#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "sorter/types.h"

namespace app {

struct LabeledWave {
    std::vector<float> waveform;
    int32_t unit_id = 0;
};

class StateStore {
public:
    explicit StateStore(int num_channels) : num_channels_(num_channels) {}

    void record_snippets(const std::vector<sorter::SpikeSnippet>& snips);

    int num_channels() const { return num_channels_; }
    void set_num_channels(int n) { std::lock_guard<std::mutex> lk(mtx_); num_channels_ = n; }
    int64_t total_spikes() const;
    // 返回某通道近期分选波形（拷贝）。
    std::vector<LabeledWave> channel_waveforms(int ch, int max_waves) const;

private:
    mutable std::mutex mtx_;
    int num_channels_;
    int64_t total_spikes_ = 0;
    std::unordered_map<int, std::deque<LabeledWave>> waves_;
    static constexpr int kMaxWaves = 60;
};

}  // namespace app

#endif  // APP_STATE_STORE_H
