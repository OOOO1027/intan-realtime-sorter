// 线程安全状态仓（对应 Python UIStateStore 的多通道视图所需子集）。
#ifndef APP_STATE_STORE_H
#define APP_STATE_STORE_H

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "sorter/types.h"

namespace app {

struct LabeledWave {
    std::vector<float> waveform;
    int32_t unit_id = 0;
    std::vector<float> coords;
    int64_t timestamp = 0;
};

struct GlobalStats {
    int total_channels = 0;
    int valid_channels = 0;
    int abnormal_channels = 0;
    int64_t total_spikes = 0;
    float global_noise = 0.0f;
    float global_amplitude = 0.0f;
    float global_rms = 0.0f;
    float global_snr = 0.0f;
};

class StateStore {
public:
    explicit StateStore(int num_channels) : num_channels_(num_channels) {}

    void record_snippets(const std::vector<sorter::SpikeSnippet>& snips);
    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        waves_.clear(); detail_.clear(); trace_.clear(); spike_ts_.clear(); channel_spikes_.clear();
        unit_counts_.clear(); unit_waves_.clear(); thresholds_.clear();
        total_spikes_ = 0; max_ts_ = 0;
    }

    int num_channels() const { return num_channels_; }
    void set_num_channels(int n) { std::lock_guard<std::mutex> lk(mtx_); num_channels_ = n; }
    int64_t total_spikes() const;
    // 返回某通道近期分选波形（拷贝）。
    std::vector<LabeledWave> channel_waveforms(int ch, int max_waves) const;
    // 较长 detail 历史（600 条），供 unit 小窗持久显示（与原版 MAX_DETAIL_SNIPPETS 一致）。
    std::vector<LabeledWave> channel_detail(int ch, int max_waves) const;
    GlobalStats compute_stats() const;
    void record_trace(int ch, const float* samples, int n);
    std::vector<float> channel_trace(int ch, int max_points) const;
    // 滑动窗（2 秒）实时发放率 Hz，与原版 RollingRateTracker 一致。
    float channel_rate(int ch, float sample_rate = 30000.0f) const;
    // 每通道实际检波阈值（worker 写入，MAD 模式为逐通道 MAD×倍数），画阈值线用。
    void set_channel_threshold(int ch, float uv);
    float channel_threshold(int ch, float fallback) const;
    float channel_noise_sigma(int ch, int window) const;
    int64_t channel_spike_count(int ch) const;
    // 各 unit 累计计数（自清除以来），unit 小窗「数量」用此累加，总和=通道 spike 总数。
    std::map<int, int64_t> channel_unit_counts(int ch) const;
    // 每 unit 独立近期波形（各取最近 30 条），避免共享缓冲让冷门 unit 饿死。
    std::vector<LabeledWave> channel_unit_waveforms(int ch, int uid) const;
    // 所有 unit 波形汇总（叠加波形用）。
    std::vector<LabeledWave> channel_all_unit_waveforms(int ch) const;

private:
    mutable std::mutex mtx_;
    int num_channels_;
    int64_t total_spikes_ = 0;
    std::unordered_map<int, std::deque<LabeledWave>> waves_;
    std::unordered_map<int, std::deque<LabeledWave>> detail_;
    std::unordered_map<int, std::deque<float>> trace_;
    std::unordered_map<int, std::deque<int64_t>> spike_ts_;
    std::unordered_map<int, int64_t> channel_spikes_;
    std::unordered_map<int, std::map<int, int64_t>> unit_counts_;
    std::unordered_map<int, std::map<int, std::deque<LabeledWave>>> unit_waves_;
    std::unordered_map<int, float> thresholds_;
    int64_t max_ts_ = 0;
    static constexpr int kMaxWaves = 100;     // grid 缓冲（原版 MAX_WAVEFORMS_PER_CHANNEL）
    static constexpr int kMaxDetail = 600;    // detail 缓冲（原版 MAX_DETAIL_SNIPPETS）
    static constexpr int kMaxTrace = 30000;   // trace 缓冲（原版 _trace_maxlen）
    static constexpr int kMaxUnitWaves = 30;  // 每 unit 独立近期波形条数
};

}  // namespace app

#endif  // APP_STATE_STORE_H
