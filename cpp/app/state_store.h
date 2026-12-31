// 线程安全状态仓（对应 Python UIStateStore 的多通道视图所需子集）。
#ifndef APP_STATE_STORE_H
#define APP_STATE_STORE_H

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "sorter/types.h"

namespace app {

// 兼容保留：旧的值拷贝返回类型（现 getter 直接返回共享只读记录）。
struct LabeledWave {
    std::vector<float> waveform;
    int32_t unit_id = 0;
    std::vector<float> coords;
    int64_t timestamp = 0;
};

// 第 6 点：一份 spike 数据由 waves_ / detail_ / unit_waves_ 共享，避免同一段
// waveform/coords 被值拷贝三份。记录发布后只读；第 7 点公开 getter 直接返回
// 共享指针，UI 在锁外读取，不再转成 LabeledWave 深拷贝。
struct SpikeRecord {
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
        ++generation_;
        abnormal_.clear(); ab_enter_cnt_.clear(); ab_recover_cnt_.clear();
    }

    int num_channels() const { return num_channels_; }
    void set_num_channels(int n) { std::lock_guard<std::mutex> lk(mtx_); num_channels_ = n; }
    int64_t total_spikes() const;
    // 返回某通道近期分选波形的只读共享快照（不拷贝波形数据）。
    std::vector<std::shared_ptr<const SpikeRecord>> channel_waveforms(int ch, int max_waves) const;
    // 较长 detail 历史（600 条），供 unit 小窗持久显示（与原版 MAX_DETAIL_SNIPPETS 一致）。
    std::vector<std::shared_ptr<const SpikeRecord>> channel_detail(int ch, int max_waves) const;
    GlobalStats compute_stats() const;
    void record_trace(int ch, const float* samples, int n);
    std::vector<float> channel_trace(int ch, int max_points) const;
    // 滑动窗（2 秒）实时发放率 Hz，与原版 RollingRateTracker 一致。
    float channel_rate(int ch, float sample_rate = 30000.0f) const;
    // 每通道实际检波阈值（worker 写入，MAD 模式为逐通道 MAD×倍数），画阈值线用。
    void set_channel_threshold(int ch, float uv);
    float channel_threshold(int ch, float fallback) const;
    float channel_noise_sigma(int ch, int window) const;
    // 通道 enable 状态（RHX disable 的通道不显示波形）；空=全部启用。
    void set_enabled_states(const std::vector<bool>& en);
    bool channel_enabled(int ch) const;
    // 异常通道（噪声 σ 超全局中位数 3 倍或低于 1/4）；由 compute_stats 更新。
    bool channel_abnormal(int ch) const;
    int64_t channel_spike_count(int ch) const;
    // 各 unit 累计计数（自清除以来），unit 小窗「数量」用此累加，总和=通道 spike 总数。
    std::map<int, int64_t> channel_unit_counts(int ch) const;
    // 每 unit 独立近期波形（各取最近 30 条），避免共享缓冲让冷门 unit 饿死。
    std::vector<std::shared_ptr<const SpikeRecord>> channel_unit_waveforms(int ch, int uid) const;
    // 所有 unit 波形汇总（叠加波形用）。
    std::vector<std::shared_ptr<const SpikeRecord>> channel_all_unit_waveforms(int ch) const;

private:
    mutable std::mutex mtx_;
    int num_channels_;
    int64_t total_spikes_ = 0;
    std::unordered_map<int, std::deque<std::shared_ptr<const SpikeRecord>>> waves_;
    std::unordered_map<int, std::deque<std::shared_ptr<const SpikeRecord>>> detail_;
    std::unordered_map<int, std::deque<float>> trace_;
    std::unordered_map<int, std::deque<int64_t>> spike_ts_;
    std::unordered_map<int, int64_t> channel_spikes_;
    std::unordered_map<int, std::map<int, int64_t>> unit_counts_;
    std::unordered_map<int, std::map<int, std::deque<std::shared_ptr<const SpikeRecord>>>> unit_waves_;
    std::unordered_map<int, float> thresholds_;
    std::vector<bool> enabled_;  // 通道 enable（空=全部启用）
    mutable std::unordered_map<int, bool> abnormal_;  // 异常通道（compute_stats 更新）
    mutable std::unordered_map<int, int> ab_enter_cnt_;    // 连续超 T_high 次数（正常→异常需 3）
    mutable std::unordered_map<int, int> ab_recover_cnt_;  // 连续低于 T_low 次数（异常→正常需 5）
    int64_t max_ts_ = 0;
    uint64_t generation_ = 0;  // clear() 递增；compute_stats 回写前校验，避免写回过期异常状态
    static constexpr int kMaxWaves = 100;     // grid 缓冲（原版 MAX_WAVEFORMS_PER_CHANNEL）
    static constexpr int kMaxDetail = 600;    // detail 缓冲（原版 MAX_DETAIL_SNIPPETS）
    static constexpr int kMaxTrace = 30000;   // trace 缓冲（原版 _trace_maxlen）
    static constexpr int kMaxUnitWaves = 30;  // 每 unit 独立近期波形条数
};

}  // namespace app

#endif  // APP_STATE_STORE_H
