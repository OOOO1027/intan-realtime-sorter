#include "state_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace app {

namespace {
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 迭代 MAD 稳健噪声 σ（对齐 Python _robust_noise_sigma）。
float robust_sigma_uv(std::vector<float> x) {
    if (x.empty()) return 0.0f;
    auto median = [](std::vector<float>& v) {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
    };
    float med = median(x);
    std::vector<float> dev(x.size());
    for (size_t i = 0; i < x.size(); ++i) dev[i] = std::fabs(x[i] - med);
    float sigma = 1.4826f * median(dev);
    for (int it = 0; it < 3; ++it) {
        if (sigma <= 1e-6f) break;
        std::vector<float> kept;
        for (float v : x) if (std::fabs(v - med) < 3.0f * sigma) kept.push_back(v);
        if (kept.size() < std::max<size_t>(64, x.size() / 2)) break;
        x = kept;
        med = median(x);
        std::vector<float> d2(x.size());
        for (size_t i = 0; i < x.size(); ++i) d2[i] = std::fabs(x[i] - med);
        sigma = 1.4826f * median(d2);
    }
    return sigma;
}
}  // namespace

void StateStore::record_snippets(const std::vector<sorter::SpikeSnippet>& snips) {
    std::lock_guard<std::mutex> lk(mtx_);
    int64_t arrival = now_ms();
    for (const auto& s : snips) {
        total_spikes_++;
        channel_spikes_[s.channel_index]++;
        unit_counts_[s.channel_index][s.unit_id]++;
        auto& dq = waves_[s.channel_index];
        LabeledWave lw;
        lw.waveform = s.waveform_uv;
        lw.unit_id = s.unit_id;
        lw.coords = s.feature_coords;
        lw.timestamp = s.timestamp;
        // detail 长历史（unit 小窗持久显示）——先拷贝，再 move 进小窗缓冲。
        auto& dd = detail_[s.channel_index];
        dd.push_back(lw);
        if (static_cast<int>(dd.size()) > kMaxDetail) dd.pop_front();
        // 每 unit 独立近期波形（各 30 条），冷门 unit 也有自己的波形。
        auto& ud = unit_waves_[s.channel_index][s.unit_id];
        ud.push_back(lw);
        if (static_cast<int>(ud.size()) > kMaxUnitWaves) ud.pop_front();
        dq.push_back(std::move(lw));
        if (static_cast<int>(dq.size()) > kMaxWaves) dq.pop_front();
        // 滑动窗发放率：用墙钟到达时间（停发后窗会随 now 前移，自动褪色）。
        auto& ts = spike_ts_[s.channel_index];
        ts.push_back(arrival);
        int64_t cutoff = arrival - 2000;  // 2 秒窗
        while (!ts.empty() && ts.front() <= cutoff) ts.pop_front();
    }
}

float StateStore::channel_rate(int ch, float sample_rate) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = spike_ts_.find(ch);
    if (it == spike_ts_.end()) return 0.0f;
    int64_t cutoff = now_ms() - 2000;  // 墙钟 now，断开/停发后持续前移
    int cnt = 0;
    for (int64_t t : it->second) if (t > cutoff) ++cnt;
    return cnt / 2.0f;
}

int64_t StateStore::channel_spike_count(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = channel_spikes_.find(ch);
    return it == channel_spikes_.end() ? 0 : it->second;
}

void StateStore::set_channel_threshold(int ch, float uv) {
    std::lock_guard<std::mutex> lk(mtx_);
    thresholds_[ch] = uv;
}

float StateStore::channel_threshold(int ch, float fallback) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = thresholds_.find(ch);
    return it == thresholds_.end() ? fallback : it->second;
}

float StateStore::channel_noise_sigma(int ch, int window) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = trace_.find(ch);
    if (it == trace_.end()) return 0.0f;
    const auto& tr = it->second;
    size_t start = tr.size() > static_cast<size_t>(window) ? tr.size() - window : 0;
    std::vector<float> x;
    for (size_t i = start; i < tr.size(); ++i) x.push_back(tr[i]);
    return robust_sigma_uv(x);
}

std::map<int, int64_t> StateStore::channel_unit_counts(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = unit_counts_.find(ch);
    return it == unit_counts_.end() ? std::map<int, int64_t>{} : it->second;
}

std::vector<LabeledWave> StateStore::channel_unit_waveforms(int ch, int uid) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<LabeledWave> out;
    auto it = unit_waves_.find(ch);
    if (it == unit_waves_.end()) return out;
    auto uit = it->second.find(uid);
    if (uit == it->second.end()) return out;
    out.assign(uit->second.begin(), uit->second.end());
    return out;
}

std::vector<LabeledWave> StateStore::channel_all_unit_waveforms(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<LabeledWave> out;
    auto it = unit_waves_.find(ch);
    if (it == unit_waves_.end()) return out;
    for (const auto& kv : it->second)
        out.insert(out.end(), kv.second.begin(), kv.second.end());
    return out;
}

int64_t StateStore::total_spikes() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return total_spikes_;
}

std::vector<LabeledWave> StateStore::channel_waveforms(int ch, int max_waves) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<LabeledWave> out;
    auto it = waves_.find(ch);
    if (it == waves_.end()) return out;
    const auto& dq = it->second;
    int start = std::max(0, static_cast<int>(dq.size()) - max_waves);
    for (int i = start; i < static_cast<int>(dq.size()); ++i) out.push_back(dq[i]);
    return out;
}

std::vector<LabeledWave> StateStore::channel_detail(int ch, int max_waves) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<LabeledWave> out;
    auto it = detail_.find(ch);
    if (it == detail_.end()) return out;
    const auto& dq = it->second;
    int start = std::max(0, static_cast<int>(dq.size()) - max_waves);
    for (int i = start; i < static_cast<int>(dq.size()); ++i) out.push_back(dq[i]);
    return out;
}

GlobalStats StateStore::compute_stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    GlobalStats s;
    s.total_channels = num_channels_;
    s.total_spikes = total_spikes_;
    // 与原版一致：每通道连续波形稳健噪声 σ（迭代 MAD）+ |波形| 99 分位幅值。
    std::vector<float> noises, amps, rmss, snrs;
    for (int ch = 0; ch < num_channels_; ++ch) {
        auto it = trace_.find(ch);
        if (it == trace_.end() || it->second.empty()) continue;
        std::vector<float> x;
        const auto& tr = it->second;
        size_t start = tr.size() > 12000 ? tr.size() - 12000 : 0;  // 最近 12000 点（0.4s）
        for (size_t i = start; i < tr.size(); i += 1) x.push_back(tr[i]);  // 去掉抽稀，全量
        float sig = robust_sigma_uv(x);
        if (sig <= 1e-6f) continue;  // 排除死通道（噪声≈0），不计入全局统计/有效通道
        s.valid_channels++;
        noises.push_back(sig);
        double sq = 0; for (float v : x) sq += static_cast<double>(v) * v;
        float rms = static_cast<float>(std::sqrt(sq / x.size()));
        rmss.push_back(rms);
        std::vector<float> ax(x.size());
        for (size_t i = 0; i < x.size(); ++i) ax[i] = std::fabs(x[i]);
        std::sort(ax.begin(), ax.end());
        double rank = 0.99 * (ax.size() - 1);  // 对齐 np.percentile 线性插值
        size_t lo = static_cast<size_t>(rank);
        double frac = rank - lo;
        float amp = lo + 1 < ax.size() ? static_cast<float>(ax[lo] + frac * (ax[lo + 1] - ax[lo]))
                                       : ax[lo];
        amps.push_back(amp);
        snrs.push_back(amp / sig);  // 信噪比 = 波形幅值 / 噪声σ
    }
    auto median = [](std::vector<float> v) {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);  // 对齐 np.median
    };
    float med_noise = median(noises);
    s.global_noise = med_noise;
    s.global_amplitude = median(amps);
    s.global_rms = median(rmss);
    s.global_snr = median(snrs);
    if (med_noise > 1e-9f && noises.size() >= 2) {
        for (float sig : noises)
            if (sig <= 0.0f || sig > 3.0f * med_noise || sig < 0.25f * med_noise)
                s.abnormal_channels++;
    }
    return s;
}

void StateStore::record_trace(int ch, const float* samples, int n) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto& dq = trace_[ch];
    for (int i = 0; i < n; ++i) dq.push_back(samples[i]);
    while (static_cast<int>(dq.size()) > kMaxTrace) dq.pop_front();
}

std::vector<float> StateStore::channel_trace(int ch, int max_points) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<float> out;
    auto it = trace_.find(ch);
    if (it == trace_.end()) return out;
    const auto& dq = it->second;
    int start = std::max(0, static_cast<int>(dq.size()) - max_points);
    for (int i = start; i < static_cast<int>(dq.size()); ++i) out.push_back(dq[i]);
    return out;
}

}  // namespace app
