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
        size_t n = v.size();
        size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return n % 2 ? v[mid] : 0.5f * (*std::max_element(v.begin(), v.begin() + mid) + v[mid]);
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
        auto rec = std::make_shared<SpikeRecord>();
        rec->waveform = s.waveform_uv;          // 唯一一份 waveform/coords
        rec->unit_id = s.unit_id;
        rec->coords = s.feature_coords;
        rec->timestamp = s.timestamp;
        auto& dq = waves_[s.channel_index];
        // detail 长历史（unit 小窗持久显示）。
        auto& dd = detail_[s.channel_index];
        dd.push_back(rec);
        if (static_cast<int>(dd.size()) > kMaxDetail) dd.pop_front();
        // 每 unit 独立近期波形（各 30 条），冷门 unit 也有自己的波形。
        auto& ud = unit_waves_[s.channel_index][s.unit_id];
        ud.push_back(rec);
        if (static_cast<int>(ud.size()) > kMaxUnitWaves) ud.pop_front();
        dq.push_back(std::move(rec));            // 三处存同一个 shared_ptr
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

void StateStore::set_enabled_states(const std::vector<bool>& en) {
    std::lock_guard<std::mutex> lk(mtx_);
    enabled_ = en;
}

bool StateStore::channel_enabled(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (enabled_.empty()) return true;  // 未提供=全部启用
    return ch >= 0 && ch < static_cast<int>(enabled_.size()) ? enabled_[ch] : true;
}

bool StateStore::channel_abnormal(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = abnormal_.find(ch);
    return it != abnormal_.end() && it->second;
}

std::map<int, int64_t> StateStore::channel_unit_counts(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = unit_counts_.find(ch);
    return it == unit_counts_.end() ? std::map<int, int64_t>{} : it->second;
}

std::vector<std::shared_ptr<const SpikeRecord>> StateStore::channel_unit_waveforms(int ch, int uid) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::shared_ptr<const SpikeRecord>> out;
    auto it = unit_waves_.find(ch);
    if (it == unit_waves_.end()) return out;
    auto uit = it->second.find(uid);
    if (uit == it->second.end()) return out;
    for (const auto& rec : uit->second) out.push_back(rec);
    return out;
}

std::vector<std::shared_ptr<const SpikeRecord>> StateStore::channel_all_unit_waveforms(int ch) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::shared_ptr<const SpikeRecord>> out;
    auto it = unit_waves_.find(ch);
    if (it == unit_waves_.end()) return out;
    for (const auto& kv : it->second)
        for (const auto& rec : kv.second) out.push_back(rec);
    return out;
}

int64_t StateStore::total_spikes() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return total_spikes_;
}

std::vector<std::shared_ptr<const SpikeRecord>> StateStore::channel_waveforms(int ch, int max_waves) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::shared_ptr<const SpikeRecord>> out;
    auto it = waves_.find(ch);
    if (it == waves_.end()) return out;
    const auto& dq = it->second;
    int start = std::max(0, static_cast<int>(dq.size()) - max_waves);
    for (int i = start; i < static_cast<int>(dq.size()); ++i) out.push_back(dq[i]);
    return out;
}

std::vector<std::shared_ptr<const SpikeRecord>> StateStore::channel_detail(int ch, int max_waves) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::shared_ptr<const SpikeRecord>> out;
    auto it = detail_.find(ch);
    if (it == detail_.end()) return out;
    const auto& dq = it->second;
    int start = std::max(0, static_cast<int>(dq.size()) - max_waves);
    for (int i = start; i < static_cast<int>(dq.size()); ++i) out.push_back(dq[i]);
    return out;
}

GlobalStats StateStore::compute_stats() const {
    struct ChSnap { int ch; std::vector<float> x; };
    std::vector<ChSnap> snaps;
    int nch = 0;
    int64_t total = 0;
    uint64_t gen = 0;
    std::unordered_map<int, bool> prev_ab;
    std::unordered_map<int, int> prev_enter, prev_recover;
    {
        // ① 锁内：只拷快照（trace 尾 12000 点 + 上一轮异常状态/计数 + generation）
        std::lock_guard<std::mutex> lk(mtx_);
        nch = num_channels_;
        total = total_spikes_;
        gen = generation_;
        prev_ab = abnormal_;
        prev_enter = ab_enter_cnt_;
        prev_recover = ab_recover_cnt_;
        snaps.reserve(static_cast<size_t>(nch));
        for (int ch = 0; ch < nch; ++ch) {
            auto it = trace_.find(ch);
            if (it == trace_.end() || it->second.empty()) continue;
            const auto& tr = it->second;
            size_t start = tr.size() > 12000 ? tr.size() - 12000 : 0;
            std::vector<float> x;
            x.reserve(tr.size() - start);
            for (size_t i = start; i < tr.size(); i += 1) x.push_back(tr[i]);
            snaps.push_back({ch, std::move(x)});
        }
    }

    GlobalStats s;
    s.total_channels = nch;
    s.total_spikes = total;
    // Pass 1：每通道噪声 σ / 幅值 / RMS / SNR（含异常通道——保留噪声估计供恢复判定）。
    struct ChStat { int ch; float sig, amp, rms, snr; };
    std::vector<ChStat> cstats;
    cstats.reserve(snaps.size());
    for (auto& sn : snaps) {
        std::vector<float>& x = sn.x;
        float sig = robust_sigma_uv(x);
        double sq = 0; for (float v : x) sq += static_cast<double>(v) * v;
        float rms = static_cast<float>(std::sqrt(sq / x.size()));
        std::vector<float> ax(x.size());
        for (size_t i = 0; i < x.size(); ++i) ax[i] = std::fabs(x[i]);
        double rank = 0.99 * (ax.size() - 1);  // 对齐 np.percentile 线性插值
        size_t lo = static_cast<size_t>(rank);
        double frac = rank - lo;
        std::nth_element(ax.begin(), ax.begin() + lo, ax.end());
        float amp;
        if (lo + 1 < ax.size()) {
            float next = *std::min_element(ax.begin() + lo + 1, ax.end());
            amp = static_cast<float>(ax[lo] + frac * (next - ax[lo]));
        } else {
            amp = ax[lo];
        }
        cstats.push_back({sn.ch, sig, amp, rms, sig > 1e-6f ? amp / sig : 0.0f});
    }
    auto median = [](std::vector<float> v) {
        if (v.empty()) return 0.0f;
        size_t n = v.size();
        size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return n % 2 ? v[mid] : 0.5f * (*std::max_element(v.begin(), v.begin() + mid) + v[mid]);
    };
    // 中位数基准：仅用「上一轮非异常」的非死通道（异常通道不计入全局 noises）。
    std::vector<float> base_noises;
    for (const auto& cs : cstats) {
        if (cs.sig <= 1e-6f) continue;
        auto pit = prev_ab.find(cs.ch);
        if (pit == prev_ab.end() || !pit->second) base_noises.push_back(cs.sig);
    }
    float med_noise = median(base_noises);
    // 异常通道滞回 + 连续判定（避免噪声波动/偶然突变导致状态频繁翻转）：
    //   进入异常 T_high = 3.25×med，需连续 3 次 NSD > T_high（正常→异常）
    //   恢复正常 T_low  = 2.75×med，需连续 5 次 NSD < T_low（异常→正常）
    //   T_low~T_high 滞回带保持原状态并重置计数；另 σ<0.25×med 判过静异常。
    std::unordered_map<int, bool> new_abnormal;
    std::unordered_map<int, int> new_enter = prev_enter;
    std::unordered_map<int, int> new_recover = prev_recover;
    if (med_noise > 1e-9f && base_noises.size() >= 2) {
        const float t_high = 3.25f * med_noise;
        const float t_low = 2.75f * med_noise;
        const float quiet = 0.25f * med_noise;
        for (const auto& cs : cstats) {
            int ch = cs.ch;
            float sig = cs.sig;
            auto pit = prev_ab.find(ch);
            bool prev = pit != prev_ab.end() && pit->second;
            auto eit = prev_enter.find(ch);
            int enter = eit == prev_enter.end() ? 0 : eit->second;
            auto rit = prev_recover.find(ch);
            int recover = rit == prev_recover.end() ? 0 : rit->second;
            bool state = prev;
            if (sig < quiet) {            // 过静：立即异常
                state = true; enter = 0; recover = 0;
            } else if (sig > t_high) {    // 超进入阈值：累计连续次数
                enter++; recover = 0;
                if (enter >= 3) state = true;
            } else if (sig < t_low) {     // 低于恢复阈值：累计连续次数
                recover++; enter = 0;
                if (recover >= 5) state = false;
            } else {                      // 滞回带：保持原状态，重置计数
                enter = 0; recover = 0; state = prev;
            }
            new_enter[ch] = enter;
            new_recover[ch] = recover;
            if (state) new_abnormal[ch] = true;
        }
    }
    s.abnormal_channels = static_cast<int>(new_abnormal.size());

    // 全局统计：排除异常通道与死通道（异常通道噪声仍估计但不计入全局）。
    std::vector<float> noises, amps, rmss, snrs;
    for (const auto& cs : cstats) {
        if (cs.sig <= 1e-6f) continue;
        if (new_abnormal.count(cs.ch)) continue;
        s.valid_channels++;
        noises.push_back(cs.sig);
        amps.push_back(cs.amp);
        rmss.push_back(cs.rms);
        snrs.push_back(cs.snr);
    }
    s.global_noise = median(noises);
    s.global_amplitude = median(amps);
    s.global_rms = median(rmss);
    s.global_snr = median(snrs);

    {
        // ③ 锁内：回写（<0.1ms）；若快照后 clear() 发生则丢弃本次结果。
        std::lock_guard<std::mutex> lk(mtx_);
        if (gen == generation_) {
            abnormal_ = std::move(new_abnormal);
            ab_enter_cnt_ = std::move(new_enter);
            ab_recover_cnt_ = std::move(new_recover);
        }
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
