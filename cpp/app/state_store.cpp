#include "state_store.h"

#include <algorithm>
#include <cmath>

namespace app {

void StateStore::record_snippets(const std::vector<sorter::SpikeSnippet>& snips) {
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& s : snips) {
        total_spikes_++;
        auto& dq = waves_[s.channel_index];
        LabeledWave lw;
        lw.waveform = s.waveform_uv;
        lw.unit_id = s.unit_id;
        lw.coords = s.feature_coords;
        lw.timestamp = s.timestamp;
        dq.push_back(std::move(lw));
        if (static_cast<int>(dq.size()) > kMaxWaves) dq.pop_front();
    }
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

GlobalStats StateStore::compute_stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    GlobalStats s;
    s.total_channels = num_channels_;
    s.total_spikes = total_spikes_;
    std::vector<float> amps;
    std::vector<float> noises;
    for (const auto& kv : waves_) {
        if (kv.second.empty()) continue;
        s.valid_channels++;
        float mx = 0.0f;
        double sq = 0.0f;
        int n = 0;
        for (const auto& w : kv.second)
            for (float v : w.waveform) { mx = std::max(mx, std::fabs(v)); sq += v * v; n++; }
        float amp = mx;
        float rms = n > 0 ? static_cast<float>(std::sqrt(sq / n)) : 0.0f;
        amps.push_back(amp);
        noises.push_back(rms);
    }
    auto median = [](std::vector<float> v) {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    float med_amp = median(amps);
    s.global_amplitude = med_amp;
    s.global_noise = median(noises);
    if (med_amp > 1e-6f) {
        for (float a : amps)
            if (a > 3.0f * med_amp || a < 0.25f * med_amp) s.abnormal_channels++;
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
