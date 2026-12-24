#include "state_store.h"

namespace app {

void StateStore::record_snippets(const std::vector<sorter::SpikeSnippet>& snips) {
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& s : snips) {
        total_spikes_++;
        auto& dq = waves_[s.channel_index];
        LabeledWave lw;
        lw.waveform = s.waveform_uv;
        lw.unit_id = s.unit_id;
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

}  // namespace app
