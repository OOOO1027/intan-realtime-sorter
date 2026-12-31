#include "sorter/spatial_sorter.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <unordered_map>

namespace sorter {

namespace {
float wave_min(const SpikeSnippet& s) {
    float m = std::numeric_limits<float>::infinity();
    for (float v : s.waveform_uv) m = std::min(m, v);
    return m;
}
}  // namespace

SpatialSorter::SpatialSorter(const SpatialConfig& cfg)
    : cfg_(cfg), detector_(cfg.detector), fit_pool_(cfg.model.fit_threads) {
    cfg_.model.method = cfg.method;
    cfg_.model.max_units = cfg.max_units_per_group;
}

SpatialSorter::~SpatialSorter() = default;

void SpatialSorter::reset() {
    std::lock_guard<std::mutex> lk(models_mtx_);
    group_models_.clear();
    detector_.reset();
}

std::vector<int> SpatialSorter::group_channels(int gid, int num_channels) const {
    int base = gid * cfg_.max_group_size;
    std::vector<int> members;
    for (int ch = base; ch < base + cfg_.max_group_size && ch < num_channels; ++ch)
        members.push_back(ch);
    return members;
}

std::vector<SpikeSnippet> SpatialSorter::process_block(
    const WaveformBlock& block, const std::vector<float>& thresholds) {
    DetectionOutput det = detector_.process_block_ex(block, thresholds);
    if (det.snippets.empty()) return {};

    const int C = det.num_channels;
    std::unordered_map<int, int> ch_to_row;
    for (int row = 0; row < C; ++row) ch_to_row[block.channel_indices[row]] = row;

    // 按空间组聚合片段。
    std::map<int, std::vector<SpikeSnippet>> per_group;
    for (auto& snip : det.snippets) per_group[group_of(snip.channel_index)].push_back(std::move(snip));

    std::vector<SpikeSnippet> results;
    for (auto& kv : per_group) {
        int gid = kv.first;
        auto& snips = kv.second;
        // 组内共发去重：按时间排序，时间窗内保留负峰最深的主通道。
        std::sort(snips.begin(), snips.end(),
                  [](const SpikeSnippet& a, const SpikeSnippet& b) { return a.timestamp < b.timestamp; });
        std::vector<SpikeSnippet> winners;
        size_t i = 0;
        while (i < snips.size()) {
            size_t j = i;
            while (j < snips.size() &&
                   snips[j].timestamp - snips[i].timestamp <= cfg_.coincidence_samples)
                ++j;
            size_t best = i;
            float best_min = wave_min(snips[i]);
            for (size_t k = i + 1; k < j; ++k) {
                float m = wave_min(snips[k]);
                if (m < best_min) { best_min = m; best = k; }
            }
            winners.push_back(std::move(snips[best]));
            i = j;
        }

        std::vector<int> group_chs = group_channels(gid, C);
        const int g_len = static_cast<int>(group_chs.size());

        ChannelModel* model = nullptr;
        {
            std::lock_guard<std::mutex> lk(models_mtx_);
            auto it = group_models_.find(gid);
            if (it == group_models_.end())
                it = group_models_.emplace(gid, std::make_unique<ChannelModel>(cfg_.model)).first;
            model = it->second.get();
        }

        for (auto& win : winners) {
            // 空间幅值：组内各通道在峰值附近 [-2,+3) 的最小值。
            int64_t peak_idx = win.timestamp - det.combined_ts_start;
            int lo = std::max<int64_t>(0, peak_idx - 2);
            int hi = std::min<int64_t>(det.comb_len, peak_idx + 3);
            std::vector<float> feat = win.waveform_uv;
            feat.reserve(feat.size() + g_len);
            for (int slot = 0; slot < g_len; ++slot) {
                float amp = 0.0f;
                auto rit = ch_to_row.find(group_chs[slot]);
                if (rit != ch_to_row.end() && lo < hi) {
                    const float* rowdata =
                        det.combined.data() + static_cast<size_t>(rit->second) * det.comb_len;
                    amp = rowdata[lo];
                    for (int t = lo + 1; t < hi; ++t) amp = std::min(amp, rowdata[t]);
                }
                feat.push_back(amp);
            }
            std::vector<float> coords;
            int32_t uid = model->predict(feat.data(), &coords);
            SpikeSnippet out;
            out.timestamp = win.timestamp;
            out.channel_index = win.channel_index;
            out.waveform_uv = std::move(win.waveform_uv);
            out.unit_id = uid;
            out.feature_coords = std::move(coords);
            results.push_back(std::move(out));
            model->add(feat.data(), static_cast<int>(feat.size()));
        }
    }

    request_one_fit();
    std::sort(results.begin(), results.end(), [](const SpikeSnippet& a, const SpikeSnippet& b) {
        if (a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
        return a.channel_index < b.channel_index;
    });
    return results;
}

void SpatialSorter::request_one_fit() {
    std::vector<int> gids;
    {
        std::lock_guard<std::mutex> lk(models_mtx_);
        for (const auto& kv : group_models_) gids.push_back(kv.first);
    }
    for (int gid : gids) {
        ChannelModel* m = nullptr;
        {
            std::lock_guard<std::mutex> lk(models_mtx_);
            m = group_models_.at(gid).get();
        }
        if (!m->pending_fit()) continue;
        std::vector<float> snapshot; int N = 0, W = 0;
        std::vector<UnitCenter> prev; int32_t next_uid = 1;
        if (!m->begin_fit(snapshot, N, W, prev, next_uid)) continue;
        SorterConfig cfg = cfg_.model;
        active_fits_++;
        fit_pool_.submit([this, m, snapshot, N, W, prev, next_uid, cfg]() {
            FitResult res = fit_model(snapshot, N, W, cfg.method, cfg.max_units,
                                      prev, next_uid, cfg.confidence);
            m->apply_fit(res);
            {
                std::lock_guard<std::mutex> lk(wait_mtx_);
                active_fits_--;
            }
            wait_cv_.notify_all();
        });
        break;  // 每块最多提交一个拟合（与 Python 一致）
    }
}

void SpatialSorter::wait_fit() {
    std::unique_lock<std::mutex> lk(wait_mtx_);
    wait_cv_.wait_for(lk, std::chrono::seconds(5),
                      [this] { return active_fits_ == 0 && fit_pool_.pending() == 0; });
}

}  // namespace sorter
