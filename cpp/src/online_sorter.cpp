#include "sorter/online_sorter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>

namespace sorter {

// ---- ChannelModel ----
void ChannelModel::add(const float* wf, int W) {
    std::lock_guard<std::mutex> lk(mtx);
    W_ = W;
    buffer_.emplace_back(wf, wf + W);
    if (static_cast<int>(buffer_.size()) > cfg_.window) buffer_.erase(buffer_.begin());
    since_fit_++;
    if (static_cast<int>(buffer_.size()) >= cfg_.min_samples &&
        (!params_.ready || since_fit_ >= cfg_.refit_every))
        pending_ = true;
}

bool ChannelModel::pending_fit() {
    std::lock_guard<std::mutex> lk(mtx);
    return pending_ && !inflight_;
}

bool ChannelModel::begin_fit(std::vector<float>& snapshot, int& N, int& W,
                             std::vector<UnitCenter>& prev, int32_t& next_uid) {
    std::lock_guard<std::mutex> lk(mtx);
    if (!pending_ || inflight_) return false;
    pending_ = false;
    inflight_ = true;
    since_fit_ = 0;
    N = static_cast<int>(buffer_.size());
    W = W_;
    snapshot.clear();
    snapshot.reserve(static_cast<size_t>(N) * W);
    for (const auto& w : buffer_) snapshot.insert(snapshot.end(), w.begin(), w.end());
    prev.clear();
    for (const auto& kv : unit_templates_) prev.emplace_back(kv.first, kv.second);
    next_uid = next_uid_;
    return true;
}

void ChannelModel::apply_fit(const FitResult& res) {
    std::lock_guard<std::mutex> lk(mtx);
    if (res.ok) {
        params_ = res.params;
        classifier_.set_params(res.params);
        for (const auto& uc : res.unit_centers) unit_templates_[uc.first] = uc.second;
        next_uid_ = res.next_uid;
    }
    inflight_ = false;
}

int32_t ChannelModel::predict(const float* wf, std::vector<float>* coords) {
    std::lock_guard<std::mutex> lk(mtx);
    return classifier_.predict(wf, coords);
}

// ---- OnlineSorter ----
OnlineSorter::OnlineSorter(const SorterConfig& cfg)
    : cfg_(cfg), detector_(cfg.detector), fit_pool_(cfg.fit_threads) {}

OnlineSorter::~OnlineSorter() = default;

void OnlineSorter::reset() {
    std::lock_guard<std::mutex> lk(models_mtx_);
    models_.clear();
    detector_.reset();
}

ChannelModel& OnlineSorter::model_for(int ch) {
    std::lock_guard<std::mutex> lk(models_mtx_);
    auto it = models_.find(ch);
    if (it == models_.end())
        it = models_.emplace(ch, std::make_unique<ChannelModel>(cfg_)).first;
    return *it->second;
}

void OnlineSorter::request_one_fit() {
    std::vector<int> channels;
    {
        std::lock_guard<std::mutex> lk(models_mtx_);
        for (const auto& kv : models_) channels.push_back(kv.first);
    }
    std::sort(channels.begin(), channels.end());
    for (int ch : channels) {
        ChannelModel* m = nullptr;
        {
            std::lock_guard<std::mutex> lk(models_mtx_);
            m = models_.at(ch).get();
        }
        if (!m->pending_fit()) continue;
        std::vector<float> snapshot; int N = 0, W = 0;
        std::vector<UnitCenter> prev; int32_t next_uid = 1;
        if (!m->begin_fit(snapshot, N, W, prev, next_uid)) continue;
        SorterConfig cfg = cfg_;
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
        break;  // 每块/每批最多提交一个拟合（与 Python 一致）
    }
}

void OnlineSorter::classify_snippets(std::vector<SpikeSnippet>& snips) {
    for (auto& snip : snips) {
        ChannelModel& m = model_for(snip.channel_index);
        snip.unit_id = m.predict(snip.waveform_uv.data(), &snip.feature_coords);
        m.add(snip.waveform_uv.data(), static_cast<int>(snip.waveform_uv.size()));
    }
}

std::vector<SpikeSnippet> OnlineSorter::process_block(
    const WaveformBlock& block, const std::vector<float>& thresholds) {
    auto snips = detector_.process_block(block, thresholds);
    classify_snippets(snips);
    request_one_fit();
    std::sort(snips.begin(), snips.end(), [](const SpikeSnippet& a, const SpikeSnippet& b) {
        if (a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
        return a.channel_index < b.channel_index;
    });
    return snips;
}

std::vector<SpikeSnippet> OnlineSorter::process_blocks(
    const std::vector<WaveformBlock>& blocks, const std::vector<float>& thresholds) {
    std::vector<SpikeSnippet> all;
    for (const auto& block : blocks) {
        auto snips = detector_.process_block(block, thresholds);
        classify_snippets(snips);
        for (auto& s : snips) all.push_back(std::move(s));
    }
    request_one_fit();
    std::sort(all.begin(), all.end(), [](const SpikeSnippet& a, const SpikeSnippet& b) {
        if (a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
        return a.channel_index < b.channel_index;
    });
    return all;
}

void OnlineSorter::wait_fit() {
    std::unique_lock<std::mutex> lk(wait_mtx_);
    wait_cv_.wait_for(lk, std::chrono::seconds(5),
                      [this] { return active_fits_ == 0 && fit_pool_.pending() == 0; });
}

}  // namespace sorter
