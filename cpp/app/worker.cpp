#include "worker.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace app {

Worker::Worker(std::shared_ptr<StateStore> state, int num_channels, SourceMode mode)
    : state_(std::move(state)), mode_(mode), mock_(num_channels) {
    sorter::SorterConfig cfg;
    cfg.method = method_;
    cfg.max_units = max_units_;
    sorter_ = std::make_unique<sorter::OnlineSorter>(cfg);
}

Worker::~Worker() { stop(); }

void Worker::set_sorter(sorter::ClusterMethod method, int max_units) {
    std::lock_guard<std::mutex> lk(sorter_mtx_);
    method_ = method;
    max_units_ = max_units;
    sorter::SorterConfig cfg;
    cfg.method = method_;
    cfg.max_units = max_units_;
    sorter_ = std::make_unique<sorter::OnlineSorter>(cfg);
    sorter_->set_artifact_threshold(artifact_reject_ ? 500.0f : -1.0f);
}

void Worker::set_artifact_rejection(bool on) {
    artifact_reject_ = on;
    std::lock_guard<std::mutex> lk(sorter_mtx_);
    if (sorter_) sorter_->set_artifact_threshold(on ? 500.0f : -1.0f);
}

int64_t Worker::artifacts_suppressed() const {
    std::lock_guard<std::mutex> lk(sorter_mtx_);
    return sorter_ ? sorter_->artifacts_suppressed() : 0;
}

std::vector<float> Worker::build_thresholds(int num_channels) {
    if (!auto_threshold_) return std::vector<float>(num_channels, threshold_.load());
    // 自动阈值：复用面板单通道同款 NSD（12000 点单次 MAD、平均中位数）× 倍数（默认 3.5）。
    auto med_of = [](std::vector<float>& v) {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
    };
    std::vector<float> thr(num_channels, -50.0f);
    for (int ch = 0; ch < num_channels; ++ch) {
        auto tr = state_->channel_trace(ch, 12000);
        if (tr.size() < 64) { thr[ch] = threshold_.load(); continue; }
        std::vector<float> s = tr;
        float med = med_of(s);
        std::vector<float> dev(s.size());
        for (size_t i = 0; i < s.size(); ++i) dev[i] = std::fabs(s[i] - med);
        float sigma = 1.4826f * med_of(dev);  // NSD，与面板噪声σ同源
        float t = -threshold_multiplier_.load() * sigma;
        thr[ch] = std::min(-5.0f, t);  // 不设幅值上限，仅保留 5µV 下限
    }
    return thr;
}

bool Worker::start() {
    if (running_) return true;
    stop_ = false;
    if (mode_ == SourceMode::Rhx) {
        RhxMetadata meta;
        std::string err;
        if (rhx_.connect(meta, err)) {
            std::vector<int> active(meta.num_channels);
            for (int i = 0; i < meta.num_channels; ++i) active[i] = i;
            if (rhx_.start_acquisition(active, err)) {
                state_->set_num_channels(meta.num_channels);
                status_ = "RHX: " + meta.controller_type + " " + std::to_string(meta.num_channels) + "ch";
                running_ = true;
                thread_ = std::thread([this] { loop(); });
                return true;
            }
        }
        status_ = "RHX 连接失败：" + err;  // 不回退 mock，由界面弹提示
        running_ = false;
        return false;
    }
    mock_.start();
    status_ = "Mock 数据源";
    running_ = true;
    thread_ = std::thread([this] { loop(); });
    return true;
}

void Worker::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    if (mode_ == SourceMode::Rhx) rhx_.disconnect();  // 关 5000+5001，彻底断开便于重连
    mock_.stop();
    running_ = false;
}

void Worker::loop() {
    if (mode_ == SourceMode::Rhx) {
        int counter = 0;
        int64_t samples_seen = 0;
        std::vector<float> thr;
        while (!stop_) {
            auto blocks = rhx_.poll_waveform_blocks(32);
            if (blocks.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
            for (const auto& blk : blocks) {
                if (counter++ % 32 == 0 || thr.size() != static_cast<size_t>(blk.num_channels)) {
                    thr = build_thresholds(blk.num_channels);
                    for (size_t i = 0; i < blk.channel_indices.size() && i < thr.size(); ++i)
                        state_->set_channel_threshold(blk.channel_indices[i], thr[i]);
                }
                for (int ch = 0; ch < blk.num_channels; ++ch)
                    state_->record_trace(blk.channel_indices[ch],
                                         blk.samples_uv.data() + static_cast<size_t>(ch) * blk.block_len,
                                         blk.block_len);
                samples_seen += blk.block_len;
                if (samples_seen <= 12000) continue;  // 0.4s 预热：只攒噪声估阈值，不检波分选
                std::lock_guard<std::mutex> lk(sorter_mtx_);
                auto t_sort = std::chrono::steady_clock::now();
                auto snips = sorter_->process_block(blk, thr);
                float ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - t_sort).count();
                latency_ms_ = 0.9f * latency_ms_.load() + 0.1f * ms;
                state_->record_snippets(snips);
            }
        }
        return;
    }
    const auto block_dur = std::chrono::microseconds(
        static_cast<int64_t>(mock_.block_len() / mock_.sample_rate() * 1e6));
    int counter = 0;
    int64_t samples_seen = 0;
    std::vector<float> thr;
    while (!stop_) {
        auto t0 = std::chrono::steady_clock::now();
        auto blk = mock_.next_block();
        if (counter++ % 32 == 0 || thr.empty()) {
            thr = build_thresholds(blk.num_channels);
            for (int ch = 0; ch < blk.num_channels && ch < static_cast<int>(thr.size()); ++ch)
                state_->set_channel_threshold(ch, thr[ch]);
        }
        for (int ch = 0; ch < blk.num_channels; ++ch)
            state_->record_trace(ch, blk.samples_uv.data() + static_cast<size_t>(ch) * blk.block_len,
                                 blk.block_len);
        samples_seen += blk.block_len;
        if (samples_seen > 12000) {  // 0.4s 预热后才检波分选
            std::lock_guard<std::mutex> lk(sorter_mtx_);
            auto t_sort = std::chrono::steady_clock::now();
            auto snips = sorter_->process_block(blk, thr);
            float ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - t_sort).count();
            latency_ms_ = 0.9f * latency_ms_.load() + 0.1f * ms;
            state_->record_snippets(snips);
        }
        auto elapsed = std::chrono::steady_clock::now() - t0;
        if (elapsed < block_dur) std::this_thread::sleep_for(block_dur - elapsed);
    }
}

}  // namespace app
