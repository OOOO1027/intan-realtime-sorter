#include "worker.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace app {

Worker::Worker(std::shared_ptr<StateStore> state, std::unique_ptr<BlockSource> source)
    : state_(std::move(state)), source_(std::move(source)) {
    create_sorter();
}

Worker::~Worker() { stop(); }

void Worker::create_sorter() {
    if (spatial_mode_) {
        sorter::SpatialConfig scfg;
        scfg.method = method_;
        scfg.max_units_per_group = max_units_;
        scfg.model.method = method_;
        scfg.model.max_units = max_units_;
        sorter_ = std::make_unique<sorter::SpatialSorter>(scfg);
    } else {
        sorter::SorterConfig cfg;
        cfg.method = method_;
        cfg.max_units = max_units_;
        sorter_ = std::make_unique<sorter::OnlineSorter>(cfg);
    }
    sorter_->set_artifact_threshold(artifact_reject_ ? 500.0f : -1.0f);
}

void Worker::set_sorter(sorter::ClusterMethod method, int max_units) {
    std::lock_guard<std::mutex> lk(sorter_mtx_);
    method_ = method;
    max_units_ = max_units;
    create_sorter();
}

void Worker::set_spatial_mode(bool on) {
    std::lock_guard<std::mutex> lk(sorter_mtx_);
    if (spatial_mode_ == on) return;
    spatial_mode_ = on;
    create_sorter();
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
    std::string err;
    if (source_->start(err)) {
        state_->set_num_channels(source_->num_channels());
        status_ = "已连接：" + std::to_string(source_->num_channels()) + " 通道";
        running_ = true;
        thread_ = std::thread([this] { loop(); });
        return true;
    }
    status_ = "连接失败：" + err;
    running_ = false;
    return false;
}

void Worker::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    if (source_) source_->stop();
    running_ = false;
}

void Worker::reset_data() {
    {
        std::lock_guard<std::mutex> lk(sorter_mtx_);
        if (sorter_) sorter_->reset();  // 清模型/模板/unit 编号/检波器尾缓冲
    }
    if (source_) source_->reset_dropped();
    reset_requested_.store(true);  // 循环下一轮重置预热与阈值计数
}

void Worker::loop() {
    int counter = 0;
    int64_t samples_seen = 0;
    std::vector<float> thr;
    while (!stop_) {
        if (reset_requested_.exchange(false)) {  // 清除后重新预热/重估阈值
            counter = 0;
            samples_seen = 0;
            thr.clear();
        }
        auto blocks = source_->poll_waveform_blocks(32);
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
}

}  // namespace app
