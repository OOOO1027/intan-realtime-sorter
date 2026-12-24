#include "worker.h"

#include <chrono>

namespace app {

Worker::Worker(std::shared_ptr<StateStore> state, int num_channels, SourceMode mode)
    : state_(std::move(state)), mode_(mode), mock_(num_channels) {}

Worker::~Worker() { stop(); }

void Worker::start() {
    if (running_) return;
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
                return;
            }
        }
        // RHX 不可用 -> 回退 mock
        mode_ = SourceMode::Mock;
        status_ = "RHX 不可用(" + err + ")，回退 mock";
    }

    mock_.start();
    status_ = "Mock 数据源";
    running_ = true;
    thread_ = std::thread([this] { loop(); });
}

void Worker::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    if (mode_ == SourceMode::Rhx) rhx_.stop_acquisition();
    mock_.stop();
    running_ = false;
}

void Worker::loop() {
    if (mode_ == SourceMode::Rhx) {
        while (!stop_) {
            auto blocks = rhx_.poll_waveform_blocks(32);
            if (blocks.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            for (const auto& blk : blocks) {
                std::vector<float> thr(blk.num_channels, threshold_.load());
                auto snips = sorter_.process_block(blk, thr);
                state_->record_snippets(snips);
                for (int ch = 0; ch < blk.num_channels; ++ch)
                    state_->record_trace(blk.channel_indices[ch],
                                         blk.samples_uv.data() + static_cast<size_t>(ch) * blk.block_len,
                                         blk.block_len);
            }
        }
        return;
    }
    // Mock
    std::vector<float> thresholds(mock_.num_channels(), threshold_.load());
    const auto block_dur = std::chrono::microseconds(
        static_cast<int64_t>(mock_.block_len() / mock_.sample_rate() * 1e6));
    while (!stop_) {
        auto t0 = std::chrono::steady_clock::now();
        thresholds.assign(mock_.num_channels(), threshold_.load());
        auto blk = mock_.next_block();
        auto snips = sorter_.process_block(blk, thresholds);
        state_->record_snippets(snips);
        for (int ch = 0; ch < blk.num_channels; ++ch)
            state_->record_trace(ch, blk.samples_uv.data() + static_cast<size_t>(ch) * blk.block_len,
                                 blk.block_len);
        auto elapsed = std::chrono::steady_clock::now() - t0;
        if (elapsed < block_dur) std::this_thread::sleep_for(block_dur - elapsed);
    }
}

}  // namespace app
