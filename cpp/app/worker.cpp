#include "worker.h"

#include <chrono>

namespace app {

Worker::Worker(std::shared_ptr<StateStore> state, int num_channels)
    : state_(std::move(state)), source_(num_channels) {}

Worker::~Worker() { stop(); }

void Worker::start() {
    if (running_) return;
    stop_ = false;
    running_ = true;
    source_.start();
    thread_ = std::thread([this] { loop(); });
}

void Worker::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    running_ = false;
    source_.stop();
}

void Worker::loop() {
    std::vector<float> thresholds(source_.num_channels(), -50.0f);
    const auto block_dur = std::chrono::microseconds(
        static_cast<int64_t>(source_.block_len() / source_.sample_rate() * 1e6));
    while (!stop_) {
        auto t0 = std::chrono::steady_clock::now();
        auto blk = source_.next_block();
        auto snips = sorter_.process_block(blk, thresholds);
        state_->record_snippets(snips);
        auto elapsed = std::chrono::steady_clock::now() - t0;
        if (elapsed < block_dur) std::this_thread::sleep_for(block_dur - elapsed);
    }
}

}  // namespace app
