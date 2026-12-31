#include "worker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>

namespace app {

// 阈值并行执行器：调用线程和固定数量的辅助线程共同处理本轮通道。
// 调用线程必须等所有任务结束后才返回，保证阈值更新时点与串行版本一致。
class ThresholdPool {
public:
    explicit ThresholdPool(int helper_count) : helper_count_(helper_count) {
        try {
            workers_.reserve(static_cast<size_t>(helper_count_));
            for (int i = 0; i < helper_count_; ++i)
                workers_.emplace_back([this] { loop(); });
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
                ++generation_;
            }
            cv_.notify_all();
            for (auto& t : workers_) if (t.joinable()) t.join();
            throw;
        }
    }

    ~ThresholdPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    void parallel_for(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (helper_count_ == 0) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        if (count == 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = &fn;
            count_ = count;
            cursor_.store(0, std::memory_order_relaxed);
            remaining_.store(helper_count_, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> el(error_mtx_);
                error_ = nullptr;
            }
            failed_.store(false, std::memory_order_relaxed);
            ++generation_;
        }
        cv_.notify_all();

        // 调用线程也参与计算；总并行度为 helper_count + 1。
        for (;;) {
            int i = cursor_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count || failed_.load(std::memory_order_relaxed)) break;
            run_one(fn, i);
        }
        std::unique_lock<std::mutex> dl(done_mtx_);
        done_cv_.wait(dl, [this] {
            return remaining_.load(std::memory_order_acquire) == 0;
        });

        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> el(error_mtx_);
            err = error_;
            error_ = nullptr;
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void run_one(const std::function<void(int)>& fn, int i) noexcept {
        try {
            fn(i);
        } catch (...) {
            failed_.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> el(error_mtx_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int)>* fn = nullptr;
            int count = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                fn = fn_;
                count = count_;
            }
            for (;;) {
                int i = cursor_.fetch_add(1, std::memory_order_relaxed);
                if (i >= count || failed_.load(std::memory_order_relaxed)) break;
                run_one(*fn, i);
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dl(done_mtx_);
                done_cv_.notify_all();
            }
        }
    }

    int helper_count_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    std::mutex error_mtx_;
    std::exception_ptr error_;
    const std::function<void(int)>* fn_ = nullptr;
    int count_ = 0;
    std::atomic<int> cursor_{0};
    std::atomic<int> remaining_{0};
    std::atomic<bool> failed_{false};
    uint64_t generation_ = 0;
    bool stop_ = false;
};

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
    if (!threshold_pool_)
        threshold_pool_ = std::make_unique<ThresholdPool>(3);  // Worker + 3 辅助线程 = 4 路
    // 自动阈值：复用面板单通道同款 NSD（12000 点单次 MAD、平均中位数）× 倍数（默认 3.5）。
    auto med_of = [](std::vector<float>& v) {
        size_t n = v.size();
        size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return n % 2 ? v[mid] : 0.5f * (*std::max_element(v.begin(), v.begin() + mid) + v[mid]);
    };
    std::vector<float> thr(num_channels, -50.0f);
    threshold_pool_->parallel_for(num_channels, [&](int ch) {
        if (state_->channel_abnormal(ch)) { thr[ch] = threshold_.load(); return; }  // 异常通道不算阈值
        auto tr = state_->channel_trace(ch, 12000);
        if (tr.size() < 64) { thr[ch] = threshold_.load(); return; }
        std::vector<float> s = tr;
        float med = med_of(s);
        std::vector<float> dev(s.size());
        for (size_t i = 0; i < s.size(); ++i) dev[i] = std::fabs(s[i] - med);
        float sigma = 1.4826f * med_of(dev);  // NSD，与面板噪声σ同源
        float t = -threshold_multiplier_.load() * sigma;
        thr[ch] = std::min(-5.0f, t);  // 不设幅值上限，仅保留 5µV 下限
    });
    return thr;
}

bool Worker::start() {
    if (running_) return true;
    stop_ = false;
    std::string err;
    if (source_->start(err)) {
        state_->set_num_channels(source_->num_channels());
        source_->refresh_enabled();
        state_->set_enabled_states(source_->enabled_states());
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
    threshold_pool_.reset();  // 本轮停止后再回收阈值辅助线程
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
    constexpr int kThresholdRebuildBlocks = 128;  // 每 128 块（约 0.55s）重建一次阈值
    int counter = 0;
    int64_t samples_seen = 0;
    std::vector<float> thr;
    bool warm_thr_ready = false;  // 首次进入检波前必须重建一次，避免用 -50µV 兜底阈值
    auto last_en_refresh = std::chrono::steady_clock::now();
    while (!stop_) {
        if (reset_requested_.exchange(false)) {  // 清除后重新预热/重估阈值
            counter = 0;
            samples_seen = 0;
            thr.clear();
            warm_thr_ready = false;
        }
        // 周期刷新通道 enable 状态（支持 RHX 采集中动态 disable）。
        auto now = std::chrono::steady_clock::now();
        if (now - last_en_refresh >= std::chrono::seconds(2)) {
            last_en_refresh = now;
            if (source_) {
                source_->refresh_enabled();
                state_->set_enabled_states(source_->enabled_states());
            }
        }
        auto blocks = source_->poll_waveform_blocks(32);
        if (blocks.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        for (const auto& blk : blocks) {
            const bool entering_detection =
                !warm_thr_ready && samples_seen + blk.block_len > 12000;
            if (thr.size() != static_cast<size_t>(blk.num_channels) ||
                counter % kThresholdRebuildBlocks == 0 || entering_detection) {
                thr = build_thresholds(blk.num_channels);
                for (size_t i = 0; i < blk.channel_indices.size() && i < thr.size(); ++i)
                    state_->set_channel_threshold(blk.channel_indices[i], thr[i]);
                if (samples_seen + blk.block_len > 12000) warm_thr_ready = true;
            }
            counter++;
            for (int ch = 0; ch < blk.num_channels; ++ch) {
                if (!state_->channel_enabled(blk.channel_indices[ch])) continue;  // 禁用通道不记波形
                state_->record_trace(blk.channel_indices[ch],
                                     blk.samples_uv.data() + static_cast<size_t>(ch) * blk.block_len,
                                     blk.block_len);
            }
            samples_seen += blk.block_len;
            if (samples_seen <= 12000) continue;  // 0.4s 预热：只攒噪声估阈值，不检波分选
            std::lock_guard<std::mutex> lk(sorter_mtx_);
            auto t_sort = std::chrono::steady_clock::now();
            // 屏蔽异常通道采样（置零），检波/分选不再处理它们（trace 仍保留供噪声恢复判定）。
            const sorter::WaveformBlock* sort_blk = &blk;
            sorter::WaveformBlock masked;
            bool has_abnormal = false;
            for (int ch = 0; ch < blk.num_channels; ++ch)
                if (state_->channel_abnormal(blk.channel_indices[ch])) { has_abnormal = true; break; }
            if (has_abnormal) {
                masked = blk;
                for (int ch = 0; ch < masked.num_channels; ++ch)
                    if (state_->channel_abnormal(masked.channel_indices[ch]))
                        std::fill(masked.row(ch), masked.row(ch) + masked.block_len, 0.0f);
                sort_blk = &masked;
            }
            auto snips = sorter_->process_block(*sort_blk, thr);
            float ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - t_sort).count();
            latency_ms_ = 0.9f * latency_ms_.load() + 0.1f * ms;
            // 禁用/异常通道的 spike 不记录（不进行后续处理/不显示）。
            snips.erase(std::remove_if(snips.begin(), snips.end(),
                            [this](const sorter::SpikeSnippet& s) {
                                return !state_->channel_enabled(s.channel_index) ||
                                       state_->channel_abnormal(s.channel_index);
                            }),
                        snips.end());
            state_->record_snippets(snips);
        }
    }
}

}  // namespace app
