// 采集工作线程：BlockSource(mock/RHX TCP/内嵌 FIFO) -> C++ 分选器 -> 状态仓。
// 分选循环与数据源解耦，独立程序与 RHX 内嵌模块共用同一份循环。
#ifndef APP_WORKER_H
#define APP_WORKER_H

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "block_source.h"
#include "state_store.h"
#include "sorter/online_sorter.h"
#include "sorter/sorter_base.h"
#include "sorter/spatial_sorter.h"

namespace app {

class ThresholdPool;

// 保留供界面数据源下拉使用（Worker 本身不再依赖具体来源）。
enum class SourceMode { Mock, Rhx };

class Worker {
public:
    Worker(std::shared_ptr<StateStore> state, std::unique_ptr<BlockSource> source);
    ~Worker();

    bool start();
    void stop();
    // 清除数据：重置分选器内部状态 + 重启预热 + 清零丢帧（状态仓由调用方 clear）。
    void reset_data();
    bool running() const { return running_; }
    std::string status() const { return status_; }
    void set_threshold(float uv) { threshold_ = uv; }
    float threshold() const { return threshold_; }
    void set_sorter(sorter::ClusterMethod method, int max_units);
    void set_spatial_mode(bool on);
    void set_auto_threshold(bool on) { auto_threshold_ = on; }
    void set_threshold_multiplier(float m) { threshold_multiplier_ = m; }
    void set_artifact_rejection(bool on);
    void set_recv_buffer_mb(float mb) { source_->set_recv_buffer_bytes(static_cast<int>(mb * 1024 * 1024)); }
    int64_t dropped() const { return source_->dropped(); }
    int64_t buffer_dropped_bytes() const { return source_->buffer_dropped_bytes(); }
    int64_t buffer_dropped_events() const { return source_->buffer_dropped_events(); }
    float latency_ms() const { return latency_ms_.load(); }
    int64_t artifacts_suppressed() const;

private:
    void loop();
    std::vector<float> build_thresholds(int num_channels);
    void create_sorter();

    std::shared_ptr<StateStore> state_;
    std::unique_ptr<BlockSource> source_;
    std::unique_ptr<sorter::ISorter> sorter_;
    std::unique_ptr<ThresholdPool> threshold_pool_;
    mutable std::mutex sorter_mtx_;
    sorter::ClusterMethod method_ = sorter::ClusterMethod::Gmm;
    int max_units_ = 4;
    bool spatial_mode_ = false;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> reset_requested_{false};
    std::string status_;
    std::atomic<float> threshold_{-50.0f};
    std::atomic<bool> auto_threshold_{false};
    std::atomic<float> threshold_multiplier_{3.5f};
    std::atomic<bool> artifact_reject_{false};
    std::atomic<float> latency_ms_{0.0f};
};

}  // namespace app

#endif  // APP_WORKER_H
