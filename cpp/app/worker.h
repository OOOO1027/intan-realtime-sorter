// 采集工作线程：数据源(mock/RHX) -> C++ 分选器 -> 状态仓。
#ifndef APP_WORKER_H
#define APP_WORKER_H

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mock_source.h"
#include "rhx_client.h"
#include "state_store.h"
#include "sorter/online_sorter.h"

namespace app {

enum class SourceMode { Mock, Rhx };

class Worker {
public:
    Worker(std::shared_ptr<StateStore> state, int num_channels, SourceMode mode = SourceMode::Rhx);
    ~Worker();

    bool start();
    void stop();
    bool running() const { return running_; }
    SourceMode mode() const { return mode_; }
    std::string status() const { return status_; }
    void set_threshold(float uv) { threshold_ = uv; }
    float threshold() const { return threshold_; }
    void set_sorter(sorter::ClusterMethod method, int max_units);
    void set_auto_threshold(bool on) { auto_threshold_ = on; }
    void set_threshold_multiplier(float m) { threshold_multiplier_ = m; }
    void set_artifact_rejection(bool on);
    void set_recv_buffer_mb(float mb) { rhx_.set_recv_buffer_bytes(static_cast<int>(mb * 1024 * 1024)); }
    int64_t dropped() const { return rhx_.dropped(); }
    float latency_ms() const { return latency_ms_.load(); }
    int64_t artifacts_suppressed() const;

private:
    void loop();
    std::vector<float> build_thresholds(int num_channels);

    std::shared_ptr<StateStore> state_;
    SourceMode mode_;
    MockSource mock_;
    RhxClient rhx_;
    std::unique_ptr<sorter::OnlineSorter> sorter_;
    mutable std::mutex sorter_mtx_;
    sorter::ClusterMethod method_ = sorter::ClusterMethod::Gmm;
    int max_units_ = 4;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::string status_;
    std::atomic<float> threshold_{-50.0f};
    std::atomic<bool> auto_threshold_{false};
    std::atomic<float> threshold_multiplier_{3.5f};
    std::atomic<bool> artifact_reject_{false};
    std::atomic<float> latency_ms_{0.0f};
};

}  // namespace app

#endif  // APP_WORKER_H