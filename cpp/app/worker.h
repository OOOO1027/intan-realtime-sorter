// 采集工作线程：数据源(mock/RHX) -> C++ 分选器 -> 状态仓。
#ifndef APP_WORKER_H
#define APP_WORKER_H

#include <atomic>
#include <memory>
#include <string>
#include <thread>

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

    void start();
    void stop();
    bool running() const { return running_; }
    SourceMode mode() const { return mode_; }
    std::string status() const { return status_; }
    void set_threshold(float uv) { threshold_ = uv; }
    float threshold() const { return threshold_; }

private:
    void loop();
    std::shared_ptr<StateStore> state_;
    SourceMode mode_;
    MockSource mock_;
    RhxClient rhx_;
    sorter::OnlineSorter sorter_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::string status_;
    std::atomic<float> threshold_{-50.0f};
};

}  // namespace app

#endif  // APP_WORKER_H
