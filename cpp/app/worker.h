// 采集工作线程：mock 源 -> C++ 分选器 -> 状态仓（对应 Python AcquisitionWorker）。
#ifndef APP_WORKER_H
#define APP_WORKER_H

#include <atomic>
#include <memory>
#include <thread>

#include "mock_source.h"
#include "state_store.h"
#include "sorter/online_sorter.h"

namespace app {

class Worker {
public:
    Worker(std::shared_ptr<StateStore> state, int num_channels);
    ~Worker();

    void start();
    void stop();
    bool running() const { return running_; }

private:
    void loop();
    std::shared_ptr<StateStore> state_;
    MockSource source_;
    sorter::OnlineSorter sorter_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
};

}  // namespace app

#endif  // APP_WORKER_H
