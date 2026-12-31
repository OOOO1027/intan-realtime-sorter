// 在线多通道分选器（移植自 Python OnlineGMMSorter）：流式检波 + 每通道滚动模型
// + 异步拟合线程池 + unit 对齐。process_block 逐块；process_blocks 跨块攒批。
#ifndef SORTER_ONLINE_SORTER_H
#define SORTER_ONLINE_SORTER_H

#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "sorter/detector.h"
#include "sorter/model_fit.h"
#include "sorter/rolling_model.h"
#include "sorter/sorter_base.h"
#include "sorter/thread_pool.h"
#include "sorter/types.h"

namespace sorter {

struct SorterConfig {
    ClusterMethod method = ClusterMethod::Gmm;
    int max_units = 4;
    int window = 512;        // 大窗聚类更稳，避免小窗 unit 漂移膨胀
    int min_samples = 64;
    int refit_every = 256;
    float confidence = 0.55f;
    int fit_threads = 4;
    DetectorParams detector;
};

// 单通道滚动模型：波形缓冲 + 拟合参数 + 异步拟合状态。
class ChannelModel {
public:
    explicit ChannelModel(const SorterConfig& cfg) : cfg_(cfg) {}

    void add(const float* wf, int W);
    bool pending_fit();
    // 取缓冲快照并标记 inflight（调用方持锁）；返回是否应提交拟合。
    bool begin_fit(std::vector<float>& snapshot, int& N, int& W,
                   std::vector<UnitCenter>& prev, int32_t& next_uid);
    void apply_fit(const FitResult& res);
    int32_t predict(const float* wf, std::vector<float>* coords = nullptr);

    std::mutex mtx;
private:
    SorterConfig cfg_;
    std::vector<std::vector<float>> buffer_;
    int since_fit_ = 0;
    bool pending_ = false;
    bool inflight_ = false;
    ModelParams params_;
    RollingModel classifier_;
    std::unordered_map<int32_t, std::vector<float>> unit_templates_;  // 累积 uid->模板（跨 refit 稳定对齐）
    int32_t next_uid_ = 1;
    int W_ = 0;
};

class OnlineSorter : public ISorter {
public:
    explicit OnlineSorter(const SorterConfig& cfg = {});
    ~OnlineSorter();

    void reset() override;
    // 逐块分选，返回带 unit_id 的片段。thresholds 每通道阈值。
    std::vector<SpikeSnippet> process_block(
        const WaveformBlock& block, const std::vector<float>& thresholds) override;
    // 跨块攒批分选（高负载向量化路径的 C++ 对应）。
    std::vector<SpikeSnippet> process_blocks(
        const std::vector<WaveformBlock>& blocks, const std::vector<float>& thresholds);

    void wait_fit() override;  // 等待异步拟合完成（对拍/测试用）

    void set_artifact_threshold(float uv) override { detector_.set_artifact_threshold(uv); }
    int64_t artifacts_suppressed() const override { return detector_.artifacts_suppressed(); }

private:
    ChannelModel& model_for(int ch);
    void request_one_fit();
    void classify_snippets(std::vector<SpikeSnippet>& snips);

    SorterConfig cfg_;
    StreamingDetector detector_;
    std::mutex models_mtx_;
    std::unordered_map<int, std::unique_ptr<ChannelModel>> models_;
    ThreadPool fit_pool_;
    std::atomic<int> active_fits_{0};
    std::mutex wait_mtx_;
    std::condition_variable wait_cv_;
};

}  // namespace sorter

#endif  // SORTER_ONLINE_SORTER_H
