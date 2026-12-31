// 分选器统一接口：单通道在线分选与四通道空间分选共用，供 worker 按模式切换。
#ifndef SORTER_SORTER_BASE_H
#define SORTER_SORTER_BASE_H

#include <cstdint>
#include <vector>

#include "sorter/types.h"

namespace sorter {

class ISorter {
public:
    virtual ~ISorter() = default;
    // 逐块分选，返回带 unit_id 的片段。thresholds 为每通道阈值（µV）。
    virtual std::vector<SpikeSnippet> process_block(
        const WaveformBlock& block, const std::vector<float>& thresholds) = 0;
    virtual void reset() = 0;
    virtual void wait_fit() = 0;
    virtual void set_artifact_threshold(float uv) = 0;
    virtual int64_t artifacts_suppressed() const = 0;
};

}  // namespace sorter

#endif  // SORTER_SORTER_BASE_H
