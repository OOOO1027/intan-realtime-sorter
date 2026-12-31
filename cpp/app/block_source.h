// 抽象波形块数据源：统一 RHX TCP / Mock / RHX 内嵌 FIFO 三种来源，
// 让 Worker 的分选循环与数据来源解耦（独立程序与 RHX 内嵌共用一份循环）。
#ifndef APP_BLOCK_SOURCE_H
#define APP_BLOCK_SOURCE_H

#include <cstdint>
#include <string>
#include <vector>

#include "sorter/types.h"

namespace app {

class BlockSource {
public:
    virtual ~BlockSource() = default;

    // 建立数据流；失败时写 err 返回 false。
    virtual bool start(std::string& err) = 0;
    virtual void stop() = 0;

    // 非阻塞取最多 max_blocks 个波形块；无数据返回空（调用方短暂 sleep）。
    virtual std::vector<sorter::WaveformBlock> poll_waveform_blocks(int max_blocks) = 0;

    virtual double sample_rate() const = 0;
    virtual int num_channels() const = 0;
    virtual int64_t dropped() const = 0;
    // 接收缓冲层丢弃的字节数/事件数（与上面的块队列 dropped 分开统计）。
    // 默认 0；只有实现了固定容量接收缓冲的数据源才可能非零。
    virtual int64_t buffer_dropped_bytes() const { return 0; }
    virtual int64_t buffer_dropped_events() const { return 0; }

    // 可选：接收缓冲（仅 TCP 源有意义）。
    virtual void set_recv_buffer_bytes(int /*bytes*/) {}
    // 可选：清除时重置丢帧计数。
    virtual void reset_dropped() {}
    // 可选：通道 enable 状态（空=全部启用）；RHX 里 disable 的通道不显示波形。
    virtual std::vector<bool> enabled_states() const { return {}; }
    // 可选：重新查询通道 enable 状态（支持采集中动态 disable）。
    virtual void refresh_enabled() {}
};

}  // namespace app

#endif  // APP_BLOCK_SOURCE_H
