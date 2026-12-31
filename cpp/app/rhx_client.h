// C++ Intan RHX TCP 客户端（移植自 Python rhx_client.py）：
// 5000 命令 / 5001 波形 / 5002 Spike。命令协议 + 通道发现 + 频段布局 + 波形接收解析。
#ifndef APP_RHX_CLIENT_H
#define APP_RHX_CLIENT_H

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "block_source.h"
#include "sorter/types.h"

namespace app {

struct RhxConfig {
    std::string host = "127.0.0.1";
    int command_port = 5000;
    int waveform_port = 5001;
    int spike_port = 5002;
    int block_size = 128;
    float adc_to_uv_scale = 0.195f;
    int adc_zero_offset = 32768;
    int recv_buffer_bytes = 4 * 1024 * 1024;  // TCP 接收缓冲（原版 recv_buffer_mb）
};

struct RhxMetadata {
    double sample_rate_hz = 0;
    int num_channels = 0;
    std::vector<std::string> native_names;
    std::string controller_type;
};

class RhxClient : public BlockSource {
public:
    explicit RhxClient(const RhxConfig& cfg = {});
    ~RhxClient();

    bool connect(RhxMetadata& meta, std::string& err);
    void disconnect();
    bool connected() const { return connected_; }

    // BlockSource：connect + 全通道 HIGH/spike 采集。
    bool start(std::string& err) override;
    void stop() override;

    // 开启 active 通道 HIGH 输出 + 全通道 spike，启动波形接收线程。
    bool start_acquisition(const std::vector<int>& active, std::string& err);
    void stop_acquisition();

    std::vector<sorter::WaveformBlock> poll_waveform_blocks(int max_blocks) override;
    double sample_rate() const override { return sample_rate_; }
    int num_channels() const override { return num_channels_; }
    int64_t dropped() const override { return dropped_.load(); }
    int64_t buffer_dropped_bytes() const override { return buffer_dropped_bytes_.load(); }
    int64_t buffer_dropped_events() const override { return buffer_dropped_events_.load(); }
    void reset_dropped() override {
        dropped_.store(0);
        buffer_dropped_bytes_.store(0);
        buffer_dropped_events_.store(0);
    }
    void set_recv_buffer_bytes(int bytes) override { cfg_.recv_buffer_bytes = bytes; }
    std::vector<bool> enabled_states() const override { return enabled_; }
    void refresh_enabled() override;

private:
    uintptr_t cmd_sock_ = ~uintptr_t(0);
    uintptr_t wave_sock_ = ~uintptr_t(0);
    RhxConfig cfg_;
    bool connected_ = false;
    double sample_rate_ = 30000.0;
    int num_channels_ = 0;
    std::vector<std::string> names_;
    std::string controller_;

    // 布局
    std::vector<int> active_;
    int words_per_frame_ = 0;
    std::vector<int> high_slots_;          // 每个 active 通道 HIGH 字在帧内下标
    std::vector<std::vector<bool>> band_flags_;  // [ch][band]
    std::vector<bool> enabled_;                  // [ch] 通道 enable 状态

    // 命令协议
    bool send_commands(const std::vector<std::string>& cmds);
    std::vector<std::pair<std::string, std::string>> read_returns(int count, double timeout_s);
    std::vector<std::string> query_batch(const std::vector<std::string>& params);
    std::string query_one(const std::string& param);
    bool connect_socket(int port, uintptr_t& sock);
    void close_socket(uintptr_t& sock);
    void discover_channels();
    void discover_band_flags();
    void discover_enabled();
    void rebuild_layout();
    void ensure_data_ports();

    // 接收线程
    void recv_loop();
    std::thread recv_thread_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::mutex buf_mtx_;
    std::deque<sorter::WaveformBlock> wave_buf_;
    std::atomic<int64_t> dropped_{0};
    std::atomic<int64_t> buffer_dropped_bytes_{0};
    std::atomic<int64_t> buffer_dropped_events_{0};
    static constexpr int kMaxBlocks = 512;
};

}  // namespace app

#endif  // APP_RHX_CLIENT_H
