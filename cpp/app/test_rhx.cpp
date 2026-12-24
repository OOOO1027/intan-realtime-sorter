// C++ RHX 客户端验证：连接真实 RHX，读元数据，采集波形并检波。
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>

#include "rhx_client.h"
#include "sorter/detector.h"

int main(int argc, char** argv) {
    app::RhxConfig cfg;
    if (argc > 1) {
        cfg.command_port = std::atoi(argv[1]);
        cfg.waveform_port = cfg.command_port + 1;
        cfg.spike_port = cfg.command_port + 2;
    }
    app::RhxClient client(cfg);
    app::RhxMetadata meta;
    std::string err;
    if (!client.connect(meta, err)) { std::printf("connect FAIL: %s\n", err.c_str()); return 1; }
    std::printf("connected: %s channels=%d sr=%.0f\n",
                meta.controller_type.c_str(), meta.num_channels, meta.sample_rate_hz);
    std::printf("first channels:");
    for (int i = 0; i < std::min(4, meta.num_channels); ++i) std::printf(" %s", meta.native_names[i].c_str());
    std::printf("\n");

    std::vector<int> active;
    for (int i = 0; i < std::min(32, meta.num_channels); ++i) active.push_back(i);
    if (!client.start_acquisition(active, err)) { std::printf("start FAIL: %s\n", err.c_str()); return 1; }
    std::printf("acquisition started, active=%zu\n", active.size());

    sorter::StreamingDetector det;
    std::vector<float> thr(active.size(), -50.0f);
    int total_blocks = 0, total_spikes = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) {
        auto blocks = client.poll_waveform_blocks(32);
        if (blocks.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        for (const auto& b : blocks) {
            total_blocks++;
            auto snips = det.process_block(b, thr);
            total_spikes += static_cast<int>(snips.size());
        }
    }
    std::printf("3s: blocks=%d spikes=%d\n", total_blocks, total_spikes);
    client.stop_acquisition();
    client.disconnect();
    return total_blocks > 0 ? 0 : 2;
}
