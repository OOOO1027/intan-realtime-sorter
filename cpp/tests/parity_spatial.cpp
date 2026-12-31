// 空间分选离线对拍：读 blocks.bin，跑 SpatialSorter，输出每通道 spike 数/units。
#include <cstdio>
#include <cstdint>
#include <vector>
#include <map>
#include <set>
#include "sorter/spatial_sorter.h"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: parity_spatial <blocks.bin>\n"); return 1; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::fprintf(stderr, "open fail\n"); return 1; }
    int magic = 0, B = 0, C = 0, T = 0;
    std::fread(&magic, 4, 1, f); std::fread(&B, 4, 1, f);
    std::fread(&C, 4, 1, f); std::fread(&T, 4, 1, f);
    std::vector<int32_t> ci(C); std::fread(ci.data(), 4, C, f);
    std::vector<int64_t> ts(B); std::fread(ts.data(), 8, B, f);
    std::vector<float> samples(static_cast<size_t>(B) * C * T);
    std::fread(samples.data(), 4, samples.size(), f);
    std::fclose(f);

    sorter::SpatialConfig cfg;
    cfg.method = sorter::ClusterMethod::Gmm;
    cfg.max_units_per_group = 6;
    sorter::SpatialSorter sorter(cfg);
    std::vector<float> thr(C, -50.0f);
    std::map<int, int> cnt;
    std::map<int, std::set<int>> units;
    for (int b = 0; b < B; ++b) {
        sorter::WaveformBlock blk;
        blk.timestamp_start = ts[b];
        blk.sample_rate_hz = 30000.0;
        blk.channel_indices = ci;
        blk.num_channels = C;
        blk.block_len = T;
        blk.samples_uv.assign(samples.begin() + static_cast<size_t>(b) * C * T,
                              samples.begin() + static_cast<size_t>(b + 1) * C * T);
        auto snips = sorter.process_block(blk, thr);
        for (const auto& s : snips) {
            cnt[s.channel_index]++;
            units[s.channel_index].insert(s.unit_id);
        }
    }
    sorter.wait_fit();
    int total = 0;
    for (const auto& kv : cnt) total += kv.second;
    std::printf("TOTAL spikes %d\n", total);
    for (int ch = 0; ch < 8; ++ch) {
        std::printf("ch%d spikes %d units", ch, cnt[ch]);
        for (int u : units[ch]) std::printf(" %d", u);
        std::printf(" (n=%zu)\n", units[ch].size());
    }
    std::printf("channels_with_spikes %zu\n", cnt.size());
    return 0;
}
