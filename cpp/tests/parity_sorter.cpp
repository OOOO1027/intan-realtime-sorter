// 完整流水线对拍：读波形块，跑 C++ OnlineSorter，输出 spike(含 unit_id) + 计时。
// 用法: parity_sorter <blocks.bin> <spikes.bin> [batch]
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <vector>

#include "sorter/online_sorter.h"
#include "sorter/types.h"

static bool rd(std::ifstream& f, void* d, size_t n) {
    f.read(reinterpret_cast<char*>(d), n);
    return static_cast<size_t>(f.gcount()) == n;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: parity_sorter blocks.bin spikes.bin [batch]\n"); return 2; }
    int batch = argc > 3 ? std::atoi(argv[3]) : 0;
    std::ifstream f(argv[1], std::ios::binary);
    int32_t magic, version, nblocks, C, T; double sr, thr;
    rd(f, &magic, 4); rd(f, &version, 4); rd(f, &nblocks, 4); rd(f, &C, 4); rd(f, &T, 4);
    rd(f, &sr, 8); rd(f, &thr, 8);
    std::vector<int32_t> channels(C); rd(f, channels.data(), 4 * C);
    std::vector<float> thresholds(C, static_cast<float>(thr));
    std::vector<sorter::WaveformBlock> blocks(nblocks);
    for (int b = 0; b < nblocks; ++b) {
        auto& blk = blocks[b];
        blk.num_channels = C; blk.block_len = T; blk.sample_rate_hz = sr;
        blk.channel_indices = channels;
        rd(f, &blk.timestamp_start, 8);
        blk.samples_uv.resize(static_cast<size_t>(C) * T);
        rd(f, blk.samples_uv.data(), 4 * blk.samples_uv.size());
    }
    f.close();

    sorter::SorterConfig cfg;
    sorter::OnlineSorter sorter(cfg);
    std::vector<sorter::SpikeSnippet> all;
    auto t0 = std::chrono::steady_clock::now();
    if (batch > 0) {
        for (int i = 0; i < nblocks; i += batch) {
            int end = std::min(nblocks, i + batch);
            std::vector<sorter::WaveformBlock> sub(blocks.begin() + i, blocks.begin() + end);
            auto s = sorter.process_blocks(sub, thresholds);
            for (auto& x : s) all.push_back(std::move(x));
        }
    } else {
        for (const auto& blk : blocks) {
            auto s = sorter.process_block(blk, thresholds);
            for (auto& x : s) all.push_back(std::move(x));
        }
    }
    sorter.wait_fit();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream o(argv[2], std::ios::binary);
    int32_t omagic = 0x5350494B;
    int32_t count = static_cast<int32_t>(all.size());
    o.write(reinterpret_cast<const char*>(&omagic), 4);
    o.write(reinterpret_cast<const char*>(&count), 4);
    for (const auto& s : all) {
        o.write(reinterpret_cast<const char*>(&s.timestamp), 8);
        o.write(reinterpret_cast<const char*>(&s.channel_index), 4);
        o.write(reinterpret_cast<const char*>(&s.unit_id), 4);
        o.write(reinterpret_cast<const char*>(s.waveform_uv.data()), 4 * s.waveform_uv.size());
    }
    o.close();
    std::printf("cpp sorter spikes=%d time=%.1fms\n", count, ms);
    return 0;
}
