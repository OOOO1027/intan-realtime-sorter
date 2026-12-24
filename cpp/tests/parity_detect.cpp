// 对拍主程序：读 Python 导出的波形块二进制，跑 C++ 流式检波，输出 spike 二进制。
// 用法: parity_detect <blocks.bin> <spikes.bin>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <vector>

#include "sorter/detector.h"
#include "sorter/types.h"

static bool read_exact(std::ifstream& f, void* dst, size_t n) {
    f.read(reinterpret_cast<char*>(dst), n);
    return static_cast<size_t>(f.gcount()) == n;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: parity_detect blocks.bin spikes.bin\n"); return 2; }
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open input\n"); return 2; }

    int32_t magic = 0, version = 0, nblocks = 0, C = 0, T = 0;
    double sr = 0, thr = 0;
    read_exact(f, &magic, 4); read_exact(f, &version, 4);
    read_exact(f, &nblocks, 4); read_exact(f, &C, 4); read_exact(f, &T, 4);
    read_exact(f, &sr, 8); read_exact(f, &thr, 8);
    if (magic != 0x534F5254) { std::fprintf(stderr, "bad magic\n"); return 2; }

    std::vector<int32_t> channels(C);
    read_exact(f, channels.data(), 4 * C);
    std::vector<float> thresholds(C, static_cast<float>(thr));

    sorter::StreamingDetector det;
    std::vector<sorter::SpikeSnippet> all;
    std::vector<float> buf(static_cast<size_t>(C) * T);
    // 先把所有块读入内存，计时只测检波（排除磁盘 IO）。
    std::vector<sorter::WaveformBlock> blocks(nblocks);
    for (int b = 0; b < nblocks; ++b) {
        auto& blk = blocks[b];
        blk.num_channels = C; blk.block_len = T; blk.sample_rate_hz = sr;
        blk.channel_indices = channels;
        read_exact(f, &blk.timestamp_start, 8);
        blk.samples_uv.resize(buf.size());
        read_exact(f, blk.samples_uv.data(), 4 * buf.size());
    }
    f.close();
    auto t0 = std::chrono::steady_clock::now();
    for (const auto& blk : blocks) {
        auto snips = det.process_block(blk, thresholds);
        for (auto& s : snips) all.push_back(std::move(s));
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream o(argv[2], std::ios::binary);
    int32_t omagic = 0x5350494B;
    int32_t count = static_cast<int32_t>(all.size());
    o.write(reinterpret_cast<const char*>(&omagic), 4);
    o.write(reinterpret_cast<const char*>(&count), 4);
    for (const auto& s : all) {
        o.write(reinterpret_cast<const char*>(&s.timestamp), 8);
        o.write(reinterpret_cast<const char*>(&s.channel_index), 4);
        o.write(reinterpret_cast<const char*>(s.waveform_uv.data()), 4 * s.waveform_uv.size());
    }
    o.close();
    std::printf("cpp spikes=%d detect=%.2fms\n", count, ms);
    return 0;
}
