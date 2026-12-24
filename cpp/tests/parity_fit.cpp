// fit 对拍：读特征，C++ fit_model 拟合后 predict，输出 unit_id（与 Python 分区比对 ARI）。
// 用法: parity_fit <fit_input.bin> <fit_out.bin>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#include "sorter/model_fit.h"
#include "sorter/rolling_model.h"

static bool rd(std::ifstream& f, void* d, size_t n) {
    f.read(reinterpret_cast<char*>(d), n);
    return static_cast<size_t>(f.gcount()) == n;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: parity_fit in.bin out.bin\n"); return 2; }
    std::ifstream f(argv[1], std::ios::binary);
    int32_t magic, N, W, max_units, method;
    rd(f, &magic, 4); rd(f, &N, 4); rd(f, &W, 4); rd(f, &max_units, 4); rd(f, &method, 4);
    if (magic != 0x4649544D) { std::fprintf(stderr, "bad magic\n"); return 2; }
    std::vector<float> feats(static_cast<size_t>(N) * W);
    rd(f, feats.data(), 4 * feats.size());
    f.close();

    auto res = sorter::fit_model(feats, N, W,
        method == 1 ? sorter::ClusterMethod::Kmeans
                    : (method == 2 ? sorter::ClusterMethod::Bayes : sorter::ClusterMethod::Gmm),
        max_units, {}, 1);
    sorter::RollingModel model;
    model.set_params(res.params);
    std::vector<int32_t> uids(N, 0);
    if (res.ok)
        for (int i = 0; i < N; ++i) uids[i] = model.predict(feats.data() + static_cast<size_t>(i) * W);

    std::fprintf(stderr, "K=%d comp_uid=[", res.params.K);
    for (int c = 0; c < res.params.K; ++c) std::fprintf(stderr, "%d,", res.params.comp_uid[c]);
    std::fprintf(stderr, "] weights=[");
    for (int c = 0; c < res.params.K; ++c) std::fprintf(stderr, "%.3f,", res.params.weights[c]);
    std::fprintf(stderr, "] uid_hist=");
    std::vector<int> hist(8, 0);
    for (int u : uids) if (u >= 0 && u < 8) hist[u]++;
    for (int u = 0; u < 8; ++u) if (hist[u]) std::fprintf(stderr, "%d:%d ", u, hist[u]);
    std::fprintf(stderr, "\n");

    std::ofstream o(argv[2], std::ios::binary);
    int32_t omagic = 0x55494453;
    o.write(reinterpret_cast<const char*>(&omagic), 4);
    o.write(reinterpret_cast<const char*>(&N), 4);
    o.write(reinterpret_cast<const char*>(uids.data()), 4 * N);
    o.close();

    // 导出 PCA 投影供 Python 检验可分性。
    std::string pj = std::string(argv[2]) + ".proj";
    std::ofstream po(pj, std::ios::binary);
    int32_t D = res.params.D;
    po.write(reinterpret_cast<const char*>(&N), 4);
    po.write(reinterpret_cast<const char*>(&D), 4);
    po.write(reinterpret_cast<const char*>(res.projected.data()), 4 * res.projected.size());
    po.close();
    std::printf("cpp fit ok=%d K=%d predicted=%d\n", res.ok ? 1 : 0, res.params.K, N);
    return 0;
}
