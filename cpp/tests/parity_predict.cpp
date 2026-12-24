// predict 对拍：读 Python 导出的拟合参数+特征，跑 C++ predict，输出 unit_id。
// 用法: parity_predict <pred_input.bin> <pred_out.bin>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#include "sorter/rolling_model.h"

static bool rd(std::ifstream& f, void* d, size_t n) {
    f.read(reinterpret_cast<char*>(d), n);
    return static_cast<size_t>(f.gcount()) == n;
}
static std::vector<float> rdf(std::ifstream& f, size_t n) {
    std::vector<float> v(n); rd(f, v.data(), 4 * n); return v;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: parity_predict in.bin out.bin\n"); return 2; }
    std::ifstream f(argv[1], std::ios::binary);
    int32_t magic, method, W, D, K, ready;
    float confidence, reject;
    rd(f, &magic, 4); rd(f, &method, 4); rd(f, &W, 4); rd(f, &D, 4); rd(f, &K, 4);
    rd(f, &ready, 4); rd(f, &confidence, 4); rd(f, &reject, 4);
    if (magic != 0x50524544) { std::fprintf(stderr, "bad magic\n"); return 2; }

    sorter::ModelParams p;
    p.method = method == 1 ? sorter::ClusterMethod::Kmeans : sorter::ClusterMethod::Gmm;
    p.W = W; p.D = D; p.K = K; p.ready = ready != 0;
    p.confidence = confidence; p.reject_radius = reject;
    p.pca_mean = rdf(f, W);
    p.pca_components = rdf(f, static_cast<size_t>(D) * W);
    p.means = rdf(f, static_cast<size_t>(K) * D);
    p.variances = rdf(f, static_cast<size_t>(K) * D);
    p.weights = rdf(f, K);
    p.centers = rdf(f, static_cast<size_t>(K) * D);
    p.comp_uid.resize(K); rd(f, p.comp_uid.data(), 4 * K);

    int32_t N; rd(f, &N, 4);
    sorter::RollingModel model;
    model.set_params(p);
    std::vector<int32_t> uids(N);
    std::vector<float> feat(W);
    for (int i = 0; i < N; ++i) {
        rd(f, feat.data(), 4 * W);
        uids[i] = model.predict(feat.data());
    }
    f.close();

    std::ofstream o(argv[2], std::ios::binary);
    int32_t omagic = 0x55494453;
    o.write(reinterpret_cast<const char*>(&omagic), 4);
    o.write(reinterpret_cast<const char*>(&N), 4);
    o.write(reinterpret_cast<const char*>(uids.data()), 4 * N);
    o.close();
    std::printf("cpp predicted=%d\n", N);
    return 0;
}
