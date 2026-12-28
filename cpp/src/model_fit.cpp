#include "sorter/model_fit.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

namespace sorter {
namespace {

constexpr float kTwoPi = 6.283185307179586f;
constexpr float kRegCovar = 1e-2f;

// PCA锛氬崗鏂瑰樊鐗瑰緛鍒嗚В鍙栧墠 D 涓绘垚鍒嗭紙涓?sklearn PCA 鏂瑰悜绛変环锛岀鍙蜂换鎰忥級銆?
void pca_fit(const std::vector<float>& feats, int N, int W, int D,
             std::vector<float>& mean, std::vector<float>& comps, std::vector<float>& proj) {
    Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        X(feats.data(), N, W);
    Eigen::VectorXf mu = X.colwise().mean();
    Eigen::MatrixXf centered = X.rowwise() - mu.transpose();
    Eigen::MatrixXf cov = (centered.transpose() * centered) / std::max(1, N - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(cov);
    // 鐗瑰緛鍊煎崌搴忥紝鍙栨渶澶х殑 D 涓搴旂壒寰佸悜閲忋€?
    mean.assign(mu.data(), mu.data() + W);
    comps.assign(static_cast<size_t>(D) * W, 0.0f);
    for (int d = 0; d < D; ++d) {
        int idx = W - 1 - d;  // 绗?d 澶?
        Eigen::VectorXf v = es.eigenvectors().col(idx);
        for (int w = 0; w < W; ++w) comps[static_cast<size_t>(d) * W + w] = v[w];
    }
    Eigen::MatrixXf compMat(D, W);
    for (int d = 0; d < D; ++d)
        for (int w = 0; w < W; ++w) compMat(d, w) = comps[static_cast<size_t>(d) * W + w];
    // 琛屼紭鍏堝瓨鍌ㄦ姇褰?(N*D,)锛屼笌涓嬫父鎸?proj[n*D+d] 璁块棶涓€鑷淬€?
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> projected =
        centered * compMat.transpose();
    proj.assign(projected.data(), projected.data() + projected.size());
}

// KMeans++ 鎾 + Lloyd 杩唬锛岀敤浜?KMeans 娉曞強 GMM 鍒濆鍖栥€?
void kmeans(const std::vector<float>& X, int N, int D, int k,
            std::vector<float>& centers, std::vector<int>& labels, int iters = 20, int seed = 0) {
    std::mt19937 rng(seed);
    centers.assign(static_cast<size_t>(k) * D, 0.0f);
    auto dist2 = [&](int n, const float* c) {
        float s = 0;
        for (int d = 0; d < D; ++d) { float diff = X[static_cast<size_t>(n) * D + d] - c[d]; s += diff * diff; }
        return s;
    };
    // kmeans++ 鎾
    std::uniform_int_distribution<int> uni(0, N - 1);
    int first = uni(rng);
    for (int d = 0; d < D; ++d) centers[d] = X[static_cast<size_t>(first) * D + d];
    std::vector<float> closest(N, 1e30f);
    for (int c = 1; c < k; ++c) {
        float total = 0;
        for (int n = 0; n < N; ++n) {
            closest[n] = std::min(closest[n], dist2(n, centers.data() + static_cast<size_t>(c - 1) * D));
            total += closest[n];
        }
        std::uniform_real_distribution<float> real(0, total > 0 ? total : 1.0f);
        float target = real(rng);
        int pick = N - 1; float acc = 0;
        for (int n = 0; n < N; ++n) { acc += closest[n]; if (acc >= target) { pick = n; break; } }
        for (int d = 0; d < D; ++d)
            centers[static_cast<size_t>(c) * D + d] = X[static_cast<size_t>(pick) * D + d];
    }
    labels.assign(N, 0);
    for (int it = 0; it < iters; ++it) {
        for (int n = 0; n < N; ++n) {
            int best = 0; float bd = 1e30f;
            for (int c = 0; c < k; ++c) {
                float s = dist2(n, centers.data() + static_cast<size_t>(c) * D);
                if (s < bd) { bd = s; best = c; }
            }
            labels[n] = best;
        }
        std::vector<float> sum(static_cast<size_t>(k) * D, 0.0f);
        std::vector<int> cnt(k, 0);
        for (int n = 0; n < N; ++n) {
            int c = labels[n]; cnt[c]++;
            for (int d = 0; d < D; ++d) sum[static_cast<size_t>(c) * D + d] += X[static_cast<size_t>(n) * D + d];
        }
        for (int c = 0; c < k; ++c)
            if (cnt[c] > 0)
                for (int d = 0; d < D; ++d)
                    centers[static_cast<size_t>(c) * D + d] = sum[static_cast<size_t>(c) * D + d] / cnt[c];
    }
}

// GMM EM锛坉iag 鍗忔柟宸級锛岃繑鍥?means/variances/weights/labels 涓庡鏁颁技鐒躲€?
bool gmm_em(const std::vector<float>& X, int N, int D, int k,
            std::vector<float>& means, std::vector<float>& vars, std::vector<float>& weights,
            std::vector<int>& labels, double& ll, int seed = 0) {
    // 澶氭 kmeans 鍒濆鍖栭€夋渶灏忔儻閲忥紝寰楀埌鍒嗙鑹ソ鐨勫垵濮嬩腑蹇冿紙缂撹В EM 灞€閮ㄦ渶浼橈級銆?
    float best_inertia = 1e30f;
    for (int s = 0; s < 5; ++s) {
        std::vector<float> tc; std::vector<int> tl;
        kmeans(X, N, D, k, tc, tl, 30, seed + s);
        float inertia = 0;
        for (int n = 0; n < N; ++n)
            for (int d = 0; d < D; ++d) {
                float diff = X[static_cast<size_t>(n) * D + d] - tc[static_cast<size_t>(tl[n]) * D + d];
                inertia += diff * diff;
            }
        if (inertia < best_inertia) { best_inertia = inertia; means = tc; labels = tl; }
    }
    vars.assign(static_cast<size_t>(k) * D, 1.0f);
    weights.assign(k, 1.0f / k);
    std::vector<float> resp(static_cast<size_t>(N) * k);
    double prev_ll = -1e300;
    ll = -1e300;
    for (int it = 0; it < 100; ++it) {
        double total_ll = 0;
        for (int n = 0; n < N; ++n) {
            float maxlp = -1e30f;
            for (int c = 0; c < k; ++c) {
                float s = 0;
                for (int d = 0; d < D; ++d) {
                    float v = std::max(vars[static_cast<size_t>(c) * D + d], 1e-6f);
                    float diff = X[static_cast<size_t>(n) * D + d] - means[static_cast<size_t>(c) * D + d];
                    s += diff * diff / v + std::log(kTwoPi * v);
                }
                float lp = -0.5f * s + std::log(std::max(weights[c], 1e-12f));
                resp[static_cast<size_t>(n) * k + c] = lp;
                maxlp = std::max(maxlp, lp);
            }
            float sum = 0;
            for (int c = 0; c < k; ++c) {
                float e = std::exp(resp[static_cast<size_t>(n) * k + c] - maxlp);
                resp[static_cast<size_t>(n) * k + c] = e; sum += e;
            }
            for (int c = 0; c < k; ++c) resp[static_cast<size_t>(n) * k + c] /= sum;
            total_ll += maxlp + std::log(sum);
        }
        ll = total_ll;
        // M 姝?
        std::vector<float> nk(k, 0.0f);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < k; ++c) nk[c] += resp[static_cast<size_t>(n) * k + c];
        for (int c = 0; c < k; ++c) {
            float nc = std::max(nk[c], 1e-6f);
            weights[c] = nk[c] / N;
            for (int d = 0; d < D; ++d) {
                float m = 0, v = 0;
                for (int n = 0; n < N; ++n) {
                    float r = resp[static_cast<size_t>(n) * k + c];
                    m += r * X[static_cast<size_t>(n) * D + d];
                }
                m /= nc;
                for (int n = 0; n < N; ++n) {
                    float r = resp[static_cast<size_t>(n) * k + c];
                    float diff = X[static_cast<size_t>(n) * D + d] - m;
                    v += r * diff * diff;
                }
                means[static_cast<size_t>(c) * D + d] = m;
                vars[static_cast<size_t>(c) * D + d] = v / nc + kRegCovar;
            }
        }
        if (std::abs(ll - prev_ll) < 1e-3) break;
        prev_ll = ll;
    }
    labels.assign(N, 0);
    for (int n = 0; n < N; ++n) {
        int best = 0; float bp = -1;
        for (int c = 0; c < k; ++c)
            if (resp[static_cast<size_t>(n) * k + c] > bp) { bp = resp[static_cast<size_t>(n) * k + c]; best = c; }
        labels[n] = best;
    }
    return true;
}

// Bayesian GMM锛坉iag锛夛細浠?EM 鎷熷悎 + Dirichlet 杩囩▼鍏堥獙鍓灊寮卞垎閲忥紙鑷姩纭畾绨囨暟锛夛紝
// 瀵瑰簲 sklearn BayesianGaussianMixture(diag, dirichlet_process, weight_concentration_prior=1e-2)
// 鐨勫姛鑳界瓑浠凤紙predict 鐢?means/variances/weights锛屼笌 GMM 涓€鑷达級銆?
bool bayes_em(const std::vector<float>& X, int N, int D, int k,
              std::vector<float>& means, std::vector<float>& vars, std::vector<float>& weights,
              std::vector<int>& labels, double& ll) {
    if (!gmm_em(X, N, D, k, means, vars, weights, labels, ll, 0)) return false;
    // Dirichlet 杩囩▼鏁堝簲锛氬壀鎺夊嚑涔庢棤鏍锋湰鐨勫垎閲忥紙娴撳害鍏堥獙 1e-2 寰堝皬 -> 寮卞垎閲忚 prune锛夈€?
    std::vector<double> nk(k, 0.0);
    for (int n = 0; n < N; ++n) nk[labels[n]] += 1.0;
    const double alpha0 = 1e-2;
    std::vector<int> keep;
    for (int c = 0; c < k; ++c) if (nk[c] > std::max(1.0, alpha0 * N)) keep.push_back(c);
    if (keep.empty()) keep.push_back(0);
    std::vector<float> nm, nv, nw;
    std::vector<int> remap(k, -1);
    for (size_t i = 0; i < keep.size(); ++i) {
        int c = keep[i];
        remap[c] = static_cast<int>(i);
        nw.push_back(static_cast<float>((nk[c] + alpha0) / (N + keep.size() * alpha0)));
        for (int d = 0; d < D; ++d) {
            nm.push_back(means[static_cast<size_t>(c) * D + d]);
            nv.push_back(vars[static_cast<size_t>(c) * D + d]);
        }
    }
    means = nm; vars = nv; weights = nw;
    for (int n = 0; n < N; ++n) labels[n] = remap[labels[n]] >= 0 ? remap[labels[n]] : 0;
    return true;
}

// 卤max_lag 閲囨牱骞崇Щ涓嬬殑鏈€澶т綑寮︾浉浼煎害锛堝榻?Python _shifted_cosine_similarity锛屾姉宄板€兼姈鍔級銆?
float shifted_cosine(const float* a, const float* b, int W, int max_lag = 1) {
    float best = -1.0f;
    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        int a0 = lag > 0 ? lag : 0;
        int b0 = lag < 0 ? -lag : 0;
        int len = W - std::abs(lag);
        if (len <= 0) continue;
        float dot = 0, na = 0, nb = 0;
        for (int i = 0; i < len; ++i) {
            float av = a[a0 + i], bv = b[b0 + i];
            dot += av * bv; na += av * av; nb += bv * bv;
        }
        float denom = std::sqrt(na) * std::sqrt(nb);
        if (denom <= 1e-9f) continue;
        float sim = dot / denom;
        if (sim > best) best = sim;
    }
    return best;
}

}  // namespace

FitResult fit_model(const std::vector<float>& features, int N, int W,
                    ClusterMethod method, int max_units,
                    const std::vector<UnitCenter>& prev_centers, int32_t next_uid,
                    float confidence) {
    FitResult res;
    res.next_uid = next_uid;
    const int D = std::min(3, std::min(W, N));
    if (N < 16 || D < 1) return res;

    std::vector<float> mean, comps, proj;
    pca_fit(features, N, W, D, mean, comps, proj);
    res.projected = proj;

    const int min_count = std::max(6, static_cast<int>(0.08 * N));
    const int max_k = std::min(max_units, std::max(1, N / 24));

    std::vector<float> means, vars, weights, centers;
    std::vector<int> labels;
    int K = 0;
    double best_bic = 1e300;

    if (method == ClusterMethod::Kmeans) {
        K = max_k;
        kmeans(proj, N, D, K, centers, labels, 30);
        means = centers;
    } else if (method == ClusterMethod::Bayes) {
        double ll;
        bayes_em(proj, N, D, max_units, means, vars, weights, labels, ll);
        K = static_cast<int>(weights.size());
        centers = means;
    } else {
        for (int k = 1; k <= max_k; ++k) {
            std::vector<float> m, v, w; std::vector<int> lb; double ll;
            if (!gmm_em(proj, N, D, k, m, v, w, lb, ll, 0)) continue;
            std::vector<int> cnt(k, 0);
            for (int l : lb) cnt[l]++;
            if (k > 1 && *std::min_element(cnt.begin(), cnt.end()) < min_count) continue;
            int n_params = k * (2 * D + 1) - 1;
            double bic = -2.0 * ll + n_params * std::log(static_cast<double>(N));
            if (bic < best_bic) { best_bic = bic; means = m; vars = v; weights = w; labels = lb; K = k; }
        }
        if (K == 0) {
            K = 1; double ll;
            gmm_em(proj, N, D, 1, means, vars, weights, labels, ll);
        }
        centers = means;
    }

    // 鏈夋晥绨?+ 鎸夋尝褰㈠箙鍊兼帓搴忋€?
    std::vector<int> cnt(K, 0);
    for (int l : labels) cnt[l]++;
    std::vector<int> valid;
    for (int c = 0; c < K; ++c) if (cnt[c] >= min_count) valid.push_back(c);
    if (valid.empty()) return res;

    auto amp = [&](int c) {
        float mn = 0.0f;
        int lim = std::min(60, W);
        for (int n = 0; n < N; ++n)
            if (labels[n] == c)
                for (int w = 0; w < lim; ++w) mn = std::min(mn, features[static_cast<size_t>(n) * W + w]);
        return std::fabs(mn);
    };
    std::sort(valid.begin(), valid.end(), [&](int a, int b) { return amp(a) > amp(b); });

    // 鍙嶆姇褰变腑蹇冨洖鍘熷娉㈠舰绌洪棿锛歳aw = mean + center @ comps銆?
    auto inverse = [&](int c) {
        std::vector<float> raw(W);
        for (int w = 0; w < W; ++w) {
            float s = mean[w];
            for (int d = 0; d < D; ++d)
                s += centers[static_cast<size_t>(c) * D + d] * comps[static_cast<size_t>(d) * W + w];
            raw[w] = s;
        }
        return raw;
    };

    // 姣忕皣妯℃澘鐢ㄣ€屽師濮嬫尝褰㈢┖闂寸皣鍧囧€笺€嶏紙鐩存帴骞冲潎鎴愬憳娉㈠舰锛屼笉渚濊禆 PCA 鍩猴紝璺?refit 绋冲畾锛夈€?
    std::vector<std::vector<float>> nc(K);
    std::vector<float> ncn(K, 0.0f);
    for (int c : valid) {
        nc[c].assign(W, 0.0f);
        int cnt_c = 0;
        for (int n = 0; n < N; ++n) {
            if (labels[n] != c) continue;
            for (int w = 0; w < W; ++w) nc[c][w] += features[static_cast<size_t>(n) * W + w];
            cnt_c++;
        }
        if (cnt_c > 0) for (int w = 0; w < W; ++w) nc[c][w] /= cnt_c;
        float s = 0; for (float v : nc[c]) s += v * v;
        ncn[c] = std::sqrt(s);
    }

    // fit 鍐呭悎骞惰繃鍒嗚瀛愮皣锛堜綅绉讳綑寮︹墺0.95 + 骞呭€兼瘮鈮?.80锛夛細鍚岀粍鍏变韩涓€涓?uid銆?
    std::vector<int> group(K, -1);
    int ng = 0;
    for (int c : valid) {
        if (group[c] >= 0) continue;
        group[c] = ng;
        for (int c2 : valid) {
            if (group[c2] >= 0) continue;
            float hi = std::max(ncn[c], ncn[c2]), lo = std::min(ncn[c], ncn[c2]);
            if (hi <= 1e-9f || lo / hi < 0.80f) continue;
            if (shifted_cosine(nc[c].data(), nc[c2].data(), W) >= 0.90f) group[c2] = ng;
        }
        ng++;
    }

    // 姣忕粍瀵归綈绱Н unit 妯℃澘锛堜綅绉讳綑寮︹墺0.90 + 骞呭€兼瘮鈮?.80锛夛細澶嶇敤鏃?uid 鎴栨柊寤恒€?
    std::vector<int32_t> comp_uid(K, 0);
    std::vector<int32_t> used;
    auto is_used = [&](int32_t u) { return std::find(used.begin(), used.end(), u) != used.end(); };
    std::vector<int32_t> group_uid(ng, -1);
    for (int g = 0; g < ng; ++g) {
        int rep = -1;
        for (int c : valid) if (group[c] == g) { rep = c; break; }
        int32_t best_uid = -1; float best_cos = -1.0f;
        for (const auto& uc : prev_centers) {
            if (is_used(uc.first)) continue;
            // 璺?refit 涓嶇敤骞呭€兼瘮锛圥CA 鍩哄彉鍖栬嚧閲嶅缓骞呭€兼紓绉伙級锛屼粎浣嶇Щ浣欏鸡銆?
            float cos = shifted_cosine(nc[rep].data(), uc.second.data(), W);
            if (cos > best_cos) { best_cos = cos; best_uid = uc.first; }
        }
        if (best_uid >= 0 && best_cos >= 0.85f) {
            group_uid[g] = best_uid; used.push_back(best_uid);
        } else {
            while (is_used(next_uid)) next_uid++;
            group_uid[g] = next_uid; used.push_back(next_uid); next_uid++;
        }
    }
    for (int c : valid) comp_uid[c] = group_uid[group[c]];

    ModelParams& p = res.params;
    p.method = method; p.W = W; p.D = D; p.K = K; p.ready = true;
    p.confidence = confidence;
    p.pca_mean = mean; p.pca_components = comps;
    p.means = means; p.variances = vars; p.weights = weights; p.centers = centers;
    p.comp_uid = comp_uid;
    p.reject_radius = (method == ClusterMethod::Kmeans) ? 1.0f : confidence;
    // 姣忎釜 uid 鍙瓨涓€涓ā鏉匡紙鍚堝苟缁勫彇浠ｈ〃绨囨尝褰級锛屼緵绱Н瀵归綈銆?
    for (int g = 0; g < ng; ++g) {
        int rep = -1;
        for (int c : valid) if (group[c] == g) { rep = c; break; }
        res.unit_centers.emplace_back(group_uid[g], nc[rep]);
    }
    res.next_uid = next_uid;
    res.ok = true;
    return res;
}

}  // namespace sorter

