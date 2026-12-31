#include "rhx_client.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>

#pragma comment(lib, "ws2_32.lib")

namespace app {

namespace {
constexpr uint32_t kWaveMagic = 0x2EF07A08;
constexpr int kFramesPerBlock = 128;
constexpr size_t kRecvRingBytes = 1u << 20;   // 接收环形缓冲 1MiB
constexpr int kRecvChunkBytes = 1 << 19;      // 单次 recv 最多 512KiB
constexpr int kMaxSpiPorts = 8;
const std::vector<std::string> kBandOrder = {"wide", "low", "high", "dc", "stim"};
const std::vector<std::string> kBandItem = {
    "tcpdataoutputenabled", "tcpdataoutputenabledlow", "tcpdataoutputenabledhigh",
    "tcpdataoutputenableddc", "tcpdataoutputenabledstim"};
const std::string kSpikeItem = "tcpdataoutputenabledspike";

struct WsaInit {
    WsaInit() { WSADATA d; WSAStartup(MAKEWORD(2, 2), &d); }
    ~WsaInit() { WSACleanup(); }
};
WsaInit g_wsa;

// 第 4 点：接收环形缓冲。recv 直接写连续空闲区，解析只移动读指针，不再逐块 erase。
class ByteRing {
public:
    explicit ByteRing(size_t cap) : cap_(cap), buf_(cap, 0) {}

    size_t size() const { return size_; }

    // Contiguous free span at the write pointer.
    unsigned char* write_span(size_t& span) {
        if (size_ >= cap_) { span = 0; return nullptr; }
        if (size_ == 0) span = cap_ - tail_;
        else if (tail_ < head_) span = head_ - tail_;
        else span = cap_ - tail_;
        return buf_.data() + tail_;
    }

    void commit(size_t n) {
        tail_ = (tail_ + n) % cap_;
        size_ += n;
    }

    const unsigned char* read_ptr() const { return buf_.data() + head_; }
    size_t read_contiguous() const {
        if (size_ == 0) return 0;
        if (head_ < tail_) return tail_ - head_;
        return cap_ - head_;
    }

    void consume(size_t n) {
        head_ = (head_ + n) % cap_;
        size_ -= n;
    }

    // 把环内 offset 起的 n 字节拷到 dst（处理跨尾部回绕）。
    void copy_out(size_t offset, void* dst, size_t n) const {
        unsigned char* out = static_cast<unsigned char*>(dst);
        size_t pos = (head_ + offset) % cap_;
        size_t first = std::min(n, cap_ - pos);
        std::memcpy(out, buf_.data() + pos, first);
        if (n > first) std::memcpy(out + first, buf_.data(), n - first);
    }

private:
    size_t cap_ = 0;
    size_t head_ = 0, tail_ = 0, size_ = 0;
    std::vector<unsigned char> buf_;
};

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}
std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}
bool parse_bool(const std::string& s) { return lower(trim(s)).rfind("true", 0) == 0; }

// 解析 "Return: <name> <value>" 标记（标记间无换行，值取到下一个 Return: 前）。
std::vector<std::pair<std::string, std::string>> parse_returns(const std::string& buf) {
    std::vector<std::pair<std::string, std::string>> out;
    const std::string marker = "Return:";
    size_t pos = 0;
    std::vector<size_t> starts;
    while ((pos = buf.find(marker, pos)) != std::string::npos) { starts.push_back(pos); pos += marker.size(); }
    for (size_t i = 0; i < starts.size(); ++i) {
        size_t vstart = starts[i] + marker.size();
        size_t vend = (i + 1 < starts.size()) ? starts[i + 1] : buf.size();
        std::string seg = buf.substr(vstart, vend - vstart);
        size_t p = seg.find_first_not_of(" \t\r\n");
        if (p == std::string::npos) continue;
        size_t q = seg.find_first_of(" \t\r\n", p);
        std::string name = seg.substr(p, q == std::string::npos ? std::string::npos : q - p);
        std::string value = (q == std::string::npos) ? "" : trim(seg.substr(q));
        out.emplace_back(name, value);
    }
    return out;
}

bool marker_matches(const std::string& marker, const std::string& expected) {
    std::string m = lower(marker);
    return m == expected || (m.size() > expected.size() &&
                             m.compare(m.size() - expected.size() - 1, expected.size() + 1, "." + expected) == 0);
}
}  // namespace

RhxClient::RhxClient(const RhxConfig& cfg) : cfg_(cfg) {}
RhxClient::~RhxClient() { disconnect(); }

void RhxClient::close_socket(uintptr_t& sock) {
    if (sock != ~uintptr_t(0)) { closesocket(static_cast<SOCKET>(sock)); sock = ~uintptr_t(0); }
}

bool RhxClient::connect_socket(int port, uintptr_t& sock) {
    for (int attempt = 0; attempt < 6; ++attempt) {
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) return false;
        int rcvbuf = cfg_.recv_buffer_bytes;
        setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&rcvbuf), sizeof(rcvbuf));
        DWORD tv = 1000;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<u_short>(port));
        inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
        if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            int nodelay = 1;
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            sock = static_cast<uintptr_t>(s);
            return true;
        }
        closesocket(s);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
}

bool RhxClient::send_commands(const std::vector<std::string>& cmds) {
    if (cmds.empty() || cmd_sock_ == ~uintptr_t(0)) return false;
    for (size_t start = 0; start < cmds.size(); start += 16) {
        std::string payload;
        for (size_t i = start; i < std::min(cmds.size(), start + 16); ++i) payload += cmds[i] + ";";
        size_t sent = 0;
        while (sent < payload.size()) {
            int n = send(static_cast<SOCKET>(cmd_sock_), payload.data() + sent,
                         static_cast<int>(payload.size() - sent), 0);
            if (n <= 0) return false;
            sent += n;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return true;
}

std::vector<std::pair<std::string, std::string>> RhxClient::read_returns(int count, double timeout_s) {
    std::string rx;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    char buf[65536];
    for (;;) {
        auto matches = parse_returns(rx);
        if (static_cast<int>(matches.size()) >= count) return matches;
        if (std::chrono::steady_clock::now() >= deadline) return matches;
        int n = recv(static_cast<SOCKET>(cmd_sock_), buf, sizeof(buf), 0);
        if (n > 0) rx.append(buf, n);
        else if (n == 0) return matches;
    }
}

std::vector<std::string> RhxClient::query_batch(const std::vector<std::string>& params) {
    std::vector<std::string> values;
    if (params.empty()) return values;
    for (size_t start = 0; start < params.size(); start += 256) {
        std::vector<std::string> sub(params.begin() + start,
                                     params.begin() + std::min(params.size(), start + 256));
        std::vector<std::string> expected;
        std::vector<std::string> cmds;
        for (const auto& p : sub) {
            auto dot = p.rfind('.');
            expected.push_back(lower(dot == std::string::npos ? p : p.substr(dot + 1)));
            cmds.push_back("get " + p);
        }
        cmds.push_back("get runmode");
        send_commands(cmds);
        double timeout = std::max(3.0, static_cast<double>(sub.size()) * 0.01);
        auto matches = read_returns(static_cast<int>(sub.size()) + 1, timeout);
        size_t cursor = 0;
        for (const auto& name : expected) {
            while (cursor < matches.size() && !marker_matches(matches[cursor].first, name)) cursor++;
            if (cursor >= matches.size()) { values.push_back(""); continue; }
            values.push_back(matches[cursor].second);
            cursor++;
        }
    }
    return values;
}

std::string RhxClient::query_one(const std::string& param) {
    auto v = query_batch({param});
    return v.empty() ? "" : v[0];
}

void RhxClient::discover_channels() {
    std::vector<int> counts;
    for (int p = 0; p < kMaxSpiPorts; ++p) {
        std::string letter(1, static_cast<char>('a' + p));
        std::string reply = query_one(letter + ".numberamplifierchannels");
        if (reply.empty()) break;  // 端口不存在（Unrecognized）才停；0 通道仍继续探下一端口
        int count = std::atoi(reply.c_str());
        counts.push_back(count);
    }
    names_.clear();
    for (size_t port = 0; port < counts.size(); ++port) {
        int n = std::min(counts[port], kFramesPerBlock);
        for (int i = 0; i < n; ++i) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%c-%03d", static_cast<char>('A' + port), i);
            names_.emplace_back(buf);
        }
    }
    num_channels_ = static_cast<int>(names_.size());
    band_flags_.assign(num_channels_, std::vector<bool>(kBandItem.size() + 1, false));
}

void RhxClient::discover_enabled() {
    std::vector<std::string> params;
    for (const auto& name : names_) params.push_back(name + ".enabled");
    auto replies = query_batch(params);
    enabled_.assign(num_channels_, true);
    for (size_t i = 0; i < replies.size() && i < enabled_.size(); ++i)
        enabled_[i] = replies[i].empty() ? true : parse_bool(replies[i]);
}

void RhxClient::refresh_enabled() {
    if (connected_) discover_enabled();
}

bool RhxClient::connect(RhxMetadata& meta, std::string& err) {
    if (!connect_socket(cfg_.command_port, cmd_sock_)) { err = "无法连接 RHX 命令端口 5000"; return false; }
    send_commands({"set TCPCommandSocket.StatusOnClientDisconnect Pending",
                   "set TCPWaveformDataSocket.StatusOnClientDisconnect Pending",
                   "set TCPSpikeDataSocket.StatusOnClientDisconnect Pending"});
    controller_ = trim(query_one("type"));
    std::string sr = query_one("sampleratehertz");
    sample_rate_ = std::atof(sr.c_str());
    if (sample_rate_ <= 0) { err = "无法读取采样率"; close_socket(cmd_sock_); return false; }
    discover_channels();
    if (num_channels_ == 0) { err = "RHX 通道数为 0"; close_socket(cmd_sock_); return false; }
    discover_enabled();
    connected_ = true;
    meta.sample_rate_hz = sample_rate_;
    meta.num_channels = num_channels_;
    meta.native_names = names_;
    meta.controller_type = controller_;
    return true;
}

void RhxClient::discover_band_flags() {
    bool stim = controller_ == "ControllerStimRecord";
    for (size_t b = 0; b < kBandItem.size(); ++b) {
        if (!stim && (kBandOrder[b] == "dc" || kBandOrder[b] == "stim")) continue;
        std::vector<std::string> params;
        for (const auto& name : names_) params.push_back(name + "." + kBandItem[b]);
        auto replies = query_batch(params);
        for (size_t i = 0; i < replies.size() && i < band_flags_.size(); ++i)
            band_flags_[i][b] = parse_bool(replies[i]);
    }
    // spike 开关
    std::vector<std::string> params;
    for (const auto& name : names_) params.push_back(name + "." + kSpikeItem);
    auto replies = query_batch(params);
    for (size_t i = 0; i < replies.size() && i < band_flags_.size(); ++i)
        band_flags_[i][kBandItem.size()] = parse_bool(replies[i]);
}

void RhxClient::rebuild_layout() {
    // slots: 每通道按频段顺序展开
    std::vector<std::pair<int, int>> slots;  // (channel, band_index)
    for (int ch = 0; ch < num_channels_; ++ch)
        for (size_t b = 0; b < kBandOrder.size(); ++b)
            if (band_flags_[ch][b]) slots.emplace_back(ch, static_cast<int>(b));
    words_per_frame_ = static_cast<int>(slots.size());
    std::vector<int> high_pos(num_channels_, -1);
    for (size_t pos = 0; pos < slots.size(); ++pos)
        if (slots[pos].second == 2) high_pos[slots[pos].first] = static_cast<int>(pos);  // high=2
    high_slots_.clear();
    std::vector<int> kept;
    for (int ch : active_)
        if (high_pos[ch] >= 0) { high_slots_.push_back(high_pos[ch]); kept.push_back(ch); }
    active_ = kept;
}

void RhxClient::ensure_data_ports() {
    for (const auto& sock : {"TCPWaveformDataSocket", "TCPSpikeDataSocket"}) {
        std::string status = lower(trim(query_one(std::string(sock) + ".status")));
        if (status == "disconnected") send_commands({std::string(sock) + ".status pending"});
    }
}

bool RhxClient::start_acquisition(const std::vector<int>& active, std::string& err) {
    if (!connected_) { err = "未连接"; return false; }
    active_ = active;
    discover_band_flags();
    std::vector<std::string> cmds;
    std::vector<std::pair<int, bool>> high_plan;
    for (int ch = 0; ch < num_channels_; ++ch) {
        bool want = std::find(active.begin(), active.end(), ch) != active.end();
        if (band_flags_[ch][2] != want) {
            cmds.push_back("set " + names_[ch] + ".tcpdataoutputenabledhigh " + (want ? "true" : "false"));
            high_plan.emplace_back(ch, want);
        }
        if (!band_flags_[ch][kBandItem.size()])
            cmds.push_back("set " + names_[ch] + ".tcpdataoutputenabledspike true");
    }
    send_commands(cmds);
    query_one("runmode");
    for (auto& pr : high_plan) band_flags_[pr.first][2] = pr.second;
    for (int ch = 0; ch < num_channels_; ++ch) band_flags_[ch][kBandItem.size()] = true;
    rebuild_layout();
    ensure_data_ports();
    if (!connect_socket(cfg_.waveform_port, wave_sock_)) { err = "无法连接波形端口 5001"; return false; }
    {
        std::lock_guard<std::mutex> lk(buf_mtx_);
        wave_buf_.clear();
    }
    stop_ = false;
    running_ = true;
    recv_thread_ = std::thread([this] { recv_loop(); });
    return true;
}

void RhxClient::recv_loop() {
    const int block_bytes = 4 + kFramesPerBlock * (4 + 2 * words_per_frame_);
    const size_t ring_capacity = std::max<size_t>(
        kRecvRingBytes, static_cast<size_t>(block_bytes) + 1);
    ByteRing ring(ring_capacity);
    std::vector<unsigned char> wrapped;
    auto find_magic = [&](size_t start) -> size_t {
        for (size_t i = start; i + 4 <= ring.size(); ++i) {
            uint32_t m = 0;
            ring.copy_out(i, &m, 4);
            if (m == kWaveMagic) return i;
        }
        return static_cast<size_t>(-1);
    };
    auto discard = [&](size_t bytes) {
        ring.consume(bytes);
        buffer_dropped_bytes_.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
        buffer_dropped_events_.fetch_add(1, std::memory_order_relaxed);
    };
    while (!stop_) {
        size_t free_span = 0;
        unsigned char* dst = ring.write_span(free_span);
        if (!dst || free_span == 0) {
            // 极端情况下（环里还有未解析完的块），避免空转；正常情况下解析后总有空闲。
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        const int want = static_cast<int>(std::min<size_t>(
            free_span, static_cast<size_t>(kRecvChunkBytes)));
        int n = recv(static_cast<SOCKET>(wave_sock_), reinterpret_cast<char*>(dst), want, 0);
        if (n <= 0) { if (n == 0) break; continue; }
        ring.commit(static_cast<size_t>(n));
        while (ring.size() >= static_cast<size_t>(block_bytes)) {
            uint32_t magic;
            ring.copy_out(0, &magic, 4);
            if (magic != kWaveMagic) {
                size_t idx = find_magic(1);
                size_t drop = (idx == static_cast<size_t>(-1)) ? ring.size() - 3 : idx;
                discard(drop);
                continue;
            }
            const unsigned char* raw;
            if (ring.read_contiguous() >= static_cast<size_t>(block_bytes)) {
                raw = ring.read_ptr();
            } else {
                if (wrapped.size() < static_cast<size_t>(block_bytes))
                    wrapped.resize(static_cast<size_t>(block_bytes));
                ring.copy_out(0, wrapped.data(), static_cast<size_t>(block_bytes));
                raw = wrapped.data();
            }
            // 时间戳合理性校验（对齐 Python _timestamps_plausible）：≥95% 相邻帧 +1，
            // 否则是假魔数/错布局（时间戳落在采样字上），丢弃重同步，避免解析错位垃圾。
            {
                const unsigned char* pp = raw + 4;
                const int fb = 4 + 2 * words_per_frame_;
                int ok = 0; uint32_t prev_ts = 0;
                for (int f = 0; f < kFramesPerBlock; ++f) {
                    uint32_t ts; std::memcpy(&ts, pp + static_cast<size_t>(f) * fb, 4);
                    if (f > 0 && static_cast<uint32_t>(ts - prev_ts) == 1) ok++;
                    prev_ts = ts;
                }
                if (ok < 0.95 * (kFramesPerBlock - 1)) {
                    size_t idx = find_magic(1);
                    size_t drop = (idx == static_cast<size_t>(-1)) ? ring.size() - 3 : idx;
                    discard(drop);
                    continue;
                }
            }
            // 解析帧：timestamp_start = 第一帧 timestamp；提取 HIGH 槽位。
            const unsigned char* p = raw + 4;
            uint32_t ts0;
            std::memcpy(&ts0, p, 4);
            sorter::WaveformBlock blk;
            blk.timestamp_start = ts0;
            blk.sample_rate_hz = sample_rate_;
            blk.num_channels = static_cast<int>(active_.size());
            blk.block_len = kFramesPerBlock;
            blk.channel_indices = active_;
            blk.samples_uv.resize(static_cast<size_t>(active_.size()) * kFramesPerBlock);
            const int frame_bytes = 4 + 2 * words_per_frame_;
            // 通道外层、时间内层：输出按 (C,T) 行优先连续写，避免原实现的跨步写。
            const float adc_zero = static_cast<float>(cfg_.adc_zero_offset);
            for (size_t c = 0; c < active_.size(); ++c) {
                float* dst = blk.samples_uv.data() + c * static_cast<size_t>(kFramesPerBlock);
                const unsigned char* src = p + 4 + 2 * high_slots_[c];  // 跳过第一帧 timestamp
                for (int f = 0; f < kFramesPerBlock; ++f) {
                    uint16_t counts;
                    std::memcpy(&counts, src + static_cast<size_t>(f) * frame_bytes, 2);
                    dst[f] = (static_cast<float>(counts) - adc_zero) * cfg_.adc_to_uv_scale;
                }
            }
            {
                std::lock_guard<std::mutex> lk(buf_mtx_);
                wave_buf_.push_back(std::move(blk));
                if (static_cast<int>(wave_buf_.size()) > kMaxBlocks) { wave_buf_.pop_front(); dropped_++; }
            }
            ring.consume(static_cast<size_t>(block_bytes));
        }
    }
    running_ = false;
}

std::vector<sorter::WaveformBlock> RhxClient::poll_waveform_blocks(int max_blocks) {
    std::lock_guard<std::mutex> lk(buf_mtx_);
    std::vector<sorter::WaveformBlock> out;
    int n = std::min(max_blocks, static_cast<int>(wave_buf_.size()));
    for (int i = 0; i < n; ++i) { out.push_back(std::move(wave_buf_.front())); wave_buf_.pop_front(); }
    return out;
}

void RhxClient::stop_acquisition() {
    stop_ = true;
    close_socket(wave_sock_);  // 先关口让阻塞 recv 立即返回，避免等 1s 超时
    if (recv_thread_.joinable()) recv_thread_.join();
    running_ = false;
}

void RhxClient::disconnect() {
    stop_acquisition();
    close_socket(cmd_sock_);
    connected_ = false;
}

bool RhxClient::start(std::string& err) {
    RhxMetadata meta;
    if (!connect(meta, err)) return false;
    std::vector<int> active(meta.num_channels);
    for (int i = 0; i < meta.num_channels; ++i) active[i] = i;
    if (!start_acquisition(active, err)) { disconnect(); return false; }
    return true;
}

void RhxClient::stop() { disconnect(); }

}  // namespace app
