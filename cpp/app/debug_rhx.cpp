#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <chrono>
#pragma comment(lib, "ws2_32.lib")

static SOCKET g_sock;
static std::string rx;

static void drain(double ms) {
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
    char buf[65536];
    while (std::chrono::steady_clock::now() < end) {
        int n = recv(g_sock, buf, sizeof(buf), 0);
        if (n > 0) rx.append(buf, n);
        else if (n == 0) break;
    }
}

static void query(const char* q) {
    rx.clear();
    std::string cmd = std::string(q) + ";get runmode;";
    send(g_sock, cmd.c_str(), (int)cmd.size(), 0);
    drain(800);
    std::printf("Q[%s] raw(%zu): ", q, rx.size());
    for (char c : rx) std::printf("%c", (c >= 32 && c < 127) ? c : '.');
    std::printf("\n");
}

int main() {
    WSADATA d; WSAStartup(MAKEWORD(2, 2), &d);
    g_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    DWORD tv = 300; setsockopt(g_sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(5000);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(g_sock, (sockaddr*)&a, sizeof(a)) != 0) { std::printf("connect fail\n"); return 1; }
    std::printf("connected 5000\n");
    drain(300);
    std::printf("greeting(%zu): ", rx.size());
    for (char c : rx) std::printf("%c", (c >= 32 && c < 127) ? c : '.');
    std::printf("\n");
    query("get type");
    query("get sampleratehertz");
    query("get a.numberamplifierchannels");
    query("get b.numberamplifierchannels");
    closesocket(g_sock); WSACleanup();
    return 0;
}
