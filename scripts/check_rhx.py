"""零第三方依赖的 Intan RHX TCP 端口探针（5000 控制 / 5001 波形 / 5002 Spike）。

主要负责人：@hllwlc
用法：
    python scripts/check_rhx.py --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import socket
import time


def probe_command_port(host: str, port: int, timeout: float) -> None:
    """连接 RHX 命令端口并查询基础状态指令。"""
    print(f"[1/3] 正在探测命令端口 {host}:{port} ...")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        for cmd in ("get sampleratehertz", "get runmode"):
            sock.sendall((cmd + "\n").encode("utf-8"))
            time.sleep(0.05)
            try:
                reply = sock.recv(4096).decode("utf-8", errors="replace").strip()
            except socket.timeout:
                reply = "<超时无响应>"
            print(f"  > 发送 {cmd!r} -> 返回 {reply!r}")


def probe_stream_port(label: str, host: str, port: int, timeout: float) -> None:
    """检查数据端口连通性并打印收到的前几个字节十六进制头。"""
    print(f"正在探测{label}端口 {host}:{port} ...")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(0.5)
        try:
            chunk = sock.recv(1024)
            print(f"  > 已连接；收到 {len(chunk)} 字节（前 16 字节 hex: {chunk[:16].hex()}）")
        except socket.timeout:
            print("  > 已连接；0.5 秒内未收到数据（请检查 RHX 中是否已勾选通道 TCP 输出）")


def main() -> int:
    parser = argparse.ArgumentParser(description="探测 Intan RHX TCP 服务端口连通性")
    parser.add_argument("--host", default="127.0.0.1", help="Intan RHX 所在主机 IP")
    parser.add_argument("--command-port", type=int, default=5000, help="命令端口（默认 5000）")
    parser.add_argument("--waveform-port", type=int, default=5001, help="波形端口（默认 5001）")
    parser.add_argument("--spike-port", type=int, default=5002, help="Spike 端口（默认 5002）")
    parser.add_argument("--timeout", type=float, default=2.0, help="连接超时时间（秒）")
    args = parser.parse_args()

    try:
        probe_command_port(args.host, args.command_port, args.timeout)
        print("[2/3] ", end="")
        probe_stream_port("波形", args.host, args.waveform_port, args.timeout)
        print("[3/3] ", end="")
        probe_stream_port("Spike", args.host, args.spike_port, args.timeout)
    except OSError as exc:
        print(f"连接失败：{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
