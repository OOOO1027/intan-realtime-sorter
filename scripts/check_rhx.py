"""Zero-dependency TCP probe for Intan RHX (ports 5000 Command, 5001 Waveform, 5002 Spike).

Primary owner: @hllwlc
Usage:
    python scripts/check_rhx.py --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import socket
import time


def probe_command_port(host: str, port: int, timeout: float) -> None:
    """Connect to the RHX command socket and query basic status commands."""
    print(f"[1/3] Probing Command port {host}:{port} ...")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        for cmd in ("get sampleratehertz", "get runmode"):
            sock.sendall((cmd + "\n").encode("utf-8"))
            time.sleep(0.05)
            try:
                reply = sock.recv(4096).decode("utf-8", errors="replace").strip()
            except socket.timeout:
                reply = "<timeout>"
            print(f"  > {cmd!r} -> {reply!r}")


def probe_stream_port(label: str, host: str, port: int, timeout: float) -> None:
    """Check TCP reachability and inspect initial payload bytes on a data port."""
    print(f"Probing {label} port {host}:{port} ...")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(0.5)
        try:
            chunk = sock.recv(1024)
            print(f"  > Connected; received {len(chunk)} bytes (first 16 hex: {chunk[:16].hex()})")
        except socket.timeout:
            print("  > Connected; no bytes received within 0.5s (enable TCP channel output in RHX)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Intan RHX TCP ports")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--command-port", type=int, default=5000)
    parser.add_argument("--waveform-port", type=int, default=5001)
    parser.add_argument("--spike-port", type=int, default=5002)
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args()

    try:
        probe_command_port(args.host, args.command_port, args.timeout)
        print("[2/3] ", end="")
        probe_stream_port("Waveform", args.host, args.waveform_port, args.timeout)
        print("[3/3] ", end="")
        probe_stream_port("Spike", args.host, args.spike_port, args.timeout)
    except OSError as exc:
        print(f"Connection failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
