#!/usr/bin/env python3
"""Find a wireless thermal camera by scanning TCP port 3333 on a LAN."""

import argparse
import ipaddress
import socket
import time

from ws_thermal_net import DEFAULT_PORT


def guess_local_network():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        local_ip = sock.getsockname()[0]
    finally:
        sock.close()
    return ipaddress.ip_network(f"{local_ip}/24", strict=False)


def can_connect(host, port, timeout):
    try:
        with socket.create_connection((str(host), port), timeout=timeout):
            return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Scan for the thermal camera TCP server.")
    parser.add_argument(
        "--network",
        default="",
        help="CIDR network to scan, for example 192.168.191.0/24. Default: local /24",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=0.15)
    args = parser.parse_args()

    network = ipaddress.ip_network(args.network, strict=False) if args.network else guess_local_network()
    print(f"scanning {network} port {args.port}")

    found = []
    started = time.time()
    for host in network.hosts():
        if can_connect(host, args.port, args.timeout):
            found.append(str(host))
            print(f"open: {host}:{args.port}")

    print("")
    print(f"done in {time.time() - started:.1f}s")
    if found:
        print("candidates:")
        for host in found:
            print(f"  {host}")
    else:
        print("no open thermal TCP port found")


if __name__ == "__main__":
    main()

