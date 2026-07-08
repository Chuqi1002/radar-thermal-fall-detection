#!/usr/bin/env python3
"""Probe the wireless thermal camera TCP stream."""

import argparse
import time

from ws_thermal_net import DEFAULT_PORT, FRAME_BYTES, ThermalFrameReader, connect_tcp, raw_to_celsius


def printable_preview(data):
    out = []
    for byte in data:
        if 32 <= byte <= 126:
            out.append(chr(byte))
        else:
            out.append(".")
    return "".join(out)


def main():
    parser = argparse.ArgumentParser(description="Probe Waveshare ESP32 thermal TCP stream.")
    parser.add_argument("--host", required=True, help="thermal module IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--mode", choices=["auto", "gfra", "raw_u16"], default="auto")
    parser.add_argument("--warmup-frames", type=int, default=8, help="discard frames after starting capture")
    parser.add_argument("--no-start", action="store_true", help="do not send WREG B1=02 before reading")
    parser.add_argument("--no-stop", action="store_true", help="do not send WREG B1=00 on exit")
    parser.add_argument("--save-raw", default="", help="optional path for captured raw TCP bytes")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    sock = connect_tcp(args.host, args.port)
    print(f"connected: {args.host}:{args.port}")

    reader = ThermalFrameReader(
        sock,
        mode=args.mode,
        verbose=args.verbose,
        raw_output_path=args.save_raw,
    )
    frames = 0
    temps = []
    started = time.time()

    try:
        if not args.no_start:
            reader.start_continuous(timeout=3.0)
            print("capture command sent: WREG B1=02")

        for idx in range(args.warmup_frames):
            reader.next_frame(timeout=3.0)
            if args.verbose:
                print(f"warmup frame discarded: {idx + 1}/{args.warmup_frames}")

        while time.time() - started < args.seconds:
            try:
                values = reader.next_frame(timeout=2.0)
            except TimeoutError as exc:
                print(f"timeout: {exc}")
                continue

            celsius = raw_to_celsius(values)
            frames += 1
            temps.append((min(celsius), max(celsius), sum(celsius) / len(celsius)))
            last = temps[-1]
            print(
                f"frame={frames:04d} mode={reader.detected_mode} "
                f"min={last[0]:.2f}C max={last[1]:.2f}C mean={last[2]:.2f}C"
            )

    finally:
        if not args.no_stop:
            try:
                reader.stop_capture(timeout=1.0)
                print("capture command sent: WREG B1=00")
            except Exception as exc:
                if args.verbose:
                    print(f"stop capture ignored: {exc}")
        sock.close()

    elapsed = max(time.time() - started, 0.001)
    print("")
    print(f"frames: {frames}")
    print(f"elapsed_s: {elapsed:.2f}")
    print(f"estimated_fps: {frames / elapsed:.2f}")
    print(f"frame_bytes: {FRAME_BYTES}")
    print(f"bytes_received: {reader.bytes_received}")
    if args.save_raw:
        print(f"saved_raw: {args.save_raw}")

    if temps:
        print(f"overall_min_c: {min(x[0] for x in temps):.2f}")
        print(f"overall_max_c: {max(x[1] for x in temps):.2f}")

    if reader.first_bytes:
        chunk = bytes(reader.first_bytes[:64])
        print(f"first_bytes_hex: {chunk.hex(' ')}")
        print(f"first_bytes_ascii: {printable_preview(chunk)}")


if __name__ == "__main__":
    main()
