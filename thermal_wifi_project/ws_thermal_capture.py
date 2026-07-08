#!/usr/bin/env python3
"""Capture wireless thermal camera sequences for fall-detection training."""

import argparse
import json
import struct
import time
from pathlib import Path

from ws_thermal_net import (
    DEFAULT_PORT,
    FRAME_BYTES,
    HEIGHT,
    NPIX,
    WIDTH,
    ThermalFrameReader,
    connect_tcp,
    raw_to_celsius,
    write_pgm,
)


DEFAULT_OUTPUT = "dataset/raw"


def next_sample_dir(root, label):
    label_dir = root / label
    label_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = label_dir / stamp
    if not base.exists():
        return base

    index = 2
    while True:
        candidate = label_dir / f"{stamp}_{index:02d}"
        if not candidate.exists():
            return candidate
        index += 1


def capture_sequence(args):
    root = Path(args.output)
    sample_dir = next_sample_dir(root, args.label)
    sample_dir.mkdir(parents=True)

    if args.delay > 0:
        print(f"prepare label={args.label!r}; capture starts in {args.delay:.1f}s")
        time.sleep(args.delay)

    sock = connect_tcp(args.host, args.port, timeout=args.connect_timeout)
    reader = ThermalFrameReader(sock, mode=args.mode, verbose=args.verbose)
    frames = []
    started_at = time.time()

    try:
        if not args.no_start:
            reader.start_continuous(timeout=3.0)
            print("capture command sent: WREG B1=02")

        for idx in range(args.warmup_frames):
            reader.next_frame(timeout=args.frame_timeout)
            if args.verbose:
                print(f"warmup frame discarded: {idx + 1}/{args.warmup_frames}")

        target_interval = 1.0 / args.fps
        frame_count = int(args.seconds * args.fps)
        next_frame_at = time.time()

        print(f"connected: {args.host}:{args.port}")
        print(
            f"capturing label={args.label!r}, seconds={args.seconds}, "
            f"fps={args.fps}, frames={frame_count}"
        )
        print(f"output: {sample_dir}")

        for idx in range(frame_count):
            now = time.time()
            if now < next_frame_at:
                time.sleep(next_frame_at - now)

            if args.drain:
                reader.drain_available()

            values_raw = reader.next_frame(timeout=args.frame_timeout)
            if len(values_raw) != NPIX:
                raise ValueError(f"bad frame pixels: {len(values_raw)}, expected {NPIX}")
            values_c = raw_to_celsius(values_raw)

            frame_path = sample_dir / f"frame_{idx:06d}.bin"
            with frame_path.open("wb") as f:
                f.write(struct.pack(f"<{NPIX}H", *values_raw))

            if args.preview_every > 0 and idx % args.preview_every == 0:
                write_pgm(sample_dir / f"preview_{idx:06d}.pgm", values_c)

            frame_meta = {
                "index": idx,
                "file": frame_path.name,
                "min_c": min(values_c),
                "max_c": max(values_c),
                "mean_c": sum(values_c) / len(values_c),
                "timestamp": time.time(),
            }
            frames.append(frame_meta)

            if idx == 0 or (idx + 1) % max(1, args.fps) == 0:
                print(
                    f"frame {idx + 1:04d}/{frame_count}: "
                    f"mode={reader.detected_mode} "
                    f"min={frame_meta['min_c']:.2f}C "
                    f"max={frame_meta['max_c']:.2f}C "
                    f"mean={frame_meta['mean_c']:.2f}C"
                )

            next_frame_at += target_interval

        meta = {
            "label": args.label,
            "transport": "tcp",
            "host": args.host,
            "port": args.port,
            "parser_mode_requested": args.mode,
            "parser_mode_detected": reader.detected_mode,
            "sensor": "MI0802-compatible",
            "width": WIDTH,
            "height": HEIGHT,
            "frame_bytes": FRAME_BYTES,
            "fps_requested": args.fps,
            "seconds_requested": args.seconds,
            "started_at": started_at,
            "ended_at": time.time(),
            "frame_count": len(frames),
            "person_id": args.person_id,
            "distance_m": args.distance_m,
            "angle": args.angle,
            "room": args.room,
            "note": args.note,
            "frames": frames,
        }
        with (sample_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"done: {len(frames)} frames saved")
        return sample_dir
    finally:
        if not args.no_stop:
            try:
                reader.stop_capture(timeout=1.0)
                print("capture command sent: WREG B1=00")
            except Exception as exc:
                if args.verbose:
                    print(f"stop capture ignored: {exc}")
        sock.close()


def build_parser():
    parser = argparse.ArgumentParser(description="Capture wireless thermal sequences.")
    parser.add_argument("label", help="sample label, such as empty/stand/walk/sit/lie/fall")
    parser.add_argument("--host", required=True, help="thermal module IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--mode", choices=["auto", "gfra", "raw_u16"], default="auto")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--connect-timeout", type=float, default=5.0)
    parser.add_argument("--frame-timeout", type=float, default=3.0)
    parser.add_argument("--warmup-frames", type=int, default=8, help="discard frames after starting capture")
    parser.add_argument("--preview-every", type=int, default=8)
    parser.add_argument("--drain", action="store_true", help="drop queued TCP data before each sampled frame")
    parser.add_argument("--no-start", action="store_true", help="do not send WREG B1=02 before reading")
    parser.add_argument("--no-stop", action="store_true", help="do not send WREG B1=00 on exit")
    parser.add_argument("--person-id", default="")
    parser.add_argument("--distance-m", type=float, default=0.0)
    parser.add_argument("--angle", default="")
    parser.add_argument("--room", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive")
    capture_sequence(args)


if __name__ == "__main__":
    main()
