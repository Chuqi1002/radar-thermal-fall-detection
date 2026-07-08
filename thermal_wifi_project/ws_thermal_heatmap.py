#!/usr/bin/env python3
"""Export a captured thermal frame as a color heatmap and CSV matrix."""

import argparse
import csv
import json
import struct
from pathlib import Path

from ws_thermal_net import FRAME_BYTES, HEIGHT, WIDTH, raw_to_celsius


def load_frame(path):
    data = Path(path).read_bytes()
    if len(data) != FRAME_BYTES:
        raise ValueError(f"bad frame size: {len(data)} bytes, expected {FRAME_BYTES}")
    raw = [x[0] for x in struct.iter_unpack("<H", data)]
    return raw, raw_to_celsius(raw)


def frame_from_sample(sample_dir, index):
    sample = Path(sample_dir)
    meta_path = sample / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames = meta.get("frames") or []
        if 0 <= index < len(frames) and frames[index].get("file"):
            return sample / frames[index]["file"]
    return sample / f"frame_{index:06d}.bin"


def rows(values):
    for y in range(HEIGHT):
        start = y * WIDTH
        yield values[start:start + WIDTH]


def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * pct / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def lerp(a, b, t):
    return int(round(a + (b - a) * t))


def color_for_unit(t):
    stops = [
        (0.00, (0, 0, 0)),
        (0.15, (0, 0, 128)),
        (0.35, (0, 180, 255)),
        (0.55, (0, 210, 80)),
        (0.75, (255, 230, 0)),
        (0.92, (255, 40, 0)),
        (1.00, (255, 255, 255)),
    ]
    t = max(0.0, min(1.0, t))
    for idx in range(len(stops) - 1):
        left_t, left_rgb = stops[idx]
        right_t, right_rgb = stops[idx + 1]
        if left_t <= t <= right_t:
            local = (t - left_t) / max(right_t - left_t, 1e-9)
            return tuple(lerp(left_rgb[i], right_rgb[i], local) for i in range(3))
    return stops[-1][1]


def write_ppm(path, celsius, scale, lo, hi):
    span = max(hi - lo, 0.1)
    pixel_rows = []
    for row in rows(celsius):
        line = bytearray()
        for value in row:
            rgb = color_for_unit((value - lo) / span)
            for _ in range(scale):
                line.extend(rgb)
        for _ in range(scale):
            pixel_rows.append(bytes(line))

    with Path(path).open("wb") as f:
        f.write(f"P6\n{WIDTH * scale} {HEIGHT * scale}\n255\n".encode("ascii"))
        for line in pixel_rows:
            f.write(line)


def write_csv(path, raw, celsius):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "raw_u16", "celsius"])
        for y in range(HEIGHT):
            for x in range(WIDTH):
                idx = y * WIDTH + x
                writer.writerow([y, x, raw[idx], f"{celsius[idx]:.4f}"])


def write_matrix(path, celsius, decimals):
    fmt = f"{{:.{decimals}f}}"
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows(celsius):
            f.write(" ".join(fmt.format(v) for v in row))
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Create a heatmap from one captured frame.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frame", help="path to frame_000000.bin")
    source.add_argument("--sample", help="path to a sample directory containing meta.json")
    parser.add_argument("--index", type=int, default=0, help="frame index when using --sample")
    parser.add_argument("--out", default="", help="output PPM path")
    parser.add_argument("--csv", default="", help="optional long-form CSV output path")
    parser.add_argument("--matrix", default="", help="optional 62x80 text matrix output path")
    parser.add_argument("--scale", type=int, default=8, help="pixel upscale factor for PPM")
    parser.add_argument("--min-c", type=float, default=None, help="fixed color scale minimum")
    parser.add_argument("--max-c", type=float, default=None, help="fixed color scale maximum")
    parser.add_argument("--robust", action="store_true", help="use p2/p98 instead of min/max color scale")
    parser.add_argument("--decimals", type=int, default=2)
    args = parser.parse_args()

    if args.scale <= 0:
        raise SystemExit("--scale must be positive")

    frame_path = Path(args.frame) if args.frame else frame_from_sample(args.sample, args.index)
    raw, celsius = load_frame(frame_path)

    lo = args.min_c if args.min_c is not None else min(celsius)
    hi = args.max_c if args.max_c is not None else max(celsius)
    if args.robust and args.min_c is None and args.max_c is None:
        lo = percentile(celsius, 2)
        hi = percentile(celsius, 98)

    out = args.out
    if not out:
        out = str(frame_path.with_suffix(".ppm"))
    write_ppm(out, celsius, args.scale, lo, hi)

    if args.csv:
        write_csv(args.csv, raw, celsius)
    if args.matrix:
        write_matrix(args.matrix, celsius, args.decimals)

    print(f"frame: {frame_path}")
    print(f"shape: {HEIGHT}x{WIDTH}")
    print(f"min_c: {min(celsius):.2f}")
    print(f"max_c: {max(celsius):.2f}")
    print(f"mean_c: {sum(celsius) / len(celsius):.2f}")
    print(f"color_scale_c: {lo:.2f}..{hi:.2f}")
    print(f"wrote_heatmap: {out}")
    if args.csv:
        print(f"wrote_csv: {args.csv}")
    if args.matrix:
        print(f"wrote_matrix: {args.matrix}")


if __name__ == "__main__":
    main()

