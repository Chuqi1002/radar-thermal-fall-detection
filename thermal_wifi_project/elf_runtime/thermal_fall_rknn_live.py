#!/usr/bin/env python3
"""Run live thermal fall classification on ELF2 using RKNNLite."""

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ws_thermal_net import DEFAULT_PORT, HEIGHT, WIDTH, ThermalFrameReader, connect_tcp, raw_to_celsius


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return exps / max(np.sum(exps), 1e-8)


def preprocess_frame(values_raw, normalize):
    frame = np.asarray(raw_to_celsius(values_raw), dtype=np.float32).reshape(HEIGHT, WIDTH)
    if normalize == "fixed":
        frame = np.clip((frame - 25.0) / 10.0, -5.0, 5.0)
    elif normalize == "per_clip":
        mean = float(frame.mean())
        std = max(float(frame.std()), 1e-3)
        frame = (frame - mean) / std
    elif normalize == "none":
        pass
    else:
        raise ValueError(f"unsupported normalize mode: {normalize}")
    return frame


def load_classes(path):
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    classes = info.get("classes")
    if not classes:
        raise ValueError(f"classes not found in {path}")
    return info, classes


def build_input(frames):
    clip = np.stack(list(frames), axis=0)
    clip = clip[None, :, None, :, :]
    return clip.astype(np.float32)


def topk(probs, classes, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [(classes[i], float(probs[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(description="Live RKNN thermal fall detector.")
    parser.add_argument("--host", required=True, help="thermal camera IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", required=True, help="path to .rknn model")
    parser.add_argument("--classes", required=True, help="path to classes.json")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--normalize", choices=["fixed", "per_clip", "none"], default=None)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between inference prints")
    parser.add_argument("--fall-threshold", type=float, default=0.60)
    parser.add_argument("--alarm-threshold", type=float, default=0.60)
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="seconds to keep thermal alarm after detection")
    parser.add_argument(
        "--thermal-pred-threshold",
        type=float,
        default=0.50,
        help="minimum top-class probability when pred is fall/post_fall",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise SystemExit(
            "RKNNLite is not installed on this Python environment. "
            "Install RKNN-Toolkit-Lite2 2.3.2 for ELF2/RK3588 first."
        ) from exc

    class_info, classes = load_classes(args.classes)
    normalize = args.normalize or class_info.get("normalize", "fixed")
    seq_len = args.seq_len or int(class_info.get("seq_len", 32))

    if "fall" not in classes:
        raise SystemExit("classes.json must contain a 'fall' class")
    fall_idx = classes.index("fall")
    post_fall_idx = classes.index("post_fall") if "post_fall" in classes else None

    rknn = RKNNLite()
    ret = rknn.load_rknn(args.model)
    if ret != 0:
        raise SystemExit(f"load_rknn failed: {ret}")
    ret = rknn.init_runtime()
    if ret != 0:
        raise SystemExit(f"init_runtime failed: {ret}")

    sock = connect_tcp(args.host, args.port)
    reader = ThermalFrameReader(sock, mode="auto", verbose=args.verbose)
    frames = deque(maxlen=seq_len)

    try:
        reader.start_continuous(timeout=3.0)
        print("capture command sent: WREG B1=02")

        for idx in range(args.warmup_frames):
            reader.next_frame(timeout=3.0)
            if args.verbose:
                print(f"warmup frame discarded: {idx + 1}/{args.warmup_frames}")

        next_sample_at = time.time()
        last_infer_at = 0.0
        thermal_alarm_until = 0.0
        sample_interval = 1.0 / max(args.fps, 0.1)

        print("live detection started")
        while True:
            now = time.time()
            if now < next_sample_at:
                time.sleep(next_sample_at - now)
            next_sample_at += sample_interval

            values_raw = reader.next_frame(timeout=3.0)
            frames.append(preprocess_frame(values_raw, normalize))
            if len(frames) < seq_len:
                continue

            if time.time() - last_infer_at < args.interval:
                continue
            last_infer_at = time.time()

            model_input = build_input(frames)
            outputs = rknn.inference(inputs=[model_input])
            if not outputs:
                print("inference returned no outputs")
                continue

            probs = softmax(outputs[0])
            pred_idx = int(np.argmax(probs))
            pred_name = classes[pred_idx]
            pred_score = float(probs[pred_idx])
            fall_score = float(probs[fall_idx])
            alarm_score = fall_score
            if post_fall_idx is not None:
                alarm_score += float(probs[post_fall_idx])

            raw_alarm = alarm_score >= args.alarm_threshold
            if pred_name in ("fall", "post_fall") and pred_score >= args.thermal_pred_threshold:
                raw_alarm = True
            if raw_alarm:
                thermal_alarm_until = max(thermal_alarm_until, time.time() + args.hold_seconds)
            held_alarm = time.time() < thermal_alarm_until
            hold_remaining = max(0.0, thermal_alarm_until - time.time())

            fall_state = "FALL" if fall_score >= args.fall_threshold else "normal"
            alarm_state = "ALARM" if held_alarm else "normal"
            top = ", ".join(f"{name}:{prob:.2f}" for name, prob in topk(probs, classes))
            print(
                f"{time.strftime('%H:%M:%S')} "
                f"pred={pred_name} "
                f"fall_score={fall_score:.3f} alarm_score={alarm_score:.3f} "
                f"raw_alarm={int(raw_alarm)} held_alarm={int(held_alarm)} hold={hold_remaining:.1f}s "
                f"fall_state={fall_state} alarm_state={alarm_state} "
                f"top=[{top}]"
            )
    except KeyboardInterrupt:
        print("stopping")
    finally:
        try:
            reader.stop_capture(timeout=1.0)
            print("capture command sent: WREG B1=00")
        except Exception:
            pass
        sock.close()
        rknn.release()


if __name__ == "__main__":
    main()
