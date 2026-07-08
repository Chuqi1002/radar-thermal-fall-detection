#!/usr/bin/env python3
"""Run live thermal inference and fuse it with MR60FDA2 MQTT radar state."""

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from threading import Lock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ws_thermal_net import DEFAULT_PORT, HEIGHT, WIDTH, ThermalFrameReader, connect_tcp, raw_to_celsius


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return exps / max(float(np.sum(exps)), 1e-8)


def preprocess_frame(values_raw, normalize):
    frame = np.asarray(raw_to_celsius(values_raw), dtype=np.float32).reshape(HEIGHT, WIDTH)
    if normalize == "fixed":
        return np.clip((frame - 25.0) / 10.0, -5.0, 5.0)
    if normalize == "per_clip":
        mean = float(frame.mean())
        std = max(float(frame.std()), 1e-3)
        return (frame - mean) / std
    if normalize == "none":
        return frame
    raise ValueError(f"unsupported normalize mode: {normalize}")


def build_input(frames):
    clip = np.stack(list(frames), axis=0)
    return clip[None, :, None, :, :].astype(np.float32)


def load_classes(path):
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    classes = info.get("classes")
    if not classes:
        raise ValueError(f"classes not found in {path}")
    return info, classes


def parse_bool(payload):
    value = payload.decode("utf-8", errors="ignore").strip().lower()
    return value in ("1", "on", "true", "yes")


def topk(probs, classes, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [{"class": classes[i], "prob": round(float(probs[i]), 4)} for i in order]


class RadarState:
    def __init__(self):
        self.lock = Lock()
        self.person = None
        self.fall = None
        self.person_updated_at = 0.0
        self.fall_updated_at = 0.0

    def update(self, topic, payload):
        now = time.time()
        value = parse_bool(payload)
        with self.lock:
            if topic.endswith("/person"):
                self.person = value
                self.person_updated_at = now
            elif topic.endswith("/fall"):
                self.fall = value
                self.fall_updated_at = now

    def snapshot(self):
        with self.lock:
            return {
                "person": self.person,
                "fall": self.fall,
                "person_updated_at": self.person_updated_at,
                "fall_updated_at": self.fall_updated_at,
            }


def build_fused_state(radar, thermal, radar_stale_seconds):
    now = time.time()
    radar_person_known = radar["person"] is not None and now - radar["person_updated_at"] <= radar_stale_seconds
    radar_fall_known = radar["fall"] is not None and now - radar["fall_updated_at"] <= radar_stale_seconds

    person_present = bool(radar["person"]) if radar_person_known else False
    radar_fall = bool(radar["fall"]) if radar_fall_known else False
    thermal_alarm = bool(thermal["held_alarm"])

    if radar_fall and thermal_alarm:
        fall_status = "fall"
        fall_status_text = "跌倒"
    elif radar_fall or thermal_alarm:
        fall_status = "suspected_fall"
        fall_status_text = "疑似跌倒"
    else:
        fall_status = "normal"
        fall_status_text = "正常"

    return {
        "ts": int(now),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "person_present": person_present,
        "person_text": "有人" if person_present else "无人",
        "fall_status": fall_status,
        "fall_status_text": fall_status_text,
        "radar": {
            "person": radar["person"],
            "person_known": radar_person_known,
            "fall": radar["fall"],
            "fall_known": radar_fall_known,
        },
        "thermal": thermal,
    }


def publish_state(client, base_topic, state):
    payload = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    person_payload = "ON" if state["person_present"] else "OFF"
    client.publish(f"{base_topic}/person", person_payload, retain=True)
    client.publish(f"{base_topic}/fall_status", state["fall_status"], retain=True)
    client.publish(f"{base_topic}/summary", payload, retain=True)
    client.publish("wechat/fall_detection/state", payload, retain=True)


def main():
    parser = argparse.ArgumentParser(description="Thermal + radar fusion live detector.")
    parser.add_argument("--host", required=True, help="thermal camera IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", required=True, help="path to .rknn model")
    parser.add_argument("--classes", required=True, help="path to classes.json")
    parser.add_argument("--mqtt-host", default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--radar-person-topic", default="radar/state/person")
    parser.add_argument("--radar-fall-topic", default="radar/state/fall")
    parser.add_argument("--fusion-topic", default="fusion/state")
    parser.add_argument("--radar-stale-seconds", type=float, default=10.0)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--normalize", choices=["fixed", "per_clip", "none"], default=None)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--fall-threshold", type=float, default=0.60)
    parser.add_argument("--alarm-threshold", type=float, default=0.60)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--thermal-pred-threshold", type=float, default=0.50)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        from paho.mqtt import client as mqtt
    except ImportError as exc:
        raise SystemExit("Install MQTT dependency first: pip3 install paho-mqtt") from exc

    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise SystemExit("Install RKNN-Toolkit-Lite2 on ELF2 first.") from exc

    class_info, classes = load_classes(args.classes)
    normalize = args.normalize or class_info.get("normalize", "fixed")
    seq_len = args.seq_len or int(class_info.get("seq_len", 32))

    if "fall" not in classes:
        raise SystemExit("classes.json must contain a 'fall' class")
    fall_idx = classes.index("fall")
    post_fall_idx = classes.index("post_fall") if "post_fall" in classes else None

    radar_state = RadarState()
    try:
        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        mqtt_client = mqtt.Client()

    def on_connect(client, _userdata, _flags, reason_code, *_extra):
        code = getattr(reason_code, "value", reason_code)
        if int(code) != 0:
            print(f"MQTT connect failed: {reason_code}")
            return
        client.subscribe(args.radar_person_topic)
        client.subscribe(args.radar_fall_topic)
        print(f"MQTT connected: {args.mqtt_host}:{args.mqtt_port}")
        print(f"subscribed: {args.radar_person_topic}, {args.radar_fall_topic}")

    def on_message(_client, _userdata, message):
        radar_state.update(message.topic, message.payload)
        if args.verbose:
            print(f"radar mqtt: {message.topic} {message.payload.decode(errors='ignore')}")

    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
    mqtt_client.loop_start()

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

        print("fusion live detection started")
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

            outputs = rknn.inference(inputs=[build_input(frames)])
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

            thermal_state = {
                "pred": pred_name,
                "pred_score": round(pred_score, 4),
                "fall_score": round(fall_score, 4),
                "alarm_score": round(float(alarm_score), 4),
                "raw_alarm": raw_alarm,
                "held_alarm": held_alarm,
                "hold_remaining_s": round(max(0.0, thermal_alarm_until - time.time()), 3),
                "top": topk(probs, classes),
            }
            fused = build_fused_state(radar_state.snapshot(), thermal_state, args.radar_stale_seconds)
            publish_state(mqtt_client, args.fusion_topic, fused)
            print(
                f"{time.strftime('%H:%M:%S')} "
                f"person={fused['person_text']} status={fused['fall_status_text']} "
                f"radar_fall={fused['radar']['fall']} thermal_alarm={int(held_alarm)} "
                f"pred={pred_name} alarm_score={alarm_score:.3f}"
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
        mqtt_client.loop_stop()
        mqtt_client.disconnect()


if __name__ == "__main__":
    main()
