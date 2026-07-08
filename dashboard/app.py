#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"

STATE_LOCK = threading.Lock()
EVENT_LIMIT = 80

state = {
    "radar": {
        "person": "UNKNOWN",
        "fall": "UNKNOWN",
        "last_seen": None,
        "raw": {},
    },
    "thermal": {
        "posture": "UNKNOWN",
        "confidence": None,
        "last_seen": None,
        "raw": {},
    },
    "fusion": {
        "level": "UNKNOWN",
        "label": "等待数据",
        "reason": "还没有收到雷达或热成像状态",
        "updated_at": None,
    },
    "external_fusion": {
        "last_seen": None,
        "raw": {},
    },
    "events": [],
    "system": {
        "started_at": time.time(),
        "mqtt_connected": False,
        "mqtt_mode": "none",
    },
}


def now_ts():
    return time.time()


def iso_time(ts=None):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts or now_ts()))


def add_event(source, level, message):
    with STATE_LOCK:
        state["events"].insert(
            0,
            {
                "time": iso_time(),
                "source": source,
                "level": level,
                "message": message,
            },
        )
        del state["events"][EVENT_LIMIT:]


def normalize_bool(value):
    if value is None:
        return "UNKNOWN"
    text = str(value).strip().upper()
    if text in {"1", "ON", "TRUE", "YES", "DETECTED", "PRESENT"}:
        return "ON"
    if text in {"0", "OFF", "FALSE", "NO", "CLEAR", "ABSENT"}:
        return "OFF"
    return text


def normalize_posture(value):
    if value is None:
        return "UNKNOWN"
    text = str(value).strip().lower()
    mapping = {
        "stand": "STANDING",
        "standing": "STANDING",
        "sit": "SITTING",
        "sitting": "SITTING",
        "fall": "FALLING",
        "falling": "FALLING",
        "fall_process": "FALLING",
        "fallen": "FALLEN",
        "post_fall": "FALLEN",
        "lying": "FALLEN",
        "lie": "FALLEN",
        "lie_down": "FALLEN",
        "ground": "FALLEN",
        "normal": "NORMAL",
        "none": "NO_PERSON",
        "no_person": "NO_PERSON",
        "unknown": "UNKNOWN",
    }
    return mapping.get(text, text.upper())


def recalc_fusion_locked():
    external_seen = state["external_fusion"]["last_seen"]
    if external_seen and now_ts() - external_seen <= 3.0:
        return

    radar_person = state["radar"]["person"]
    radar_fall = state["radar"]["fall"]
    posture = state["thermal"]["posture"]
    confidence = state["thermal"]["confidence"]

    thermal_fall = posture in {"FALLING", "FALLEN"}
    thermal_normal = posture in {"STANDING", "SITTING", "NORMAL"}
    high_conf = confidence is None or confidence >= 0.55

    if radar_person == "OFF" and posture in {"NO_PERSON", "UNKNOWN"}:
        level = "CLEAR"
        label = "无人 / 正常"
        reason = "雷达未检测到人，热成像没有有效人体状态"
    elif radar_fall == "ON" and thermal_fall and high_conf:
        level = "ALARM"
        label = "确认跌倒"
        reason = "雷达检测跌倒，热成像也判断为跌倒或倒地"
    elif radar_fall == "ON" and thermal_fall:
        level = "WARNING"
        label = "疑似跌倒"
        reason = "两个传感器都指向跌倒，但热成像置信度偏低"
    elif radar_fall == "ON":
        level = "WARNING"
        label = "雷达疑似跌倒"
        reason = "雷达检测到跌倒，等待热成像确认"
    elif thermal_fall and high_conf:
        level = "WARNING"
        label = "热成像疑似跌倒"
        reason = "热成像判断为跌倒或倒地，等待雷达确认"
    elif radar_person == "ON" and thermal_normal:
        level = "OK"
        label = "有人 / 正常"
        reason = "检测到人体，当前姿态未显示跌倒"
    elif radar_person == "ON":
        level = "OK"
        label = "有人"
        reason = "雷达检测到有人，暂未检测跌倒"
    else:
        level = "UNKNOWN"
        label = "等待数据"
        reason = "传感器数据不足"

    previous = state["fusion"]["level"]
    state["fusion"] = {
        "level": level,
        "label": label,
        "reason": reason,
        "updated_at": now_ts(),
    }
    if previous != level:
        state["events"].insert(
            0,
            {
                "time": iso_time(),
                "source": "fusion",
                "level": level.lower(),
                "message": f"{label}: {reason}",
            },
        )
        del state["events"][EVENT_LIMIT:]


def update_radar(field, value, raw_topic=None):
    value = normalize_bool(value)
    with STATE_LOCK:
        old = state["radar"].get(field)
        state["radar"][field] = value
        state["radar"]["last_seen"] = now_ts()
        if raw_topic:
            state["radar"]["raw"][raw_topic] = value
        if old != value:
            label = "有人" if field == "person" and value == "ON" else "无人" if field == "person" else "跌倒" if value == "ON" else "未跌倒"
            state["events"].insert(0, {"time": iso_time(), "source": "radar", "level": "info", "message": label})
            del state["events"][EVENT_LIMIT:]
        recalc_fusion_locked()


def update_thermal(payload):
    posture = normalize_posture(payload.get("posture") or payload.get("state") or payload.get("label"))
    confidence = payload.get("confidence")
    try:
        confidence = None if confidence in (None, "") else float(confidence)
    except (TypeError, ValueError):
        confidence = None

    with STATE_LOCK:
        old_posture = state["thermal"]["posture"]
        state["thermal"]["posture"] = posture
        state["thermal"]["confidence"] = confidence
        state["thermal"]["last_seen"] = now_ts()
        state["thermal"]["raw"] = payload
        if old_posture != posture:
            msg = posture if confidence is None else f"{posture} ({confidence:.2f})"
            state["events"].insert(0, {"time": iso_time(), "source": "thermal", "level": "info", "message": msg})
            del state["events"][EVENT_LIMIT:]
        recalc_fusion_locked()


def update_external_fusion(payload):
    fall_status = str(payload.get("fall_status", "unknown")).lower()
    status_text = payload.get("fall_status_text")
    person_text = payload.get("person_text")

    if fall_status == "fall":
        level = "ALARM"
        label = status_text or "确认跌倒"
    elif fall_status == "suspected_fall":
        level = "WARNING"
        label = status_text or "疑似跌倒"
    elif fall_status == "normal":
        level = "OK"
        label = status_text or "正常"
    else:
        level = "UNKNOWN"
        label = status_text or "等待数据"

    if person_text and label in {"正常", "等待数据"}:
        label = f"{person_text} / {label}"

    radar = payload.get("radar") or {}
    thermal = payload.get("thermal") or {}
    reason = "来自热成像融合脚本"
    if thermal.get("pred"):
        reason = f"热成像={thermal.get('pred')}，雷达跌倒={radar.get('fall')}"

    with STATE_LOCK:
        old_level = state["fusion"]["level"]
        state["external_fusion"]["last_seen"] = now_ts()
        state["external_fusion"]["raw"] = payload
        state["fusion"] = {
            "level": level,
            "label": label,
            "reason": reason,
            "updated_at": now_ts(),
        }

        if "person_present" in payload:
            state["radar"]["person"] = "ON" if payload["person_present"] else "OFF"
            state["radar"]["last_seen"] = now_ts()
        if "fall" in radar and radar.get("fall") is not None:
            state["radar"]["fall"] = "ON" if radar.get("fall") else "OFF"
            state["radar"]["last_seen"] = now_ts()

        if thermal:
            pred = thermal.get("pred")
            if pred:
                state["thermal"]["posture"] = normalize_posture(pred)
            state["thermal"]["confidence"] = thermal.get("pred_score")
            state["thermal"]["last_seen"] = now_ts()
            state["thermal"]["raw"] = thermal

        if old_level != level:
            state["events"].insert(
                0,
                {
                    "time": iso_time(),
                    "source": "fusion",
                    "level": level.lower(),
                    "message": f"{label}: {reason}",
                },
            )
            del state["events"][EVENT_LIMIT:]


def handle_mqtt_message(topic, payload):
    text = payload.strip()
    if topic.endswith("/state/person"):
        update_radar("person", text, topic)
    elif topic.endswith("/state/fall"):
        update_radar("fall", text, topic)
    elif "person_information" in topic and topic.endswith("/state"):
        update_radar("person", text, topic)
    elif "falling_information" in topic and topic.endswith("/state"):
        update_radar("fall", text, topic)
    elif topic.startswith("thermal/"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"state": text}
        update_thermal(data)
    elif topic == "fusion/state/summary" or topic == "wechat/fall_detection/state":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            add_event("system", "warning", f"融合 JSON 无法解析: {topic}")
            return
        update_external_fusion(data)


def mqtt_with_paho(host, port):
    import paho.mqtt.client as mqtt

    def on_connect(client, userdata, flags, rc):
        with STATE_LOCK:
            state["system"]["mqtt_connected"] = rc == 0
            state["system"]["mqtt_mode"] = "paho"
        add_event("system", "info", "MQTT 已连接" if rc == 0 else f"MQTT 连接失败 rc={rc}")
        client.subscribe("radar/#")
        client.subscribe("thermal/#")
        client.subscribe("fusion/#")
        client.subscribe("wechat/fall_detection/state")

    def on_message(client, userdata, msg):
        handle_mqtt_message(msg.topic, msg.payload.decode("utf-8", errors="ignore"))

    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(host, port, keepalive=30)
    client.loop_forever()


def mqtt_with_mosquitto_sub(host, port):
    exe = shutil.which("mosquitto_sub")
    if not exe:
        add_event("system", "warning", "未找到 paho-mqtt 或 mosquitto_sub，网页仍可用，但不会自动订阅 MQTT")
        return

    with STATE_LOCK:
        state["system"]["mqtt_connected"] = True
        state["system"]["mqtt_mode"] = "mosquitto_sub"
    add_event("system", "info", "使用 mosquitto_sub 订阅 MQTT")

    cmd = [
        exe,
        "-h",
        host,
        "-p",
        str(port),
        "-t",
        "radar/#",
        "-t",
        "thermal/#",
        "-t",
        "fusion/#",
        "-t",
        "wechat/fall_detection/state",
        "-v",
    ]
    while True:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            line = line.strip()
            if not line or " " not in line:
                continue
            topic, payload = line.split(" ", 1)
            handle_mqtt_message(topic, payload)
        proc.wait()
        with STATE_LOCK:
            state["system"]["mqtt_connected"] = False
        add_event("system", "warning", "MQTT 订阅断开，3 秒后重连")
        time.sleep(3)


def start_mqtt(host, port):
    while True:
        try:
            mqtt_with_paho(host, port)
        except ImportError:
            mqtt_with_mosquitto_sub(host, port)
            return
        except Exception as exc:
            with STATE_LOCK:
                state["system"]["mqtt_connected"] = False
            add_event("system", "error", f"MQTT 订阅异常: {exc}，3 秒后重试")
            time.sleep(3)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            with STATE_LOCK:
                snapshot = json.loads(json.dumps(state))
            return self.send_json(snapshot)

        path = "index.html" if parsed.path in {"/", ""} else parsed.path.lstrip("/")
        file_path = (STATIC / path).resolve()
        if not str(file_path).startswith(str(STATIC.resolve())) or not file_path.exists():
            self.send_error(404)
            return

        content_type = "text/html; charset=utf-8"
        if file_path.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif file_path.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"

        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="ignore")

        if parsed.path == "/api/thermal":
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                payload = {k: v[0] for k, v in parse_qs(body).items()}
            update_thermal(payload)
            return self.send_json({"ok": True})

        if parsed.path == "/api/radar":
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                payload = {k: v[0] for k, v in parse_qs(body).items()}
            if "person" in payload:
                update_radar("person", payload["person"])
            if "fall" in payload:
                update_radar("fall", payload["fall"])
            return self.send_json({"ok": True})

        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description="Radar and thermal fall detection dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mqtt-host", default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    args = parser.parse_args()

    add_event("system", "info", "Dashboard 已启动")
    thread = threading.Thread(target=start_mqtt, args=(args.mqtt_host, args.mqtt_port), daemon=True)
    thread.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard: http://{args.host}:{args.port}")
    print(f"MQTT broker: {args.mqtt_host}:{args.mqtt_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
