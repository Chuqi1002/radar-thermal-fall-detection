# Thermal + Radar Fusion Runtime

This runtime runs on ELF2. It uses the thermal RKNN model as the main fall
detector, subscribes to MR60FDA2 radar MQTT state, and publishes one fused state
for the WeChat mini program backend.

## Inputs

Thermal camera:

```text
TCP 192.168.191.xxx:3333
```

Radar MQTT topics:

```text
radar/state/person  ON/OFF
radar/state/fall    ON/OFF
```

## Fusion Logic

Thermal raw alarm:

```text
alarm_score = P(fall) + P(post_fall)
raw_alarm = alarm_score >= 0.60
raw_alarm = true also when pred is fall/post_fall with probability >= 0.50
```

Thermal held alarm:

```text
if raw_alarm:
  hold thermal alarm for 1.0 second
```

Final state:

```text
person_present comes from radar only.

radar_fall && thermal_alarm -> fall
radar_fall || thermal_alarm -> suspected_fall
otherwise                   -> normal
```

## Output MQTT Topics

```text
fusion/state/person       ON/OFF
fusion/state/fall_status  normal/suspected_fall/fall
fusion/state/summary      JSON
wechat/fall_detection/state JSON
```

The JSON payload is retained and has this shape:

```json
{
  "ts": 1780000000,
  "time": "2026-07-07T20:00:00+0800",
  "person_present": true,
  "person_text": "有人",
  "fall_status": "suspected_fall",
  "fall_status_text": "疑似跌倒",
  "radar": {
    "person": true,
    "person_known": true,
    "fall": false,
    "fall_known": true
  },
  "thermal": {
    "pred": "post_fall",
    "pred_score": 0.83,
    "fall_score": 0.02,
    "alarm_score": 0.85,
    "raw_alarm": true,
    "held_alarm": true,
    "hold_remaining_s": 0.75,
    "top": [
      {"class": "post_fall", "prob": 0.83},
      {"class": "lie_down", "prob": 0.12},
      {"class": "fall", "prob": 0.02}
    ]
  }
}
```

The mini program should display only:

```text
person_text
fall_status_text
```

The nested radar/thermal fields are for debugging and should not be shown as
primary UI state.

## Install Dependencies On ELF2

If `paho-mqtt` is not installed:

```bash
pip3 install paho-mqtt
```

RKNNLite must already be installed:

```bash
python3 -c "from rknnlite.api import RKNNLite; print('RKNNLite ok')"
```

## Run

```bash
cd /root/thermal_wifi_project

python3 elf_runtime/thermal_radar_fusion_live.py \
  --host THERMAL_CAMERA_IP \
  --model elf_runtime/thermal_fall_temporal_cnn.rknn \
  --classes elf_runtime/classes.json \
  --mqtt-host 127.0.0.1 \
  --fps 8 \
  --seq-len 32 \
  --interval 0.5 \
  --hold-seconds 1.0
```

Watch fused state:

```bash
mosquitto_sub -h 127.0.0.1 -t 'fusion/#' -v
mosquitto_sub -h 127.0.0.1 -t 'wechat/fall_detection/state' -v
```
