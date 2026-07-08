# Radar Thermal Fall Detection

This project combines a MR60FDA2 60GHz radar and a thermal imaging model to present a fused fall-detection result on a web dashboard.

## Components

- `mr60fda2.yaml`: ESPHome firmware for XIAO ESP32C6 + MR60FDA2 radar.
- `radar_monitor.py`: legacy USB serial monitor for direct radar debugging.
- `thermal_wifi_project/`: Waveshare thermal camera capture, RKNN runtime, training scripts, and radar/thermal fusion runtime.
- `dashboard/`: browser dashboard and fusion backend.

## Data Flow

```text
MR60FDA2 radar       -> ESP32C6 -> WiFi -> MQTT -> ELF2
Thermal camera/model -> WiFi TCP/RKNN -> MQTT -> ELF2
Dashboard            -> browser UI
```

## ESPHome Configuration

Copy the example secrets file and edit it for your own network:

```bash
cp secrets.yaml.example secrets.yaml
nano secrets.yaml
```

Example:

```yaml
wifi_ssid: "YOUR_WIFI_SSID"
wifi_password: "YOUR_WIFI_PASSWORD"
fallback_ap_password: "CHANGE_ME_12345678"
mqtt_broker: "192.168.1.100"
```

Flash the ESP32C6:

```bash
esphome run mr60fda2.yaml --device /dev/ttyACM0
```

The firmware publishes:

```text
radar/state/person  ON/OFF
radar/state/fall    ON/OFF
```

## Dashboard

Run on the ELF2 board:

```bash
cd dashboard
python3 app.py --host 0.0.0.0 --port 8080 --mqtt-host 127.0.0.1 --mqtt-port 1883
```

Open:

```text
http://ELF2_IP:8080
```

Thermal model HTTP input:

```bash
curl -X POST http://127.0.0.1:8080/api/thermal \
  -H 'Content-Type: application/json' \
  -d '{"posture":"fallen","confidence":0.92}'
```

Thermal model MQTT input:

```bash
mosquitto_pub -h 127.0.0.1 -t thermal/state \
  -m '{"posture":"fallen","confidence":0.92}'
```

Supported thermal posture labels:

```text
standing
sitting
falling
fallen
no_person
unknown
```

The dashboard also understands the MQTT output from `thermal_wifi_project/elf_runtime/thermal_radar_fusion_live.py`:

```text
fusion/state/summary
wechat/fall_detection/state
```

## Thermal Camera Runtime

The thermal camera project is included under `thermal_wifi_project/`.

Key files:

```text
thermal_wifi_project/ws_thermal_probe.py
thermal_wifi_project/ws_thermal_capture.py
thermal_wifi_project/elf_runtime/thermal_fall_temporal_cnn.rknn
thermal_wifi_project/elf_runtime/classes.json
thermal_wifi_project/elf_runtime/thermal_fall_rknn_live.py
thermal_wifi_project/elf_runtime/thermal_radar_fusion_live.py
```

First verify that the ELF2 can receive frames from the thermal camera:

```bash
cd thermal_wifi_project
python3 ws_thermal_probe.py --host THERMAL_CAMERA_IP --port 3333 --seconds 5
```

Run thermal-only RKNN inference:

```bash
python3 elf_runtime/thermal_fall_rknn_live.py \
  --host THERMAL_CAMERA_IP \
  --model elf_runtime/thermal_fall_temporal_cnn.rknn \
  --classes elf_runtime/classes.json \
  --fps 8 \
  --seq-len 32
```

Run radar + thermal fusion on the ELF2 board:

```bash
python3 elf_runtime/thermal_radar_fusion_live.py \
  --host THERMAL_CAMERA_IP \
  --model elf_runtime/thermal_fall_temporal_cnn.rknn \
  --classes elf_runtime/classes.json \
  --mqtt-host 127.0.0.1 \
  --fps 8 \
  --seq-len 32
```

The fusion runtime subscribes to:

```text
radar/state/person
radar/state/fall
```

and publishes:

```text
fusion/state/person
fusion/state/fall_status
fusion/state/summary
wechat/fall_detection/state
```

## Fusion Rule

- Radar fall + thermal falling/fallen: confirmed fall.
- Only one sensor reports fall: suspected fall.
- Person detected and thermal posture is standing/sitting: normal.
- Missing data: waiting for sensor data.
