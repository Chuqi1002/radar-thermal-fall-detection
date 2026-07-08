# Wireless Thermal Camera Project

This folder is the network-based thermal imaging side of the fall-detection
system. It is separate from `thermal_mi0802_project`, which targets the wired
USB/serial module.

The wired project is still useful for dataset labels and folder layout. The
transport layer here starts from scratch and treats the Waveshare ESP32 thermal
module as a TCP data source.

## Hardware Assumption

Current target:

```text
sensor: 80 x 62 thermal matrix
module: Waveshare Thermal Camera ESP32 Module
transport: WiFi TCP stream
default TCP port: 3333
target capture rate: 5 to 10 FPS
recommended first rate: 8 FPS
```

## First Bring-Up

1. Configure the ESP32 thermal module to join the same phone hotspot/LAN as
   ELF2.
2. Find the module IP address from the hotspot client list or router page.
3. Verify the TCP stream from ELF2:

```bash
cd /home/elf/qiansai/radar_project_share/thermal_wifi_project
python3 ws_thermal_probe.py --host MODULE_IP --port 3333 --seconds 5
```

If the stream is valid, capture a tiny smoke-test dataset:

```bash
python3 ws_thermal_capture.py empty --host MODULE_IP --seconds 2 --fps 8
python3 ws_thermal_capture.py stand --host MODULE_IP --seconds 2 --fps 8 --person-id p01 --room lab
```

Then inspect it with the existing wired-project tools, because the saved frame
format is intentionally the same:

```bash
python3 ../thermal_mi0802_project/mi0802_dataset_check.py --root dataset/raw --csv dataset/summary.csv
python3 ../thermal_mi0802_project/mi0802_frame_tools.py --sample dataset/raw/stand/TIMESTAMP --index 0 --crop 20
```

## Output Layout

```text
dataset/raw/<label>/<timestamp>/
  meta.json
  frame_000000.bin
  frame_000001.bin
  preview_000000.pgm
```

Each `frame_*.bin` contains `80 * 62` little-endian `uint16` values. Convert to
Celsius with:

```text
celsius = raw / 10.0 - 273.15
```

## Protocol Modes

The scripts support three parser modes:

```text
auto       Prefer MI0802/GFRA framed packets, otherwise try raw uint16 frames.
gfra       Require packets shaped like "   #....GFRA".
raw_u16    Require continuous 80*62 little-endian uint16 frames.
```

Start with `auto`. If `ws_thermal_probe.py` says it found `GFRA` frames, keep
using the default. If the module streams bare frame payloads, use:

```bash
python3 ws_thermal_capture.py empty --host MODULE_IP --mode raw_u16
```

## Dataset Labels

Use the same label policy as the wired project:

```text
empty
stand
walk
sit
lie
fall
post_fall
```

For the first useful dataset, use 5 second clips at 8 FPS:

```text
empty: 20 clips
stand: 20 clips
walk: 20 clips
sit: 20 clips
lie: 20 clips
fall: 20 clips
```

Keep the mounting height and angle fixed before formal collection. A first
stable setup should be top-down or slightly tilted top-down at 2.4 m to 2.8 m.

For the 2.4 m vertical top-down sit-down speed experiment, see
`SIT_DOWN_EXPERIMENT.md`. It covers:

```text
normal frame capture and heatmap preview
empty / fast sit-down / slow sit-down / sitting interactive capture
copying the dataset to Windows for local training
RK3588/RKNN deployment notes
```

## MQTT Integration Later

After capture is stable, add an inference service that publishes:

```text
thermal/state/person
thermal/state/fall
thermal/state/fall_score
thermal/state/summary
```

Radar already publishes:

```text
radar/state/person
radar/state/fall
```

Suggested first fusion:

```text
thermal fall + radar fall  -> fall
thermal fall only          -> suspected_fall
radar fall only            -> suspected_fall
neither                    -> normal
```
