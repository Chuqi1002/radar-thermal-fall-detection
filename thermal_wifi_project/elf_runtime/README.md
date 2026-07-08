# ELF2 Thermal Fall Runtime

This folder prepares the next stage: run the trained thermal fall model on
ELF2 with continuous wireless thermal frames.

## Current Status

Your validation result is good enough for a first runtime demo:

```text
9-class validation samples: 50
wrong samples: 1
best val accuracy: 0.98
```

Do not treat this as final generalization yet. It is enough to test the full
capture -> model -> live detection pipeline.

## Export ONNX On Windows

The notebook failed only because `onnx` is not installed. Install:

```bash
pip install onnx
```

Optional for PC-side ONNX testing:

```bash
pip install onnxruntime
```

Then rerun the notebook save/export cell. Expected outputs:

```text
runs/fall_notebook/best.pt
runs/fall_notebook/classes.json
runs/fall_notebook/thermal_fall_temporal_cnn.onnx
```

## Convert ONNX To RKNN

Use RKNN-Toolkit2 2.3.2 on an x86 Linux/Windows conversion environment that
matches the ELF2 RK3588 toolchain.

Recommended first conversion: no quantization.

```python
from rknn.api import RKNN

rknn = RKNN(verbose=True)
rknn.config(target_platform="rk3588")
rknn.load_onnx(model="thermal_fall_temporal_cnn.onnx")
rknn.build(do_quantization=False)
rknn.export_rknn("thermal_fall_temporal_cnn.rknn")
rknn.release()
```

Quantization can come later after the float model runs end-to-end.

## Copy Runtime Files To ELF2

Copy these to ELF2:

```text
thermal_fall_temporal_cnn.rknn
classes.json
thermal_fall_rknn_live.py
../ws_thermal_net.py
```

Example:

```bash
scp thermal_fall_temporal_cnn.rknn classes.json root@ELF2_IP:/root/thermal_wifi_project/elf_runtime/
scp thermal_fall_rknn_live.py root@ELF2_IP:/root/thermal_wifi_project/elf_runtime/
scp ../ws_thermal_net.py root@ELF2_IP:/root/thermal_wifi_project/
```

## Run Live Detection

On ELF2:

```bash
cd /root/thermal_wifi_project
python3 elf_runtime/thermal_fall_rknn_live.py \
  --host THERMAL_CAMERA_IP \
  --model elf_runtime/thermal_fall_temporal_cnn.rknn \
  --classes elf_runtime/classes.json \
  --fps 8 \
  --seq-len 32
```

The script prints:

```text
predicted class
fall_score
alarm_score
top probabilities
```

MQTT publishing should be added after live inference is stable.

