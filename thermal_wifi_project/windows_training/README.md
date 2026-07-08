# Windows Training Baseline

This is a small PyTorch baseline for the top-down thermal sit-down experiment.
It trains on the dataset copied from ELF2.

If you prefer Jupyter, open `sitdown_training_notebook.ipynb`. The notebook
contains the same baseline plus visual checks and a confusion matrix.

For the formal fall dataset, open `fall_training_notebook.ipynb`. It uses:

```text
empty / stand / walk / sitting / sit_down / lie_down / lying / post_fall / fall
```

and additionally reports binary fall-event and alarm-level confusion matrices.

## Copy Dataset From ELF2

From Windows PowerShell, Git Bash, or the VM:

```bash
scp -r root@ELF2_IP:/root/thermal_wifi_project/dataset ./thermal_sit_dataset
```

The expected layout is:

```text
thermal_sit_dataset/raw/<label>/<timestamp>/
  meta.json
  frame_000000.bin
  frame_000001.bin
```

Each frame is an `80 x 62` little-endian `uint16` matrix:

```text
celsius = raw / 10.0 - 273.15
```

## Recommended First Labels

For the current sit-down-speed experiment:

```text
empty
stand
sit_down_fast
sit_down_slow
sitting
```

`stand` is important as a negative/static class, because both sit-down actions
start from standing.

## Install

Use your existing PyTorch environment. The script needs:

```text
torch
numpy
```

## Train

```bash
python train_sitdown_pytorch.py ^
  --root thermal_sit_dataset/raw ^
  --classes empty stand sit_down_fast sit_down_slow sitting ^
  --seq-len 32 ^
  --epochs 40 ^
  --batch-size 8 ^
  --out runs/sitdown_baseline
```

On Linux/macOS shells, replace `^` with `\`.

The script writes:

```text
runs/sitdown_baseline/best.pt
runs/sitdown_baseline/classes.json
runs/sitdown_baseline/sitdown_baseline.onnx
```

## Model Shape

Input tensor:

```text
batch x frames x channel x height x width
B x 32 x 1 x 62 x 80
```

Model:

```text
small 2D CNN per frame
temporal Conv1d over frame features
mean temporal pooling
classifier
```

This is deliberately simple. It is meant to validate the dataset and pipeline
before trying larger models.

## Sampling Notes

Do not expect meaningful accuracy from only a few clips. A first usable batch:

```text
empty: 20 clips
stand: 20 clips
sit_down_fast: 20 clips
sit_down_slow: 20 clips
sitting: 20 clips
```

Then expand to multiple people and multiple positions under the camera.
