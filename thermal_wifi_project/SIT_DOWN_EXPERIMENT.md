# Top-Down Sit-Down Experiment

This note is for the 2.4 m vertical top-down wireless thermal setup.

## Step 1: Sanity Capture And Heatmap

Run a short normal capture on ELF2:

```bash
cd /root/thermal_wifi_project
python3 ws_thermal_capture.py sanity_topdown --host THERMAL_CAMERA_IP --seconds 5 --fps 8 --room lab --angle top_down_2.4m --note "top-down sanity"
```

Export a middle frame as a heatmap and CSV:

```bash
python3 ws_thermal_heatmap.py \
  --sample dataset/raw/sanity_topdown/TIMESTAMP \
  --index 20 \
  --out sanity_frame20.ppm \
  --csv sanity_frame20.csv \
  --matrix sanity_frame20_matrix.txt \
  --robust
```

The `.ppm` file is a color heatmap. The `.csv` file is long-form
`row,col,raw_u16,celsius`. The matrix text file is a plain 62 x 80 Celsius
matrix.

If viewing on Windows, copy the outputs back from ELF2:

```bash
scp root@ELF2_IP:/root/thermal_wifi_project/sanity_frame20.* .
```

## Step 2: Interactive Dataset Capture

Use the menu-driven capture script:

```bash
cd /root/thermal_wifi_project
python3 ws_interactive_sit_capture.py \
  --host THERMAL_CAMERA_IP \
  --seconds 5 \
  --fps 8 \
  --delay 3 \
  --person-id p01 \
  --room lab \
  --angle top_down_2.4m
```

Menu labels:

```text
1 -> empty
2 -> stand
3 -> sit_down
4 -> sitting
5 -> walk
6 -> lie_down
7 -> lying
8 -> fall
9 -> post_fall
c -> custom label
```

After selecting an item, press Enter when ready. The script waits 3 seconds,
then captures the clip.

Recommended first batch:

```text
empty: 20 clips
stand: 20 clips
sit_down: 20 clips
sitting: 20 clips
```

Start smaller if needed:

```text
empty: 5 clips
stand: 5 clips
sit_down: 5 clips
sitting: 5 clips
```

Check the dataset:

```bash
python3 ../thermal_mi0802_project/mi0802_dataset_check.py --root dataset/raw --csv dataset/summary.csv
```

For the formal fall-detection batch, start with:

```text
empty: 20 clips
stand: 20 clips
sit_down: 20 clips
walk: 20 clips
sitting: 20 clips
lie_down: 20 clips
lying: 20 clips
fall: 20 clips
post_fall: 20 clips
```

Keep `fall` as the fast uncontrolled-looking transition event, and keep
`lie_down` as intentional controlled lying down. These two labels are the most
important pair to separate.

For `sit_down`, intentionally mix fast and slow sitting motions. The final
fall detector does not need to classify sit-down speed; it only needs to learn
that normal sitting motion is not a fall.

## Copy Dataset To Windows

From Windows or the VM:

```bash
scp -r root@ELF2_IP:/root/thermal_wifi_project/dataset ./thermal_sit_dataset
```

Each frame is `80 * 62` little-endian `uint16`:

```text
celsius = raw / 10.0 - 273.15
```

Each 5 second 8 FPS clip has 40 frames.

## First Local Model Direction

Train on Windows first. Use clips instead of single frames:

```text
input: 16 or 32 frames, 62 x 80, 1 channel
classes: empty, stand, sit_down, sitting, walk, lie_down, lying, fall, post_fall
first model: small 2D CNN per frame + temporal average/1D conv/GRU
```

Split by `person_id` when you have multiple people. For the first single-person
debug run, a random clip split is acceptable only to verify the pipeline.

## RK3588 Deployment Notes

The RK3588 deployment document in `/mnt/hgfs/VMshare` uses the following
toolchain versions for ELF2:

```text
RKNN-Toolkit2: 2.3.2
RKNN-Toolkit-Lite2: 2.3.2
NPU driver: 0.9.8
```

Keep the Windows training export path simple:

```text
PyTorch/TensorFlow training -> ONNX export -> RKNN conversion -> ELF2 Lite runtime
```

Before conversion, freeze the input shape, for example:

```text
1 x 16 x 1 x 62 x 80
```

or reshape to whatever layout your model actually uses. Keep preprocessing
documented and identical on Windows and ELF2.
