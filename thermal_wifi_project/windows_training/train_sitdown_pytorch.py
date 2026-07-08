#!/usr/bin/env python3
"""Train a small temporal CNN for top-down thermal sit-down clips."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


WIDTH = 80
HEIGHT = 62
NPIX = WIDTH * HEIGHT
FRAME_BYTES = NPIX * 2


def load_frame(path):
    raw = np.fromfile(path, dtype="<u2")
    if raw.size != NPIX:
        raise ValueError(f"bad frame size: {path}: {raw.size} pixels")
    celsius = raw.astype(np.float32) / 10.0 - 273.15
    return celsius.reshape(HEIGHT, WIDTH)


def normalize_clip(clip, mode):
    if mode == "none":
        return clip
    if mode == "fixed":
        clip = (clip - 25.0) / 10.0
        return np.clip(clip, -5.0, 5.0)
    if mode == "per_clip":
        mean = float(clip.mean())
        std = float(clip.std())
        return (clip - mean) / max(std, 1e-3)
    raise ValueError(f"unsupported normalize mode: {mode}")


def read_meta(sample_dir):
    meta_path = sample_dir / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def frame_paths_for_sample(sample_dir):
    meta = read_meta(sample_dir)
    frames = meta.get("frames") or []
    paths = []
    for item in frames:
        name = item.get("file")
        if name:
            path = sample_dir / name
            if path.exists() and path.stat().st_size == FRAME_BYTES:
                paths.append(path)
    if paths:
        return paths
    return [
        path for path in sorted(sample_dir.glob("frame_*.bin"))
        if path.stat().st_size == FRAME_BYTES
    ]


def collect_samples(root, class_names):
    root = Path(root)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples = []
    skipped = []

    for label in class_names:
        label_dir = root / label
        if not label_dir.exists():
            skipped.append((str(label_dir), "missing_label_dir"))
            continue
        for sample_dir in sorted(path for path in label_dir.iterdir() if path.is_dir()):
            frames = frame_paths_for_sample(sample_dir)
            if not frames:
                skipped.append((str(sample_dir), "no_valid_frames"))
                continue
            samples.append(
                {
                    "path": sample_dir,
                    "label": label,
                    "target": class_to_idx[label],
                    "frames": frames,
                    "meta": read_meta(sample_dir),
                }
            )

    return samples, skipped


def split_samples(samples, val_ratio, seed):
    rng = random.Random(seed)
    by_label = {}
    for sample in samples:
        by_label.setdefault(sample["label"], []).append(sample)

    train = []
    val = []
    for label, items in by_label.items():
        items = list(items)
        rng.shuffle(items)
        if len(items) <= 1:
            train.extend(items)
            continue
        val_count = max(1, int(round(len(items) * val_ratio)))
        val.extend(items[:val_count])
        train.extend(items[val_count:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def sample_indices(frame_count, seq_len):
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if frame_count == 1:
        return [0] * seq_len
    return np.linspace(0, frame_count - 1, seq_len).round().astype(np.int64).tolist()


class ThermalClipDataset(Dataset):
    def __init__(self, samples, seq_len, normalize):
        self.samples = samples
        self.seq_len = seq_len
        self.normalize = normalize

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        paths = sample["frames"]
        indices = sample_indices(len(paths), self.seq_len)
        frames = [load_frame(paths[i]) for i in indices]
        clip = np.stack(frames, axis=0)
        clip = normalize_clip(clip, self.normalize)
        tensor = torch.from_numpy(clip).float().unsqueeze(1)
        target = torch.tensor(sample["target"], dtype=torch.long)
        return tensor, target


class FrameEncoder(nn.Module):
    def __init__(self, out_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x):
        x = self.net(x).flatten(1)
        return self.proj(x)


class ThermalTemporalCNN(nn.Module):
    def __init__(self, num_classes, feature_dim=96):
        super().__init__()
        self.encoder = FrameEncoder(out_dim=feature_dim)
        self.temporal = nn.Sequential(
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, feature_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x):
        batch, frames, channels, height, width = x.shape
        x = x.reshape(batch * frames, channels, height, width)
        feats = self.encoder(x)
        feats = feats.reshape(batch, frames, -1).transpose(1, 2)
        feats = self.temporal(feats)
        pooled = feats.mean(dim=2)
        return self.classifier(pooled)


def accuracy(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_acc = 0.0
    total = 0

    for clips, targets in loader:
        clips = clips.to(device)
        targets = targets.to(device)

        with torch.set_grad_enabled(training):
            logits = model(clips)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = clips.size(0)
        total_loss += loss.item() * batch_size
        total_acc += accuracy(logits.detach(), targets) * batch_size
        total += batch_size

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, total_acc / total


def export_onnx(model, out_path, seq_len, device):
    model.eval()
    dummy = torch.zeros(1, seq_len, 1, HEIGHT, WIDTH, dtype=torch.float32, device=device)
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["thermal_clip"],
        output_names=["logits"],
        dynamic_axes=None,
        opset_version=12,
    )


def main():
    parser = argparse.ArgumentParser(description="Train thermal sit-down temporal CNN.")
    parser.add_argument("--root", required=True, help="dataset/raw directory")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["empty", "stand", "sit_down_fast", "sit_down_slow", "sitting"],
    )
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument("--normalize", choices=["fixed", "per_clip", "none"], default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="runs/sitdown_baseline")
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, skipped = collect_samples(args.root, args.classes)
    print(f"samples: {len(samples)}")
    for label in args.classes:
        count = sum(1 for item in samples if item["label"] == label)
        print(f"  {label}: {count}")
    if skipped:
        print("skipped:")
        for path, reason in skipped[:20]:
            print(f"  {reason}: {path}")
        if len(skipped) > 20:
            print(f"  ... {len(skipped) - 20} more")

    if len(samples) < len(args.classes):
        raise SystemExit("not enough samples to train")

    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)
    print(f"train: {len(train_samples)}")
    print(f"val: {len(val_samples)}")

    train_ds = ThermalClipDataset(train_samples, args.seq_len, args.normalize)
    val_ds = ThermalClipDataset(val_samples, args.seq_len, args.normalize)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model = ThermalTemporalCNN(num_classes=len(args.classes)).to(device)
    class_counts = torch.tensor(
        [max(1, sum(1 for item in train_samples if item["label"] == label)) for label in args.classes],
        dtype=torch.float32,
        device=device,
    )
    class_weights = (class_counts.sum() / class_counts).clamp(max=10.0)
    class_weights = class_weights / class_weights.mean()
    print(f"class_weights: {[round(x, 3) for x in class_weights.detach().cpu().tolist()]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        print(
            f"epoch {epoch:03d} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": args.classes,
                    "seq_len": args.seq_len,
                    "normalize": args.normalize,
                    "width": WIDTH,
                    "height": HEIGHT,
                },
                best_path,
            )

    (out_dir / "classes.json").write_text(
        json.dumps(
            {
                "classes": args.classes,
                "seq_len": args.seq_len,
                "normalize": args.normalize,
                "width": WIDTH,
                "height": HEIGHT,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.no_onnx:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        try:
            export_onnx(model, out_dir / "sitdown_baseline.onnx", args.seq_len, device)
            print(f"wrote: {out_dir / 'sitdown_baseline.onnx'}")
        except Exception as exc:
            print(f"ONNX export failed: {exc}")
            print("Training checkpoint is still valid. Install onnx or rerun with --no-onnx.")

    print(f"best_val_acc: {best_val_acc:.3f}")
    print(f"wrote: {best_path}")


if __name__ == "__main__":
    main()
