"""
Fruit recognition – transfer-learning trainer.

Usage:
    python train.py --data_dir /path/to/train_data \
                    --output_dir ./checkpoints \
                    --model efficientnet_b3 \
                    --epochs 30 \
                    --batch_size 32
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import timm

from dataset import FruitDataset, get_transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True, help="Root of training data (ImageFolder layout)")
    p.add_argument("--output_dir",  default="checkpoints")
    p.add_argument("--model",       default="efficientnet_b3",
                   help="timm model name, e.g. efficientnet_b3, resnet50, vit_base_patch16_224")
    p.add_argument("--img_size",    type=int, default=224)
    p.add_argument("--epochs",      type=int, default=30)
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--weight_decay",type=float, default=1e-4)
    p.add_argument("--val_split",   type=float, default=0.1,
                   help="Fraction of training data used for validation")
    p.add_argument("--workers",     type=int, default=4)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--device",      default="")
    return p.parse_args()


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for imgs, labels in bar:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        bar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, epoch):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc=f"Epoch {epoch:03d} [val]  ", leave=False)
    for imgs, labels in bar:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- datasets -------------------------------------------------------
    full_ds = FruitDataset(args.data_dir, transform=None)
    num_classes = len(full_ds.classes)
    print(f"Classes ({num_classes}): {full_ds.classes[:10]}{'...' if num_classes > 10 else ''}")

    val_size  = int(len(full_ds) * args.val_split)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_ds.dataset = FruitDataset.__new__(FruitDataset)
    # wrap with appropriate transforms
    class _Subset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img_path, label = full_ds.samples[self.subset.indices[idx]]
            from PIL import Image
            img = Image.open(img_path).convert("RGB")
            return self.transform(img), label

    train_set = _Subset(train_ds, get_transforms(args.img_size, augment=True))
    val_set   = _Subset(val_ds,   get_transforms(args.img_size, augment=False))

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    # ---- model ----------------------------------------------------------
    model = build_model(args.model, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ---- training loop --------------------------------------------------
    best_val_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc     = evaluate(model, val_loader, criterion, device, epoch)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"time={elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss,     "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir / "best_model.pth"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "classes": full_ds.classes,
                "class_to_idx": full_ds.class_to_idx,
                "model_name": args.model,
                "img_size": args.img_size,
            }, ckpt_path)
            print(f"  -> Saved best model (val_acc={best_val_acc:.4f})")

    # save last checkpoint
    torch.save({
        "epoch": args.epochs,
        "model_state": model.state_dict(),
        "val_acc": val_acc,
        "classes": full_ds.classes,
        "class_to_idx": full_ds.class_to_idx,
        "model_name": args.model,
        "img_size": args.img_size,
    }, output_dir / "last_model.pth")

    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val_acc = {best_val_acc:.4f}")
    print(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
