"""
Fruit recognition – inference & CSV submission generator.

Usage:
    python predict.py --test_dir /path/to/test_images \
                      --checkpoint checkpoints/best_model.pth \
                      --output submission.csv

CSV format:
    image_name,label
    00001.png,Apple
    00002.png,Banana
    ...
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import timm

from dataset import FruitTestDataset, get_transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir",   required=True, help="Directory containing test PNG images")
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--output",     default="submission.csv")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers",    type=int, default=4)
    p.add_argument("--tta",        action="store_true",
                   help="Test-time augmentation (averages flipped predictions)")
    p.add_argument("--device",     default="")
    return p.parse_args()


def load_checkpoint(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt["model_name"]
    num_classes = len(ckpt["classes"])

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    return model, ckpt["classes"], ckpt.get("img_size", 224)


@torch.no_grad()
def predict(model, loader, device, tta: bool):
    all_names: list[str] = []
    all_probs: list[torch.Tensor] = []

    for imgs, names in tqdm(loader, desc="Predicting"):
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = F.softmax(logits, dim=1)

        if tta:
            # horizontal flip
            logits_f = model(torch.flip(imgs, dims=[3]))
            probs = (probs + F.softmax(logits_f, dim=1)) / 2

        all_names.extend(names)
        all_probs.append(probs.cpu())

    return all_names, torch.cat(all_probs, dim=0)


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, classes, img_size = load_checkpoint(args.checkpoint, device)
    print(f"Loaded model — {len(classes)} classes, img_size={img_size}")

    transform = get_transforms(img_size, augment=False)
    test_ds = FruitTestDataset(args.test_dir, transform=transform)
    print(f"Test images: {len(test_ds)}")

    loader = DataLoader(test_ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=True)

    names, probs = predict(model, loader, device, args.tta)

    pred_indices = probs.argmax(dim=1).numpy()
    pred_labels  = [classes[i] for i in pred_indices]

    df = pd.DataFrame({"image_name": names, "label": pred_labels})
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} predictions → {args.output}")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
