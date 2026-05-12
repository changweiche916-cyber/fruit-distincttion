import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


TRAIN_MEAN = [0.485, 0.456, 0.406]
TRAIN_STD  = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224, augment: bool = True):
    if augment:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.RandomRotation(30),
            T.ToTensor(),
            T.Normalize(TRAIN_MEAN, TRAIN_STD),
        ])
    return T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(TRAIN_MEAN, TRAIN_STD),
    ])


class FruitDataset(Dataset):
    """
    Expects ImageFolder-style layout:
        root/
            class_a/img1.png
            class_b/img2.png
    """

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}

        self._scan()

    def _scan(self):
        class_dirs = sorted(
            p for p in self.root.iterdir() if p.is_dir()
        )
        self.classes = [d.name for d in class_dirs]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for cls_dir in class_dirs:
            idx = self.class_to_idx[cls_dir.name]
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    self.samples.append((img_path, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class FruitTestDataset(Dataset):
    """Flat directory of images for inference (no labels)."""

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.paths: list[Path] = sorted(
            p for p in self.root.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img_path = self.paths[index]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, img_path.name
