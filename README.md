# Fruit Recognition

Transfer-learning pipeline for the fruit image classification competition.

## Setup

```bash
pip install -r requirements.txt
```

## Data layout

After downloading and extracting the datasets, arrange them as:

```
data/
  train/          # ImageFolder structure
    Apple/
    Banana/
    ...
  test/           # Flat folder of 5000 PNGs
    00001.png
    00002.png
    ...
```

## Training

```bash
python train.py \
    --data_dir  data/train \
    --output_dir checkpoints \
    --model efficientnet_b3 \
    --img_size 224 \
    --epochs 30 \
    --batch_size 32 \
    --lr 3e-4
```

The best checkpoint (by validation accuracy) is saved to `checkpoints/best_model.pth`.

### Recommended models (timm names)

| Model | Top-1 (ImageNet) | Notes |
|---|---|---|
| `efficientnet_b3` | ~82% | Good speed/accuracy balance |
| `efficientnet_b4` | ~83% | Slightly heavier |
| `resnet50` | ~80% | Fast baseline |
| `vit_base_patch16_224` | ~81% | Transformer; needs more data |

## Prediction & submission

```bash
python predict.py \
    --test_dir   data/test \
    --checkpoint checkpoints/best_model.pth \
    --output     submission.csv \
    --tta                        # optional: test-time augmentation
```

### Output format (`submission.csv`)

```
image_name,label
00001.png,Apple
00002.png,Mango
...
```

## Files

| File | Description |
|---|---|
| `dataset.py` | `FruitDataset` (train) and `FruitTestDataset` (inference) |
| `train.py` | Training loop with AdamW + CosineAnnealingLR |
| `predict.py` | Inference → `submission.csv` |
| `requirements.txt` | Python dependencies |
