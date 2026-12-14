"""Regularised end-to-end CNNs over all 5 folds, against the same sensor-level metrics as train_cnn.py.

    python explore_cnn.py

Both variants use 2x-downsampled patches (receptive field doubled in microns), per-patch intensity
normalisation (hides brightness and contrast, which identify the session and the sensor), rotation,
flip, crop and gain jitter, AdamW and sensor-held-out early stopping.
Output: cnn_results/explore/cnn_variants.csv, cnn_<variant>_predictions.csv, cnn_<variant>_history.csv.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from sem_dataset import CLASS_NAMES
from train_cnn import DATASET, SEED, ResNetDual, load_patches, metrics, score_sensors, split_sensors

from explore_features import OUT

MAX_EPOCHS = 40
PATIENCE = 10
BATCH_SIZE = 64
CROP = 192
WEIGHT_DECAY = 1e-2


class PretrainedDual(nn.Module):
    """ImageNet ResNet-18 with the classifier and regressor heads of ResNetDual."""

    def __init__(self, num_classes):
        super().__init__()
        self.backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(0.5)
        self.fcC = nn.Linear(512, num_classes)
        self.fcR = nn.Linear(512, 1)

    def forward(self, x):
        out = self.dropout(self.backbone(x))
        return self.fcC(out), self.fcR(out).squeeze(1)


VARIANTS = {
    "resnetdual_regularised": (lambda: ResNetDual(len(CLASS_NAMES)), 1e-3),
    "resnet18_pretrained": (lambda: PretrainedDual(len(CLASS_NAMES)), 1e-4),
}


def normalise(images):
    """Zero mean and unit variance per patch, repeated to 3 channels."""
    x = images.float()
    x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-3)
    return x.repeat(1, 3, 1, 1)


def augment(images):
    top, left = torch.randint(0, images.shape[-1] - CROP + 1, (2,)).tolist()
    x = images[..., top:top + CROP, left:left + CROP]
    x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    x = normalise(x)
    gain = 1 + 0.2 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
    return x * gain + 0.1 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)


@torch.no_grad()
def predict(model, images, indices):
    model.eval()
    probabilities, regressions = [], []
    for batch in indices.split(128):
        with torch.autocast("cuda"):
            logits, regression = model(normalise(images[batch]))
        probabilities.append(logits.softmax(1).float().cpu())
        regressions.append(regression.float().cpu())
    return torch.cat(probabilities), torch.cat(regressions)


def train_fold(variant, fold, images, manifest, sensors, device):
    build, learning_rate = VARIANTS[variant]
    train_names, val_names, test_names = split_sensors(sensors, fold)
    where = lambda names: torch.as_tensor(np.flatnonzero(manifest.sensor.isin(names)), device=device)
    train_idx, val_idx, test_idx = where(train_names), where(val_names), where(test_names)
    classes = torch.as_tensor(manifest.snr_class.to_numpy(), device=device)
    targets = torch.as_tensor(manifest.log10_snr.to_numpy(), device=device, dtype=torch.float32)
    counts = torch.bincount(classes[train_idx], minlength=len(CLASS_NAMES)).float()
    weights = counts.sum() / (len(CLASS_NAMES) * counts)

    torch.manual_seed(SEED + fold)
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best_loss, best_epoch, best_state, history = float("inf"), -1, None, []
    for epoch in range(MAX_EPOCHS):
        started = time.time()
        model.train()
        running, seen = 0.0, 0
        for batch in train_idx[torch.randperm(len(train_idx), device=device)].split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits, regression = model(augment(images[batch]))
                loss = F.cross_entropy(logits, classes[batch], weight=weights) + F.mse_loss(regression, targets[batch])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(batch)
            seen += len(batch)
        scheduler.step()

        probabilities, regressions = predict(model, images, val_idx)
        val_loss = (F.nll_loss(probabilities.clamp_min(1e-9).log(), classes[val_idx].cpu(), weight=weights.cpu())
                    + F.mse_loss(regressions, targets[val_idx].cpu())).item()
        history.append({"fold": fold, "epoch": epoch, "train_loss": running / seen, "val_loss": val_loss})
        print(f"{variant} fold {fold} epoch {epoch:2d} train {running / seen:.3f} val {val_loss:.3f} "
              f"{time.time() - started:.0f}s", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    probabilities, regressions = predict(model, images, test_idx)
    train_sensors = sensors[sensors.sensor.isin(train_names)]
    scores = score_sensors(manifest.iloc[test_idx.cpu().numpy()], probabilities.numpy(), regressions.numpy())
    scores["fold"] = fold
    scores["baseline_class"] = int(train_sensors.snr_class.mode().iloc[0])
    scores["baseline_log10_snr"] = float(train_sensors.log10_snr.median())
    del model
    torch.cuda.empty_cache()
    return scores, history, best_epoch


def main():
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    images, manifest = load_patches(device)
    images = torch.cat([F.avg_pool2d(b.float(), 2).round().to(torch.uint8) for b in images.split(256)])
    torch.cuda.empty_cache()
    sensors = pd.read_csv(DATASET / "sensors.csv")

    rows = []
    for variant in VARIANTS:
        all_scores, all_history = [], []
        for fold in range(5):
            scores, history, best_epoch = train_fold(variant, fold, images, manifest, sensors, device)
            all_scores.append(scores)
            all_history += history
            result = metrics(scores)
            print(f"{variant} fold {fold}: best epoch {best_epoch}, accuracy {result['accuracy']:.3f}, "
                  f"balanced {result['balanced_accuracy']:.3f}, spearman {result['spearman']:.3f}, "
                  f"baseline {result['baseline_accuracy']:.3f}", flush=True)
        pooled = pd.concat(all_scores)
        pooled.to_csv(OUT / f"cnn_{variant}_predictions.csv", index=False)
        pd.DataFrame(all_history).to_csv(OUT / f"cnn_{variant}_history.csv", index=False)
        rows.append({"variant": variant, **metrics(pooled)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "cnn_variants.csv", index=False)


if __name__ == "__main__":
    main()
