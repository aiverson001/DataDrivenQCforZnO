"""Train ResNetDual (classifier + SNR regressor) on SEM patches and score per sensor over 5 folds.

Run in an environment with torch, scikit-learn and scipy:  python train_cnn.py
Output: cnn_results/ with per_sensor_predictions.csv, fold_metrics.csv, overall_metrics.csv,
confusion_matrix.csv, history.csv and one checkpoint per fold.

The architecture is ResNetDual from CV_and_XAI.ipynb. Differences from that notebook's training:
validation holds out whole sensors rather than random patches, the classifier trains on logits
rather than on softmax output, and the regressor targets log10 SNR rather than raw SNR.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             r2_score)
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from sem_dataset import CLASS_NAMES, SEMSensorDataset

HERE = Path(__file__).parent
DATASET = HERE / "sem_500x_dataset"
RESULTS = HERE / "cnn_results"

N_FOLDS = 5
MAX_EPOCHS = 200
PATIENCE = 20
BATCH_SIZE = 32       # 64 overflows a 24 GB GPU at full 480x480 and slows about 70-fold
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 1e-3
REGRESSION_WEIGHT = 1.0    # log10 SNR squared error and cross-entropy are of similar size
VAL_SENSORS_PER_CLASS = 2  # held out of training to choose the best epoch
SEED = 42


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding="same"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                               padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=stride,
                               padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride * 2,
                          padding=padding, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return F.relu(out)


class ResNetDual(nn.Module):
    """As in the notebook, except forward returns class logits; apply softmax when scoring."""

    def __init__(self, num_classes, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=kernel_size, stride=1, padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = BasicBlock(64, 64, kernel_size, stride=1, padding=padding)
        self.layer2 = BasicBlock(64, 128, kernel_size, stride=2, padding=padding)
        self.layer3 = BasicBlock(128, 256, kernel_size, stride=2, padding=padding)

        self.dropout = nn.Dropout(p=0.2)
        self.fcC = nn.Linear(256, num_classes)
        self.fcR = nn.Linear(256, 1)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer3(self.layer2(self.layer1(out)))
        out = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        out = self.dropout(out)
        return self.fcC(out), self.fcR(out).squeeze(1)


def load_patches(device):
    """All patches as a uint8 tensor on the GPU, so that epochs do not wait on PNG decoding."""
    dataset = SEMSensorDataset(DATASET, split="all")
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, num_workers=8)
    batches = [(batch["image"] * 255).round().to(torch.uint8) for batch in loader]
    images = torch.cat(batches).to(device)
    return images, dataset.manifest


def to_input(images):
    """Scale to [0, 1] and repeat the grey channel for the network's 3-channel first layer."""
    return (images.float() / 255).repeat(1, 3, 1, 1)


def split_sensors(sensors, fold):
    """Return train, validation and test sensor names. Whole sensors only, so nothing leaks."""
    test = sensors[sensors.fold == fold]
    rest = sensors[sensors.fold != fold]
    rng = np.random.default_rng(SEED + fold)
    val = np.concatenate([rng.choice(group.sensor.to_numpy(), VAL_SENSORS_PER_CLASS, replace=False)
                          for _, group in rest.groupby("snr_class")])
    train = rest[~rest.sensor.isin(val)]
    return set(train.sensor), set(val), set(test.sensor)


@torch.no_grad()
def predict(model, images, indices):
    """Class probabilities and predicted log10 SNR for the given patches."""
    model.eval()
    probabilities, regressions = [], []
    for batch in indices.split(EVAL_BATCH_SIZE):
        with torch.autocast("cuda"):
            logits, regression = model(to_input(images[batch]))
        probabilities.append(logits.softmax(1).float().cpu())
        regressions.append(regression.float().cpu())
    return torch.cat(probabilities), torch.cat(regressions)


def epoch_loss(probabilities, regressions, classes, targets, class_weights):
    """Validation loss on the same footing as the training loss."""
    log_probabilities = probabilities.clamp_min(1e-9).log()
    classification = F.nll_loss(log_probabilities, classes.cpu(), weight=class_weights.cpu())
    return (classification + REGRESSION_WEIGHT * F.mse_loss(regressions, targets.cpu())).item()


def train_fold(fold, images, manifest, sensors, device, max_epochs):
    train_names, val_names, test_names = split_sensors(sensors, fold)
    positions = lambda names: torch.as_tensor(np.flatnonzero(manifest.sensor.isin(names)), device=device)
    train_idx, val_idx, test_idx = positions(train_names), positions(val_names), positions(test_names)

    classes = torch.as_tensor(manifest.snr_class.to_numpy(), device=device)
    targets = torch.as_tensor(manifest.log10_snr.to_numpy(), device=device, dtype=torch.float32)

    counts = torch.bincount(classes[train_idx], minlength=len(CLASS_NAMES)).float()
    class_weights = counts.sum() / (len(CLASS_NAMES) * counts)

    torch.manual_seed(SEED + fold)
    model = ResNetDual(num_classes=len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, "min")
    scaler = torch.amp.GradScaler("cuda")

    best_loss, best_epoch, best_state, history = float("inf"), -1, None, []
    for epoch in range(max_epochs):
        started = time.time()
        model.train()
        running, seen = 0.0, 0
        for batch in train_idx[torch.randperm(len(train_idx), device=device)].split(BATCH_SIZE):
            x = to_input(images[batch])
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            if torch.rand(1) < 0.5:
                x = x.flip(-2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits, regression = model(x)
                loss = (F.cross_entropy(logits, classes[batch], weight=class_weights)
                        + REGRESSION_WEIGHT * F.mse_loss(regression, targets[batch]))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(batch)
            seen += len(batch)

        val_probabilities, val_regressions = predict(model, images, val_idx)
        val_loss = epoch_loss(val_probabilities, val_regressions, classes[val_idx], targets[val_idx],
                              class_weights)
        scheduler.step(val_loss)
        history.append({"fold": fold, "epoch": epoch, "train_loss": running / seen, "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - started})
        print(f"fold {fold} epoch {epoch:3d}  train {running / seen:.4f}  val {val_loss:.4f}  "
              f"lr {optimizer.param_groups[0]['lr']:.1e}  {time.time() - started:.0f}s", flush=True)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    torch.save({"model": best_state, "best_epoch": best_epoch, "val_loss": best_loss}, RESULTS / f"fold_{fold}.pt")

    probabilities, regressions = predict(model, images, test_idx)
    baseline_class = int(sensors[sensors.sensor.isin(train_names)].snr_class.mode().iloc[0])
    baseline_log10 = float(sensors[sensors.sensor.isin(train_names)].log10_snr.median())
    scores = score_sensors(manifest.iloc[test_idx.cpu().numpy()], probabilities.numpy(), regressions.numpy())
    scores["fold"] = fold
    scores["baseline_class"] = baseline_class
    scores["baseline_log10_snr"] = baseline_log10
    del model
    torch.cuda.empty_cache()
    return scores, history, best_epoch


def score_sensors(patches, probabilities, regressions):
    """One row per sensor: average its patches' class probabilities and predicted log10 SNR."""
    frame = patches[["sensor", "snr_class", "snr", "log10_snr", "gas_locked"]].reset_index(drop=True)
    columns = [f"p_{name}" for name in CLASS_NAMES]
    frame[columns] = probabilities
    frame["pred_log10_snr"] = regressions
    frame["n_patches"] = 1
    rows = frame.groupby("sensor").agg({"snr_class": "first", "snr": "first", "log10_snr": "first",
                                        "gas_locked": "first", "n_patches": "sum", "pred_log10_snr": "mean",
                                        **{c: "mean" for c in columns}}).reset_index()
    rows["pred_class"] = rows[columns].to_numpy().argmax(1)
    rows["pred_snr"] = 10 ** rows.pred_log10_snr
    return rows


def metrics(rows):
    """Sensor-level scores, plus what a model with no information would get on the same sensors."""
    y, pred = rows.snr_class.to_numpy(), rows.pred_class.to_numpy()
    log_y, log_pred = rows.log10_snr.to_numpy(), rows.pred_log10_snr.to_numpy()
    base_y = rows.baseline_class.to_numpy()
    base_log = rows.baseline_log10_snr.to_numpy()
    return {
        "sensors": len(rows),
        "accuracy": float((y == pred).mean()),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "within_one_class": float((np.abs(y - pred) <= 1).mean()),
        "mae_log10_snr": mean_absolute_error(log_y, log_pred),
        "r2_log10_snr": r2_score(log_y, log_pred),
        "spearman": spearmanr(log_y, log_pred).statistic,
        "mae_snr": mean_absolute_error(rows.snr, rows.pred_snr),
        "median_abs_error_snr": float(np.median(np.abs(rows.snr - rows.pred_snr))),
        "baseline_accuracy": float((y == base_y).mean()),
        "baseline_balanced_accuracy": balanced_accuracy_score(y, base_y),
        "baseline_mae_log10_snr": mean_absolute_error(log_y, base_log),
        "baseline_mae_snr": mean_absolute_error(rows.snr, 10 ** base_log),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    RESULTS.mkdir(exist_ok=True)

    started = time.time()
    images, manifest = load_patches(device)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    print(f"{len(images)} patches on {device} in {time.time() - started:.0f}s", flush=True)

    all_scores, all_history, fold_rows = [], [], []
    for fold in args.folds:
        scores, history, best_epoch = train_fold(fold, images, manifest, sensors, device, args.max_epochs)
        all_scores.append(scores)
        all_history += history
        fold_rows.append({"fold": fold, "best_epoch": best_epoch, **metrics(scores)})
        print(json.dumps(fold_rows[-1], indent=1), flush=True)
        # Rewritten after every fold, so a stopped run keeps its finished folds.
        pd.concat(all_scores).to_csv(RESULTS / "per_sensor_predictions.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(RESULTS / "fold_metrics.csv", index=False)
        pd.DataFrame(all_history).to_csv(RESULTS / "history.csv", index=False)

    pooled = pd.concat(all_scores)
    overall = pd.Series(metrics(pooled), name="pooled_over_folds")
    folds = pd.DataFrame(fold_rows).drop(columns=["fold", "best_epoch"])
    table = pd.concat([overall, folds.mean().rename("fold_mean"), folds.std().rename("fold_sd")], axis=1)
    table.to_csv(RESULTS / "overall_metrics.csv")

    labels = list(range(len(CLASS_NAMES)))
    matrix = confusion_matrix(pooled.snr_class, pooled.pred_class, labels=labels)
    pd.DataFrame(matrix, index=[f"true_{n}" for n in CLASS_NAMES], columns=[f"pred_{n}" for n in CLASS_NAMES]) \
        .to_csv(RESULTS / "confusion_matrix.csv")

    print(table.round(3).to_string())
    print(matrix)
    print(f"finished in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
