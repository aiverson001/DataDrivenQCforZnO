"""ImageNet ViT-B/16 on the SNR>20 split, sensor level.

    python explore_vit.py

Fixed ViT embeddings join the earlier feature sets under repeated CV and a best-of-all permutation
null. The ViT is then fine-tuned end to end on the dataset's five folds with the explore_cnn.py loop.
Output: cnn_results/explore/vit_results.csv, vit_finetune_predictions.csv, vit_features.npz.
"""
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

import explore_cnn
import train_cnn
from explore_binary import PERMUTATIONS, best_null_auc, repeated_scores
from explore_features import (DATASET, IMAGENET_MEAN, IMAGENET_STD, OUT, SEED, Patches, WholeImages,
                              sensor_means)

warnings.filterwarnings("ignore")

BINARY_NAMES = ("SNR_le_20", "SNR_gt_20")
VIT_SIZE = 224
LEARNING_RATE = 3e-5


class ViTDual(nn.Module):
    """ViT-B/16 with classifier and regressor heads. Larger inputs are centre-cropped for scoring."""

    def __init__(self, num_classes):
        super().__init__()
        self.vit = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        self.vit.heads = nn.Identity()
        self.dropout = nn.Dropout(0.5)
        self.fcC = nn.Linear(768, num_classes)
        self.fcR = nn.Linear(768, 1)

    def forward(self, x):
        offset = (x.shape[-1] - VIT_SIZE) // 2
        out = self.dropout(self.vit(x[..., offset:offset + VIT_SIZE, offset:offset + VIT_SIZE]))
        return self.fcC(out), self.fcR(out).squeeze(1)


@torch.no_grad()
def vit_embed(dataset, batch_size):
    model = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads = nn.Identity()
    model = model.cuda().eval()
    mean, std = IMAGENET_MEAN.cuda(), IMAGENET_STD.cuda()
    parts = []
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=8):
        batch = F.interpolate(batch.cuda(), size=(VIT_SIZE, VIT_SIZE), mode="area")
        with torch.autocast("cuda"):
            parts.append(model((batch.repeat(1, 3, 1, 1) - mean) / std).float().cpu())
    return torch.cat(parts).numpy()


def vit_features(manifest, order):
    cache = OUT / "vit_features.npz"
    if cache.exists():
        return dict(np.load(cache))
    patches = sensor_means(vit_embed(Patches(manifest), 128), manifest.sensor, order)
    whole = WholeImages(manifest)
    owners = [group.sensor.iloc[0] for group in whole.groups]
    images = sensor_means(vit_embed(whole, 64), owners, order)
    np.savez(cache, vit_patch=patches, vit_whole=images)
    return {"vit_patch": patches, "vit_whole": images}


def main():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    manifest = pd.read_csv(DATASET / "manifest.csv")
    y = (sensors.snr_class.to_numpy() >= 3).astype(int)
    assert (y == (sensors.snr_rounded.to_numpy() > 20)).all()
    print(f"SNR<=20 {(y == 0).sum()} sensors, SNR>20 {(y == 1).sum()}", flush=True)

    features = dict(np.load(OUT / "sensor_features.npz")) | vit_features(manifest, sensors.sensor.to_numpy())
    rows = []
    for name, X in features.items():
        auc, balanced = repeated_scores(X, y)
        rows.append({"model": name, "auc": auc, "balanced_accuracy": balanced})
        print(rows[-1], flush=True)

    null = np.array(Parallel(n_jobs=12)(delayed(best_null_auc)(features, y, SEED + i)
                                        for i in range(PERMUTATIONS)))
    best = max(row["auc"] for row in rows)
    p = (1 + (null >= best).sum()) / (PERMUTATIONS + 1)
    print(f"best AUC {best:.3f}; null of best-of-{len(features)}: mean {null.mean():.3f}, "
          f"95th pct {np.percentile(null, 95):.3f}, p {p:.3f}", flush=True)
    rows.append({"model": "null of best fixed-feature set", "auc": null.mean(), "p_best": p})

    # Fine-tune with the explore_cnn.py loop; validation sensors stay stratified on the five classes.
    explore_cnn.CLASS_NAMES = BINARY_NAMES
    train_cnn.CLASS_NAMES = BINARY_NAMES
    explore_cnn.CROP = VIT_SIZE
    explore_cnn.VARIANTS = {"vit_finetune": (lambda: ViTDual(len(BINARY_NAMES)), LEARNING_RATE)}
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    images, patch_table = train_cnn.load_patches(device)
    images = torch.cat([F.avg_pool2d(b.float(), 2).round().to(torch.uint8) for b in images.split(256)])
    torch.cuda.empty_cache()
    patch_table = patch_table.assign(snr_class=(patch_table.snr_class >= 3).astype(int))

    scores = []
    for fold in range(5):
        result, _, best_epoch = explore_cnn.train_fold("vit_finetune", fold, images, patch_table, sensors, device)
        scores.append(result)
        print(f"vit_finetune fold {fold}: best epoch {best_epoch}, "
              f"accuracy {(result.snr_class == result.pred_class).mean():.3f}", flush=True)
    pooled = pd.concat(scores)
    pooled.to_csv(OUT / "vit_finetune_predictions.csv", index=False)
    rows.append({"model": "ViT-B/16 fine-tuned", "auc": roc_auc_score(pooled.snr_class, pooled.p_SNR_gt_20),
                 "balanced_accuracy": balanced_accuracy_score(pooled.snr_class, pooled.pred_class),
                 "accuracy": (pooled.snr_class == pooled.pred_class).mean()})
    print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "vit_results.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
