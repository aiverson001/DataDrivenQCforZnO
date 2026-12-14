"""PyTorch dataset of 480x480 SEM patches labelled with sensor SNR class, split at sensor level.

    train = SEMSensorDataset("sem_500x_dataset", split="train")
    test = SEMSensorDataset("sem_500x_dataset", split="test")

Every patch of a sensor stays on one side of the split. Fold `test_fold` is the test set and the
other folds are training, so cross-validation is a loop over test_fold = 0..4.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ("below_LOD", "below_LOQ", "above_LOQ", "good", "ultra_good")


class SEMSensorDataset(Dataset):
    """Yields {"image": float tensor 1x480x480 in [0, 1], "label": tensor, "sensor": str,
    "image_index": int}. A sensor's images are told apart by image_index.

    target: "snr_class" for an integer class label indexing CLASS_NAMES, or a numeric column
        such as "snr" or "log10_snr" for a float label.
    transform: applied to the patch tensor.
    """

    def __init__(self, root, split="train", test_fold=0, target="snr_class", transform=None):
        if split not in ("train", "test", "all"):
            raise ValueError(f"split must be train, test or all, not {split!r}")
        self.root = Path(root)
        self.target = target
        self.transform = transform

        manifest = pd.read_csv(self.root / "manifest.csv")
        if split == "test":
            manifest = manifest[manifest.fold == test_fold]
        elif split == "train":
            manifest = manifest[manifest.fold != test_fold]
        self.manifest = manifest.reset_index(drop=True)

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        with Image.open(self.root / row.patch) as im:
            image = torch.from_numpy(np.array(im, dtype=np.uint8)).unsqueeze(0).float() / 255
        if self.transform is not None:
            image = self.transform(image)
        dtype = torch.long if self.target == "snr_class" else torch.float32
        return {
            "image": image,
            "label": torch.tensor(row[self.target], dtype=dtype),
            "sensor": row.sensor,
            "image_index": int(row.image_index),
        }

    @property
    def sensors(self):
        return sorted(self.manifest.sensor.unique())

    @property
    def class_counts(self):
        """Patches per class, in CLASS_NAMES order, for weighting the loss."""
        counts = self.manifest.snr_class.value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0)
        return torch.tensor(counts.to_numpy())
