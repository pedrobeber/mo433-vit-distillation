"""Datasets, splits, labeled subsets and the two transform pipelines.

Every image is kept in memory as a uint8 NHWC array, cached once per dataset in
<data_root>/<dataset>_arrays.npz, so that the data loader only has to augment.
"""
import os
import pickle

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

# ImageNet statistics: used for the students and also expected by the DINO teacher.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RES = 96                       # student input resolution (both datasets)
FRACS = [0.01, 0.10, 0.50, 1.00]
N_DRAWS = 3
N_UNLABELED_STL = 20_000        # fixed subset of the 100k STL-10 unlabeled split
EUROSAT_TEST, EUROSAT_LABELED = 5_400, 5_000
BICUBIC = T.InterpolationMode.BICUBIC

CLASS_NAMES = {
    "stl10": ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"],
    "eurosat": ["AnnualCrop", "Forest", "HerbaceousVeg.", "Highway", "Industrial",
                "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"],
}


# --------------------------------------------------------------------------- transforms
def train_transform(res=RES):
    """Strong augmentation, VICReg style, written with torchvision.
    Shared by row B (two views) and row C (one view)."""
    return T.Compose([
        T.RandomResizedCrop(res, scale=(0.2, 1.0), interpolation=BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(res=RES):
    """Deterministic: resize, center crop, normalize. Used for every feature extraction."""
    return T.Compose([
        T.Resize(res, interpolation=BICUBIC),
        T.CenterCrop(res),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# --------------------------------------------------------------------------- arrays
def _load_stl10(root):
    from torchvision.datasets import STL10
    tr = STL10(root, split="train", download=True)
    te = STL10(root, split="test", download=True)
    un = STL10(root, split="unlabeled", download=True)
    nhwc = lambda d: np.ascontiguousarray(d.transpose(0, 2, 3, 1))
    rng = np.random.default_rng(0)
    sub = np.sort(rng.permutation(len(un.data))[:N_UNLABELED_STL])
    x_unlab = nhwc(un.data[sub])
    del un
    return dict(x_unlab=x_unlab,
                x_train=nhwc(tr.data), y_train=tr.labels.astype(np.int64),
                x_test=nhwc(te.data), y_test=te.labels.astype(np.int64))


def _load_eurosat(root):
    """EuroSAT RGB has no official split: we draw one fixed, stratified, disjoint split:
    5,400 test (20%), 5,000 labeled train, and the remaining 16,600 as unlabeled."""
    from torchvision.datasets import EuroSAT
    ds = EuroSAT(root, download=True)
    x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p, _ in ds.samples])
    y = np.asarray(ds.targets, dtype=np.int64)
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=EUROSAT_TEST, stratify=y, random_state=0)
    unlab, train = train_test_split(rest, test_size=EUROSAT_LABELED, stratify=y[rest], random_state=0)
    return dict(x_unlab=x[unlab], x_train=x[train], y_train=y[train],
                x_test=x[test], y_test=y[test])


def load_arrays(dataset, root):
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, f"{dataset}_arrays.npz")
    if os.path.exists(cache):
        with np.load(cache) as f:
            return {k: f[k] for k in f.files}
    out = {"stl10": _load_stl10, "eurosat": _load_eurosat}[dataset](root)
    np.savez(cache, **out)
    return out


def unlabeled_subset(x_unlab, frac):
    """Fraction of the unlabeled set used for pretraining/distillation (ablation: 0.5).
    The 50% subset is a fixed, nested half of the full set."""
    if frac >= 1.0:
        return x_unlab
    perm = np.random.default_rng(1).permutation(len(x_unlab))
    return x_unlab[np.sort(perm[: int(round(frac * len(x_unlab)))])]


# --------------------------------------------------------------------------- labeled subsets
def label_subsets(dataset, root, y_train):
    """Stratified labeled subsets, generated once and saved (project spec, Sec. 3.1)."""
    path = os.path.join(root, f"{dataset}_label_subsets.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    subsets = {}
    for frac in FRACS:
        for draw in range(N_DRAWS):
            if frac == 1.0:
                subsets[(frac, draw)] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(np.arange(len(y_train)), train_size=frac,
                                          stratify=y_train, random_state=draw)
                subsets[(frac, draw)] = np.sort(idx)
    with open(path, "wb") as f:
        pickle.dump(subsets, f)
    return subsets


# --------------------------------------------------------------------------- torch datasets
class UnlabeledDataset(Dataset):
    """Returns only augmented views: the loader never sees labels."""

    def __init__(self, x, transform, n_views=1):
        self.x, self.transform, self.n_views = x, transform, n_views

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        if self.n_views == 1:
            return self.transform(img)
        return tuple(self.transform(img) for _ in range(self.n_views))


class LabeledDataset(Dataset):
    def __init__(self, x, y, transform):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.x[i])), int(self.y[i])


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    import random
    random.seed(s)
