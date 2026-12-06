import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import LabeledDataset, eval_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def warmup_cosine(step, total, warmup):
    """Multiplier for LambdaLR: linear warm-up, then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def extract(model, x, y, batch_size=256, workers=2):
    """Deterministic feature extraction (eval mode, eval transform)."""
    dev = device()
    model.eval().to(dev)
    loader = DataLoader(LabeledDataset(x, y, eval_transform()), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=dev.type == "cuda")
    feats = []
    for xb, _ in loader:
        feats.append(model(xb.to(dev, non_blocking=True)).float().cpu())
    return torch.cat(feats).numpy(), np.asarray(y)


def knn_accuracy(f_train, y_train, f_test, y_test, k=20):
    """Quick cosine k-NN (majority vote) used as a collapse check during training."""
    a = F.normalize(torch.as_tensor(f_train), dim=1)
    b = F.normalize(torch.as_tensor(f_test), dim=1)
    yt = torch.as_tensor(y_train)
    n_cls = int(yt.max()) + 1
    correct = 0
    for i in range(0, len(b), 1024):
        idx = (b[i:i + 1024] @ a.T).topk(k, dim=1).indices
        votes = F.one_hot(yt[idx], n_cls).sum(1)
        correct += (votes.argmax(1).numpy() == np.asarray(y_test[i:i + 1024])).sum()
    return correct / len(b)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
