"""Paired splits, train-only deficit estimates and held-out evaluation."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from . import datasets, metrics

RECIPES = json.loads(Path(__file__).with_name("recipes.json").read_text())
METRICS = ("Accuracy", "Macro-F1", "Hete-F1", "Balanced-Acc")


def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_groups(c, nc):
    """Estimate local homophily from labeled edges only. Unobserved edges count toward degree only."""
    tr = c.train_mask
    src, dst = c.edge_index
    mask = tr[src] & tr[dst]
    i, j = src[mask], dst[mask]
    n = c.num_nodes
    same = (c.y[i] == c.y[j]).float()
    counts = torch.bincount(j, minlength=n).float()
    # A weak empirical prior prevents the no-labeled-neighbor case from implying heterophily.
    prior = (same.sum() + 1.0) / (len(j) + 2.0)
    phi = (torch.bincount(j, weights=same, minlength=n) + prior) / (counts + 1.0)
    c.node_degree = torch.bincount(dst, minlength=n).float()
    c.homophily = phi
    c.is_hete = (phi <= 0.5).long()
    freq = torch.bincount(c.y[tr], minlength=nc).float()
    minority = (freq[freq > 0].min() / freq.clamp_min(1.0)).clamp_max(1.0)
    w = torch.zeros_like(phi)
    w[tr] = (1 - phi[tr]) * (1 - torch.exp(-c.node_degree[tr] / 3)) * minority[c.y[tr]]
    c.weakness_score = w
    pos = w[w > 0]
    c.is_deficit = (w > (pos.quantile(0.5) if len(pos) else 0.0)).long()


def isolate(c, nc):
    train = c.clone()
    train.y[train.test_mask] = -1
    train_groups(train, nc)
    return train


def prepare_split(ds, seed):
    data, nc, nf = datasets.load_dataset(ds)
    data = datasets.assign_node_groups(data)
    reseed(seed)
    data = datasets.make_splits(data, RECIPES[ds]["split"], seed)
    raw = datasets.louvain_partition(data, 5, seed, num_classes=nc)
    if len(raw) != 5:
        raise ValueError("Expected five Louvain clients")
    h = hashlib.sha256()
    for c in raw:
        masks = (c.train_mask, c.val_mask, c.test_mask)
        if (
            not all(m.any() for m in masks)
            or not (torch.stack(masks).sum(0) == 1).all()
        ):
            raise ValueError(
                "Expected a nonempty, disjoint train/validation/test partition"
            )
        for t in (c.global_idx, c.train_mask, c.val_mask, c.test_mask):
            h.update(t.numpy().tobytes())
    clients = [isolate(c, nc) for c in raw]
    for c, r in zip(clients, raw):
        c.x = r.x  # immutable, local graph features
    return clients, raw, nc, nf, h.hexdigest()


def measure(original, z, nc):
    pred = torch.cat([p[c.test_mask].argmax(1) for c, p in zip(original, z)])
    y = torch.cat([c.y[c.test_mask] for c in original])
    group = torch.cat([c.is_hete[c.test_mask] for c in original])
    return dict(
        zip(
            METRICS,
            [
                float((pred == y).float().mean()),
                float(metrics.macro_f1(pred, y, nc)),
                float(metrics.hete_f1(pred, y, group, nc)),
                float(metrics.balanced_accuracy(pred, y, nc)),
            ],
        )
    )
