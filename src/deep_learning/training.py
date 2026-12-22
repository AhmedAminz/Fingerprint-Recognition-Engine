"""Reproducible PyTorch training loop for the Siamese fingerprint CNN."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.deep_learning.datasets import (
    PreprocessedSample,
    SiamesePairDataset,
    TripletFingerprintDataset,
)
from src.deep_learning.models import (
    ContrastiveLoss,
    SiameseConfig,
    SiameseNetwork,
    TripletLoss,
)


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class TrainingSummary:
    """Structured summary of a Siamese training run."""

    config: SiameseConfig
    device: str
    epoch_losses: list[float]
    total_train_sec: float
    num_train_samples: int
    num_train_identities: int
    val_auc_history: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "device": self.device,
            "epoch_losses": [round(float(x), 6) for x in self.epoch_losses],
            "val_auc_history": [round(float(x), 5) for x in self.val_auc_history],
            "total_train_sec": round(float(self.total_train_sec), 3),
            "num_train_samples": int(self.num_train_samples),
            "num_train_identities": int(self.num_train_identities),
        }


def _quick_pair_auc(
    model: SiameseNetwork,
    val_samples: Sequence[PreprocessedSample],
    device: torch.device,
    metric: str,
) -> float:
    from sklearn.metrics import roc_auc_score

    from src.deep_learning.inference import compute_similarity_matrix, extract_embeddings

    embs, _ = extract_embeddings(model, val_samples, device=device)
    mat = compute_similarity_matrix(embs, metric=metric)  # type: ignore[arg-type]
    n = len(val_samples)
    y_true: list[int] = []
    y_score: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            y_true.append(1 if val_samples[i].identity_id == val_samples[j].identity_id else 0)
            y_score.append(float(mat[i, j]))
    if len(set(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def train_siamese_model(
    train_samples: Sequence[PreprocessedSample],
    config: SiameseConfig | None = None,
    val_samples: Sequence[PreprocessedSample] | None = None,
    prefer_cuda: bool = True,
) -> tuple[SiameseNetwork, TrainingSummary]:
    """Train a shared-weight Siamese CNN strictly on ``train_samples``.

    Identity leakage guard: if ``val_samples`` is provided, asserts zero identity
    overlap with ``train_samples``.
    """
    cfg = config or SiameseConfig()
    if val_samples:
        overlap = {s.identity_id for s in train_samples} & {s.identity_id for s in val_samples}
        if overlap:
            raise RuntimeError(f"Identity leakage between train and val sets: {overlap}")

    set_reproducible_seed(cfg.seed)
    device = get_device(prefer_cuda=prefer_cuda)
    model = SiameseNetwork(cfg).to(device)

    if cfg.loss_type == "contrastive":
        dataset = SiamesePairDataset(
            train_samples,
            pairs_per_epoch=cfg.pairs_per_epoch,
            augment=True,
            seed=cfg.seed,
        )
        criterion = ContrastiveLoss(margin=cfg.margin)
    elif cfg.loss_type == "triplet":
        dataset = TripletFingerprintDataset(
            train_samples,
            triplets_per_epoch=cfg.pairs_per_epoch,
            augment=True,
            seed=cfg.seed,
        )
        criterion = TripletLoss(margin=cfg.margin)
    else:
        raise ValueError(f"Unsupported loss_type {cfg.loss_type!r}. Expected 'contrastive' or 'triplet'.")

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    epoch_losses: list[float] = []
    val_auc_history: list[float] = []
    t0 = time.perf_counter()

    for epoch in range(cfg.epochs):
        # Reseed dataset deterministically per epoch for fresh pairs/augmentations.
        dataset.rng = np.random.default_rng(cfg.seed + epoch * 997)
        model.train()
        running_loss = 0.0
        batches = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if cfg.loss_type == "contrastive":
                x1, x2, lbl = batch
                x1, x2, lbl = x1.to(device), x2.to(device), lbl.to(device)
                e1, e2 = model(x1, x2)
                loss = criterion(e1, e2, lbl)
            else:
                xa, xp, xn = batch
                xa, xp, xn = xa.to(device), xp.to(device), xn.to(device)
                ea = model.encode(xa)
                ep = model.encode(xp)
                en = model.encode(xn)
                loss = criterion(ea, ep, en)

            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            batches += 1

        epoch_losses.append(running_loss / max(batches, 1))
        if val_samples:
            val_auc_history.append(_quick_pair_auc(model, val_samples, device, cfg.similarity_metric))

    total_sec = time.perf_counter() - t0
    summary = TrainingSummary(
        config=cfg,
        device=str(device),
        epoch_losses=epoch_losses,
        total_train_sec=total_sec,
        num_train_samples=len(train_samples),
        num_train_identities=len({s.identity_id for s in train_samples}),
        val_auc_history=val_auc_history,
    )
    return model, summary
