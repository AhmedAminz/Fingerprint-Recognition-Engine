"""Compact shared-weight Siamese CNN backbone and metric-learning losses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

InputRepresentation = Literal["enhanced", "normalized", "skeleton"]
LossType = Literal["contrastive", "triplet"]
SimilarityMetric = Literal["cosine", "euclidean"]


@dataclass(frozen=True)
class SiameseConfig:
    """Configuration for Siamese CNN architecture, inputs, training, and similarity."""

    input_representation: InputRepresentation = "enhanced"
    image_size: int = 128
    base_channels: int = 32
    embedding_dim: int = 64
    dropout: float = 0.2
    normalize_embeddings: bool = True
    loss_type: LossType = "contrastive"
    margin: float = 0.5
    similarity_metric: SimilarityMetric = "cosine"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 25
    pairs_per_epoch: int = 400
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConvBlock(nn.Module):
    """Basic Conv2d + BatchNorm + ReLU + optional MaxPool block."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FingerprintEmbeddingCNN(nn.Module):
    """Compact shared-weight CNN mapping a 1-channel fingerprint map to an embedding vector.

    Uses ``AdaptiveAvgPool2d(1)`` so spatial dimensions remain flexible across
    heterogeneous FVC2004 B sensors.
    """

    def __init__(
        self,
        base_channels: int = 32,
        embedding_dim: int = 64,
        dropout: float = 0.2,
        normalize_embeddings: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            ConvBlock(1, c, pool=True),          # /2
            ConvBlock(c, c * 2, pool=True),      # /4
            ConvBlock(c * 2, c * 4, pool=True),  # /8
            ConvBlock(c * 4, c * 4, pool=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c * 4, embedding_dim),
        )
        self.normalize_embeddings = normalize_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat)
        emb = self.head(pooled)
        if self.normalize_embeddings:
            emb = F.normalize(emb, p=2, dim=1)
        return emb


class SiameseNetwork(nn.Module):
    """Twin-branch Siamese wrapper sharing a single ``FingerprintEmbeddingCNN`` backbone."""

    def __init__(self, config: SiameseConfig | None = None) -> None:
        super().__init__()
        self.config = config or SiameseConfig()
        self.encoder = FingerprintEmbeddingCNN(
            base_channels=self.config.base_channels,
            embedding_dim=self.config.embedding_dim,
            dropout=self.config.dropout,
            normalize_embeddings=self.config.normalize_embeddings,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x1), self.encoder(x2)


class ContrastiveLoss(nn.Module):
    """Contrastive loss (Hadsell et al., 2006) operating on Euclidean embedding distance.

    Label convention: ``label = 1`` for genuine (same identity), ``label = 0`` for impostor.
    """

    def __init__(self, margin: float = 0.5) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        dist = F.pairwise_distance(emb1, emb2, p=2, eps=1e-6)
        lbl = label.float()
        pos_loss = lbl * dist.pow(2)
        neg_loss = (1.0 - lbl) * F.relu(self.margin - dist).pow(2)
        return torch.mean(pos_loss + neg_loss)


class TripletLoss(nn.Module):
    """Wrapper around PyTorch ``TripletMarginLoss`` with Euclidean distance."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.criterion = nn.TripletMarginLoss(margin=float(margin), p=2)

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        return self.criterion(anchor, positive, negative)


def embedding_similarity(
    emb1: torch.Tensor | Any,
    emb2: torch.Tensor | Any,
    metric: SimilarityMetric = "cosine",
) -> float:
    """Compute scalar higher-is-better similarity between two 1-D embeddings.

    - ``"cosine"``: cosine similarity mapped to ``[0, 1]`` via ``0.5 * (cos + 1)``.
    - ``"euclidean"``: bounded similarity ``1 / (1 + L2_distance)`` in ``(0, 1]``.

    Note: Returned scores are uncalibrated similarity values, not probabilities.
    """
    t1 = torch.as_tensor(emb1, dtype=torch.float32).reshape(1, -1)
    t2 = torch.as_tensor(emb2, dtype=torch.float32).reshape(1, -1)
    if metric == "cosine":
        cos = float(F.cosine_similarity(t1, t2, dim=1, eps=1e-8).item())
        return float(0.5 * (cos + 1.0))
    if metric == "euclidean":
        dist = float(F.pairwise_distance(t1, t2, p=2, eps=1e-8).item())
        return float(1.0 / (1.0 + dist))
    raise ValueError(f"Unsupported similarity metric {metric!r}. Expected 'cosine' or 'euclidean'.")
