"""Unit tests for the PyTorch Siamese CNN engine and leakage guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.classical.recognition_models import UNKNOWN_IDENTITY
from src.deep_learning import (
    ContrastiveLoss,
    PreprocessedSample,
    SiameseConfig,
    SiameseNetwork,
    TripletLoss,
    compute_similarity_matrix,
    embedding_similarity,
    extract_embeddings,
    format_shared_output_for_cnn,
    identify_embedding,
    split_by_identity,
    train_siamese_model,
    verify_embedding,
)
from src.evaluation import evaluate_score_matrix_protocol


def _synthetic_samples(num_ids: int = 4, imps_per_id: int = 4, size: int = 32) -> list[PreprocessedSample]:
    rng = np.random.default_rng(7)
    samples: list[PreprocessedSample] = []
    for f in range(num_ids):
        # Distinct spatial frequency pattern per synthetic identity
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        angle = f * np.pi / max(num_ids, 1)
        base = 0.5 + 0.4 * np.cos(2.0 * np.pi * (x * np.cos(angle) + y * np.sin(angle)) / 6.0)
        for imp in range(1, imps_per_id + 1):
            noisy = np.clip(base + rng.normal(0.0, 0.05, size=(size, size)), 0.0, 1.0).astype(np.float32)
            samples.append(
                PreprocessedSample(
                    record_id=f"DB1_B/{101 + f}_{imp}.tif",
                    database_name="DB1_B",
                    identity_id=f"DB1_B/{101 + f}",
                    impression_id=imp,
                    image=noisy,
                )
            )
    return samples


def test_siamese_forward_and_losses() -> None:
    cfg = SiameseConfig(base_channels=8, embedding_dim=16, normalize_embeddings=True)
    net = SiameseNetwork(cfg)
    x1 = torch.randn(4, 1, 32, 32)
    x2 = torch.randn(4, 1, 32, 32)
    e1, e2 = net(x1, x2)
    assert e1.shape == (4, 16)
    assert e2.shape == (4, 16)
    assert torch.allclose(torch.norm(e1, p=2, dim=1), torch.ones(4), atol=1e-4)

    # Identical embeddings yield zero contrastive loss for positive label.
    c_loss = ContrastiveLoss(margin=0.5)
    same = torch.tensor([[1.0, 0.0]])
    opp = torch.tensor([[-1.0, 0.0]])
    assert float(c_loss(same, same, torch.tensor([1.0])).item()) < 1e-6
    assert float(c_loss(same, opp, torch.tensor([1.0])).item()) > 1.0

    # Easy triplet yields zero triplet loss.
    t_loss = TripletLoss(margin=0.3)
    assert float(t_loss(same, same, opp).item()) < 1e-6

    assert np.isclose(embedding_similarity(same, same, "cosine"), 1.0)
    assert np.isclose(embedding_similarity(same, opp, "cosine"), 0.0)
    assert np.isclose(embedding_similarity(same, same, "euclidean"), 1.0)
    assert embedding_similarity(same, opp, "euclidean") < 0.5
    with pytest.raises(ValueError, match="Unsupported similarity metric"):
        embedding_similarity(same, same, "manhattan")  # type: ignore[arg-type]


def test_format_shared_output_representations() -> None:
    arrays = {
        "roi_mask": np.ones((40, 40), dtype=np.uint8),
        "enhanced": np.random.default_rng(0).normal(0, 1, (40, 40)).astype(np.float32),
        "normalized": np.full((40, 40), 100.0, dtype=np.float32),
        "skeleton": np.zeros((40, 40), dtype=np.uint8),
    }
    arrays["skeleton"][10:30, 20] = 1
    for rep in ("enhanced", "normalized", "skeleton"):
        out = format_shared_output_for_cnn(arrays, representation=rep, image_size=32)  # type: ignore[arg-type]
        assert out.shape == (32, 32)
        assert out.dtype == np.float32
        assert np.all((out >= 0.0) & (out <= 1.0))
    with pytest.raises(ValueError, match="Unsupported representation"):
        format_shared_output_for_cnn(arrays, representation="raw")  # type: ignore[arg-type]


def test_split_by_identity_and_trainer_leakage_guard() -> None:
    samples = _synthetic_samples(num_ids=4, imps_per_id=4)
    train_s, test_s = split_by_identity(samples, test_identities=["DB1_B/103", "DB1_B/104"])
    assert {s.identity_id for s in train_s} == {"DB1_B/101", "DB1_B/102"}
    assert {s.identity_id for s in test_s} == {"DB1_B/103", "DB1_B/104"}

    cfg = SiameseConfig(base_channels=8, embedding_dim=16, epochs=1, pairs_per_epoch=8, batch_size=4)
    with pytest.raises(RuntimeError, match="Identity leakage"):
        train_siamese_model(train_s, config=cfg, val_samples=train_s[:2], prefer_cuda=False)


@pytest.mark.parametrize("loss_type", ["contrastive", "triplet"])
def test_train_infer_verify_identify_and_eval_integration(loss_type: str) -> None:
    samples = _synthetic_samples(num_ids=6, imps_per_id=8, size=32)
    train_s, test_s = split_by_identity(samples, test_identities=["DB1_B/105", "DB1_B/106"])
    cfg = SiameseConfig(
        image_size=32,
        base_channels=8,
        embedding_dim=16,
        loss_type=loss_type,  # type: ignore[arg-type]
        epochs=2,
        pairs_per_epoch=16,
        batch_size=8,
    )
    model, summary = train_siamese_model(train_s, config=cfg, val_samples=test_s, prefer_cuda=False)
    assert len(summary.epoch_losses) == 2
    assert len(summary.val_auc_history) == 2

    embs, infer_ms = extract_embeddings(model, test_s, device="cpu")
    assert embs.shape == (len(test_s), 16)
    assert infer_ms >= 0.0

    mat = compute_similarity_matrix(embs, metric="cosine")
    assert mat.shape == (len(test_s), len(test_s))
    assert np.allclose(np.diag(mat), 1.0, atol=1e-4)

    idents = [s.identity_id for s in test_s]
    imps = [s.impression_id for s in test_s]
    ev = evaluate_score_matrix_protocol(mat, idents, imps, (1, 2, 3, 4), (5, 6, 7, 8), unknown_holdout_size=1)
    assert 0.0 <= ev["verification_pairwise"].roc_auc <= 1.0

    vr = verify_embedding(embs[0], idents[0], embs[1:], idents[1:], threshold=0.0)
    assert vr["accepted"] is True
    ir_unk = identify_embedding(embs[0], embs[1:], idents[1:], mode="open_set", threshold=1.01)
    assert ir_unk["predicted_identity"] == UNKNOWN_IDENTITY
    assert ir_unk["is_unknown"] is True
