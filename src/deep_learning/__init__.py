"""PyTorch Siamese CNN deep learning engine consuming shared preprocessing outputs."""

from src.deep_learning.datasets import (
    PreprocessedSample,
    SiamesePairDataset,
    TripletFingerprintDataset,
    format_shared_output_for_cnn,
    load_samples_from_cache,
    split_by_identity,
)
from src.deep_learning.inference import (
    compute_similarity_matrix,
    extract_embeddings,
    identify_embedding,
    verify_embedding,
)
from src.deep_learning.models import (
    ContrastiveLoss,
    FingerprintEmbeddingCNN,
    SiameseConfig,
    SiameseNetwork,
    TripletLoss,
    embedding_similarity,
)
from src.deep_learning.training import (
    TrainingSummary,
    get_device,
    set_reproducible_seed,
    train_siamese_model,
)

__all__ = [
    "ContrastiveLoss",
    "FingerprintEmbeddingCNN",
    "PreprocessedSample",
    "SiameseConfig",
    "SiameseNetwork",
    "SiamesePairDataset",
    "TrainingSummary",
    "TripletFingerprintDataset",
    "TripletLoss",
    "compute_similarity_matrix",
    "embedding_similarity",
    "extract_embeddings",
    "format_shared_output_for_cnn",
    "get_device",
    "identify_embedding",
    "load_samples_from_cache",
    "set_reproducible_seed",
    "split_by_identity",
    "train_siamese_model",
    "verify_embedding",
]
