"""Shared-preprocessing dataset and identity-disjoint pair/triplet samplers.

Consumes **only** intermediate arrays produced by ``src/preprocessing/``
(``enhanced``, ``normalized``, or ``skeleton``). Does not perform any separate
fingerprint enhancement or filtering.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset

from src.deep_learning.models import InputRepresentation
from src.preprocessing import enhanced_to_uint8, load_cached_preprocessing
from src.storage import load_csv


@dataclass(frozen=True)
class PreprocessedSample:
    """Single fingerprint tensor input derived from shared preprocessing outputs."""

    record_id: str
    database_name: str
    identity_id: str
    impression_id: int
    image: np.ndarray  # float32 in [0, 1], shape (image_size, image_size)


def format_shared_output_for_cnn(
    arrays: dict[str, np.ndarray],
    representation: InputRepresentation = "enhanced",
    image_size: int = 128,
    crop_to_roi: bool = True,
    padding_px: int = 6,
) -> np.ndarray:
    """Convert a shared preprocessing output array into a normalized ``(H, W)`` float32 tensor.

    Uses the shared ``roi_mask`` bounding box solely for framing before resizing;
    no separate enhancement, filtering, or binarization is performed.
    """
    if representation not in {"enhanced", "normalized", "skeleton"}:
        raise ValueError(
            f"Unsupported representation {representation!r}. "
            "Expected 'enhanced', 'normalized', or 'skeleton'."
        )

    roi = arrays["roi_mask"] > 0
    if representation == "enhanced":
        img_u8 = enhanced_to_uint8(arrays["enhanced"], roi_mask=roi)
    elif representation == "normalized":
        arr = arrays["normalized"].astype(np.float32)
        if np.any(roi):
            vals = arr[roi]
            lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
            scaled = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            img_u8 = np.where(roi, scaled * 255.0, 0.0).astype(np.uint8)
        else:
            img_u8 = np.zeros_like(arr, dtype=np.uint8)
    else:  # skeleton
        img_u8 = (arrays["skeleton"] > 0).astype(np.uint8) * 255

    if crop_to_roi and np.any(roi):
        ys, xs = np.nonzero(roi)
        h, w = img_u8.shape
        y0 = max(0, int(ys.min()) - padding_px)
        y1 = min(h, int(ys.max()) + 1 + padding_px)
        x0 = max(0, int(xs.min()) - padding_px)
        x1 = min(w, int(xs.max()) + 1 + padding_px)
        img_u8 = img_u8[y0:y1, x0:x1]

    pil_img = Image.fromarray(img_u8, mode="L").resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )
    out = np.asarray(pil_img, dtype=np.float32) / 255.0
    return out


def load_samples_from_cache(
    manifest_path: Path | str = "data/manifests/fvc2004_manifest.csv",
    cache_dir: Path | str = "data/processed",
    preprocessing_config_name: str = "default_hwj_v1",
    databases: Sequence[str] = ("DB1_B", "DB2_B", "DB3_B"),
    representation: InputRepresentation = "enhanced",
    image_size: int = 128,
) -> list[PreprocessedSample]:
    """Load formatted CNN samples from the shared preprocessing cache."""
    db_set = set(databases)
    rows = load_csv(manifest_path)
    samples: list[PreprocessedSample] = []
    for row in rows:
        db = row["database_name"]
        if db not in db_set:
            continue
        rid = row["record_id"]
        arrays, _ = load_cached_preprocessing(
            record_id=rid,
            config_name=preprocessing_config_name,
            cache_dir=cache_dir,
        )
        img = format_shared_output_for_cnn(
            arrays=arrays,
            representation=representation,
            image_size=image_size,
        )
        samples.append(
            PreprocessedSample(
                record_id=rid,
                database_name=db,
                identity_id=row["identity_id"],
                impression_id=int(row["impression_id"]),
                image=img,
            )
        )
    return samples


def split_by_identity(
    samples: Sequence[PreprocessedSample],
    test_identities: Sequence[str],
) -> tuple[list[PreprocessedSample], list[PreprocessedSample]]:
    """Split samples strictly at the identity level (zero identity leakage)."""
    test_set = set(test_identities)
    train_samples = [s for s in samples if s.identity_id not in test_set]
    test_samples = [s for s in samples if s.identity_id in test_set]
    overlap = {s.identity_id for s in train_samples} & {s.identity_id for s in test_samples}
    if overlap:
        raise RuntimeError(f"Identity leakage detected across train/test splits: {overlap}")
    if not train_samples or not test_samples:
        raise ValueError("Both train and test identity splits must be non-empty.")
    return train_samples, test_samples


def _augment_fingerprint(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild geometry & sensor-noise augmentation during training only."""
    angle = float(rng.uniform(-15.0, 15.0))
    dy = float(rng.uniform(-6.0, 6.0))
    dx = float(rng.uniform(-6.0, 6.0))
    aug = ndimage.rotate(img, angle=angle, reshape=False, order=1, mode="constant", cval=0.0)
    aug = ndimage.shift(aug, shift=(dy, dx), order=1, mode="constant", cval=0.0)
    if rng.random() < 0.5:
        noise = rng.normal(0.0, 0.03, size=aug.shape).astype(np.float32)
        aug = aug + noise
    return np.clip(aug, 0.0, 1.0).astype(np.float32)


class SiamesePairDataset(Dataset):
    """Balanced genuine/impostor pair dataset sampled strictly from ``samples``."""

    def __init__(
        self,
        samples: Sequence[PreprocessedSample],
        pairs_per_epoch: int = 400,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.pairs_per_epoch = int(pairs_per_epoch)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.by_id: dict[str, list[int]] = defaultdict(list)
        for idx, s in enumerate(self.samples):
            self.by_id[s.identity_id].append(idx)
        self.identities = sorted(k for k, v in self.by_id.items() if len(v) >= 2)
        if len(self.identities) < 2:
            raise ValueError("Need at least 2 identities with >= 2 impressions for pair sampling.")

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_genuine = (index % 2) == 0
        if is_genuine:
            ident = self.identities[int(self.rng.integers(len(self.identities)))]
            i1, i2 = self.rng.choice(self.by_id[ident], size=2, replace=False)
            label = 1.0
        else:
            id1, id2 = self.rng.choice(self.identities, size=2, replace=False)
            i1 = int(self.rng.choice(self.by_id[str(id1)]))
            i2 = int(self.rng.choice(self.by_id[str(id2)]))
            label = 0.0

        img1 = self.samples[int(i1)].image
        img2 = self.samples[int(i2)].image
        if self.augment:
            img1 = _augment_fingerprint(img1, self.rng)
            img2 = _augment_fingerprint(img2, self.rng)

        t1 = torch.from_numpy(img1[None, ...].copy())
        t2 = torch.from_numpy(img2[None, ...].copy())
        lbl = torch.tensor(label, dtype=torch.float32)
        return t1, t2, lbl


class TripletFingerprintDataset(Dataset):
    """Anchor/positive/negative triplet dataset sampled strictly from ``samples``."""

    def __init__(
        self,
        samples: Sequence[PreprocessedSample],
        triplets_per_epoch: int = 400,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.triplets_per_epoch = int(triplets_per_epoch)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.by_id: dict[str, list[int]] = defaultdict(list)
        for idx, s in enumerate(self.samples):
            self.by_id[s.identity_id].append(idx)
        self.identities = sorted(k for k, v in self.by_id.items() if len(v) >= 2)
        if len(self.identities) < 2:
            raise ValueError("Need at least 2 identities with >= 2 impressions for triplet sampling.")

    def __len__(self) -> int:
        return self.triplets_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del index
        pos_id, neg_id = self.rng.choice(self.identities, size=2, replace=False)
        ia, ip = self.rng.choice(self.by_id[str(pos_id)], size=2, replace=False)
        ineg = int(self.rng.choice(self.by_id[str(neg_id)]))

        a_img = self.samples[int(ia)].image
        p_img = self.samples[int(ip)].image
        n_img = self.samples[int(ineg)].image
        if self.augment:
            a_img = _augment_fingerprint(a_img, self.rng)
            p_img = _augment_fingerprint(p_img, self.rng)
            n_img = _augment_fingerprint(n_img, self.rng)

        return (
            torch.from_numpy(a_img[None, ...].copy()),
            torch.from_numpy(p_img[None, ...].copy()),
            torch.from_numpy(n_img[None, ...].copy()),
        )
