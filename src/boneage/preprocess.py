"""Turn full-size X-rays into square images without ever stretching a hand."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from boneage.explore import pad_to_square, padding_values

AGE_EDGES = [0, 24, 60, 96, 132, 168, 204, 240]


def stretch_contrast(image: np.ndarray) -> np.ndarray:
    """Spread the middle 98% of brightness values over 0-255. Changes brightness, never shape."""
    low, high = np.percentile(image[::4, ::4], [1, 99])
    if high - low < 1:
        return image.copy()
    scaled = (image.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).round().astype(np.uint8)


def preprocess(image: np.ndarray, size: int = 512, stretch: bool = False) -> tuple[np.ndarray, int]:
    """Optional contrast stretch, then pad to a square, then shrink. Returns the image and pad value."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit grayscale image, got {image.dtype} with shape {image.shape}")
    if stretch:
        image = stretch_contrast(image)
    value = padding_values(image)["background"]
    square = pad_to_square(image, value)
    method = cv2.INTER_AREA if square.shape[0] >= size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=method), value


def load_and_preprocess(path: str, size: int = 512, stretch: bool = False) -> tuple[np.ndarray, int]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read {path}")
    return preprocess(image, size, stretch)


def make_split(labels: pd.DataFrame, tune_share: float = 0.10, seed: int = 42) -> pd.DataFrame:
    """Mark each training image as train or tune, balanced by sex and age band."""
    band = pd.cut(labels["boneage"], AGE_EDGES, labels=False)
    group = labels["male"].astype(int).astype(str) + "_" + band.astype(str)
    _, tune_ids = train_test_split(labels["image_id"], test_size=tune_share, random_state=seed, stratify=group)
    out = labels[["image_id", "boneage", "male"]].copy()
    out["split"] = np.where(out["image_id"].isin(tune_ids), "tune", "train")
    return out


def build_cache(paths, folder: Path, size: int = 512, workers: int = 4) -> pd.DataFrame:
    """Write plain.npy and stretched.npy, each with one row per path. Returns the pad values."""
    paths = list(paths)
    shape = (len(paths), size, size)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=np.uint8, shape=shape)
             for name in ("plain", "stretched")}

    def one(i: int) -> dict:
        image = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise IOError(f"Could not read {paths[i]}")
        files["plain"][i], plain_pad = preprocess(image, size, stretch=False)
        files["stretched"][i], stretched_pad = preprocess(image, size, stretch=True)
        return {"pad_plain": plain_pad, "pad_stretched": stretched_pad}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pads = pd.DataFrame(list(pool.map(one, range(len(paths)))))
    for array in files.values():
        array.flush()
    return pads
