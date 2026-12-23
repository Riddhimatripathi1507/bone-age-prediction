"""Measurements used in Stage 2 to decide how X-rays should be padded."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

STRIP = 0.02  # width of the edge strip, as a share of the padded side


def padded_edges(image: np.ndarray) -> np.ndarray:
    """Return the edge pixels that would touch padding when the image is made square."""
    height, width = image.shape
    if height >= width:  # portrait: padding goes on the left and right
        n = max(1, round(width * STRIP))
        strips = image[:, :n], image[:, -n:]
    else:  # landscape: padding goes on the top and bottom
        n = max(1, round(height * STRIP))
        strips = image[:n], image[-n:]
    return np.concatenate([strip.ravel() for strip in strips])


def padding_values(image: np.ndarray) -> dict[str, int]:
    """Three candidate padding brightnesses.

    black       always 0, as in the project guide
    edge        the typical brightness where padding touches the image
    background  the same, but never brighter than the image's own typical pixel,
                so a white film border does not become a large white block
    """
    edge = int(np.median(padded_edges(image)))
    typical = int(np.median(image[::4, ::4]))  # every 4th pixel is enough for a median
    return {"black": 0, "edge": edge, "background": min(edge, typical)}


def pad_to_square(image: np.ndarray, value: int) -> np.ndarray:
    """Centre the image on a square of one brightness. No pixel is resized, so nothing is stretched."""
    height, width = image.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    return cv2.copyMakeBorder(
        image, top, side - height - top, left, side - width - left, cv2.BORDER_CONSTANT, value=int(value)
    )


def measure(path: str) -> dict:
    """Measure one X-ray. `seam_*` is the average brightness jump where padding meets the image."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read {path}")
    edges = padded_edges(image).astype(np.int16)
    low, high = np.percentile(image[::4, ::4], [1, 99])
    record = {"path": path, "contrast": float(high - low)}
    for name, value in padding_values(image).items():
        record[f"pad_{name}"] = value
        record[f"seam_{name}"] = float(np.abs(edges - value).mean())
    return record


def measure_images(paths, workers: int = 4) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(measure, paths)))
