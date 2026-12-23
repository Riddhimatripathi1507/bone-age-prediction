import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import preprocess as pp


def circle(height, width):
    image = np.full((height, width), 20, np.uint8)
    cv2.circle(image, (width // 2, height // 2), min(height, width) // 3, 200, -1)
    return image


def test_circle_stays_round_after_full_preprocessing():
    for shape in [(1600, 900), (900, 1600), (1000, 1000), (300, 200)]:
        for stretch in (False, True):
            out, _ = pp.preprocess(circle(*shape), 512, stretch)
            assert out.shape == (512, 512) and out.dtype == np.uint8
            ys, xs = np.nonzero(out > 128)
            assert abs(np.ptp(xs) - np.ptp(ys)) <= 1


def test_stretch_uses_full_range_and_keeps_shape():
    faint = (np.random.default_rng(0).random((400, 300)) * 25 + 40).astype(np.uint8)
    out = pp.stretch_contrast(faint)
    assert out.shape == faint.shape and out.min() == 0 and out.max() == 255
    assert np.array_equal(pp.stretch_contrast(np.full((50, 50), 7, np.uint8)), np.full((50, 50), 7, np.uint8))


def test_split_is_repeatable_balanced_and_complete():
    rng = np.random.default_rng(0)
    labels = pd.DataFrame({"image_id": np.arange(4000), "boneage": rng.integers(1, 229, 4000).astype(float),
                           "male": rng.random(4000) < 0.55})
    a, b = pp.make_split(labels), pp.make_split(labels)
    assert a.equals(b) and len(a) == 4000 and (a["split"] == "tune").sum() == 400
    shares = a.groupby("split")["male"].mean()
    assert abs(shares["train"] - shares["tune"]) < 0.01


def test_cache_matches_single_image_function(tmp_path):
    paths = []
    for i, shape in enumerate([(700, 500), (500, 700)]):
        paths.append(str(tmp_path / f"{i}.png"))
        cv2.imwrite(paths[-1], circle(*shape))
    pads = pp.build_cache(paths, tmp_path / "cache", size=128, workers=2)
    for name, stretch in [("plain", False), ("stretched", True)]:
        cache = np.load(tmp_path / "cache" / f"{name}.npy")
        for i, path in enumerate(paths):
            image, pad = pp.load_and_preprocess(path, 128, stretch)
            assert np.array_equal(cache[i], image) and pads.loc[i, f"pad_{name}"] == pad
