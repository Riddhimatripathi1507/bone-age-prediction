"""Run from the repository root with: python -m pytest tests"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import data as bd

COLUMNS = {"id": "image_id", "boneage": "boneage", "male": "male"}


def test_text_false_becomes_false():
    raw = pd.DataFrame({"id": [1, 2], "boneage": [30, 162], "male": ["FALSE", "TRUE"]})
    assert bd.tidy_labels(raw, COLUMNS)["male"].tolist() == [False, True]


@pytest.mark.parametrize("column,values", [("male", ["yes", "TRUE"]), ("boneage", [30, None]), ("id", [1, 1])])
def test_bad_labels_are_rejected(column, values):
    raw = pd.DataFrame({"id": [1, 2], "boneage": [30, 162], "male": ["FALSE", "TRUE"]})
    raw[column] = values
    with pytest.raises(ValueError):
        bd.tidy_labels(raw, COLUMNS)


def test_missing_image_is_reported():
    labels = pd.DataFrame({"image_id": [1, 2]})
    with pytest.raises(FileNotFoundError, match="2"):
        bd.attach_paths(labels, {1: Path("1.png")})


def test_audit_finds_good_corrupt_flat_and_missing(tmp_path):
    good, corrupt, flat = tmp_path / "1.png", tmp_path / "2.png", tmp_path / "3.png"
    cv2.imwrite(str(good), np.arange(12, dtype=np.uint8).reshape(3, 4))
    corrupt.write_bytes(b"not an image")
    cv2.imwrite(str(flat), np.zeros((3, 4), np.uint8))
    out = bd.audit_images([str(p) for p in (good, corrupt, flat, tmp_path / "4.png")])
    assert out["ok"].tolist() == [True, False, False, False]
    assert (out.loc[0, "width"], out.loc[0, "height"]) == (4, 3)
