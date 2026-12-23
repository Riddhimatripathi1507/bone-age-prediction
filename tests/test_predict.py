import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import predict as pr
from boneage import preprocess as pp
from boneage import train as tr
from boneage.model import BoneAgeNet


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    config = asdict(tr.Config("x", size=64))
    torch.save({"model": BoneAgeNet(pretrained=False).state_dict(), "config": config,
                "target": {"mean": 127.0, "sd": 41.0}}, tmp_path / "best.pt")
    image = np.random.default_rng(0).integers(0, 255, (300, 200), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "hand.png"), image)
    return tmp_path, pr.BoneAgePredictor(tmp_path / "best.pt", "cpu")


def test_single_file_matches_the_evaluation_path(setup):
    folder, predictor = setup
    pads = pp.build_cache([folder / "hand.png"], folder / "cache", 64)
    table = pd.DataFrame({"image_id": [1], "boneage": [100.0], "male": [True], "row": [0]}).join(pads)
    batch = tr.predict(predictor.model, tr.CachedXrays(folder / "cache", table, "plain", 64), predictor.target, torch.device("cpu"))
    assert abs(predictor.predict(folder / "hand.png", "boy") - batch[0]) < 0.01


def test_bad_inputs_are_refused(setup):
    folder, predictor = setup
    with pytest.raises(ValueError):
        predictor.predict(folder / "hand.png", "unknown")
    with pytest.raises(IOError):
        predictor.predict(folder / "missing.png", "girl")


def test_age_text():
    assert pr.describe(127.4) == "127 months (10 years 7 months)"
