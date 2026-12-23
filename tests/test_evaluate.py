import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import evaluate as ev
from boneage.model import BoneAgeNet
from boneage.train import Config


def test_scores_match_hand_calculation():
    frame = pd.DataFrame({"boneage": [100.0, 100, 100, 100], "predicted": [100.0, 110, 80, 130]})
    result = ev.score(frame)
    assert result["MAE"] == 15 and result["Bias"] == 5 and result["Median error"] == 15
    assert result["Within 12 months"] == 0.5 and result["Over 24 months"] == 0.25
    assert np.isclose(result["RMSE"], np.sqrt((0 + 100 + 400 + 900) / 4))
    assert result["95% low"] <= result["MAE"] <= result["95% high"]


def test_groups_cover_every_image():
    frame = pd.DataFrame({"boneage": np.arange(10.0), "predicted": np.arange(10.0) + 1, "sex": ["Boys", "Girls"] * 5})
    table = ev.score_groups(frame, "sex")
    assert table["Images"].sum() == 10 and (table["MAE"] == 1).all()


def test_saved_model_gives_the_same_answer(tmp_path):
    for use_sex in (True, False):
        model = BoneAgeNet(pretrained=False, use_sex=use_sex).eval()
        config = asdict(Config("x", use_sex=use_sex))
        torch.save({"model": model.state_dict(), "config": config, "target": {"mean": 1.0, "sd": 2.0}}, tmp_path / "best.pt")
        loaded, saved = ev.load_model(tmp_path / "best.pt", torch.device("cpu"))
        image, male = torch.rand(2, 3, 64, 64), torch.tensor([1.0, 0.0])
        assert torch.allclose(model(image, male), loaded(image, male)) and saved["target"]["sd"] == 2.0


def test_attention_map_has_image_size_and_leaves_the_model_unchanged():
    model = BoneAgeNet(pretrained=False).eval()
    heat = ev.attention_map(model, torch.rand(1, 1, 64, 64), torch.ones(1))
    assert heat.shape == (64, 64) and heat.min() >= 0 and heat.max() <= 1.0001
    assert not model.backbone.layer4._forward_hooks and all(p.grad is None for p in model.parameters())
