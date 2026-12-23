import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boneage import train as tr
from boneage.model import BoneAgeNet

CPU = torch.device("cpu")


@pytest.fixture
def tiny(tmp_path):
    """Sixteen small pictures whose brightness follows age, saved like the real cache."""
    rng = np.random.default_rng(0)
    age = np.linspace(20, 220, 16)
    images = np.clip(age[:, None, None] + rng.normal(0, 5, (16, 64, 64)), 0, 255).astype(np.uint8)
    np.save(tmp_path / "plain.npy", images)
    ids = np.arange(16)
    pd.DataFrame({"image_id": ids, "boneage": age, "male": ids % 2 == 0, "split": "train"}).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame({"image_id": ids, "pad_plain": 0, "pad_stretched": 0}).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path, tr.load_table(tmp_path), {"mean": float(age.mean()), "sd": float(age.std())}


def test_output_shape_and_sex_changes_the_answer():
    model = BoneAgeNet(pretrained=False).eval()
    image = torch.rand(2, 3, 64, 64)
    boys, girls = model(image, torch.ones(2)), model(image, torch.zeros(2))
    assert boys.shape == (2,) and not torch.allclose(boys, girls)
    blind = BoneAgeNet(pretrained=False, use_sex=False).eval()
    assert torch.equal(blind(image, torch.ones(2)), blind(image, torch.zeros(2)))


def test_every_parameter_is_trained_once():
    model = BoneAgeNet(pretrained=False)
    grouped = [id(p) for g in model.parameter_groups(1e-4, 1e-3, 0.01) for p in g["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())


def test_learning_rate_rises_then_falls():
    factors = [tr.learning_rate_factor(s, 100, 0.05) for s in range(100)]
    assert factors[0] < factors[4] == 1.0 and factors[-1] < 0.01


def test_stopped_run_resumes_to_the_same_result(tiny):
    folder, table, target = tiny
    config = tr.Config("whole", pretrained=False, size=64, epochs=2, batch=8)
    whole = tr.fit(config, table, table, target, folder, folder / "runs", CPU)
    part = tr.Config("parts", pretrained=False, size=64, epochs=2, batch=8)
    tr.fit(part, table, table, target, folder, folder / "runs", CPU, stop_after_hours=1e-9)
    assert len(pd.read_csv(folder / "runs/parts/history.csv")) == 1
    resumed = tr.fit(part, table, table, target, folder, folder / "runs", CPU)
    assert np.allclose(whole["tune_mae"], resumed["tune_mae"], atol=1e-3)
    assert json.loads((folder / "runs/parts/config.json").read_text())["epochs"] == 2
