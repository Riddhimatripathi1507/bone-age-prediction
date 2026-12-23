"""Score predictions in months, with honest uncertainty, and show where the model looks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from boneage.augment import to_model_input
from boneage.model import BoneAgeNet


def load_model(path: Path, device) -> tuple[BoneAgeNet, dict]:
    """Rebuild a trained network from best.pt. Returns the network and everything saved with it."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = BoneAgeNet(pretrained=False, use_sex=saved["config"]["use_sex"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


def interval(values, draws: int = 5000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap interval for a mean: redraw the same images many times and see how much it moves."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def score(frame: pd.DataFrame) -> pd.Series:
    """Summary for a table with boneage and predicted columns, both in months."""
    miss = frame["predicted"] - frame["boneage"]
    low, high = interval(miss.abs())
    return pd.Series({
        "Images": len(frame),
        "MAE": miss.abs().mean(),
        "95% low": low,
        "95% high": high,
        "Median error": miss.abs().median(),
        "RMSE": np.sqrt((miss ** 2).mean()),
        "Bias": miss.mean(),
        "Within 12 months": (miss.abs() <= 12).mean(),
        "Over 24 months": (miss.abs() > 24).mean(),
    })


def score_groups(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    return pd.DataFrame({name: score(group) for name, group in frame.groupby(by, observed=True)}).T


def attention_map(model: BoneAgeNet, image: torch.Tensor, male: torch.Tensor) -> np.ndarray:
    """Grad-CAM for one image shaped (1, 1, S, S): areas whose features moved the answer most, 0 to 1."""
    kept = {}
    hook = model.backbone.layer4.register_forward_hook(lambda _m, _i, out: kept.update(features=out))
    try:
        with torch.enable_grad():
            output = model(to_model_input(image).requires_grad_(), male)
            gradient, = torch.autograd.grad(output.sum(), kept["features"])
    finally:
        hook.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (weights * kept["features"]).sum(dim=1, keepdim=True).abs()
    heat = F.interpolate(heat, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (heat / heat.max().clamp_min(1e-12)).detach().cpu().numpy()
