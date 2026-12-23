"""Estimate bone age for one X-ray file. For research and learning only, never for medical decisions.

Example: python -m boneage.predict --model best.pt --image hand.png --sex girl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from boneage.evaluate import load_model
from boneage.augment import to_model_input
from boneage.preprocess import load_and_preprocess

NOTICE = "Research and learning only. Not a medical device and not a clinical assessment."


class BoneAgePredictor:
    """Loads the trained model once, then uses the same preprocessing as training for every image."""

    def __init__(self, model_path: Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, saved = load_model(model_path, self.device)
        self.target = saved["target"]
        self.size = saved["config"]["size"]
        self.stretch = saved["config"]["cache"] == "stretched"

    @torch.no_grad()
    def predict(self, image_path: Path, sex: str) -> float:
        """Bone age in months. The sex must be given, because the same X-ray means different ages for each."""
        if sex not in ("boy", "girl"):
            raise ValueError(f"sex must be 'boy' or 'girl', got {sex!r}")
        image, _ = load_and_preprocess(str(image_path), self.size, self.stretch)
        tensor = torch.from_numpy(image)[None, None].float().to(self.device) / 255
        male = torch.tensor([float(sex == "boy")], device=self.device)
        return self.model(to_model_input(tensor), male).item() * self.target["sd"] + self.target["mean"]


def describe(months: float) -> str:
    years, rest = divmod(round(months), 12)
    return f"{months:.0f} months ({years} year{'s' * (years != 1)} {rest} month{'s' * (rest != 1)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--sex", choices=["boy", "girl"], required=True)
    args = parser.parse_args()
    months = BoneAgePredictor(args.model).predict(args.image, args.sex)
    print(f"Estimated bone age: {describe(months)}\n{NOTICE}")


if __name__ == "__main__":
    main()
