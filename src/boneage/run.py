"""Train one model from the command line, so two models can use two GPUs at once."""
import argparse
import json
from pathlib import Path

import torch

from boneage.train import Config, fit, load_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--config", type=json.loads, required=True)
    args = parser.parse_args()
    table = load_table(args.cache)
    parts = [table[table["split"] == name].reset_index(drop=True) for name in ("train", "tune")]
    target = json.loads((args.cache / "target_scale.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit(Config(**args.config), *parts, target, args.cache, args.runs, device)


if __name__ == "__main__":
    main()
