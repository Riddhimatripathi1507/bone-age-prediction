"""Turn best.pt into the files the website needs. The trained model itself is not changed.

Example: PYTHONPATH=src python tools/export_web_model.py --model best.pt --out site/model

The exported network takes one 512 x 512 gray image (0 to 255) and the sex, and answers in months.
Weights are stored as 16-bit numbers to halve the download, then used as 32-bit numbers in the browser.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from boneage.augment import to_model_input
from boneage.evaluate import load_model

PART_BYTES = 20_000_000  # static hosts limit the size of one file


class WebModel(nn.Module):
    """Adds the pixel scaling before the network and the conversion to months after it."""

    def __init__(self, model: nn.Module, mean: float, sd: float):
        super().__init__()
        self.model, self.mean, self.sd = model, mean, sd

    def forward(self, image: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        return self.model(to_model_input(image / 255), male) * self.sd + self.mean


def store_weights_as_half(graph_model: onnx.ModelProto) -> onnx.ModelProto:
    """Save large weights as float16 and add a step that turns them back into float32 when loaded."""
    graph, casts = graph_model.graph, []
    for weight in graph.initializer:
        if weight.data_type != TensorProto.FLOAT or np.prod(weight.dims) < 64:
            continue
        name, values = weight.name, numpy_helper.to_array(weight)
        half = values.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError(f"{name} does not fit in 16 bits")
        weight.CopyFrom(numpy_helper.from_array(half, f"{name}_half"))
        casts.append(helper.make_node("Cast", [f"{name}_half"], [name], to=TensorProto.FLOAT))
    for position, node in enumerate(casts):
        graph.node.insert(position, node)
    onnx.checker.check_model(graph_model)
    return graph_model


def export(model_path: Path, out: Path) -> dict:
    model, saved = load_model(model_path, "cpu")
    config, target = saved["config"], saved["target"]
    if not config["use_sex"] or config["cache"] != "plain" or config["size"] != 512:
        raise ValueError(f"The website expects the main model on plain 512-pixel images, got {config}")
    web = WebModel(model, float(target["mean"]), float(target["sd"])).eval()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.onnx"
        torch.onnx.export(web, (torch.zeros(1, 1, 512, 512), torch.zeros(1)), str(path), dynamo=False,
                          input_names=["image", "male"], output_names=["months"], opset_version=17)
        data = store_weights_as_half(onnx.load(str(path))).SerializeToString()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("model-*.bin"):
        old.unlink()
    parts = []
    for start in range(0, len(data), PART_BYTES):
        name = f"model-{len(parts)}.bin"
        (out / name).write_bytes(data[start:start + PART_BYTES])
        parts.append(name)
    info = {"parts": parts, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "size": 512}
    (out / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("site/model"))
    args = parser.parse_args()
    print(json.dumps(export(args.model, args.out), indent=2))
