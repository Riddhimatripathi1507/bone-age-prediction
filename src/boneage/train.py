"""Training loop: resumable, mixed precision, and scored in months."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from boneage.augment import augment, to_model_input
from boneage.model import BoneAgeNet


@dataclass
class Config:
    name: str
    cache: str = "plain"          # plain or stretched
    use_sex: bool = True
    pretrained: bool = True
    size: int = 512
    epochs: int = 20
    batch: int = 16
    backbone_lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 1e-2
    beta: float = 0.1             # Smooth L1 turning point, in SD units (about 4 months)
    warmup: float = 0.05          # share of all steps
    seed: int = 42


class CachedXrays:
    """Rows of a saved cache, with labels and pad values. Returns whole batches."""

    def __init__(self, cache_dir: Path, table: pd.DataFrame, cache: str, size: int):
        self.images = np.load(Path(cache_dir) / f"{cache}.npy", mmap_mode="r")
        self.rows = table["row"].to_numpy()
        self.male = torch.tensor(table["male"].to_numpy(), dtype=torch.float32)
        self.age = torch.tensor(table["boneage"].to_numpy(), dtype=torch.float32)
        self.pad = torch.tensor(table[f"pad_{cache}"].to_numpy() / 255, dtype=torch.float32)
        self.size = size

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, picks: np.ndarray, device) -> tuple[torch.Tensor, ...]:
        images = torch.from_numpy(np.stack([self.images[r] for r in self.rows[picks]])[:, None])
        images = images.to(device, non_blocking=True).float() / 255
        if images.shape[-1] != self.size:
            images = F.interpolate(images, size=(self.size, self.size), mode="area")
        picks = torch.from_numpy(picks)
        return images, self.pad[picks].to(device), self.male[picks].to(device), self.age[picks].to(device)


def load_table(cache_dir: Path) -> pd.DataFrame:
    """Labels, split and pad values, with each image's row number in the cache."""
    split = pd.read_csv(Path(cache_dir) / "split.csv")
    index = pd.read_csv(Path(cache_dir) / "index.csv")
    if not split["image_id"].equals(index["image_id"]):
        raise ValueError("split.csv and index.csv are in a different order")
    return pd.concat([split, index.drop(columns="image_id")], axis=1).assign(row=np.arange(len(split)))


def learning_rate_factor(step: int, total: int, warmup: float) -> float:
    """Rise for the first few steps, then fall smoothly to near zero."""
    ramp = max(1, int(total * warmup))
    if step < ramp:
        return (step + 1) / ramp
    return 0.5 * (1 + math.cos(math.pi * (step - ramp) / max(1, total - ramp)))


def batches(count: int, size: int, rng: np.random.Generator | None = None):
    order = np.arange(count) if rng is None else rng.permutation(count)
    stop = count if rng is None else count - count % size if count >= size else count
    for start in range(0, stop, size):
        yield order[start:start + size]


@torch.no_grad()
def predict(model, data: CachedXrays, target: dict, device, batch: int = 32) -> np.ndarray:
    """Predicted bone age in months, in the order of the data."""
    model.eval()
    out = []
    for picks in batches(len(data), batch):
        images, _, male, _ = data.batch(picks, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(to_model_input(images), male).float().cpu())
    return torch.cat(out).numpy() * target["sd"] + target["mean"]


def fit(config: Config, train_table: pd.DataFrame, tune_table: pd.DataFrame, target: dict, cache_dir: Path,
        run_dir: Path, device, use_augmentation: bool = True, stop_after_hours: float | None = None) -> pd.DataFrame:
    """Train, score the tuning set after every epoch, and keep the best and the latest weights."""
    run_dir = Path(run_dir) / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    torch.manual_seed(config.seed)
    model = BoneAgeNet(config.pretrained, config.use_sex).to(device)
    optimizer = torch.optim.AdamW(model.parameter_groups(config.backbone_lr, config.head_lr, config.weight_decay))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    train = CachedXrays(cache_dir, train_table, config.cache, config.size)
    tune = CachedXrays(cache_dir, tune_table, config.cache, config.size)
    steps_per_epoch = len(list(batches(len(train), config.batch, np.random.default_rng(0))))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: learning_rate_factor(s, steps_per_epoch * config.epochs, config.warmup))

    history, first_epoch, best = [], 0, float("inf")
    latest = run_dir / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        if saved["config"] != asdict(config):
            raise ValueError(f"{latest} was made with different settings. Use a new run name.")
        for part, name in [(model, "model"), (optimizer, "optimizer"), (scaler, "scaler"), (schedule, "schedule")]:
            part.load_state_dict(saved[name])
        history, first_epoch, best = saved["history"], saved["epoch"] + 1, saved["best"]
        print(f"Resuming {config.name} at epoch {first_epoch + 1}")

    began = time.time()
    for epoch in range(first_epoch, config.epochs):
        start = time.time()
        model.train()
        rng = np.random.default_rng([config.seed, epoch])
        noise = torch.Generator(device).manual_seed(config.seed * 1000 + epoch)
        torch.manual_seed(config.seed * 1000 + epoch)
        total, seen = 0.0, 0
        for picks in batches(len(train), config.batch, rng):
            images, pads, male, age = train.batch(picks, device)
            if use_augmentation:
                images = augment(images, pads, noise)
            goal = (age - target["mean"]) / target["sd"]
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(to_model_input(images), male)
            loss = F.smooth_l1_loss(output.float(), goal, beta=config.beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is {loss.item()} in epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total, seen = total + loss.item() * len(picks), seen + len(picks)
        guess = predict(model, tune, target, device)
        mae = float(np.abs(guess - tune_table["boneage"].to_numpy()).mean())
        history.append({"epoch": epoch + 1, "train_loss": total / seen, "tune_mae": mae,
                        "minutes": (time.time() - start) / 60})
        if mae < best:
            best = mae
            torch.save({"model": model.state_dict(), "config": asdict(config), "target": target,
                        "epoch": epoch + 1, "tune_mae": mae}, run_dir / "best.pt")
            tune_table.assign(predicted=guess)[["image_id", "boneage", "male", "predicted"]].to_csv(
                run_dir / "tune_predictions.csv", index=False)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "schedule": schedule.state_dict(), "epoch": epoch, "history": history, "best": best,
                    "config": asdict(config)}, latest)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"{config.name} epoch {epoch + 1:2d}/{config.epochs}  loss {total / seen:.4f}  "
              f"tuning MAE {mae:5.2f} months  {history[-1]['minutes']:.1f} min", flush=True)
        if stop_after_hours and (time.time() - began) / 3600 > stop_after_hours:
            print("Time limit reached. Run again to resume.")
            break
    return pd.DataFrame(history)
