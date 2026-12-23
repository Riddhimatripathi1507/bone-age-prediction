"""Find, download, load and audit the RSNA Pediatric Bone Age data."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

RSNA_BASE = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2017/"
TRAIN_LABELS_ZIP = RSNA_BASE + "Bone+Age+Training+Set+Annotations.zip"
VALIDATION_ZIP = RSNA_BASE + "Bone+Age+Validation+Set.zip"
VALIDATION_ZIP_BYTES = 1_108_281_435

EXPECTED_TRAIN = 12_611
EXPECTED_TEST = 1_425
LABEL_COLUMNS = ["image_id", "boneage", "male"]


def find_file(root: Path, name: str) -> Path:
    """Return the only file called `name` under `root`, or explain what is wrong."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist. Is this notebook running on Kaggle?")
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    if not matches:
        raise FileNotFoundError(
            f"{name} was not found under {root}. Use 'Add Input' to attach the RSNA Bone Age dataset."
        )
    if len(matches) > 1:
        raise RuntimeError(f"Found {len(matches)} copies of {name}; attach only one dataset: {matches}")
    return matches[0]


def download(url: str, destination: Path, expected_bytes: int | None = None) -> Path:
    """Download once. A partial file never gets the final name, so a rerun is always safe."""
    destination = Path(destination)
    if destination.exists() and expected_bytes in (None, destination.stat().st_size):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    size = partial.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise IOError(f"Incomplete download: got {size:,} bytes, expected {expected_bytes:,}. Run the cell again.")
    partial.replace(destination)
    return destination


def extract_validation_set(outer_zip: Path, destination: Path) -> Path:
    """RSNA ships the validation images as two zips inside one zip. Unpack both levels."""
    destination = Path(destination)
    done = destination / ".complete"
    if done.exists():
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(outer_zip) as outer:
        for name in outer.namelist():
            if name.endswith(".csv"):
                outer.extract(name, destination)
            elif name.endswith(".zip"):
                with outer.open(name) as stream, zipfile.ZipFile(stream) as inner:
                    inner.extractall(destination)
    done.touch()
    return destination


def tidy_labels(raw: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Give both RSNA label files the same column names and types, and reject bad values."""
    missing = set(columns) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns {missing}; the file has {list(raw.columns)}")
    df = raw[list(columns)].rename(columns=columns)
    if df.isna().any().any():
        raise ValueError(f"Missing values found:\n{df.isna().sum()}")
    # Text "FALSE" would be truthy under astype(bool), so map the words explicitly.
    male = df["male"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if male.isna().any():
        raise ValueError("The male column holds something other than true or false")
    df["male"] = male.astype(bool)
    df["image_id"] = df["image_id"].astype("int64")
    df["boneage"] = df["boneage"].astype("float64")
    if df["image_id"].duplicated().any():
        raise ValueError("The same image ID appears more than once")
    return df[LABEL_COLUMNS].reset_index(drop=True)


def load_train_labels(csv_path) -> pd.DataFrame:
    return tidy_labels(pd.read_csv(csv_path), {"id": "image_id", "boneage": "boneage", "male": "male"})


def load_test_labels(csv_path) -> pd.DataFrame:
    """RSNA calls this its validation set. This project uses it only as the locked test set."""
    return tidy_labels(
        pd.read_csv(csv_path),
        {"Image ID": "image_id", "Bone Age (months)": "boneage", "male": "male"},
    )


def index_images(folder: Path) -> dict[int, Path]:
    """Map each numeric image ID to its PNG path."""
    index: dict[int, Path] = {}
    for path in Path(folder).rglob("*.png"):
        if not path.stem.isdigit():
            continue
        image_id = int(path.stem)
        if image_id in index:
            raise RuntimeError(f"Two files share image ID {image_id}: {index[image_id]} and {path}")
        index[image_id] = path
    return index


def attach_paths(labels: pd.DataFrame, index: dict[int, Path]) -> pd.DataFrame:
    """Add a path column. Fails if any label has no image."""
    out = labels.copy()
    paths = [index.get(i) for i in out["image_id"]]
    missing = [i for i, p in zip(out["image_id"], paths) if p is None]
    if missing:
        raise FileNotFoundError(f"{len(missing)} labels have no image, for example IDs {missing[:5]}")
    out["path"] = [str(p) for p in paths]
    return out


def audit_image(path: str) -> dict:
    """Fully decode one image. Problems are recorded, not raised, so one bad file cannot hide others."""
    record = {"path": path, "ok": False, "width": 0, "height": 0, "channels": 0, "dtype": "", "md5": "", "error": ""}
    try:
        data = Path(path).read_bytes()
        record["md5"] = hashlib.md5(data).hexdigest()
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            record["error"] = "OpenCV could not decode the file"
            return record
        record["height"], record["width"] = image.shape[:2]
        record["channels"] = 1 if image.ndim == 2 else image.shape[2]
        record["dtype"] = str(image.dtype)
        record["ok"] = bool(image.max() > image.min())
        if not record["ok"]:
            record["error"] = "Image is one flat colour"
    except Exception as exc:  # recorded in the audit table for review
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def audit_images(paths, workers: int = 4) -> pd.DataFrame:
    """Audit many images at once. OpenCV releases Python's lock, so threads do help here."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(audit_image, paths)))
