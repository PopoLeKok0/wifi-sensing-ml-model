import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

TIME_STEPS = 300
SAMPLE_RATE = 30

SPLITS = ("train", "val", "test", "test_easy", "test_medium", "test_hard")
H5_KEYS = ("CSI_amps", "csi", "CSI")


def load_metadata(root):
    path = Path(root) / "metadata" / "sample_metadata.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Place CSI-Bench BreathingDetection under data/CSI_Bench/.")
    return pd.read_csv(path).set_index("id")


def load_label_mapping(root):
    with open(Path(root) / "metadata" / "label_mapping.json", encoding="utf-8") as f:
        label_to_idx = json.load(f)["label_to_idx"]
    class_names = [name for name, _ in sorted(label_to_idx.items(), key=lambda kv: kv[1])]
    return label_to_idx, class_names


def load_split_ids(root, split):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(root) / "splits" / f"{split}_id.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def subsample_ids(ids, meta, max_samples, seed=42):
    if max_samples is None or max_samples >= len(ids):
        return list(ids)
    labels = meta.loc[ids, "label"]
    picked = labels.groupby(labels).sample(frac=max_samples / len(ids), random_state=seed)
    picked = set(picked.index)
    return [i for i in ids if i in picked]


def read_sample(path):
    with h5py.File(path, "r") as f:
        key = next((k for k in H5_KEYS if k in f), None)
        if key is None:
            raise KeyError(f"{path}: none of {H5_KEYS} found (keys: {list(f.keys())})")
        arr = np.asarray(f[key][()], dtype=np.float32)

    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.shape[1] != TIME_STEPS and arr.shape[0] == TIME_STEPS:
        arr = arr.T
    return arr


def load_ids(root, ids, transform=None, meta=None, progress_every=2000, name="samples"):
    root = Path(root)
    meta = load_metadata(root) if meta is None else meta
    label_to_idx, _ = load_label_mapping(root)
    rows = meta.loc[list(ids)]

    samples = []
    for n, file_path in enumerate(rows["file_path"], start=1):
        x = read_sample(root / file_path)
        samples.append(transform(x) if transform is not None else x)
        if progress_every and n % progress_every == 0:
            print(f"    {name}: {n}/{len(rows)} samples")

    y = rows["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    if transform is not None and samples:
        samples = np.stack(samples)
    return samples, y


def load_split(root, split, transform=None, max_samples=None, seed=42, meta=None, progress_every=2000):
    root = Path(root)
    meta = load_metadata(root) if meta is None else meta
    ids = subsample_ids(load_split_ids(root, split), meta, max_samples, seed)
    samples, y = load_ids(root, ids, transform, meta, progress_every, name=split)
    return samples, y, ids


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/CSI_Bench")
    meta = load_metadata(root)
    _, names = load_label_mapping(root)
    for split in SPLITS:
        ids = load_split_ids(root, split)
        counts = meta.loc[ids, "label"].value_counts().to_dict()
        print(f"{split:<12} {len(ids):>6} samples  {counts}")
    x = read_sample(root / meta.iloc[0]["file_path"])
    print(f"classes: {names}   first sample shape (subcarriers, time): {x.shape}")
