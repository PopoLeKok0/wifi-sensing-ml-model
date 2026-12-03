import time

import numpy as np

from preprocessing import csi_bench_loader as csi_bench



def extract_features(X, fft_bands=4, time_segments=5, batch_size=500):
    return np.concatenate([_extract_batch(X[i:i + batch_size], fft_bands, time_segments)
                           for i in range(0, len(X), batch_size)])


def _extract_batch(X, fft_bands, time_segments):
    X = X.astype(np.float32)
    mean, std = X.mean(axis=1), X.std(axis=1)
    minimum, maximum = X.min(axis=1), X.max(axis=1)
    p25, median, p75 = np.percentile(X, [25, 50, 75], axis=1)

    centered = X - mean[:, None, :]
    safe_std = np.where(std > 1e-8, std, 1.0)
    skewness = (centered ** 3).mean(axis=1) / safe_std ** 3
    kurtosis = (centered ** 4).mean(axis=1) / safe_std ** 4 - 3.0

    spectrum = np.abs(np.fft.rfft(centered, axis=1))[:, 1:, :]
    edges = np.linspace(0, spectrum.shape[1], fft_bands + 1).astype(int)
    bands = [spectrum[:, edges[i]:edges[i + 1], :].mean(axis=1) for i in range(fft_bands)]

    segments = np.array_split(X, time_segments, axis=1)
    temporal = np.stack([s.mean(axis=(1, 2)) for s in segments] +
                        [s.std(axis=(1, 2)) for s in segments], axis=1)

    features = np.concatenate([
        mean, std, minimum, maximum, maximum - minimum, median, p25, p75, skewness, kurtosis,
        (X ** 2).mean(axis=1), np.abs(np.diff(X, axis=1)).mean(axis=1), *bands, temporal,
    ], axis=1)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


BREATH_FEATURE_VERSION = 1
BREATH_BAND = (0.1, 0.5)
MOTION_BAND = (0.5, 2.0)
BREATH_LAG = (2.0, 6.0)

_PER_SUBCARRIER = ["cv", "breath_ratio", "motion_ratio", "high_ratio", "breath_peak_ratio",
                   "breath_peak_freq", "acf_breath_peak", "mean_abs_diff"]
_AGGREGATES = ["mean", "std", "max", "p25", "p50", "p75"]
_COMMON_PATTERN = ["pc1_var", "pc1to3_var", "pc1_breath_ratio", "pc1_breath_peak_ratio",
                   "pc1_breath_peak_freq", "pc1_acf_breath_peak"]
BREATH_FEATURE_NAMES = [f"{f}_{a}" for a in _AGGREGATES for f in _PER_SUBCARRIER] + _COMMON_PATTERN

BREATH_FEATURE_GROUPS = {
    "variation": ["cv"],
    "breathing_rhythm": [
        "breath_ratio", "breath_peak_ratio", "breath_peak_freq", "acf_breath_peak",
        "pc1_breath_ratio", "pc1_breath_peak_ratio", "pc1_breath_peak_freq", "pc1_acf_breath_peak",
    ],
    "motion_noise": ["motion_ratio", "high_ratio", "mean_abs_diff"],
    "shared_pattern": ["pc1_var", "pc1to3_var"],
}


def breath_group_columns(group):
    bases = set(BREATH_FEATURE_GROUPS[group])
    return [i for i, name in enumerate(BREATH_FEATURE_NAMES)
            if name in bases or name.rsplit("_", 1)[0] in bases]


def breath_columns_without(groups):
    drop = {c for g in groups for c in breath_group_columns(g)}
    return [c for c in range(len(BREATH_FEATURE_NAMES)) if c not in drop]


def _breathing_measures(z, fs):
    freqs = np.fft.rfftfreq(z.shape[-1], 1.0 / fs)
    power = np.abs(np.fft.rfft(z, axis=-1)) ** 2
    power[..., 0] = 0.0
    total = power.sum(axis=-1) + 1e-12

    breath = (freqs >= BREATH_BAND[0]) & (freqs <= BREATH_BAND[1])
    motion = (freqs > MOTION_BAND[0]) & (freqs <= MOTION_BAND[1])
    breath_power = power[..., breath]

    n = z.shape[-1]
    acf = np.fft.irfft(np.abs(np.fft.rfft(z, n=2 * n, axis=-1)) ** 2, axis=-1)[..., :n]
    acf = acf / np.maximum(acf[..., :1], 1e-12)
    lag_lo, lag_hi = int(BREATH_LAG[0] * fs), int(BREATH_LAG[1] * fs)

    return {
        "breath_ratio": breath_power.sum(axis=-1) / total,
        "motion_ratio": power[..., motion].sum(axis=-1) / total,
        "high_ratio": power[..., freqs > MOTION_BAND[1]].sum(axis=-1) / total,
        "breath_peak_ratio": breath_power.max(axis=-1) / (total / (power.shape[-1] - 1)),
        "breath_peak_freq": freqs[breath][breath_power.argmax(axis=-1)],
        "acf_breath_peak": acf[..., lag_lo:lag_hi + 1].max(axis=-1),
    }


def breathing_features(sample, fs=csi_bench.SAMPLE_RATE):
    x = sample.astype(np.float64)
    mean, std = x.mean(axis=1), x.std(axis=1)
    keep = std > 1e-6
    if not keep.any():
        return np.zeros(len(BREATH_FEATURE_NAMES), dtype=np.float32)
    x, mean, std = x[keep], mean[keep], std[keep]

    z = (x - mean[:, None]) / std[:, None]
    m = _breathing_measures(z, fs)
    per_sub = np.stack([
        std / np.maximum(np.abs(mean), 1e-6), m["breath_ratio"], m["motion_ratio"], m["high_ratio"],
        m["breath_peak_ratio"], m["breath_peak_freq"], m["acf_breath_peak"],
        np.abs(np.diff(z, axis=1)).mean(axis=1),
    ], axis=1)
    aggregated = np.concatenate([per_sub.mean(axis=0), per_sub.std(axis=0), per_sub.max(axis=0),
                                 *np.percentile(per_sub, [25, 50, 75], axis=0)])

    _, s, vt = np.linalg.svd(z, full_matrices=False)
    var = s ** 2 / max((s ** 2).sum(), 1e-12)
    pc = _breathing_measures((vt[0] - vt[0].mean())[None, :], fs)
    common = [var[0], var[:3].sum(), pc["breath_ratio"][0], pc["breath_peak_ratio"][0],
              pc["breath_peak_freq"][0], pc["acf_breath_peak"][0]]

    features = np.concatenate([aggregated, common])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_breathing_split(root, split, max_samples, seed, meta):
    ids = csi_bench.subsample_ids(csi_bench.load_split_ids(root, split), meta, max_samples, seed)
    cache = root / "_feature_cache" / f"{split}_v{BREATH_FEATURE_VERSION}.npz"
    if cache.is_file():
        data = np.load(cache)
        X_all, y_all, cached_ids = data["X"], data["y"], [str(i) for i in data["ids"]]
    else:
        X_all, y_all, cached_ids = None, None, []

    known = set(cached_ids)
    missing = [i for i in ids if i not in known]
    if missing:
        start = time.time()
        print(f"{split}: extracting features from {len(missing)} .h5 files "
              f"({len(ids) - len(missing)} already cached)...")
        X_new, y_new = csi_bench.load_ids(root, missing, transform=breathing_features, meta=meta,
                                          name=split)
        print(f"{split}: {len(missing)} samples in {time.time() - start:.0f}s")
        X_all = X_new if X_all is None else np.concatenate([X_all, X_new])
        y_all = y_new if y_all is None else np.concatenate([y_all, y_new])
        cached_ids += missing
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X_all, y=y_all, ids=np.array(cached_ids))
    else:
        print(f"{split}: {len(ids)} samples loaded from cache")

    row_of = {sample_id: n for n, sample_id in enumerate(cached_ids)}
    rows = [row_of[i] for i in ids]
    return X_all[rows], y_all[rows], ids
