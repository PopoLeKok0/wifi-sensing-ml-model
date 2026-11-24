import numpy as np
from scipy.stats import kurtosis, skew


def extract_features(X, n_bands=4):
    X = np.asarray(X, dtype=np.float32)

    mean = X.mean(axis=1)
    std = X.std(axis=1)
    xmin = X.min(axis=1)
    xmax = X.max(axis=1)
    median = np.median(X, axis=1)
    sk = np.nan_to_num(skew(X, axis=1))
    ku = np.nan_to_num(kurtosis(X, axis=1))

    diff = np.diff(X, axis=1)
    diff_abs = np.abs(diff).mean(axis=1)
    diff_std = diff.std(axis=1)

    # energy in each frequency band, as a fraction of the total
    fft = np.abs(np.fft.rfft(X - mean[:, None, :], axis=1)) ** 2
    fft = fft[:, 1:, :]
    total = fft.sum(axis=1) + 1e-12
    bands = [fft[:, idx, :].sum(axis=1) / total
             for idx in np.array_split(np.arange(fft.shape[1]), n_bands)]

    feats = [mean, std, xmin, xmax, median, xmax - xmin, sk, ku, diff_abs, diff_std] + bands
    return np.stack(feats, axis=2).reshape(len(X), -1)
