import numpy as np


def standardize(x, train):
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0).clip(1e-6)
    return np.clip((x - mean) / scale, -4, 4)


def impute(values, train):
    median = np.nanmedian(values[train], axis=0)
    return np.where(np.isfinite(values), values, median)


def scale_features(values, train):
    """Impute from the training fold and leave absent channels at zero."""
    scaled = standardize(impute(values, train), train)
    scaled[~np.isfinite(values).any(axis=1)] = 0
    return scaled


def scale_tokens(tokens, observed, train):
    rows = train[observed[train]]
    if not len(rows):
        return np.zeros_like(tokens, dtype=np.float32)
    fit = tokens[rows].reshape(-1, tokens.shape[-1]).astype(float)
    scaled = (tokens - fit.mean(axis=0)) / fit.std(axis=0).clip(1e-6)
    scaled[~observed] = 0
    return np.clip(scaled, -5, 5).astype(np.float32)
