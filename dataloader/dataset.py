import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct


TABULAR = (
    "tabular", "ecg_embedding", "ppg_embedding", "ecg_raw", "ppg_imu_raw",
    "physiology", "heart_rate", "ppg_dynamic", "residual_features",
)
SIGNALS = ("ecg", "ppg", "imu1", "imu2", "valid", "ecg_pretrained", "ppg_pretrained")
EMBEDDINGS = ("ecg_embeddings", "ppg_embeddings", "ppg_missing")
GAIT = {
    "speed": "gait_speed_mps",
    "stride_length": "stride_length_m",
    "stance_ratio": "stance_ratio_pct",
    "stance_ratio_asymmetry": "stance_ratio_asymmetry_pct",
    "stride_time_cv": "stride_time_cv_pct",
}


def load_folds(plan, ids):
    rows = np.arange(len(ids))
    shared_ids = plan.get("shared_session", [])
    shared = ids.isin(list(map(str, shared_ids)))
    if len(shared_ids) not in (0, 2) or shared.sum() != len(shared_ids):
        raise ValueError("shared_session must identify both participants in the shared walk")

    folds = []
    for number, fold in enumerate(sorted(plan["folds"], key=lambda f: f["fold"]), 1):
        if int(fold["fold"]) != number:
            raise ValueError("Expected fold numbers 1-5")
        train = ids.get_indexer(list(map(str, fold["train_ids"])))
        test = ids.get_indexer(list(map(str, fold["test_ids"])))
        if not len(test) or not np.array_equal(np.sort(np.r_[train, test]), rows):
            raise ValueError("Each fold must partition all participants without overlap")
        if shared[train].any() and shared[test].any():
            raise ValueError("A shared recording crosses folds")
        folds.append((train, test))

    held = [test for _, test in folds]
    if len(folds) != 5 or not np.array_equal(np.sort(np.concatenate(held)), rows):
        raise ValueError("Expected five folds holding out each participant exactly once")
    return shared, folds


def clinical_features(labels):
    columns = ["gender", "age", "height", "weight", "bmi", "distance"]
    measurements = ("SpO2", "SBP", "DBP", "HR", "Borg Dyspnea", "Borg Fatigue")
    for stage in ("Rest", "Sport"):
        pressure = labels[f"{stage} SBP/DBP"].astype("string").str.partition("/")
        labels[f"{stage}SBP"] = pressure[0]
        labels[f"{stage}DBP"] = pressure[2]
        columns.extend(stage + name for name in measurements)
    weight = labels["weight"]
    if not labels["gender"].isin([0, 1]).all() or not (np.isfinite(weight) & (weight > 0)).all():
        raise ValueError("Expected gender coded as 0/1 and positive body weight")
    return labels[columns].to_numpy(dtype=float, na_value=np.nan)


def load_gait(folder):
    info = json.loads((folder / "gait_info.json").read_text())
    if str(info.get("patient_id", folder.name)) != folder.name:
        raise ValueError(f"Gait ID mismatch in {folder}")
    names = info.get("feature_names")
    if names is None:
        names = [col["name"] for col in sorted(info["feature_columns"], key=lambda c: c["index"])]
    gait = pd.DataFrame(np.atleast_2d(np.load(folder / "gait.npy")), columns=names)
    # Leave cohort-filled measurements for the training fold to impute.
    for name, method in info.get("imputation", {}).get("method_by_feature", {}).items():
        if method == "cohort_window_feature_median":
            gait[name] = np.nan
    return gait.rename(columns=GAIT)[list(GAIT.values())].median().to_numpy()


def windows(path, channels, length):
    x = np.atleast_2d(np.load(path)).astype(np.float32)
    if x.shape[1] == channels:
        x = x.T
    if x.shape != (channels, 36 * length):
        raise ValueError(f"Unexpected signal shape {x.shape} in {path}")
    x = x.reshape(channels, 36, length).transpose(1, 0, 2)
    observed = np.isfinite(x)
    if not observed.any(axis=(0, 2)).all():
        raise ValueError(f"Missing signal channel in {path}")
    valid = observed.all(axis=1).mean(axis=1)
    x[~observed] = np.nan
    q1, center, q3 = np.nanpercentile(x, [25, 50, 75], axis=(0, 2), keepdims=True)
    x = np.where(observed, x, center)
    stats = np.stack([x.mean(-1), x.std(-1)])
    scaled = (x - center) / np.maximum((q3 - q1) / 1.349, 1e-3)
    return scaled.clip(-8, 8).astype(np.float32), valid, stats.ravel()


def load_participant(folder):
    def embedding(name, width):
        x = np.load(folder / name).astype(np.float32)
        if x.shape != (36, width):
            raise ValueError(f"Unexpected embedding shape {x.shape} in {folder / name}")
        return x

    tiny = embedding("ecg_embeddings_tiny.npy", 768)
    base = embedding("ecg_embeddings_base.npy", 768)
    ppg = embedding("ppg_embeddings.npy", 256)
    missing = np.isnan(ppg).all()
    if missing:
        ppg.fill(0)
    if not all(np.isfinite(x).all() for x in (tiny, base, ppg)):
        raise ValueError(f"Non-finite embeddings in {folder}")

    ecg, ecg_valid, ecg_stats = windows(folder / "crop_ecg_nn_250hz.npy", 1, 2500)
    pulse, ppg_valid, ppg_stats = windows(folder / "crop_ppg_denoised_100hz.npy", 1, 1000)
    left, left_valid, left_stats = windows(folder / "crop_imu1.npy", 6, 500)
    right, right_valid, right_stats = windows(folder / "crop_imu2.npy", 6, 500)
    hr = np.load(folder / "hr_trend.npy").ravel()
    hr = np.interp(np.linspace(0, len(hr) - 1, 72), np.arange(len(hr)), hr)
    gait = load_gait(folder)
    ppg_summary = np.r_[ppg.mean(0), ppg.std(0)]
    return {
        "ecg": ecg, "ppg": pulse, "imu1": left, "imu2": right,
        "valid": np.stack([ecg_valid, ppg_valid, left_valid, right_valid]),
        "ecg_embeddings": tiny, "ppg_embeddings": ppg, "ppg_missing": missing,
        "ecg_pretrained": np.r_[base.mean(0), base.std(0)], "ppg_pretrained": ppg_summary,
        "ecg_embedding": np.r_[tiny.mean(0), tiny.std(0)], "ppg_embedding": ppg_summary,
        "ecg_raw": ecg_stats, "ppg_imu_raw": np.r_[ppg_stats, left_stats, right_stats],
        "physiology": np.r_[gait, hr.reshape(12, -1).mean(1)],
        "heart_rate": hr, "ppg_dynamic": dct(ppg, axis=0, norm="ortho")[1:9].ravel(),
    }


def load_dataset(root):
    root = Path(root)
    csv = root / "labels300.csv"
    if csv.is_file():
        labels = pd.read_csv(csv, dtype={"id": str}, skipinitialspace=True)
    else:
        labels = pd.read_excel(root / "labels300.xlsx", dtype={"id": str})
    ids = pd.Index(labels["id"])
    target = labels["vo2max"].to_numpy(dtype=float)
    if ids.hasnans or not ids.is_unique or not np.isfinite(target).all():
        raise ValueError("Each walk needs a unique ID and a finite target")
    shared, folds = load_folds(json.loads((root / "folds300.json").read_text()), ids)
    clinical = clinical_features(labels)
    folder = root / "6min" if (root / "6min").is_dir() else root
    records = [load_participant(folder / sid) for sid in ids]
    features = {key: np.stack([row[key] for row in records]) for key in records[0]}
    features["tabular"] = clinical
    features["residual_features"] = np.column_stack([
        clinical, features["heart_rate"], features["physiology"],
        features["ecg_raw"], features["ppg_imu_raw"],
    ])
    return features, target, shared, folds
