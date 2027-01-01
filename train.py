"""Train the TabPFN and multimodal branches on five participant folds."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from config import BATCH_SIZE, EPOCHS, SEED
from dataloader.dataset import load_dataset
from model.models import MultimodalRegressor
from model.pipeline import fit_multimodal
from model.tabular import TabularRegressor


def stats(values):
    return values.mean(), max(values.std(), 1e-6)


def evaluate(target, prediction):
    error = prediction - target
    return {
        "n": len(target),
        "pearson_r": float(np.corrcoef(target, prediction)[0, 1]),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - error @ error / np.sum((target - target.mean()) ** 2)),
    }


def train(data, output, checkpoint, epochs=EPOCHS, batch_size=BATCH_SIZE):
    features, target, shared, folds = load_dataset(data)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Supply a local TabPFN regressor with --checkpoint: {checkpoint}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prediction = np.full(len(target), np.nan)
    for k, (fit, test) in enumerate(folds, 1):
        torch.manual_seed(SEED + k)
        y = target[fit]
        tabular = TabularRegressor(features, shared, checkpoint, device)
        errors, estimates = tabular.fit_fold(fit, test, y, k)
        network = MultimodalRegressor(features["tabular"].shape[1], stats(y), stats(errors)).to(device)
        prediction[test] = fit_multimodal(
            network, features, fit, test, y, errors, estimates, epochs, batch_size
        )

    if not np.isfinite(prediction).all():
        raise ValueError("Missing or non-finite out-of-fold predictions")
    metrics = json.dumps(evaluate(target, prediction), indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data"),
        help="Directory with labels300.csv or labels300.xlsx, folds300.json and 6min/<id>/",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained/tabpfn-regressor.ckpt"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--out", type=Path, help="New directory for metrics.json")
    args = parser.parse_args()
    output = args.out or Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    train(args.data, output, args.checkpoint, args.epochs, args.batch_size)
