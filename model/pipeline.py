import numpy as np
import torch
from torch import nn

from config import LEARNING_RATE, WEIGHT_DECAY
from dataloader.dataset import SIGNALS
from .preprocessing import scale_features, scale_tokens


def fold_inputs(features, train):
    """Estimate clinical and embedding scales from this fold's training rows."""
    signals = {key: features[key] for key in SIGNALS}
    signals["clinical"] = scale_features(features["tabular"], train)
    missing = features["ppg_missing"].astype(bool)
    embeddings = {
        "ecg": scale_tokens(features["ecg_embeddings"], np.ones(len(missing), bool), train),
        "ppg": scale_tokens(features["ppg_embeddings"], ~missing, train),
        "ppg_missing": missing,
    }
    return signals, embeddings


def fit_multimodal(model, features, train, test, target, errors, estimates, epochs, batch_size):
    device = model.target_stats.device
    signals, embeddings = fold_inputs(features, train)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def inputs(rows):
        windows = {key: tensor(x[rows]) for key, x in signals.items()}
        tokens = {key: tensor(x[rows]) for key, x in embeddings.items()}
        return windows, tokens

    y = (tensor(target) - model.target_stats[0]) / model.target_stats[1]
    residual = (tensor(errors) - model.residual_stats[0]) / model.residual_stats[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.HuberLoss()

    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(train)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            attention, pooled, no_waveform, tcn = model.branches(*inputs(train[batch.numpy()]))
            loss = sum(loss_fn(pred, y[batch]) for pred in (attention, pooled, no_waveform))
            loss = loss + loss_fn(tcn, residual[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(test), batch_size):
            batch = slice(start, start + batch_size)
            tabular = tensor(estimates[batch]).unbind(dim=1)
            prediction = model(*inputs(test[batch]), *tabular)
            predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions)
