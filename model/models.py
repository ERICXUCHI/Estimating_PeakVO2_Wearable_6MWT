import torch
from torch import nn

from .attention import CrossAttentionRegressor
from .small_embedding_tcn import TinyEmbeddingTCN


class MultimodalRegressor(nn.Module):
    """Three regressors predict VO₂. The TCN learns the tabular residual."""

    def __init__(self, clinical_width, target_stats, residual_stats):
        super().__init__()
        self.attention = CrossAttentionRegressor(clinical_width)
        self.pooled = CrossAttentionRegressor(clinical_width, fusion="mean")
        self.no_waveform = CrossAttentionRegressor(clinical_width, fusion="none")
        self.tcn = TinyEmbeddingTCN()
        self.register_buffer("target_stats", torch.as_tensor(target_stats, dtype=torch.float32))
        self.register_buffer("residual_stats", torch.as_tensor(residual_stats, dtype=torch.float32))

    def branches(self, signals, embeddings):
        return (
            self.attention(**signals),
            self.pooled(**signals),
            self.no_waveform(**signals),
            self.tcn(**embeddings),
        )

    def forward(self, signals, embeddings, baseline, residual, weight_scaled):
        mean, std = self.target_stats
        residual_mean, residual_std = self.residual_stats
        attention, pooled, no_waveform, tcn = self.branches(signals, embeddings)
        no_waveform = no_waveform * std + mean
        tcn = tcn * residual_std + residual_mean
        base = 0.75 * (baseline + residual) + 0.25 * weight_scaled
        return (
            base
            + 0.05 * (base - no_waveform)
            + 0.05 * (attention - pooled) * std
            + 0.075 * (tcn - residual)
        )
