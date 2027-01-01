import torch
from torch import nn


class TemporalBranch(nn.Module):
    def __init__(self, input_width, width=16):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_width, width), nn.LayerNorm(width), nn.GELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width),
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=3, padding=2, dilation=2, groups=width),
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
        )

    def forward(self, values):
        tokens = self.project(values).transpose(1, 2)
        tokens = tokens + self.temporal(tokens)
        return torch.cat((tokens.mean(-1), tokens.std(-1, unbiased=False)), dim=1)


class TinyEmbeddingTCN(nn.Module):
    """Predict out-of-fold tabular residuals from ECG and PPG embeddings."""

    def __init__(self):
        super().__init__()
        self.ecg = TemporalBranch(768)
        self.ppg = TemporalBranch(256)
        self.head = nn.Sequential(nn.Linear(65, 16), nn.GELU(), nn.Dropout(0.30), nn.Linear(16, 1))

    def forward(self, ecg, ppg, ppg_missing):
        context = torch.cat((self.ecg(ecg), self.ppg(ppg), ppg_missing[:, None]), dim=1)
        return self.head(context).squeeze(1)
