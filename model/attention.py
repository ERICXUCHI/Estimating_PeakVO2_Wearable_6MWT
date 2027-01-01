import torch
from torch import nn


WINDOWS = 36


class WindowEncoder(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 16, 15, stride=4, padding=7),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 32, 9, stride=4, padding=4),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 48, 5, stride=4, padding=2),
            nn.GroupNorm(6, 48),
            nn.GELU(),
        )
        self.projection = nn.Sequential(nn.Linear(96, width), nn.LayerNorm(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, windows, channels, length = x.shape
        encoded = self.conv(x.reshape(batch * windows, channels, length))
        summary = torch.cat((encoded.mean(dim=-1), encoded.amax(dim=-1)), dim=-1)
        return self.projection(summary).reshape(batch, windows, -1)


class CrossAttentionRegressor(nn.Module):
    """ECG windows query PPG and both ankle streams before fusion with clinical data."""

    def __init__(
        self, clinical_width: int, width: int = 48, dropout: float = 0.3, fusion: str = "attention"
    ):
        super().__init__()
        self.fusion = fusion
        self.ecg_encoder = WindowEncoder(1, width)
        self.ppg_encoder = WindowEncoder(1, width)
        self.imu_encoder = WindowEncoder(6, width)
        self.time = nn.Parameter(torch.zeros(1, WINDOWS, width))
        nn.init.normal_(self.time, std=0.02)
        self.modality = nn.Parameter(torch.zeros(3, 1, width))
        nn.init.normal_(self.modality, std=0.02)
        self.cross = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.clinical = nn.Sequential(nn.Linear(clinical_width, 32), nn.GELU(), nn.Dropout(dropout))
        self.ecg_pretrained = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.ppg_pretrained = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.regressor = nn.Sequential(
            nn.Linear(width * 6 + 32, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(
        self,
        ecg: torch.Tensor,
        ppg: torch.Tensor,
        imu1: torch.Tensor,
        imu2: torch.Tensor,
        valid: torch.Tensor,
        clinical: torch.Tensor,
        ecg_pretrained: torch.Tensor,
        ppg_pretrained: torch.Tensor,
    ) -> torch.Tensor:
        if self.fusion == "none":
            signal = clinical.new_zeros((len(clinical), self.time.shape[-1] * 4))
        else:
            ecg = (self.ecg_encoder(ecg) + self.time) * valid[:, 0, :, None]
            ppg = (self.ppg_encoder(ppg) + self.time + self.modality[0]) * valid[:, 1, :, None]
            left = (self.imu_encoder(imu1) + self.time + self.modality[1]) * valid[:, 2, :, None]
            right = (self.imu_encoder(imu2) + self.time + self.modality[2]) * valid[:, 3, :, None]
            context = torch.cat((ppg, left, right), dim=1)
            if self.fusion == "attention":
                attended, _ = self.cross(ecg, context, context, need_weights=False)
            elif self.fusion == "mean":
                attended = context.mean(1, keepdim=True).expand_as(ecg)
            else:
                raise ValueError(f"unknown fusion mode: {self.fusion}")
            fused = self.norm(ecg + attended)
            ankles = (left + right).mean(1) / 2
            signal = torch.cat((fused.mean(1), ecg.mean(1), ppg.mean(1), ankles), dim=1)
        components = [
            signal,
            self.clinical(clinical),
            self.ecg_pretrained(ecg_pretrained),
            self.ppg_pretrained(ppg_pretrained),
        ]
        return self.regressor(torch.cat(components, dim=1)).squeeze(1)
