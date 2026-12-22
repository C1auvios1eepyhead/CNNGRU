"""
Orthogonal Spatio-Temporal Neural Model Zoo (7 Architectures)
for "Lightweight CNN-GRU with SHAP-Based Explainability for Intrusion Detection
in Industrial IoT Networks".

Input Convention:
    x: Tensor of shape [B, W, F]
       (batch_size B, chronological sliding-window length W, semantic-grouped features F)

Orthogonal Spatio-Temporal Factorization:
  1. Horizontal Feature-CNN (intra-record):
     TimeDistributed 1D-CNN applied along semantic-grouped feature axis F per time step,
     using AdaptiveAvgPool1d(P=8) + linear projection to preserve feature-group locality.
  2. Vertical Temporal RNN (inter-record):
     Unidirectional GRU (with LayerNorm and lightweight learnable adaptive temporal fusion
     gate) applied along chronological axis t = 1..W.

Benchmarked Architectures (ALL_MODELS):
  - Standalone baselines: cnn, lstm, bilstm, gru
  - Hybrid architectures: cnn_lstm, cnn_bilstm, cnn_gru (Proposed, ~102K params / 0.40 MB)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _validate_temporal_input(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D temporal tensor [B, W, F], got {tuple(x.shape)}")
    return x


class FeatureCNNEncoder(nn.Module):
    """
    TimeDistributed 1D-CNN along semantic-grouped feature axis F (horizontal per step).
    Input:  [B, W, F]
    Output: [B, W, C]
    """

    def __init__(
        self,
        mid_channels: int = 16,
        out_channels: int = 64,
        k1: int = 3,
        k2: int = 5,
        dropout: float = 0.30,
        pool_bins: int = 8,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, mid_channels, kernel_size=k1, stride=2, padding=k1 // 2),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, mid_channels, kernel_size=k2, stride=2, padding=k2 // 2),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(pool_bins),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(mid_channels * pool_bins, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, W, F_dim = x.shape
        xf = x.reshape(B * W, 1, F_dim)
        hf = self.proj(self.conv(xf))
        return hf.reshape(B, W, -1)


class CNN1D(nn.Module):
    """Standalone TimeDistributed Feature-CNN baseline (temporal mean pooling, no recurrence)."""

    def __init__(self, num_features: int, num_classes: int, channels: int = 64, hidden_dim: int = 128,
                 dropout: float = 0.30, k1: int = 3, k2: int = 5):
        super().__init__()
        self.encoder = FeatureCNNEncoder(mid_channels=16, out_channels=channels, k1=k1, k2=k2, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        return self.classifier(self.encoder(x).mean(dim=1))


class LSTMClassifier(nn.Module):
    """Standalone unidirectional LSTM baseline on raw [B, W, F]."""

    def __init__(self, num_features: int, num_classes: int, hidden_dim: int = 128, dropout: float = 0.30):
        super().__init__()
        self.lstm = nn.LSTM(input_size=num_features, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        out, _ = self.lstm(x)
        return self.classifier(self.norm(out)[:, -1, :])


class BiLSTMClassifier(nn.Module):
    """Standalone bidirectional LSTM baseline on raw [B, W, F]."""

    def __init__(self, num_features: int, num_classes: int, hidden_dim: int = 128, dropout: float = 0.30):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=True
        )
        out_dim = hidden_dim * 2
        self.norm = nn.LayerNorm(out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        out, _ = self.lstm(x)
        return self.classifier(self.norm(out).mean(dim=1))


class GRUClassifier(nn.Module):
    """Standalone unidirectional GRU baseline on raw [B, W, F]."""

    def __init__(self, num_features: int, num_classes: int, hidden_dim: int = 128, dropout: float = 0.30):
        super().__init__()
        self.gru = nn.GRU(input_size=num_features, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        out, _ = self.gru(x)
        return self.classifier(self.norm(out)[:, -1, :])


class CNN_LSTM(nn.Module):
    """Hybrid TimeDistributed Feature-CNN -> Temporal LSTM baseline."""

    def __init__(self, num_features: int, num_classes: int, channels: int = 64, hidden_dim: int = 128,
                 dropout: float = 0.30, k1: int = 3, k2: int = 5):
        super().__init__()
        self.encoder = FeatureCNNEncoder(mid_channels=16, out_channels=channels, k1=k1, k2=k2, dropout=dropout)
        self.lstm = nn.LSTM(input_size=channels, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        out, _ = self.lstm(self.encoder(x))
        return self.classifier(self.norm(out)[:, -1, :])


class CNN_BiLSTM(nn.Module):
    """Hybrid TimeDistributed Feature-CNN -> Temporal BiLSTM baseline."""

    def __init__(self, num_features: int, num_classes: int, channels: int = 64, hidden_dim: int = 128,
                 dropout: float = 0.30, k1: int = 3, k2: int = 5):
        super().__init__()
        self.encoder = FeatureCNNEncoder(mid_channels=16, out_channels=channels, k1=k1, k2=k2, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=channels, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=True
        )
        out_dim = hidden_dim * 2
        self.norm = nn.LayerNorm(out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        out, _ = self.lstm(self.encoder(x))
        return self.classifier(self.norm(out).mean(dim=1))


class CNN_GRU(nn.Module):
    """
    Proposed Lightweight Orthogonal Spatio-Temporal CNN-GRU (~102K params, 0.40 MB):
      1. Horizontal TimeDistributed Feature-CNN along semantic-grouped axis F
      2. Vertical single-layer unidirectional GRU along chronological axis W + LayerNorm
      3. Lightweight learnable adaptive temporal fusion gate (H + 2 parameters)
         combining the current step hidden state and temporal attention context
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        channels: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.30,
        k1: int = 3,
        k2: int = 5,
        use_layernorm: bool = True,
        use_temporal_attn: bool = True,
    ):
        super().__init__()
        self.encoder = FeatureCNNEncoder(mid_channels=16, out_channels=channels, k1=k1, k2=k2, dropout=dropout)
        self.gru = nn.GRU(input_size=channels, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        if use_temporal_attn:
            self.attn = nn.Linear(hidden_dim, 1)
            self.fusion_logit = nn.Parameter(torch.tensor(1.5))
        else:
            self.attn = None
            self.fusion_logit = None
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _validate_temporal_input(x)
        seq = self.encoder(x)                       # [B, W, C]
        out, _ = self.gru(seq)                      # [B, W, H]
        out = self.norm(out)
        if self.attn is not None:
            weights = torch.softmax(self.attn(out), dim=1)
            ctx = (out * weights).sum(dim=1)
            alpha = torch.sigmoid(self.fusion_logit)
            pooled = alpha * out[:, -1, :] + (1.0 - alpha) * ctx
        else:
            pooled = out[:, -1, :]
        return self.classifier(pooled)


ALL_MODELS = ["cnn", "lstm", "bilstm", "gru", "cnn_lstm", "cnn_bilstm", "cnn_gru"]


def build_model(name: str, num_features: int, num_classes: int, **kwargs: Any) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return CNN1D(num_features, num_classes, **kwargs)
    if name == "lstm":
        return LSTMClassifier(num_features, num_classes, **kwargs)
    if name == "bilstm":
        return BiLSTMClassifier(num_features, num_classes, **kwargs)
    if name == "gru":
        return GRUClassifier(num_features, num_classes, **kwargs)
    if name == "cnn_lstm":
        return CNN_LSTM(num_features, num_classes, **kwargs)
    if name == "cnn_bilstm":
        return CNN_BiLSTM(num_features, num_classes, **kwargs)
    if name == "cnn_gru":
        return CNN_GRU(num_features, num_classes, **kwargs)
    raise ValueError(f"Unknown model name: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buf_bytes) / (1024 ** 2)


if __name__ == "__main__":
    x_dummy = torch.randn(4, 20, 70)
    for m_name in ALL_MODELS:
        m = build_model(m_name, num_features=70, num_classes=8)
        y = m(x_dummy)
        print(f"{m_name:11s} | out={tuple(y.shape)} | params={count_parameters(m):7,d} | size={model_size_mb(m):.3f} MB")
