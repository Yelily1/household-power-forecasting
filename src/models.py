from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        horizon: int,
        hidden_size: int = 56,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.encoder(x)
        return self.head(output[:, -1, :])


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        horizon: int,
        d_model: int = 56,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.positional = PositionalEncoding(d_model=d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.positional(h)
        h = self.encoder(h)
        return self.head(h[:, -1, :])


class GatedResidualTransformerForecaster(nn.Module):
    """Transformer with target shortcut and adaptive residual gates.

    The temporal Transformer captures nonlinear context, while direct linear
    and last-value branches preserve strong low-frequency information in this
    small daily dataset.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        d_model: int = 56,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.positional = PositionalEncoding(d_model=d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.transformer_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.target_shortcut = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.feature_shortcut = nn.Sequential(
            nn.LayerNorm(input_len * n_features),
            nn.Linear(input_len * n_features, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(n_features * 3),
            nn.Linear(n_features * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.positional(h)
        h = self.encoder(h)
        transformer_forecast = self.transformer_head(h[:, -1, :])
        target_forecast = self.target_shortcut(x[:, :, 0])
        feature_forecast = self.feature_shortcut(x.flatten(start_dim=1))
        last_value = x[:, -1, 0].unsqueeze(-1).expand_as(target_forecast)
        context = torch.cat([x[:, -1, :], x[:, -7:, :].mean(dim=1), x.std(dim=1)], dim=-1)
        weights = self.gate(context)
        return (
            weights[:, 0:1] * transformer_forecast
            + weights[:, 1:2] * target_forecast
            + weights[:, 2:3] * feature_forecast
            + weights[:, 3:4] * last_value
        )


class RevINTransformerForecaster(nn.Module):
    """Transformer with reversible instance normalization.

    RevIN normalizes each input window by its own statistics and restores the
    prediction to the target scale, which helps when household consumption has
    shifting local levels.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        d_model: int = 56,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.12,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.eps = eps
        self.input_proj = nn.Linear(n_features, d_model)
        self.positional = PositionalEncoding(d_model=d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp_min(self.eps)
        x_norm = (x - mean) / std
        h = self.input_proj(x_norm)
        h = self.positional(h)
        h = self.encoder(h)
        y_norm = self.head(h[:, -1, :])
        target_mean = mean[:, :, 0].squeeze(1).unsqueeze(-1)
        target_std = std[:, :, 0].squeeze(1).unsqueeze(-1)
        return y_norm * target_std + target_mean


class VariableForecastMixer(nn.Module):
    def __init__(self, n_features: int, input_len: int, hidden_size: int = 64, dropout: float = 0.10):
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )
        self.component_gate = nn.Sequential(
            nn.LayerNorm(n_features * 3),
            nn.Linear(n_features * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor, variable_forecast: torch.Tensor, target_forecast: torch.Tensor) -> torch.Tensor:
        variable_weights = torch.softmax(self.gate(x.transpose(1, 2)), dim=1)
        exogenous_forecast = (variable_forecast * variable_weights).sum(dim=1)
        context = torch.cat([x[:, -1, :], x[:, -7:, :].mean(dim=1), x.std(dim=1)], dim=-1)
        comp_weights = self.component_gate(context)
        return comp_weights[:, 0:1] * target_forecast + comp_weights[:, 1:2] * exogenous_forecast


class PatchTSTForecaster(nn.Module):
    """Patch-based Transformer inspired by PatchTST.

    Each variable is split into short temporal patches and encoded with shared
    Transformer weights. A small gate then decides how much each variable
    contributes to the target power forecast.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_features = n_features
        self.n_patches = 1 + (input_len - patch_len) // stride
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.positional = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.target_head = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.mixer = VariableForecastMixer(n_features, input_len, hidden_size=64, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        patches = x.transpose(1, 2).unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches.contiguous().view(batch_size * self.n_features, self.n_patches, self.patch_len)
        h = self.patch_proj(patches) + self.positional
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        variable_forecast = self.head(h).view(batch_size, self.n_features, -1)
        target_forecast = self.target_head(x[:, :, 0])
        return self.mixer(x, variable_forecast, target_forecast)


class ITransformerForecaster(nn.Module):
    """Inverted Transformer inspired by iTransformer.

    The time axis of each variable is embedded as one token, so self-attention
    models relationships between variables instead of neighboring dates.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        d_model: int = 56,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.value_embedding = nn.Linear(input_len, d_model)
        self.variable_embedding = nn.Parameter(torch.zeros(1, n_features, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.target_head = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.mixer = VariableForecastMixer(n_features, input_len, hidden_size=64, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.value_embedding(x.transpose(1, 2)) + self.variable_embedding
        h = self.encoder(h)
        variable_forecast = self.head(h)
        target_forecast = self.target_head(x[:, :, 0])
        return self.mixer(x, variable_forecast, target_forecast)


class DecompTransformerForecaster(nn.Module):
    """Autoformer-inspired decomposition Transformer.

    The model separates trend and residual series with a moving average, sends
    residual dynamics through a temporal Transformer, and predicts target trend
    with a direct linear head.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        d_model: int = 56,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.12,
        trend_kernel: int = 25,
    ):
        super().__init__()
        self.trend_kernel = trend_kernel
        self.input_proj = nn.Linear(n_features, d_model)
        self.positional = PositionalEncoding(d_model=d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.residual_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.trend_head = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, horizon),
        )
        self.direct_head = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        self.component_gate = nn.Sequential(
            nn.LayerNorm(n_features * 3),
            nn.Linear(n_features * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
            nn.Softmax(dim=-1),
        )

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.trend_kernel // 2
        z = F.pad(x.transpose(1, 2), (pad, pad), mode="replicate")
        return F.avg_pool1d(z, kernel_size=self.trend_kernel, stride=1).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trend = self.moving_average(x)
        residual = x - trend
        h = self.input_proj(residual)
        h = self.positional(h)
        h = self.encoder(h)
        residual_forecast = self.residual_head(h[:, -1, :])
        trend_forecast = self.trend_head(trend[:, :, 0])
        direct_forecast = self.direct_head(x[:, :, 0])
        context = torch.cat([x[:, -1, :], x[:, -7:, :].mean(dim=1), x.std(dim=1)], dim=-1)
        weights = self.component_gate(context)
        return (
            weights[:, 0:1] * (trend_forecast + residual_forecast)
            + weights[:, 1:2] * direct_forecast
            + weights[:, 2:3] * trend_forecast
        )


class DLinearForecaster(nn.Module):
    """Target-channel DLinear baseline with trend/seasonal decomposition."""

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        trend_kernel: int = 25,
    ):
        super().__init__()
        self.trend_kernel = trend_kernel
        self.seasonal_linear = nn.Linear(input_len, horizon)
        self.trend_linear = nn.Linear(input_len, horizon)

    def moving_average(self, target: torch.Tensor) -> torch.Tensor:
        pad = self.trend_kernel // 2
        z = F.pad(target.unsqueeze(1), (pad, pad), mode="replicate")
        return F.avg_pool1d(z, kernel_size=self.trend_kernel, stride=1).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = x[:, :, 0]
        trend = self.moving_average(target)
        seasonal = target - trend
        return self.seasonal_linear(seasonal) + self.trend_linear(trend)


class NLinearForecaster(nn.Module):
    """Normalized linear model that predicts changes from the last value."""

    def __init__(self, n_features: int, horizon: int, input_len: int = 90):
        super().__init__()
        self.linear = nn.Linear(input_len, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = x[:, :, 0]
        last = target[:, -1:].detach()
        return self.linear(target - last) + last


class DGLinearForecaster(nn.Module):
    """Decomposition-Gated Linear forecaster for the open-ended model part.

    Inspired by recent decomposition-based time-series models, it separates
    trend and seasonal residual components, predicts each variable with linear
    multi-step heads, and learns variable gates to fuse exogenous information
    into the target forecast.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        input_len: int = 90,
        hidden_size: int = 64,
        dropout: float = 0.10,
        trend_kernel: int = 25,
    ):
        super().__init__()
        self.trend_kernel = trend_kernel
        self.seasonal_linear = nn.Linear(input_len, horizon)
        self.trend_linear = nn.Linear(input_len, horizon)
        self.target_linear = nn.Linear(input_len, horizon)
        self.feature_gate = nn.Sequential(
            nn.LayerNorm(input_len),
            nn.Linear(input_len, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )
        self.component_gate = nn.Sequential(
            nn.LayerNorm(n_features * 3),
            nn.Linear(n_features * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 3),
            nn.Softmax(dim=-1),
        )

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.trend_kernel // 2
        z = F.pad(x.transpose(1, 2), (pad, pad), mode="replicate")
        return F.avg_pool1d(z, kernel_size=self.trend_kernel, stride=1).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trend = self.moving_average(x)
        seasonal = x - trend

        seasonal_pred = self.seasonal_linear(seasonal.transpose(1, 2))
        trend_pred = self.trend_linear(trend.transpose(1, 2))
        variable_pred = seasonal_pred + trend_pred
        variable_weights = torch.softmax(self.feature_gate(x.transpose(1, 2)), dim=1)
        exogenous_forecast = (variable_pred * variable_weights).sum(dim=1)

        target_forecast = self.target_linear(x[:, :, 0])
        context = torch.cat([x[:, -1, :], x[:, -7:, :].mean(dim=1), x.std(dim=1)], dim=-1)
        comp_weights = self.component_gate(context)
        last_value = x[:, -1, 0].unsqueeze(-1).expand_as(target_forecast)
        return (
            comp_weights[:, 0:1] * target_forecast
            + comp_weights[:, 1:2] * exogenous_forecast
            + comp_weights[:, 2:3] * last_value
        )


def build_model(name: str, n_features: int, horizon: int) -> nn.Module:
    if name == "lstm":
        return LSTMForecaster(n_features=n_features, horizon=horizon)
    if name == "transformer":
        return TransformerForecaster(n_features=n_features, horizon=horizon)
    if name == "lowdrop_transformer":
        return TransformerForecaster(n_features=n_features, horizon=horizon, dropout=0.05)
    if name == "wide_transformer":
        return TransformerForecaster(n_features=n_features, horizon=horizon, d_model=96, nhead=4, dropout=0.10)
    if name == "mid_transformer":
        return TransformerForecaster(n_features=n_features, horizon=horizon, d_model=72, nhead=4, dropout=0.10)
    if name == "shallow_transformer":
        return TransformerForecaster(
            n_features=n_features,
            horizon=horizon,
            d_model=56,
            nhead=4,
            num_layers=1,
            dropout=0.10,
        )
    if name == "compact_transformer":
        return TransformerForecaster(
            n_features=n_features,
            horizon=horizon,
            d_model=48,
            nhead=4,
            num_layers=1,
            dropout=0.08,
        )
    if name == "gated_transformer":
        return GatedResidualTransformerForecaster(n_features=n_features, horizon=horizon)
    if name == "revin_transformer":
        return RevINTransformerForecaster(n_features=n_features, horizon=horizon)
    if name == "patchtst":
        return PatchTSTForecaster(n_features=n_features, horizon=horizon)
    if name == "itransformer":
        return ITransformerForecaster(n_features=n_features, horizon=horizon)
    if name == "decomp_transformer":
        return DecompTransformerForecaster(n_features=n_features, horizon=horizon)
    if name == "dlinear":
        return DLinearForecaster(n_features=n_features, horizon=horizon)
    if name == "nlinear":
        return NLinearForecaster(n_features=n_features, horizon=horizon)
    if name == "dglinear":
        return DGLinearForecaster(n_features=n_features, horizon=horizon)
    raise ValueError(f"Unknown model: {name}")
