"""Strictly causal dilated Temporal Convolutional Network (TCN) for quantile forecasting."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from fin_forecast.models.layers.revin import RevIN


class _CausalConv1d(nn.Module):
    """Left-padded 1D convolution so output at time t depends only on inputs <= t."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, L)
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))  # (B, C_in, L + left_pad)
        out: torch.Tensor = self.conv(x)      # (B, C_out, L)
        return out


class _ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm across channels `(B, C, L)` — strictly causal across time."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> transpose to (B, L, C) -> norm over C only -> (B, C, L)
        out: torch.Tensor = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return out


class _TemporalBlock(nn.Module):
    """Residual dilated causal conv block with per-timestep LayerNorm/GELU/Dropout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.norm1 = _ChannelLayerNorm(out_ch)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = _CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.norm2 = _ChannelLayerNorm(out_ch)
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, L) -> out: (B, C_out, L)
        out = self.drop1(F.gelu(self.norm1(self.conv1(x))))     # (B, C_out, L)
        out = self.drop2(F.gelu(self.norm2(self.conv2(out))))   # (B, C_out, L)
        return F.gelu(out + self.downsample(x))                 # (B, C_out, L)


class TCNForecaster(nn.Module):
    """Causal TCN with optional RevIN, ticker embedding, and monotonic quantile head.

    Input shape:
      - `x`: `(B, L, F)` float32 sequence ending at anchor time `t`
      - `ticker_ids`: optional `(B,)` int64 asset IDs (0 reserved for unknown)
    Output shape:
      - `(B, Q)` predicted quantiles ordered ascending when `enforce_monotonic_quantiles=True`
    """

    def __init__(
        self,
        num_features: int,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        hidden_channels: int = 48,
        num_levels: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.25,
        use_revin: bool = True,
        num_tickers: int = 0,
        ticker_embedding_dim: int = 8,
        enforce_monotonic_quantiles: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.quantiles = list(quantiles)
        self.num_quantiles = len(self.quantiles)
        self.enforce_monotonic_quantiles = enforce_monotonic_quantiles and self.num_quantiles >= 2
        self.use_revin = use_revin

        self.revin = RevIN(num_features) if use_revin else nn.Identity()

        blocks: list[nn.Module] = []
        in_ch = num_features
        for level in range(num_levels):
            dilation = 2 ** level
            blocks.append(_TemporalBlock(in_ch, hidden_channels, kernel_size, dilation, dropout))
            in_ch = hidden_channels
        self.backbone = nn.Sequential(*blocks)

        self.ticker_emb: nn.Embedding | None = None
        head_in = hidden_channels
        if num_tickers > 0 and ticker_embedding_dim > 0:
            self.ticker_emb = nn.Embedding(num_tickers + 1, ticker_embedding_dim)
            head_in += ticker_embedding_dim

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, self.num_quantiles),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Apply Kaiming normal init for convolutions, Xavier uniform for linear layers."""
        if isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return causal latent sequence `(B, hidden_channels, L)` before pooling."""
        h = self.revin(x)                                       # (B, L, F)
        out: torch.Tensor = self.backbone(h.transpose(1, 2))    # (B, C, L)
        return out

    def forward(self, x: torch.Tensor, ticker_ids: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, L, F), ticker_ids: (B,) | None
        latent_seq = self.encode_sequence(x)                    # (B, C, L)
        last_step = latent_seq[:, :, -1]                        # (B, C) causal anchor at t

        if self.ticker_emb is not None:
            if ticker_ids is None:
                ticker_ids = torch.zeros(x.size(0), dtype=torch.long, device=x.device)  # (B,)
            emb = self.ticker_emb(ticker_ids)                   # (B, E)
            last_step = torch.cat([last_step, emb], dim=-1)     # (B, C + E)

        raw: torch.Tensor = self.head(last_step)                # (B, Q)
        if not self.enforce_monotonic_quantiles:
            return raw

        # Anchor at lowest quantile and add strictly positive increments -> non-crossing (B, Q)
        base = raw[:, :1]                                       # (B, 1)
        deltas = F.softplus(raw[:, 1:])                         # (B, Q - 1)
        return torch.cat([base, base + torch.cumsum(deltas, dim=-1)], dim=-1)  # (B, Q)
