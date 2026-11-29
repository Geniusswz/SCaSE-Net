"""
Intensity-Conditioned CNF (Conditional Network Fusion)

Explicitly incorporates raw intensity prior into feature fusion.
"""

import torch
import torch.nn as nn


class IntensityConditionedCNF(nn.Module):
    """
    Intensity-conditioned CNF module.

    Key design:
    - Extract intensity from raw input: B×1×N
    - Intensity embedding: 1 → 16 → 16
    - Internal fusion: concat(F_1472, E_I) → B×1488×N
    - Output: B×1472×N (maintains interface compatibility)

    Args:
        feat_channels: main feature channels (1472)
        intensity_embed_dim: intensity embedding dimension (16)
        hidden_channels: CNF hidden dimension (128)
        scale_init: initial learnable scale (0.10)
    """

    def __init__(
        self,
        feat_channels=1472,
        intensity_embed_dim=16,
        hidden_channels=128,
        scale_init=0.10,
    ):
        super().__init__()
        self.feat_channels = feat_channels
        self.intensity_embed_dim = intensity_embed_dim

        # Intensity embedding: 1 → 16 → 16
        self.intensity_embed = nn.Sequential(
            nn.Conv1d(1, intensity_embed_dim, 1, bias=False),
            nn.BatchNorm1d(intensity_embed_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(intensity_embed_dim, intensity_embed_dim, 1, bias=False),
            nn.BatchNorm1d(intensity_embed_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Internal pair channels: 1472 + 16 = 1488
        pair_channels = feat_channels + intensity_embed_dim

        # CNF fusion network
        self.fuse = nn.Sequential(
            nn.Conv1d(pair_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_channels, feat_channels, 1, bias=False),
            nn.BatchNorm1d(feat_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # CNF gate network
        self.gate = nn.Sequential(
            nn.Conv1d(pair_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_channels, feat_channels, 1, bias=False),
            nn.BatchNorm1d(feat_channels),
            nn.Sigmoid(),
        )

        # Learnable scale parameter
        # Initialize to scale_init, range [0, 1] via sigmoid
        init_val = max(1e-4, min(float(scale_init), 0.99))
        raw = torch.log(torch.tensor(init_val / (1.0 - init_val), dtype=torch.float32))
        self.scale_raw = nn.Parameter(raw)

    def get_scale(self):
        """Get current learnable scale value."""
        return torch.sigmoid(self.scale_raw)

    def forward(self, feat, intensity):
        """
        Args:
            feat: (B, 1472, N) multi-scale fused features
            intensity: (B, 1, N) raw intensity values

        Returns:
            F_CNF: (B, 1472, N) intensity-conditioned features
        """
        # Intensity embedding
        E_I = self.intensity_embed(intensity)  # (B, 16, N)

        # Concatenate
        pair = torch.cat([feat, E_I], dim=1)  # (B, 1488, N)

        # Compute delta and gate
        delta = self.fuse(pair)  # (B, 1472, N)
        gate = self.gate(pair)   # (B, 1472, N)

        # Residual connection with learnable scale
        scale = self.get_scale()
        F_CNF = feat + scale * gate * delta

        return F_CNF
