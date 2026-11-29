"""
Spectral Branch for New PVCNN

This module processes offline-precomputed spectral encodings (HKS - Heat Kernel Signature)
to extract global geometric topology features.

Input: spectral encoding (B×8×N) - HKS with 8 time scales
Output: spectral features (B×64×N) - global topology features

Key Design:
- Two-layer MLP: 8→32→64
- Second layer (32→64) uses small random initialization (std=0.01) to participate in learning from start
- No pooling or downsampling - maintains per-point resolution
"""

import torch
import torch.nn as nn


class SpectralBranch(nn.Module):
    """
    Spectral Branch: Process HKS spectral encoding to extract global topology features.

    Architecture:
        Conv1d: 8 → 32
        BatchNorm + LeakyReLU(0.2)
        Conv1d: 32 → 64  (small random init, std=0.01)

    Args:
        in_channels: Input spectral encoding dimension (default: 8 for HKS)
        hidden_channels: Hidden layer dimension (default: 32)
        out_channels: Output feature dimension (default: 64)

    Input:
        spectral: (B, 8, N) - HKS spectral encoding

    Output:
        F_spec: (B, 64, N) - global topology features
    """

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 32,
        out_channels: int = 64,
        spectral_init: float = 0.01
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.spectral_init = spectral_init

        # First layer: 8 → 32
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)

        # Second layer: 32 → 64 (ZERO-INITIALIZED)
        self.conv2 = nn.Conv1d(hidden_channels, out_channels, kernel_size=1, bias=True)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """
        Initialize weights.

        Key: conv2 uses configurable initialization (std=spectral_init).
        - std=0: zero initialization, spectral features start from zero
        - std>0: small random initialization, allows spectral features to participate from start
        """
        # conv1: default initialization (Kaiming)
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='leaky_relu', a=0.2)
        if self.conv1.bias is not None:
            nn.init.zeros_(self.conv1.bias)

        # conv2: configurable initialization
        if self.spectral_init == 0:
            # Zero initialization: spectral features start from zero
            nn.init.zeros_(self.conv2.weight)
        else:
            # Small random initialization: spectral features participate from start
            nn.init.normal_(self.conv2.weight, mean=0.0, std=self.spectral_init)

        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(self, spectral: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            spectral: (B, 8, N) - HKS spectral encoding

        Returns:
            F_spec: (B, 64, N) - global topology features
        """
        # Input validation
        B, C, N = spectral.shape
        assert C == self.in_channels, f"Expected {self.in_channels} channels, got {C}"

        # First layer: 8 → 32
        x = self.conv1(spectral)  # (B, 32, N)
        x = self.bn1(x)
        x = self.act1(x)

        # Second layer: 32 → 64 (small random init)
        F_spec = self.conv2(x)  # (B, 64, N)

        return F_spec

    def extra_repr(self) -> str:
        """Extra representation for print."""
        return (f'in_channels={self.in_channels}, '
                f'hidden_channels={self.hidden_channels}, '
                f'out_channels={self.out_channels}, '
                f'small_init=True (conv2, std=0.01)')
