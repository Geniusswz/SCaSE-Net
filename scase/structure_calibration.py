"""
Structure Calibration Module

Point-wise adaptive calibration with signed gate.
Allows both enhancement (G_s > 0) and suppression (G_s < 0) of structure features.
"""

import torch
import torch.nn as nn


class StructureCalibration(nn.Module):
    """
    Structure Calibration with signed gate.

    Key design:
    - Point-wise calibration (not global SE-style)
    - Signed gate: G_s ∈ [-1, 1]
    - Output: F_s_cal = (1 + G_s) ⊙ F_s, scale range [0, 2]

    Input:  B×64×N
    Output: B×64×N (calibrated)
    """

    def __init__(self, channels=64, reduction=4):
        super().__init__()
        self.channels = channels
        hidden = max(8, channels // reduction)  # 64 // 4 = 16

        # Calibration network: 64 → 16 → 64
        self.calibration_net = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, F_s):
        """
        Args:
            F_s: (B, 64, N) structure features

        Returns:
            F_s_cal: (B, 64, N) calibrated structure features
        """
        # Compute signed gate: G_s = 2*sigmoid(·) - 1 ∈ [-1, 1]
        raw_gate = self.calibration_net(F_s)
        G_s = 2.0 * torch.sigmoid(raw_gate) - 1.0  # Range: [-1, 1]

        # Calibrated output: F_s_cal = F_s + G_s ⊙ F_s = (1 + G_s) ⊙ F_s
        F_s_cal = F_s + G_s * F_s

        return F_s_cal
