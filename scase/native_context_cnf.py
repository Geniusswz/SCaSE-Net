"""Optional native CBCT context for NewPVCNN's existing CNF."""

import torch
from torch import nn


class NativeContextCNF(nn.Module):
    """Keep the original CNF weights and condition its fusion on local voxel evidence."""

    def __init__(self, original, context_channels=27):
        super().__init__()
        self.feat_channels = original.feat_channels
        self.intensity_embed_dim = original.intensity_embed_dim
        self.intensity_embed = original.intensity_embed
        self.fuse = original.fuse
        self.gate = original.gate
        self.scale_raw = original.scale_raw
        self.context_embed = nn.Sequential(
            nn.Conv1d(context_channels, 32, 1),
            nn.SiLU(),
            nn.Conv1d(32, original.intensity_embed_dim, 1),
        )
        nn.init.zeros_(self.context_embed[-1].weight)
        nn.init.zeros_(self.context_embed[-1].bias)

    def get_scale(self):
        return self.scale_raw.sigmoid()

    def forward(self, feat, intensity, native_context=None):
        embedded = self.intensity_embed(intensity)
        if native_context is not None:
            if (native_context.ndim != 3 or native_context.shape[0] != feat.shape[0]
                    or native_context.shape[-1] != feat.shape[-1]
                    or native_context.shape[1] != self.context_embed[0].in_channels):
                raise ValueError('native_context must be [B, context_channels, N] and align with points')
            embedded = embedded + self.context_embed(native_context)
        pair = torch.cat((feat, embedded), dim=1)
        return feat + self.get_scale() * self.gate(pair) * self.fuse(pair)
