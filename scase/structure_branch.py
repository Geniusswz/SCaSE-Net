"""
Relation-Conditioned Continuous Spatial Structure Convolution

Replaces the voxel branch in original PVCNN S0 stage.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationConditionedStructureConv(nn.Module):
    """
    Continuous spatial structure convolution using relation-conditioned weighting.

    NOW WITH TWO-STAGE AGGREGATION:
    - Stage 1: First local aggregation on raw input (4D) → F_s1 (64D)
    - Stage 2: Second local aggregation on F_s1 (64D) → M_s2 (64D)
    - Residual: F_s2 = F_s1 + M_s2

    Key design:
    - KNN neighborhood: K=16 (excludes self, computed once)
    - Edge relation: e_ij = [Δx, Δy, Δz, ΔI] (reused for both stages)
    - Relation → weights: channel-wise softmax over neighbors (independent for each stage)
    - Aggregation: weighted sum of neighbor values

    Input:  B×4×8192 [x, y, z, intensity]
    Output: B×64×8192 (F_s2 after two-stage aggregation)
    """

    def __init__(self, in_channels=4, out_channels=64, k=16, relation_hidden=32):
        super().__init__()
        self.k = k
        self.in_channels = in_channels
        self.out_channels = out_channels

        # ========================================
        # Stage 1: First local aggregation
        # ========================================

        # Relation WeightNet 1: 4 → 32 → 64
        self.relation_mlp1 = nn.Sequential(
            nn.Conv2d(4, relation_hidden, 1, bias=False),
            nn.BatchNorm2d(relation_hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(relation_hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Value projection 1: 4 → 64
        self.value_proj1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # ========================================
        # Stage 2: Second local aggregation
        # ========================================

        # Relation WeightNet 2: 4 → 32 → 64 (INDEPENDENT parameters)
        self.relation_mlp2 = nn.Sequential(
            nn.Conv2d(4, relation_hidden, 1, bias=False),
            nn.BatchNorm2d(relation_hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(relation_hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Value projection 2: 64 → 64
        self.value_proj2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @staticmethod
    def knn(xyz, k):
        """
        Find K nearest neighbors using xyz coordinates only.

        Args:
            xyz: (B, 3, N)
            k: number of neighbors

        Returns:
            idx: (B, N, K) neighbor indices
        """
        # Compute pairwise distance
        inner = -2 * torch.matmul(xyz.transpose(2, 1), xyz)  # (B, N, N)
        xx = torch.sum(xyz ** 2, dim=1, keepdim=True)  # (B, 1, N)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)  # (B, N, N)

        # Top k+1 to include self, then remove self
        idx = pairwise_distance.topk(k=k+1, dim=-1)[1]  # (B, N, k+1)
        idx = idx[:, :, 1:]  # Remove self, keep (B, N, k)

        return idx

    def compute_edge_relation(self, x, idx):
        """
        Compute edge relation features: e_ij = [Δx, Δy, Δz, ΔI]

        Args:
            x: (B, 4, N) input features [x, y, z, I]
            idx: (B, N, K) neighbor indices

        Returns:
            edge_feat: (B, 4, N, K) edge relation features
        """
        b, c, n = x.shape
        k = idx.shape[-1]
        device = x.device

        # Prepare indexing
        idx_base = torch.arange(0, b, device=device).view(-1, 1, 1) * n
        idx_flat = (idx + idx_base).view(-1)

        # Gather neighbors
        x_trans = x.transpose(2, 1).contiguous()  # (B, N, 4)
        neighbors = x_trans.view(b * n, c)[idx_flat, :].view(b, n, k, c)  # (B, N, K, 4)

        # Compute difference: neighbor - center
        center = x_trans.unsqueeze(2)  # (B, N, 1, 4)
        edge_feat = neighbors - center  # (B, N, K, 4)

        # Reshape to (B, 4, N, K)
        edge_feat = edge_feat.permute(0, 3, 1, 2).contiguous()

        return edge_feat

    def gather_neighbors(self, x, idx):
        """
        Gather neighbor features using KNN indices.

        Args:
            x: (B, C, N)
            idx: (B, N, K)

        Returns:
            neighbors: (B, C, N, K)
        """
        b, c, n = x.shape
        k = idx.shape[-1]
        device = x.device

        idx_base = torch.arange(0, b, device=device).view(-1, 1, 1) * n
        idx_flat = (idx + idx_base).view(-1)

        x_trans = x.transpose(2, 1).contiguous()  # (B, N, C)
        neighbors = x_trans.view(b * n, c)[idx_flat, :].view(b, n, k, c)
        neighbors = neighbors.permute(0, 3, 1, 2).contiguous()  # (B, C, N, K)

        return neighbors

    def forward(self, x):
        """
        Two-stage local aggregation.

        Args:
            x: (B, 4, N) input point cloud [x, y, z, intensity]

        Returns:
            F_s2: (B, 64, N) structure features after two-stage aggregation
            knn_idx: (B, N, K) KNN indices for loss computation
            F_s1: (B, 64, N) intermediate features after first aggregation
            M_s2: (B, 64, N) delta from second aggregation
        """
        b, c, n = x.shape
        assert c == 4, f"Expected 4 channels [x,y,z,I], got {c}"

        # ========================================
        # Compute KNN and edge features (once, shared by both stages)
        # ========================================

        # Step 1: KNN on xyz only
        xyz = x[:, :3, :]  # (B, 3, N)
        idx = self.knn(xyz, self.k)  # (B, N, K)

        # Step 2: Compute edge relation e_ij = [Δx, Δy, Δz, ΔI]
        edge_feat = self.compute_edge_relation(x, idx)  # (B, 4, N, K)

        # ========================================
        # Stage 1: First local aggregation (from raw input)
        # ========================================

        # Step 3: Relation WeightNet 1
        L1_ij = self.relation_mlp1(edge_feat)  # (B, 64, N, K)

        # Step 4: Channel-wise softmax over K neighbors
        w1_ij = F.softmax(L1_ij, dim=-1)  # (B, 64, N, K)

        # Step 5: Value projection 1
        H1 = self.value_proj1(x)  # (B, 64, N)

        # Step 6: Gather neighbor values
        H1_neighbors = self.gather_neighbors(H1, idx)  # (B, 64, N, K)

        # Step 7: Weighted aggregation
        F_s1 = (w1_ij * H1_neighbors).sum(dim=-1)  # (B, 64, N)

        # ========================================
        # Stage 2: Second local aggregation (on F_s1)
        # ========================================

        # Step 8: Relation WeightNet 2 (REUSES same edge_feat, but INDEPENDENT parameters)
        L2_ij = self.relation_mlp2(edge_feat)  # (B, 64, N, K)

        # Step 9: Channel-wise softmax over K neighbors (INDEPENDENT weights)
        w2_ij = F.softmax(L2_ij, dim=-1)  # (B, 64, N, K)

        # Step 10: Value projection 2 (operates on F_s1)
        H2 = self.value_proj2(F_s1)  # (B, 64, N)

        # Step 11: Gather neighbor values
        H2_neighbors = self.gather_neighbors(H2, idx)  # (B, 64, N, K)

        # Step 12: Weighted aggregation
        M_s2 = (w2_ij * H2_neighbors).sum(dim=-1)  # (B, 64, N)

        # ========================================
        # Residual fusion
        # ========================================

        F_s2 = F_s1 + M_s2  # (B, 64, N)

        return F_s2, idx, F_s1, M_s2
