"""
A7 Asymmetric Prototype Head for New PVCNN

Core components:
1. Tail-aware: handles uncertain/boundary regions
2. Boundary-aware: explicit boundary detection
3. Prototype enhancement: asymmetric class-specific prototypes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class A7AsymmetricPrototypeHead(nn.Module):
    """
    A7-style segmentation head with three stages:
    1. Boundary-aware refinement
    2. Asymmetric prototype enhancement (pulp-focused)
    3. Tail-boundary feedback
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        boundary_feedback_scale: float = 1.0,
        prototype_dim: int = 32,
        prototype_num_modes: int = 2,
        prototype_logit_scale: float = 1.0,
        prototype_uncertainty_threshold: float = 0.25,
        prototype_gate_temperature: float = 10.0,
        prototype_boundary_temperature: float = 8.0,
        prototype_pulp_only: bool = True,
        prototype_context_scale: float = 0.75,
        refine_hidden: int = 128,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.boundary_feedback_scale = float(boundary_feedback_scale)
        self.prototype_num_modes = max(1, int(prototype_num_modes))
        self.prototype_uncertainty_threshold = float(prototype_uncertainty_threshold)
        self.prototype_gate_temperature = float(prototype_gate_temperature)
        self.prototype_boundary_temperature = float(prototype_boundary_temperature)
        self.prototype_pulp_only = bool(prototype_pulp_only)
        self.prototype_context_scale = float(prototype_context_scale)

        prototype_dim = max(4, int(prototype_dim))
        hidden = max(32, int(refine_hidden))

        # Context: features + coarse_logits + coarse_prob + uncertainty + boundary_hint
        base_context_channels = in_channels + 2 * num_classes + 2

        # ========================================
        # 1. Boundary-aware Refinement
        # ========================================

        self.refine_fuser = nn.Sequential(
            nn.Conv1d(base_context_channels, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.refine_head = nn.Conv1d(hidden, num_classes, 1)
        self.boundary_head = nn.Conv1d(hidden, 1, 1)

        # ========================================
        # 2. Asymmetric Prototype Enhancement
        # ========================================

        # Feature projection to prototype space
        self.prototype_proj = nn.Sequential(
            nn.Conv1d(in_channels, prototype_dim, 1, bias=False),
            nn.BatchNorm1d(prototype_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(prototype_dim, prototype_dim, 1, bias=False),
        )

        # Boundary prior for prototype
        self.prototype_boundary_head = nn.Sequential(
            nn.Conv1d(base_context_channels, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden, 1, 1),
        )

        # Learnable prototype tokens: [num_classes, num_modes, prototype_dim]
        self._prototype_tokens = nn.Parameter(
            torch.randn(num_classes, self.prototype_num_modes, prototype_dim)
        )
        nn.init.normal_(self._prototype_tokens, mean=0.0, std=0.02)

        # Per-class logit scale
        self._prototype_logit_scale = nn.Parameter(
            torch.full((num_classes,), float(prototype_logit_scale))
        )

    def _build_mode_weights(self, boundary_prior_prob: torch.Tensor) -> torch.Tensor:
        """
        Build mode weights based on boundary probability.

        For 2 modes: [1-p_boundary, p_boundary]
        For >2 modes: [1-p_boundary, p_boundary/(M-1), ...]
        """
        if self.prototype_num_modes == 1:
            return torch.ones(
                boundary_prior_prob.shape[0],
                1,
                boundary_prior_prob.shape[-1],
                device=boundary_prior_prob.device,
                dtype=boundary_prior_prob.dtype,
            )

        if self.prototype_num_modes == 2:
            # Mode 0: interior, Mode 1: boundary
            return torch.cat([1.0 - boundary_prior_prob, boundary_prior_prob], dim=1)

        # More than 2 modes: distribute boundary prob evenly
        tail = boundary_prior_prob.repeat(1, self.prototype_num_modes - 1, 1)
        tail = tail / float(self.prototype_num_modes - 1)
        return torch.cat([1.0 - boundary_prior_prob, tail], dim=1)

    def forward(
        self,
        features: torch.Tensor,
        coarse_logits: torch.Tensor,
        boundary_hint_logits: torch.Tensor = None,
    ):
        """
        Args:
            features: (B, C, N) - fused features
            coarse_logits: (B, num_classes, N) - base classifier output
            boundary_hint_logits: (B, 1, N) - optional boundary hint from structure branch

        Returns:
            refined_logits: (B, num_classes, N)
            aux: dict of auxiliary outputs
        """
        batch_size, _, num_points = features.shape
        has_boundary_hint = boundary_hint_logits is not None

        # ========================================
        # Stage 0: Compute coarse uncertainty
        # ========================================

        coarse_prob = torch.softmax(coarse_logits, dim=1)
        confidence = coarse_prob.max(dim=1, keepdim=True).values
        uncertainty = 1.0 - confidence

        # Boundary hint
        if boundary_hint_logits is None:
            boundary_hint_logits = torch.zeros(
                batch_size, 1, num_points, device=features.device, dtype=features.dtype
            )
        boundary_hint_prob = torch.sigmoid(boundary_hint_logits)

        # ========================================
        # Stage 1: Boundary-aware Refinement
        # ========================================

        # Build context: features + logits + prob + uncertainty + boundary_hint
        base_context = torch.cat(
            [features, coarse_logits, coarse_prob, uncertainty, boundary_hint_prob],
            dim=1
        )

        refine_feat = self.refine_fuser(base_context)
        refine_delta = self.refine_head(refine_feat)

        # Boundary detection
        boundary_logits = self.boundary_head(refine_feat)
        if has_boundary_hint:
            boundary_logits = boundary_logits + boundary_hint_logits
        boundary_prob = torch.sigmoid(boundary_logits)

        # ========================================
        # Stage 2: Asymmetric Prototype Enhancement
        # ========================================

        # Project features to prototype space
        projected_feat = F.normalize(self.prototype_proj(features), dim=1)  # (B, D, N)
        prototype_tokens = F.normalize(self._prototype_tokens, dim=-1)  # (C, M, D)

        # Compute similarity: (B, C, M, N)
        prototype_mode_logits = torch.einsum(
            "bdn,cmd->bcmn", projected_feat, prototype_tokens
        )

        # Boundary prior for prototype mode selection
        prototype_boundary_prior_logits = self.prototype_boundary_head(base_context)
        if has_boundary_hint:
            prototype_boundary_prior_logits = (
                prototype_boundary_prior_logits + boundary_hint_logits
            )
        prototype_boundary_prior_prob = torch.sigmoid(prototype_boundary_prior_logits)

        # Gating: low confidence + boundary focus + class focus
        low_conf_gate = torch.sigmoid(
            (uncertainty - self.prototype_uncertainty_threshold)
            * self.prototype_gate_temperature
        )
        boundary_focus_gate = torch.sigmoid(
            (prototype_boundary_prior_prob - 0.5)
            * self.prototype_boundary_temperature
        )

        if self.num_classes > 1:
            # For binary: focus on pulp (class 1)
            class_focus_gate = coarse_prob[:, 1:2, :]
        else:
            class_focus_gate = torch.ones_like(low_conf_gate)

        prototype_context_gate = self.prototype_context_scale * low_conf_gate * (
            0.25 + 0.75 * torch.maximum(boundary_focus_gate, class_focus_gate)
        )

        # Weight modes by boundary probability
        mode_weights = self._build_mode_weights(prototype_boundary_prior_prob)  # (B, M, N)
        weighted_mode_logits = prototype_mode_logits * mode_weights.unsqueeze(1)  # (B, C, M, N)
        prototype_logits = weighted_mode_logits.sum(dim=2)  # (B, C, N)

        # Margin: confidence of prototype prediction
        top2_scores = torch.topk(
            prototype_logits, k=min(2, self.num_classes), dim=1
        ).values
        if top2_scores.shape[1] == 1:
            prototype_margin = top2_scores[:, :1, :]
        else:
            prototype_margin = top2_scores[:, :1, :] - top2_scores[:, 1:2, :]

        # Scale and gate prototype residual
        prototype_residual = prototype_logits * self._prototype_logit_scale.view(1, -1, 1)

        if self.prototype_pulp_only and self.num_classes > 1:
            # Only apply to pulp class (class 1)
            gated_residual = torch.zeros_like(prototype_residual)
            gated_residual[:, 1:2, :] = (
                prototype_residual[:, 1:2, :] * prototype_context_gate
            )
            prototype_residual = gated_residual
        else:
            prototype_residual = prototype_residual * prototype_context_gate

        # ========================================
        # Stage 3: Tail-Boundary Feedback
        # ========================================

        # Base refinement
        refined_logits = coarse_logits + refine_delta + prototype_residual

        # Pulp feedback: boost pulp at uncertain boundary regions
        pulp_feedback = None
        if self.num_classes > 1:
            pulp_proto = (
                torch.sigmoid(prototype_logits[:, 1:2, :]) * prototype_context_gate
            )
            pulp_feedback = boundary_prob * uncertainty * (
                coarse_prob[:, 1:2, :] + pulp_proto
            )

            # Apply feedback only to pulp class
            refined_logits = torch.cat(
                [
                    refined_logits[:, :1, :],
                    refined_logits[:, 1:2, :] + self.boundary_feedback_scale * pulp_feedback,
                    refined_logits[:, 2:, :],
                ],
                dim=1,
            )

        # ========================================
        # Auxiliary outputs
        # ========================================

        aux = {
            "coarse_logits": coarse_logits,
            "coarse_prob": coarse_prob,
            "coarse_uncertainty": uncertainty,
            "boundary_logits": boundary_logits,
            "boundary_prob": boundary_prob,
            "refine_delta": refine_delta,
            "prototype_proj_feat": projected_feat,
            "prototype_mode_logits": prototype_mode_logits,
            "prototype_mode_logits_flat": prototype_mode_logits.reshape(batch_size, -1, num_points),
            "prototype_mode_weights": mode_weights,
            "prototype_logits": prototype_logits,
            "prototype_margin": prototype_margin,
            "prototype_context_gate": prototype_context_gate,
            "prototype_boundary_prior_logits": prototype_boundary_prior_logits,
            "prototype_boundary_prior_prob": prototype_boundary_prior_prob,
            "prototype_boundary_focus_gate": boundary_focus_gate,
            "prototype_low_conf_gate": low_conf_gate,
            "prototype_residual": prototype_residual,
            "prototype_tokens": self._prototype_tokens,
            "pulp_feedback": pulp_feedback,
        }

        if has_boundary_hint:
            aux["structure_boundary_logits"] = boundary_hint_logits
            aux["structure_boundary_prob"] = boundary_hint_prob

        return refined_logits, aux
