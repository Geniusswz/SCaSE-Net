"""SCaSE-Net segmentation network and its point–voxel backbone interface."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .a7_head import A7AsymmetricPrototypeHead
from .intensity_cnf import IntensityConditionedCNF
from .spectral_branch import SpectralBranch
from .structure_branch import RelationConditionedStructureConv
from .structure_calibration import StructureCalibration


# Upstream PVCNN imports its CUDA operators through the top-level "modules" package.
backbone_root = Path(os.environ.get("PVCNN_ROOT", Path(__file__).resolve().parents[1] / "pvcnn")).resolve()
utils_path = backbone_root / "models/utils.py"
if not utils_path.is_file():
    raise ImportError("Set PVCNN_ROOT to the PVCNN checkout described in the README.")
sys.path.insert(0, str(backbone_root))
spec = spec_from_file_location("scase_pvcnn_utils", utils_path)
pvcnn_utils = module_from_spec(spec)
spec.loader.exec_module(pvcnn_utils)
create_mlp_components = pvcnn_utils.create_mlp_components
create_pointnet_components = pvcnn_utils.create_pointnet_components


__all__ = ["NewPVCNN"]


class NewPVCNN(nn.Module):
    """
    New PVCNN with Spectral-Enhanced Point Branch and Continuous Structure Convolution.

    Architecture:
    - New S0:
      * Point Branch (dual-path): Raw Path (4→64) + Spectral Path (8→32→64) → F_p
      * Structure Branch: Two-stage KNN aggregation → F_local
      * Fusion: F0 = F_p + F_local = F_raw + F_spec + F_local
    - S1-S4: PVConv Backbone (FROM ORIGINAL, first stage removed)
    - Global: MaxPool + MLP (FROM ORIGINAL)
    - Fusion: [F0, F1, F2, F3, F4, Fg] = 64+64+64+128+1024+128 = 1472
    - Intensity-conditioned CNF (NEW)
    - Pointwise pulp classifier

    Input:
      - points: B×4×8192 [x, y, z, intensity]
      - spectral: B×8×8192 [HKS encoding] (optional, only if use_spectral=True)
    Output: B×2×8192 segmentation logits
    """

    # Backbone blocks configuration (S1-S4 only)
    # Original first stage PVConv(64, res=32) is REMOVED — it is replaced by New S0
    # (RelationConditionedStructureConv + StructureCalibration) computed separately in forward().
    # Expands to exactly 4 layers: PVConv(64->64,res16), PVConv(64->64,res16), PVConv(64->128,res16), SharedMLP(128->1024)
    blocks = ((64, 2, 16), (128, 1, 16), (1024, 1, None))

    def __init__(
        self,
        num_classes=2,
        extra_feature_channels=1,
        width_multiplier=1,
        voxel_resolution_multiplier=1,
        # Spectral branch params
        use_spectral=False,
        spectral_channels=8,
        spectral_hidden=32,
        spectral_init=0.01,
        # Structure branch params
        use_structure_branch=True,  # NEW: Switch to enable/disable Structure Branch
        structure_k=16,
        structure_hidden=32,
        # Intensity CNF params
        use_cnf=True,  # NEW: Switch to enable/disable Intensity CNF
        intensity_embed_dim=16,
        cnf_hidden=128,
        cnf_scale_init=0.10,
        # A7 TBP params
        use_tbp=False,  # Legacy refinement switch; disabled in the paper configurations.
        boundary_feedback_scale=1.0,
        prototype_dim=32,
        prototype_num_modes=2,
        prototype_logit_scale=1.0,
        prototype_uncertainty_threshold=0.25,
        prototype_gate_temperature=10.0,
        prototype_boundary_temperature=8.0,
        prototype_pulp_only=True,
        prototype_context_scale=0.75,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = extra_feature_channels + 3  # xyz + intensity
        self.use_spectral = use_spectral
        self.use_structure_branch = use_structure_branch
        self.use_cnf = use_cnf  # NEW: Store CNF switch
        self.use_tbp = use_tbp  # NEW: Store TBP switch

        # ========================================
        # S0: Point Branch (Dual-Path if use_spectral=True) + Structure Branch (NEW)
        # ========================================

        # Raw Point Branch: 4 → 64 (SharedMLP)
        self.point_branch = nn.Sequential(
            nn.Conv1d(4, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Spectral Branch: 8 → 32 → 64 (configurable initialization, optional)
        if use_spectral:
            self.spectral_branch = SpectralBranch(
                in_channels=spectral_channels,
                hidden_channels=spectral_hidden,
                out_channels=64,
                spectral_init=spectral_init,
            )
        else:
            self.spectral_branch = None

        # Structure Branch: 4 → 64 (Relation-conditioned conv) - Conditional creation
        if use_structure_branch:
            self.structure_branch = RelationConditionedStructureConv(
                in_channels=4,
                out_channels=64,
                k=structure_k,
                relation_hidden=structure_hidden,
            )
            # Structure Calibration
            self.structure_calibration = StructureCalibration(
                channels=64,
                reduction=4,
            )
        else:
            self.structure_branch = None
            self.structure_calibration = None

        # ========================================
        # S1-S4: PVConv Backbone (FROM ORIGINAL, first stage removed — replaced by New S0)
        # ========================================

        if create_pointnet_components is not None:
            layers, channels_point, concat_channels_point = create_pointnet_components(
                blocks=self.blocks,
                in_channels=64,  # Input from New S0 output (F0)
                with_se=False,
                width_multiplier=width_multiplier,
                voxel_resolution_multiplier=voxel_resolution_multiplier,
            )
            self.point_features = nn.ModuleList(layers)
            self.concat_channels_point = concat_channels_point
        else:
            raise RuntimeError("PVCNN components not available. Check import paths.")

        # ========================================
        # Global Branch (FROM ORIGINAL)
        # ========================================

        if create_mlp_components is not None:
            layers, channels_cloud = create_mlp_components(
                in_channels=channels_point,
                out_channels=[256, 128],
                classifier=False,
                dim=1,
                width_multiplier=width_multiplier,
            )
            self.cloud_features = nn.Sequential(*layers)
        else:
            raise RuntimeError("PVCNN components not available. Check import paths.")

        # F0 (New S0 output, 64 channels) is concatenated separately in forward(),
        # in addition to the backbone (S1-S4) and global branch outputs.
        # Total fused channels: F0(64) + concat_channels_point(1280) + channels_cloud(128) = 1472
        s0_channels = 64
        fused_channels = s0_channels + concat_channels_point + channels_cloud
        assert fused_channels == 1472, f"Expected 1472 channels, got {fused_channels}"

        # ========================================
        # Intensity-conditioned CNF (NEW) - Conditional creation
        # ========================================

        if use_cnf:
            self.intensity_cnf = IntensityConditionedCNF(
                feat_channels=fused_channels,
                intensity_embed_dim=intensity_embed_dim,
                hidden_channels=cnf_hidden,
                scale_init=cnf_scale_init,
            )
        else:
            self.intensity_cnf = None

        # ========================================
        # Classifier (FROM ORIGINAL)
        # ========================================

        if create_mlp_components is not None:
            layers, _ = create_mlp_components(
                in_channels=fused_channels,
                out_channels=[512, 0.3, 256, 0.3, num_classes],
                classifier=True,
                dim=2,
                width_multiplier=width_multiplier,
            )
            self.classifier = nn.Sequential(*layers)
        else:
            raise RuntimeError("PVCNN components not available. Check import paths.")

        # ========================================
        # A7 TBP Head (REIMPLEMENTED) - Conditional creation
        # ========================================

        if use_tbp:
            self.a7_head = A7AsymmetricPrototypeHead(
                in_channels=fused_channels,
                num_classes=num_classes,
                boundary_feedback_scale=boundary_feedback_scale,
                prototype_dim=prototype_dim,
                prototype_num_modes=prototype_num_modes,
                prototype_logit_scale=prototype_logit_scale,
            prototype_uncertainty_threshold=prototype_uncertainty_threshold,
            prototype_gate_temperature=prototype_gate_temperature,
            prototype_boundary_temperature=prototype_boundary_temperature,
            prototype_pulp_only=prototype_pulp_only,
            prototype_context_scale=prototype_context_scale,
            refine_hidden=128,
        )
        else:
            self.a7_head = None

    def forward(self, inputs, spectral=None, native_context=None):
        """
        Args:
            inputs: dict or tensor
                If dict: inputs['features'] = (B, 4, N)
                If tensor: inputs = (B, 4, N)
            spectral: (B, 8, N) HKS spectral encoding (required if use_spectral=True)
            native_context: (B, 19, N) CBCT descriptors for a model created with
                the shared context encoder in scase.training.make_model.

        Returns:
            seg_logits: (B, num_classes, N)
            aux: dict of auxiliary outputs
        """
        # Extract input tensor
        if isinstance(inputs, dict):
            inputs = inputs["features"]

        raw_inputs = inputs  # B×4×8192
        coords = inputs[:, :3, :]  # xyz
        intensity = inputs[:, 3:4, :]  # intensity

        # ========================================
        # New S0: Point Branch (Dual-Path) + Structure Branch (NEW)
        # ========================================

        # Raw Point Path: 4 → 64
        F_raw = self.point_branch(raw_inputs)  # B×64×8192
        raw_evidence = self.native_encoder(native_context) if native_context is not None else None
        if raw_evidence is not None:
            F_raw = F_raw + self.native_s0(raw_evidence)

        # Spectral Path: 8 → 32 → 64 (if enabled)
        if self.use_spectral:
            if spectral is None:
                raise ValueError("spectral encoding is required when use_spectral=True")
            F_spec = self.spectral_branch(spectral)  # B×64×8192
        else:
            F_spec = 0  # No spectral contribution

        # Point Branch Fusion: F_p = F_raw + F_spec
        F_p = F_raw + F_spec  # B×64×8192

        # Structure branch (TWO-STAGE aggregation) - Conditional execution
        if self.use_structure_branch:
            F_s2, knn_idx, F_s1, M_s2 = self.structure_branch(raw_inputs)
            # F_s2: B×64×8192 (after two-stage aggregation)
            # knn_idx: (B, N, K) for loss computation
            # F_s1: B×64×8192 (after first stage)
            # M_s2: B×64×8192 (delta from second stage)

            # Structure calibration (operates on F_s2)
            F_local = self.structure_calibration(F_s2)  # B×64×8192

            # S0 Fusion: F0 = F_p + F_local = F_raw + F_spec + F_local
            F0 = F_p + F_local  # B×64×8192
        else:
            # No Structure Branch: F0 = F_p only
            F0 = F_p  # B×64×8192
            knn_idx = None
            F_s1 = None
            M_s2 = None
            F_local = None

        # ========================================
        # S1-S4: PVConv Backbone (FROM ORIGINAL, first stage removed)
        # ========================================

        # F0 is preserved as the first entry in the multi-scale concat list
        out_features_list = [F0]
        inputs = F0
        for i, layer in enumerate(self.point_features):
            inputs, _ = layer((inputs, coords))
            out_features_list.append(inputs)

        # ========================================
        # Global Branch (FROM ORIGINAL)
        # ========================================

        cloud = self.cloud_features(inputs.max(dim=-1, keepdim=False).values)
        out_features_list.append(cloud.unsqueeze(-1).repeat([1, 1, coords.size(-1)]))

        # Concatenate all features: [F0, F1, F2, F3, F4, Fg]
        fused = torch.cat(out_features_list, dim=1)  # B×1472×8192

        # ========================================
        # Intensity-conditioned CNF (NEW) - Conditional execution
        # ========================================

        if self.use_cnf:
            fused = (self.intensity_cnf(fused, intensity) if raw_evidence is None
                     else self.intensity_cnf(fused, intensity, raw_evidence))

        # ========================================
        # Classifier + A7 Head
        # ========================================

        seg_logits = self.classifier(fused)

        # TBP Head - Conditional execution
        if self.use_tbp:
            seg_logits, aux = self.a7_head(
                features=fused,
                coarse_logits=seg_logits,
                boundary_hint_logits=None,
            )
        else:
            # No TBP: use coarse logits directly
            aux = {
                'boundary_logits': torch.zeros(seg_logits.size(0), 1, seg_logits.size(2),
                                              device=seg_logits.device, dtype=seg_logits.dtype)
            }

        # ========================================
        # Expose aux outputs for loss computation
        # ========================================

        # Structure-related outputs (conditional based on use_structure_branch)
        if self.use_structure_branch:
            aux["structure_knn_idx"] = knn_idx.detach()  # Can detach (just indices)
            aux["structure_feature_cal"] = F_local       # DO NOT DETACH! (needs gradient for L_knn)
            # Additional diagnostic outputs (for two-stage aggregation)
            aux["structure_feature_stage1"] = F_s1       # First stage output
            aux["structure_feature_stage2"] = F_s2       # Second stage output (before calibration)
            aux["structure_feature_stage2_delta"] = M_s2 # Delta from second stage
        else:
            # No Structure Branch: set to None
            aux["structure_knn_idx"] = None
            aux["structure_feature_cal"] = None
            aux["structure_feature_stage1"] = None
            aux["structure_feature_stage2"] = None
            aux["structure_feature_stage2_delta"] = None
        aux["structure_feature_stage2_delta"] = M_s2 # Delta from second stage

        # Spectral-enhanced diagnostic outputs
        if self.use_spectral:
            aux["raw_point_feature"] = F_raw         # Raw point features
            aux["spectral_feature"] = F_spec         # Spectral features
            aux["point_feature_fused"] = F_p         # Fused point features (F_raw + F_spec)

        if raw_evidence is not None and hasattr(self, "local_evidence_head"):
            aux["native_local_logits"] = self.local_evidence_head(raw_evidence).squeeze(1)
        return seg_logits, aux
