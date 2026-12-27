"""Neural architectures for PI-CLAW (v5) and controlled single-component ablations.

Includes:
  1. CupBoxSegNet: Lightweight class-agnostic RGB-D U-Net predicting [target_mask, occluder_mask].
  2. PICLAWWorldModel (Full Proposed Model):
     - Fuses visual CNN embedding of [RGB, Depth, TargetMask, OccluderMask]
     - With first-principles 3D Voxel Ray-Cast Prior (16-D: ray_vis + shadow_gain across 8 views)
     - Updates recurrent GRU latent belief state h_t across multi-step active sensing (up to 4 moves)
     - M=5 bootstrapped ensemble heads predicting per-viewpoint visibility (mean v_hat, epistemic std sigma)
     - Dedicated calibrated Target-Existence Posterior head p_hat_exist = P(E=1 | h_t) for Split Conformal Safe-Abort!
  3. Controlled Ablation Models:
     - PICLAWWorldModel(use_phys_prior=False): Isolates contribution of 3D Physics Ray Prior
     - PICLAWWorldModel(use_gru=False): Isolates contribution of recurrent temporal belief fusion
     - PICLAWWorldModel(ensemble_size=1): Isolates contribution of M=5 epistemic ensemble
     - SimpleMLPVisibilityPredictor: Non-recurrent 4x4 pooled baseline (no CNN, no Phys3D, no GRU, no Ensemble)
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CupBoxSegNet(nn.Module):
    """Class-agnostic RGB-D U-Net predicting [target_object_mask, occluder_mask]."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(ConvBNReLU(4, 24), ConvBNReLU(24, 24))
        self.enc2 = nn.Sequential(ConvBNReLU(24, 48, stride=2), ConvBNReLU(48, 48))
        self.enc3 = nn.Sequential(ConvBNReLU(48, 80, stride=2), ConvBNReLU(80, 80))
        self.dec2 = nn.Sequential(ConvBNReLU(80 + 48, 48), ConvBNReLU(48, 48))
        self.dec1 = nn.Sequential(ConvBNReLU(48 + 24, 24), ConvBNReLU(24, 24))
        self.head = nn.Conv2d(24, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        u2 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


class PICLAWWorldModel(nn.Module):
    """Physics-Informed Conformal Latent Active World Model (PI-CLAW).

    Supports clean single-component ablations via constructor flags:
      - use_phys_prior: bool = True  (False -> ablates 3D voxel ray-cast prior)
      - use_gru: bool = True         (False -> stateless feed-forward projection, no temporal memory)
      - ensemble_size: int = 5       (1 -> ablates epistemic ensemble)
    """

    def __init__(
        self,
        n_poses: int = 8,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        phys_prior_dim: int = 16,
        ensemble_size: int = 5,
        use_phys_prior: bool = True,
        use_gru: bool = True,
    ):
        super().__init__()
        self.n_poses = n_poses
        self.hidden_dim = hidden_dim
        self.phys_prior_dim = phys_prior_dim
        self.ensemble_size = ensemble_size
        self.use_phys_prior = use_phys_prior
        self.use_gru = use_gru

        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, 4, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 4, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, 4, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
        )
        self.pose_emb = nn.Embedding(n_poses, 16)

        if self.use_phys_prior:
            self.phys_enc = nn.Sequential(
                nn.Linear(phys_prior_dim, 32),
                nn.LayerNorm(32),
                nn.SiLU(inplace=True),
                nn.Linear(32, 32),
                nn.SiLU(inplace=True),
            )
            step_in_dim = latent_dim + 16 + 32
        else:
            self.phys_enc = None
            step_in_dim = latent_dim + 16

        if self.use_gru:
            self.gru = nn.GRUCell(step_in_dim, hidden_dim)
            self.stateless_proj = None
        else:
            self.gru = None
            self.stateless_proj = nn.Sequential(
                nn.Linear(step_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
            )

        # Residual fusion of the 2-D physical prior (ray_vis_c, shadow_gain_c) directly into candidate heads
        head_in = hidden_dim + 16 + (2 if self.use_phys_prior else 0)
        self.vis_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(head_in, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
            )
            for _ in range(ensemble_size)
        ])

        # Target-existence posterior head P(E=1 | h_t, phys_prior) for Split Conformal Safe-Abort
        exist_in = hidden_dim + (32 if self.use_phys_prior else 0)
        self.exist_head = nn.Sequential(
            nn.Linear(exist_in, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def step_belief(
        self,
        x_6ch: torch.Tensor,
        pose_idx: torch.Tensor,
        phys_prior: torch.Tensor,
        h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_vis = self.conv(x_6ch)
        pe = self.pose_emb(pose_idx)
        if self.use_phys_prior:
            z_phys = self.phys_enc(phys_prior)
            inp = torch.cat([z_vis, pe, z_phys], dim=-1)
        else:
            inp = torch.cat([z_vis, pe], dim=-1)

        if self.use_gru:
            if h is None:
                h = torch.zeros(x_6ch.shape[0], self.hidden_dim, device=x_6ch.device, dtype=inp.dtype)
            return self.gru(inp, h)
        return self.stateless_proj(inp)

    def predict_all_poses_and_existence(
        self,
        h: torch.Tensor,
        phys_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predicts:
          - mean_v: (B, n_poses) predicted viewpoint visibility in [0, 1]
          - std_v:  (B, n_poses) epistemic std across M ensemble heads (0 if M=1)
          - p_exist: (B,) calibrated existence posterior P(E=1 | H_t) in [0, 1]
        """
        bsz = h.shape[0]
        means, stds = [], []
        for p in range(self.n_poses):
            p_t = torch.full((bsz,), p, dtype=torch.long, device=h.device)
            pe = self.pose_emb(p_t)
            if self.use_phys_prior:
                # Per-view slice: [ray_vis_p, shadow_gain_p]
                p_feat = torch.stack([phys_prior[:, p], phys_prior[:, self.n_poses + p]], dim=-1)
                inp = torch.cat([h, pe, p_feat], dim=-1)
            else:
                inp = torch.cat([h, pe], dim=-1)

            preds = torch.stack([torch.sigmoid(head(inp)).squeeze(-1) for head in self.vis_heads], dim=0)
            means.append(preds.mean(dim=0))
            if self.ensemble_size > 1:
                stds.append(preds.std(dim=0, unbiased=False))
            else:
                stds.append(torch.zeros_like(means[-1]))

        if self.use_phys_prior:
            z_phys = self.phys_enc(phys_prior)
            exist_logits = self.exist_head(torch.cat([h, z_phys], dim=-1)).squeeze(-1)
        else:
            exist_logits = self.exist_head(h).squeeze(-1)

        p_exist = torch.sigmoid(exist_logits)
        return torch.stack(means, dim=-1), torch.stack(stds, dim=-1), p_exist


class SimpleMLPVisibilityPredictor(nn.Module):
    """Non-recurrent, geometry-free single-frame ablation baseline (4x4 spatial pool + MLP)."""

    def __init__(self, n_poses: int = 8):
        super().__init__()
        self.n_poses = n_poses
        self.pose_emb = nn.Embedding(n_poses, 16)
        in_dim = 6 * 4 * 4 + 16
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_poses),
        )
        self.exist_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x_6ch: torch.Tensor, pose_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = F.adaptive_avg_pool2d(x_6ch, (4, 4)).flatten(1)
        pe = self.pose_emb(pose_idx)
        feat = torch.cat([pooled, pe], dim=-1)
        return torch.sigmoid(self.net(feat)), torch.sigmoid(self.exist_head(feat)).squeeze(-1)
