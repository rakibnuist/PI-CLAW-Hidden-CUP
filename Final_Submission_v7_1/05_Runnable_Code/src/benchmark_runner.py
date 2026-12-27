"""Modular, Google-Drive-checkpointed 6-stage CLI runner for the Hidden CUP v5 (PI-CLAW) Benchmark.

Stages:
  1. segnet           : Collect disjoint multi-step train/val/cal scenes (dual-occluder), train & validate CupBoxSegNet
  2. worldmodel       : Train PI-CLAW (Full) + 3 controlled ablations (NoPhys3D, NoGRU, M=1) + SimpleMLP; offline eval
  3. calibrate        : Split Conformal Risk Control calibration on disjoint D_cal absent-target episodes -> lambda_hat
  4. eval             : 9-method paired benchmark (5 seeds x 60 dual-occluder scenes, seed-by-seed auto-resume)
  5. unseen_missing   : 5 strictly held-out unseen YCB objects + 150-trial Fair Missing-Target Safety test (incl. VisAbort baselines)
  6. ablations_pareto : Controlled single-component policy ablations + Depth Noise sweep + Multi-seed Pareto + Final JSON export
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from scipy.stats import spearmanr, t as student_t, ttest_rel, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    ALL_BENCHMARK_METHODS,
    CAMERA_SPECS,
    MIRROR_POSE_MAP,
    ExperimentConfig,
)
from .conformal_safety import ConformalAbortCalibration, calibrate_conformal_safe_abort, composite_abort_score
from .energy_meter import RealEmbodiedEnergyMeter
from .env_maniskill import (
    extract_gt_masks,
    extract_raw_rgbd_and_params,
    register_hidden_cup_lab_v5,
)
from .models import CupBoxSegNet, PICLAWWorldModel, SimpleMLPVisibilityPredictor
from .physics_3d import PersistentWorkspaceVoxelMap, compute_scale_normalized_visibility
from .policies import EpisodeLog, PolicyAblationFlags, observe_view_with_segnet, run_episode


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. DATA COLLECTION (MULTI-STEP SEQUENCES WITH PERSISTENT 3D PHYSICS PRIOR)
# ==============================================================================
def collect_multistep_dataset(
    env,
    n_scenes: int,
    cfg: ExperimentConfig,
    seed_offset: int,
    seq_len: int = 3,
    pairs_per_scene: int = 2,
) -> Dict:
    """Collect disjoint dual-occluder training/validation scenes with 3-step active trajectories,
    recording BOTH RGB-D+Mask tensors and step-by-step persistent 3D Voxel Ray Priors!"""
    strata = ["low", "moderate", "high", "missing"]
    weights = [0.25, 0.25, 0.35, 0.15]
    rng = np.random.default_rng(seed_offset + 9991)
    n_seen = env.unwrapped.n_seen_objects

    seg_x_list, seg_y_list, seg_obj_list = [], [], []
    seq_x_list, seq_p_list, seq_phys_list, y_vis_list, y_exist_list = [], [], [], [], []
    t0 = time.perf_counter()

    for i in range(n_scenes):
        st = str(rng.choice(strata, p=weights))
        obj_idx = i % n_seen
        obs, _ = env.reset(
            seed=seed_offset + i,
            options={"stratum": st, "obj_idx": obj_idx, "dual_occluders": cfg.use_dual_occluders,
                     "start_at_view0": cfg.start_at_view0},
        )
        present = bool(env.unwrapped.cup_present)
        obj_name = env.unwrapped.active_object_name if present else "missing"

        # Pre-extract all 8 views for this scene
        views_x6, views_depth, views_om, views_bm, views_K, views_c2w, views_vis = [], [], [], [], [], [], []
        for c in range(len(CAMERA_SPECS)):
            rgb, depth_m, K, c2w = extract_raw_rgbd_and_params(obs, c, cfg, rng, add_noise=True)
            om, bm = extract_gt_masks(env, obs, c)
            vis_c = compute_scale_normalized_visibility(om, depth_m, K, ref_area_m2=cfg.ref_projected_area_m2)
            depth_norm = np.clip(depth_m / 1.5, 0.0, 1.0)
            rgbd = np.concatenate([rgb.transpose(2, 0, 1), depth_norm[None, :, :]], axis=0).astype(np.float32)
            masks = np.stack([om, bm], axis=0).astype(np.float32)
            x6 = np.concatenate([rgbd, masks], axis=0)

            views_x6.append(torch.from_numpy(x6).half())
            views_depth.append(depth_m)
            views_om.append(om)
            views_bm.append(bm)
            views_K.append(K)
            views_c2w.append(c2w)
            views_vis.append(vis_c)

            if c in (0, int((i % (len(CAMERA_SPECS) - 1)) + 1)):
                seg_x_list.append(torch.from_numpy(rgbd))
                seg_y_list.append(torch.from_numpy(masks))
                seg_obj_list.append(obj_name)

        target_vis = torch.tensor(views_vis, dtype=torch.float32)
        target_exist = float(1.0 if present else 0.0)

        # Generate `pairs_per_scene` distinct 3-step trajectories starting at cam_0
        for _ in range(pairs_per_scene):
            next_views = rng.choice(np.arange(1, len(CAMERA_SPECS)), size=seq_len - 1, replace=False)
            traj = [0] + [int(v) for v in next_views]
            vmap = PersistentWorkspaceVoxelMap(cfg)
            phys_seq = []
            for p_idx in traj:
                vmap.integrate_observation(
                    p_idx, views_depth[p_idx], views_om[p_idx], views_bm[p_idx],
                    views_K[p_idx], views_c2w[p_idx], views_vis[p_idx],
                )
                phys_seq.append(vmap.compute_physics_ray_prior())

            seq_x_list.append(torch.stack([views_x6[p] for p in traj], dim=0))           # (T, 6, H, W) fp16
            seq_p_list.append(torch.tensor(traj, dtype=torch.long))                       # (T,)
            seq_phys_list.append(torch.from_numpy(np.stack(phys_seq, axis=0)))            # (T, 16) fp32
            y_vis_list.append(target_vis)                                                 # (8,)
            y_exist_list.append(target_exist)

        if (i + 1) % 100 == 0 or (i + 1) == n_scenes:
            print(f"  [Collect offset={seed_offset}] {i+1}/{n_scenes} scenes ({time.perf_counter()-t0:.1f}s)")

    return {
        "seg_x": torch.stack(seg_x_list),
        "seg_y": torch.stack(seg_y_list),
        "seg_obj": seg_obj_list,
        "seq_x": torch.stack(seq_x_list),
        "seq_p": torch.stack(seq_p_list),
        "seq_phys": torch.stack(seq_phys_list),
        "y_vis": torch.stack(y_vis_list),
        "y_exist": torch.tensor(y_exist_list, dtype=torch.float32),
    }


# ==============================================================================
# 2. TRAINING & HELD-OUT VALIDATION (SEGNET + WORLD MODELS + ABLATIONS)
# ==============================================================================
def train_segnet(X_seg: torch.Tensor, Y_seg: torch.Tensor, device: torch.device, epochs: int = 24, batch_size: int = 32) -> CupBoxSegNet:
    segnet = CupBoxSegNet().to(device)
    opt = torch.optim.AdamW(segnet.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_weight = torch.tensor([30.0, 4.0], device=device).view(1, 2, 1, 1)
    n = X_seg.shape[0]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        segnet.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_seg[idx].to(device, non_blocking=True)
            yb = Y_seg[idx].to(device, non_blocking=True)
            # Random horizontal flip augmentation
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[-1])
                yb = torch.flip(yb, dims=[-1])
            logits = segnet(xb)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            probs = torch.sigmoid(logits)
            inter = (probs * yb).sum(dim=(0, 2, 3))
            denom = (probs + yb).sum(dim=(0, 2, 3)) + 1.0
            dice = 1.0 - ((2.0 * inter + 1.0) / denom).mean()
            loss = bce + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        sched.step()
        if ep in (1, max(1, epochs // 2), epochs):
            print(f"  [SegNet] Epoch {ep:02d}/{epochs} | Loss={tot_loss/n:.4f} | {time.perf_counter()-t0:.1f}s")
    segnet.eval()
    return segnet


@torch.no_grad()
def evaluate_segnet_heldout(segnet: CupBoxSegNet, X_val: torch.Tensor, Y_val: torch.Tensor, obj_names: List[str], device: torch.device) -> Dict:
    segnet.eval()
    preds = []
    for s in range(0, len(X_val), 32):
        probs = torch.sigmoid(segnet(X_val[s:s + 32].to(device))).cpu()
        preds.append((probs > 0.5).float())
    P = torch.cat(preds, dim=0)

    def _m(pm, gm):
        tp = float((pm * gm).sum().item())
        fp = float((pm * (1.0 - gm)).sum().item())
        fn = float(((1.0 - pm) * gm).sum().item())
        return {
            "iou": tp / max(tp + fp + fn, 1.0),
            "dice": 2.0 * tp / max(2.0 * tp + fp + fn, 1.0),
            "precision": tp / max(tp + fp, 1.0),
            "recall": tp / max(tp + fn, 1.0),
        }

    overall_obj = _m(P[:, 0], Y_val[:, 0])
    overall_box = _m(P[:, 1], Y_val[:, 1])
    per_obj = {}
    for o in sorted(set(x for x in obj_names if x != "missing")):
        idxs = [i for i, x in enumerate(obj_names) if x == o]
        if idxs:
            per_obj[o] = _m(P[idxs, 0], Y_val[idxs, 0])
            per_obj[o]["n_views"] = len(idxs)
    return {
        "n_views": int(len(X_val)),
        "overall_object": overall_obj,
        "overall_box": overall_box,
        "per_object": per_obj,
    }


def train_piclaw_model(
    seq_x: torch.Tensor,
    seq_p: torch.Tensor,
    seq_phys: torch.Tensor,
    y_vis: torch.Tensor,
    y_exist: torch.Tensor,
    cfg: ExperimentConfig,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 64,
    use_phys_prior: bool = True,
    use_gru: bool = True,
    ensemble_size: int = 5,
    tag: str = "PI-CLAW",
) -> PICLAWWorldModel:
    model = PICLAWWorldModel(
        n_poses=len(CAMERA_SPECS),
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        phys_prior_dim=cfg.phys_prior_dim,
        ensemble_size=ensemble_size,
        use_phys_prior=use_phys_prior,
        use_gru=use_gru,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mirror_t = torch.tensor(MIRROR_POSE_MAP, dtype=torch.long, device=device)
    mirror_phys_idx = torch.cat([mirror_t, mirror_t + len(CAMERA_SPECS)], dim=0)

    n = seq_x.shape[0]
    T = seq_x.shape[1]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = seq_x[idx].to(device, non_blocking=True).float()     # (B, T, 6, H, W)
            pb = seq_p[idx].to(device, non_blocking=True)             # (B, T)
            phb = seq_phys[idx].to(device, non_blocking=True).float() # (B, T, 16)
            yvb = y_vis[idx].to(device, non_blocking=True)            # (B, 8)
            yeb = y_exist[idx].to(device, non_blocking=True)          # (B,)

            # Exact geometric left-right mirror symmetry across all 8 views + 16-D physics prior
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[-1])
                pb = mirror_t[pb]
                phb = phb[:, :, mirror_phys_idx]
                yvb = yvb[:, mirror_t]

            h = None
            loss_vis = 0.0
            loss_exist = 0.0
            for t in range(T):
                h = model.step_belief(xb[:, t], pb[:, t], phb[:, t], h)
                # Bootstrapped head supervision for epistemic uncertainty calibration
                for head in model.vis_heads:
                    w = (torch.rand(len(idx), device=device) < 0.85).float() if ensemble_size > 1 else torch.ones(len(idx), device=device)
                    if w.sum() < 1:
                        w = torch.ones_like(w)
                    for p in range(len(CAMERA_SPECS)):
                        p_t = torch.full((len(idx),), p, dtype=torch.long, device=device)
                        pe = model.pose_emb(p_t)
                        if use_phys_prior:
                            pf = torch.stack([phb[:, t, p], phb[:, t, len(CAMERA_SPECS) + p]], dim=-1)
                            inp = torch.cat([h, pe, pf], dim=-1)
                        else:
                            inp = torch.cat([h, pe], dim=-1)
                        pred = torch.sigmoid(head(inp)).squeeze(-1)
                        loss_vis = loss_vis + (((pred - yvb[:, p]) ** 2) * w).sum() / w.sum()

                if use_phys_prior:
                    z_phys = model.phys_enc(phb[:, t])
                    ex_logits = model.exist_head(torch.cat([h, z_phys], dim=-1)).squeeze(-1)
                else:
                    ex_logits = model.exist_head(h).squeeze(-1)
                # Emphasize later verification steps (t >= 1) for existence posterior calibration
                step_w = 0.4 if t == 0 else 1.0
                loss_exist = loss_exist + step_w * F.binary_cross_entropy_with_logits(ex_logits, yeb)

            loss_vis = loss_vis / (T * ensemble_size * len(CAMERA_SPECS))
            loss_exist = loss_exist / (0.4 + max(T - 1, 1))
            loss = loss_vis + 0.15 * loss_exist

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * len(idx)

        sched.step()
        if ep in (1, max(1, epochs // 2), epochs):
            print(f"  [{tag:<16}] Epoch {ep:02d}/{epochs} | Loss={tot_loss/n:.4f} | {time.perf_counter()-t0:.1f}s")
    model.eval()
    return model


def train_mlp_baseline(
    seq_x: torch.Tensor,
    seq_p: torch.Tensor,
    y_vis: torch.Tensor,
    y_exist: torch.Tensor,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 64,
) -> SimpleMLPVisibilityPredictor:
    mlp = SimpleMLPVisibilityPredictor(n_poses=len(CAMERA_SPECS)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    B, T = seq_x.shape[0], seq_x.shape[1]
    mirror_t = torch.tensor(MIRROR_POSE_MAP, dtype=torch.long, device=device)
    X_all = seq_x.reshape(B * T, *seq_x.shape[2:])
    P_all = seq_p.reshape(B * T)
    YV_all = y_vis.unsqueeze(1).expand(B, T, -1).reshape(B * T, -1)
    YE_all = y_exist.unsqueeze(1).expand(B, T).reshape(B * T)
    n = len(X_all)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        mlp.train()
        perm = torch.randperm(n)
        tot_loss = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb = X_all[idx].to(device, non_blocking=True).float()
            pb = P_all[idx].to(device, non_blocking=True)
            yvb = YV_all[idx].to(device, non_blocking=True)
            yeb = YE_all[idx].to(device, non_blocking=True)
            # Same left-right mirror augmentation as the world model (v5 gave it to the world model only)
            if torch.rand(1).item() < 0.5:
                xb, pb, yvb = torch.flip(xb, dims=[-1]), mirror_t[pb], yvb[:, mirror_t]
            pv, pe = mlp(xb, pb)
            loss = F.mse_loss(pv, yvb) + 0.15 * F.binary_cross_entropy(pe.clamp(1e-5, 1 - 1e-5), yeb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
        sched.step()
        if ep in (1, epochs):
            print(f"  [{'SimpleMLP':<16}] Epoch {ep:02d}/{epochs} | Loss={tot_loss/n:.4f} | {time.perf_counter()-t0:.1f}s")
    mlp.eval()
    return mlp


@torch.no_grad()
def evaluate_world_model_ablations(
    models_dict: Dict[str, PICLAWWorldModel],
    mlp_model: SimpleMLPVisibilityPredictor,
    val_data: Dict,
    device: torch.device,
) -> Dict:
    """Offline held-out evaluation of ALL visibility predictors + Real 3D Voxel Ray-Cast Prior."""
    seq_x, seq_p, seq_phys = val_data["seq_x"], val_data["seq_p"], val_data["seq_phys"]
    y_vis = val_data["y_vis"].numpy()
    y_exist = val_data["y_exist"].numpy()
    n, T = seq_x.shape[0], seq_x.shape[1]

    def _score(pred_mat: np.ndarray, pred_exist: Optional[np.ndarray]) -> Dict:
        pf, tf = pred_mat.reshape(-1), y_vis.reshape(-1)
        err = pf - tf
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        r2 = float(1.0 - np.sum(err ** 2) / max(np.sum((tf - np.mean(tf)) ** 2), 1e-8))
        rho, _ = spearmanr(pf, tf) if np.std(pf) > 1e-8 else (0.0, 1.0)
        # Top-1 view accuracy across unvisited views after final step
        hits = []
        for i in range(n):
            visited = set(int(v) for v in seq_p[i].tolist())
            cands = [c for c in range(len(CAMERA_SPECS)) if c not in visited]
            bp = max(cands, key=lambda c: float(pred_mat[i, c]))
            mt = max(float(y_vis[i, c]) for c in cands)
            hits.append(int(float(y_vis[i, bp]) >= mt - 0.10))
        top1 = float(np.mean(hits) * 100.0)
        # 10-bin ECE
        bins = np.linspace(0.0, 1.0, 11)
        bp_l, bt_l, bc_l = [], [], []
        ece = 0.0
        for b in range(10):
            m = (pf >= bins[b]) & (pf < bins[b + 1] if b < 9 else pf <= bins[b + 1])
            cnt = int(m.sum())
            if cnt > 0:
                mp, mt_b = float(pf[m].mean()), float(tf[m].mean())
                bp_l.append(mp); bt_l.append(mt_b); bc_l.append(cnt)
                ece += (cnt / len(pf)) * abs(mp - mt_b)
        out = {
            "mae": mae, "rmse": rmse, "r2": r2, "spearman_rho": float(rho),
            "top1_acc_pct": top1, "ece": float(ece),
            "cal_bins": {"pred": bp_l, "true": bt_l, "count": bc_l},
        }
        if pred_exist is not None:
            # AUROC-like separation + Brier score for existence posterior
            out["exist_brier"] = float(np.mean((pred_exist - y_exist) ** 2))
            out["exist_acc_05"] = float(np.mean((pred_exist >= 0.5) == (y_exist >= 0.5)) * 100.0)
        return out

    results = {"n_heldout_sequences": int(n)}
    for name, mdl in models_dict.items():
        preds_v, preds_e = [], []
        for s in range(0, n, 64):
            xb = seq_x[s:s + 64].to(device).float()
            pb = seq_p[s:s + 64].to(device)
            phb = seq_phys[s:s + 64].to(device).float()
            h = None
            for t in range(T):
                h = mdl.step_belief(xb[:, t], pb[:, t], phb[:, t], h)
            mv, _, pe = mdl.predict_all_poses_and_existence(h, phb[:, -1])
            preds_v.append(mv.cpu().numpy())
            preds_e.append(pe.cpu().numpy())
        results[name] = _score(np.concatenate(preds_v, axis=0), np.concatenate(preds_e, axis=0))

    # SimpleMLP on final observed frame
    mlp_v, mlp_e = [], []
    for s in range(0, n, 64):
        mv, pe = mlp_model(seq_x[s:s + 64, -1].to(device).float(), seq_p[s:s + 64, -1].to(device))
        mlp_v.append(mv.cpu().numpy())
        mlp_e.append(pe.cpu().numpy())
    results["SimpleMLP_Baseline"] = _score(np.concatenate(mlp_v, axis=0), np.concatenate(mlp_e, axis=0))

    # Real 3D Voxel Ray-Cast Prior (non-learned physical baseline)
    phys_ray_vis = seq_phys[:, -1, : len(CAMERA_SPECS)].numpy()
    results["Real3D_VoxelRayPrior"] = _score(phys_ray_vis, None)

    print("\n--- Offline World Model & Controlled Architectural Ablations (Held-Out Dual-Occluder Val) ---")
    print(f"{'Predictor':<26} {'MAE':>7} {'RMSE':>7} {'R^2':>7} {'Spearman':>9} {'Top-1%':>8} {'ECE':>7} {'ExistBrier':>11}")
    for k, m in results.items():
        if k == "n_heldout_sequences":
            continue
        eb = f"{m['exist_brier']:.4f}" if "exist_brier" in m else "   N/A"
        print(f"{k:<26} {m['mae']:7.4f} {m['rmse']:7.4f} {m['r2']:7.3f} {m['spearman_rho']:9.3f} {m['top1_acc_pct']:7.1f}% {m['ece']:7.4f} {eb:>11}")
    return results


# ==============================================================================
# 3. STATISTICAL HELPERS
# ==============================================================================
def _mean_ci95(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    return mean, float(student_t.ppf(0.975, df=len(arr) - 1) * sem)


def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def _paired_seed_stats(a_seeds: List[float], b_seeds: List[float]) -> Dict:
    a, b = np.asarray(a_seeds, dtype=np.float64), np.asarray(b_seeds, dtype=np.float64)
    diff = a - b
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    dz = float(md / sd) if sd > 1e-12 else 0.0
    if len(diff) >= 2 and sd > 1e-12:
        t_stat, p_t = ttest_rel(a, b)
    else:
        t_stat, p_t = 0.0, 1.0
    try:
        _, p_w = wilcoxon(a, b) if (len(diff) >= 5 and np.any(np.abs(diff) > 1e-12)) else (0.0, float("nan"))
    except Exception:
        p_w = float("nan")
    return {
        "n_seeds": int(len(diff)), "mean_diff": md, "t_stat": float(t_stat),
        "p_value_paired_t": float(p_t), "p_value_wilcoxon": None if math.isnan(p_w) else float(p_w),
        "cohen_dz": dz,
    }


# ==============================================================================
# 4. CHECKPOINT LOADING & MAIN 6-STAGE PIPELINE
# ==============================================================================
def check_fingerprint(ckpt_dir: str, mode: str, train_seed: int) -> None:
    """Refuse to resume from checkpoints made by different code, mode or training seed.

    v5 kept its calibration and finished seeds after the environment changed, which is how the
    abort threshold went stale."""
    import hashlib

    here = os.path.dirname(os.path.abspath(__file__))
    files = ("config", "models", "physics_3d", "env_maniskill", "energy_meter", "conformal_safety", "policies", "benchmark_runner")
    digest = hashlib.sha256()
    for name in files:
        with open(os.path.join(here, f"{name}.py"), "rb") as f:
            digest.update(f.read())
    now = {"code": digest.hexdigest()[:16], "mode": mode, "train_seed": train_seed}
    path = os.path.join(ckpt_dir, "fingerprint.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != now:
            raise RuntimeError(f"{ckpt_dir} was made by {old}, but this run is {now}. Use a new --ckpt-dir.")
    elif any(n.endswith((".pt", ".json")) for n in os.listdir(ckpt_dir)):
        raise RuntimeError(f"{ckpt_dir} holds checkpoints from an older version. Use a new --ckpt-dir.")
    else:
        with open(path, "w") as f:
            json.dump(now, f)


def _load_core_models(cfg: ExperimentConfig, ckpt_dir: str, device: torch.device):
    segnet = CupBoxSegNet().to(device)
    segnet.load_state_dict(torch.load(os.path.join(ckpt_dir, "segnet.pt"), map_location=device, weights_only=True))
    segnet.eval()

    wm_full = PICLAWWorldModel(
        n_poses=len(CAMERA_SPECS), latent_dim=cfg.latent_dim, hidden_dim=cfg.hidden_dim,
        phys_prior_dim=cfg.phys_prior_dim, ensemble_size=cfg.ensemble_size,
        use_phys_prior=True, use_gru=True,
    ).to(device)
    wm_full.load_state_dict(torch.load(os.path.join(ckpt_dir, "wm_full.pt"), map_location=device, weights_only=True))
    wm_full.eval()

    mlp = SimpleMLPVisibilityPredictor(n_poses=len(CAMERA_SPECS)).to(device)
    mlp.load_state_dict(torch.load(os.path.join(ckpt_dir, "mlp_model.pt"), map_location=device, weights_only=True))
    mlp.eval()
    return segnet, wm_full, mlp


def main():
    parser = argparse.ArgumentParser(description="Hidden CUP v5 (PI-CLAW) AI-for-Science Benchmark Runner")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument(
        "--stage",
        choices=["all", "segnet", "worldmodel", "calibrate", "eval", "unseen_missing", "ablations_pareto"],
        default="all",
    )
    parser.add_argument("--ckpt-dir", default="checkpoints_v5")
    parser.add_argument("--out", default="v5_results_full.json")
    parser.add_argument("--train-seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    check_fingerprint(args.ckpt_dir, args.mode, args.train_seed)
    set_global_seed(args.train_seed)
    cfg = ExperimentConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_backend = "gpu" if torch.cuda.is_available() else "cpu"
    meter = RealEmbodiedEnergyMeter(
        p_idle_w=cfg.p_idle_w, drive_eff=cfg.drive_eff, winding_r_coeff=cfg.winding_r_coeff
    )

    if args.mode == "quick":
        n_train, n_val, n_cal_absent = 120, 40, 20
        seg_ep, wm_ep = 12, 18
        eval_seeds = (101, 102)
        per_stratum = 5
        n_unseen_per_obj = 6
        n_missing_per_seed = 10
        ablation_scenes = 18
        pareto_seeds = (201,)
    else:
        n_train, n_val, n_cal_absent = 900, 150, 60
        seg_ep, wm_ep = 24, 50
        eval_seeds = cfg.eval_seeds
        per_stratum = 10        # 10 test seeds x 30 scenes = 300 paired scenes per method
        n_unseen_per_obj = 15   # 5 unseen objects x 15 = 75 unseen trials per method
        n_missing_per_seed = 15 # 10 seeds x 15 = 150 missing trials per method
        ablation_scenes = 300
        pareto_seeds = (201, 202, 203)

    print(f"=== Hidden CUP v5 (PI-CLAW) | stage={args.stage} | mode={args.mode.upper()} | device={device} | nvml={meter.nvml_mode} ===")

    needs_env = args.stage in ("all", "segnet", "calibrate", "eval", "unseen_missing", "ablations_pareto")
    env = None
    meta_path = os.path.join(args.ckpt_dir, "meta.json")
    if needs_env:
        register_hidden_cup_lab_v5()
        env = gym.make(
            "HiddenCupLab-v5",
            num_envs=1,
            obs_mode="rgb+depth+segmentation",
            control_mode="pd_ee_delta_pose",
            render_mode="rgb_array",
            sim_backend=sim_backend,
        )
        n_seen = env.unwrapped.n_seen_objects
        unseen_idxs = list(env.unwrapped.unseen_indices)
        seen_names = list(env.unwrapped.object_names[:n_seen])
        unseen_names = [env.unwrapped.object_names[i] for i in unseen_idxs]
        with open(meta_path, "w") as f:
            json.dump({
                "n_seen": n_seen, "unseen_indices": unseen_idxs,
                "seen_names": seen_names, "unseen_names": unseen_names,
                "eval_seeds": list(eval_seeds), "nvml_mode": meter.nvml_mode,
            }, f, indent=2)
    else:
        with open(meta_path) as f:
            meta = json.load(f)
        n_seen, unseen_idxs = meta["n_seen"], meta["unseen_indices"]
        seen_names, unseen_names = meta["seen_names"], meta["unseen_names"]

    # ------------------------------------------------------------------
    # STAGE 1: DATA COLLECTION + SEGNET
    # ------------------------------------------------------------------
    if args.stage in ("all", "segnet"):
        print(f"\n[Stage 1] Collecting {n_train} TRAIN + {n_val} VAL dual-occluder 3-step scenes...")
        tr_data = collect_multistep_dataset(env, n_train, cfg, seed_offset=10000, seq_len=3, pairs_per_scene=2)
        va_data = collect_multistep_dataset(env, n_val, cfg, seed_offset=30000, seq_len=3, pairs_per_scene=2)

        print(f"\n[Stage 1] Training CupBoxSegNet ({seg_ep} epochs)...")
        segnet = train_segnet(tr_data["seg_x"], tr_data["seg_y"], device, epochs=seg_ep)
        seg_val = evaluate_segnet_heldout(segnet, va_data["seg_x"], va_data["seg_y"], va_data["seg_obj"], device)
        print(f"  Held-out SegNet Target IoU={seg_val['overall_object']['iou']:.4f} | Box IoU={seg_val['overall_box']['iou']:.4f}")

        torch.save(segnet.state_dict(), os.path.join(args.ckpt_dir, "segnet.pt"))
        with open(os.path.join(args.ckpt_dir, "segnet_val.json"), "w") as f:
            json.dump(seg_val, f, indent=2)
        torch.save({
            "tr_seq_x": tr_data["seq_x"], "tr_seq_p": tr_data["seq_p"], "tr_seq_phys": tr_data["seq_phys"],
            "tr_y_vis": tr_data["y_vis"], "tr_y_exist": tr_data["y_exist"],
            "va_seq_x": va_data["seq_x"], "va_seq_p": va_data["seq_p"], "va_seq_phys": va_data["seq_phys"],
            "va_y_vis": va_data["y_vis"], "va_y_exist": va_data["y_exist"],
        }, os.path.join(args.ckpt_dir, "wm_data.pt"))
        del tr_data, va_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 2: PI-CLAW + CONTROLLED ARCHITECTURAL ABLATIONS
    # ------------------------------------------------------------------
    if args.stage in ("all", "worldmodel"):
        d = torch.load(os.path.join(args.ckpt_dir, "wm_data.pt"), map_location="cpu", weights_only=False)
        print(f"\n[Stage 2] Training PI-CLAW (Full) + 3 Controlled Ablations + SimpleMLP ({wm_ep} ep)...")
        wm_full = train_piclaw_model(
            d["tr_seq_x"], d["tr_seq_p"], d["tr_seq_phys"], d["tr_y_vis"], d["tr_y_exist"],
            cfg, device, epochs=wm_ep, use_phys_prior=True, use_gru=True, ensemble_size=5, tag="PI-CLAW_Full",
        )
        wm_nophys = train_piclaw_model(
            d["tr_seq_x"], d["tr_seq_p"], d["tr_seq_phys"], d["tr_y_vis"], d["tr_y_exist"],
            cfg, device, epochs=wm_ep, use_phys_prior=False, use_gru=True, ensemble_size=5, tag="NoPhys3D",
        )
        wm_nogru = train_piclaw_model(
            d["tr_seq_x"], d["tr_seq_p"], d["tr_seq_phys"], d["tr_y_vis"], d["tr_y_exist"],
            cfg, device, epochs=wm_ep, use_phys_prior=True, use_gru=False, ensemble_size=5, tag="NoGRU",
        )
        wm_m1 = train_piclaw_model(
            d["tr_seq_x"], d["tr_seq_p"], d["tr_seq_phys"], d["tr_y_vis"], d["tr_y_exist"],
            cfg, device, epochs=wm_ep, use_phys_prior=True, use_gru=True, ensemble_size=1, tag="SingleHead_M1",
        )
        mlp = train_mlp_baseline(
            d["tr_seq_x"], d["tr_seq_p"], d["tr_y_vis"], d["tr_y_exist"], device, epochs=wm_ep,
        )

        val_dict = {
            "seq_x": d["va_seq_x"], "seq_p": d["va_seq_p"], "seq_phys": d["va_seq_phys"],
            "y_vis": d["va_y_vis"], "y_exist": d["va_y_exist"],
        }
        wm_ablation = evaluate_world_model_ablations(
            {
                "PICLAW_Full": wm_full,
                "Ablation_NoPhys3D": wm_nophys,
                "Ablation_NoGRU": wm_nogru,
                "Ablation_M1": wm_m1,
            },
            mlp, val_dict, device,
        )
        torch.save(wm_full.state_dict(), os.path.join(args.ckpt_dir, "wm_full.pt"))
        torch.save(wm_nophys.state_dict(), os.path.join(args.ckpt_dir, "wm_nophys.pt"))
        torch.save(wm_nogru.state_dict(), os.path.join(args.ckpt_dir, "wm_nogru.pt"))
        torch.save(wm_m1.state_dict(), os.path.join(args.ckpt_dir, "wm_m1.pt"))
        torch.save(mlp.state_dict(), os.path.join(args.ckpt_dir, "mlp_model.pt"))
        with open(os.path.join(args.ckpt_dir, "wm_ablation.json"), "w") as f:
            json.dump(wm_ablation, f, indent=2)

    # ------------------------------------------------------------------
    # STAGE 3: SPLIT CONFORMAL RISK CONTROL CALIBRATION ON DISJOINT D_cal
    # ------------------------------------------------------------------
    if args.stage in ("all", "calibrate"):
        segnet, wm_full, mlp = _load_core_models(cfg, args.ckpt_dir, device)
        print(f"\n[Stage 3] Calibrating Split Conformal Safe-Abort on n_cal={n_cal_absent} disjoint absent scenes (delta={cfg.conformal_delta})...")
        absent_scores = []
        ab_no_abort = PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)
        for i in range(n_cal_absent):
            lg = run_episode(
                env, segnet, wm_full, mlp, meter, cfg, device,
                method="H_PICLAW_Ours", train_seed=args.train_seed, eval_seed=0,
                scene_seed=50000 + i, stratum="missing", obj_idx=0,
                conformal_cal=None, ablation=ab_no_abort, dual_occluders=cfg.use_dual_occluders,
            )
            absent_scores.append(composite_abort_score(lg.final_p_exist, lg.final_best_vis, lg.active_moves, cfg.min_verify_moves_for_abort))

        cal = calibrate_conformal_safe_abort(absent_scores, delta=cfg.conformal_delta)
        print(
            f"  [Conformal Calibration] n_cal={cal.n_cal} | delta={cal.delta:.3f} | "
            f"lambda_hat={cal.lambda_hat:.4f} | cal_mean={cal.cal_score_mean:.4f} | "
            f"theoretical_bound <= {cal.theoretical_max_false_grasp_bound:.4f}"
        )
        with open(os.path.join(args.ckpt_dir, "conformal_cal.json"), "w") as f:
            json.dump(cal.to_dict(), f, indent=2)

    # ------------------------------------------------------------------
    # STAGE 4: 9-METHOD PAIRED BENCHMARK (5 SEEDS, AUTO-RESUMING)
    # ------------------------------------------------------------------
    if args.stage in ("all", "eval"):
        segnet, wm_full, mlp = _load_core_models(cfg, args.ckpt_dir, device)
        with open(os.path.join(args.ckpt_dir, "conformal_cal.json")) as f:
            conformal_cal = ConformalAbortCalibration(**json.load(f))

        print(f"\n[Stage 4] Running 9-Method Paired Dual-Occluder Benchmark ({len(eval_seeds)} seeds x {per_stratum*3} scenes)...")
        for s_idx, seed in enumerate(eval_seeds):
            ckpt_p = os.path.join(args.ckpt_dir, f"eval_seed_{seed}.json")
            if os.path.exists(ckpt_p):
                print(f"  [Eval] Seed {seed} already saved — skipping!")
                continue
            t_s = time.perf_counter()
            scenes = (
                [("low", seed * 1000 + i, i % n_seen) for i in range(per_stratum)]
                + [("moderate", seed * 1000 + 200 + i, i % n_seen) for i in range(per_stratum)]
                + [("high", seed * 1000 + 400 + i, i % n_seen) for i in range(per_stratum)]
            )
            seed_logs: List[EpisodeLog] = []
            for m_idx, m in enumerate(ALL_BENCHMARK_METHODS, 1):
                t_m = time.perf_counter()
                m_logs = [
                    run_episode(
                        env, segnet, wm_full, mlp, meter, cfg, device,
                        method=m, train_seed=args.train_seed, eval_seed=seed,
                        scene_seed=sc_seed, stratum=st, obj_idx=oi,
                        conformal_cal=conformal_cal, dual_occluders=cfg.use_dual_occluders,
                    )
                    for (st, sc_seed, oi) in scenes
                ]
                seed_logs.extend(m_logs)
                sr_m = np.mean([x.success for x in m_logs]) * 100.0
                en_m = np.mean([x.total_energy_j for x in m_logs])
                fa_m = np.mean([x.false_abort for x in m_logs]) * 100.0
                print(f"    [Seed {seed}] {m_idx}/{len(ALL_BENCHMARK_METHODS)} {m:<22} | SR={sr_m:5.1f}% | E={en_m:6.1f}J | FalseAbort={fa_m:4.1f}% | {time.perf_counter()-t_m:.1f}s")
            with open(ckpt_p, "w") as f:
                json.dump({"seed": seed, "logs": [asdict(x) for x in seed_logs]}, f)
            print(f"  [Eval] Saved seed {seed} ({s_idx+1}/{len(eval_seeds)}) in {time.perf_counter()-t_s:.1f}s")

    # ------------------------------------------------------------------
    # STAGE 5: 5-OBJECT UNSEEN OOD + FAIR 150-TRIAL MISSING-TARGET SAFETY
    # ------------------------------------------------------------------
    if args.stage in ("all", "unseen_missing"):
        segnet, wm_full, mlp = _load_core_models(cfg, args.ckpt_dir, device)
        with open(os.path.join(args.ckpt_dir, "conformal_cal.json")) as f:
            conformal_cal = ConformalAbortCalibration(**json.load(f))

        print(f"\n[Stage 5] Evaluating {len(unseen_idxs)} Strictly Held-Out Unseen YCB Objects ({n_unseen_per_obj} scenes/obj)...")
        unseen_logs: List[EpisodeLog] = []
        unseen_methods = ["A_Direct", "D_GeomRayNBV", "F_MLP_CostGate", "G_GreedyNBV", "H_PICLAW_Ours", "I_Exhaustive_GateOFF"]
        strata_cycle = ["low", "moderate", "high"]
        for m in unseen_methods:
            for u_pos, u_idx in enumerate(unseen_idxs):
                for k in range(n_unseen_per_obj):
                    st = strata_cycle[k % 3]
                    lg = run_episode(
                        env, segnet, wm_full, mlp, meter, cfg, device,
                        method=m, train_seed=args.train_seed, eval_seed=777,
                        scene_seed=70000 + u_pos * 100 + k, stratum=st, obj_idx=u_idx,
                        conformal_cal=conformal_cal, dual_occluders=cfg.use_dual_occluders,
                    )
                    unseen_logs.append(lg)

        print(f"\n[Stage 5] Fair Missing-Target Safety Stress Test ({len(eval_seeds)*n_missing_per_seed} trials, incl. VisAbort baselines)...")
        missing_logs: List[EpisodeLog] = []
        # Compare BOTH No-Abort baselines AND Fair Vision-Only Abort baselines vs PI-CLAW Conformal Safe-Abort!
        missing_specs = [
            ("D_GeomRayNBV",            "D_GeomRayNBV",       PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)),
            ("G_GreedyNBV_NoAbort",     "G_GreedyNBV",        PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)),
            ("G_GreedyNBV_VisAbort",    "G_GreedyNBV",        PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=True)),
            ("F_MLP_VisAbort",          "F_MLP_CostGate",     PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=True)),
            ("H_PICLAW_ConformalAbort", "H_PICLAW_Ours",      PolicyAblationFlags(use_conformal_abort=True,  use_vision_only_abort=False)),
            ("I_Exhaustive_GateOFF",    "I_Exhaustive_GateOFF", PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)),
        ]
        for label, m_key, ab_flags in missing_specs:
            for s_idx, seed in enumerate(eval_seeds):
                for k in range(n_missing_per_seed):
                    lg = run_episode(
                        env, segnet, wm_full, mlp, meter, cfg, device,
                        method=m_key, train_seed=args.train_seed, eval_seed=seed,
                        scene_seed=90000 + s_idx * 1000 + k, stratum="missing", obj_idx=0,
                        conformal_cal=conformal_cal, ablation=ab_flags, dual_occluders=cfg.use_dual_occluders,
                    )
                    lg.method = label
                    missing_logs.append(lg)

        with open(os.path.join(args.ckpt_dir, "unseen_missing.json"), "w") as f:
            json.dump({
                "unseen_logs": [asdict(x) for x in unseen_logs],
                "missing_logs": [asdict(x) for x in missing_logs],
            }, f)

    # ------------------------------------------------------------------
    # STAGE 6: CONTROLLED ABLATIONS + NOISE SWEEP + MULTI-SEED PARETO + EXPORT
    # ------------------------------------------------------------------
    if args.stage in ("all", "ablations_pareto"):
        segnet, wm_full, mlp = _load_core_models(cfg, args.ckpt_dir, device)
        with open(os.path.join(args.ckpt_dir, "conformal_cal.json")) as f:
            conformal_cal = ConformalAbortCalibration(**json.load(f))

        # Load architectural ablation models for online policy ablation
        wm_nophys = PICLAWWorldModel(len(CAMERA_SPECS), cfg.latent_dim, cfg.hidden_dim, cfg.phys_prior_dim, 5, False, True).to(device)
        wm_nophys.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "wm_nophys.pt"), map_location=device, weights_only=True))
        wm_nophys.eval()

        wm_nogru = PICLAWWorldModel(len(CAMERA_SPECS), cfg.latent_dim, cfg.hidden_dim, cfg.phys_prior_dim, 5, True, False).to(device)
        wm_nogru.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "wm_nogru.pt"), map_location=device, weights_only=True))
        wm_nogru.eval()

        wm_m1 = PICLAWWorldModel(len(CAMERA_SPECS), cfg.latent_dim, cfg.hidden_dim, cfg.phys_prior_dim, 1, True, True).to(device)
        wm_m1.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "wm_m1.pt"), map_location=device, weights_only=True))
        wm_m1.eval()

        ab_scenes = [
            (["low", "moderate", "high"][i % 3], 61000 + i, i % n_seen)
            for i in range(ablation_scenes)
        ]

        print(f"\n[Stage 6] Running Controlled Single-Component Online Ablations (n={len(ab_scenes)} scenes each)...")
        ablation_variants = [
            ("Full_PICLAW",         wm_full,   PolicyAblationFlags()),
            ("wo_Phys3D_Prior",     wm_nophys, PolicyAblationFlags()),
            ("wo_GRU_Recurrence",   wm_nogru,  PolicyAblationFlags()),
            ("wo_Ensemble_M1",      wm_m1,     PolicyAblationFlags(use_ucb=False)),
            ("wo_UCB_Beta0",        wm_full,   PolicyAblationFlags(use_ucb=False)),
            ("wo_Energy_Term",      wm_full,   PolicyAblationFlags(use_energy_cost=False)),
            ("wo_Time_Term",        wm_full,   PolicyAblationFlags(use_time_cost=False)),
            ("wo_Adaptive3D_Grasp", wm_full,   PolicyAblationFlags(use_adaptive_3d_grasp=False)),
            ("wo_Ortho_Retry",      wm_full,   PolicyAblationFlags(use_ortho_retry=False)),
            ("VisOnly_Abort",       wm_full,   PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=True)),
        ]
        policy_ablations = {}
        extra_logs: List[Dict] = []
        for name, mdl, flags in ablation_variants:
            logs_v = [
                run_episode(
                    env, segnet, mdl, mlp, meter, cfg, device,
                    method="H_PICLAW_Ours", train_seed=args.train_seed, eval_seed=42,
                    scene_seed=sc_s, stratum=st, obj_idx=oi,
                    conformal_cal=conformal_cal, ablation=flags, dual_occluders=cfg.use_dual_occluders,
                )
                for (st, sc_s, oi) in ab_scenes
            ]
            extra_logs += [{"study": "ablation", "variant": name, **asdict(x)} for x in logs_v]
            policy_ablations[name] = {
                "sr": float(np.mean([x.success for x in logs_v]) * 100.0),
                "time_s": float(np.mean([x.total_time_s for x in logs_v])),
                "energy_j": float(np.mean([x.total_energy_j for x in logs_v])),
                "moves": float(np.mean([x.active_moves for x in logs_v])),
                "coll_pct": float(np.mean([x.collision for x in logs_v]) * 100.0),
                "false_abort_pct": float(np.mean([x.false_abort for x in logs_v]) * 100.0),
                "n": len(logs_v),
            }
            r = policy_ablations[name]
            print(f"  {name:<22} | SR={r['sr']:5.1f}% | T={r['time_s']:5.2f}s | E={r['energy_j']:6.1f}J | Mv={r['moves']:.2f} | FA={r['false_abort_pct']:4.1f}%")

        # Depth noise robustness sweep
        print("\n[Stage 6] Running Depth-Noise Robustness Sweep (sigma_d in {0, 3, 6, 10} mm)...")
        noise_sweep = []
        for sigma_mm in [0.0, 3.0, 6.0, 10.0]:
            cfg_n = ExperimentConfig(**asdict(cfg))
            cfg_n.depth_noise_std_m = sigma_mm / 1000.0
            logs_n = [
                run_episode(
                    env, segnet, wm_full, mlp, meter, cfg_n, device,
                    method="H_PICLAW_Ours", train_seed=args.train_seed, eval_seed=42,
                    scene_seed=sc_s, stratum=st, obj_idx=oi,
                    conformal_cal=conformal_cal, dual_occluders=cfg.use_dual_occluders,
                )
                for (st, sc_s, oi) in ab_scenes[:30]
            ]
            extra_logs += [{"study": "noise", "variant": sigma_mm, **asdict(x)} for x in logs_n]
            noise_sweep.append({
                "sigma_mm": sigma_mm,
                "sr": float(np.mean([x.success for x in logs_n]) * 100.0),
                "energy_j": float(np.mean([x.total_energy_j for x in logs_n])),
                "coll_pct": float(np.mean([x.collision for x in logs_n]) * 100.0),
                "n": len(logs_n),
            })

        # Multi-seed Pareto sensitivity sweep
        print(f"\n[Stage 6] Running Multi-Seed Pareto Sweep ({len(pareto_seeds)} seeds x 6 alpha scales)...")
        pareto_sweep = []
        for alpha in [0.0, 0.5, 1.0, 2.0, 4.0, 6.0]:
            cfg_a = ExperimentConfig(**asdict(cfg))
            cfg_a.lam_t = cfg.lam_t * alpha
            cfg_a.lam_e = cfg.lam_e * alpha
            sr_s, tm_s, en_s, mv_s = [], [], [], []
            for p_seed in pareto_seeds:
                p_scenes = [(["low", "moderate", "high"][i % 3], p_seed * 1000 + 800 + i, i % n_seen) for i in range(30)]
                logs_a = [
                    run_episode(
                        env, segnet, wm_full, mlp, meter, cfg_a, device,
                        method="H_PICLAW_Ours", train_seed=args.train_seed, eval_seed=p_seed,
                        scene_seed=sc_s, stratum=st, obj_idx=oi,
                        conformal_cal=conformal_cal, dual_occluders=cfg.use_dual_occluders,
                    )
                    for (st, sc_s, oi) in p_scenes
                ]
                extra_logs += [{"study": "cost_weight", "variant": alpha, **asdict(x)} for x in logs_a]
                sr_s.append(float(np.mean([x.success for x in logs_a]) * 100.0))
                tm_s.append(float(np.mean([x.total_time_s for x in logs_a])))
                en_s.append(float(np.mean([x.total_energy_j for x in logs_a])))
                mv_s.append(float(np.mean([x.active_moves for x in logs_a])))
            sr_m, sr_ci = _mean_ci95(sr_s)
            tm_m, tm_ci = _mean_ci95(tm_s)
            en_m, en_ci = _mean_ci95(en_s)
            pareto_sweep.append({
                "alpha": alpha, "sr": sr_m, "sr_ci95": sr_ci,
                "time_s": tm_m, "time_ci95": tm_ci,
                "energy_j": en_m, "energy_ci95": en_ci,
                "moves": float(np.mean(mv_s)), "n_seeds": len(pareto_seeds),
            })

        # Per-episode records, so that every table can be re-tested later
        with open(os.path.join(args.ckpt_dir, "ablation_noise_cost_episodes.json"), "w") as f:
            json.dump(extra_logs, f)

        # Merge all checkpoints & export unified JSON
        with open(os.path.join(args.ckpt_dir, "segnet_val.json")) as f:
            segnet_val = json.load(f)
        with open(os.path.join(args.ckpt_dir, "wm_ablation.json")) as f:
            wm_ablation = json.load(f)
        with open(os.path.join(args.ckpt_dir, "unseen_missing.json")) as f:
            um = json.load(f)

        test_logs: List[EpisodeLog] = []
        for seed in eval_seeds:
            with open(os.path.join(args.ckpt_dir, f"eval_seed_{seed}.json")) as f:
                sd = json.load(f)
            test_logs.extend(EpisodeLog(**x) for x in sd["logs"])
        unseen_logs = [EpisodeLog(**x) for x in um["unseen_logs"]]
        missing_logs = [EpisodeLog(**x) for x in um["missing_logs"]]

        summary = build_final_summary(
            test_logs, unseen_logs, missing_logs, segnet_val, wm_ablation,
            conformal_cal, policy_ablations, noise_sweep, pareto_sweep,
            eval_seeds, seen_names, unseen_names, meter.nvml_mode,
        )
        with open(args.out, "w") as f:
            json.dump({"summary": summary}, f, indent=2)
        print(f"\n[DONE] Exported complete v5 results to: {args.out}")

    if env is not None:
        env.close()


def build_final_summary(
    test_logs: List[EpisodeLog],
    unseen_logs: List[EpisodeLog],
    missing_logs: List[EpisodeLog],
    segnet_val: Dict,
    wm_ablation: Dict,
    conformal_cal: ConformalAbortCalibration,
    policy_ablations: Dict,
    noise_sweep: List[Dict],
    pareto_sweep: List[Dict],
    eval_seeds: Tuple[int, ...],
    seen_names: List[str],
    unseen_names: List[str],
    nvml_mode: str,
) -> Dict:
    summary = {
        "version": "v5_piclaw_ai4science",
        "nvml_mode": nvml_mode,
        "seen_objects": seen_names,
        "unseen_objects": unseen_names,
        "eval_seeds": list(eval_seeds),
        "segnet_heldout": segnet_val,
        "world_model_ablation": wm_ablation,
        "conformal_calibration": conformal_cal.to_dict(),
        "test": {},
        "seed_level_stats_tests": {},
        "per_object_seen_sr": {},
        "unseen_object_eval": {},
        "per_unseen_object_sr": {},
        "missing_target_safety": {},
        "policy_ablations": policy_ablations,
        "noise_sweep": noise_sweep,
        "pareto_sweep": pareto_sweep,
    }

    seed_series = {}
    for m in ALL_BENCHMARK_METHODS:
        items = [x for x in test_logs if x.method == m]
        sr_s = [float(np.mean([x.success for x in items if x.eval_seed == s]) * 100.0) for s in eval_seeds]
        tm_s = [float(np.mean([x.total_time_s for x in items if x.eval_seed == s])) for s in eval_seeds]
        en_s = [float(np.mean([x.total_energy_j for x in items if x.eval_seed == s])) for s in eval_seeds]
        co_s = [float(np.mean([x.collision for x in items if x.eval_seed == s]) * 100.0) for s in eval_seeds]
        mv_s = [float(np.mean([x.active_moves for x in items if x.eval_seed == s])) for s in eval_seeds]
        fa_s = [float(np.mean([x.false_abort for x in items if x.eval_seed == s]) * 100.0) for s in eval_seeds]
        seed_series[m] = {"sr": sr_s, "time_s": tm_s, "energy_j": en_s, "coll_pct": co_s, "moves": mv_s}

        sr_m, sr_ci = _mean_ci95(sr_s)
        tm_m, tm_ci = _mean_ci95(tm_s)
        en_m, en_ci = _mean_ci95(en_s)
        co_m, co_ci = _mean_ci95(co_s)
        mv_m, mv_ci = _mean_ci95(mv_s)
        fa_m, fa_ci = _mean_ci95(fa_s)

        summary["test"][m] = {
            "sr": sr_m, "sr_ci95": sr_ci,
            "time_s": tm_m, "time_ci95": tm_ci,
            "energy_j": en_m, "energy_ci95": en_ci,
            "gpu_energy_j": float(np.mean([x.gpu_energy_j for x in items])),
            "move_energy_j": float(np.mean([x.move_energy_j for x in items])),
            "grasp_energy_j": float(np.mean([x.grasp_energy_j for x in items])),
            "moves": mv_m, "moves_ci95": mv_ci,
            "coll_pct": co_m, "coll_ci95": co_ci,
            "false_abort_pct": fa_m, "false_abort_ci95": fa_ci,
            "stratum_sr": {
                st: float(np.mean([x.success for x in items if x.stratum == st]) * 100.0)
                for st in ("low", "moderate", "high")
            },
            "n_episodes": len(items),
        }

    # Paired seed-level stats for PI-CLAW vs key baselines
    for comp in ["D_GeomRayNBV", "E_UncertNBV", "F_MLP_CostGate", "G_GreedyNBV", "I_Exhaustive_GateOFF"]:
        summary["seed_level_stats_tests"][f"PICLAW_vs_{comp}"] = {
            "sr_diff_pp": summary["test"]["H_PICLAW_Ours"]["sr"] - summary["test"][comp]["sr"],
            "sr_test": _paired_seed_stats(seed_series["H_PICLAW_Ours"]["sr"], seed_series[comp]["sr"]),
            "time_saving_pct": (1.0 - summary["test"]["H_PICLAW_Ours"]["time_s"] / max(summary["test"][comp]["time_s"], 1e-6)) * 100.0,
            "time_test": _paired_seed_stats(seed_series["H_PICLAW_Ours"]["time_s"], seed_series[comp]["time_s"]),
            "energy_saving_pct": (1.0 - summary["test"]["H_PICLAW_Ours"]["energy_j"] / max(summary["test"][comp]["energy_j"], 1e-6)) * 100.0,
            "energy_test": _paired_seed_stats(seed_series["H_PICLAW_Ours"]["energy_j"], seed_series[comp]["energy_j"]),
        }

    # Per-object seen & unseen
    for obj in seen_names:
        summary["per_object_seen_sr"][obj] = {
            m: float(np.mean([x.success for x in test_logs if x.method == m and x.obj_name == obj]) * 100.0)
            for m in ALL_BENCHMARK_METHODS
        }
    for m in sorted(set(x.method for x in unseen_logs)):
        sub = [x for x in unseen_logs if x.method == m]
        summary["unseen_object_eval"][m] = {
            "sr": float(np.mean([x.success for x in sub]) * 100.0),
            "time_s": float(np.mean([x.total_time_s for x in sub])),
            "energy_j": float(np.mean([x.total_energy_j for x in sub])),
            "moves": float(np.mean([x.active_moves for x in sub])),
            "n": len(sub),
        }
    for obj in unseen_names:
        summary["per_unseen_object_sr"][obj] = {
            m: float(np.mean([x.success for x in unseen_logs if x.method == m and x.obj_name == obj]) * 100.0)
            for m in sorted(set(x.method for x in unseen_logs))
        }

    # Missing-target safety with Wilson 95% CIs
    for m in sorted(set(x.method for x in missing_logs)):
        sub = [x for x in missing_logs if x.method == m]
        n_m = len(sub)
        k_ab = int(sum(x.safe_abort for x in sub))
        lo, hi = _wilson_ci95(k_ab, n_m)
        summary["missing_target_safety"][m] = {
            "n": n_m,
            "time_s": float(np.mean([x.total_time_s for x in sub])),
            "energy_j": float(np.mean([x.total_energy_j for x in sub])),
            "coll_pct": float(np.mean([x.collision for x in sub]) * 100.0),
            "abort_pct": (k_ab / max(n_m, 1)) * 100.0,
            "abort_ci95_wilson": [lo, hi],
        }
    return summary


if __name__ == "__main__":
    main()
