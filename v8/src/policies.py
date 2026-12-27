"""Policy runners and controlled single-component ablation controller for HiddenCupLab-v5.

Fixes all v4.1 policy/fairness flaws:
  1. D_GeomRayNBV uses the REAL depth-projected 3D voxel ray-cast prior (NOT hardcoded dummy box centers!).
  2. E_UncertNBV removes the stalling threshold bug so it properly explores high-uncertainty views.
  3. H_PICLAW_Ours uses strict Split Conformal Risk Control (NO `< 0.03` backdoor!).
  4. Missing-Target stress test fairly compares BOTH no-abort AND Vision-Only Threshold Abort baselines
     alongside Conformal Safe-Abort, measuring Safe-Abort Rate, Collision Rate, AND False-Abort Rate!
  5. Controlled single-component ablation flags isolate EVERY component cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .config import CAMERA_SPECS, ORTHOGONAL_RETRY_MAP, ExperimentConfig
from .conformal_safety import ConformalAbortCalibration, conformal_should_abort
from .energy_meter import RealEmbodiedEnergyMeter
from .env_maniskill import (
    execute_physical_view_move,
    execute_pure_physical_grasp,
    extract_raw_rgbd_and_params,
)
from .models import CupBoxSegNet, PICLAWWorldModel, SimpleMLPVisibilityPredictor
from .physics_3d import PersistentWorkspaceVoxelMap, compute_scale_normalized_visibility


def _triangulation_bonus(cand_idx: int, visited: set) -> float:
    """Azimuth diversity score in [0, 1] rewarding wide-baseline views for 3D centroid accuracy."""
    if not visited:
        return 0.0
    c_eye = CAMERA_SPECS[cand_idx]["eye"]
    az_c = float(np.arctan2(c_eye[1], c_eye[0]))
    vals = []
    for v in visited:
        v_eye = CAMERA_SPECS[v]["eye"]
        az_v = float(np.arctan2(v_eye[1], v_eye[0]))
        vals.append(abs(float(np.sin(az_c - az_v))))
    return float(min(vals)) if vals else 0.0


@dataclass
class PolicyAblationFlags:
    """Single-component toggles for controlled ablation experiments."""
    use_ucb: bool = True
    use_time_cost: bool = True
    use_energy_cost: bool = True
    use_conformal_abort: bool = True
    use_vision_only_abort: bool = False
    use_adaptive_3d_grasp: bool = True
    use_ortho_retry: bool = True


@dataclass
class EpisodeLog:
    method: str
    train_seed: int
    eval_seed: int
    stratum: str
    obj_name: str
    cup_present: int
    success: int
    total_time_s: float
    total_energy_j: float
    move_energy_j: float
    gpu_energy_j: float
    grasp_energy_j: float
    active_moves: int
    collision: int
    safe_abort: int
    false_abort: int
    final_p_exist: float
    final_best_vis: float
    scene_seed: int = -1
    grasp_mode: str = "native"
    views: str = ""


def observe_view_with_segnet(
    obs: dict,
    cam_idx: int,
    segnet: CupBoxSegNet,
    voxel_map: PersistentWorkspaceVoxelMap,
    meter: RealEmbodiedEnergyMeter,
    cfg: ExperimentConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, np.ndarray, float, Optional[Dict[str, float]], float, float]:
    """Capture noisy RGB-D frame, run CupBoxSegNet under NVML power metering, update the
    persistent 3D voxel occupancy map, and compute the 16-D Physics-3D ray prior."""
    rgb, depth_m, K, cam2world_gl = extract_raw_rgbd_and_params(obs, cam_idx, cfg, rng, add_noise=True)
    depth_norm = np.clip(depth_m / 1.5, 0.0, 1.0)
    rgbd_np = np.concatenate([rgb.transpose(2, 0, 1), depth_norm[None, :, :]], axis=0).astype(np.float32)
    rgbd_t = torch.from_numpy(rgbd_np)

    def _seg():
        with torch.no_grad():
            logits = segnet(rgbd_t.unsqueeze(0).to(device))
            probs = torch.sigmoid(logits)[0].cpu().numpy()
            return (probs[0] > 0.5).astype(np.float32), (probs[1] > 0.5).astype(np.float32)

    (obj_mask, box_mask), dt_seg, e_seg = meter.measure_gpu_call(_seg)
    vis = compute_scale_normalized_visibility(obj_mask, depth_m, K, ref_area_m2=cfg.ref_projected_area_m2)

    voxel_map.integrate_observation(cam_idx, depth_m, obj_mask, box_mask, K, cam2world_gl, vis)
    phys_prior = voxel_map.compute_physics_ray_prior()

    # Single-view simple centroid (for ablation comparing adaptive 3D fusion vs single-view centroid)
    single_grasp = None
    if voxel_map.target_pts_history:
        last_pts, _, _ = voxel_map.target_pts_history[-1]
        med = np.median(last_pts, axis=0)
        single_grasp = {
            "x": float(med[0]),
            "y": float(med[1]),
            "z": float(np.clip(med[2], 0.030, 0.058)),
            "pre_grasp_z": 0.30,
        }

    x_6ch = np.concatenate([
        rgbd_np,
        obj_mask[None, :, :],
        box_mask[None, :, :],
    ], axis=0).astype(np.float32)

    return torch.from_numpy(x_6ch), phys_prior, vis, single_grasp, dt_seg, e_seg


def run_episode(
    env,
    segnet: CupBoxSegNet,
    world_model: PICLAWWorldModel,
    mlp_model: SimpleMLPVisibilityPredictor,
    meter: RealEmbodiedEnergyMeter,
    cfg: ExperimentConfig,
    device: torch.device,
    method: str,
    train_seed: int,
    eval_seed: int,
    scene_seed: int,
    stratum: str,
    obj_idx: int,
    conformal_cal: Optional[ConformalAbortCalibration] = None,
    ablation: Optional[PolicyAblationFlags] = None,
    dual_occluders: bool = True,
) -> EpisodeLog:
    """Run one complete closed-loop episode under any benchmark policy or controlled ablation."""
    ab = ablation or PolicyAblationFlags()
    obs, _ = env.reset(
        seed=scene_seed,
        options={"stratum": stratum, "obj_idx": obj_idx, "dual_occluders": dual_occluders,
                 "start_at_view0": cfg.start_at_view0},
    )
    cup_present = bool(env.unwrapped.cup_present)
    obj_name = env.unwrapped.active_object_name if cup_present else "missing"
    ep_rng = np.random.default_rng(scene_seed * 13 + 7)

    voxel_map = PersistentWorkspaceVoxelMap(cfg)
    cur_pose = 0
    visited = {0}
    view_log = [0]
    last_empty_pose: Optional[int] = None
    h: Optional[torch.Tensor] = None
    belief_current = False  # True once the current image has been folded into the GRU state

    x_cur, phys_prior, vis_cur, single_grasp, dt_seg, e_seg = observe_view_with_segnet(
        obs, cur_pose, segnet, voxel_map, meter, cfg, device, ep_rng
    )
    best_vis = vis_cur
    best_single_grasp = single_grasp
    last_p_exist = 1.0

    used_time = dt_seg
    move_energy = 0.0
    gpu_energy = e_seg
    grasp_energy = 0.0
    moves = 0

    def _wm_step():
        with torch.no_grad():
            x_b = x_cur.unsqueeze(0).to(device)
            p_b = torch.tensor([cur_pose], dtype=torch.long, device=device)
            pp_b = torch.from_numpy(phys_prior).unsqueeze(0).to(device)
            h_next = world_model.step_belief(x_b, p_b, pp_b, h)
            mv, sv, pe = world_model.predict_all_poses_and_existence(h_next, pp_b)
            return h_next, mv[0].cpu().numpy(), sv[0].cpu().numpy(), float(pe[0].item())

    def _mlp_step():
        with torch.no_grad():
            x_b = x_cur.unsqueeze(0).to(device)
            p_b = torch.tensor([cur_pose], dtype=torch.long, device=device)
            mv, pe = mlp_model(x_b, p_b)
            return mv[0].cpu().numpy(), float(pe[0].item())

    if method == "B_AlwaysTop":
        chosen = 3
        view_log.append(chosen)
        t_m, e_m, _ = execute_physical_view_move(env, cur_pose, chosen, cfg, meter)
        used_time += t_m
        move_energy += e_m
        moves += 1
        cur_pose = chosen
        obs = env.unwrapped.get_obs()
        x_cur, phys_prior, vis_new, sg_new, dt_s2, e_s2 = observe_view_with_segnet(
            obs, cur_pose, segnet, voxel_map, meter, cfg, device, ep_rng
        )
        used_time += dt_s2
        gpu_energy += e_s2
        if vis_new > best_vis:
            best_vis = vis_new
            best_single_grasp = sg_new

    elif method != "A_Direct":
        max_steps = cfg.max_active_moves
        for _ in range(max_steps):
            if cfg.stop_vis is not None:
                if method != "I_Exhaustive_GateOFF" and best_vis >= cfg.stop_vis:
                    break
            else:
                if method in ("H_PICLAW_Ours", "F_MLP_CostGate", "C_RandomView", "D_GeomRayNBV") and best_vis >= cfg.v_min_grasp:
                    break
                if method in ("G_GreedyNBV", "E_UncertNBV") and best_vis >= cfg.nbv_vis_target:
                    break

            cands = [
                c for c in range(len(CAMERA_SPECS))
                if c not in visited and (cfg.allowed_views is None or c in cfg.allowed_views)
            ]
            if (
                method in ("H_PICLAW_Ours", "F_MLP_CostGate")
                and ab.use_ortho_retry
                and last_empty_pose is not None
            ):
                ortho = [c for c in ORTHOGONAL_RETRY_MAP[last_empty_pose] if c in cands]
                if ortho:
                    cands = ortho
                cur_tau = 1.35 * cfg.tau
            else:
                cur_tau = cfg.tau
            if not cands:
                break

            chosen: Optional[int] = None

            if method == "C_RandomView":
                chosen = int(ep_rng.choice(cands))

            elif method == "D_GeomRayNBV":
                # Real depth-projected 3D voxel ray-cast + shadow-disocclusion NBV (no learned model)
                ray_vis = phys_prior[: len(CAMERA_SPECS)]
                shadow_gain = phys_prior[len(CAMERA_SPECS) :]
                scores = {c: float(max(0.0, ray_vis[c] - best_vis) + 0.65 * shadow_gain[c]) for c in cands}
                best_c = max(scores, key=scores.get)
                if scores[best_c] > 0.03 or (moves == 0 and best_vis < 0.15):
                    chosen = best_c

            elif method == "F_MLP_CostGate":
                (pred_v, p_ex), dt_inf, e_inf = meter.measure_gpu_call(_mlp_step)
                used_time += dt_inf
                gpu_energy += e_inf
                last_p_exist = p_ex
                pred_gains = np.maximum(0.0, pred_v - best_vis)

                best_score = -1e9
                for c in cands:
                    t_est = cfg.estimate_move_time(cur_pose, c)
                    e_est = cfg.estimate_move_energy(cur_pose, c)
                    if (used_time + t_est + 3.2 > cfg.b_time_s) or (move_energy + gpu_energy + e_est + 550.0 > cfg.b_energy_j):
                        continue
                    score = float(pred_gains[c] - cfg.lam_t * t_est - cfg.lam_e * e_est)
                    if score > best_score:
                        best_score = score
                        chosen = c
                if best_score <= cur_tau and not (moves == 0 and best_vis < 0.08):
                    chosen = None

            else:
                (h, pred_v, pred_std, p_ex), dt_inf, e_inf = meter.measure_gpu_call(_wm_step)
                belief_current = True
                used_time += dt_inf
                gpu_energy += e_inf
                last_p_exist = p_ex
                pred_gains = np.maximum(0.0, pred_v - best_vis)

                if method == "E_UncertNBV":
                    # Fixed bug vs v4.1: always picks highest epistemic uncertainty view (no premature stall)
                    chosen = max(cands, key=lambda c: float(pred_std[c]))

                elif method == "G_GreedyNBV":
                    scores = {c: float(pred_gains[c] + 0.35 * pred_std[c]) for c in cands}
                    best_c = max(scores, key=scores.get)
                    if scores[best_c] > 0.03 or (moves == 0 and best_vis < 0.10):
                        chosen = best_c

                elif method == "I_Exhaustive_GateOFF":
                    chosen = max(cands, key=lambda c: float(pred_gains[c] + 0.20 * pred_std[c]))

                else:  # H_PICLAW_Ours (v7: triangulation diversity + visibility-conditioned cost gate)
                    beta = cfg.beta_ucb if ab.use_ucb else 0.0
                    cost_scale = cfg.low_vis_cost_scale if best_vis < cfg.v_min_grasp else 1.0
                    lt = (cfg.lam_t * cost_scale) if ab.use_time_cost else 0.0
                    le = (cfg.lam_e * cost_scale) if ab.use_energy_cost else 0.0
                    eff_tau = min(cur_tau, cfg.low_vis_tau) if best_vis < cfg.v_min_grasp else cur_tau
                    best_score = -1e9
                    for c in cands:
                        t_est = cfg.estimate_move_time(cur_pose, c)
                        e_est = cfg.estimate_move_energy(cur_pose, c)
                        if (used_time + t_est + 3.2 > cfg.b_time_s) or (move_energy + gpu_energy + e_est + 550.0 > cfg.b_energy_j):
                            continue
                        triang_bonus = cfg.w_triang * _triangulation_bonus(c, visited)
                        score = float((pred_gains[c] + beta * pred_std[c] + triang_bonus) - lt * t_est - le * e_est)
                        if score > best_score:
                            best_score = score
                            chosen = c
                    # Require >= 1 verification view when initial front view is occluded
                    if best_score <= eff_tau and not (moves < cfg.min_verify_moves_for_abort and best_vis < 0.08):
                        chosen = None

            if chosen is None:
                break

            t_m, e_m, _ = execute_physical_view_move(env, cur_pose, chosen, cfg, meter)
            used_time += t_m
            move_energy += e_m
            moves += 1
            cur_pose = chosen
            visited.add(chosen)
            view_log.append(chosen)
            belief_current = False

            obs = env.unwrapped.get_obs()
            x_cur, phys_prior, vis_new, sg_new, dt_s2, e_s2 = observe_view_with_segnet(
                obs, cur_pose, segnet, voxel_map, meter, cfg, device, ep_rng
            )
            used_time += dt_s2
            gpu_energy += e_s2

            if vis_new < 0.03:
                last_empty_pose = cur_pose
            else:
                last_empty_pose = None
                if vis_new > best_vis:
                    best_vis = vis_new
                    best_single_grasp = sg_new

        # Final belief update after last active move so p_exist reflects ALL collected views
        # (v5 repeated the update on an already processed image whenever the gate stopped the search.)
        if method == "H_PICLAW_Ours" and moves > 0 and not belief_current:
            (h, _, _, p_ex), dt_inf, e_inf = meter.measure_gpu_call(_wm_step)
            used_time += dt_inf
            gpu_energy += e_inf
            last_p_exist = p_ex
        elif method == "F_MLP_CostGate" and moves > 0:
            (_, p_ex), dt_inf, e_inf = meter.measure_gpu_call(_mlp_step)
            used_time += dt_inf
            gpu_energy += e_inf
            last_p_exist = p_ex

    # Safe-Abort Decision (STRICT — NO `< 0.03` BACKDOOR!)
    should_abort = False
    if method == "H_PICLAW_Ours":
        if ab.use_conformal_abort and conformal_cal is not None:
            should_abort = conformal_should_abort(
                p_exist=last_p_exist,
                obs_vis=best_vis,
                calibration=conformal_cal,
                moves_taken=moves,
                min_verify_moves=cfg.min_verify_moves_for_abort,
            )
        elif ab.use_vision_only_abort:
            should_abort = bool(moves >= 1 and best_vis < cfg.vision_abort_thresh)
    elif ab.use_vision_only_abort:
        # Fair vision-only threshold abort variant for baselines (e.g., GreedyNBV+VisAbort, MLP+VisAbort)
        should_abort = bool(moves >= 1 and best_vis < cfg.vision_abort_thresh)

    if should_abort:
        safe_abort = True
        false_abort = bool(cup_present)
        success, collision = False, False
    else:
        safe_abort = False
        false_abort = False
        if cfg.grasp_mode == "native":
            use_adaptive = ab.use_adaptive_3d_grasp and method in ("H_PICLAW_Ours", "I_Exhaustive_GateOFF", "D_GeomRayNBV", "G_GreedyNBV")
        else:
            use_adaptive = cfg.grasp_mode == "adaptive" and ab.use_adaptive_3d_grasp
        if use_adaptive:
            grasp_spec = voxel_map.synthesize_adaptive_3d_grasp()
        else:
            grasp_spec = best_single_grasp
        success, collision, t_g, e_g = execute_pure_physical_grasp(env, grasp_spec, cfg, meter, ep_rng)
        used_time += t_g
        grasp_energy += e_g

    return EpisodeLog(
        method=method,
        train_seed=train_seed,
        eval_seed=eval_seed,
        stratum=stratum,
        obj_name=obj_name,
        cup_present=int(cup_present),
        success=int(success),
        total_time_s=float(used_time),
        total_energy_j=float(move_energy + gpu_energy + grasp_energy),
        move_energy_j=float(move_energy),
        gpu_energy_j=float(gpu_energy),
        grasp_energy_j=float(grasp_energy),
        active_moves=int(moves),
        collision=int(collision),
        safe_abort=int(safe_abort),
        false_abort=int(false_abort),
        final_p_exist=float(last_p_exist),
        final_best_vis=float(best_vis),
        scene_seed=int(scene_seed),
        grasp_mode=cfg.grasp_mode,
        views="-".join(str(v) for v in view_log),
    )
