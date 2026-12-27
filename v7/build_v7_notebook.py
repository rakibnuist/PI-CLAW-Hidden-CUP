#!/usr/bin/env python3
"""Build Hidden_CUP_v7_Fixed_Colab.ipynb and unpack v7 modular codebase from v6.

Reads notebooks/Hidden_CUP_v6_Corrected_Colab.ipynb (never modifies v6), applies
all evidence-based v7 fixes derived from the live EvoLab v6 runs, unpacks the
upgraded 16 modules into v7/{src,analysis,tests}/, and writes
notebooks/Hidden_CUP_v7_Fixed_Colab.ipynb.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V6_NB_PATH = PROJECT_ROOT / "notebooks" / "Hidden_CUP_v6_Corrected_Colab.ipynb"
V7_NB_PATH = PROJECT_ROOT / "notebooks" / "Hidden_CUP_v7_Fixed_Colab.ipynb"
V7_DIR = PROJECT_ROOT / "v7"


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise AssertionError(f"[v7 patch FAILED] Snippet not found for: {label}")
    count = text.count(old)
    if count != 1:
        raise AssertionError(f"[v7 patch FAILED] Expected 1 match for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_config(src: str) -> str:
    src = _replace_exact(
        src,
        "    0: [3, 6, 7, 1, 2],",
        "    0: [4, 5, 3, 6, 7, 1, 2],",
        "config.ORTHOGONAL_RETRY_MAP[0] unblock cam_4/cam_5",
    )
    src = _replace_exact(
        src,
        "    max_active_moves: int = 4          # Longer horizon (up to 4 moves) for dual-occluder clutter\n",
        (
            "    max_active_moves: int = 4          # Longer horizon (up to 4 moves) for dual-occluder clutter\n"
            "\n"
            "    # v7 triangulation & visibility-conditioned cost-gate parameters\n"
            "    w_triang: float = 0.06             # 3D multi-view azimuth diversity bonus\n"
            "    low_vis_cost_scale: float = 0.35   # Relax movement cost while best_vis < v_min_grasp\n"
            "    low_vis_tau: float = 0.020         # Relax utility threshold while best_vis < v_min_grasp\n"
        ),
        "config.ExperimentConfig v7 tuning fields",
    )
    return src


def patch_physics_3d(src: str) -> str:
    # Add rim-grasp helper right after narrow_closing_angle
    helper_anchor = "class PersistentWorkspaceVoxelMap:"
    rim_helper = '''def compute_rim_grasp_if_too_wide(
    cloud_xy: np.ndarray,
    z_max: float,
    max_open_m: float = 0.078,
    rim_inset_m: float = 0.008,
) -> Optional[Dict[str, float]]:
    """Rim-grasp fallback for wide hollow objects (e.g., 024_bowl ~16 cm > 8 cm Panda opening).

    When the minimum 97th-3rd percentile span across all 12 closing directions exceeds
    `max_open_m`, target the rim wall on the -x side (closest to the Panda base), shifted
    inward by `rim_inset_m`, and close radially across the rim wall.
    """
    if len(cloud_xy) < 12:
        return None
    angles = np.linspace(0.0, np.pi, 12, endpoint=False)
    min_width = min(
        float(np.percentile(cloud_xy[:, 0] * np.cos(a) + cloud_xy[:, 1] * np.sin(a), 97)
              - np.percentile(cloud_xy[:, 0] * np.cos(a) + cloud_xy[:, 1] * np.sin(a), 3))
        for a in angles
    )
    if min_width <= max_open_m:
        return None
    # Select points along the near (-x) edge closest to the Panda base
    x_low = float(np.percentile(cloud_xy[:, 0], 5))
    near_band = cloud_xy[cloud_xy[:, 0] <= x_low + 0.025]
    if len(near_band) < 3:
        near_band = cloud_xy
    center_xy = np.median(cloud_xy, axis=0)
    rim_xy = np.array([x_low + rim_inset_m, float(np.median(near_band[:, 1]))], dtype=np.float32)
    radial = center_xy - rim_xy
    closing_angle = float(np.arctan2(radial[1], radial[0]) % np.pi) if float(np.linalg.norm(radial)) > 1e-4 else 0.0
    grasp_z = float(np.clip(z_max - 0.015, 0.018, 0.125))
    return {
        "x": float(rim_xy[0]),
        "y": float(rim_xy[1]),
        "z": grasp_z,
        "z_fit": grasp_z,
        "closing_angle": closing_angle,
        "is_rim_grasp": 1,
        "min_width_m": float(min_width),
    }


'''
    src = _replace_exact(src, helper_anchor, rim_helper + helper_anchor, "physics_3d add rim grasp helper")

    # Continuous 3D viewing-ray surface-to-centroid offset (fixes binary 2.2 cm shift on steep cam_6/cam_7)
    old_offset = """                # First-principles surface-to-centroid ray offset: RGB-D measures the front face
                # of an opaque 3D object; shift along viewing ray by half nominal object radius (~2.2 cm)
                # for oblique views (or -1.6 cm in Z for overhead views) to recover true volume centroid.
                pts_centered = inliers.copy()
                if is_overhead:
                    pts_centered[:, 2] = np.maximum(0.015, pts_centered[:, 2] - 0.016)
                else:
                    ray_xy = med[:2] - cam_eye[:2]
                    norm_xy = float(np.linalg.norm(ray_xy))
                    if norm_xy > 1e-4:
                        pts_centered[:, :2] = pts_centered[:, :2] + 0.022 * (ray_xy / norm_xy)[None, :]
                self.target_pts_history.append((pts_centered, float(vis_score), is_overhead))"""

    new_offset = """                # v7.1 tapered viewing-ray surface-to-centroid offset:
                #   - overhead cam_3 (|u_xy| <= 0.30): 0.0 mm XY shift (full top rim already centered)
                #   - steep cam_6/cam_7 (|u_xy| ~ 0.55): ~10.0 mm XY shift (avoids overshooting small cups)
                #   - side cam_0/1/2/4/5 (|u_xy| >= 0.85): 22.0 mm XY shift (centers 68 mm soup cans)
                # Preserve true surface Z in target_pts_history so 0.55 * z_max is not double-shrunk
                # below ~30 mm on 61-64 mm cups (065-a/b_cups), while still using -16 mm interior Z
                # for voxel TARGET occupancy on steep/overhead views.
                pts_centered = inliers.copy()
                ray_3d = med - cam_eye
                ray_norm = float(np.linalg.norm(ray_3d))
                if ray_norm > 1e-4:
                    u = ray_3d / ray_norm
                    horiz = float(np.linalg.norm(u[:2]))
                    xy_frac = float(np.clip((horiz - 0.30) / 0.55, 0.0, 1.0))
                    if horiz > 1e-4 and xy_frac > 0.0:
                        pts_centered[:, :2] = pts_centered[:, :2] + (0.022 * xy_frac) * (u[:2] / horiz)[None, :]
                    elev_w = float(abs(u[2]))
                else:
                    u = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                    elev_w = 1.0 if is_overhead else 0.0
                self.target_pts_history.append((pts_centered, float(vis_score), elev_w))
                vox_pts = pts_centered.copy()
                if u[2] < -0.7:
                    vox_pts[:, 2] = np.maximum(0.015, vox_pts[:, 2] + 0.016 * float(u[2]))
                ix, iy, iz, _ = self._world_to_idx(vox_pts)
                self.grid[ix, iy, iz] = self.TARGET"""

    src = _replace_exact(
        src,
        old_offset + "\n                ix, iy, iz, _ = self._world_to_idx(pts_centered)\n                self.grid[ix, iy, iz] = self.TARGET",
        new_offset,
        "physics_3d v7.1 tapered ray offset and unshifted grasp Z",
    )

    # Elevation-weighted XY fusion + lower short-object clamp (0.018 m) + wide-bowl rim grasp
    old_synth = """        # Combine weighted 3D point cloud across all views where target was seen
        all_pts = []
        oh_xy_list, oh_w_list = [], []
        ob_xy_list, ob_w_list = [], []
        z_top_candidates = []

        for pts, v_obs, is_oh in self.target_pts_history:
            if len(pts) < 4:
                continue
            all_pts.append(pts)
            med_xy = np.median(pts[:, :2], axis=0)
            if is_oh:
                oh_xy_list.append(med_xy)
                oh_w_list.append(v_obs)
            else:
                ob_xy_list.append(med_xy)
                ob_w_list.append(v_obs)
            z_top_candidates.append(float(np.percentile(pts[:, 2], 90)))

        if not all_pts:
            return None

        cloud = np.concatenate(all_pts, axis=0)
        z_max = float(np.percentile(cloud[:, 2], 92))
        z_min = max(0.0, float(np.percentile(cloud[:, 2], 8)))
        est_height = max(0.04, z_max - min(z_min, 0.015))

        # Overhead views have minimal parallax bias in XY; oblique views refine height & fill gaps
        if oh_xy_list:
            w = np.asarray(oh_w_list, dtype=np.float32)
            xy = np.sum(np.stack(oh_xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)
        else:
            w = np.asarray(ob_w_list, dtype=np.float32)
            xy = np.sum(np.stack(ob_xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)

        # Adaptive grasp height: grab firmly around middle body (~55% of top z_max, safely above base
        # and below rim for both short cups ~0.045 m and tall bottles ~0.105 m)
        grasp_z = float(np.clip(0.55 * z_max, 0.030, 0.125))
        pre_grasp_z = float(max(0.32, z_max + 0.15))

        return {
            "x": float(xy[0]),
            "y": float(xy[1]),
            "z": grasp_z,
            # The fingers reach about 45 mm below the palm, so a lower grasp pushes the palm onto the object
            "z_fit": float(np.clip(max(grasp_z, z_max - 0.045), 0.030, 0.180)),
            "closing_angle": narrow_closing_angle(cloud[:, :2]),
            "z_max": z_max,
            "est_height": est_height,
            "pre_grasp_z": pre_grasp_z,
            "n_points": int(len(cloud)),
        }"""

    new_synth = """        # v7 elevation-weighted multi-view fusion across all views where target was seen
        all_pts = []
        xy_list, w_list = [], []
        z_top_candidates = []

        for pts, v_obs, elev_meta in self.target_pts_history:
            if len(pts) < 4:
                continue
            all_pts.append(pts)
            med_xy = np.median(pts[:, :2], axis=0)
            elev_w = (1.0 if elev_meta else 0.0) if isinstance(elev_meta, bool) else float(np.clip(elev_meta, 0.0, 1.0))
            xy_list.append(med_xy)
            w_list.append(max(float(v_obs), 1e-3) * (1.0 + 0.5 * elev_w))
            z_top_candidates.append(float(np.percentile(pts[:, 2], 90)))

        if not all_pts:
            return None

        cloud = np.concatenate(all_pts, axis=0)
        z_max = float(np.percentile(cloud[:, 2], 92))
        z_min = max(0.0, float(np.percentile(cloud[:, 2], 8)))
        est_height = max(0.025, z_max - min(z_min, 0.015))

        w = np.asarray(w_list, dtype=np.float32)
        xy = np.sum(np.stack(xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)

        # v7 lower clamp (0.018 m) so short cans (~3.3 cm tuna can) are gripped at mid-body, not rim
        grasp_z = float(np.clip(0.55 * z_max, 0.018, 0.125))
        pre_grasp_z = float(max(0.32, z_max + 0.15))

        # v7.1 rim-grasp fallback for wide hollow objects (e.g., 024_bowl > 7.8 cm across all axes)
        rim = compute_rim_grasp_if_too_wide(cloud[:, :2], z_max)
        if rim is not None:
            return {
                "x": rim["x"],
                "y": rim["y"],
                "z": rim["z"],
                "z_fit": rim["z_fit"],
                "closing_angle": rim["closing_angle"],
                "is_rim_grasp": 1,
                "z_max": z_max,
                "est_height": est_height,
                "pre_grasp_z": pre_grasp_z,
                "n_points": int(len(cloud)),
            }

        return {
            "x": float(xy[0]),
            "y": float(xy[1]),
            "z": grasp_z,
            # The fingers reach about 45 mm below the palm, so a lower grasp pushes the palm onto the object
            "z_fit": float(np.clip(max(grasp_z, z_max - 0.045), 0.018, 0.180)),
            "closing_angle": narrow_closing_angle(cloud[:, :2]),
            "is_rim_grasp": 0,
            "z_max": z_max,
            "est_height": est_height,
            "pre_grasp_z": pre_grasp_z,
            "n_points": int(len(cloud)),
        }"""

    src = _replace_exact(src, old_synth, new_synth, "physics_3d synthesize_adaptive_3d_grasp v7")
    return src


def patch_env_maniskill(src: str) -> str:
    src = _replace_exact(
        src,
        "    max_approach_steps = 28 if closing_angle is None else 60  # a 90 degree turn needs about 40 steps",
        "    max_approach_steps = 45 if closing_angle is None else 72  # v7: extra settle budget from cam_0",
        "env_maniskill max_approach_steps v7",
    )
    src = _replace_exact(
        src,
        "            if (step >= 10 and aligned and float(np.linalg.norm(tcp[:2] - pre_grasp[:2])) < 0.014) or step >= max_approach_steps:",
        "            if (step >= 10 and aligned and float(np.linalg.norm(tcp[:2] - pre_grasp[:2])) < 0.010) or step >= max_approach_steps:",
        "env_maniskill tighter XY convergence v7",
    )
    return src


def patch_policies(src: str) -> str:
    helper = '''def _triangulation_bonus(cand_idx: int, visited: set) -> float:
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


'''
    src = _replace_exact(
        src,
        "@dataclass\nclass PolicyAblationFlags:",
        helper + "@dataclass\nclass PolicyAblationFlags:",
        "policies add _triangulation_bonus helper",
    )

    old_gate = """                else:  # H_PICLAW_Ours (Full or Controlled Ablation)
                    beta = cfg.beta_ucb if ab.use_ucb else 0.0
                    lt = cfg.lam_t if ab.use_time_cost else 0.0
                    le = cfg.lam_e if ab.use_energy_cost else 0.0
                    best_score = -1e9
                    for c in cands:
                        t_est = cfg.estimate_move_time(cur_pose, c)
                        e_est = cfg.estimate_move_energy(cur_pose, c)
                        if (used_time + t_est + 3.2 > cfg.b_time_s) or (move_energy + gpu_energy + e_est + 550.0 > cfg.b_energy_j):
                            continue
                        score = float((pred_gains[c] + beta * pred_std[c]) - lt * t_est - le * e_est)
                        if score > best_score:
                            best_score = score
                            chosen = c
                    # Require >= 1 verification view when initial front view is occluded
                    if best_score <= cur_tau and not (moves < cfg.min_verify_moves_for_abort and best_vis < 0.08):
                        chosen = None"""

    new_gate = """                else:  # H_PICLAW_Ours (v7: triangulation diversity + visibility-conditioned cost gate)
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
                        chosen = None"""

    src = _replace_exact(src, old_gate, new_gate, "policies H_PICLAW_Ours v7 gate")
    return src


def patch_real_ycbv(src: str) -> str:
    src = _replace_exact(
        src,
        "    moves = 0\n\n    def _wm_step():",
        "    moves = 0\n    belief_current = False\n\n    def _wm_step():",
        "real_ycbv init belief_current",
    )
    src = _replace_exact(
        src,
        "            else:\n                (h, pv, ps, pex), dt_i, ej_i = meter.measure_gpu_call(_wm_step)\n                gpu_s += dt_i; gpu_j += ej_i; last_p_exist = pex",
        "            else:\n                (h, pv, ps, pex), dt_i, ej_i = meter.measure_gpu_call(_wm_step)\n                belief_current = True\n                gpu_s += dt_i; gpu_j += ej_i; last_p_exist = pex",
        "real_ycbv mark belief_current True",
    )
    src = _replace_exact(
        src,
        """                else:  # F_PICLAW_Ours
                    best_sc = -1e9
                    for c in cands:
                        d_m = float(sc["dist_mat"][cur, c])
                        t_m = 0.40 + d_m / 0.14
                        e_m = 165.0 * t_m
                        s_c = float((pg[c] + 0.35 * ps[c]) - 0.012 * t_m - 0.000035 * e_m)
                        if s_c > best_sc:
                            best_sc, chosen = s_c, c
                    if best_sc <= 0.04 and not (moves == 0 and best_obs_vis < 0.12):
                        chosen = None""",
        """                else:  # F_PICLAW_Ours (v7 visibility-conditioned cost gate)
                    cost_scale = 0.35 if best_obs_vis < 0.70 else 1.0
                    eff_tau = 0.02 if best_obs_vis < 0.70 else 0.04
                    best_sc = -1e9
                    for c in cands:
                        d_m = float(sc["dist_mat"][cur, c])
                        t_m = 0.40 + d_m / 0.14
                        e_m = 165.0 * t_m
                        s_c = float((pg[c] + 0.35 * ps[c]) - (0.012 * cost_scale) * t_m - (0.000035 * cost_scale) * e_m)
                        if s_c > best_sc:
                            best_sc, chosen = s_c, c
                    if best_sc <= eff_tau and not (moves == 0 and best_obs_vis < 0.12):
                        chosen = None""",
        "real_ycbv visibility-conditioned cost gate",
    )
    src = _replace_exact(
        src,
        "            moves += 1; cur = chosen; visited.add(chosen)\n",
        "            moves += 1; cur = chosen; visited.add(chosen)\n            belief_current = False\n",
        "real_ycbv reset belief_current after move",
    )
    src = _replace_exact(
        src,
        '        if method == "F_PICLAW_Ours" and moves > 0:',
        '        if method == "F_PICLAW_Ours" and moves > 0 and not belief_current:',
        "real_ycbv avoid duplicate _wm_step",
    )
    src = _replace_exact(
        src,
        "        cal = calibrate_conformal_safe_abort(cal_abs_scores, delta=0.05)",
        "        cal = calibrate_conformal_safe_abort(cal_abs_scores, delta=0.03)",
        "real_ycbv tighten conformal delta=0.03",
    )
    src = _replace_exact(
        src,
        'delta=0.05) ===")',
        'delta=0.03) ===")',
        "real_ycbv update delta log banner",
    )
    src = _replace_exact(
        src,
        'out_json = os.path.join(ROOT, "v6_real_ycbv_results.json")',
        'out_json = os.path.join(ROOT, "v7_real_ycbv_results.json")',
        "real_ycbv output json path",
    )
    src = src.replace("paper_figures_v6", "paper_figures_v7")
    return src


def patch_tests(src: str) -> str:
    extra_tests = '''

def test_v7_continuous_ray_offset_steep_vs_side():
    cfg = ExperimentConfig()
    K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    depth = np.full((128, 128), 0.50, dtype=np.float32)
    obj_mask = np.zeros((128, 128), dtype=np.float32)
    box_mask = np.zeros((128, 128), dtype=np.float32)
    obj_mask[58:70, 58:70] = 1.0
    depth[58:70, 58:70] = 0.42
    c2w = np.eye(4, dtype=np.float32)
    c2w[2, 3] = 0.47  # Place backprojected object at tabletop height z = 0.47 - 0.42 = 0.05 m

    # All 3 regimes: overhead (cam_3), steep (cam_7), side (cam_4)
    v_top = PersistentWorkspaceVoxelMap(cfg)
    v_top.integrate_observation(3, depth, obj_mask, box_mask, K, c2w, 0.8)
    v_steep = PersistentWorkspaceVoxelMap(cfg)
    v_steep.integrate_observation(7, depth, obj_mask, box_mask, K, c2w, 0.6)
    v_side = PersistentWorkspaceVoxelMap(cfg)
    v_side.integrate_observation(4, depth, obj_mask, box_mask, K, c2w, 0.6)

    pts_top, _, elev_top = v_top.target_pts_history[0]
    pts_steep, _, elev_steep = v_steep.target_pts_history[0]
    pts_side, _, elev_side = v_side.target_pts_history[0]
    raw_pts = backproject_mask_to_world(obj_mask, depth, K, c2w)
    med_raw_xy = np.median(raw_pts[:, :2], axis=0)
    med_raw_z = float(np.median(raw_pts[:, 2]))

    shift_top = float(np.linalg.norm(np.median(pts_top[:, :2], axis=0) - med_raw_xy))
    shift_steep = float(np.linalg.norm(np.median(pts_steep[:, :2], axis=0) - med_raw_xy))
    shift_side = float(np.linalg.norm(np.median(pts_side[:, :2], axis=0) - med_raw_xy))
    dz_top = float(np.median(pts_top[:, 2]) - med_raw_z)

    # Overhead cam_3: 0.0 mm XY shift and unshifted surface Z (no double-shrink on 61-64 mm cups)
    assert shift_top < 1e-5, f"Expected cam_3 XY shift ~0.0 m, got {shift_top:.4f} m"
    assert abs(dz_top) < 1e-5, f"Expected cam_3 Z unshifted in target_pts_history, got {dz_top:.4f} m"
    # Steep cam_7: intermediate shift strictly between overhead and side
    assert elev_steep > elev_side, f"Expected steep elev {elev_steep} > side elev {elev_side}"
    assert 0.005 < shift_steep < shift_side, f"Expected 5mm < steep ({shift_steep:.4f}) < side ({shift_side:.4f})"
    # Side cam_4: full ~22 mm XY shift restoring 005_tomato_soup_can centering
    assert 0.020 <= shift_side <= 0.0225, f"Expected cam_4 XY shift ~0.022 m, got {shift_side:.4f} m"

    # Unshifted 61.5 mm cup seen from cam_3 keeps grasp_z ~ 33.8 mm (not 25 mm)
    v_cup = PersistentWorkspaceVoxelMap(cfg)
    rng = np.random.default_rng(11)
    cup_pts = np.column_stack([
        rng.uniform(-0.028, 0.028, 120),
        rng.uniform(-0.028, 0.028, 120),
        rng.uniform(0.055, 0.0615, 120),
    ]).astype(np.float32)
    v_cup.target_pts_history.append((cup_pts, 0.8, elev_top))
    g_cup = v_cup.synthesize_adaptive_3d_grasp()
    assert g_cup is not None and 0.031 <= g_cup["z"] <= 0.036, f"Expected 61.5mm cup grasp_z ~33.8mm, got {g_cup}"
    print(f"[PASS] test_v7_continuous_ray_offset_steep_vs_side (top={shift_top:.4f}m, steep={shift_steep:.4f}m, side={shift_side:.4f}m, cup_z={g_cup['z']:.3f}m)")


def test_v7_short_object_grasp_z_and_bowl_rim_grasp():
    from src.physics_3d import compute_rim_grasp_if_too_wide
    cfg = ExperimentConfig()
    rng = np.random.default_rng(7)
    # 1) Short 3.3 cm tuna can -> grasp_z must drop below old 0.030 m clamp
    v_short = PersistentWorkspaceVoxelMap(cfg)
    can_pts = np.column_stack([
        rng.uniform(-0.03, 0.03, 120),
        rng.uniform(-0.03, 0.03, 120),
        rng.uniform(0.005, 0.033, 120),
    ]).astype(np.float32)
    v_short.target_pts_history.append((can_pts, 0.8, 0.9))
    g_short = v_short.synthesize_adaptive_3d_grasp()
    assert g_short is not None and g_short["z"] < 0.025 and g_short["is_rim_grasp"] == 0, f"Bad short grasp: {g_short}"

    # 2) Soup can (68 mm diameter) must NOT trigger rim grasp (threshold 78 mm)
    theta_s = rng.uniform(0, 2 * np.pi, 300)
    soup_xy = np.column_stack([0.034 * np.cos(theta_s), 0.034 * np.sin(theta_s)]).astype(np.float32)
    assert compute_rim_grasp_if_too_wide(soup_xy, 0.102) is None, "68 mm soup can must not trigger rim grasp"

    # 3) Wide tuna can (85.5 mm diameter) MUST trigger rim grasp
    tuna_xy = np.column_stack([0.04275 * np.cos(theta_s), 0.04275 * np.sin(theta_s)]).astype(np.float32)
    assert compute_rim_grasp_if_too_wide(tuna_xy, 0.0335) is not None, "85.5 mm tuna can should trigger rim grasp"

    # 4) Wide 16 cm bowl -> rim grasp fallback near -x edge (not hollow center)
    v_bowl = PersistentWorkspaceVoxelMap(cfg)
    theta = rng.uniform(0, 2 * np.pi, 300)
    r = rng.uniform(0.068, 0.082, 300)
    bowl_pts = np.column_stack([
        r * np.cos(theta),
        r * np.sin(theta),
        rng.uniform(0.02, 0.055, 300),
    ]).astype(np.float32)
    v_bowl.target_pts_history.append((bowl_pts, 0.9, 0.9))
    g_bowl = v_bowl.synthesize_adaptive_3d_grasp()
    assert g_bowl is not None and g_bowl["is_rim_grasp"] == 1 and g_bowl["x"] < -0.05, f"Bad bowl rim grasp: {g_bowl}"
    print(f"[PASS] test_v7_short_object_grasp_z_and_bowl_rim_grasp (can_z={g_short['z']:.3f}m, bowl_x={g_bowl['x']:.3f}m)")


def test_v7_orthogonal_retry_includes_far_views():
    from src.config import ORTHOGONAL_RETRY_MAP
    assert 4 in ORTHOGONAL_RETRY_MAP[0] and 5 in ORTHOGONAL_RETRY_MAP[0]
    print(f"[PASS] test_v7_orthogonal_retry_includes_far_views ({ORTHOGONAL_RETRY_MAP[0]})")


def test_v7_triangulation_azimuth_bonus():
    from src.policies import _triangulation_bonus
    b_far_left = _triangulation_bonus(4, {0})
    b_far_right = _triangulation_bonus(5, {0})
    b_top = _triangulation_bonus(3, {0})
    assert b_far_left > b_top and b_far_right > b_top, (
        f"Expected wide-baseline side views ({b_far_left:.3f}, {b_far_right:.3f}) > top ({b_top:.3f})"
    )
    print(f"[PASS] test_v7_triangulation_azimuth_bonus (cam4={b_far_left:.3f}, cam5={b_far_right:.3f}, cam3={b_top:.3f})")


def test_v7_real_ycbv_has_belief_current_guard():
    real_path = os.path.join(ROOT, "src", "real_ycbv_experiment.py")
    txt = open(real_path, encoding="utf-8").read()
    assert "belief_current" in txt and "not belief_current" in txt
    assert "delta=0.03" in txt
    assert "v7_real_ycbv_results.json" in txt
    print("[PASS] test_v7_real_ycbv_has_belief_current_guard")
'''

    src = _replace_exact(
        src,
        'if __name__ == "__main__":\n    test_conformal_finite_sample_guarantee()\n    test_composite_abort_rule()\n    test_physics_3d_voxel_and_adaptive_grasp()\n    test_models_and_controlled_ablations()\n    test_energy_meter()\n    test_gripper_turns_only_for_wide_objects()\n    print("\\nALL CORE UNIT TESTS PASSED!")',
        extra_tests + '\n\nif __name__ == "__main__":\n    test_conformal_finite_sample_guarantee()\n    test_composite_abort_rule()\n    test_physics_3d_voxel_and_adaptive_grasp()\n    test_models_and_controlled_ablations()\n    test_energy_meter()\n    test_gripper_turns_only_for_wide_objects()\n    test_v7_continuous_ray_offset_steep_vs_side()\n    test_v7_short_object_grasp_z_and_bowl_rim_grasp()\n    test_v7_orthogonal_retry_includes_far_views()\n    test_v7_triangulation_azimuth_bonus()\n    test_v7_real_ycbv_has_belief_current_guard()\n    print("\\nALL 11 V7 CORE + REGRESSION UNIT TESTS PASSED!")',
        "tests/test_core.py add 5 v7 regression tests",
    )
    return src


def build() -> None:
    nb = json.loads(V6_NB_PATH.read_text(encoding="utf-8"))
    c3 = "".join(nb["cells"][3]["source"])
    tree = ast.parse(c3)
    pkg = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PACKAGE_FILES":
                    pkg = ast.literal_eval(node.value)
    assert pkg is not None, "PACKAGE_FILES dict not found in Cell 3!"

    # Apply all v7 upgrades strictly
    pkg["src/config.py"] = patch_config(pkg["src/config.py"])
    pkg["src/physics_3d.py"] = patch_physics_3d(pkg["src/physics_3d.py"])
    pkg["src/env_maniskill.py"] = patch_env_maniskill(pkg["src/env_maniskill.py"])
    pkg["src/policies.py"] = patch_policies(pkg["src/policies.py"])
    pkg["src/real_ycbv_experiment.py"] = patch_real_ycbv(pkg["src/real_ycbv_experiment.py"])
    pkg["tests/test_core.py"] = patch_tests(pkg["tests/test_core.py"])

    # Unpack upgraded 16 modules into v7/
    for rel, content in pkg.items():
        dst = V7_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    # Rebuild Cell 3 with upgraded PACKAGE_FILES + v7 names
    split_marker = "\n}\n\nfor rel_path, content in PACKAGE_FILES.items():"
    pkg_start = c3.index("PACKAGE_FILES = {")
    tail_start = c3.index(split_marker)
    header = (
        c3[:pkg_start]
        .replace("v6_results_", "v7_results_")
        .replace("Hidden_CUP_v6_PICLAW", "Hidden_CUP_v7_PICLAW")
        .replace("checkpoints_v6_", "checkpoints_v7_")
    )
    tail = c3[tail_start + len("\n}\n"):]
    dict_lines = ["PACKAGE_FILES = {"]
    for k, v in pkg.items():
        dict_lines.append(f"  {json.dumps(k)}: {json.dumps(v)},")
    dict_lines.append("}")
    new_c3 = header + "\n".join(dict_lines) + "\n" + tail
    nb["cells"][3]["source"] = new_c3.splitlines(keepends=True)

    # Update Cell 0 changelog to v7
    c0_text = "".join(nb["cells"][0]["source"])
    v7_banner = (
        "# Hidden CUP: PI-CLAW benchmark (v7.1 — data-driven fixes over v6/v7)\n\n"
        "> **What changed from v7 → v7.1** (fixing `065-a/b_cups` overhead & `005_tomato_soup_can` side regressions):\n"
        "> - Tapered viewing-ray XY offset: `0.0 mm` overhead (`cam_3`), `~10.0 mm` steep (`cam_6`/`cam_7`), `22.0 mm` side (`cam_0/1/2/4/5`).\n"
        "> - Unshifted surface Z preserved in `target_pts_history` (prevents double-shrinking `0.55 * z_max` below `30 mm` on 61–64 mm cups); `-16 mm` interior Z kept for voxel `TARGET` occupancy when `u[2] < -0.7`.\n"
        "> - `compute_rim_grasp_if_too_wide(max_open_m=0.078)` clears 68 mm cans cleanly while catching 85.5 mm tuna cans & 161.5 mm bowls.\n\n"
        "> **What changed from v6 → v7** (motivated by live EvoLab v6 diagnostics):\n"
        "> 1. **Continuous 3D viewing-ray centroid offset** (`src/physics_3d.py`) — replaces binary `is_overhead` shift that pushed steep `cam_6`/`cam_7` views `2.2 cm` off-center.\n"
        "> 2. **Unblocked wide-baseline side views** (`src/config.py`) — `ORTHOGONAL_RETRY_MAP[0]` now includes `cam_4` & `cam_5`.\n"
        "> 3. **Triangulation azimuth bonus + visibility-conditioned cost gate** (`src/policies.py`, `src/real_ycbv_experiment.py`) — rewards wide-baseline views for 3D grasp accuracy and relaxes movement cost while `best_vis < v_min_grasp`.\n"
        "> 4. **Arm settle budget + short-object clamp + bowl rim grasp** (`src/env_maniskill.py`, `src/physics_3d.py`) — `max_approach_steps = 45/72`, XY tol `0.010 m`, `grasp_z >= 0.018 m` for short cans, and radial rim-grasp fallback for wide hollow bowls (`> 7.6 cm`).\n"
        "> 5. **Single-update memory guard + robust real-world conformal margin** (`src/real_ycbv_experiment.py`) — adds `belief_current` flag and tightens cross-scene calibration to `delta = 0.03`.\n"
        "> 6. **Non-Colab zip copy guard** (Cell 22) — prevents `shutil.SameFileError` outside Google Drive.\n"
        "> 7. **5 new regression tests** (`tests/test_core.py`, **11/11 unit tests** verified locally).\n\n"
        "---\n\n"
    )
    nb["cells"][0]["source"] = (v7_banner + c0_text).splitlines(keepends=True)

    # Update remaining notebook cells for v7 paths & Cell 22 SameFileError guard
    for i in range(4, len(nb["cells"])):
        if nb["cells"][i]["cell_type"] != "code":
            continue
        s = "".join(nb["cells"][i]["source"])
        s = s.replace("paper_figures_v6", "paper_figures_v7")
        s = s.replace("v6_real_ycbv_results.json", "v7_real_ycbv_results.json")
        s = s.replace("hidden_cup_v6_results_", "hidden_cup_v7_results_")
        old_cp = 'shutil.copy2(OUT_ZIP, os.path.dirname(CKPT_DIR) or ".")'
        if old_cp in s:
            s = s.replace(
                old_cp,
                '_dst_dir = os.path.dirname(CKPT_DIR) or "."\n'
                'if os.path.abspath(OUT_ZIP) != os.path.abspath(os.path.join(_dst_dir, OUT_ZIP)):\n'
                '    shutil.copy2(OUT_ZIP, _dst_dir)',
                1,
            )
        nb["cells"][i]["source"] = s.splitlines(keepends=True)

    V7_NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Built v7 notebook: {V7_NB_PATH} ({V7_NB_PATH.stat().st_size:,} bytes)")
    print(f"Unpacked {len(pkg)} upgraded v7 modules into: {V7_DIR}/")


if __name__ == "__main__":
    build()
