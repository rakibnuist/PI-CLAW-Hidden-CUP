"""Local unit tests for Hidden CUP v5 (PI-CLAW) core math, 3D physics, conformal safety, and models.
Runs cleanly without ManiSkill 3 / CUDA installed!"""

from __future__ import annotations

import os
import sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import CAMERA_SPECS, ExperimentConfig
from src.conformal_safety import calibrate_conformal_safe_abort, composite_abort_score, conformal_should_abort
from src.energy_meter import RealEmbodiedEnergyMeter
from src.models import CupBoxSegNet, PICLAWWorldModel, SimpleMLPVisibilityPredictor
from src.physics_3d import (
    PersistentWorkspaceVoxelMap,
    backproject_mask_to_world,
    compute_scale_normalized_visibility,
)


def test_conformal_finite_sample_guarantee():
    rng = np.random.default_rng(123)
    # 60 calibration scores in [0.02, 0.28]
    cal_scores = rng.uniform(0.02, 0.28, size=60)
    cal = calibrate_conformal_safe_abort(cal_scores, delta=0.05)
    assert cal.n_cal == 60
    assert cal.theoretical_max_false_grasp_bound <= 0.05
    assert 0.20 < cal.lambda_hat <= 0.30
    # Must NOT abort at moves == 0 (mandatory verification move)
    assert conformal_should_abort(0.01, 0.0, cal, moves_taken=0) is False
    # Must abort at moves >= 1 when p_exist <= lambda_hat and target not clearly seen
    assert conformal_should_abort(cal.lambda_hat - 0.01, 0.02, cal, moves_taken=1) is True
    # Must NOT abort when p_exist > lambda_hat
    assert conformal_should_abort(cal.lambda_hat + 0.05, 0.02, cal, moves_taken=1) is False
    # Must NOT abort if target is clearly visible
    assert conformal_should_abort(0.01, 0.35, cal, moves_taken=1) is False
    print("[PASS] test_conformal_finite_sample_guarantee")


def test_composite_abort_rule():
    """Scores the rule cannot act on count as unsafe, and block a threshold when they are too common."""
    assert composite_abort_score(0.01, 0.02, moves_taken=0) == float("inf")
    assert composite_abort_score(0.01, 0.35, moves_taken=1) == float("inf")
    assert composite_abort_score(0.01, 0.02, moves_taken=1) == 0.01
    ok = calibrate_conformal_safe_abort([0.01] * 58 + [float("inf")] * 2, delta=0.05)
    assert ok.feasible and ok.theoretical_max_false_grasp_bound <= 0.05
    bad = calibrate_conformal_safe_abort([0.01] * 50 + [float("inf")] * 10, delta=0.05)
    assert not bad.feasible and bad.theoretical_max_false_grasp_bound == 1.0
    # Monte Carlo check of the bound for the complete rule
    rng, unsafe = np.random.default_rng(0), []
    for _ in range(3000):
        s = np.where(rng.random(61) < 0.02, np.inf, rng.random(61))
        c = calibrate_conformal_safe_abort(s[:60], delta=0.05)
        unsafe.append(bool(s[60] > c.lambda_hat))
    assert np.mean(unsafe) <= 0.05 + 0.012
    print(f"[PASS] test_composite_abort_rule (Monte Carlo unsafe rate {np.mean(unsafe):.3f})")


def test_physics_3d_voxel_and_adaptive_grasp():
    cfg = ExperimentConfig()
    vmap = PersistentWorkspaceVoxelMap(cfg)

    # Synthetic pinhole camera looking along -z from [0, 0, 0.54]
    K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 3] = np.array([0.0, 0.0, 0.54], dtype=np.float32)

    depth = np.full((128, 128), 0.54, dtype=np.float32)
    obj_mask = np.zeros((128, 128), dtype=np.float32)
    box_mask = np.zeros((128, 128), dtype=np.float32)
    # Tall object (top at z = 0.19 m -> depth = 0.35 m)
    obj_mask[58:70, 58:70] = 1.0
    depth[58:70, 58:70] = 0.35
    # Occluder box off to the right
    box_mask[50:80, 85:105] = 1.0
    depth[50:80, 85:105] = 0.40

    vis = compute_scale_normalized_visibility(obj_mask, depth, K, ref_area_m2=cfg.ref_projected_area_m2)
    assert 0.1 < vis <= 1.0, f"Unexpected vis={vis}"

    vmap.integrate_observation(3, depth, obj_mask, box_mask, K, c2w, vis)
    prior = vmap.compute_physics_ray_prior()
    assert prior.shape == (2 * len(CAMERA_SPECS),)
    assert np.all(np.isfinite(prior))
    assert np.all((prior >= 0.0) & (prior <= 1.0))

    grasp = vmap.synthesize_adaptive_3d_grasp()
    assert grasp is not None
    # Tall 19 cm object must get adaptive grasp z well above v4.1's broken 0.058 cap!
    assert grasp["z"] > 0.09, f"Expected adaptive tall grasp_z > 0.09, got {grasp['z']}"
    print(f"[PASS] test_physics_3d_voxel_and_adaptive_grasp (vis={vis:.3f}, adaptive_z={grasp['z']:.3f}m)")


def test_models_and_controlled_ablations():
    cfg = ExperimentConfig()
    B = 4
    rgbd = torch.randn(B, 4, 128, 128)
    x6 = torch.randn(B, 6, 128, 128)
    pose = torch.randint(0, len(CAMERA_SPECS), (B,))
    phys = torch.rand(B, cfg.phys_prior_dim)

    seg = CupBoxSegNet()
    out_seg = seg(rgbd)
    assert out_seg.shape == (B, 2, 128, 128)

    for name, kw in [
        ("Full", dict(use_phys_prior=True, use_gru=True, ensemble_size=5)),
        ("NoPhys3D", dict(use_phys_prior=False, use_gru=True, ensemble_size=5)),
        ("NoGRU", dict(use_phys_prior=True, use_gru=False, ensemble_size=5)),
        ("M1", dict(use_phys_prior=True, use_gru=True, ensemble_size=1)),
    ]:
        mdl = PICLAWWorldModel(n_poses=len(CAMERA_SPECS), phys_prior_dim=cfg.phys_prior_dim, **kw)
        h0 = mdl.step_belief(x6, pose, phys, None)
        h1 = mdl.step_belief(x6, pose, phys, h0)
        mv, sv, pe = mdl.predict_all_poses_and_existence(h1, phys)
        assert mv.shape == (B, len(CAMERA_SPECS))
        assert sv.shape == (B, len(CAMERA_SPECS))
        assert pe.shape == (B,)
        if kw["ensemble_size"] == 1:
            assert torch.allclose(sv, torch.zeros_like(sv))
        print(f"[PASS] PICLAWWorldModel({name}) params={sum(p.numel() for p in mdl.parameters()):,}")

    mlp = SimpleMLPVisibilityPredictor(n_poses=len(CAMERA_SPECS))
    mv_m, pe_m = mlp(x6, pose)
    assert mv_m.shape == (B, len(CAMERA_SPECS)) and pe_m.shape == (B,)
    print("[PASS] SimpleMLPVisibilityPredictor")


def test_energy_meter():
    meter = RealEmbodiedEnergyMeter()
    tau = np.array([10.0, 20.0, 8.0, 12.0, 3.0, 2.0, 1.0], dtype=np.float32)
    qvel = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.1, 0.1], dtype=np.float32)
    e = meter.integrate_arm_step(tau, qvel, 0.05)
    assert e > 0.0
    out, dt, e_gpu = meter.measure_gpu_call(lambda: sum(range(1000)))
    assert out == sum(range(1000)) and dt >= 0.0 and e_gpu >= 0.0
    print(f"[PASS] test_energy_meter (arm_step={e:.3f}J, gpu_call={e_gpu:.4f}J)")


def test_gripper_turns_only_for_wide_objects():
    from src.physics_3d import narrow_closing_angle

    rng = np.random.default_rng(0)
    box = rng.uniform(-0.5, 0.5, (800, 2)) * np.array([0.038, 0.089])  # sugar box: narrow along x
    assert abs(narrow_closing_angle(box)) < 0.3 or abs(narrow_closing_angle(box) - np.pi) < 0.3
    cup = rng.uniform(-0.5, 0.5, (800, 2)) * 0.050
    assert narrow_closing_angle(cup) == 0.5 * np.pi
    print("[PASS] test_gripper_turns_only_for_wide_objects")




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
    assert "v8_real_ycbv_results.json" in txt
    print("[PASS] test_v7_real_ycbv_has_belief_current_guard")



def test_v8_overhead_xy_priority_and_rim_depth():
    from src.physics_3d import compute_rim_grasp_if_too_wide
    cfg = ExperimentConfig()
    assert abs(cfg.w_triang - 0.12) < 1e-9, f"Expected w_triang=0.12, got {cfg.w_triang}"

    # (a) Overhead XY priority: occluded side sliver (+3 cm) must not drag clean overhead (0, 0)
    rng = np.random.default_rng(21)
    v = PersistentWorkspaceVoxelMap(cfg)
    sliver = np.column_stack([
        rng.uniform(0.025, 0.035, 40),
        rng.uniform(0.025, 0.035, 40),
        rng.uniform(0.015, 0.055, 40),
    ]).astype(np.float32)
    overhead = np.column_stack([
        rng.uniform(-0.025, 0.025, 160),
        rng.uniform(-0.025, 0.025, 160),
        rng.uniform(0.055, 0.062, 160),
    ]).astype(np.float32)
    v.target_pts_history.append((sliver, 0.15, 0.40))
    v.target_pts_history.append((overhead, 0.75, 0.96))
    g = v.synthesize_adaptive_3d_grasp()
    err_m = float(np.hypot(g["x"], g["y"]))
    assert g is not None and err_m < 0.002, f"Expected XY within 2 mm of (0,0), got ({g['x']:.4f}, {g['y']:.4f}) err={err_m*1000:.2f} mm"

    # (b) Rim-grasp depth on unshifted surface Z
    theta = rng.uniform(0, 2 * np.pi, 300)
    bowl_xy = np.column_stack([0.080 * np.cos(theta), 0.080 * np.sin(theta)]).astype(np.float32)
    g_bowl = compute_rim_grasp_if_too_wide(bowl_xy, 0.055)
    assert g_bowl is not None and abs(g_bowl["z"] - 0.025) < 1e-4, f"Expected bowl rim z~0.025m, got {g_bowl}"

    tuna_xy = np.column_stack([0.04275 * np.cos(theta), 0.04275 * np.sin(theta)]).astype(np.float32)
    g_tuna = compute_rim_grasp_if_too_wide(tuna_xy, 0.0335)
    assert g_tuna is not None and abs(g_tuna["z"] - 0.018) < 1e-4, f"Expected tuna rim z=0.018m clamped, got {g_tuna}"
    print(f"[PASS] test_v8_overhead_xy_priority_and_rim_depth (oh_err={err_m*1000:.2f}mm, bowl_z={g_bowl['z']:.3f}m, tuna_z={g_tuna['z']:.3f}m, w_triang={cfg.w_triang})")

if __name__ == "__main__":
    test_conformal_finite_sample_guarantee()
    test_composite_abort_rule()
    test_physics_3d_voxel_and_adaptive_grasp()
    test_models_and_controlled_ablations()
    test_energy_meter()
    test_gripper_turns_only_for_wide_objects()
    test_v7_continuous_ray_offset_steep_vs_side()
    test_v7_short_object_grasp_z_and_bowl_rim_grasp()
    test_v7_orthogonal_retry_includes_far_views()
    test_v7_triangulation_azimuth_bonus()
    test_v7_real_ycbv_has_belief_current_guard()
    test_v8_overhead_xy_priority_and_rim_depth()
    print("\nALL 12 V8 CORE + REGRESSION UNIT TESTS PASSED!")
