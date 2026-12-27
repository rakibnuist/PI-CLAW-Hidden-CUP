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
from src.conformal_safety import calibrate_conformal_safe_abort, conformal_should_abort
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


if __name__ == "__main__":
    test_conformal_finite_sample_guarantee()
    test_physics_3d_voxel_and_adaptive_grasp()
    test_models_and_controlled_ablations()
    test_energy_meter()
    print("\nALL V5 CORE UNIT TESTS PASSED!")
