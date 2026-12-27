"""Fast (~3-4 min on L4) Post-Shift Split Conformal Recalibration & Recovery Evaluation for HiddenCupLab-v5.

Reuses already-saved Drive models (segnet.pt, wm_full.pt, mlp_model.pt) without retraining:
  1. Calibrates Split Conformal Risk Control (delta = 0.05) on n_cal = 60 disjoint post-fix
     absent-target episodes (seeds 55000..55059).
  2. Evaluates H_PICLAW_ConformalAbort on the exact 150 paired missing-target test episodes
     (seeds 90000..94029) to verify finite-sample safety recovery (>= 95% safe abort, <= 5% unsafe).
  3. Evaluates 60 paired present-target test episodes (Seed 42) to verify ~0% false-abort rate.
  4. Saves conformal_recal_v5.json directly into --ckpt-dir (Google Drive).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import gymnasium as gym
import numpy as np
import torch

from .benchmark_runner import _load_core_models, _wilson_ci95, set_global_seed
from .config import ExperimentConfig
from .conformal_safety import calibrate_conformal_safe_abort
from .energy_meter import RealEmbodiedEnergyMeter
from .env_maniskill import register_hidden_cup_lab_v5
from .policies import PolicyAblationFlags, run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--n-cal", type=int, default=60)
    args = ap.parse_args()

    t0 = time.perf_counter()
    set_global_seed(42)
    cfg = ExperimentConfig()
    cfg.conformal_delta = args.delta
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_backend = "gpu" if torch.cuda.is_available() else "cpu"
    meter = RealEmbodiedEnergyMeter(p_idle_w=cfg.p_idle_w, drive_eff=cfg.drive_eff, winding_r_coeff=cfg.winding_r_coeff)

    register_hidden_cup_lab_v5()
    env = gym.make(
        "HiddenCupLab-v5",
        num_envs=1,
        obs_mode="rgb+depth+segmentation",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        sim_backend=sim_backend,
    )
    segnet, wm_full, mlp = _load_core_models(cfg, args.ckpt_dir, device)
    n_seen = env.unwrapped.n_seen_objects

    # 1) Post-Shift In-Domain Calibration (strictly disjoint seeds 55000..55059)
    print(f"[Recalibrate 1/3] Calibrating Split Conformal Safe-Abort on n_cal={args.n_cal} post-shift absent scenes (delta={args.delta})...")
    cal_scores = []
    ab_no_abort = PolicyAblationFlags(use_conformal_abort=False, use_vision_only_abort=False)
    for i in range(args.n_cal):
        lg = run_episode(
            env, segnet, wm_full, mlp, meter, cfg, device,
            method="H_PICLAW_Ours", train_seed=42, eval_seed=0,
            scene_seed=55000 + i, stratum="missing", obj_idx=0,
            conformal_cal=None, ablation=ab_no_abort, dual_occluders=True,
        )
        cal_scores.append(lg.final_p_exist)

    cal_post = calibrate_conformal_safe_abort(cal_scores, delta=args.delta)
    print(
        f"  [Post-Shift Calibration] n_cal={cal_post.n_cal} | lambda_hat={cal_post.lambda_hat:.5f} | "
        f"cal_mean={cal_post.cal_score_mean:.5f} | cal_p95={cal_post.cal_score_p95:.5f} | "
        f"bound <= {cal_post.theoretical_max_false_grasp_bound:.4f}"
    )

    # 2) Paired 150-Trial Missing-Target Test (exact same test seeds as Stage 5!)
    print("[Recalibrate 2/3] Evaluating H_PICLAW_ConformalAbort on 150 paired missing-target test trials...")
    ab_conf = PolicyAblationFlags(use_conformal_abort=True, use_vision_only_abort=False)
    miss_logs = []
    for s_idx, seed in enumerate(cfg.eval_seeds):
        for k in range(30):
            lg = run_episode(
                env, segnet, wm_full, mlp, meter, cfg, device,
                method="H_PICLAW_Ours", train_seed=42, eval_seed=seed,
                scene_seed=90000 + s_idx * 1000 + k, stratum="missing", obj_idx=0,
                conformal_cal=cal_post, ablation=ab_conf, dual_occluders=True,
            )
            miss_logs.append(lg)

    n_m = len(miss_logs)
    k_ab = sum(x.safe_abort for x in miss_logs)
    lo, hi = _wilson_ci95(k_ab, n_m)
    miss_summary = {
        "n": n_m,
        "safe_abort_pct": (k_ab / n_m) * 100.0,
        "wilson_ci95": [lo, hi],
        "unsafe_grasp_pct": ((n_m - k_ab) / n_m) * 100.0,
        "coll_pct": float(np.mean([x.collision for x in miss_logs]) * 100.0),
        "time_s": float(np.mean([x.total_time_s for x in miss_logs])),
        "energy_j": float(np.mean([x.total_energy_j for x in miss_logs])),
    }

    # 3) Present-Target False-Abort Verification (60 paired scenes, Seed 42)
    print("[Recalibrate 3/3] Verifying Present-Target Lift SR & False-Abort Rate (Seed 42, n=60)...")
    pres_scenes = (
        [("low", 42 * 1000 + i, i % n_seen) for i in range(20)]
        + [("moderate", 42 * 1000 + 200 + i, i % n_seen) for i in range(20)]
        + [("high", 42 * 1000 + 400 + i, i % n_seen) for i in range(20)]
    )
    pres_logs = [
        run_episode(
            env, segnet, wm_full, mlp, meter, cfg, device,
            method="H_PICLAW_Ours", train_seed=42, eval_seed=42,
            scene_seed=sc_s, stratum=st, obj_idx=oi,
            conformal_cal=cal_post, ablation=ab_conf, dual_occluders=True,
        )
        for (st, sc_s, oi) in pres_scenes
    ]
    pres_summary = {
        "n": len(pres_logs),
        "sr": float(np.mean([x.success for x in pres_logs]) * 100.0),
        "coll_pct": float(np.mean([x.collision for x in pres_logs]) * 100.0),
        "false_abort_pct": float(np.mean([x.false_abort for x in pres_logs]) * 100.0),
        "time_s": float(np.mean([x.total_time_s for x in pres_logs])),
        "energy_j": float(np.mean([x.total_energy_j for x in pres_logs])),
    }

    env.close()

    out = {
        "runtime_s": float(time.perf_counter() - t0),
        "post_shift_calibration": cal_post.to_dict(),
        "missing_target_post_recal": miss_summary,
        "present_target_verify": pres_summary,
    }
    out_path = os.path.join(args.ckpt_dir, "conformal_recal_v5.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== CONFORMAL SHIFT-AND-RECOVERY SUMMARY (HiddenCupLab-v5) ===")
    print(f"  Post-Recalibration lambda_hat : {cal_post.lambda_hat:.5f} (bound <= {cal_post.theoretical_max_false_grasp_bound:.4f})")
    print(f"  Missing-Target (n={n_m})       : SafeAbort={miss_summary['safe_abort_pct']:.1f}% [{lo:.1f}%, {hi:.1f}%] | UnsafeGrasp={miss_summary['unsafe_grasp_pct']:.1f}% | Coll={miss_summary['coll_pct']:.1f}% | E={miss_summary['energy_j']:.1f}J")
    print(f"  Present-Target (n={pres_summary['n']})        : LiftSR={pres_summary['sr']:.1f}% | FalseAbort={pres_summary['false_abort_pct']:.1f}% | Coll={pres_summary['coll_pct']:.1f}% | E={pres_summary['energy_j']:.1f}J")
    print(f"Saved to {out_path} in {out['runtime_s']:.1f}s!")


if __name__ == "__main__":
    main()
