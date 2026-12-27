"""Measure the effect of the arm corrections (`fit_gripper`, `start_at_view0`) on lift success.

Each scene is shown to the robot from the front and from one overhead view, with ground-truth masks,
so that only the arm motion differs between the four conditions.

    python -m src.grasp_fix_check --out results/grasp_fix.csv [--n 30] [--shard 0 --n-shards 3]
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

from .config import ExperimentConfig
from .controlled_experiments import STRATA, make_env
from .energy_meter import RealEmbodiedEnergyMeter
from .env_maniskill import execute_pure_physical_grasp, extract_gt_masks, extract_raw_rgbd_and_params
from .physics_3d import PersistentWorkspaceVoxelMap, compute_scale_normalized_visibility

CONDITIONS = {"v5": (False, False), "gripper": (True, False), "start": (False, True), "both": (True, True)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="grasp_fix.csv")
    ap.add_argument("--n", type=int, default=30, help="scenes per object")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = ExperimentConfig()
    env = make_env("gpu" if torch.cuda.is_available() else "cpu")
    meter = RealEmbodiedEnergyMeter(cfg.p_idle_w, cfg.drive_eff, cfg.winding_r_coeff)
    env.reset(seed=0)
    names = list(env.unwrapped.object_names)
    jobs = [(i, k) for k in range(args.n) for i in range(len(names))][args.shard::args.n_shards]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    with open(f"{stem}_{args.shard}of{args.n_shards}{ext}", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object", "scene_seed", "stratum", "condition", "success", "collision", "time_s", "energy_j"])
        for obj, k in jobs:
            seed, stratum, overhead = 2_500_000 + obj * 1000 + k, STRATA[k % 3], (3, 6, 7)[(k // 3) % 3]
            for name, (cfg.fit_gripper, cfg.start_at_view0) in CONDITIONS.items():
                rng = np.random.default_rng(seed)
                obs, _ = env.reset(seed=seed, options={"stratum": stratum, "obj_idx": obj, "start_at_view0": cfg.start_at_view0})
                voxels = PersistentWorkspaceVoxelMap(cfg)
                for view in (0, overhead):
                    _, depth, K, c2w = extract_raw_rgbd_and_params(obs, view, cfg, rng)
                    target, boxes = extract_gt_masks(env, obs, view)
                    vis = compute_scale_normalized_visibility(target, depth, K, ref_area_m2=cfg.ref_projected_area_m2)
                    voxels.integrate_observation(view, depth, target, boxes, K, c2w, vis)
                grasp = voxels.synthesize_adaptive_3d_grasp()
                success, collision, seconds, joules = execute_pure_physical_grasp(env, grasp, cfg, meter, rng)
                writer.writerow([names[obj], seed, stratum, name, int(success), int(collision), round(seconds, 3), round(joules, 2)])
            f.flush()
    env.close()


if __name__ == "__main__":
    main()
