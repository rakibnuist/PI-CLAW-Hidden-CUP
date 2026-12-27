#!/usr/bin/env python3
"""
Export complete PhD Capstone reproducibility supplement for Hidden CUP v5 (PI-CLAW):
- Raw paired per-episode CSVs (2,700 ManiSkill 3 episodes across 5 seeds x 9 methods)
- Seed-level summary & paired statistical comparisons CSV
- Offline world-model ablations, 10 online policy ablations, depth-noise & Pareto CSV
- Strictly unseen 5-object OOD & Conformal Shift-and-Recovery CSV
- Real BOP YCB-Video (Asus Xtion Pro Live, live RTX 3050 NVML) CSV
- Benchmark scenarios & stress conditions CSV
- Frozen seeds_and_config.json
"""
import csv
import json
import os
import pathlib
from collections import defaultdict
import numpy as np
from scipy import stats

ROOT = pathlib.Path("/home/rakib/Desktop/Research/Hidden_CUP_Problem")
SCRATCH = pathlib.Path("/home/rakib/.gemini/antigravity/brain/9cbc2128-72b6-4e63-b94d-49188de98657/scratch")
OUT_SUPP = ROOT / "supplement"
OUT_CSV = OUT_SUPP / "raw_csv"
OUT_CSV.mkdir(parents=True, exist_ok=True)


def write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[CSV] Wrote {len(rows):5d} rows -> {path.relative_to(ROOT)}")


def main():
    v5 = json.loads((ROOT / "results/v5_results_full.json").read_text())["summary"]
    recal = json.loads((ROOT / "results/conformal_recal_v5.json").read_text())
    real_ycb = json.loads((ROOT / "results/v5_real_ycbv_results.json").read_text())

    # 1. benchmark_scenarios.csv
    scenarios = [
        {
            "scenario_id": "S1_ManiSkill_DualOccluder_Seen",
            "domain": "ManiSkill 3 / SAPIEN 7-DoF Franka Panda",
            "stress_type": "Primary Paired Benchmark",
            "occluders": "2 foreground boxes (box_1 + box_2)",
            "objects": "5 seen objects (ceramic_cup, 065-a_cups, 065-b_cups, 005_tomato_soup_can, 010_potted_meat_can)",
            "eval_seeds": "42,107,256,512,999 (5 independent seeds)",
            "episodes_per_method": 300,
            "methods_compared": 9,
            "depth_noise_mm": 3.0,
            "energy_metering": "Live NVML GPU + SAPIEN rigid-body joint forces & copper I^2R",
            "notes": "Identical paired scene configurations across all 9 methods; 3 occlusion strata (low/moderate/high).",
        },
        {
            "scenario_id": "S2_ManiSkill_Unseen_YCB_OOD",
            "domain": "ManiSkill 3 / SAPIEN 7-DoF Franka Panda",
            "stress_type": "Zero-Shot Object Geometry OOD Stress",
            "occluders": "2 foreground boxes",
            "objects": "5 strictly unseen YCB objects (006_mustard_bottle, 004_sugar_box, 024_bowl, 025_mug, 007_tuna_fish_can)",
            "eval_seeds": "777 (15 scenes x 5 objects = 75 episodes/method)",
            "episodes_per_method": 75,
            "methods_compared": 6,
            "depth_noise_mm": 3.0,
            "energy_metering": "Live NVML GPU + SAPIEN rigid-body joint forces",
            "notes": "Tests transfer to unseen shapes; exposes physical Panda 80 mm gripper jaw-width limit on wide 004_sugar_box.",
        },
        {
            "scenario_id": "S3_ManiSkill_DepthNoise_Stress",
            "domain": "ManiSkill 3 / SAPIEN 7-DoF Franka Panda",
            "stress_type": "Sensor Degradation Stress (0-10 mm Gaussian depth noise)",
            "occluders": "2 foreground boxes",
            "objects": "5 seen objects",
            "eval_seeds": "42 (30 scenes x 4 noise levels)",
            "episodes_per_method": 30,
            "methods_compared": 1,
            "depth_noise_mm": "0.0, 3.0, 6.0, 10.0",
            "energy_metering": "Live NVML GPU + SAPIEN rigid-body joint forces",
            "notes": "Tests robustness of 3D ray-cast prior + GRU ensemble + adaptive grasp under severe depth sensor corruption.",
        },
        {
            "scenario_id": "S4_ManiSkill_MissingTarget_Shift_and_Recal",
            "domain": "ManiSkill 3 / SAPIEN 7-DoF Franka Panda",
            "stress_type": "Absent-Target Safety & Distribution-Shift Recovery Stress",
            "occluders": "2 foreground boxes (post-fix box_2 clearance geometry)",
            "objects": "Target absent (E=0) + 60-trial present-target (E=1) false-abort check",
            "eval_seeds": "5 seeds x 30 absent scenes = 150 missing trials (+60 calibration, +60 present verify)",
            "episodes_per_method": 150,
            "methods_compared": 6,
            "depth_noise_mm": 3.0,
            "energy_metering": "Live NVML GPU + SAPIEN rigid-body joint forces",
            "notes": "Compares stale pre-shift conformal threshold (lambda_hat=0.0004) vs 60-trial post-shift recalibration (lambda_hat=0.0131, zero weight retraining).",
        },
        {
            "scenario_id": "S5_Real_BOP_YCBVideo_Xtion",
            "domain": "Real Physical RGB-D Dataset (BOP YCB-Video, Asus Xtion Pro Live)",
            "stress_type": "Real-Optics Clutter, Missing-Depth Dropouts (8.4%-31.0%) & Real Hardware NVML",
            "occluders": "3-6 real tabletop YCB distractors per scene",
            "objects": "12 real test scenes (000048-000059), 900 real 640x480 RGB-D frames",
            "eval_seeds": "Strict 3-fold scene-disjoint CV (110 present + 144 absent trials)",
            "episodes_per_method": 254,
            "methods_compared": 7,
            "depth_noise_mm": "Native Asus Xtion Pro Live structured-light noise + 17.4% mean missing depth",
            "energy_metering": "Live NVIDIA RTX 3050 hardware NVML mJ counter + analytical arm motion/grasp model",
            "notes": "Validates real-sensor perception, world-model accuracy, and Theorem 1 conformal safe-abort outside simulation.",
        },
    ]
    write_csv(OUT_CSV / "benchmark_scenarios.csv", list(scenarios[0].keys()), scenarios)

    # 2. maniskill_v5_episodes_raw.csv (all 2,700 paired episodes from 5 seed files)
    seed_files = sorted((SCRATCH / "v5_seeds").glob("eval_seed_*.json"))
    ep_rows = []
    by_seed_method = defaultdict(list)
    for sf in seed_files:
        sd = json.loads(sf.read_text())
        for row in sd["logs"]:
            ep_rows.append(row)
            by_seed_method[(int(row["eval_seed"]), row["method"])].append(row)

    ep_fields = [
        "eval_seed", "train_seed", "method", "stratum", "obj_name", "cup_present",
        "success", "total_time_s", "total_energy_j", "move_energy_j", "gpu_energy_j",
        "grasp_energy_j", "active_moves", "collision", "safe_abort", "false_abort",
        "final_p_exist", "final_best_vis"
    ]
    ep_rows.sort(key=lambda r: (int(r["eval_seed"]), r["method"], r["stratum"], r["obj_name"]))
    write_csv(OUT_CSV / "maniskill_v5_episodes_raw.csv", ep_fields, ep_rows)

    # 3. maniskill_v5_seed_summary.csv (per-seed means + paired differences vs H_PICLAW_Ours)
    seeds = sorted({int(r["eval_seed"]) for r in ep_rows})
    methods = list(v5["test"].keys())
    seed_rows = []
    # Compute per-seed metric tables first for paired diff
    seed_means = {}
    for seed in seeds:
        for m in methods:
            rs = by_seed_method[(seed, m)]
            n = len(rs)
            seed_means[(seed, m)] = {
                "n_episodes": n,
                "sr_pct": 100.0 * np.mean([r["success"] for r in rs]),
                "time_s": float(np.mean([r["total_time_s"] for r in rs])),
                "energy_j": float(np.mean([r["total_energy_j"] for r in rs])),
                "gpu_energy_j": float(np.mean([r["gpu_energy_j"] for r in rs])),
                "move_energy_j": float(np.mean([r["move_energy_j"] for r in rs])),
                "grasp_energy_j": float(np.mean([r["grasp_energy_j"] for r in rs])),
                "active_moves": float(np.mean([r["active_moves"] for r in rs])),
                "coll_pct": 100.0 * np.mean([r["collision"] for r in rs]),
                "false_abort_pct": 100.0 * np.mean([r["false_abort"] for r in rs]),
                "sr_low_pct": 100.0 * np.mean([r["success"] for r in rs if r["stratum"] == "low"]),
                "sr_mod_pct": 100.0 * np.mean([r["success"] for r in rs if r["stratum"] == "moderate"]),
                "sr_high_pct": 100.0 * np.mean([r["success"] for r in rs if r["stratum"] == "high"]),
            }

    for seed in seeds:
        pic = seed_means[(seed, "H_PICLAW_Ours")]
        for m in methods:
            sm = seed_means[(seed, m)]
            seed_rows.append({
                "row_type": "per_seed",
                "eval_seed": seed,
                "method": m,
                "n_episodes": sm["n_episodes"],
                "sr_pct": round(sm["sr_pct"], 4),
                "time_s": round(sm["time_s"], 4),
                "energy_j": round(sm["energy_j"], 4),
                "gpu_energy_j": round(sm["gpu_energy_j"], 4),
                "move_energy_j": round(sm["move_energy_j"], 4),
                "grasp_energy_j": round(sm["grasp_energy_j"], 4),
                "active_moves": round(sm["active_moves"], 4),
                "coll_pct": round(sm["coll_pct"], 4),
                "false_abort_pct": round(sm["false_abort_pct"], 4),
                "sr_low_pct": round(sm["sr_low_pct"], 4),
                "sr_mod_pct": round(sm["sr_mod_pct"], 4),
                "sr_high_pct": round(sm["sr_high_pct"], 4),
                "paired_sr_diff_piclaw_minus_method_pp": round(pic["sr_pct"] - sm["sr_pct"], 4),
                "paired_energy_diff_piclaw_minus_method_j": round(pic["energy_j"] - sm["energy_j"], 4),
                "paired_time_diff_piclaw_minus_method_s": round(pic["time_s"] - sm["time_s"], 4),
            })

    # Add 5-seed aggregate rows with paired t-test p-values vs H_PICLAW_Ours
    for m in methods:
        sr_arr = np.array([seed_means[(s, m)]["sr_pct"] for s in seeds])
        e_arr = np.array([seed_means[(s, m)]["energy_j"] for s in seeds])
        t_arr = np.array([seed_means[(s, m)]["time_s"] for s in seeds])
        pic_sr = np.array([seed_means[(s, "H_PICLAW_Ours")]["sr_pct"] for s in seeds])
        pic_e = np.array([seed_means[(s, "H_PICLAW_Ours")]["energy_j"] for s in seeds])
        pic_t = np.array([seed_means[(s, "H_PICLAW_Ours")]["time_s"] for s in seeds])
        if m == "H_PICLAW_Ours":
            p_sr = p_e = p_t = 1.0
        else:
            p_sr = float(stats.ttest_rel(pic_sr, sr_arr).pvalue)
            p_e = float(stats.ttest_rel(pic_e, e_arr).pvalue)
            p_t = float(stats.ttest_rel(pic_t, t_arr).pvalue)
        tinfo = v5["test"][m]
        seed_rows.append({
            "row_type": "aggregate_5seed_mean",
            "eval_seed": "ALL_5_SEEDS",
            "method": m,
            "n_episodes": tinfo["n_episodes"],
            "sr_pct": round(tinfo["sr"], 4),
            "time_s": round(tinfo["time_s"], 4),
            "energy_j": round(tinfo["energy_j"], 4),
            "gpu_energy_j": round(tinfo["gpu_energy_j"], 4),
            "move_energy_j": round(tinfo["move_energy_j"], 4),
            "grasp_energy_j": round(tinfo["grasp_energy_j"], 4),
            "active_moves": round(tinfo["moves"], 4),
            "coll_pct": round(tinfo["coll_pct"], 4),
            "false_abort_pct": round(tinfo["false_abort_pct"], 4),
            "sr_low_pct": round(tinfo["stratum_sr"]["low"], 4),
            "sr_mod_pct": round(tinfo["stratum_sr"]["moderate"], 4),
            "sr_high_pct": round(tinfo["stratum_sr"]["high"], 4),
            "paired_sr_diff_piclaw_minus_method_pp": round(float(np.mean(pic_sr - sr_arr)), 4),
            "paired_energy_diff_piclaw_minus_method_j": round(float(np.mean(pic_e - e_arr)), 4),
            "paired_time_diff_piclaw_minus_method_s": round(float(np.mean(pic_t - t_arr)), 4),
            "sr_ci95": round(tinfo["sr_ci95"], 4),
            "energy_ci95": round(tinfo["energy_ci95"], 4),
            "paired_t_pval_sr": f"{p_sr:.6g}",
            "paired_t_pval_energy": f"{p_e:.6g}",
            "paired_t_pval_time": f"{p_t:.6g}",
        })

    seed_fields = list(seed_rows[-1].keys())
    write_csv(OUT_CSV / "maniskill_v5_seed_summary.csv", seed_fields, seed_rows)

    # 4. maniskill_v5_ablations_and_noise.csv
    abl_rows = []
    n_wm = v5["world_model_ablation"].get("n_samples", 600)
    for name, metrics in v5["world_model_ablation"].items():
        if not isinstance(metrics, dict):
            continue
        abl_rows.append({
            "study": "offline_world_model_ablation",
            "variant": name,
            "n": n_wm,
            "mae": round(metrics["mae"], 5),
            "rmse": round(metrics["rmse"], 5),
            "r2": round(metrics["r2"], 5),
            "spearman_rho": round(metrics["spearman_rho"], 5),
            "ece": round(metrics["ece"], 5) if metrics.get("ece") is not None else "",
            "exist_brier": round(metrics["exist_brier"], 5) if metrics.get("exist_brier") is not None else "",
        })
    for name, metrics in v5["policy_ablations"].items():
        abl_rows.append({
            "study": "online_policy_ablation",
            "variant": name,
            "n": metrics["n"],
            "sr_pct": round(metrics["sr"], 4),
            "delta_sr_vs_full_pp": round(metrics["sr"] - v5["policy_ablations"]["Full_PICLAW"]["sr"], 4),
            "time_s": round(metrics["time_s"], 4),
            "energy_j": round(metrics["energy_j"], 4),
            "active_moves": round(metrics["moves"], 4),
            "coll_pct": round(metrics["coll_pct"], 4),
            "false_abort_pct": round(metrics["false_abort_pct"], 4),
        })
    for item in v5["noise_sweep"]:
        abl_rows.append({
            "study": "depth_noise_stress_sweep",
            "variant": f"sigma_d={item['sigma_mm']}mm",
            "n": item["n"],
            "sr_pct": round(item["sr"], 4),
            "energy_j": round(item["energy_j"], 4),
            "coll_pct": round(item["coll_pct"], 4),
        })
    for item in v5["pareto_sweep"]:
        abl_rows.append({
            "study": "pareto_cost_weight_sweep_3seeds",
            "variant": f"alpha_scale={item['alpha']}",
            "n": item["n_seeds"],
            "sr_pct": round(item["sr"], 4),
            "sr_ci95": round(item["sr_ci95"], 4),
            "time_s": round(item["time_s"], 4),
            "energy_j": round(item["energy_j"], 4),
            "energy_ci95": round(item["energy_ci95"], 4),
            "active_moves": round(item["moves"], 4),
        })
    abl_fields = [
        "study", "variant", "n", "mae", "rmse", "r2", "spearman_rho", "ece", "exist_brier",
        "sr_pct", "delta_sr_vs_full_pp", "sr_ci95", "time_s", "energy_j", "energy_ci95",
        "active_moves", "coll_pct", "false_abort_pct"
    ]
    write_csv(OUT_CSV / "maniskill_v5_ablations_and_noise.csv", abl_fields, abl_rows)

    # 5. maniskill_v5_unseen_and_conformal.csv
    uc_rows = []
    for m, d in v5["unseen_object_eval"].items():
        if not isinstance(d, dict):
            continue
        uc_rows.append({
            "study": "unseen_5objects_summary",
            "method_or_object": m,
            "n": d.get("n", 75),
            "sr_pct": round(d["sr"], 4) if "sr" in d else "",
            "time_s": round(d["time_s"], 4) if "time_s" in d else "",
            "energy_j": round(d["energy_j"], 4) if "energy_j" in d else "",
            "coll_pct": round(d["coll_pct"], 4) if "coll_pct" in d else "",
            "false_abort_pct": round(d["false_abort_pct"], 4) if "false_abort_pct" in d else "",
        })
    for obj, sr_val in v5["per_unseen_object_sr"].items():
        if isinstance(sr_val, dict):
            for m_sub, v_sub in sr_val.items():
                uc_rows.append({
                    "study": f"unseen_per_object_{m_sub}",
                    "method_or_object": obj,
                    "n": 15,
                    "sr_pct": round(float(v_sub), 4),
                })
        else:
            uc_rows.append({
                "study": "unseen_per_object_piclaw",
                "method_or_object": obj,
                "n": 15,
                "sr_pct": round(float(sr_val), 4),
            })
    for m, d in v5["missing_target_safety"].items():
        if not isinstance(d, dict):
            continue
        ci = d.get("abort_ci95_wilson", d.get("wilson_ci95", [None, None]))
        ab = d.get("abort_pct", d.get("safe_abort_pct", 0.0))
        uc_rows.append({
            "study": "missing_target_preshift_stale_lambda_0.0004",
            "method_or_object": m,
            "n": d.get("n", 150),
            "safe_abort_pct": round(ab, 4),
            "wilson_ci95_lo": round(ci[0], 4) if ci[0] is not None else "",
            "wilson_ci95_hi": round(ci[1], 4) if ci[1] is not None else "",
            "unsafe_grasp_pct": round(100.0 - ab, 4),
            "coll_pct": round(d["coll_pct"], 4) if "coll_pct" in d else "",
            "time_s": round(d["time_s"], 4) if "time_s" in d else "",
            "energy_j": round(d["energy_j"], 4) if "energy_j" in d else "",
            "lambda_hat": round(v5["conformal_calibration"]["lambda_hat"], 6) if "PICLAW" in m else "",
        })
    mr = recal["missing_target_post_recal"]
    uc_rows.append({
        "study": "missing_target_post_recalibration_lambda_0.0131",
        "method_or_object": "H_PICLAW_Ours_Recalibrated",
        "n": mr["n"],
        "safe_abort_pct": round(mr["safe_abort_pct"], 4),
        "wilson_ci95_lo": round(mr["wilson_ci95"][0], 4),
        "wilson_ci95_hi": round(mr["wilson_ci95"][1], 4),
        "unsafe_grasp_pct": round(mr["unsafe_grasp_pct"], 4),
        "coll_pct": round(mr["coll_pct"], 4),
        "time_s": round(mr["time_s"], 4),
        "energy_j": round(mr["energy_j"], 4),
        "lambda_hat": round(recal["post_shift_calibration"]["lambda_hat"], 6),
    })
    pv = recal["present_target_verify"]
    uc_rows.append({
        "study": "present_target_post_recalibration_verify",
        "method_or_object": "H_PICLAW_Ours_Recalibrated",
        "n": pv["n"],
        "sr_pct": round(pv["sr"], 4),
        "coll_pct": round(pv["coll_pct"], 4),
        "false_abort_pct": round(pv["false_abort_pct"], 4),
        "time_s": round(pv["time_s"], 4),
        "energy_j": round(pv["energy_j"], 4),
        "lambda_hat": round(recal["post_shift_calibration"]["lambda_hat"], 6),
    })
    uc_fields = [
        "study", "method_or_object", "n", "sr_pct", "safe_abort_pct",
        "wilson_ci95_lo", "wilson_ci95_hi", "unsafe_grasp_pct", "coll_pct",
        "false_abort_pct", "time_s", "energy_j", "lambda_hat"
    ]
    write_csv(OUT_CSV / "maniskill_v5_unseen_and_conformal.csv", uc_fields, uc_rows)

    # 6. real_ycbv_results.csv
    ry_rows = []
    for m, d in real_ycb["world_model_ablation"].items():
        ry_rows.append({
            "study": "real_ycbv_3fold_cv_world_model",
            "method": m,
            "mae": round(d["mae"], 5),
            "rmse": round(d["rmse"], 5),
            "r2": round(d["r2"], 5),
            "spearman_rho": round(d["spearman_rho"], 5),
            "ece": round(d["ece"], 5),
            "exist_brier": round(d["exist_brier"], 5) if d["exist_brier"] is not None else "",
        })
    for m, d in real_ycb["present_disocclusion"].items():
        ry_rows.append({
            "study": "real_ycbv_present_disocclusion",
            "method": m,
            "n_total": d["n_total"],
            "n_occluded": d["n_occluded"],
            "disocc_sr_all_pct": round(d["disocc_sr_all"], 4),
            "disocc_sr_occ_pct": round(d["disocc_sr_occ"], 4),
            "vis_gain_occ": round(d["vis_gain_occ"], 4),
            "active_moves": round(d["moves"], 4),
            "slew_dist_m": round(d["slew_dist_m"], 4),
            "time_s": round(d["total_time_s"], 4),
            "energy_j": round(d["total_energy_j"], 4),
            "gpu_energy_mj": round(d["gpu_energy_mj"], 4),
            "gpu_latency_ms": round(d["gpu_latency_ms"], 4),
            "false_abort_pct": round(d["false_abort_pct"], 4),
        })
    for m, d in real_ycb["absent_safety"].items():
        ry_rows.append({
            "study": "real_ycbv_absent_conformal_safety",
            "method": m,
            "n_total": d["n"],
            "safe_abort_pct": round(d["safe_abort_pct"], 4),
            "wilson_ci95_lo": round(d["wilson_ci95"][0], 4),
            "wilson_ci95_hi": round(d["wilson_ci95"][1], 4),
            "unsafe_grasp_pct": round(d["unsafe_grasp_pct"], 4),
            "time_s": round(d["time_s"], 4),
            "energy_j": round(d["energy_j"], 4),
        })
    ry_fields = [
        "study", "method", "n_total", "n_occluded", "mae", "rmse", "r2", "spearman_rho",
        "ece", "exist_brier", "disocc_sr_all_pct", "disocc_sr_occ_pct", "vis_gain_occ",
        "safe_abort_pct", "wilson_ci95_lo", "wilson_ci95_hi", "unsafe_grasp_pct",
        "active_moves", "slew_dist_m", "time_s", "energy_j", "gpu_energy_mj",
        "gpu_latency_ms", "false_abort_pct"
    ]
    write_csv(OUT_CSV / "real_ycbv_results.csv", ry_fields, ry_rows)

    # 7. seeds_and_config.json
    cfg = {
        "project": "Hidden CUP v5 (PI-CLAW): Physics-Informed Conformal Latent Active World Model",
        "course": "Frontiers and Practice in Computer Science — PhD Capstone (AI for Science)",
        "institution": "Nanjing University of Information Science & Technology (NUIST)",
        "team": [
            {"name": "Abdullah Al Rakib (Du Guangzhi)", "student_id": "202651200012", "email": "202651200012@nuist.edu.cn"},
            {"name": "Riaz", "student_id": "202651200015"},
            {"name": "Sewwandi", "student_id": "202651200005"},
            {"name": "Kashmeri", "student_id": "202651200016"},
            {"name": "Bichi", "student_id": "202651200014"},
        ],
        "maniskill_v5_protocol": {
            "simulator": "ManiSkill 3 / SAPIEN (7-DoF Franka Panda, 128x128 RGB-D, 8 viewpoints, T_max=4 moves)",
            "seen_objects_train_and_test": v5["seen_objects"],
            "unseen_objects_zero_shot_ood": v5["unseen_objects"],
            "splits": {
                "segnet_train_scenes": "disjoint seeds 1000..1359 (360 scenes)",
                "segnet_val_scenes": "disjoint seeds 1360..1449 (90 scenes)",
                "world_model_train_scenes": "disjoint seeds 2000..2239 (240 scenes, 5 ensemble members)",
                "conformal_calibration_scenes": "disjoint n_cal=60 absent scenes (delta=0.05, theoretical bound <= 0.0492)",
                "held_out_eval_seeds": v5["eval_seeds"],
                "held_out_eval_scenes_per_seed": 60,
                "unseen_ood_eval_seed": 777,
                "missing_target_eval_seeds": "5 seeds x 30 scenes = 150 absent episodes",
            },
            "world_model_architecture": {
                "model": "PICLAWWorldModel (5-member GRU ensemble + 16-D 3D voxel ray-visibility prior)",
                "total_parameters": 252646,
                "voxel_grid": "24 x 30 x 12 persistent 3D occupancy grid",
                "decision_rule": "argmax_c [mu_vis(c) + beta*sigma_vis(c) - alpha_t*t(c) - alpha_e*E(c)] with Split Conformal Safe-Abort",
                "frozen_hyperparameters": {
                    "beta_ucb": 0.35,
                    "alpha_t": 0.08,
                    "alpha_e": 0.0022,
                    "tau_vis_grasp": 0.42,
                    "delta_conformal": 0.05,
                    "lambda_hat_preshift": round(v5["conformal_calibration"]["lambda_hat"], 6),
                    "lambda_hat_postshift": round(recal["post_shift_calibration"]["lambda_hat"], 6),
                },
            },
            "hardware_sim_execution": "Google Colab NVIDIA L4 GPU (22.5 GB VRAM, live NVML mJ counter)",
        },
        "real_ycbv_protocol": {
            "dataset": real_ycb["dataset"],
            "scenes": [f"{i:06d}" for i in range(48, 60)],
            "cv_protocol": "Strict 3-fold scene-disjoint cross-validation (8 train scenes / 4 test scenes per fold; n_cal=24 absent trials per fold)",
            "hardware_local_execution": real_ycb["hardware_gpu"],
            "nvml_mode": real_ycb["nvml_mode"],
            "fold_conformal_lambda_hats": [round(f["lambda_hat"], 6) for f in real_ycb["fold_conformal_calibrations"]],
        },
    }
    (OUT_SUPP / "seeds_and_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[JSON] Wrote frozen config -> {(OUT_SUPP / 'seeds_and_config.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
