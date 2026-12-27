"""Publication-grade 300-DPI PNG + Vector PDF figure generator for Hidden CUP v5 (PI-CLAW)."""

from __future__ import annotations

import json
import os
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_all_figures(json_path: str, out_dir: str = "paper_figures_v6") -> str:
    os.makedirs(out_dir, exist_ok=True)
    with open(json_path) as f:
        S = json.load(f)["summary"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    def _save(fig, name: str):
        fig.savefig(os.path.join(out_dir, f"{name}.png"), bbox_inches="tight", dpi=300)
        fig.savefig(os.path.join(out_dir, f"{name}.pdf"), bbox_inches="tight")
        plt.close(fig)

    # Fig 1: Main 9-Method Benchmark (SR, Time, Energy)
    methods = list(S["test"].keys())
    x = np.arange(len(methods))
    short_lbls = [m.split("_", 1)[1].replace("_", "\n") for m in methods]
    colors = ["#1565C0" if "PICLAW" in m else ("#2E7D32" if "Exhaustive" in m else "#78909C") for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), sharey=True)
    for ax, key, ci_k, title in [
        (axes[0], "sr", "sr_ci95", "(a) Lift success (%), 95% CI"),
        (axes[1], "time_s", "time_ci95", "(b) Episode time (s)"),
        (axes[2], "energy_j", "energy_ci95", "(c) Energy per episode (J)"),
    ]:
        vals = np.array([S["test"][m][key] for m in methods])
        cis = np.array([S["test"][m][ci_k] for m in methods])
        hi = np.minimum(cis, 100.0 - vals) if key == "sr" else cis  # a success rate cannot exceed 100%
        ax.barh(x, vals, xerr=[np.minimum(cis, vals), hi], capsize=3, color=colors)
        ax.set_yticks(x)
        ax.set_yticklabels([lb.replace("\n", " ") for lb in short_lbls], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.28)
    axes[0].invert_yaxis()
    plt.tight_layout()
    _save(fig, "fig1_main_9method_benchmark")

    # Fig 2: Controlled Policy Ablation Ladder
    ab = S["policy_ablations"]
    ab_names = list(ab.keys())
    xa = np.arange(len(ab_names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    axes[0].barh(xa, [ab[k]["sr"] for k in ab_names], color=["#1565C0" if k == "Full_PICLAW" else "#546E7A" for k in ab_names])
    axes[0].set_yticks(xa); axes[0].set_yticklabels(ab_names, fontsize=8.0)
    axes[0].invert_yaxis(); axes[0].set_xlabel("Lift Success Rate (%)"); axes[0].set_title("(a) Controlled Ablation: Lift Success")
    axes[0].grid(axis="x", alpha=0.28)

    axes[1].barh(xa, [ab[k]["energy_j"] for k in ab_names], color=["#1565C0" if k == "Full_PICLAW" else "#8D6E63" for k in ab_names])
    axes[1].set_yticks(xa); axes[1].set_yticklabels(ab_names, fontsize=8.0)
    axes[1].invert_yaxis(); axes[1].set_xlabel("Mean Episode Energy (J)"); axes[1].set_title("(b) Controlled Ablation: Energy")
    axes[1].grid(axis="x", alpha=0.28)
    plt.tight_layout()
    _save(fig, "fig2_controlled_ablations")

    # Fig 3: Offline World Model Ablations + Calibration Curve
    wm = S["world_model_ablation"]
    wm_keys = [k for k in wm.keys() if k != "n_heldout_sequences"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    xw = np.arange(len(wm_keys))
    axes[0].bar(xw - 0.18, [wm[k]["mae"] for k in wm_keys], width=0.35, label="MAE ↓", color="#1565C0")
    axes[0].bar(xw + 0.18, [wm[k]["rmse"] for k in wm_keys], width=0.35, label="RMSE ↓", color="#FB8C00")
    axes[0].set_xticks(xw); axes[0].set_xticklabels(wm_keys, rotation=18, ha="right", fontsize=7.6)
    axes[0].set_ylabel("Error"); axes[0].set_title("(a) World Model Architectural Ablation"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.28)

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect Calibration")
    for k in wm_keys:
        cb = wm[k]["cal_bins"]
        axes[1].plot(cb["pred"], cb["true"], "-o", lw=1.6, markersize=4.5, label=f"{k} (ECE={wm[k]['ece']:.3f})")
    axes[1].set_xlabel("Predicted Visibility"); axes[1].set_ylabel("Observed Visibility")
    axes[1].set_title("(b) Held-Out Calibration Curve"); axes[1].legend(fontsize=7.0); axes[1].grid(True, alpha=0.28)
    plt.tight_layout()
    _save(fig, "fig3_world_model_ablation_calibration")

    # Fig 4: Fair Missing-Target Safety Stress Test (incl. Vision-Only Abort Baselines)
    mt = S["missing_target_safety"]
    mt_keys = list(mt.keys())
    xm = np.arange(len(mt_keys))
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    ab_vals = [mt[k]["abort_pct"] for k in mt_keys]
    ab_lo = [mt[k]["abort_pct"] - mt[k]["abort_ci95_wilson"][0] for k in mt_keys]
    ab_hi = [mt[k]["abort_ci95_wilson"][1] - mt[k]["abort_pct"] for k in mt_keys]
    mt_cols = ["#1565C0" if "Conformal" in k else "#78909C" for k in mt_keys]
    for ax, vals, err, title in [
        (axes[0], ab_vals, [ab_lo, ab_hi], "(a) Correct aborts (%), Wilson 95% CI"),
        (axes[1], [mt[k]["coll_pct"] for k in mt_keys], None, "(b) Collision rate (%)"),
        (axes[2], [mt[k]["energy_j"] for k in mt_keys], None, "(c) Energy on empty scenes (J)"),
    ]:
        ax.barh(xm, vals, xerr=err, capsize=3.5, color=mt_cols)
        ax.set_yticks(xm); ax.set_yticklabels(mt_keys if ax is axes[0] else [], fontsize=7.6)
        ax.invert_yaxis(); ax.set_title(title); ax.grid(axis="x", alpha=0.28)
    plt.tight_layout()
    _save(fig, "fig4_conformal_safe_abort_stress")

    # Fig 5: 5-Object Unseen Generalization + Depth Noise Robustness + Multi-Seed Pareto
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))
    un = S["unseen_object_eval"]
    uk = list(un.keys())
    axes[0].bar(np.arange(len(uk)), [un[k]["sr"] for k in uk], color=["#1565C0" if "PICLAW" in k else "#78909C" for k in uk])
    axes[0].set_xticks(np.arange(len(uk))); axes[0].set_xticklabels([k.split("_", 1)[1] for k in uk], rotation=20, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Unseen Lift SR (%)"); axes[0].set_title("(a) 5-Object Strictly Unseen OOD"); axes[0].grid(axis="y", alpha=0.28)

    ns = S["noise_sweep"]
    axes[1].plot([r["sigma_mm"] for r in ns], [r["sr"] for r in ns], "-o", color="#1565C0", lw=2.0)
    axes[1].set_xlabel("Depth Noise σ_d (mm)"); axes[1].set_ylabel("PI-CLAW Lift SR (%)")
    axes[1].set_title("(b) Sensor Noise Robustness Sweep"); axes[1].grid(True, alpha=0.28)

    ps = S["pareto_sweep"]
    axes[2].errorbar([r["energy_j"] for r in ps], [r["sr"] for r in ps], yerr=[[min(r["sr_ci95"], r["sr"]) for r in ps], [min(r["sr_ci95"], 100.0 - r["sr"]) for r in ps]], fmt="-s", color="#C62828", lw=2.0, capsize=3)
    for r in ps:
        axes[2].annotate(f"α={r['alpha']:g}", (r["energy_j"], r["sr"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
    axes[2].set_xlabel("Mean Episode Energy (J)"); axes[2].set_ylabel("Lift SR (%)")
    axes[2].set_title("(c) Multi-Seed Energy-Success Pareto"); axes[2].grid(True, alpha=0.28)
    plt.tight_layout()
    _save(fig, "fig5_unseen_noise_pareto")

    zip_path = os.path.join(os.path.dirname(out_dir) or ".", "paper_figures_v6.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            zf.write(os.path.join(out_dir, fn), arcname=fn)
    print(f"Generated figures in {out_dir}/ and zipped to {zip_path}")
    return zip_path
