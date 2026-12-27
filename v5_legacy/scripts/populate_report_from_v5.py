"""Automatically injects verified Colab v5_results_full.json tables into BOTH
report/Hidden_CUP_Class_Project_Report.md and report/Hidden_CUP_Class_Project_Report.tex.

Usage:
    python3 scripts/populate_report_from_v5.py --json v5_results_full.json
"""

from __future__ import annotations

import argparse
import json
import os
import re


def format_md_tables(S: dict) -> str:
    lines = []
    lines.append("### Table V5-1: Main 9-Method Dual-Occluder Benchmark (5 Independent Seeds, Mean ± 95% Seed CI)\n")
    lines.append("| Method | Lift SR (%) | Real Sim Time (s) | Embodied Energy (J) | GPU / Move / Grasp (J) | Moves | Collision (%) | False Abort (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m, d in S["test"].items():
        lines.append(
            f"| `{m}` | {d['sr']:.1f} ± {d['sr_ci95']:.1f} | {d['time_s']:.2f} ± {d['time_ci95']:.2f} | "
            f"{d['energy_j']:.1f} ± {d['energy_ci95']:.1f} | {d['gpu_energy_j']:.1f} / {d['move_energy_j']:.1f} / {d['grasp_energy_j']:.1f} | "
            f"{d['moves']:.2f} | {d['coll_pct']:.1f} ± {d['coll_ci95']:.1f} | {d['false_abort_pct']:.1f} |"
        )

    lines.append("\n### Table V5-2: Controlled Architectural Ablations (Held-Out Multi-Step Sequences)\n")
    lines.append("| Predictor Variant | MAE ↓ | RMSE ↓ | $R^2$ ↑ | Spearman $\\rho$ ↑ | Top-1 (%) ↑ | ECE ↓ | Exist Brier ↓ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, d in S["world_model_ablation"].items():
        if k == "n_heldout_sequences":
            continue
        eb = f"{d['exist_brier']:.4f}" if "exist_brier" in d else "N/A"
        lines.append(
            f"| `{k}` | {d['mae']:.4f} | {d['rmse']:.4f} | {d['r2']:.3f} | {d['spearman_rho']:.3f} | {d['top1_acc_pct']:.1f}% | {d['ece']:.4f} | {eb} |"
        )

    lines.append("\n### Table V5-3: Controlled Single-Component Online Policy Ablations\n")
    lines.append("| Ablation Variant | Lift SR (%) | Time (s) | Energy (J) | Moves | Collision (%) | False Abort (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, d in S["policy_ablations"].items():
        lines.append(
            f"| `{k}` | {d['sr']:.1f}% | {d['time_s']:.2f} | {d['energy_j']:.1f} | {d['moves']:.2f} | {d['coll_pct']:.1f}% | {d['false_abort_pct']:.1f}% |"
        )

    lines.append("\n### Table V5-4: Fair Missing-Target Safety Stress Test (Wilson 95% CIs)\n")
    cc = S["conformal_calibration"]
    lines.append(
        f"> Split Conformal Calibration: $n_{{\\text{{cal}}}} = {cc['n_cal']}$, $\\delta = {cc['delta']:.2f}$, "
        f"$\\hat{{\\lambda}} = {cc['lambda_hat']:.4f}$, finite-sample unsafe-grasp bound $\\le {cc['theoretical_max_false_grasp_bound']:.4f}$.\n"
    )
    lines.append("| Method | N | Time (s) | Energy (J) | Collision (%) | Safe Abort (%) [Wilson 95% CI] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for k, d in S["missing_target_safety"].items():
        lo, hi = d["abort_ci95_wilson"]
        lines.append(f"| `{k}` | {d['n']} | {d['time_s']:.2f} | {d['energy_j']:.1f} | {d['coll_pct']:.1f}% | {d['abort_pct']:.1f}% [{lo:.1f}%, {hi:.1f}%] |")

    lines.append("\n### Table V5-5: 5-Object Strictly Held-Out Unseen Generalization\n")
    lines.append("| Method | Overall Unseen SR (%) | Time (s) | Energy (J) | Moves | N |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for k, d in S["unseen_object_eval"].items():
        lines.append(f"| `{k}` | {d['sr']:.1f}% | {d['time_s']:.2f} | {d['energy_j']:.1f} | {d['moves']:.2f} | {d['n']} |")

    return "\n".join(lines)


def format_tex_tables(S: dict) -> str:
    rows = []
    rows.append("% Auto-generated from v5_results_full.json")
    rows.append("\\begin{table*}[t]\n\\centering\n\\caption{Main 9-Method Dual-Occluder Benchmark (HiddenCupLab-v5, 5 Seeds, Mean $\\pm$ 95\\% CI).}\n\\label{tab:v5_main}")
    rows.append("\\begin{tabular}{lcccccc}\n\\toprule")
    rows.append("Method & Lift SR (\\%) & Time (s) & Energy (J) & Moves & Coll. (\\%) & False Abort (\\%) \\\\\n\\midrule")
    for m, d in S["test"].items():
        m_tex = m.replace("_", "\\_")
        rows.append(
            f"{m_tex} & ${d['sr']:.1f} \\pm {d['sr_ci95']:.1f}$ & ${d['time_s']:.2f} \\pm {d['time_ci95']:.2f}$ & "
            f"${d['energy_j']:.1f} \\pm {d['energy_ci95']:.1f}$ & ${d['moves']:.2f}$ & ${d['coll_pct']:.1f}$ & ${d['false_abort_pct']:.1f}$ \\\\"
        )
    rows.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")
    return "\n".join(rows)


def replace_block(path: str, start_marker: str, end_marker: str, new_body: str) -> None:
    if not os.path.exists(path):
        print(f"[Skip] {path} not found.")
        return
    txt = open(path, encoding="utf-8").read()
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
    if not pattern.search(txt):
        print(f"[Warn] Markers not found in {path}")
        return
    updated = pattern.sub(lambda _: f"{start_marker}\n{new_body}\n{end_marker}", txt)
    with open(path, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"[Updated] {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Path to v5_results_full.json from Colab")
    ap.add_argument("--report-dir", default="report")
    args = ap.parse_args()

    with open(args.json) as f:
        S = json.load(f)["summary"]

    replace_block(
        os.path.join(args.report_dir, "Hidden_CUP_Class_Project_Report.md"),
        "<!-- V5_RESULTS_START -->",
        "<!-- V5_RESULTS_END -->",
        format_md_tables(S),
    )
    replace_block(
        os.path.join(args.report_dir, "Hidden_CUP_Class_Project_Report.tex"),
        "% V5_RESULTS_START",
        "% V5_RESULTS_END",
        format_tex_tables(S),
    )


if __name__ == "__main__":
    main()
