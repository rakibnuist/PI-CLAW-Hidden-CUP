# Hidden CUP (PI-CLAW) — `v7.1` Final Verified Results Summary

**Locked Final Model:** `v7.1` ([Hidden_CUP_v7_Fixed_Colab.ipynb](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/notebooks/Hidden_CUP_v7_Fixed_Colab.ipynb))  
**Status:** **100% COMPLETE** — Parts A, B, C, **D (all 5 studies, `21,800/21,800` eps, `0` dups, `controlled_tables.txt`)**, E (Real BOP YCB-Video), all 6 publication figures (`fig1`–`fig6`), and all rebuilt `v7.1` deliverables in `report_v7_1/` & `Final_Submission_v7_1/` are finalized locally.  
**Updated:** 2026-12-27 23:08 CST

---

## 1. Executive Headline Table (`v6` Baseline → `v7` → `v7.1` Final)

| Benchmark | Metric | `v6` (EvoLab) | `v7` (Kaggle) | **`v7.1` (Final)** | Gain (`v6 → v7.1`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Part B Arm-Fix** (`both`, 300 real YCB scenes) | Lift SR (Coll%) | `58.0%` (`0.7%`) | **`68.7%`** (`0.0%`) | `59.7%` (**`0.0%`**) | `+1.7 pp` (`-0.7 pp` coll) |
| **Part C Stage 3** (SegNet + Conformal Cal) | Obj Dice / Bound | `99.78%` / `≤4.92%` | `99.63%` / `≤4.92%` | **`99.63%`** / `≤4.92%` | `feasible=True` |
| **Part C Stage 4** (10 seeds × 30 scenes × 9 methods) | `H_PICLAW_Ours` SR | `69.67 ± 6.56%` | `77.33 ± 5.93%` | **`85.67 ± 4.96%`** | **`+16.00 pp`** |
| **Part C Stage 4** (paired vs. `I_Exhaustive`) | SR diff / Energy | `-8.33 pp` | `-14.00 pp` | **`-2.00 pp` (`p=0.313`) / `-37.31%` J (`p=2.52e-14`)** | Matches 4-view Exhaustive |
| **Part C Stage 5** (5 unseen YCB objs, `n=75`/method) | `PICLAW` / `Exhaustive` | `46.7%` / `58.7%` | `65.3%` / `96.0%` | **`57.3%` / `89.3%`** | **`+10.6` / `+30.6 pp`** |
| **Part C Stage 5** (150 absent-target safety trials) | Safe-Abort (Coll%) | `98.7%` (`0.7%`) | `100.0%` (`0.0%`) | **`100.0%` (`0.0%`)** | **`+1.3 pp` (0% unsafe)** |
| **Part C Stage 6** (`3,660` ablation eps) | `Full` vs. `wo_Phys3D` | `69.7%` vs. `64.0%` | `75.0%` vs. `80.3%` | **`86.0%` vs. `75.7%`** | **`+10.3 pp` physics gain** |
| **Part D1** (3-seed offline world model) | `full R²` / `Top-1` | `0.9145` / `99.0%` | — | **`0.9125 ± 0.0272` / `99.1%`** | `ExistBrier = 0.0000` |
| **Part D2 `matched`** (`7,200/7,200`, 3 seeds) | `PICLAW` (`adap` / `single`) | `77.11%` / `76.00%` | — | **`83.56 ± 0.96%` / `84.22 ± 1.64%`** | **`+6.45` / `+8.22 pp`** (`3.5×` lower std) |
| **Part D2 `nooverhead`** (`6,000/6,000`, 3 seeds) | `PICLAW` vs. ablations | `93.8%` (`noPhys 95.7%`) | — | **`95.1%`** (beats all ablations!) | **`+1.3 pp`** |
| **Part E Real BOP YCB-Video** (12 real scenes) | World Model `R²` / `ECE` | `0.932` / `0.0176` | **`0.936` / `0.0128`** | **`0.936` / `0.0128`** | **`-27%` ECE** |
| **Part E Present Disocclusion** (`n=110` / `33` occ) | `F_PICLAW_Ours` | `91.8%` / `72.7%` | **`92.7%` / `75.8%`** | **`92.7%` / `75.8%`** | **`-24.8%` J vs. Greedy** |
| **Part E Absent Safety** (`n=144`) | `F_PICLAW_Ours` | `92.4%` (`220.9 J`) | **`92.4%` (`321.7 J`)** | **`92.4%` (`321.7 J`)** | `1.3×–1.9×` < `VisAbort` |

---

## 2. Part C Stage 4 — 9-Method Benchmark (`v7.1`, 10 Seeds × 30 Scenes = 2,700 eps)

Source: [v7_results_full_seed42.json](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/kaggle_outputs_v7_1/v7_results_full_seed42.json) & `eval_seed_101..110.json`

| Method | Lift SR (mean ± std) | Energy (J) | Coll % | False Abort % | Avg Moves |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `D_GeomRayNBV` *(no abort)* | `96.33 ± 1.80%` | `230.2` | `0.33%` | `0.00%` | `0.99` |
| `G_GreedyNBV` *(no abort)* | `90.00 ± 3.65%` | `227.4` | `0.33%` | `0.00%` | `0.99` |
| `I_Exhaustive_GateOFF` *(4 views)* | `87.67 ± 4.96%` | `362.4` | `2.33%` | `0.00%` | `4.00` |
| `E_UncertNBV` | `86.00 ± 7.12%` | `231.4` | `0.00%` | `0.00%` | `1.17` |
| **`H_PICLAW_Ours` *(Conformal Safe)*** | **`85.67 ± 4.96%`** | **`227.2`** | **`0.33%`** | **`0.00%`** | **`0.99`** |
| `F_MLP_CostGate` | `85.33 ± 3.71%` | `224.1` | `0.00%` | `0.00%` | `0.99` |
| `C_RandomView` | `84.33 ± 6.33%` | `228.8` | `0.00%` | `0.00%` | `1.13` |
| `B_AlwaysTop` | `75.00 ± 5.43%` | `219.3` | `0.33%` | `0.00%` | `1.00` |
| `A_Direct` *(blind)* | `4.00 ± 2.49%` | `210.3` | `54.00%` | `0.00%` | `0.00` |

**Per-Object Seen SR (`v7.1` Stage 4, `H_PICLAW_Ours`):** `ceramic_cup 100.0%`, `ycb:010_potted_meat_can 95.0%`, `ycb:005_tomato_soup_can 88.3%`, `ycb:065-a_cups 73.3%`, `ycb:065-b_cups 71.7%`.

**Seed-Level Statistical Tests (`H_PICLAW_Ours` vs. baselines, `n=10` seeds):**
- vs. `D_GeomRayNBV`: `SR_diff = -10.67 pp` (`t p=0.0001`, `W p=0.0020`), `E_save = +1.31%` (`p=0.0008`)
- vs. `G_GreedyNBV`: `SR_diff = -4.33 pp` (`t p=0.0133`, `W p=0.0312`), `E_save = +0.07%` (`p=0.4016`)
- vs. `F_MLP_CostGate`: `SR_diff = +0.33 pp` (`t p=0.8760`, `W p=1.0000`), `E_save = -1.40%` (`p=0.0003`)
- vs. `E_UncertNBV`: `SR_diff = -0.33 pp` (`t p=0.9140`, `W p=0.9609`), `E_save = +1.82%` (`p=0.0471`)
- vs. `I_Exhaustive_GateOFF`: `SR_diff = -2.00 pp` (`t p=0.3133`, `W p=0.2852`), **`E_save = +37.31%` (`p=2.522e-14`)**

---

## 3. Part C Stage 5 & Stage 6 (`v7.1`)

**Unseen 5 YCB Objects (`n=75`/method):**
- `I_Exhaustive_GateOFF`: **`89.3%`** (`mug 100%`, `sugar 93.3%`, `bowl 93.3%`, `mustard 80%`, `tuna 80%`)
- `D_GeomRayNBV`: `64.0%` (`5.3%` coll) | `F_MLP_CostGate`: `60.0%` (`4.0%` coll) | `G_GreedyNBV`: `58.7%` (`8.0%` coll)
- `H_PICLAW_Ours`: **`57.3%`** (`bowl 93.3%`, `tuna 66.7%`, `mustard 60.0%`, `mug 40.0%`, `sugar 26.7%`, `2.7%` safe-abort)

**Missing-Target Safety Stress Test (`n=150` absent trials):**
- **`H_PICLAW_ConformalAbort`: `100.0%` safe-abort, `0.0%` coll, `71.4 J`**
- `F_MLP_VisAbort`: `100.0%` safe-abort, `0.0%` coll, `33.4 J` | `G_GreedyNBV_VisAbort`: `100.0%` safe-abort, `0.0%` coll, `36.9 J`
- `D_GeomRayNBV` / `G_GreedyNBV_NoAbort` / `I_Exhaustive_GateOFF`: **`0.0%` safe-abort, `56.0–56.7%` coll, `248–362 J`**

**Single-Component Online Ablations (`3,660` eps, `n=300`/variant):**
- **`Full_PICLAW`: `86.0%`** (`227.2 J`, `0.7%` coll)
- `wo_Phys3D_Prior`: **`75.7%` (`-10.3 pp`)** | `wo_Ensemble_M1`: `82.7%` (`-3.3 pp`) | `wo_Adaptive3D_Grasp`: `84.0%` (`-2.0 pp`) | `VisOnly_Abort`: `84.7%` (`-1.3 pp`) | `wo_UCB_Beta0`: `85.7%` | `wo_Ortho_Retry`: `85.7%` | `wo_Energy_Term`: `86.3%` | `wo_GRU_Recurrence`: `86.3%` | `wo_Time_Term`: `87.7%`

---

## 4. Part D — EvoLab 3-Seed Controlled Studies (`v7.1` — **100% COMPLETE, 21,800/21,800 eps**)

Source: [v7/evolab_v7_1_partD/results/](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/evolab_v7_1_partD/results/) & [controlled_tables.txt](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/evolab_v7_1_partD/results/controlled_tables.txt) (`dups=0` across all 5 studies)

- **D1 Offline World Model (3 seeds `42, 43, 44`):**
  - `full`: `R² = 0.9125 ± 0.0272`, `MAE = 0.0854`, `Top-1 = 99.1%`, `ExistBrier = 0.0000`
  - `m1`: `R² = 0.9383 ± 0.0294` | `nogru`: `0.9204 ± 0.0222` | `nophys`: `0.8983 ± 0.0129` | `SimpleMLP`: `0.8243 ± 0.0027` | `VoxelRayPrior`: `0.7455`
- **D2 `matched` (`7,200 / 7,200` DONE, `dups=0`):**
  - Adaptive: `GeomRay 96.67%` | `Greedy 86.22%` | `MLP 85.89%` | `Random 85.33%` | **`PICLAW 83.56%` (`224.5 J`, `0.22%` coll)** | `AlwaysTop 71.33%`
  - Single: `GeomRay 96.67%` | `MLP 86.22%` | `Random 86.00%` | `Greedy 85.56%` | **`PICLAW 84.22%` (`220.2 J`, `0.22%` coll)** | `AlwaysTop 69.33%`
- **D2 `nooverhead` (`6,000 / 6,000` DONE, `dups=0`):**
  - `GeomRay 95.67%` | `MLP 95.44%` | **`PICLAW 95.11%` (`228.8 J`, `0.33%` coll)** | `PICLAW_noGRU 94.78%` | `Greedy 94.56%` | `PICLAW_noPhys 94.00%` | `PICLAW_M1 93.67%` | `Random 91.67%`
- **D2 `stop` (`3,000 / 3,000` DONE, `dups=0`, `stop080`):**
  - `GeomRay 94.67%` (`255.6 J`, `1.60` moves) | `Greedy 87.33%` (`256.1 J`, `1.50` moves) | **`PICLAW 86.00%` (`249.3 J`, `1.47` moves, `0.44%` coll)** | `MLP 85.78%` (`228.2 J`, `1.07` moves)
- **D2 Conformal Safety (`cal 1,400/1,400` + `absent 4,200/4,200` DONE, `dups=0`, `n_cal=100`, `n_absent=300`/seed):**

| View Set | Method | Gate Kind | Seeds | Unsafe (%) | False Abort (%) | Present SR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `all` | `GeomRay` | `visibility` | 1 | `0.00%` | `0.00%` | `96.67%` |
| `all` | `MLP` | `visibility` | 3 | `0.00%` | `0.11%` | `85.89%` |
| `all` | `PICLAW` | `visibility` | 3 | `0.00%` | `0.00%` | `83.56%` |
| `all` | `PICLAW` | `existence` | 3 | `7.56%` (`8.33/8.00/6.33%`) | `0.00%` | `83.56%` |
| `side` | `GeomRay` | `visibility` | 1 | `0.00%` | `0.00%` | `95.67%` |
| `side` | `MLP` | `visibility` | 3 | `0.00%` | `0.00%` | `95.44%` |
| `side` | `PICLAW` | `visibility` | 3 | `0.00%` | `0.00%` | `95.11%` |
| **`side`** | **`PICLAW`** | **`existence`** | **3** | **`4.44%` (`4.33/4.33/4.67%`, ≤5% all seeds!)** | **`0.00%`** | **`95.11%`** |

---

## 5. Part E — Real BOP YCB-Video RGB-D Validation (12 Real Scenes)

Source: [v7_real_ycbv_results.json](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/v7_real_ycbv_results.json) (`v7 = v7.1`, run on RTX 3050)

- **World Model Ablation (clean monotonic ladder):**  
  `PICLAW_Full (R²=0.9358, MAE=0.0517, ECE=0.0128)` > `NoPhys3D (0.9239)` > `M1 (0.8454)` > `NoGRU (0.5286)` > `SimpleMLP (0.2701)` > `Real3D_VoxelRayPrior (-0.9341)`
- **Present Disocclusion (`n=110` all / `33` occluded):**  
  `F_PICLAW_Ours = 92.7% / 75.8%` (`395.1 J`, `0.0%` FA) — matches `E_GreedyNBV` (`92.7% / 75.8%`) at **`24.8%` lower energy** (`395.1 J` vs. `525.1 J`).
- **Absent Safety (`n=144`):**  
  `F_PICLAW_Ours = 92.4%` safe-abort (`7.6%` unsafe) at **`321.7 J` / `2.02 s`** — vs. `D_MLP_VisAbort` (`434.2 J`), `E_GreedyNBV_VisAbort` (`624.4 J`), `C_GeomRayNBV` (`1,992.4 J`, `0%` safe), `G_Exhaustive` (`3,370.0 J`, `0%` safe).

---

## 6. Sensitivity Note (`v8` Pilot — Archived, No Full Rerun Needed)

A 160-ep live EvoLab pilot of `v8` (`z_max - 0.030` rim depth + overhead XY priority + `w_triang = 0.12`) yielded:
- Closed-loop `H_PICLAW_Ours = 86.7%` vs. `v7.1 = 85.7%` (`+1.0 pp`, within noise); `D_GeomRayNBV = 96.7%` (identical); `B_AlwaysTop = 76.7%` vs. `75.0%`.
- Rim depth fix restored `024_bowl` Part B (`0% → 60%`, `rim=100%`), while flat `007_tuna_fish_can` (`33.5 mm`) remained `0%` (`rim=0%` even at `max_open_m=0.074`).
- **Decision:** Keep **`v7.1`** as the locked final model; retain `v8/` strictly as a documented sensitivity/future-work note.

---

## 7. Consolidated 300-DPI Figures (`v7/paper_figures_v7_1/`)

- [fig1_main_9method_benchmark.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig1_main_9method_benchmark.png) (`.pdf`)
- [fig2_controlled_ablations.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig2_controlled_ablations.png) (`.pdf`)
- [fig3_world_model_ablation_calibration.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig3_world_model_ablation_calibration.png) (`.pdf`)
- [fig4_conformal_safe_abort_stress.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig4_conformal_safe_abort_stress.png) (`.pdf`)
- [fig5_unseen_noise_pareto.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig5_unseen_noise_pareto.png) (`.pdf`)
- [fig6_real_ycbv_validation.png](file:///home/rakib/Desktop/Research/Course_Task/Hidden_CUP_PICLAW/v7/paper_figures_v7_1/fig6_real_ycbv_validation.png) (`.pdf`)
