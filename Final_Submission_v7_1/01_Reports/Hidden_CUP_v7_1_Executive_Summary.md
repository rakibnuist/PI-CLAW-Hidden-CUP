# PI-CLAW v7.1 — Executive Summary (The Hidden CUP Problem)

**Generated:** 2026-12-27 23:17 CST  
**Locked Final Model:** `v7.1` (`notebooks/Hidden_CUP_v7_Fixed_Colab.ipynb`, 11/11 unit tests PASS)  
**Team (NUIST PhD Cohort 2026):** Abdullah Al Rakib (*Du Guangzhi*, `202651200012`), Riaz (`202651200015`), Sewwandi (`202651200005`), Kashmeri (`202651200016`), Bichi (`202651200014`)

## 1. Headline Progression (`v6` → `v7` → `v7.1`)

| Benchmark | `v6` | `v7` | **`v7.1` (Final)** |
| :--- | :---: | :---: | :---: |
| Part B Arm-Fix (`both`, 300 real YCB) | `58.0%` (`0.7%` coll) | `68.7%` (`0.0%` coll) | **`59.7%`** (`0.0%` coll) |
| Part C Stage 3 `CupBoxSegNet` Obj Dice | `99.78%` | — | **`99.66%`** (IoU `99.32%`, Box `99.99%`) |
| Part C Stage 4 `H_PICLAW_Ours` SR (10 seeds) | `69.67%` | `77.33%` | **`85.67 ± 5.22%`** (`+16.00 pp`) |
| Stage 4 vs. `I_Exhaustive_GateOFF` | `-8.33 pp` | `-14.00 pp` | **`-2.00 pp` (`p=0.313`) / `-37.31% J` (`p=2.52e-14`)** |
| Stage 5 Absent Safe-Abort (`n=150`) | `98.7%` | `100.0%` | **`100.0%`** (`0.0%` coll, `71.4 J`) |
| Stage 6 Physics Prior Gain (`3,660` eps) | `+5.7 pp` | `-5.3 pp` | **`+10.3 pp`** (`86.0%` vs. `75.7%`) |
| Part D `matched` (`7,200/7,200`, 3 seeds) | `77.11% / 76.00%` | — | **`83.56% / 84.22%`** |
| Part D `nooverhead` (`6,000/6,000`, 3 seeds) | `93.8%` | — | **`95.1%`** (beats all ablations) |
| Part E Real BOP YCB-Video `R²` / `ECE` | `0.9323 / 0.0176` | — | **`0.9358 / 0.0128`** |

## 2. Part C Stage 4 — 9-Method Benchmark (`v7.1`, 2,700 eps)

| Method | Lift SR (mean ± std) | Energy (J) | Time (s) | Moves | Coll % | False Abort % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Direct` | `4.00 ± 2.63%` | `210.3` | `2.70` | `0.00` | `54.00%` | `0.00%` |
| `B_AlwaysTop` | `75.00 ± 5.72%` | `219.3` | `3.10` | `1.00` | `0.33%` | `0.00%` |
| `C_RandomView` | `84.33 ± 6.68%` | `228.8` | `3.21` | `1.13` | `0.00%` | `0.00%` |
| `D_GeomRayNBV` | `96.33 ± 1.89%` | `230.2` | `3.16` | `0.99` | `0.33%` | `0.00%` |
| `E_UncertNBV` | `86.00 ± 7.50%` | `231.4` | `3.26` | `1.17` | `0.00%` | `0.00%` |
| `F_MLP_CostGate` | `85.33 ± 3.91%` | `224.1` | `3.13` | `0.99` | `0.00%` | `0.00%` |
| `G_GreedyNBV` | `90.00 ± 3.85%` | `227.4` | `3.15` | `0.99` | `0.33%` | `0.00%` |
| `H_PICLAW_Ours` | `85.67 ± 5.22%` | `227.2` | `3.15` | `0.99` | `0.33%` | `0.00%` |
| `I_Exhaustive_GateOFF` | `87.67 ± 5.22%` | `362.4` | `5.02` | `4.00` | `2.33%` | `0.00%` |

## 3. Part D Final Status (EvoLab 3-Seed Controlled — 100% COMPLETE)

All five EvoLab 3-seed controlled Part D studies (21,800 episodes) are 100% complete. Verified 0 duplicates across all 5 studies (`matched 7,200`, `nooverhead 6,000`, `stop 3,000`, `cal 1,400`, `absent 4,200`).

| View Set | Method | Abort Kind | Seeds | Unsafe (%) | False Abort (%) | Present SR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `all` | `GeomRay` | `visibility` | 1 | `0.00%` | `0.00%` | `96.67%` |
| `all` | `MLP` | `visibility` | 3 | `0.00%` | `0.11%` | `85.89%` |
| `all` | `PICLAW` | `existence` | 3 | `7.56%` | `0.00%` | `83.56%` |
| `all` | `PICLAW` | `visibility` | 3 | `0.00%` | `0.00%` | `83.56%` |
| `side` | `GeomRay` | `visibility` | 1 | `0.00%` | `0.00%` | `95.67%` |
| `side` | `MLP` | `visibility` | 3 | `0.00%` | `0.00%` | `95.44%` |
| `side` | `PICLAW` | `existence` | 3 | `4.44%` | `0.00%` | `95.11%` |
| `side` | `PICLAW` | `visibility` | 3 | `0.00%` | `0.00%` | `95.11%` |

## 4. Part E — Real BOP YCB-Video (12 Real Scenes, Live RTX 3050 NVML)

- **World model monotonic ladder:** `PICLAW_Full` (`R²=0.9358`) > `NoPhys3D` (`0.9239`) > `M1` (`0.8454`) > `NoGRU` (`0.5286`) > `SimpleMLP` (`0.2701`) > `VoxelRayPrior` (`-0.9341`).
- **Present disocclusion (`n=110` / `33` occ):** `92.7%` / `75.8%` at `395.1 J` (`-24.8%` vs. `GreedyNBV`, `0.0%` FA).
- **Absent safety (`n=144`, `delta=0.03`, in-domain bound `4.0%`):** `92.4%` safe abort (`7.6%` unsafe) at `321.7 J` / `2.02 s` vs. `VisAbort` (`434.2–624.4 J`) and non-abort (`1,992.4–3,370.0 J`).

## 5. Key Limitations & Sensitivity Note

- `D_GeomRayNBV` outperforms on clean simulation SR (`96.33%`) but causes `56.0%` collisions on absent targets and collapses (`R²=-0.9341`) on real sensor depth dropouts.
- Real YCB-Video cross-scene distribution shift elevated absent unsafe grasps to `7.6%` (> `4.0%` in-domain bound), motivating Adaptive Conformal Inference (ACI).
- Archived `v8` 160-ep pilot yielded only `+1.0 pp` closed-loop SR (`86.7%` vs. `85.7%`); `v7.1` remains locked as final.

## 6. Figures

- `figures/fig1_main_9method_benchmark.png` (`.pdf`)
- `figures/fig2_controlled_ablations.png` (`.pdf`)
- `figures/fig3_world_model_ablation_calibration.png` (`.pdf`)
- `figures/fig4_conformal_safe_abort_stress.png` (`.pdf`)
- `figures/fig5_unseen_noise_pareto.png` (`.pdf`)
- `figures/fig6_real_ycbv_validation.png` (`.pdf`)
