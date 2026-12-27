# AI-Use Log & Independent Verification Record

**Project:** The Hidden CUP Problem — PI-CLAW (Physics-Informed Conformal Latent Active World Model)  
**Course:** Frontiers and Practice in Computer Science — PhD Capstone (AI for Science), NUIST  
**Team:** Abdullah Al Rakib (杜广志, 202651200012), Riaz (202651200015), Sewwandi (202651200005), Kashmeri (202651200016), Bichi (202651200014)

---

## 1. Explicit Separation of Two Roles of AI (Per Course Rubric)

| Role | Where AI Appears in This Project | Satisfies Core Technical AI Requirement? |
| :--- | :--- | :--- |
| **Role A: AI as Research Assistant** | Literature search & citation verification, audit of legacy v4.1 notebooks, bug diagnosis, modular refactoring, plotting/LaTeX formatting. | **No** (supporting research workflow only; logged and independently audited below). |
| **Role B: AI as Scientific Method** | **PI-CLAW** (`PICLAWWorldModel`, 252,646 parameters): a 5-member recurrent GRU ensemble fused with a 16-D 3D voxel ray-visibility prior predicting next-view target visibility $(\hat{\mu}_{\text{vis}}, \hat{\sigma}_{\text{vis}})$ and target existence posterior $\hat{p}_{\text{exist}}$ inside the online active-perception decision loop, coupled with Split Conformal Risk Control (Theorem 1). | **Yes** — directly drives viewpoint selection and safe abstention; isolated against non-AI baselines (`AlwaysTop`, `GeomRayNBV`, `Exhaustive`) and matched mechanism-off controls (`wo_Phys3D_Prior`, `wo_GRU_Recurrence`, `wo_Ensemble_M1`, `SimpleMLP_CostGate`, `VisOnly_Abort`). |

---

## 2. Log of AI-Assisted Suggestions (Accepted, Rejected, and Independently Verified)

| Date / Stage | Prompt / Inquiry Topic | Suggestion Generated | Decision | Independent Verification & Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 Audit (v4.1)** | Audit legacy Colab notebooks (`Q2_Final_v4p1_Colab.ipynb`) for methodological flaws | Flagged synthetic torque proxy ($2.1|\Delta q|$), uncalibrated `< 0.03` visibility abort backdoor, single-occluder MLP parity (`95.3%` vs `95.0%`), and episode-level $t$-test inflation. | **Accepted** | Manually inspected source lines in v4.1 notebooks; confirmed all 4 flaws and replaced with real SAPIEN joint forces, NVML GPU counters, dual-occluder clutter, and seed-level paired tests. |
| **Stage 1 Literature Check** | Verify 2025–2026 active-grasping citations from legacy slides (`v3` PPTX) | Legacy slides cited `VISO-Grasp` as *"ICRA 2025 Workshop"*. Automated lookup + publisher verification checked arXiv `2503.12609`. | **Rejected legacy label; Corrected** | Verified directly against arXiv & IEEE/RSJ metadata: `VISO-Grasp` (Shi et al., `2503.12609`) was published at **IROS 2025**, and `ActiveGrasp` (`2511.12795`) at **CVPR 2026**. Updated all references. |
| **Stage 2 Seed-42 Failure** | Diagnose sudden drop to `26.7%` SR and `13.3%` collision on Seed 42 of ManiSkill 3 v5 | Suggested checking (a) oblique depth ray surface-to-centroid bias and (b) `box_2` spawn clearance. | **Accepted after trace inspection** | Inspected `src/physics_3d.py` and `src/env_maniskill.py`: confirmed `cam_6`/`cam_7` were misclassified as overhead and depth rays hit front faces (`-2.2 cm` short of centroid), while `box_2` overlapped moderate-occlusion cups. Fixed both; SR rose to `94.0 ± 5.0%` with `0.0%` collisions. |
| **Stage 2 Conformal Drop** | Pre-shift conformal calibration ($\hat{\lambda}=0.0004$) yielded only `44.0%` safe abort (`32.7%` collision) after the `box_2` geometry fix | Initial shortcut idea: hand-tune a fixed threshold `0.05` on the 150 test episodes. | **REJECTED** (Data leakage!) | Rejected tuning on test data to preserve statistical validity. Instead implemented `src/recalibrate_conformal_v5.py` on a strictly disjoint $n_{\text{cal}}=60$ post-shift calibration split ($\hat{\lambda}=0.0131$, zero weight retraining) and preserved BOTH pre-shift and post-shift results as a transparent **Conformal Shift-and-Recovery** finding (`44.0% → 98.0%`, `2.0% ≤ 4.92%` bound, `0.0%` false abort). |
| **Stage 2 Unseen OOD (`004_sugar_box`)** | Zero-shot unseen test scored `0.0%` SR on `ycb:004_sugar_box` | Suggested removing `004_sugar_box` from the unseen benchmark to raise mean unseen SR from `38.7%` to `48.3%`. | **REJECTED** (Cherry-picking!) | Kept `004_sugar_box` in all tables and CSVs as an explicit **physical failure condition**: its `90 mm` wide axis exceeds the Franka Panda gripper's `80 mm` jaw clearance, illustrating a kinematic boundary outside active perception. |
| **Stage 3 Real-Sensor Validation** | Validate beyond simulation without access to a physical Franka Panda arm | Suggested downloading official **BOP YCB-Video real RGB-D test set** (12 Asus Xtion Pro Live scenes, 900 frames) and running strict 3-fold scene-disjoint CV with live local NVIDIA RTX 3050 NVML telemetry. | **Accepted with explicit boundary** | Verified real frames contain genuine `8.4%–31.0%` (mean `17.4%`) structured-light depth dropouts and `3–6` physical distractors; verified live `nvml_hardware_mJ_counter` (`2.62 J` GPU energy). Explicitly bounded claim: validates real optics, perception, and conformal safety, NOT physical gripper contact friction. |
| **Code & Metric Verification** | Automated report table population & unit tests | Generated `tests/test_v5_core.py`, `scripts/populate_report_from_v5.py`, and `scripts/export_capstone_supplement.py`. | **Accepted & independently executed** | Executed `tests/test_v5_core.py` (all 5 test suites PASS; saved to `supplement/TEST_RESULTS.txt`) and cross-checked every table number in the 4-page report, IEEE paper, and CSVs directly against raw JSON logs. |

---

## 3. Scientific Responsibility Statement
All bibliographic entries, mathematical proofs (Split Conformal Risk Control Theorem 1), unit tests, raw experimental JSON/CSV logs, and scientific claims were independently checked by the team. Where an AI assistant suggested shortcuts that risked data leakage or cherry-picking (e.g., tuning $\hat{\lambda}$ on test episodes or dropping `004_sugar_box`), the team explicitly rejected those suggestions and documented the failure modes honestly.
