# Individual Team Contributions

**Project:** The Hidden CUP Problem — PI-CLAW (Physics-Informed Conformal Latent Active World Model)  
**Course:** Frontiers and Practice in Computer Science — PhD Capstone (AI for Science), NUIST  
**Institution:** Nanjing University of Information Science & Technology (NUIST), Nanjing, China

---

## Team Roster & Role Matrix

| Team Member | Student ID | Primary Responsibility | Concrete Technical & Scientific Contributions |
| :--- | :--- | :--- | :--- |
| **Abdullah Al Rakib (杜广志)** | `202651200012` | Team Lead, World Model Architecture, Conformal Theory & Real-Sensor Validation | Formulated the Energy-Bounded Sequential Experimental Design abstraction and Split Conformal Safe-Abort proof (Theorem 1); designed and implemented `PICLAWWorldModel`, `physics_3d.py`, `conformal_safety.py`, and `real_ycbv_experiment.py`; diagnosed the Seed-42 oblique ray-offset bug and conformal shift-and-recovery protocol; led final 4-page capstone report and IEEE manuscript synthesis. |
| **Riaz** | `202651200015` | ManiSkill 3 Environment, Baseline Implementations & Paired Evaluation | Engineered and audited the ManiSkill 3 / SAPIEN `HiddenCupLab-v5` dual-occluder environment (`env_maniskill.py`); implemented and verified non-AI baselines (`A_Direct`, `B_AlwaysTop`, `C_RandomView`, `D_GeomRayNBV`, `I_Exhaustive`) and matched mechanism-off controls; executed multi-seed paired benchmark runs on Colab L4 and verified raw seed JSON/CSV integrity. |
| **Sewwandi** | `202651200005` | Literature Audit, Citation Verification & AI-for-Science Framing | Conducted the systematic 2015–2026 active-perception, conformal-risk, and Self-Driving Laboratory literature review (`Reading_Notes_and_References.md`); independently verified arXiv IDs and publication venues (correcting `VISO-Grasp` to IROS 2025 and verifying `ActiveGrasp` CVPR 2026); authored the Stage-1→Stage-2 **GO / REFINE / STOP** analysis and cross-domain transfer framing. |
| **Kashmeri** | `202651200016` | Controlled Ablations, Statistical Testing & Failure-Mode Audit | Designed and analyzed the offline world-model ablations (6 models), 10 single-component online policy ablations, depth-noise robustness sweep ($\sigma_d \in \{0,3,6,10\}$ mm), and multi-seed Pareto sweep; computed seed-level paired $t$-tests, Wilcoxon signed-rank tests, Cohen's $d_z$, and Wilson 95% confidence intervals; documented the `004_sugar_box` kinematic limit and distribution-shift failure analysis. |
| **Bichi** | `202651200014` | Energy Metering, Unit Testing, Visualization & Presentation Delivery | Validated live NVML GPU hardware energy metering and SAPIEN rigid-body joint-force / copper $I^2R$ energy accounting (`energy_meter.py`); authored and verified `tests/test_v5_core.py` (`TEST_RESULTS.txt`); generated the 7 publication figures (`plotting.py`), assembled the 8-slide capstone presentation deck, and prepared the 5-minute peer-review checklist. |

---

## Weekly Coordination Summary
- **Week 1 (Audit, Literature, Question & Predeclared Protocol):** All five members audited the legacy v4.1 notebooks, verified prior literature, formulated competing explanations for occluded-grasping failure, reached an explicit **GO** decision with narrowed scope, and froze the disjoint train/val/cal/test protocol and matched mechanism-off controls.
- **Week 2 (Implementation, Freeze, Execution, Real-Sensor Check & Synthesis):** Implemented and unit-tested `PI-CLAW (v5)`, ran the full 5-seed paired ManiSkill 3 benchmark (2,700 episodes) + 60-trial post-shift conformal recalibration + 12-scene real BOP YCB-Video validation (900 frames, live RTX 3050 NVML), exported all raw CSVs, and co-authored the 4-page capstone report, supplement package, and 8-slide presentation.
