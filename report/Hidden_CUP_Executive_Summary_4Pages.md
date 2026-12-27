# Physics-Informed Cost-Bounded Active Perception and Conformal Safe-Abort for Occluded Robotic Manipulation (The Hidden CUP Problem)

**Final Team Project Report (3–4 Pages) — Frontiers and Practice in Computer Science (PhD Seminar)**  
**Team:** Abdullah Al Rakib (杜广志, 202651200012), Riaz (202651200015), Sewwandi (202651200005), Kashmeri (202651200016), Bichi (202651200014)  
**Institution:** School of Computer Science, Nanjing University of Information Science & Technology (NUIST), Nanjing, China

---

## 1. Observation, abstraction and gap

**Everyday observation.** Autonomous robotic manipulators operating in cluttered physical workspaces—from kitchen countertops to Self-Driving Laboratories (SDLs)—frequently fail to retrieve a target vessel (cup or beaker) hidden behind foreground objects. Blindly reaching from a fixed viewpoint causes occluder collisions, exhaustively scanning every reachable viewpoint wastes actuator energy and cycle time, and attempting to grasp a target that has been removed ($E=0$) triggers hazardous empty-workspace impacts.

**Competing explanations.** Failure under occlusion is a symptom, not a diagnosis. Five competing mechanisms could explain observed failures: (i) *geometric occlusion* (blocked line-of-sight), (ii) *sensor noise and depth dropouts* (structured-light RGB-D holes), (iii) *cost-blind viewpoint scheduling* (excessive arm slewing ignoring GPU + joint power), (iv) *absent-target hallucination* (no calibrated stopping rule when $E=0$), and (v) *mechanical kinematic limits* (object width exceeding gripper jaw clearance). Our pilot isolates (i)–(iv) while documenting (v) as an explicit physical failure boundary.

**Scientific abstraction.** Abstracted from cups and tables, the underlying CS problem is **Energy-Bounded Sequential Bayesian Experimental Design under Partial Observability**: a mobile sensing agent with viewpoints $c_t \in \mathcal{C}$ selects measurements sequentially under coupled electromechanical and compute costs while deciding whether to act (grasp) or abstain (safe abort) under uncertainty about latent target presence $E \in \{0,1\}$.

**Evidence from literature.** Recent 2025–2026 active-grasping methods—ZeroGrasp (Iwase et al., CVPR 2025), VISO-Grasp (Shi et al., IROS 2025), GraspView (Wang et al., 2025), ActiveGrasp (Lei et al., CVPR 2026), and DiNBV-Grasp (Xie et al., ECCV 2026)—improve multi-view disocclusion via shape completion, vision-language priors, or volumetric uncertainty. However, publisher-verified review reveals two persistent gaps: (1) they are **energy-blind**, ignoring coupled GPU inference energy and real rigid-body joint-actuation energy, and (2) they lack **distribution-free finite-sample safety guarantees** when targets are absent, unlike Split Conformal Risk Control (Angelopoulos et al., ICLR 2024) and language-level abstention (KnowNo, Ren et al., CoRL 2023).

**GO / REFINE / STOP decision.** Auditing our legacy Stage-1 prototype (v4.1, single occluder, ManiSkill 3) exposed four methodological flaws: synthetic proxy torque formulas, trivial single-box parity between our world model (`95.0%`) and a shallow MLP (`95.3%`), an uncalibrated `<0.03` visibility abort heuristic, and inflated episode-level $t$-tests. Applying the course evidence-judgment framework, we executed **REFINE → GO**: we upgraded the simulator to dual-occluder clutter with real SAPIEN joint forces + live NVML GPU metering, added a real-sensor RGB-D validation track (BOP YCB-Video), replaced heuristic stopping with Split Conformal Risk Control, and froze a narrowed, testable pilot question.

---

## 2. Hypothesis and AI-enabled mechanism

**Falsifiable prediction.** *If a physics-informed recurrent ensemble world model (**PI-CLAW**, $X$) fuses online 3D voxel ray-visibility priors with epistemic uncertainty and Split Conformal existence calibration inside a cost-bounded viewpoint gate ($Y$), then under multi-occluder RGB-D clutter and missing-target stress ($C$), the robot reduces coupled GPU + joint energy by $\ge 25\%$ relative to exhaustive scanning without losing grasp success and bounds absent-target unsafe grasps at $\le \delta = 5\%$ ($Z$)—while failing predictably when geometric shift violates calibration exchangeability or object width exceeds gripper jaw clearance.*

**Three roles of AI for Science.** Distinct from AI used as a research assistant (logged in `supplement/AI_Use_Log.md`), PI-CLAW embeds AI directly inside the scientific decision loop: (1) **AI for Prediction** (forecasting unseen-viewpoint physical visibility and existence posterior from partial RGB-D histories), (2) **AI for Decision** (trading off predicted information gain against measured actuation/compute cost and invoking conformal safe abort), and (3) **AI for Discovery** (isolating when physics priors + recurrence outperform shallow ML or pure geometry and how distribution shift governs conformal safety).

**Inputs, outputs, training budget, and decision rule.** `PICLAWWorldModel` (**252,646 parameters**) ingests noisy RGB-D frames, `CupBoxSegNet` masks, and a persistent $24\times 30\times 12$ ray-carved 3D voxel grid. A 16-D physics-informed ray-visibility/shadow vector $\phi_{\text{3D}}(c)$ is fused with visual embeddings inside a $M=5$ GRU ensemble trained on 240 disjoint scenes. At step $t \le 4$, PI-CLAW selects:
$$c_{t+1}^* = \arg\max_{c \notin \mathcal{V}_t} \Big[\hat{\mu}_{\text{vis}}(c) + \beta \hat{\sigma}_{\text{vis}}(c) - \alpha_t \hat{t}(c) - \alpha_e \hat{E}(c)\Big]$$
with frozen weights $(\beta=0.35, \alpha_t=0.08, \alpha_e=0.0022)$ and real coupled energy $E_{\text{total}} = \sum E_{\text{gpu}} + \int (P_{\text{idle}} + \sum |\tau_j \dot{q}_j|/\eta_{\text{drive}} + R_w \sum \tau_j^2)\,dt$. Under **Split Conformal Safe-Abort (Theorem 1)**, calibrated on $n_{\text{cal}}$ disjoint absent scenes via non-conformity score $s_i = \max(\hat{p}_{\text{exist},i}, \hat{v}_i)$ and threshold $\hat{\lambda} = s_{(\lceil(n_{\text{cal}}+1)(1-\delta)\rceil)}$, aborting when $s_{\text{test}} \le \hat{\lambda}$ proves $\Pr(\text{Unsafe Grasp} \mid E=0) \le \delta$ under exchangeability.

**Non-AI alternatives, matched controls, and novelty.** We compare against 5 non-AI baselines (`A_Direct`, `B_AlwaysTop`, `C_RandomView`, `D_GeomRayNBV` pure 3D ray-casting, `I_Exhaustive_GateOFF`), a shallow ML control (`F_MLP_CostGate`), uncertainty-only/greedy planners (`E_UncertNBV`, `G_GreedyNBV`), and 10 single-component matched mechanism-off controls (`wo_Phys3D_Prior`, `wo_GRU_Recurrence`, `wo_Ensemble_M1`, `wo_UCB_Beta0`, `wo_Energy_Term`, `wo_Time_Term`, `wo_Adaptive3D_Grasp`, `wo_Ortho_Retry`, `VisOnly_Abort`). Relative to VISO-Grasp (IROS 2025) and ActiveGrasp (CVPR 2026), PI-CLAW uniquely combines a lightweight 252K-parameter physics-informed GRU ensemble with real coupled NVML+torque energy gating and finite-sample conformal absent-target safety.

---

## 3. Predeclared pilot protocol

**Scenarios and stress conditions.**
- **S1 (Primary Paired Benchmark):** ManiSkill 3 / SAPIEN 7-DoF Franka Panda, dual occluders (`box_1`, `box_2`), 5 seen YCB objects, 3 occlusion strata, 3 mm depth noise, 8 views, $T_{\max}=4$, 5 held-out seeds × 60 scenes = 300 eps/method (2,700 paired episodes across 9 methods).
- **S2 (Zero-Shot Unseen OOD Stress):** 5 strictly unseen YCB objects (`006_mustard_bottle`, `004_sugar_box`, `024_bowl`, `025_mug`, `007_tuna_fish_can`), seed 777 ($n=75$/method).
- **S3 (Depth-Noise Stress):** $\sigma_d \in \{0, 3, 6, 10\}\,\text{mm}$ ($n=30$/level).
- **S4 (Absent-Target Shift & Recovery Stress):** $n=150$ absent scenes comparing stale pre-shift $\hat{\lambda}=0.0004$ vs. 60-trial post-shift recalibrated $\hat{\lambda}=0.0131$, plus $n=60$ present scenes verifying false abort.
- **S5 (Real-Sensor Stress — BOP YCB-Video):** 12 real Asus Xtion Pro Live scenes (`000048`–`000059`, 900 real 640×480 RGB-D frames, 3–6 distractors, genuine `8.4%–31.0%` [mean `17.4%`] missing-depth dropouts), strict 3-fold scene-disjoint CV ($n=110$ present, $n=144$ absent), live local NVIDIA RTX 3050 NVML telemetry.

**Split hygiene & model boundaries.** Strictly disjoint seeds: SegNet train (`1000–1359`)/val (`1360–1449`), WM train (`2000–2239`), conformal cal (`n_cal=60` sim; `24`/fold real), held-out test (`42, 107, 256, 512, 999`). Identical traces across methods; zero future-view leakage. **Boundaries:** ManiSkill 3 models rigid-body contact without liquid sloshing or glass refraction; BOP YCB-Video validates real sensor optics, depth dropouts, live hardware NVML energy, and conformal safety, but replays pre-recorded camera trajectories with an analytical arm-slew model rather than closed-loop physical gripper contact.

---

## 4. Results and evidence

### Evidence (Observed Quantitative Findings)
1. **Primary paired benchmark (S1, 2,700 episodes):** Held-out SegNet achieved `0.9872` target IoU and `0.9986` box IoU. `H_PICLAW_Ours` achieved **`94.0 ± 5.0%` lift SR**, `0.0%` collisions, `0.0%` false aborts, `3.14 s`, and **`239.2 J`** (`2.7 J` NVML GPU + `236.5 J` SAPIEN arm) — matching/exceeding `I_Exhaustive_GateOFF` (`93.3%`) while saving **`31.5%` real energy** ($p=1.23\times 10^{-7}$, $d_z=-37.4$) and **`32.6%` time** ($p=8.20\times 10^{-8}$), and beating `B_AlwaysTop` by `+9.0 pp` ($p=0.0063$). On clean simulated seen scenes, `D_GeomRayNBV` (`95.0%`) and `F_MLP_CostGate` (`95.3%`) achieved statistically indistinguishable SR ($p>0.37$).
2. **Mechanism checks:** Offline world-model accuracy in sim (`PICLAW_Full` $R^2=0.889$, Brier `0.0075`) beats `NoPhys3D` (`0.781`), `NoGRU` (`0.774`), `M1` (`0.868`), `SimpleMLP` (`0.706`), and pure geometry (`0.411`). Online single-component ablations ($n=60$/variant) show `Full_PICLAW = 95.0%` SR with every removed component degrading SR (`-6.7 pp` w/o Adaptive 3D Grasp; `-3.3 pp` w/o Phys3D / GRU / Ensemble / Energy; `-1.7 pp` w/o UCB / Time / Ortho). Depth-noise stress holds `96.7%` SR at `0/3/6 mm` and `93.3%` (`0.0%` collision) at `10 mm`.
3. **Stress tests, real-sensor validation & failures (S2, S4, S5):**
   - *Unseen OOD (S2):* `H_PICLAW_Ours` leads at `38.7%` SR (`66.7%` bowl/mug, `33.3%` mustard, `26.7%` tuna), but **fails (`0.0%`) on `004_sugar_box`**.
   - *Conformal Shift-and-Recovery (S4):* After a `box_2` clearance fix, stale pre-shift $\hat{\lambda}=0.0004$ violated exchangeability (`44.0%` abort, `32.7%` coll., `163.9 J`). 60-trial post-shift recalibration ($\hat{\lambda}=0.0131$, zero retraining) restored **`98.0%` Safe Abort** (95% CI `[94.3%, 99.3%]`, `2.0% ≤ 4.92%` bound), `1.3%` collision, **`52.4 J`** (lowest energy), and **`0.0%` false abort** on $n=60$ present scenes (`93.3%` SR).
   - *Real BOP YCB-Video (S5, live RTX 3050 NVML):* Under `17.4%` real missing-depth dropouts, pure geometry collapses (**$R^2=-0.934$**) and `SimpleMLP` collapses (**$R^2=0.270$**, Brier `0.1291`), whereas `PICLAW_Full` attains **$R^2=0.939$** (Brier `0.0077`). On $n=144$ real absent trials, PI-CLAW verifies Theorem 1 with **`98.6%` Safe Abort** (`1.4% ≤ 5.0%`, `0.9%` false abort) at **`191.1 J`** (`-94.6%` vs. Exhaustive `3,534.6 J`, `-73.1%` vs. `Greedy+VisAbort` `710.6 J`; live RTX 3050 NVML GPU = `2.62 J`), and lifts occluded disocclusion SR by `+45.4 pp` (`18.2% → 63.6%`) at lowest active energy (`349.4 J`).

### Interpretation and Alternative Explanations
- **Why `GeomRayNBV` and `SimpleMLP` matched SR on S1 but collapsed on S5:** Clean simulated depth lacks structured-light holes, allowing memoryless rules to perform well on 2-box clutter; real Asus Xtion depth dropouts (`17.4%`) and 3–6 distractors break pure geometry and MLPs, isolating why fused 3D physics + recurrent GRU state is required for calibrated real-sensor uncertainty and low-energy early abort.
- **Alternative explanation for `004_sugar_box` (`0.0%` SR):** Its `90 mm` wide axis exceeds the Franka Panda's `80 mm` jaw clearance — a kinematic limit outside active perception.
- **Alternative explanation for S4 shift:** Confirms Split Conformal Risk Control's theoretical exchangeability boundary — guarantees fail under uncalibrated layout shifts and recover rapidly via lightweight 60-trial recalibration.

---

## 5. Scientific claim and transfer

**Bounded claim.** Within ManiSkill 3 dual-occluder simulation and real Asus Xtion Pro Live BOP YCB-Video clutter, fusing a 3D ray-visibility prior with a 252K-parameter GRU ensemble and Split Conformal Risk Control reduces coupled energy by `31.5%` (sim) to `94.6%` (real absent targets) vs. exhaustive scanning while keeping absent-target unsafe-grasp risk $\le 5\%$ when calibration exchangeability holds. We do **not** claim physical arm deployment or transparent-glass handling yet.

**Cross-domain transfer hypothesis (not yet proved).** The transferable mechanism is *physics-grounded cost-bounded active information gathering with distribution-free conformal abstention*: relevant to Self-Driving Wet-Labs (occluded reagent racks), warehouse bin-picking, and surgical/orbital inspection, though domain differences (refractive glassware, liquid sloshing, deformable tissue) require domain-specific validation.

**Revised PhD research plan.** (1) Second-domain optical+tactile transparent-vial SDL pilot; (2) Online Adaptive Conformal Inference (ACI) to track non-stationary layout shifts without offline recalibration pauses; (3) Physical 7-DoF manipulator deployment with Neural Architecture Search (NAS) for sub-5 ms edge active perception.

---

## Team Contributions

| Team Member | Student ID | Primary Responsibility & Concrete Deliverables |
| :--- | :--- | :--- |
| **Abdullah Al Rakib (杜广志)** | `202651200012` | Team Lead: problem abstraction, `PICLAWWorldModel` & `physics_3d.py`, Split Conformal Theorem 1, real BOP YCB-Video validation (`real_ycbv_experiment.py`), Seed-42 & shift-recovery diagnosis, final report synthesis. |
| **Riaz** | `202651200015` | ManiSkill 3 `HiddenCupLab-v5` dual-occluder environment (`env_maniskill.py`), 5 non-AI baselines, multi-seed Colab L4 execution (2,700 paired episodes) & raw seed JSON/CSV verification. |
| **Sewwandi** | `202651200005` | Verified 2015–2026 literature evidence matrix (`Reading_Notes_and_References.md`, IROS 2025 / CVPR 2026 metadata audit), Stage-1→Stage-2 **GO / REFINE / STOP** analysis & AI4S cross-domain transfer framing. |
| **Kashmeri** | `202651200016` | Offline world-model & 10 online single-component controlled ablations, depth-noise & Pareto sweeps, paired seed-level statistics ($t$-tests, Wilcoxon, Cohen's $d_z$, Wilson 95% CI) & failure-mode audit. |
| **Bichi** | `202651200014` | Live NVML GPU + SAPIEN rigid-body energy metering validation (`energy_meter.py`), core unit tests (`TEST_RESULTS.txt`), 7 publication figures (`plotting.py`), 8-slide capstone presentation & peer-review checklist. |

---

## Supplement (Separate Files)
- **Runnable code:** `src/`, `notebooks/Hidden_CUP_v5_AI4Science_Colab.ipynb`
- **Raw CSVs (6 files, 2,700 paired episodes + real YCB-Video):** `supplement/raw_csv/`
- **Frozen seeds, config & unit tests:** `supplement/seeds_and_config.json`, `supplement/TEST_RESULTS.txt`
- **Process, teamwork & literature logs:** `supplement/AI_Use_Log.md`, `supplement/Team_Contributions.md`, `supplement/Reading_Notes_and_References.md`, `supplement/Peer_Review_Checklist.md`
- **Extended IEEE manuscript & 8-slide deck:** `report/Hidden_CUP_Class_Project_Report_IEEE.pdf`, `presentation/Hidden_CUP_Capstone_8Slides_v5.pptx`
