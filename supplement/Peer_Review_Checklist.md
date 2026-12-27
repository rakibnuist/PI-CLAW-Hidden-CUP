# 5-Minute Peer-Review Checklist (Final Capstone Session)

**Purpose:** Structured guide for our team to evaluate another PhD capstone team's **hypothesis, experimental design, mechanism-off comparison, and calibrated scientific claim** during the 5-minute Q&A / peer-review slot (Course Guidelines & Slide 48–51).

---

## 1. Abstraction & Research Gap (1 min)
- [ ] **Symptom vs. Explanation:** Did the team separate the motivating everyday symptom from competing causal explanations?
- [ ] **GO / REFINE / STOP:** Is their narrowed research question justified by baseline evidence and verified prior literature?
- *Diagnostic question to ask:* *"Which competing explanation did your pilot rule out, and which could not be tested inside your simulator boundary?"*

## 2. AI Mechanism & Novelty (1 min)
- [ ] **AI in the Loop:** Does AI genuinely participate in prediction, decision, or search (rather than only writing conventional code)?
- [ ] **Falsifiability:** Is the hypothesis stated as a testable prediction (*If X changes Y, Z changes under C*) with a clear failure condition?
- *Diagnostic question to ask:* *"What specific capability does your learned component add that a fixed heuristic or non-AI rule with equal tuning budget could not achieve?"*

## 3. Fair Design & Mechanism-Off Control (1.5 min)
- [ ] **Split Hygiene:** Were training, development/tuning, and held-out test seeds strictly disjoint, with zero future-data leakage?
- [ ] **Matched Controls:** Did they compare against (a) strong non-AI baselines AND (b) a matched mechanism-off control on identical traces?
- [ ] **Stress Test:** Did they evaluate under a stress or distribution-shift condition?
- *Diagnostic question to ask:* *"How do you know the observed gain comes from the AI mechanism itself rather than extra tuning, extra compute, or a heuristic wrapper?"*

## 4. Evidence, Variability & Calibrated Claim (1.5 min)
- [ ] **Statistical Rigor:** Are paired seed-level differences, variability (SD / 95% CI), and negative/failure cases reported transparently?
- [ ] **Evidence vs. Interpretation:** Does the final claim stay strictly inside the simulator/dataset boundary without overselling real-world deployment?
- [ ] **Transfer Hypothesis:** Did they propose a concrete second-domain experiment without claiming cross-domain transfer is already proved?
- *Diagnostic question to ask:* *"Under what concrete shift or physical constraint does your method break, and what single next experiment would test whether the mechanism transfers?"*

---

## Constructive Peer-Review Summary Template (Fill During Session)
- **Reviewed Team / Topic:** ______________________________
- **Strongest Scientific Element:** ______________________________
- **Key Methodological Question / Potential Confound:** ______________________________
- **One Actionable Suggestion to Strengthen the Revised Plan:** ______________________________
