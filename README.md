# The Hidden CUP Problem — PI-CLAW (`v7.1`)

**Physics-Informed Cost-Bounded Active Perception and Conformal Safe-Abort for Occluded Robotic Manipulation in Autonomous Scientific Workspaces**

[![Locked Model](https://img.shields.io/badge/model-v7.1%20(locked%20final)-0E7C7B)](#version-progression--key-results)
[![Unit Tests](https://img.shields.io/badge/unit%20tests-11%2F11%20PASS-brightgreen)](#quick-verification)
[![Part D Suite](https://img.shields.io/badge/Part%20D-21%2C800%2F21%2C800%20eps-0F1D3A)](#part-d-complete-3-seed-controlled-suite-21800-episodes)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Institution:** School of Computer Science, Nanjing University of Information Science & Technology (NUIST) — PhD Cohort 2026  
**Team:** Abdullah Al Rakib (*Du Guangzhi*, `202651200012`, Lead) · Riaz (`202651200015`) · Sewwandi (`202651200005`) · Kashmeri (`202651200016`) · Bichi (`202651200014`)  
**Contact:** `202651200012@nuist.edu.cn`

---

## Architecture Overview (`v7.1`)

![PI-CLAW v7.1 End-to-End Architecture Pipeline](report_v7_1/figures/fig9_piclaw_v7_1_architecture_pipeline.png)

## Headline Progression & Controlled Part D Suite

![PI-CLAW v7.1 Progression and Part D 21,800-Episode Controlled Suite](report_v7_1/figures/fig8_v7_1_partD_controlled_and_progression.png)

---

## Complete Reports & Final Submission Bundle

| Deliverable | Format | Link |
| :--- | :--- | :--- |
| **Complete Broad Course Report** *(20 pp, 9 high-DPI figs, 21 tables, 23 refs)* | PDF / DOCX / TeX | [`PDF`](report_v7_1/Hidden_CUP_v7_1_Complete_Course_Report_Broad.pdf) · [`DOCX`](report_v7_1/Hidden_CUP_v7_1_Complete_Course_Report_Broad.docx) · [`TeX`](report_v7_1/Hidden_CUP_v7_1_Complete_Course_Report_Broad.tex) |
| **IEEE Journal Manuscript** *(6 pp, 0 warnings, 18 refs)* | PDF / TeX | [`PDF`](report_v7_1/Hidden_CUP_v7_1_IEEE_Paper.pdf) · [`TeX`](report_v7_1/Hidden_CUP_v7_1_IEEE_Paper.tex) |
| **Executive Summary** *(exact 4 pp)* | PDF / MD / TeX | [`PDF`](report_v7_1/Hidden_CUP_v7_1_Executive_Summary_4Pages.pdf) · [`MD`](report_v7_1/Hidden_CUP_v7_1_Executive_Summary.md) · [`TeX`](report_v7_1/Hidden_CUP_v7_1_Executive_Summary_4Pages.tex) |
| **Compact Team Report** *(12 pp)* | PDF / DOCX / TeX | [`PDF`](report_v7_1/Hidden_CUP_v7_1_Final_Team_Report.pdf) · [`DOCX`](report_v7_1/Hidden_CUP_v7_1_Final_Team_Report.docx) · [`TeX`](report_v7_1/Hidden_CUP_v7_1_Final_Team_Report.tex) |
| **Capstone Presentation** *(8 slides, 16:9 widescreen)* | PPTX | [`PPTX`](report_v7_1/Hidden_CUP_v7_1_Presentation_8Slides.pptx) |
| **Standalone Submission Bundle** | `01`–`05` map | [`Final_Submission_v7_1/`](Final_Submission_v7_1/) |
| **Complete Verified Results Summary** | Markdown | [`v7/V7_1_COMPLETE_RESULTS_SUMMARY.md`](v7/V7_1_COMPLETE_RESULTS_SUMMARY.md) |
| **EvoLab Part D Raw Statistical Tables** | TXT | [`controlled_tables.txt`](v7/evolab_v7_1_partD/results/controlled_tables.txt) |

---

## Version Progression & Key Results

| Version | Status | Verified Highlights |
| :--- | :--- | :--- |
| **v5** (`v5_legacy/`) | Archived | Initial PI-CLAW framework, 22-page monograph, 8-slide deck, `Final_Submission_For_Teacher/` |
| **v6** (`v6_evolab/results/`) | Baseline Complete | Part B `58.0%` (`0.7%` coll), Stage 4 `PICLAW 69.67%`, Part D `matched 77.1%` / `nooverhead 93.8%`, `stop 78.9%`, Unseen `46.7%`, Real YCB-V `R² = 0.9323` |
| **v7** (`v7/kaggle_outputs/`) | Sensitivity Archive | First v7 pass: Part B `68.7%` (`0.0%` coll), Stage 4 `77.33%`, Unseen `65.3%`, `100%` conformal safe-abort, Real YCB-V `R² = 0.9358` |
| **v7.1** (`v7/`, **locked final**) | **100% COMPLETE** (Parts A–E, `21,800/21,800` Part D, 9 figs) | Stage 4 **`PICLAW 85.67 ± 5.22%`** (`+16.00 pp` vs `v6`, `-2.00 pp` vs 4-view `Exhaustive`, **`-37.31%` energy**, `p=2.52e-14`), Stage 5 **`100.0%` safe-abort (`0.0%` coll, `71.4 J`)**, Stage 6 **`Full 86.0% > wo_Phys3D 75.7%` (`+10.3 pp`)**, Real YCB-V monotonic ladder **`R² = 0.9358`** |
| **v8** (`v8/`) | Pilot Only (archived) | 160-ep live EvoLab pilot: `+1.0 pp` closed-loop vs `v7.1` (`86.7%` vs `85.7%`), `007_tuna_fish_can` still `0%`; `v7.1` remains locked |

### Part D: Complete 3-Seed Controlled Suite (`21,800 / 21,800` Episodes, `0` Duplicates)

- **`matched` (`7,200/7,200`):** Adaptive `PICLAW 83.56%` (`224.5 J`, `0.22%` coll) | Single `PICLAW 84.22%` (`220.2 J`, `0.22%` coll) | `GeomRay 96.67%` | `Greedy 86.22%/85.56%` | `MLP 85.89%/86.22%` | `Random 85.33%/86.00%` | `AlwaysTop 71.33%/69.33%`
- **`nooverhead` (`6,000/6,000`, side views):** **`PICLAW 95.11%`** (`228.8 J`, `0.33%` coll) beats every ablation (`noGRU 94.78%`, `Greedy 94.56%`, `noPhys 94.00%`, `M1 93.67%`, `Random 91.67%`)
- **`stop080` (`3,000/3,000`):** `GeomRay 94.67%` (`255.6 J`) | `Greedy 87.33%` (`256.1 J`) | **`PICLAW 86.00%`** (`249.3 J`, `1.47` moves) | `MLP 85.78%` (`228.2 J`)
- **`cal` (`1,400/1,400`) + `absent` (`4,200/4,200`):** Visibility-gated abort hits **`0.00%` unsafe** everywhere (`0.00%` FA for `GeomRay`/`PICLAW`). Existence-only `PICLAW` hits **`4.44%` unsafe** (`4.33/4.33/4.67%` — **≤ 5.0% on all 3 seeds**, `0.00%` FA, `95.11%` SR) on `side` views and `7.56%` unsafe on `all` views.

---

## Large Data Assets (GitHub Release `v7.1`)

To stay cleanly within Git's 100 MB per-file limit, all code, trained weights (`segnet.pt`, `wm_*.pt`, `mlp_model.pt`), raw CSV/JSON logs, figures, LaTeX, PDFs, DOCX, and PPTX live directly in Git, while the two large binary artifacts are attached to [**Release `v7.1`**](https://github.com/rakibnuist/PI-CLAW-Hidden-CUP/releases/tag/v7.1):

- `wm_data_v7_1.pt` (~1.2 GB) — full `v7.1` world-model dataset tensor
- `ycbv_real_test.tar.gz` (~669 MB) — official real BOP YCB-Video test set (12 Asus Xtion scenes, 900 RGB-D frames)
- `SHA256SUMS.txt` — integrity checksums for all release assets
- `Hidden_CUP_v7_1_Complete_Course_Report_Broad.{pdf,docx}` — one-click course report downloads

Restore all large assets into their exact paths with one command:

```bash
git clone https://github.com/rakibnuist/PI-CLAW-Hidden-CUP.git
cd PI-CLAW-Hidden-CUP
bash scripts/download_release_data.sh
```

---

## Quick Verification

```bash
# Run core + v7.1 regression unit tests (11/11 PASS)
python v7/tests/test_core.py

# Rebuild standard v7.1 LaTeX/PDF/DOCX/PPTX deliverables & submission bundle
python v7/build_v7_1_docs_pipeline.py

# Rebuild 20-page Broad Course Report (PDF + DOCX) & high-DPI fig8/fig9
python v7/build_v7_1_broad_course_report.py
```

---

## Project Layout

```text
PI-CLAW-Hidden-CUP/
├── README.md                              # GitHub landing page, results, and restore instructions
├── LICENSE                                # MIT License
├── .gitignore                             # Excludes wm_data.pt, data/ycbv_real/, caches, LaTeX logs
├── scripts/download_release_data.sh       # 1-command Release v7.1 dataset downloader + SHA-256 check
├── data/README.md                         # Real BOP YCB-Video test set guide
├── notebooks/
│   ├── Hidden_CUP_v5_AI4Science_Colab.ipynb
│   ├── Hidden_CUP_v6_Corrected_Colab.ipynb
│   ├── Hidden_CUP_v7_Fixed_Colab.ipynb    # Locked final v7.1 notebook (11/11 tests PASS)
│   └── Hidden_CUP_v8_Unified_Colab.ipynb  # Archived v8 pilot notebook
├── v7/                                    # Final v7.1 modular codebase & verified outputs
│   ├── V7_1_COMPLETE_RESULTS_SUMMARY.md
│   ├── src/  analysis/  tests/test_core.py
│   ├── build_v7_notebook.py
│   ├── build_v7_1_docs_pipeline.py
│   ├── build_v7_1_broad_course_report.py
│   ├── paper_figures_v7_1/                # High-DPI fig1..fig6, fig8, fig9 (.png & .pdf)
│   ├── evolab_v7_1_partD/results/         # Complete 21,800/21,800 CSVs + controlled_tables.txt
│   ├── kaggle_outputs_v7_1/               # Trained .pt weights, Part B/C JSONs & CSVs
│   ├── kaggle_outputs/                    # Initial v7 sensitivity archive
│   └── v7_real_ycbv_results.json          # Local RTX 3050 real BOP YCB-Video results
├── report_v7_1/                           # Generated v7.1 PDFs, DOCX, PPTX, LaTeX, fig1..fig9
├── Final_Submission_v7_1/                 # Standalone v7.1 submission bundle (01..05 folders)
├── v6_evolab/                             # Archived EvoLab v6 baseline scripts & results
├── v8/                                    # Archived v8 sensitivity pilot code
├── v5_legacy/                             # Archived v5 code, JSONs, and fig7 real RGB-D gallery
├── report/  presentation/  supplement/    # Archived v5 course submission deliverables
├── Requirements/                          # Original course rubric slides
└── Final_Submission_For_Teacher/          # Archived v5 instructor submission bundle
```

---

## Citation

```bibtex
@misc{rakib2026piclaw,
  author       = {Abdullah Al Rakib and Riaz and Sewwandi and Kashmeri and Bichi},
  title        = {PI-CLAW v7.1: Physics-Informed Cost-Bounded Active Perception and Conformal Safe-Abort for Occluded Robotic Manipulation in Autonomous Scientific Workspaces},
  year         = {2026},
  howpublished = {Nanjing University of Information Science \& Technology (NUIST), PhD Seminar Course Project},
  url          = {https://github.com/rakibnuist/PI-CLAW-Hidden-CUP}
}
```
