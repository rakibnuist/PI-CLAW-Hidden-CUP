"""Compiles report/Hidden_CUP_Class_Project_Report.md (with all 7 embedded 300-DPI figures
and verified Stage-1/2/3 tables) into a publication-grade PDF: report/Hidden_CUP_Class_Project_Report.pdf."""

from __future__ import annotations

import os
import re
import markdown
from weasyprint import HTML

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MD_PATH = os.path.join(ROOT, "report", "Hidden_CUP_Class_Project_Report.md")
PDF_PATH = os.path.join(ROOT, "report", "Hidden_CUP_Class_Project_Report.pdf")


def clean_tex_math(txt: str) -> str:
    def _fmt_math(s: str) -> str:
        reps = [
            (r"\\operatorname\{clip\}", "clip"),
            (r"\\operatorname\{Quantile\}", "Quantile"),
            (r"\\mathrm\{SE\}\(3\)", "SE(3)"),
            (r"\\mathrm\{GRUCell\}", "GRUCell"),
            (r"\\mathcal\{O\}", "O"), (r"\\mathcal\{C\}", "C"), (r"\\mathcal\{V\}", "V"),
            (r"\\mathcal\{H\}", "H"), (r"\\mathcal\{D\}", "D"), (r"\\mathbb\{R\}", "ℝ"),
            (r"\\mathbf\{K\}", "<b>K</b>"), (r"\\mathbf\{T\}", "<b>T</b>"), (r"\\mathbf\{g\}", "<b>g</b>"),
            (r"\\mathbf\{r\}", "<b>r</b>"), (r"\\mathbf\{z\}", "<b>z</b>"), (r"\\mathbf\{e\}", "<b>e</b>"),
            (r"\\mathbf\{h\}", "<b>h</b>"),
            (r"\\texttt\{([^}]+)\}", r"<code>\1</code>"),
            (r"\\text\{([^}]+)\}", r"\1"),
            (r"\\hat\{([^}]+)\}", r"\1&#770;"),
            (r"\\dot\{([^}]+)\}", r"\1&#775;"),
            (r"\\Delta", "Δ"), (r"\\delta", "δ"), (r"\\lambda", "λ"), (r"\\sigma", "σ"),
            (r"\\Sigma", "Σ"), (r"\\tau", "τ"), (r"\\rho", "ρ"), (r"\\alpha", "α"),
            (r"\\beta", "β"), (r"\\eta", "η"), (r"\\phi", "φ"),
            (r"\\pm", "±"), (r"\\le", "≤"), (r"\\ge", "≥"), (r"\\times", "×"),
            (r"\\cdot", "·"), (r"\\to", "→"), (r"\\in", "∈"), (r"\\setminus", "∖"),
            (r"\\cup", "∪"), (r"\\sum", "∑"), (r"\\int", "∫"), (r"\\dots", "…"),
            (r"\\square", "□"), (r"\\Pr", "Pr"), (r"\\arg\\max", "argmax"),
            (r"\\max", "max"), (r"\\min", "min"),
            (r"\\left", ""), (r"\\right", ""), (r"\\!", ""), (r"\\,", " "),
            (r"\\;", " "), (r"\\qquad", "   "), (r"\\quad", "  "),
            (r"\\underbrace\{([^}]+)\}_\{([^}]+)\}", r"\1 [\2]"),
            (r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)"),
            (r"\\lceil", "⌈"), (r"\\rceil", "⌉"), (r"\\lfloor", "⌊"), (r"\\rfloor", "⌋"),
            (r"_\{([^}]+)\}", r"<sub>\1</sub>"),
            (r"\^\{([^}]+)\}", r"<sup>\1</sup>"),
            (r"_([A-Za-z0-9])", r"<sub>\1</sub>"),
            (r"\^([A-Za-z0-9])", r"<sup>\1</sup>"),
            (r"\{", ""), (r"\}", ""),
        ]
        for pat, rep in reps:
            s = re.sub(pat, rep, s)
        return s

    txt = re.sub(r"\$\$(.+?)\$\$", lambda m: f'<div class="eq">{_fmt_math(m.group(1).strip())}</div>', txt, flags=re.DOTALL)
    txt = re.sub(r"\$([^$\n]+?)\$", lambda m: f'<span class="im">{_fmt_math(m.group(1).strip())}</span>', txt)
    return txt


def main():
    md_text = open(MD_PATH, encoding="utf-8").read()

    mermaid_html = """
<div style="border:1.5px solid #1565C0; border-radius:8px; padding:10px 14px; background:#F5F9FF; margin:12px 0; font-size:8.8pt; text-align:center;">
  <b>PI-CLAW Closed-Loop Architecture:</b><br/>
  Noisy RGB-D (RealSense / Xtion) + <b>K</b>, <b>T</b><sub>c</sub> &rarr;
  <b>Stage 1:</b> CupBoxSegNet &rarr;
  <b>Stage 2:</b> Persistent 3D Voxel Ray Prior (<b>g</b><sub>phys</sub> &in; &Ropf;<sup>16</sup>) &rarr;
  <b>Stage 3:</b> 6-ch CNN + Phys3D + GRU + M=5 Ensemble + p&#770;<sub>exist</sub> &rarr;
  <b>Stage 4:</b> UCB-VoI Cost Gate &amp; Split Conformal Safe-Abort (p&#770;<sub>exist</sub> &le; &lambda;&#770;)
  &rarr; <i>[Physical Slew Loop | Adaptive 3D Grasp | Provably Safe Abort]</i>
</div>
"""
    md_text = re.sub(r"```mermaid.*?```", mermaid_html, md_text, flags=re.DOTALL)
    md_clean = clean_tex_math(md_text)
    body_html = markdown.markdown(md_clean, extensions=["tables", "fenced_code"])

    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  @page {{
    size: A4;
    margin: 1.65cm 1.55cm 1.75cm 1.55cm;
    @bottom-center {{ content: "PI-CLAW (NUIST Graduate Research Report) — Page " counter(page) " / " counter(pages); font-size: 8pt; color: #546E7A; }}
  }}
  body {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.2pt; line-height: 1.44; color: #1A202C; }}
  h1 {{ font-size: 15pt; color: #0D47A1; border-bottom: 2px solid #0D47A1; padding-bottom: 6px; margin-top: 0; line-height: 1.25; }}
  h2 {{ font-size: 12pt; color: #1565C0; margin-top: 15px; border-bottom: 1px solid #CFD8DC; padding-bottom: 3px; page-break-after: avoid; }}
  h3 {{ font-size: 10.4pt; color: #263238; margin-top: 12px; page-break-after: avoid; }}
  h4 {{ font-size: 9.5pt; color: #37474F; margin-top: 9px; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 11px 0; font-size: 7.7pt; page-break-inside: avoid; }}
  th {{ background: #E3F2FD; color: #0D47A1; font-weight: bold; text-align: left; padding: 4px 4.5px; border: 1px solid #B0BEC5; }}
  td {{ padding: 3.5px 4.5px; border: 1px solid #CFD8DC; }}
  tr:nth-child(even) td {{ background: #FAFAFA; }}
  img {{ display: block; max-width: 100%; max-height: 21cm; width: auto; height: auto; margin: 8px auto 3px auto; border: 1px solid #CFD8DC; border-radius: 4px; page-break-inside: avoid; }}
  p em {{ font-size: 8.3pt; color: #37474F; }}
  blockquote {{ background: #F5F9FF; border-left: 3.5px solid #1565C0; margin: 7px 0; padding: 6px 11px; font-size: 8.6pt; }}
  code {{ background: #ECEFF1; padding: 1px 3px; border-radius: 3px; font-size: 8.1pt; font-family: "DejaVu Sans Mono", monospace; }}
  .eq {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 5px; padding: 6px 10px; margin: 7px 0; text-align: center; font-family: "DejaVu Serif", Georgia, serif; font-size: 9.2pt; }}
  .im {{ font-family: "DejaVu Serif", Georgia, serif; }}
  hr {{ border: none; border-top: 1px solid #CFD8DC; margin: 12px 0; }}
</style></head><body>{body_html}</body></html>"""

    HTML(string=full_html, base_url=os.path.join(ROOT, "report")).write_pdf(PDF_PATH)
    print(f"Compiled PDF: {PDF_PATH} ({os.path.getsize(PDF_PATH)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
