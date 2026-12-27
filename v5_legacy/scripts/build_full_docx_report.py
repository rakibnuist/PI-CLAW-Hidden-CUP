#!/usr/bin/env python3
"""
Build the complete, bigger Word (.docx) Final Team Project Report for:
Course: Frontiers and Practice in Computer Science (PhD Seminar / Final Team Project)
Topic:  The Hidden CUP Problem — PI-CLAW (v5): Physics-Informed Cost-Bounded Active
        Perception and Conformal Safe-Abort for Occluded Robotic Manipulation

Incorporates EVERY framework, rubric dimension, and slide requirement from
261203ElevatorLab_Final_Project_AI_for_Science_63slides(1).pptx, Project_Guidelines.md,
and Report_Template.md, with all 7 embedded high-resolution figures, 14 styled tables,
formal Theorem 1 proof, AI-Use Transparency Log, Team Contributions, Peer-Review
Checklist, Reproducibility Appendix, and 23 verified references.
"""
import pathlib
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = pathlib.Path("/home/rakib/Desktop/Research/Hidden_CUP_Problem")
FIGS = ROOT / "paper_figures_v5"
OUT_DOCX = ROOT / "report" / "Hidden_CUP_Final_Team_Project_Report_Full.docx"

# Color palette (hex + RGB)
HEX_NAVY = "0F1D3A"
HEX_TEAL = "0E7C7B"
HEX_TEAL_BG = "EBF7F7"
HEX_AMBER = "B45F06"
HEX_AMBER_BG = "FEF7E8"
HEX_CRIMSON = "A51E26"
HEX_CRIMSON_BG = "FDF0F1"
HEX_SLATE_BG = "F4F7FB"
HEX_ROW_ALT = "F5F8FC"
HEX_BORDER = "CBD5E1"

RGB_NAVY = RGBColor(15, 29, 58)
RGB_TEAL = RGBColor(14, 124, 123)
RGB_DARK = RGBColor(26, 36, 54)
RGB_MUTED = RGBColor(90, 102, 122)
RGB_CRIMSON = RGBColor(165, 30, 38)
RGB_AMBER = RGBColor(180, 95, 6)
RGB_WHITE = RGBColor(255, 255, 255)


def set_cell_shading(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=HEX_BORDER, sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_to_run(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_callout(doc, title, paragraphs, accent_hex=HEX_TEAL, bg_hex=HEX_TEAL_BG, title_rgb=RGB_NAVY):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.7)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.7)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=180, right=150)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(title)
    r0.bold = True
    r0.font.size = Pt(10.5)
    r0.font.color.rgb = title_rgb
    for idx, text in enumerate(paragraphs):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(3 if idx < len(paragraphs) - 1 else 0)
        p.paragraph_format.line_spacing = 1.15
        if isinstance(text, tuple):
            rb = p.add_run(text[0] + " ")
            rb.bold = True
            rb.font.size = Pt(9.8)
            rb.font.color.rgb = RGB_NAVY
            rr = p.add_run(text[1])
            rr.font.size = Pt(9.8)
            rr.font.color.rgb = RGB_DARK
        else:
            rr = p.add_run(text)
            rr.font.size = Pt(9.8)
            rr.font.color.rgb = RGB_DARK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_heading_bar(doc, text, level=1):
    if level == 1:
        p = doc.add_heading(text, level=1)
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        for r in p.runs:
            r.font.name = "Calibri"
            r.font.size = Pt(15)
            r.font.bold = True
            r.font.color.rgb = RGB_NAVY
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="{HEX_TEAL}"/></w:pBdr>')
        p._p.get_or_add_pPr().append(pBdr)
        return p
    elif level == 2:
        p = doc.add_heading(text, level=2)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        for r in p.runs:
            r.font.name = "Calibri"
            r.font.size = Pt(12.2)
            r.font.bold = True
            r.font.color.rgb = RGB_TEAL
        return p
    else:
        p = doc.add_heading(text, level=3)
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        for r in p.runs:
            r.font.name = "Calibri"
            r.font.size = Pt(10.8)
            r.font.bold = True
            r.font.color.rgb = RGB_NAVY
        return p


def add_body(doc, text, bold_prefix=None, space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rb = p.add_run(bold_prefix + " ")
        rb.bold = True
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = RGB_NAVY
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGB_DARK
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix + " ")
        rb.bold = True
        rb.font.size = Pt(10.2)
        rb.font.color.rgb = RGB_NAVY
    r = p.add_run(text)
    r.font.size = Pt(10.2)
    r.font.color.rgb = RGB_DARK
    return p


def add_equation(doc, eq_text, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(eq_text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGB_NAVY
    if label:
        rl = p.add_run(f"      ({label})")
        rl.font.size = Pt(9.5)
        rl.font.color.rgb = RGB_MUTED


def add_styled_table(doc, caption, headers, rows, col_widths=None, highlight_rows=None, font_pt=8.8):
    highlight_rows = highlight_rows or {}
    pc = doc.add_paragraph()
    pc.paragraph_format.space_before = Pt(6)
    pc.paragraph_format.space_after = Pt(3)
    pc.paragraph_format.keep_with_next = True
    rc = pc.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = RGB_NAVY

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Header row (repeat across pages)
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGB_WHITE

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg = highlight_rows.get(i, HEX_ROW_ALT if i % 2 == 1 else None)
        is_hl = i in highlight_rows
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(str(val))
            r.font.size = Pt(font_pt)
            if j == 0 or is_hl:
                r.bold = (j == 0 or bg == HEX_TEAL_BG)
            r.font.color.rgb = RGB_CRIMSON if bg == HEX_CRIMSON_BG and j > 0 else RGB_DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_figure(doc, img_path, caption, width_in=6.55):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pc.paragraph_format.space_before = Pt(1)
    pc.paragraph_format.space_after = Pt(8)
    pc.paragraph_format.line_spacing = 1.12
    parts = caption.split(":", 1)
    r0 = pc.add_run(parts[0] + ":")
    r0.bold = True
    r0.font.size = Pt(9.2)
    r0.font.color.rgb = RGB_NAVY
    if len(parts) > 1:
        r1 = pc.add_run(parts[1])
        r1.font.size = Pt(9.2)
        r1.font.color.rgb = RGB_MUTED


def build_docx():
    doc = Document()

    # Page setup: A4 / Letter balanced 0.85 in margins (6.8 in content width)
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        sec.different_first_page_header_footer = True

        # Header (pages 2+)
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("Frontiers and Practice in Computer Science  |  PhD Seminar Final Team Project  |  The Hidden CUP Problem (PI-CLAW v5)")
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = RGB_MUTED

        # Footer (pages 2+)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        fr1 = fp.add_run("NUIST Team: Rakib · Riaz · Sewwandi · Kashmeri · Bichi          Page ")
        fr1.font.size = Pt(8.5)
        fr1.font.color.rgb = RGB_MUTED
        fr2 = fp.add_run()
        fr2.font.size = Pt(8.5)
        fr2.bold = True
        fr2.font.color.rgb = RGB_NAVY
        add_page_number_to_run(fr2)

    # Default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGB_DARK

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(10)
    p_inst.paragraph_format.space_after = Pt(2)
    r = p_inst.add_run("NANJING UNIVERSITY OF INFORMATION SCIENCE & TECHNOLOGY (NUIST)")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGB_TEAL

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_after = Pt(12)
    r = p_course.add_run("Course: Frontiers and Practice in Computer Science  |  PhD Seminar / Final Team Project (AI for Science)")
    r.font.size = Pt(10.2)
    r.font.color.rgb = RGB_MUTED

    # Title Banner Box
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    bcell.width = Inches(6.8)
    set_cell_shading(bcell, HEX_NAVY)
    set_cell_margins(bcell, top=220, bottom=220, left=220, right=220)
    bp0 = bcell.paragraphs[0]
    bp0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp0.paragraph_format.space_after = Pt(6)
    br0 = bp0.add_run("FROM EVERYDAY PROBLEMS TO SCIENTIFIC DISCOVERY — FINAL TEAM PROJECT")
    br0.bold = True
    br0.font.size = Pt(9.5)
    br0.font.color.rgb = RGBColor(134, 224, 220)

    bp1 = bcell.add_paragraph()
    bp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp1.paragraph_format.space_after = Pt(6)
    br1 = bp1.add_run("The Hidden CUP Problem")
    br1.bold = True
    br1.font.size = Pt(24)
    br1.font.color.rgb = RGB_WHITE

    bp2 = bcell.add_paragraph()
    bp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp2.paragraph_format.space_after = Pt(4)
    br2 = bp2.add_run("PI-CLAW: Physics-Informed Cost-Bounded Active Perception and Conformal Safe-Abort for Occluded Robotic Manipulation in Autonomous Scientific Workspaces")
    br2.font.size = Pt(13)
    br2.font.color.rgb = RGBColor(225, 236, 250)

    bp3 = bcell.add_paragraph()
    bp3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp3.paragraph_format.space_after = Pt(0)
    br3 = bp3.add_run("Complete Final Team Project Report (Version 5.0 — ManiSkill 3 Physics Simulation, Conformal Shift-and-Recovery & Real-Sensor BOP YCB-Video Validation)")
    br3.italic = True
    br3.font.size = Pt(9.5)
    br3.font.color.rgb = RGBColor(180, 200, 225)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Team Roster Table on Cover
    add_styled_table(
        doc,
        "Final Team Project Roster (School of Computer Science, NUIST — Cohort 2026)",
        ["Team Member", "Student ID", "Assigned Role in Team Project"],
        [
            ["Abdullah Al Rakib (Du Guangzhi)", "202651200012", "Team Lead — Abstraction, PI-CLAW World Model, Conformal Theory & Real-Sensor Validation"],
            ["Riaz", "202651200015", "ManiSkill 3 Environment, Non-AI Baselines, Multi-Seed Colab Execution & Raw Logs"],
            ["Sewwandi", "202651200005", "Verified Literature Review, GO / REFINE / STOP Analysis & Cross-Domain Transfer Framing"],
            ["Kashmeri", "202651200016", "Controlled Ablations, Stress Sweeps, Paired Seed-Level Statistics & Failure Analysis"],
            ["Bichi", "202651200014", "NVML + SAPIEN Energy Metering, Unit Testing, Figures, 8-Slide Deck & Peer-Review Prep"],
        ],
        col_widths=[2.1, 1.2, 3.5],
        font_pt=8.8,
    )

    add_callout(
        doc,
        "Executive Summary (Complete 100-Point Rubric Overview)",
        [
            "This report presents our complete Final Team Project for the PhD Seminar course 'Frontiers and Practice in Computer Science' (From Everyday Problems to Scientific Discovery / AI for Science). Following every stage of the course pathway—Agentic AI (capability -> failure -> gap), AI for Science (GO / REFINE / STOP), World Models & Embodied AI (hypothesis -> AI mechanism -> novelty -> contribution -> pilot), Credible Scientific Evidence (predeclared controls, mechanism-off ablations, stress tests, raw CSVs), and Revised Team Plan (calibrated claims & cross-domain transfer limits)—we investigate occluded robotic manipulation under energy and safety constraints.",
            ("Key Empirical Findings:", "Across 2,700 paired ManiSkill 3 dual-occluder episodes (5 independent seeds x 9 methods), our 252,646-parameter physics-informed recurrent ensemble world model (PI-CLAW) achieves 94.0 ± 5.0% lift success with 0.0% collisions while reducing real coupled GPU + SAPIEN joint-actuation energy by 31.5% (p = 1.23e-7) and time by 32.6% versus exhaustive scanning. Under geometric layout shift (S4), stale calibration fails (44.0% safe abort) and 60-trial Split Conformal recalibration (zero retraining) restores 98.0% safe abort (2.0% <= 4.92% Theorem 1 bound) at 52.4 J with 0.0% false abort. On the real-sensor BOP YCB-Video test set (12 real Asus Xtion Pro Live scenes, 900 frames with 17.4% real missing-depth dropouts, live RTX 3050 NVML telemetry), pure 3D geometry collapses (R^2 = -0.934) and shallow MLPs collapse (R^2 = 0.270), whereas PI-CLAW holds R^2 = 0.939 and verifies Theorem 1 at 98.6% safe abort (1.4% <= 5.0%) and 191.1 J (-94.6% energy vs. exhaustive)."),
        ],
        accent_hex=HEX_TEAL,
        bg_hex=HEX_TEAL_BG,
    )

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(4)
    rm = p_meta.add_run("Submission Package: Complete Word (.docx) & PDF Reports  |  Runnable Code  |  6 Raw CSVs (2,700+ Episodes)  |  Frozen Seeds & Config  |  AI-Use Log  |  Team Contributions  |  8-Slide Presentation  |  5-Minute Peer-Review Sheet")
    rm.font.size = Pt(8.5)
    rm.font.color.rgb = RGB_MUTED

    doc.add_page_break()

    # =========================================================================
    # SECTION 1: MOTIVATION, OBSERVATION, ABSTRACTION & COURSE PATHWAY
    # =========================================================================
    add_heading_bar(doc, "1. Observation, Abstraction, Competing Explanations, and Research Gap", level=1)

    add_heading_bar(doc, "1.1 Motivating Everyday Observation (A Symptom, Not Yet a Diagnosis)", level=2)
    add_body(
        doc,
        "In everyday kitchens, warehouses, and high-throughput Self-Driving Laboratories (SDLs), autonomous robotic manipulators routinely fail when asked to retrieve a target vessel (such as a ceramic cup, reagent bottle, or chemical beaker) hidden behind foreground objects. Three operational failures appear repeatedly: (1) reaching blindly from an obstructed initial viewpoint causes collisions with foreground obstacles (<20% grasp success); (2) exhaustively moving the 7-DoF arm across every candidate camera angle wastes substantial electromechanical torque energy, idle power, and cycle time; and (3) when the requested vessel has actually been removed (absent target, E = 0), conventional active planners keep searching and still attempt to grasp empty space—smashing into occluders over 50% of the time.",
    )
    add_body(
        doc,
        "Following the core principle emphasized in the course lectures ('A complaint is not a diagnosis; observe, abstract, and investigate'), we treat high failure rates under occlusion strictly as a motivating symptom rather than assuming any single algorithm is at fault.",
    )

    add_heading_bar(doc, "1.2 Separating the Symptom from Five Competing Explanations", level=2)
    add_styled_table(
        doc,
        "Table 1.1: Five Competing Causal Explanations for Occluded Manipulation Failure",
        ["Competing Explanation", "Underlying Mechanism", "How Isolated / Tested in Our Team Pilot"],
        [
            ["1. Geometric Occlusion", "Foreground boxes physically block line-of-sight from the wrist camera's default view.", "Tested across 3 occlusion strata (low / moderate / high) comparing A_Direct vs. active multi-view policies (S1)."],
            ["2. Sensor Noise & Real Depth Dropouts", "Structured-light RGB-D sensors exhibit Gaussian noise and 8.4%–31.0% missing-depth holes on specular/angled surfaces.", "Tested via 0–10 mm depth-noise sweep (S3) and 900 real Asus Xtion Pro Live frames on BOP YCB-Video (S5)."],
            ["3. Cost-Blind Viewpoint Scheduling", "Traditional NBV planners optimize visual coverage while ignoring coupled GPU and 7-DoF motor actuation energy.", "Isolated by comparing Exhaustive & GreedyNBV against cost-gated PI-CLAW and wo_Energy_Term (S1, S5)."],
            ["4. Absent-Target Hallucination (E = 0)", "Planners assume target presence (E = 1) and lack distribution-free stopping rules when targets are missing.", "Isolated via n = 150 missing-target sim trials (S4) and n = 144 real cluttered absent trials (S5) with Theorem 1."],
            ["5. Mechanical Kinematic Limits", "Object width physically exceeds gripper jaw clearance even after full visual disocclusion.", "Documented transparently in S2 unseen OOD via 004_sugar_box (90 mm wide vs. 80 mm Franka Panda jaw limit)."],
        ],
        col_widths=[1.65, 2.55, 2.6],
    )

    add_heading_bar(doc, "1.3 One Problem, Four Levels of Contribution & Engineering vs. Doctoral Inquiry", level=2)
    add_body(
        doc,
        "Per Slides 7–8 and 14–19 of the course specification, the difference between engineering innovation and doctoral scientific inquiry lies not in the degree title or simply getting a 'better number,' but in the type of knowledge contribution established. Table 1.2 positions our team project explicitly across these dimensions.",
    )
    add_styled_table(
        doc,
        "Table 1.2: Positioning The Hidden CUP Problem Across Contribution Levels & Engineering vs. Scientific Inquiry",
        ["Dimension", "Engineering Innovation", "Doctoral / AI-for-Science Inquiry (Our Team's Target)"],
        [
            ["Starting Point", "Practical problem: occluded grasping fails too often; build a better grasping pipeline.", "Potential knowledge gap: when and why do energy-blind or memoryless active planners fail under clutter, real depth holes, and absent targets?"],
            ["Objective", "Maximize lift success rate on a single tabletop benchmark.", "Discover how 3D physics priors, recurrent epistemic tracking, coupled energy costs, and conformal calibration interact—and where each breaks."],
            ["Methodology", "Plug a larger neural network or VLM into an existing NBV loop and tune thresholds.", "Design a lightweight 252K-param physics-informed world model + Split Conformal Risk Control (Theorem 1) with matched mechanism-off controls."],
            ["Experiments", "Compare proposed system against one weak baseline on clean simulated scenes.", "Run paired multi-seed sim benchmarks (2,700 eps), 10 single-component ablations, noise/OOD/shift stress tests, and real Asus Xtion RGB-D clutter."],
            ["Outcome & Scope", "A better cup-grasping demo on one simulator.", "Bounded scientific evidence explaining when physics+recurrence beats pure geometry/MLP, how shift breaks conformal bounds, and what may transfer."],
        ],
        col_widths=[1.2, 2.5, 3.1],
    )

    add_heading_bar(doc, "1.4 General CS Abstraction and Narrowing Among Four Candidate Lenses", level=2)
    add_callout(
        doc,
        "General Computer Science Abstraction (Transferable Computational Structure)",
        [
            "Abstracting away the tabletop cup and Franka Panda arm yields: Energy-Bounded Sequential Bayesian Experimental Design under Partial Observability and Asymmetric Safety Risk.",
            ("Resources:", "8 reachable mobile camera viewpoints c_t (budget T_max <= 4 moves) with coupled hardware GPU + 7-DoF motor torque costs."),
            ("Stochastic Latent State:", "Unobserved target visibility across unvisited viewpoints v(c) and binary target presence E in {0, 1}."),
            ("Decisions & Competing Objectives:", "At each step, choose whether to (a) move the sensor to gather information, (b) commit to grasping, or (c) invoke Safe Abort—balancing grasp success, cycle time, real energy (J), collision avoidance, and absent-target risk bound delta = 5%."),
        ],
    )
    add_body(
        doc,
        "Analogous to the four candidate lenses in Slide 10 (Scheduling & Balance, Priority & Fairness, Multi-Agent Coordination, Uncertainty & Adaptation), our team narrowed one concrete, measurable lens supported by literature and baseline evidence: Uncertainty, Energy-Bounded Information Gathering, and Distribution-Shift Adaptation—specifically asking: 'When does fusing a 3D physics prior with a recurrent ensemble world model and conformal risk calibration improve energy-safety efficiency over non-AI rules and shallow ML, and under what shifts or physical limits does it fail?'",
    )

    add_heading_bar(doc, "1.5 Complete 5-Stage Semester Research Pathway", level=2)
    add_styled_table(
        doc,
        "Table 1.3: Mapping Our Team Project Across All Five Stages of the Course Research Pathway",
        ["Course Stage", "Course Framework", "How Executed by Our Team on Hidden CUP (v5 PI-CLAW)"],
        [
            ["Stage 1: Agentic AI", "Capability -> Failure -> Gap", "Audited our legacy Stage-1 v4.1 notebooks (5 seeds, 8 methods); uncovered 4 flaws (proxy torque, 1-box MLP parity, <0.03 abort backdoor, episode t-tests) & verified 2015–2026 literature."],
            ["Stage 2: AI for Science", "GO / REFINE / STOP Decision", "Executed REFINE -> GO: upgraded to dual-occluder clutter, real SAPIEN joint forces + live NVML GPU, Split Conformal Risk Control, and real BOP YCB-Video sensor validation."],
            ["Stage 3: World Models & Embodied AI", "Hypothesis -> Method -> Novelty -> Contribution -> Pilot", "Formulated falsifiable hypothesis (If X->Y->Z under C); built 252K-param PICLAWWorldModel (5-GRU + 16-D 3D voxel prior) with AI directly in the prediction & decision loop."],
            ["Stage 4: Credible Scientific Evidence", "Predeclared Protocol, Controls, Stress & Raw Data", "Froze disjoint train/val/cal/test splits; ran 2,700 paired ManiSkill 3 episodes, 10 mechanism-off controls, 4 stress tests (OOD, noise, shift, real Xtion RGB-D), exported 6 raw CSVs."],
            ["Stage 5: Revised Plan & Claim", "Evidence Audit -> Calibrated Claim -> Transfer & Next Experiments", "Separated direct evidence from interpretation; kept all failures (004_sugar_box, pre-shift 44.0% drop); bounded claim strictly to model limits; proposed second-domain SDL transfer pilot."],
        ],
        col_widths=[1.4, 1.7, 3.7],
    )

    # =========================================================================
    # SECTION 2: LITERATURE AUDIT & GO / REFINE / STOP DECISION
    # =========================================================================
    add_heading_bar(doc, "2. Verified Literature Audit ('Read Like a Researcher') and GO / REFINE / STOP Decision", level=1)

    add_heading_bar(doc, "2.1 Stage-1 Prototype Forensic Audit (Capability -> Failure -> Gap)", level=2)
    add_body(
        doc,
        "Before committing to our final mechanism, we conducted a forensic audit of our earlier Stage-1 ManiSkill 3 prototype (Hidden_CUP_Q2_Final_v4p1, 8 methods, 5 seeds, n = 300/method). Although v4.1 achieved 95.0 ± 3.3% lift success and 21.9% proxy energy savings, inspecting the code and statistics exposed four fatal weaknesses: (1) arm energy used a synthetic linear proxy (2.1 |dq|) instead of physics-engine torques; (2) under trivial single-box occlusion, our world model (95.0%) merely tied a shallow MLP (95.3%); (3) safe abort relied on an ad-hoc visibility < 0.03 backdoor without statistical guarantees or fair baseline abort controls; and (4) episode-level t-tests inflated statistical significance while fixed grasp heights failed on tall unseen objects (30.0% SR).",
    )

    add_heading_bar(doc, "2.2 Publisher-Verified Literature Evidence Matrix (Slide 47 Framework)", level=2)
    add_body(
        doc,
        "Following Slide 46–47 ('Verify bibliographic details and claims against publisher records before citing; extract evidence rather than just summarizing the method'), our team audited every key reference directly against arXiv and conference records—catching and correcting an earlier slide error that mislabeled VISO-Grasp as an 'ICRA 2025 Workshop' paper when it was published at IROS 2025 (arXiv:2503.12609), and verifying ActiveGrasp at CVPR 2026 (arXiv:2511.12795).",
    )
    add_styled_table(
        doc,
        "Table 2.1: Structured Literature Evidence Matrix (Question, Method, Evidence, and Limitations)",
        ["Reference (Verified)", "Research Question & Method", "What Evidence Establishes", "Remaining Gap Exploited"],
        [
            ["ZeroGrasp (Iwase et al., CVPR 2025)", "Single-view 3D shape completion for zero-shot occluded grasping vs. Contact-GraspNet.", "Improves single-view grasp SR under partial occlusion when shape priors match.", "Cannot verify absent targets (E=0) behind full occlusion; ignores active energy cost."],
            ["VISO-Grasp (Shi et al., IROS 2025)", "Vision-language spatial priors + object-centric 6-DoF active NBV vs. geometric NBV.", "Higher occluded grasp SR in dense clutter than fixed-view and pure geometry.", "Heavy VLM GPU overhead; energy-blind; lacks distribution-free absent-target abort."],
            ["GraspView (Wang et al., 2025) & ActiveGrasp (Lei et al., CVPR 2026)", "Graspability-aware NBV and calibrated energy-based volumetric uncertainty.", "Fewer viewpoints needed to reach graspable 6-DoF poses in tabletop clutter.", "No coupled real GPU + joint-torque metering; no finite-sample conformal safety bound."],
            ["DiNBV-Grasp (Xie et al., ECCV 2026) & GCNGrasp-VP (IROS 2026)", "Distance-aware generative/graph active viewpoint selection.", "Strong multi-view disocclusion efficiency across cluttered objects.", "Assumes target exists (E=1); high inference cost; no calibrated abstention rule."],
            ["Conformal Risk Control (Angelopoulos et al., ICLR 2024)", "Distribution-free monotone risk calibration over n_cal exchangeable points.", "Proves exact finite-sample expected risk <= delta without distributional assumptions.", "Breaks under distribution shift unless recalibrated—directly tested in our S4 shift study."],
            ["KnowNo (Ren et al., CoRL 2023)", "Split conformal abstention ('asking for help') for LLM robot planners.", "Statistical guarantees over discrete language action choice sets.", "Operates on discrete language tokens, not continuous 3D RGB-D active perception."],
            ["ManiSkill3 (2024) & BOP / YCB-Video (2018)", "GPU-parallel SAPIEN rigid-body simulation & real Asus Xtion RGB-D clutter.", "Reproducible physics (sim) & authentic structured-light depth noise (real).", "Sim lacks real 17.4% depth holes; real datasets lack closed-loop arm friction—motivating our dual sim+real pilot."],
            ["Self-Driving Labs (Veeramani/Fu/Sulaiman/Wang, 2026)", "Robotic glassware handling in wet-labs and power-limited orbital labs.", "Documents occluded vessels, absent-vial hazards, and energy/throughput bottlenecks.", "Motivates lightweight, energy-bounded, statistically safe active perception."],
        ],
        col_widths=[1.45, 1.75, 1.75, 1.85],
        font_pt=8.2,
    )

    add_heading_bar(doc, "2.3 Explicit Stage-2 Research Decision: GO / REFINE / STOP", level=2)
    add_callout(
        doc,
        "Evidence-Based Decision: REFINE -> GO (Justified Below)",
        [
            ("Why NOT STOP:", "Our verified literature matrix confirms a clear, unanswered scientific gap: no prior active-grasping framework simultaneously optimizes coupled hardware NVML + rigid-body torque energy and proves finite-sample conformal safety when targets are absent."),
            ("Why REFINE before GO:", "Our Stage-1 v4.1 audit showed that synthetic torque proxies, single-box clutter, and uncalibrated <0.03 abort rules could not produce credible doctoral evidence."),
            ("What We Refined & Froze (GO):", "(1) Dual-occluder clutter in ManiSkill 3, (2) real SAPIEN articulation joint forces + live NVML GPU metering, (3) Split Conformal Risk Control (Theorem 1) + fair VisAbort baseline controls, (4) seed-level paired statistics, and (5) a second validation track on real physical RGB-D data (BOP YCB-Video). Remaining uncertainty: absence of a physical Franka Panda robot arm—explicitly bounded in Sections 4 and 7."),
        ],
        accent_hex=HEX_AMBER,
        bg_hex=HEX_AMBER_BG,
        title_rgb=RGB_AMBER,
    )

    # =========================================================================
    # SECTION 3: HYPOTHESIS, AI ROLES & PI-CLAW MECHANISM
    # =========================================================================
    add_heading_bar(doc, "3. Falsifiable Hypothesis, AI-for-Science Roles, and PI-CLAW Mechanism", level=1)

    add_heading_bar(doc, "3.1 Worked 7-Step Scientific Research Chain & Falsifiable Hypothesis", level=2)
    add_body(
        doc,
        "Following Slides 17–18 and 30, our entire investigation follows a single transparent causal chain: (1) Practical Problem: occluded vessels cause collisions, wasted scanning energy, or empty-bench crashes; (2) Scientific Abstraction: energy-bounded sequential Bayesian experimental design under partial observability; (3) Verified Gap: existing active grasping is energy-blind and lacks conformal absent-target safety; (4) Falsifiable Hypothesis (below); (5) Original AI Mechanism: PI-CLAW (252K-parameter physics-informed GRU ensemble + Split Conformal Safe-Abort); (6) Scientific Validation: paired 5-seed sim, 10 mechanism-off controls, 4 stress tests incl. real Asus Xtion RGB-D; (7) Intended Contribution: bounded evidence showing when physics-informed recurrence beats pure geometry/shallow ML and how distribution shift governs conformal safety.",
    )
    add_callout(
        doc,
        "Falsifiable Hypothesis (If AI Capability X Changes Decision Y, Outcome Z Changes Under Condition C)",
        [
            "If a 252,646-parameter physics-informed recurrent ensemble world model (PI-CLAW, X) fuses online 3D voxel ray-visibility priors with epistemic uncertainty and Split Conformal existence calibration inside a cost-bounded viewpoint gate (Y), then under multi-occluder RGB-D clutter, real sensor depth dropouts, and missing-target stress (C):",
            ("Z1 (Energy Efficiency):", "Coupled GPU + joint-actuation energy drops by >= 25% relative to exhaustive scanning without sacrificing grasp success;"),
            ("Z2 (Real-Sensor Superiority):", "Fused 3D-physics + GRU recurrence preserves predictive calibration (R^2, Brier) when real 17.4% missing-depth holes break pure 3D geometry and memoryless MLPs;"),
            ("Z3 (Conformal Safety & Predictable Failure):", "Absent-target unsafe grasps stay <= delta = 5% under exchangeability—failing predictably whenever uncalibrated layout shift breaks exchangeability or object geometry exceeds gripper jaw width."),
        ],
    )

    add_heading_bar(doc, "3.2 Two Roles of AI, Three Roles of AI for Science & Positioning Among Seven AI Approaches", level=2)
    add_body(
        doc,
        "Per Slides 21, 34, 61, and 63, using an LLM to write conventional rules does NOT satisfy the core AI requirement. We strictly separate Role A (AI as Research Assistant—logged transparently in Section 6.2 and supplement/AI_Use_Log.md) from Role B (AI as Scientific Method—PI-CLAW directly driving active-perception decisions inside the control loop). Among the seven technical AI approaches in Slide 61 (Machine Learning, Deep Learning, RL, World Models, AI-Guided Search, Federated Learning, Multi-Agent RL), our problem specifically motivates an Action-Conditioned Physics-Informed World Model paired with Conformal Decision Calibration:",
    )
    add_styled_table(
        doc,
        "Table 3.1: How PI-CLAW Satisfies All Three Roles of AI for Science (Course Slide 63)",
        ["AI-for-Science Role", "Core Question", "Concrete Implementation in PI-CLAW (v5)"],
        [
            ["1. AI for Prediction", "What will happen if we move to viewpoint c?", "PICLAWWorldModel (252,646 params, M=5 GRU ensemble + 16-D 3D voxel ray prior) forecasts unseen-viewpoint physical visibility (mu_vis, sigma_vis) and existence posterior p_exist from partial RGB-D histories."],
            ["2. AI for Decision", "Which viewpoint should we inspect next—or should we grasp or safely abort?", "Cost-bounded UCB utility gate trades predicted visibility + epistemic gain against measured NVML GPU + SAPIEN joint-force energy; Split Conformal Risk Control triggers provably safe abort when s_test <= lambda_hat."],
            ["3. AI for Discovery", "What new scientific knowledge can we obtain?", "10 controlled mechanism-off ablations + real Asus Xtion stress tests discover exactly when physics+recurrence matters (real 17.4% depth holes) vs. when clean sim hides baseline fragility, and quantify conformal shift-and-recovery."],
        ],
        col_widths=[1.5, 1.8, 3.5],
    )

    add_heading_bar(doc, "3.3 Mathematical Formulation of PI-CLAW (Inputs, Outputs, Budget & Decision Rule)", level=2)
    add_bullet(doc, "1. Distance-Invariant Physical Visible Area:", "Replaces camera-distance-biased pixel counts by projecting segmented target pixels (from CupBoxSegNet, Ronneberger et al. 2015) into metric workspace area:")
    add_equation(doc, "v(I_t, D_t) = clip( (1 / A_ref) * Sum_{(u,v) in M_obj} [ D_t(u,v)^2 / (f_x * f_y) ],  0,  1 )", "1")

    add_bullet(doc, "2. Persistent 3D Voxel Ray-Carving & 16-D Physics Prior:", "Valid depth points are back-projected into a persistent 24 x 30 x 12 3D occupancy grid (0.02 m voxels) updated online via Bresenham ray-carving. Casting structured rays from each candidate viewpoint c in {0..7} produces a 16-D physics feature vector phi_3D(c) encoding ray transmittance, shadow-volume disocclusion, unknown frontier gain, and occluder clearance.")

    add_bullet(doc, "3. 252,646-Parameter Recurrent Ensemble World Model:", "PICLAWWorldModel combines M = 5 independently trained GRU ensemble members (Cho et al. 2014; Lakshminarayanan et al. 2017) trained on 240 disjoint ManiSkill 3 scenes (or 8 scenes/fold in real BOP YCB-Video). Each member updates latent belief h_t^(m) = GRU_m(h_{t-1}^(m), x_t) from current visual features + phi_3D and predicts all 8 viewpoints' visibility and target existence probability, yielding ensemble mean mu_vis(c), epistemic uncertainty sigma_vis(c), and existence posterior p_exist.")

    add_bullet(doc, "4. Coupled Hardware-Grounded Energy Accounting:", "Integrates real NVIDIA hardware GPU millijoule readings (pynvml) with real SAPIEN rigid-body joint forces tau_j, joint velocities q_dot_j, idle baseline power P_idle = 55 W, harmonic-drive efficiency eta_drive = 0.72, and copper winding I^2R Joule loss R_w = 0.012 W/(N*m)^2:")
    add_equation(doc, "E_total = Sum_k E_gpu^(k) + Integral_0^T [ P_idle + Sum_{j=1}^7 (|tau_j * q_dot_j| / eta_drive) + R_w * Sum_{j=1}^7 tau_j^2 ] dt", "2")

    add_bullet(doc, "5. Cost-Bounded UCB Viewpoint Gate (Frozen Weights):", "When observed visibility < tau_vis = 0.42 and safe abort is not triggered, PI-CLAW selects the next unvisited viewpoint c* minimizing net energy-time cost per expected disocclusion gain (frozen beta = 0.35, alpha_t = 0.08, alpha_e = 0.0022):")
    add_equation(doc, "c_{t+1}* = argmax_{c not in V_t} [ mu_vis(c) + 0.35 * sigma_vis(c) - 0.08 * t_hat(c) - 0.0022 * E_hat(c) ]", "3")

    add_bullet(doc, "6. Geometry-Aware Adaptive Multi-View 3D Grasp Synthesis:", "Fuses back-projected target point clouds across visited views with a +2.2 cm oblique ray-direction surface-to-centroid offset (discovered during Seed-42 forensic debugging) to synthesize collision-free grasps across diverse object heights.")

    add_styled_table(
        doc,
        "Table 3.2: World Model Architecture & Matched Controlled Ablation Parameter Budget",
        ["Model Variant", "Parameters", "Controlled Comparison Role"],
        [
            ["PICLAWWorldModel (Full)", "252,646", "Full AI-enabled method: 16-D 3D Voxel Ray Prior + 5-Member GRU Ensemble + Existence Head."],
            ["Ablation_NoPhys3D", "236,006", "Matched mechanism-off control removing the 16-D 3D ray-visibility/shadow prior."],
            ["Ablation_NoGRU", "174,438", "Matched mechanism-off control replacing recurrent GRU state with memoryless projection."],
            ["Ablation_M1 (M = 1)", "214,754", "Matched single-model control removing Deep Ensemble epistemic uncertainty."],
            ["SimpleMLP_Baseline", "38,409", "Shallow non-recurrent ML control without 3D voxel fusion."],
            ["Real3D_VoxelRayPrior", "0 (Non-AI)", "Pure analytical 3D voxel ray-casting prior with zero learned parameters."],
        ],
        col_widths=[1.8, 1.1, 3.9],
        highlight_rows={0: HEX_TEAL_BG},
    )

    add_heading_bar(doc, "3.4 Split Conformal Risk-Controlled Safe-Abort (Theorem 1 & Shift Corollary)", level=2)
    add_body(
        doc,
        "On a strictly disjoint calibration set D_cal of n_cal absent-target episodes (E = 0), define the conservative non-conformity score s_i = max(p_exist(H_i), v_obs(H_i)) in [0, 1]. Given target maximum unsafe-grasp risk delta = 0.05, compute the finite-sample conformal quantile threshold lambda_hat = s_{(ceil((n_cal + 1)(1 - delta)))}. At deployment, PI-CLAW executes Safe Abort whenever s_test <= lambda_hat.",
    )
    add_callout(
        doc,
        "Theorem 1 (Finite-Sample Conformal Absent-Target Safety Guarantee — Angelopoulos et al., ICLR 2024)",
        [
            "If calibration episodes D_cal and a new absent-target test episode H_test (E = 0) are exchangeable draws from the deployment distribution, then grasping if and only if s_test > lambda_hat satisfies:",
            "Pr(Unsafe Grasp | E = 0) = Pr(s_test > lambda_hat | E = 0) <= floor((n_cal + 1) * delta) / (n_cal + 1) <= delta.",
            ("Proof Sketch:", "By exchangeability of (s_1, ..., s_{n_cal}, s_test), the rank of s_test among the n_cal + 1 scores is uniform on {1, ..., n_cal + 1}. Exceeding the k = ceil((n_cal + 1)(1 - delta)) order statistic occurs only if s_test lands in the top floor((n_cal + 1) * delta) ranks. For n_cal = 60 (ManiSkill 3) and delta = 0.05, the exact bound is 3/61 = 4.92%; for n_cal = 24 (each BOP YCB-Video fold), the bound is 1/25 = 4.00%."),
            ("Shift Corollary (Failure Boundary):", "If workspace geometry shifts after calibration so exchangeability breaks, Theorem 1 no longer holds automatically—yet collecting n_cal = 60 fresh empty-bench scalar scores restores the exact guarantee with ZERO neural-network retraining."),
        ],
    )

    add_heading_bar(doc, "3.5 Closest Prior Work and Specific Novelty", level=2)
    add_body(
        doc,
        "Compared directly with VISO-Grasp (IROS 2025) and ActiveGrasp (CVPR 2026), which rely on heavy VLM or volumetric reconstruction pipelines without physical energy accounting or absent-target abstention, PI-CLAW contributes a specific, falsifiable methodological advance: uniting a lightweight 252K-parameter physics-informed GRU ensemble with real coupled NVML + rigid-body torque energy gating and finite-sample Split Conformal absent-target safety, verified across both ManiSkill 3 physics simulation and real Asus Xtion Pro Live RGB-D clutter.",
    )

    # =========================================================================
    # SECTION 4: PREDECLARED PILOT PROTOCOL
    # =========================================================================
    add_heading_bar(doc, "4. Predeclared Pilot Protocol, Matched Controls, and Model Boundaries", level=1)

    add_heading_bar(doc, "4.1 Five Predeclared Scenarios Including Four Stress Conditions", level=2)
    add_styled_table(
        doc,
        "Table 4.1: Predeclared Evaluation Scenarios & Stress Conditions (Identical Traces Across Methods)",
        ["Scenario ID", "Environment & Hardware", "Stress Type", "Scale & Seeds"],
        [
            ["S1: Primary Paired Benchmark", "ManiSkill 3 / SAPIEN 7-DoF Franka Panda (Colab L4, live NVML)", "Dual-occluder clutter (box_1 + box_2), 5 seen objects, 3 strata, 3 mm noise", "5 seeds (42,107,256,512,999) x 60 scenes x 9 methods = 2,700 eps"],
            ["S2: Zero-Shot Unseen OOD", "ManiSkill 3 / SAPIEN (Colab L4)", "5 strictly unseen YCB shapes (bowl, mug, mustard, tuna_can, sugar_box)", "Seed 777: 15 scenes x 5 objects = 75 eps/method (6 methods)"],
            ["S3: Depth-Noise Stress", "ManiSkill 3 / SAPIEN (Colab L4)", "Severe Gaussian depth corruption sigma_d in {0, 3, 6, 10} mm", "Seed 42: 30 scenes x 4 noise levels = 120 eps"],
            ["S4: Absent-Target Shift & Recovery", "ManiSkill 3 / SAPIEN (Colab L4)", "Absent target (E=0): stale pre-shift lambda=0.0004 vs. 60-trial recal lambda=0.0131", "n = 150 absent (5 seeds x 30) + n_cal = 60 + n = 60 present verify"],
            ["S5: Real-Sensor Clutter Stress", "Real BOP YCB-Video (Asus Xtion Pro Live; local RTX 3050 live NVML)", "Real optics, 3–6 distractors, genuine 8.4%–31.0% (mean 17.4%) depth dropouts", "12 scenes (000048–000059), 900 frames; 3-fold scene-disjoint CV (110 present + 144 absent)"],
        ],
        col_widths=[1.35, 1.75, 1.95, 1.75],
        font_pt=8.4,
    )

    add_heading_bar(doc, "4.2 Strict Split Hygiene, Isolation Controls & Predeclared Failure Conditions", level=2)
    add_bullet(doc, "Disjoint Split Protocol (Zero Data Leakage):", "SegNet train (seeds 1000–1359) / val (1360–1449); World Model train (2000–2239); Conformal calibration (n_cal = 60 sim; 24/fold real); Held-out evaluation (42, 107, 256, 512, 999; seed 777; held-out real scenes). All weights and hyperparameters were frozen prior to held-out runs; methods never see unvisited views.")
    add_bullet(doc, "Three-Way Experimental Isolation (Slide 24):", "(A) Five Conventional Non-AI Baselines (A_Direct, B_AlwaysTop, C_RandomView, D_GeomRayNBV pure 3D ray-casting, I_Exhaustive_GateOFF); (B) AI-Enabled Method (H_PICLAW_Ours); (C) Matched Mechanism-Off Controls (10 single-component ablations removing Phys3D, GRU, Ensemble, UCB, Energy, Time, Adaptive3D, Ortho, or CRC + shallow F_MLP_CostGate + fair heuristic VisAbort controls).")
    add_bullet(doc, "Predeclared Metrics & Failure Flags:", "Metrics: physical lift / disocclusion SR (%), coupled energy (J), wall/sim time (s), occluder collision rate (%), safe-abort rate (%) with Wilson 95% CI, false-abort rate (%), and offline world-model R^2 / MAE / ECE / Brier. Failure flags: (F1) SR drops > 2 pp below Exhaustive, (F2) absent-target unsafe grasp exceeds delta = 5%, or (F3) mechanism-off controls match full PI-CLAW across both sim and real sensors.")

    add_heading_bar(doc, "4.3 Explicit Model Boundaries and Assumptions (Slide 37 Discipline)", level=2)
    add_callout(
        doc,
        "Model Boundaries That Constrain All Scientific Claims",
        [
            ("ManiSkill 3 Simulator Boundary:", "Models rigid-body SAPIEN contact dynamics, real joint forces, and synthetic 3–10 mm depth noise, but excludes transparent glass refraction, liquid sloshing, deformable objects, and real actuator thermal drift."),
            ("Real BOP YCB-Video Dataset Boundary:", "Validates authentic Asus Xtion Pro Live optics, genuine 17.4% missing-depth holes, multi-object tabletop clutter, live RTX 3050 NVML GPU energy, and Theorem 1 conformal safety—but replays pre-recorded multi-view camera trajectories with an analytical arm-slew energy model rather than closed-loop physical gripper contact friction."),
        ],
        accent_hex=HEX_CRIMSON,
        bg_hex=HEX_CRIMSON_BG,
        title_rgb=RGB_CRIMSON,
    )

    # =========================================================================
    # SECTION 5: RESULTS AND EVIDENCE
    # =========================================================================
    add_heading_bar(doc, "5. Comprehensive Experimental Results and Visual Evidence", level=1)

    add_heading_bar(doc, "5.1 Main Paired 5-Seed ManiSkill 3 Benchmark (S1 — 2,700 Paired Episodes)", level=2)
    add_body(
        doc,
        "Held-out CupBoxSegNet achieved 0.9872 target IoU and 0.9986 occluder-box IoU. Across 5 independent held-out seeds (Figure 5.1, Tables 5.1–5.2), H_PICLAW_Ours achieves 94.0 ± 5.0% lift SR (87.0% low, 100.0% moderate, 95.0% high), 0.0% occluder collisions, 0.0% false aborts, 3.14 s cycle time, and 239.2 J real coupled energy (2.7 J live NVML GPU + 45.1 J arm slew + 191.4 J grasp). Compared against I_Exhaustive_GateOFF (93.3% SR, 349.1 J, 4.66 s), PI-CLAW achieves higher SR (+0.7 pp, p = 0.587) while cutting real energy by 31.5% (-109.9 J, paired t = -83.6, p = 1.23e-7, Cohen's dz = -37.4) and time by 32.6% (p = 8.20e-8). It outperforms B_AlwaysTop on every single seed (+9.0 pp mean, p = 0.0063) and cuts energy vs. G_GreedyNBV (-4.2%, p = 4.32e-4).",
    )
    add_figure(
        doc,
        FIGS / "fig1_main_9method_benchmark.png",
        "Figure 5.1: Main 9-Method Paired ManiSkill 3 Benchmark (S1, 5 Seeds, 2,700 Episodes). Physical lift SR (%), real simulated time (s), and coupled embodied energy (live NVML GPU + SAPIEN joint forces & copper I^2R).",
    )

    add_styled_table(
        doc,
        "Table 5.1: Main 9-Method Paired Benchmark Aggregate Results (S1, n = 300 Episodes/Method)",
        ["Method", "SR (%)", "Low/Mod/High", "Time (s)", "Total E (J)", "GPU (J)", "Slew (J)", "Grasp (J)", "Moves", "Coll (%)"],
        [
            ["A_Direct", "19.3 ± 12.1", "0 / 5 / 53", "2.83", "196.1", "2.7", "0.0", "193.4", "0.00", "0.0"],
            ["B_AlwaysTop", "85.0 ± 6.7", "73 / 88 / 94", "3.13", "233.6", "2.7", "41.8", "189.1", "1.00", "0.3"],
            ["C_RandomView", "44.7 ± 27.6", "26 / 47 / 61", "3.35", "255.2", "2.8", "60.7", "191.7", "1.41", "0.3"],
            ["D_GeomRayNBV", "95.0 ± 4.3", "89 / 100 / 96", "3.13", "237.8", "2.7", "43.9", "191.2", "0.99", "0.0"],
            ["E_UncertNBV", "84.0 ± 12.3", "76 / 84 / 92", "3.64", "268.7", "2.9", "74.7", "191.1", "1.96", "0.0"],
            ["F_MLP_CostGate", "95.3 ± 2.4", "91 / 99 / 96", "3.14", "237.3", "2.7", "43.5", "191.1", "0.98", "0.0"],
            ["G_GreedyNBV", "93.3 ± 5.0", "86 / 99 / 95", "3.29", "249.6", "2.8", "55.6", "191.2", "1.30", "0.0"],
            ["H_PICLAW_Ours", "94.0 ± 5.0", "87 / 100 / 95", "3.14", "239.2", "2.7", "45.1", "191.4", "0.99", "0.0"],
            ["I_Exhaustive", "93.3 ± 4.3", "87 / 97 / 96", "4.66", "349.1", "4.0", "154.0", "191.1", "4.00", "0.0"],
        ],
        col_widths=[1.15, 0.8, 0.85, 0.55, 0.65, 0.52, 0.58, 0.62, 0.52, 0.56],
        highlight_rows={7: HEX_TEAL_BG},
        font_pt=8.0,
    )

    add_styled_table(
        doc,
        "Table 5.2: Exact Seed-by-Seed Breakdown (Seeds 42, 107, 256, 512, 999) & Paired Tests vs. H_PICLAW_Ours",
        ["Method", "Seed 42", "Seed 107", "Seed 256", "Seed 512", "Seed 999", "Paired dSR (p)", "Paired dEnergy (p, dz)"],
        [
            ["B_AlwaysTop", "76.7% / 228.5J", "81.7% / 228.1J", "88.3% / 227.7J", "85.0% / 227.4J", "93.3% / 227.9J", "+9.0 pp (0.0063*)", "+11.3 J"],
            ["D_GeomRayNBV", "91.7% / 239.2J", "95.0% / 238.2J", "98.3% / 236.9J", "91.7% / 237.4J", "98.3% / 237.3J", "-1.0 pp (0.374)", "+1.4 J (5.6e-4)"],
            ["F_MLP_CostGate", "96.7% / 238.7J", "98.3% / 238.3J", "96.7% / 237.1J", "88.3% / 235.9J", "96.7% / 236.7J", "-1.3 pp (0.587)", "+1.9 J (1.5e-3)"],
            ["G_GreedyNBV", "91.7% / 250.9J", "90.0% / 251.5J", "96.7% / 247.8J", "91.7% / 247.5J", "96.7% / 250.5J", "+0.7 pp (0.374)", "-10.4 J (4.3e-4, -4.8)"],
            ["H_PICLAW_Ours", "91.7% / 240.8J", "90.0% / 239.7J", "98.3% / 238.3J", "91.7% / 238.3J", "98.3% / 239.0J", "Reference", "Reference"],
            ["I_Exhaustive", "91.7% / 348.4J", "93.3% / 351.9J", "96.7% / 347.7J", "88.3% / 344.9J", "96.7% / 352.5J", "+0.7 pp (0.587)", "-109.9 J (1.2e-7, -37.4)"],
        ],
        col_widths=[1.05, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.85],
        highlight_rows={4: HEX_TEAL_BG},
        font_pt=7.7,
    )

    add_heading_bar(doc, "5.2 Controlled Mechanism Checks: Offline World Model & 10 Online Policy Ablations", level=2)
    add_body(
        doc,
        "On clean simulated scenes (S1), D_GeomRayNBV (95.0%) and F_MLP_CostGate (95.3%) achieved statistically indistinguishable SR vs. H_PICLAW_Ours (p > 0.37)—a critical nuance that we investigate directly via offline calibration audits, online single-component mechanism-off ablations, and real-sensor stress tests. Table 5.3 and Figures 5.2–5.3 reveal why every component of PI-CLAW matters.",
    )
    add_figure(
        doc,
        FIGS / "fig3_world_model_ablation_calibration.png",
        "Figure 5.2: Offline World-Model Accuracy & Uncertainty Calibration (ManiSkill 3). PICLAW_Full wins every metric (R^2 = 0.889, MAE = 0.0895, Spearman rho = 0.922, ECE = 0.0085, Existence Brier = 0.0075).",
    )
    add_styled_table(
        doc,
        "Table 5.3: Mechanism Check — Offline World-Model Accuracy (ManiSkill 3 Sim S1 vs. Real BOP YCB-Video S5)",
        ["Model Variant", "Sim MAE", "Sim R^2", "Sim ECE", "Sim Brier", "Real MAE", "Real R^2", "Real ECE", "Real Brier"],
        [
            ["PICLAW_Full (252K)", "0.0895", "0.889", "0.0085", "0.0075", "0.0510", "0.939", "0.0147", "0.0077"],
            ["Ablation_NoPhys3D", "0.1235", "0.781", "0.0156", "0.0088", "0.0617", "0.920", "0.0182", "0.0080"],
            ["Ablation_NoGRU", "0.1322", "0.774", "0.0258", "0.0117", "0.0620", "0.911", "0.0156", "0.0193"],
            ["Ablation_M1 (M = 1)", "0.0970", "0.868", "0.0176", "0.0086", "0.0518", "0.935", "0.0098", "0.0131"],
            ["SimpleMLP_Baseline", "0.1586", "0.706", "0.0440", "0.0352", "0.2255", "0.270", "0.1712", "0.1291"],
            ["Real3D_VoxelRayPrior", "0.2143", "0.411", "0.1580", "—", "0.4983", "-0.934", "0.4399", "—"],
        ],
        col_widths=[1.48, 0.65, 0.65, 0.65, 0.70, 0.65, 0.65, 0.65, 0.72],
        highlight_rows={0: HEX_TEAL_BG, 4: HEX_CRIMSON_BG, 5: HEX_CRIMSON_BG},
        font_pt=8.0,
    )

    add_figure(
        doc,
        FIGS / "fig2_controlled_ablations.png",
        "Figure 5.3: Online Controlled Single-Component Policy Ablations (n = 60 paired scenes/variant). Removing any single component from Full_PICLAW (95.0% SR) degrades lift success by -1.7 to -6.7 pp.",
    )
    add_styled_table(
        doc,
        "Table 5.4: Online Single-Component Policy Ablations (n = 60), Depth-Noise Stress (S3) & Multi-Seed Pareto Sweep",
        ["Online Ablation Variant", "SR (%)", "dSR", "Energy (J)", "Coll", "Stress / Pareto Setting", "SR (%)", "Energy (J)"],
        [
            ["Full_PICLAW", "95.0", "ref.", "236.0", "0.0%", "Noise sigma_d = 0.0 mm (n=30)", "96.7", "235.0"],
            ["wo_Phys3D_Prior", "91.7", "-3.3 pp", "237.3", "0.0%", "Noise sigma_d = 3.0 mm (n=30)", "96.7", "236.0"],
            ["wo_GRU_Recurrence", "91.7", "-3.3 pp", "234.7", "0.0%", "Noise sigma_d = 6.0 mm (n=30)", "96.7", "235.2"],
            ["wo_Ensemble_M1", "91.7", "-3.3 pp", "236.0", "0.0%", "Noise sigma_d = 10.0 mm (n=30)", "93.3", "235.5"],
            ["wo_UCB_Beta0", "93.3", "-1.7 pp", "235.4", "0.0%", "Pareto alpha = 0.0 (3 seeds)", "87.8 ± 20.8", "235.8"],
            ["wo_Energy_Term", "91.7", "-3.3 pp", "236.1", "0.0%", "Pareto alpha = 1.0 (3 seeds)", "87.8 ± 20.8", "235.4"],
            ["wo_Time_Term", "93.3", "-1.7 pp", "235.8", "0.0%", "Pareto alpha = 2.0 (3 seeds)", "88.9 ± 20.8", "235.0"],
            ["wo_Adaptive3D_Grasp", "88.3", "-6.7 pp", "235.4", "1.7%", "Pareto alpha = 4.0 (3 seeds)", "87.8 ± 25.3", "233.9"],
            ["wo_Ortho_Retry", "93.3", "-1.7 pp", "235.9", "0.0%", "Pareto alpha = 6.0 (3 seeds)", "85.6 ± 12.6", "233.7"],
            ["VisOnly_Abort (present)", "95.0", "0.0 pp", "235.7", "0.0%", "All noise levels: 0.0% coll.", "—", "—"],
        ],
        col_widths=[1.4, 0.55, 0.62, 0.68, 0.50, 1.65, 0.78, 0.62],
        highlight_rows={0: HEX_TEAL_BG, 7: HEX_CRIMSON_BG},
        font_pt=8.0,
    )

    add_heading_bar(doc, "5.3 Stress Tests: Zero-Shot Unseen OOD (S2) & Conformal Shift-and-Recovery (S4)", level=2)
    add_figure(
        doc,
        FIGS / "fig5_unseen_noise_pareto.png",
        "Figure 5.4: Zero-Shot 5-Object Unseen OOD (S2), Depth-Noise Sweep (S3), and Multi-Seed Pareto Frontier. PI-CLAW leads unseen OOD (38.7% SR at lowest active energy 239.4 J) and holds 93.3% SR at 10 mm noise.",
    )
    add_styled_table(
        doc,
        "Table 5.5: Zero-Shot Strictly Unseen YCB Objects (S2, Seed 777, n = 75/Method; 15 Scenes/Object)",
        ["Method", "Overall SR", "024_bowl", "025_mug", "006_mustard", "007_tuna", "004_sugar_box*", "Time (s)", "Energy (J)"],
        [
            ["A_Direct", "13.3%", "13.3%", "20.0%", "33.3%", "0.0%", "0.0%", "2.71", "207.0"],
            ["D_GeomRayNBV", "37.3%", "66.7%", "66.7%", "26.7%", "26.7%", "0.0%", "3.18", "248.7"],
            ["F_MLP_CostGate", "34.7%", "53.3%", "46.7%", "40.0%", "33.3%", "0.0%", "3.15", "243.2"],
            ["G_GreedyNBV", "38.7%", "53.3%", "66.7%", "33.3%", "40.0%", "0.0%", "3.21", "251.2"],
            ["H_PICLAW_Ours", "38.7%", "66.7%", "66.7%", "33.3%", "26.7%", "0.0%", "3.07", "239.4"],
            ["I_Exhaustive", "32.0%", "0.0%", "53.3%", "33.3%", "73.3%", "0.0%", "4.62", "350.6"],
        ],
        col_widths=[1.15, 0.72, 0.70, 0.70, 0.80, 0.68, 0.85, 0.58, 0.62],
        highlight_rows={4: HEX_TEAL_BG},
        font_pt=8.0,
    )
    add_body(
        doc,
        "*Explicit Failure Condition Retained (Not Cherry-Picked): Every method scores 0.0% on 004_sugar_box because its 90 mm wide axis physically exceeds the Franka Panda's 80 mm gripper jaw clearance—confirming a mechanical kinematic limit outside visual perception.",
        space_after=6,
    )

    add_figure(
        doc,
        FIGS / "fig4_conformal_safe_abort_stress.png",
        "Figure 5.5: Conformal Shift-and-Recovery Stress Test (S4, n = 150 absent trials). Stale pre-shift calibration (lambda_hat = 0.0004) drops safe abort to 44.0% under layout shift; 60-trial recalibration (lambda_hat = 0.0131, zero weight retraining) restores 98.0% Safe Abort (2.0% <= 4.92% bound) at 52.4 J with 0.0% false abort.",
    )
    add_styled_table(
        doc,
        "Table 5.6: Absent-Target Safety & Conformal Shift-and-Recovery (S4, n = 150 Absent + n = 60 Present Verify)",
        ["Method / Calibration Regime", "Safe Abort", "Wilson 95% CI", "Unsafe Grasp", "Coll (%)", "Time (s)", "Energy (J)"],
        [
            ["D_GeomRayNBV (No Abort)", "0.0%", "[0.0, 2.5]", "100.0%", "54.7%", "4.63", "358.7"],
            ["G_GreedyNBV_NoAbort", "0.0%", "[0.0, 2.5]", "100.0%", "50.0%", "3.20", "257.9"],
            ["I_Exhaustive_GateOFF", "0.0%", "[0.0, 2.5]", "100.0%", "54.0%", "4.45", "348.8"],
            ["F_MLP_VisAbort (Heuristic)", "98.0%", "[94.3, 99.3]", "2.0%", "2.0%", "0.68", "65.1"],
            ["G_GreedyNBV_VisAbort (Heuristic)", "98.7%", "[95.3, 99.6]", "1.3%", "1.3%", "0.53", "53.5"],
            ["H_PICLAW (Pre-Shift Stale lambda=0.0004)", "44.0%", "[36.3, 52.0]", "56.0% (Viol.)", "32.7%", "1.97", "163.9"],
            ["H_PICLAW (Post-Recal lambda=0.0131, CRC)", "98.0%", "[94.3, 99.3]", "2.0% <= 4.92%", "1.3%", "0.51", "52.4"],
            ["Post-Recal Present Verify (n = 60, E = 1)", "—", "False Abort = 0.0%", "Lift SR = 93.3%", "0.0%", "3.14", "237.6"],
        ],
        col_widths=[2.15, 0.72, 0.98, 0.95, 0.65, 0.65, 0.70],
        highlight_rows={5: HEX_CRIMSON_BG, 6: HEX_TEAL_BG},
        font_pt=8.0,
    )

    add_heading_bar(doc, "5.4 Real Physical Sensor Validation: BOP YCB-Video (Asus Xtion Pro Live + Live RTX 3050 NVML)", level=2)
    add_body(
        doc,
        "On all 12 official real BOP YCB-Video test scenes (000048–000059, 900 real 640x480 RGB-D frames with 8.4%–31.0% [mean 17.4%] authentic missing-depth dropouts and 3–6 real tabletop distractors), strict 3-fold scene-disjoint CV reveals the decisive separation between PI-CLAW and non-AI / shallow ML controls (Figures 5.6–5.7, Tables 5.3 & 5.7). Pure 3D geometry collapses to R^2 = -0.934 and SimpleMLP collapses to R^2 = 0.270 (Existence Brier = 0.1291, 16.8x worse than PI-CLAW), whereas PICLAW_Full maintains R^2 = 0.939 (Brier = 0.0077). On n = 144 real cluttered absent trials, PI-CLAW verifies Theorem 1 at 98.6% Safe Abort (1.4% <= 5.0%), 0.9% false abort, and 191.1 J (-94.6% vs. Exhaustive 3,534.6 J; -73.1% vs. GreedyNBV+VisAbort 710.6 J), with live RTX 3050 NVML GPU energy of 2.62 J (2,619 mJ).",
    )
    add_figure(
        doc,
        FIGS / "fig7_real_ycbv_rgbd_gallery.png",
        "Figure 5.6: Real Physical Sensor Gallery (BOP YCB-Video, Asus Xtion Pro Live). Real 640x480 RGB frames, aligned raw depth maps showing authentic missing-depth dropouts (black holes), and cluttered multi-view trajectories across held-out scenes 000048–000059.",
    )
    add_figure(
        doc,
        FIGS / "fig6_real_ycbv_validation.png",
        "Figure 5.7: Real-Sensor Validation Results (S5, BOP YCB-Video, Live RTX 3050 NVML). Under real 17.4% missing-depth holes, pure geometry (R^2 = -0.934) and SimpleMLP (R^2 = 0.270) collapse, while PI-CLAW holds R^2 = 0.939 and verifies Theorem 1 with 98.6% Safe Abort at 191.1 J.",
    )
    add_styled_table(
        doc,
        "Table 5.7: Real-Sensor BOP YCB-Video Active Disocclusion (n = 110) & Cluttered Absent Safety (n = 144)",
        ["Method", "All SR", "Occ SR", "Slew (m)", "Pres. E (J)", "NVML GPU", "Safe Abort", "Unsafe", "Abs. E (J)"],
        [
            ["A_Direct", "75.5%", "18.2%", "0.000", "190.0", "0.00 J", "—", "—", "—"],
            ["B_RandomView", "96.4%", "87.9%", "0.264", "543.9", "0.00 J", "—", "—", "—"],
            ["C_GeomRayNBV", "97.3%", "90.9%", "0.231", "500.3", "0.00 J", "0.0%", "100.0%", "1988.3"],
            ["D_MLP_CostGate (+VisAbort)", "90.0%", "66.7%", "0.092", "341.4", "2.10 J", "100.0%*", "0.0%", "432.3"],
            ["E_GreedyNBV (No / +VisAbort)", "90.9%", "69.7%", "0.203", "465.3", "1.53 J", "0% / 100%*", "100 / 0%", "896 / 711"],
            ["F_PICLAW_Ours (CRC)", "89.1%", "63.6%", "0.102", "349.4", "2.62 J", "98.6%", "1.4% <= 5%", "191.1"],
            ["G_Exhaustive", "98.2%", "93.9%", "1.908", "2913.2", "12.48 J", "0.0%", "100.0%", "3534.6"],
        ],
        col_widths=[1.48, 0.58, 0.60, 0.62, 0.72, 0.68, 0.72, 0.70, 0.70],
        highlight_rows={5: HEX_TEAL_BG},
        font_pt=7.9,
    )

    # =========================================================================
    # SECTION 6: EVIDENCE AUDIT & AI-USE LOG
    # =========================================================================
    add_heading_bar(doc, "6. Evidence Audit: Evidence vs. Interpretation, Failures, and AI-Use Log", level=1)

    add_heading_bar(doc, "6.1 Separating Direct Evidence from Interpretation and Alternative Explanations", level=2)
    add_styled_table(
        doc,
        "Table 6.1: Strict Evidence Audit Separating Observed Measurements from Causal Interpretations (Slide 32)",
        ["Observed Direct Evidence (Raw CSVs)", "Interpretation & Alternative Explanations Checked"],
        [
            ["S1 Sim: PI-CLAW cuts real energy by 31.5% vs. Exhaustive (p = 1.23e-7) at 94.0% SR, but ties GeomRayNBV (95.0%) & SimpleMLP (95.3%) on clean sim SR.", "Alternative explanation confirmed via S5: clean simulated depth lacks real structured-light missing holes, allowing memoryless rules to guess one viable view behind 2 boxes."],
            ["S5 Real Xtion: Pure geometry crashes to R^2 = -0.934 & SimpleMLP drops to R^2 = 0.270 (Brier 0.1291), while PI-CLAW holds R^2 = 0.939 (Brier 0.0077) & aborts at 191.1 J vs. 710.6 J (VisAbort).", "Directly isolates why fusing 3D physics priors with recurrent GRU belief state is required under real 17.4% missing-depth holes and 3–6 tabletop distractors."],
            ["S4 Shift: Stale pre-shift lambda=0.0004 dropped safe abort to 44.0% (32.7% coll.); 60-trial recalibration (lambda=0.0131) restored 98.0% at 52.4 J (0.0% false abort).", "Confirms Theorem 1's theoretical exchangeability boundary (Angelopoulos et al., 2024): static conformal thresholds fail under layout shifts and recover rapidly via lightweight recalibration."],
            ["S2 Unseen: PI-CLAW leads overall unseen SR (38.7%; 66.7% bowl/mug) but scores 0.0% on 004_sugar_box (as do all 6 baselines).", "Visual traces show clean disocclusion; failure is caused by physical jaw clearance (90 mm sugar box > 80 mm Franka Panda gripper opening), not active perception."],
            ["S5 Real Present Disocclusion: PI-CLAW reaches 63.6% occluded SR at 349.4 J (0.102 m slew) vs. GeomRay 90.9% at 500.3 J (0.231 m) and Exhaustive 93.9% at 2913.2 J.", "Demonstrates a genuine Pareto trade-off rather than magic free lunches: our frozen cost weights prioritize aggressive energy conservation on real multi-object scenes."],
        ],
        col_widths=[3.25, 3.55],
        font_pt=8.6,
    )

    add_heading_bar(doc, "6.2 AI-Use Transparency Log & Independent Verification Record (Slide 34)", level=2)
    add_body(
        doc,
        "In strict compliance with Slide 34 ('Document both roles of AI: log prompts, accepted/rejected suggestions, and independent checks'), Table 6.2 summarizes our team's AI-assisted workflow decisions (complete detailed log in supplement/AI_Use_Log.md).",
    )
    add_styled_table(
        doc,
        "Table 6.2: Summary of AI-Use Log (Accepted, Explicitly Rejected, and Independently Verified Actions)",
        ["Project Stage", "AI-Assisted Suggestion / Check", "Team Decision", "Independent Verification Outcome"],
        [
            ["Stage-1 v4.1 Audit", "Flagged synthetic torque proxy, <0.03 abort backdoor, single-box MLP parity, and episode t-tests.", "Accepted", "Verified directly in v4.1 notebooks; replaced with real SAPIEN forces, NVML, CRC Theorem 1 & seed-level paired tests."],
            ["Citation Audit", "Legacy slide cited VISO-Grasp as 'ICRA 2025 Workshop.'", "Rejected legacy label; Corrected", "Checked arXiv:2503.12609 & IEEE/RSJ metadata: confirmed IROS 2025; confirmed ActiveGrasp CVPR 2026."],
            ["S4 Conformal Shift", "Candidate shortcut: hand-tune threshold 0.05 on the 150 test episodes after the 44.0% drop.", "REJECTED (Data Leakage!)", "Refused test-set tuning; implemented strictly disjoint n_cal = 60 recalibration (recalibrate_conformal_v5.py) & kept both pre/post results."],
            ["S2 Unseen OOD", "Candidate shortcut: drop 004_sugar_box to raise unseen SR from 38.7% to 48.3%.", "REJECTED (Cherry-Picking!)", "Retained 004_sugar_box across all tables & CSVs as an honest mechanical jaw-width boundary."],
            ["Code & Metric Audit", "Seed-42 +2.2 cm oblique ray-offset fix, 3-fold real BOP YCB-Video CV, unit tests & CSV exports.", "Accepted & Verified", "Executed tests/test_v5_core.py (ALL PASS in TEST_RESULTS.txt) & cross-checked every report table against raw JSON/CSV logs."],
        ],
        col_widths=[1.2, 2.0, 1.15, 2.45],
        highlight_rows={2: HEX_CRIMSON_BG, 3: HEX_CRIMSON_BG},
        font_pt=8.3,
    )

    # =========================================================================
    # SECTION 7: CALIBRATED CLAIM, TRANSFER LIMITS & REVISED TEAM RESEARCH PLAN
    # =========================================================================
    add_heading_bar(doc, "7. Calibrated Scientific Claim, Cross-Domain Transfer Limits, and Revised Team Research Plan", level=1)

    add_heading_bar(doc, "7.1 Strictly Bounded Scientific Claim", level=2)
    add_callout(
        doc,
        "Calibrated Team Claim (Bounded Strictly Within Verified Evidence)",
        [
            ("What IS Established:", "Within multi-view RGB-D tabletop clutter (ManiSkill 3 dual-occluder rigid-body physics and real Asus Xtion Pro Live BOP YCB-Video scenes), fusing a persistent 3D voxel ray-visibility prior with a lightweight 252,646-parameter recurrent GRU ensemble and Split Conformal Risk Control cuts coupled actuation + GPU energy by 31.5% (sim) to 94.6% (real absent targets) relative to exhaustive scanning while keeping absent-target unsafe-grasp risk <= delta = 5% whenever calibration exchangeability holds."),
            ("What Is NOT Claimed:", "We do NOT claim closed-loop physical robot-arm execution, universal zero-shot grasping across object widths exceeding gripper kinematics, transparent/refractive glassware handling, or proved cross-domain validity without further domain-specific experimentation."),
        ],
    )

    add_heading_bar(doc, "7.2 Cross-Domain Transfer Hypothesis ('Transfer the Mechanism, Not the Cup' — Slide 11)", level=2)
    add_body(
        doc,
        "Generalization is a research hypothesis, not a claim proved by one tabletop benchmark. What may transfer is the underlying computational mechanism—physics-grounded, energy-bounded active information gathering combined with distribution-free conformal abstention—wherever a mobile sensor pays physical energy/time cost per measurement and faces asymmetric false-intervention risk:",
    )
    add_styled_table(
        doc,
        "Table 7.1: Cross-Domain Transfer Hypothesis, Shared Assumptions, and Key Domain Differences",
        ["Target Domain", "Shared Computational Structure", "Critical Domain Differences (Why Transfer Is Not Yet Proved)"],
        [
            ["Self-Driving Wet-Labs (SDLs)", "Occluded reagent vials behind apparatus; coupled robot energy/throughput cost; hazardous missing-vessel collisions.", "Transparent glass refraction breaks structured-light depth; liquid sloshing and chemical splash constraints absent from rigid cups."],
            ["Warehouse Bin-Picking & Logistics", "Cluttered multi-SKU bins; mobile camera/arm slew cost; empty-slot or wrong-item abstention.", "Higher SKU turnover, deformable plastic bags, and dense contact-rich pile shifts requiring continuous online recalibration."],
            ["Surgical Endoscopy & Orbital Robotics", "Power/time-limited active viewpoint steering; strict safety bounds against acting under high epistemic uncertainty.", "Deformable biological tissue (surgery) or microgravity floating dynamics and strict radiation-hardened compute budgets (orbital)."],
        ],
        col_widths=[1.45, 2.55, 2.8],
        font_pt=8.6,
    )

    add_heading_bar(doc, "7.3 Revised Team Research Plan & Proposed Second-Domain Experiment", level=2)
    add_body(
        doc,
        "Based directly on the limitations and failure boundaries discovered in this pilot, our team's revised follow-up plan specifies three concrete next experiments:",
    )
    add_bullet(doc, "1. Second-Domain Transfer Experiment (Transparent-Vial SDL Bench Pilot):", "Test PI-CLAW's active viewpoint gate and conformal abstention on a bench containing transparent/translucent laboratory vials using combined RGB-D + wrist force/tactile sensing, explicitly measuring refractive depth failure versus multimodal fusion.")
    add_bullet(doc, "2. Online Adaptive Conformal Inference (ACI) for Non-Stationary Shifts:", "Replace static split conformal thresholds with online quantile tracking (lambda_{t+1} = lambda_t + gamma * (alpha_t - delta)) so workspace layout shifts auto-recover continuously without pausing for an offline 60-trial recalibration sweep.")
    add_bullet(doc, "3. Physical 7-DoF Manipulator Hardware Validation:", "Deploy the frozen 252K-parameter PI-CLAW model onto a physical 7-DoF Franka Panda arm with external current-clamp motor power logging and full 6-DoF antipodal grasp synthesis (removing the 80 mm top-down jaw bottleneck on wide boxes).")

    # =========================================================================
    # SECTION 8: TEAM CONTRIBUTIONS, PEER REVIEW & REPRODUCIBILITY APPENDIX
    # =========================================================================
    add_heading_bar(doc, "8. Individual Team Contributions, Peer-Review Guide, and Reproducibility Appendix", level=1)

    add_heading_bar(doc, "8.1 Individual Contributions of All Five NUIST Team Members (Slide 48 & 51)", level=2)
    add_styled_table(
        doc,
        "Table 8.1: Detailed Individual Contributions Across Weeks 1 & 2 (All 5 Team Members)",
        ["Team Member (ID)", "Week 1 Contributions (Audit, Literature, Protocol)", "Week 2 Contributions (Build, Test, Freeze, Report & Slides)"],
        [
            ["Abdullah Al Rakib / Du Guangzhi (202651200012) — Team Lead", "Formulated CS abstraction, falsifiable hypothesis & Split Conformal Theorem 1 proof; led Stage-1 v4.1 forensic audit.", "Implemented PICLAWWorldModel, physics_3d.py, conformal_safety.py & real_ycbv_experiment.py; diagnosed Seed-42 & shift recovery; synthesized final reports."],
            ["Riaz (202651200015)", "Audited ManiSkill 3 environment & designed dual-occluder clutter strata; specified 5 non-AI baselines.", "Engineered env_maniskill.py; ran 5-seed paired Colab L4 evaluations (2,700 episodes); verified raw per-seed JSON/CSV integrity."],
            ["Sewwandi (202651200005)", "Conducted publisher-verified 2015–2026 literature audit (correcting VISO-Grasp IROS 2025); drafted GO / REFINE / STOP rationale.", "Authored Reading_Notes_and_References.md, AI-for-Science framing, and cross-domain SDL transfer analysis."],
            ["Kashmeri (202651200016)", "Designed matched 10-variant mechanism-off ablation protocol, depth-noise/OOD stress tests & paired seed statistical plan.", "Executed ablation/noise/Pareto analysis; computed paired t-tests, Wilcoxon, Cohen's dz & Wilson 95% CIs; documented failure modes."],
            ["Bichi (202651200014)", "Validated real SAPIEN joint-force + NVML GPU energy formulas (energy_meter.py) & designed core unit-test suite.", "Executed tests/test_v5_core.py (TEST_RESULTS.txt); generated all 7 publication figures (plotting.py), 8-slide deck & 5-min peer-review checklist."],
        ],
        col_widths=[1.6, 2.5, 2.7],
        font_pt=8.4,
    )

    add_heading_bar(doc, "8.2 Five-Minute Peer-Review Framework (Final Presentation Session)", level=2)
    add_body(
        doc,
        "To prepare for the required 5-minute peer review of another team's project (Slide 48 & 51), our team prepared supplement/Peer_Review_Checklist.md structured around four diagnostic questions: (1) Did the team separate the everyday symptom from competing explanations and justify GO / REFINE / STOP? (2) Does AI genuinely participate in the decision/prediction loop with a falsifiable hypothesis? (3) Are train/dev/test splits disjoint with matched mechanism-off controls and stress conditions? (4) Are paired seed-level differences, variability, and failure boundaries reported honestly without overselling claims beyond the simulator boundary?",
    )

    add_heading_bar(doc, "8.3 Complete Reproducibility, Unit-Test & Raw CSV Manifest", level=2)
    add_bullet(doc, "Core Runnable Code (src/ & notebooks/):", "config.py, physics_3d.py, conformal_safety.py, energy_meter.py, models.py, env_maniskill.py, policies.py, benchmark_runner.py, recalibrate_conformal_v5.py, real_ycbv_experiment.py, plotting.py, and Hidden_CUP_v5_AI4Science_Colab.ipynb.")
    add_bullet(doc, "6 Raw Experimental CSVs (supplement/raw_csv/):", "benchmark_scenarios.csv (5 scenarios), maniskill_v5_episodes_raw.csv (2,700 paired raw episodes), maniskill_v5_seed_summary.csv (54 seed & aggregate rows), maniskill_v5_ablations_and_noise.csv (26 rows), maniskill_v5_unseen_and_conformal.csv (44 rows), and real_ycbv_results.csv (19 rows).")
    add_bullet(doc, "Frozen Config & Verified Unit Tests:", "supplement/seeds_and_config.json and supplement/TEST_RESULTS.txt confirming ALL V5 CORE UNIT TESTS PASSED (conformal finite-sample guarantee, 3D voxel & adaptive grasp, all 5 model architecture parameter counts, and energy meter).")
    add_bullet(doc, "Companion Submission Files:", "Exact 4-Page Capstone Report (Hidden_CUP_Capstone_Report_4Page.pdf), 7-Page IEEE Manuscript (Hidden_CUP_Class_Project_Report_IEEE.pdf), 22-Page Comprehensive PDF (Hidden_CUP_Comprehensive_Capstone_Report.pdf), 8-Slide 10-Minute Presentation (Hidden_CUP_Capstone_8Slides_v5.pptx), AI_Use_Log.md, Team_Contributions.md, Reading_Notes_and_References.md, and Peer_Review_Checklist.md.")

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_heading_bar(doc, "References (23 Verified Academic Sources, 2015–2026)", level=1)
    refs = [
        "[1] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, \"Conformal Risk Control,\" Proc. ICLR, 2024 (arXiv:2208.02814).",
        "[2] B. Calli et al., \"The YCB Object and Model Set: Towards Common Benchmarks for Manipulation Research,\" Proc. ICAR, 2015.",
        "[3] K. Cho et al., \"Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,\" Proc. EMNLP, 2014.",
        "[4] J. Cui et al., \"Imagine then Verify: Affordance-Targeted Active Perception for Task-Oriented Grasping in Cluttered Scenes,\" arXiv:2609.23504, 2026.",
        "[5] Y. Fu et al., \"LabInstruct: Benchmarking Situated Instructional Video Generation for Lab Procedures,\" arXiv:2610.14020, 2026.",
        "[6] T. Hodaň et al., \"BOP: Benchmark for 6D Object Pose Estimation,\" Proc. ECCV, 2018.",
        "[7] S. Iwase et al., \"ZeroGrasp: Zero-Shot Shape Reconstruction Enabled Robotic Grasping,\" Proc. IEEE/CVF CVPR, 2025 (arXiv:2504.10857).",
        "[8] B. Lakshminarayanan, A. Pritzel, and C. Blundell, \"Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles,\" NeurIPS, 2017.",
        "[9] B. Lei, W. Jiang, and K. Daniilidis, \"ActiveGrasp: Information-Guided Active Grasping with Calibrated Energy-Based Model,\" Proc. IEEE/CVF CVPR, 2026 (arXiv:2511.12795).",
        "[10] X. Peng et al., \"HuG: Learning Humanoid Whole-Body Affordance-Aware Grasping with Active Perception,\" Proc. CoRL, 2026 (arXiv:2611.01659).",
        "[11] A. Z. Ren et al., \"Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners (KnowNo),\" Proc. CoRL, 2023 (arXiv:2307.01928).",
        "[12] O. Ronneberger, P. Fischer, and T. Brox, \"U-Net: Convolutional Networks for Biomedical Image Segmentation,\" Proc. MICCAI, 2015.",
        "[13] Y. Shi et al., \"VISO-Grasp: Vision-Language Informed Spatial Object-Centric 6-DoF Active View Planning and Grasping in Clutter and Invisibility,\" Proc. IEEE/RSJ IROS, 2025 (arXiv:2503.12609).",
        "[14] S. Sulaiman et al., \"Admittance-Based Motion Planning with Vision-Guided Initialization for Robotic Manipulators in Self-Driving Laboratories,\" arXiv:2602.07005, 2026.",
        "[15] S. Sulaiman et al., \"Autonomous Manipulation of Hazardous Chemicals and Delicate Objects in a Self-Driving Laboratory,\" arXiv:2602.06977, 2026.",
        "[16] S. Tao et al., \"ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI,\" arXiv:2410.00425, 2024.",
        "[17] Z. Tong et al., \"GCNGrasp-VP: Affordance-Guided View Planning for Efficient Task-Oriented Grasping,\" Proc. IEEE/RSJ IROS, 2026 (arXiv:2606.19091).",
        "[18] S. Veeramani et al., \"Human-Aware Robot Behaviour in Self-Driving Labs,\" arXiv:2603.08420, 2026.",
        "[19] S. Wang et al., \"GraspView: Active Perception Scoring and Best-View Optimization for Robotic Grasping in Cluttered Environments,\" arXiv:2511.04199, 2025.",
        "[20] Z. Wang et al., \"AI for Science in Space: Orbital Laboratories, Planetary Fieldwork, and Embodied Autonomy,\" arXiv:2610.39689, 2026.",
        "[21] E. B. Wilson, \"Probable Inference, the Law of Succession, and Statistical Inference,\" JASA, vol. 22, no. 158, pp. 209–212, 1927.",
        "[22] Y. Xiang et al., \"PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes (YCB-Video),\" Proc. RSS, 2018.",
        "[23] Z.-L. Xie et al., \"DiNBV-Grasp: Real-Time Distance-Aware Two-Stage Next-Best-View for Robotic Grasping,\" Proc. ECCV, 2026.",
    ]
    for ref in refs:
        pr = doc.add_paragraph()
        pr.paragraph_format.space_before = Pt(0)
        pr.paragraph_format.space_after = Pt(2.5)
        pr.paragraph_format.left_indent = Inches(0.28)
        pr.paragraph_format.first_line_indent = Inches(-0.28)
        rr = pr.add_run(ref)
        rr.font.size = Pt(9.0)
        rr.font.color.rgb = RGB_DARK

    doc.save(str(OUT_DOCX))
    print(f"[DOCX] Saved complete bigger Word report -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_docx()
