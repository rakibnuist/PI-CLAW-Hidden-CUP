#!/usr/bin/env python3
"""
Build the exact 8-slide, 10-minute PhD Capstone Presentation (16:9 widescreen)
for The Hidden CUP Problem — PI-CLAW (v5), aligned with Course Slide 48-50 rubric.
"""
import pathlib
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = pathlib.Path("/home/rakib/Desktop/Research/Hidden_CUP_Problem")
FIGS = ROOT / "paper_figures_v5"
OUT_DIR = ROOT / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PPTX = OUT_DIR / "Hidden_CUP_Capstone_8Slides_v5.pptx"

# Color palette — crisp academic dark navy + teal + slate
NAVY = RGBColor(15, 29, 58)
NAVY_MID = RGBColor(27, 48, 88)
TEAL = RGBColor(14, 124, 123)
TEAL_LIGHT = RGBColor(230, 245, 245)
AMBER = RGBColor(196, 112, 12)
AMBER_LIGHT = RGBColor(254, 246, 231)
CRIMSON = RGBColor(175, 34, 42)
CRIMSON_LIGHT = RGBColor(253, 237, 238)
SLATE_BG = RGBColor(246, 248, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(214, 222, 235)
TEXT_DARK = RGBColor(24, 34, 52)
TEXT_MUTED = RGBColor(90, 103, 125)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(22, 128, 72)
GREEN_LIGHT = RGBColor(232, 248, 238)

FONT = "DejaVu Sans"


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if rounded:
        sh.adjustments[0] = 0.04
    return sh


def add_text(slide, x, y, w, h, text, size=12, bold=False, color=TEXT_DARK,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=11, color=TEXT_DARK, space_after=4):
    """items: list of (bold_prefix, rest_text) or plain str"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12
        if isinstance(item, tuple):
            prefix, body = item
            r0 = p.add_run()
            r0.text = "• " + prefix + " "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = False
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_header(slide, section_tag, title, subtitle, slide_num):
    set_bg(slide, SLATE_BG)
    # Top navy bar
    add_rect(slide, 0, 0, 13.333, 1.15, NAVY)
    add_rect(slide, 0, 1.15, 13.333, 0.06, TEAL)
    add_text(slide, 0.45, 0.10, 8.5, 0.28, section_tag.upper(), size=9, bold=True, color=RGBColor(134, 224, 220))
    add_text(slide, 0.45, 0.34, 11.4, 0.44, title, size=20, bold=True, color=WHITE)
    add_text(slide, 0.45, 0.80, 11.4, 0.30, subtitle, size=10.5, bold=False, color=RGBColor(210, 222, 240))
    # Slide number pill
    add_rect(slide, 12.15, 0.28, 0.78, 0.46, NAVY_MID, border_color=TEAL, border_pt=1.0, rounded=True)
    add_text(slide, 12.15, 0.33, 0.78, 0.38, f"{slide_num:02d}/08", size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    # Subtle footer
    add_text(slide, 0.45, 7.18, 9.8, 0.25,
             "Frontiers and Practice in Computer Science (Final Team Project)  |  The Hidden CUP Problem: PI-CLAW (v5)  |  Rakib · Riaz · Sewwandi · Kashmeri · Bichi",
             size=8.5, color=TEXT_MUTED)


def add_card(slide, x, y, w, h, title, title_bg=NAVY, body_bg=CARD_BG, border_color=BORDER):
    add_rect(slide, x, y, w, h, body_bg, border_color=border_color, border_pt=1.0, rounded=True)
    add_rect(slide, x, y, w, 0.36, title_bg, rounded=False)
    add_text(slide, x + 0.12, y + 0.04, w - 0.24, 0.30, title, size=11, bold=True, color=WHITE)


def add_notes(slide, notes_text):
    slide.notes_slide.notes_text_frame.text = notes_text


def add_picture_fit(slide, img_path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    ox = x + (max_w - w) / 2.0
    oy = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(ox), Inches(oy), width=Inches(w), height=Inches(h))


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Title + Observation -> Abstraction -> Competing Explanations
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_header(
        s1,
        "01 / Observation & Scientific Abstraction",
        "The Hidden CUP Problem: Physics-Informed Cost-Bounded Active Perception",
        "From an everyday occluded-vessel failure to Energy-Bounded Sequential Experimental Design",
        1,
    )
    # Left column: Motivating observation + CS abstraction
    add_card(s1, 0.45, 1.42, 6.0, 2.55, "Everyday Symptom (Not Yet a Diagnosis)", title_bg=NAVY)
    add_bullets(s1, 0.58, 1.86, 5.75, 2.05, [
        ("Cluttered benches & Self-Driving Labs (SDLs):", "A 7-DoF manipulator must retrieve a target cup/vial hidden behind foreground boxes or apparatus."),
        ("Three coupled failures:", "(1) Blind fixed-view reaches collide with occluders; (2) Exhaustive scanning wastes arm torque & GPU energy; (3) Missing targets (E=0) trigger hazardous empty-workspace crashes."),
        ("Doctoral question:", "Under what occlusion, sensor-noise, and shift conditions does a physics-informed active world model improve energy-safety efficiency over non-AI rules?"),
    ], size=10.5, space_after=5)

    add_card(s1, 0.45, 4.15, 6.0, 2.82, "General CS Abstraction (Transferable Structure)", title_bg=TEAL, body_bg=TEAL_LIGHT, border_color=TEAL)
    add_bullets(s1, 0.58, 4.58, 5.75, 2.30, [
        ("Formal problem:", "Energy-Bounded Sequential Bayesian Experimental Design under Partial Observability."),
        ("Mobile sensing resource:", "8 reachable camera viewpoints c_t (T_max <= 4 moves) with coupled GPU + electromechanical slew energy."),
        ("Latent state & safety risk:", "Hidden object visibility v(c) and binary existence E in {0,1} with asymmetric collision cost when E=0."),
        ("Scope discipline:", "Transfer to SDLs, bin-picking, and surgical/orbital inspection is a research hypothesis — not claimed as proved."),
    ], size=10.5, space_after=5)

    # Right column: 5 competing explanations
    add_card(s1, 6.72, 1.42, 6.16, 5.55, "Five Competing Explanations (Symptom vs. Causal Mechanisms)", title_bg=NAVY_MID)
    exps = [
        ("1. Geometric Occlusion", "Foreground clutter blocks line-of-sight from the initial wrist camera; single-view grasping cannot see target geometry.", TEAL),
        ("2. Sensor Noise & Real Depth Dropouts", "Structured-light RGB-D cameras suffer 8.4%–31.0% missing depth holes, corrupting pure 3D ray-carving & localization.", TEAL),
        ("3. Cost-Blind Viewpoint Scheduling", "Traditional NBV planners ignore coupled NVML GPU energy and real rigid-body joint actuation torque & copper I^2R losses.", AMBER),
        ("4. Absent-Target Hallucination (E = 0)", "Without a calibrated stopping rule, robots scan exhaustively and crash into foreground obstacles when the vessel is missing.", CRIMSON),
        ("5. Mechanical Kinematic Limits (Boundary)", "Even after perfect visual disocclusion, objects wider than the Franka Panda 80 mm jaw clearance (e.g., 004_sugar_box) fail physically.", TEXT_MUTED),
    ]
    ey = 1.92
    for heading, desc, accent in exps:
        add_rect(s1, 6.92, ey, 0.08, 0.88, accent)
        add_text(s1, 7.08, ey - 0.02, 5.65, 0.28, heading, size=11, bold=True, color=accent)
        add_text(s1, 7.08, ey + 0.25, 5.65, 0.62, desc, size=9.8, color=TEXT_DARK)
        ey += 0.99

    add_notes(s1,
        "Slide 1 (~75s): Introduce our team (NUIST PhD Capstone) and start from the everyday observation: retrieving an occluded cup or lab vessel behind clutter. "
        "Emphasize the course principle: a failure is a symptom, not a diagnosis. Separate 5 competing causal explanations—geometric occlusion, real RGB-D depth dropouts, "
        "cost-blind actuation, absent-target hallucination, and physical gripper jaw limits—and state our general CS abstraction: Energy-Bounded Sequential Bayesian Experimental Design."
    )

    # =========================================================================
    # SLIDE 2: Literature Gap + Stage-1 Audit + GO / REFINE / STOP Decision
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "02 / Literature Gap & Research Decision",
        "Verified Literature Gap & Explicit GO / REFINE / STOP Decision",
        "Applying the course Agentic AI (capability -> failure -> gap) and AI for Science decision frameworks",
        2,
    )
    # Left: Verified Literature Matrix
    add_card(s2, 0.45, 1.42, 6.55, 5.55, "Verified 2023–2026 Literature Audit (Publisher / arXiv Checked)", title_bg=NAVY)
    lit_rows = [
        ("ZeroGrasp (CVPR 2025)", "Single-view 3D shape completion improves partial occlusion.", "Cannot verify E=0 absence; no active cost gating."),
        ("VISO-Grasp (IROS 2025)", "VLM spatial priors guide 6-DoF active NBV disocclusion.", "Heavy VLM compute; energy-blind; no conformal abort."),
        ("GraspView (2025) & ActiveGrasp (CVPR 2026)", "Graspability & differentiable volumetric uncertainty NBV.", "Ignores coupled GPU + joint torque; no absent-target bound."),
        ("DiNBV-Grasp (ECCV 2026)", "Diffusion priors predict occluded geometry for NBV.", "High GPU latency/energy; no calibrated stopping rule."),
        ("Conformal Risk Control (ICLR 2024) & KnowNo (CoRL 2023)", "Distribution-free finite-sample risk bounds & LLM abstention.", "Not integrated into 3D RGB-D active perception; breaks under shift unless recalibrated."),
    ]
    ly = 1.90
    for ref, strength, gap in lit_rows:
        add_rect(s2, 0.60, ly, 6.25, 0.94, SLATE_BG, border_color=BORDER, border_pt=0.8, rounded=True)
        add_text(s2, 0.72, ly + 0.04, 6.0, 0.26, ref, size=10.5, bold=True, color=NAVY)
        add_text(s2, 0.72, ly + 0.30, 6.0, 0.28, "Establishes: " + strength, size=9.3, color=TEXT_DARK)
        add_text(s2, 0.72, ly + 0.58, 6.0, 0.30, "Gap: " + gap, size=9.3, bold=True, color=CRIMSON)
        ly += 1.00

    # Right top: Stage-1 v4.1 Audit (Capability -> Failure -> Gap)
    add_card(s2, 7.22, 1.42, 5.66, 2.95, "Stage-1 Prototype Audit (v4.1): Four Flaws Caught", title_bg=CRIMSON, body_bg=CRIMSON_LIGHT, border_color=CRIMSON)
    add_bullets(s2, 7.34, 1.85, 5.42, 2.45, [
        ("Proxy torque formula:", "Used synthetic 2.1|dq| instead of physics-engine joint forces."),
        ("Single-occluder MLP parity:", "World model (95.0%) tied a shallow MLP (95.3%) on trivial 1-box clutter."),
        ("Uncalibrated abort backdoor:", "Hardcoded visibility < 0.03 lacked statistical guarantees."),
        ("Statistical inflation:", "Episode-level t-tests inflated significance instead of seed-level paired tests."),
    ], size=10.0, space_after=4)

    # Right bottom: Explicit GO / REFINE / STOP Decision
    add_card(s2, 7.22, 4.55, 5.66, 2.42, "Explicit AI-for-Science Decision: REFINE -> GO", title_bg=GREEN, body_bg=GREEN_LIGHT, border_color=GREEN)
    add_bullets(s2, 7.34, 4.98, 5.42, 1.92, [
        ("REFINE executed:", "Upgraded to dual-occluder ManiSkill 3 + real SAPIEN forces + live NVML GPU + Split Conformal Safe-Abort + real BOP YCB-Video sensor track."),
        ("Why GO (not STOP):", "Testable gap confirmed in literature, feasible within 252K-parameter compute budget, and yields falsifiable sim + real-sensor evidence."),
    ], size=10.2, space_after=5)

    add_notes(s2,
        "Slide 2 (~75s): Walk through the verified 2023-2026 literature gap—note that we verified citations against publisher records (correcting VISO-Grasp to IROS 2025). "
        "Then show our honest Stage-1 v4.1 self-audit: catching 4 methodological flaws led to an explicit REFINE -> GO decision rather than claiming premature success."
    )

    # =========================================================================
    # SLIDE 3: Hypothesis + PI-CLAW Mechanism (3 Roles of AI) + Novelty
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "03 / Hypothesis, AI Mechanism & Novelty",
        "PI-CLAW: Falsifiable Hypothesis & Three Roles of AI for Science",
        "AI participates directly in prediction, cost-bounded decision, and scientific discovery — not merely code generation",
        3,
    )
    # Top hypothesis banner
    add_rect(s3, 0.45, 1.38, 12.43, 1.02, AMBER_LIGHT, border_color=AMBER, border_pt=1.3, rounded=True)
    add_text(s3, 0.60, 1.43, 12.1, 0.25, "FALSIFIABLE HYPOTHESIS (If X changes Y, Z changes under C):", size=10.2, bold=True, color=AMBER)
    add_text(s3, 0.60, 1.68, 12.1, 0.66,
             "If a 252K-parameter physics-informed GRU ensemble (X) fuses 3D voxel ray-visibility priors with Split Conformal calibration inside a cost-bounded viewpoint gate (Y), "
             "then under dual-occluder RGB-D clutter & missing-target stress (C), coupled GPU + joint energy drops >= 25% vs. exhaustive scanning without SR loss and absent-target unsafe grasps stay <= delta = 5% (Z) — failing predictably under uncalibrated shift or jaw-width limits.",
             size=9.8, color=TEXT_DARK)

    # 3 Roles of AI for Science (Slide 63 mapping)
    roles = [
        ("1. AI for Prediction", NAVY,
         [("Inputs:", "Noisy RGB-D + CupBoxSegNet masks + persistent 24x30x12 3D ray-carved voxel grid (16-D ray-visibility & shadow prior)."),
          ("Model & Budget:", "PICLAWWorldModel (252,646 params, M=5 GRU ensemble) trained on 240 disjoint scenes."),
          ("Outputs:", "Predicted next-view visibility (mu_vis, sigma_vis) & existence posterior p_exist.")]),
        ("2. AI for Decision", TEAL,
         [("Cost-Bounded UCB Gate:", "argmax_c [mu_vis + 0.35*sigma_vis - 0.08*t(c) - 0.0022*E(c)] using real NVML GPU + SAPIEN joint-force & I^2R energy."),
          ("Theorem 1 Conformal Abort:", "Calibrated on n_cal disjoint absent scenes via s_i = max(p_exist, v_i); proves Pr(Unsafe Grasp | E=0) <= delta = 5% under exchangeability."),
          ("Adaptive 3D Grasp:", "Multi-view fused point-cloud grasp with +2.2 cm oblique ray-surface offset.")]),
        ("3. AI for Discovery", NAVY_MID,
         [("Scientific Question:", "When do physics priors + recurrence outperform pure geometry or shallow ML?"),
          ("Non-AI & Matched Controls:", "Benchmarked against 5 non-AI baselines (AlwaysTop, GeomRayNBV, Exhaustive), shallow MLP, and 10 single-component mechanism-off ablations."),
          ("Novelty vs. Prior Art:", "First 252K-param active world model uniting real NVML+torque metering with distribution-free conformal absent-target safety.")]),
    ]
    rx = 0.45
    for title, col, buls in roles:
        add_card(s3, rx, 2.58, 3.98, 4.42, title, title_bg=col)
        add_bullets(s3, rx + 0.12, 3.02, 3.74, 3.88, buls, size=9.8, space_after=6)
        rx += 4.225

    add_notes(s3,
        "Slide 3 (~75s): Present our falsifiable hypothesis and explicitly map PI-CLAW onto the course's three roles of AI for Science: "
        "AI for Prediction (252K-param 5-GRU + 16-D 3D voxel ray prior), AI for Decision (cost-bounded UCB gate + Split Conformal Risk Control Theorem 1), "
        "and AI for Discovery (isolating exactly when physics+recurrence wins and where it fails). Clarify novelty relative to VISO-Grasp and ActiveGrasp."
    )

    # =========================================================================
    # SLIDE 4: Predeclared Pilot Protocol, Controls, Stress Tests & Boundaries
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "04 / Predeclared Pilot Protocol & Model Boundaries",
        "Fair Experimental Design: Disjoint Splits, Matched Controls & Stress Tests",
        "Identical traces across all methods, frozen hyperparameters, zero future-view leakage, and explicit model boundaries",
        4,
    )
    # Left: 5 Predeclared Scenarios
    add_card(s4, 0.45, 1.42, 6.45, 5.55, "Five Predeclared Scenarios & Stress Conditions (Raw CSVs Exported)", title_bg=NAVY)
    scens = [
        ("S1: Primary Paired Benchmark (ManiSkill 3)", "Dual occluders (box_1, box_2), 5 seen objects, 3 strata, 3 mm noise, 5 seeds x 60 scenes x 9 methods = 2,700 paired episodes."),
        ("S2: Zero-Shot Unseen OOD Stress", "5 strictly unseen YCB objects (mustard, sugar_box, bowl, mug, tuna_can), seed 777 (n=75/method)."),
        ("S3: Depth-Noise Stress Sweep", "Gaussian depth corruption sigma_d in {0, 3, 6, 10} mm (n=30/level)."),
        ("S4: Absent-Target Shift & Recovery Stress", "n=150 absent trials testing stale pre-shift lambda=0.0004 vs. 60-trial post-shift recalibration (lambda=0.0131) + n=60 present false-abort verify."),
        ("S5: Real-Sensor Stress (BOP YCB-Video)", "12 real Asus Xtion Pro Live scenes (900 frames, 3–6 distractors, 8.4%–31.0% real missing-depth holes), 3-fold scene-disjoint CV, live RTX 3050 NVML."),
    ]
    sy = 1.90
    for st, sd in scens:
        add_rect(s4, 0.60, sy, 6.15, 0.94, SLATE_BG, border_color=BORDER, border_pt=0.8, rounded=True)
        add_text(s4, 0.72, sy + 0.05, 5.95, 0.28, st, size=10.3, bold=True, color=TEAL)
        add_text(s4, 0.72, sy + 0.34, 5.95, 0.56, sd, size=9.4, color=TEXT_DARK)
        sy += 1.00

    # Right top: Split hygiene & Matched mechanism-off controls
    add_card(s4, 7.12, 1.42, 5.76, 2.85, "Split Hygiene & Matched Mechanism-Off Controls", title_bg=TEAL)
    add_bullets(s4, 7.24, 1.85, 5.52, 2.35, [
        ("Strictly disjoint seeds:", "SegNet train (1000–1359) / val (1360–1449); WM train (2000–2239); Conformal cal (n=60 sim; 24/fold real); Held-out test (42, 107, 256, 512, 999)."),
        ("Frozen before test:", "Zero tuning on held-out seeds; identical scene traces across all 9 policies."),
        ("10 Matched ablations:", "Remove 1 component at a time (wo_Phys3D, wo_GRU, wo_M1, wo_UCB, wo_Energy, wo_Time, wo_Adaptive3D, wo_Ortho, VisOnly_Abort) + SimpleMLP control."),
    ], size=9.8, space_after=4)

    # Right bottom: Explicit model boundaries
    add_card(s4, 7.12, 4.45, 5.76, 2.52, "Explicit Model Boundaries & Failure Criteria", title_bg=CRIMSON, body_bg=CRIMSON_LIGHT, border_color=CRIMSON)
    add_bullets(s4, 7.24, 4.88, 5.52, 2.02, [
        ("ManiSkill 3 boundary:", "Idealized rigid-body contact; excludes liquid sloshing and transparent glass refraction."),
        ("BOP YCB-Video boundary:", "Validates real Xtion optics, depth dropouts, live RTX 3050 NVML GPU energy & conformal safety, NOT closed-loop physical gripper friction."),
        ("Predeclared failure flags:", "SR > 2 pp below Exhaustive, absent unsafe grasp > 5%, or mechanism-off ties across both sim & real."),
    ], size=9.8, space_after=4)

    add_notes(s4,
        "Slide 4 (~75s): Detail our predeclared pilot protocol—5 scenarios including 4 stress conditions (unseen OOD, 10 mm noise, conformal layout shift, and real Asus Xtion RGB-D clutter). "
        "Highlight strict train/val/cal/test separation, 10 matched single-component mechanism-off controls, and explicit simulator/dataset boundaries."
    )

    # =========================================================================
    # SLIDE 5: Main Paired Seed-Level Results & Controlled Mechanism Checks
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "05 / Main Paired Results & Mechanism Checks (ManiSkill 3)",
        "Paired 5-Seed Benchmark (2,700 Episodes) & Controlled Ablations",
        "PI-CLAW saves 31.5% real energy vs. Exhaustive (p = 1.23e-7) while every single ablated component reduces SR",
        5,
    )
    # Left top & bottom: embedded publication figures
    add_rect(s5, 0.45, 1.38, 7.55, 2.78, CARD_BG, border_color=BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s5, FIGS / "fig1_main_9method_benchmark.png", 0.52, 1.43, 7.40, 2.68)

    add_rect(s5, 0.45, 4.28, 7.55, 2.74, CARD_BG, border_color=BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s5, FIGS / "fig2_controlled_ablations.png", 0.52, 4.33, 7.40, 2.64)

    # Right: KPI callouts + Mechanism Check summary
    kpis = [
        ("94.0 ± 5.0%", "Lift SR (0.0% Coll, 0.0% FA)", TEAL),
        ("-31.5% Energy", "239.2 J vs 349.1 J (p=1.23e-7)", GREEN),
        ("+9.0 pp vs Top", "Beats AlwaysTop (p=0.0063)", NAVY),
    ]
    ky = 1.38
    for val, lbl, col in kpis:
        add_rect(s5, 8.22, ky, 4.66, 0.68, CARD_BG, border_color=col, border_pt=1.5, rounded=True)
        add_rect(s5, 8.22, ky, 0.12, 0.68, col)
        add_text(s5, 8.44, ky + 0.04, 4.35, 0.34, val, size=15, bold=True, color=col)
        add_text(s5, 8.44, ky + 0.37, 4.35, 0.26, lbl, size=9.3, color=TEXT_DARK)
        ky += 0.78

    add_card(s5, 8.22, 3.76, 4.66, 3.26, "Mechanism Check & Important Nuance", title_bg=NAVY_MID)
    add_bullets(s5, 8.34, 4.20, 4.42, 2.75, [
        ("Offline WM wins all metrics:", "PICLAW_Full R^2=0.889, ECE=0.0085, Brier=0.0075 vs NoPhys3D (0.781), NoGRU (0.774), SimpleMLP (0.706), GeomRay (0.411)."),
        ("Every online module matters:", "Full=95.0% SR; removing Adaptive3D (-6.7 pp), Phys3D/GRU/Ensemble/Energy (-3.3 pp), or UCB/Time/Ortho (-1.7 pp) drops SR."),
        ("Depth-noise robustness (S3):", "96.7% SR at 0/3/6 mm; 93.3% SR (0.0% coll.) at 10 mm."),
        ("Honest S1 nuance:", "On clean sim depth, GeomRayNBV (95.0%) & MLP (95.3%) tie SR (p>0.37) -> tested next under real-sensor & shift stress!"),
    ], size=9.4, space_after=4)

    add_notes(s5,
        "Slide 5 (~75s): Walk through the main 5-seed ManiSkill 3 results (2,700 paired episodes). PI-CLAW reaches 94.0 +/- 5.0% SR with 0% collisions, "
        "beating AlwaysTop by +9.0 pp and cutting real coupled energy by 31.5% vs Exhaustive (p = 1.23e-7). "
        "Point out the honest scientific nuance: on clean simulated scenes, GeomRayNBV and SimpleMLP match SR—which motivates our stress and real-sensor tests on Slide 6."
    )

    # =========================================================================
    # SLIDE 6: Stress Tests, Conformal Shift-and-Recovery & Real BOP YCB-Video
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "06 / Stress Tests & Real-Sensor Validation",
        "Conformal Shift-and-Recovery & Real BOP YCB-Video (Asus Xtion Pro Live)",
        "Real 17.4% depth dropouts break pure geometry & MLP, while PI-CLAW verifies Theorem 1 at 191.1 J (-94.6% energy)",
        6,
    )
    # Left column: fig4 (top) + fig6 (bottom)
    add_rect(s6, 0.45, 1.38, 7.35, 2.75, CARD_BG, border_color=BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s6, FIGS / "fig4_conformal_safe_abort_stress.png", 0.52, 1.43, 7.20, 2.65)

    add_rect(s6, 0.45, 4.25, 7.35, 2.78, CARD_BG, border_color=BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s6, FIGS / "fig6_real_ycbv_validation.png", 0.52, 4.30, 7.20, 2.68)

    # Right column: 3 stress/real findings + compact real RGB-D gallery thumbnail
    add_card(s6, 8.00, 1.38, 4.88, 1.72, "S4: Conformal Shift & Recovery (n=150 Absent)", title_bg=AMBER, body_bg=AMBER_LIGHT, border_color=AMBER)
    add_bullets(s6, 8.12, 1.80, 4.64, 1.24, [
        ("Shift failure:", "Stale pre-shift lambda=0.0004 drops safe abort to 44.0% (32.7% coll., 163.9 J)."),
        ("Zero-retraining recovery:", "60-trial recal (lambda=0.0131) restores 98.0% Safe Abort (2.0% <= 4.92% bound), 52.4 J (lowest!), 0.0% false abort."),
    ], size=9.4, space_after=3)

    add_card(s6, 8.00, 3.22, 4.88, 2.08, "S5: Real BOP YCB-Video (12 Scenes, 900 Frames)", title_bg=TEAL, body_bg=TEAL_LIGHT, border_color=TEAL)
    add_bullets(s6, 8.12, 3.64, 4.64, 1.60, [
        ("Baselines collapse under 17.4% depth holes:", "Pure 3D geometry R^2 = -0.934; SimpleMLP R^2 = 0.270 (Brier 0.1291, 16.8x worse)."),
        ("PI-CLAW holds strong:", "R^2 = 0.939 (Brier 0.0077); +45.4 pp disocclusion vs Direct (349.4 J, lowest active energy)."),
        ("Real Theorem 1 verified (n=144):", "98.6% Safe Abort (1.4% <= 5.0%), 191.1 J (-94.6% vs Exhaustive, -73.1% vs VisAbort); live RTX 3050 NVML = 2.62 J."),
    ], size=9.2, space_after=3)

    # Bottom right: real RGB-D gallery preview
    add_rect(s6, 8.00, 5.42, 4.88, 1.61, CARD_BG, border_color=BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s6, FIGS / "fig7_real_ycbv_rgbd_gallery.png", 8.06, 5.46, 4.76, 1.53)

    add_notes(s6,
        "Slide 6 (~75s): Here is where the mechanism separates dramatically from baselines. First, in S4, geometric layout shift breaks stale conformal calibration (44% abort), "
        "and a 60-trial recalibration with zero weight retraining restores 98.0% safe abort at 52.4 J. Second, on real Asus Xtion Pro Live frames (BOP YCB-Video) with 17.4% missing depth holes, "
        "pure geometry collapses to R^2 = -0.934 and SimpleMLP collapses to 0.270, while PI-CLAW maintains R^2 = 0.939 and verifies Theorem 1 at 98.6% safe abort and 191.1 J with live RTX 3050 NVML telemetry."
    )

    # =========================================================================
    # SLIDE 7: Evidence vs. Interpretation, Failure Modes & Calibrated Claim
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "07 / Evidence Audit & Calibrated Scientific Claim",
        "Separating Evidence from Interpretation & Explicit Failure Conditions",
        "A claim is only as strong as the evidence and model boundaries that support it",
        7,
    )
    # Left: Evidence vs Interpretation
    add_card(s7, 0.45, 1.42, 6.05, 3.62, "What the Evidence Directly Establishes", title_bg=TEAL)
    add_bullets(s7, 0.58, 1.86, 5.80, 3.10, [
        ("Energy efficiency:", "Paired 5-seed ManiSkill 3 runs establish -31.5% real energy & -32.6% time vs. Exhaustive (p = 1.23e-7) with 0.0% collisions."),
        ("When AI fusion matters:", "Clean simulated depth hides MLP/geometry fragility; real Asus Xtion depth dropouts (S5) directly expose their collapse (-0.934 / 0.270) vs. PI-CLAW (0.939)."),
        ("Conformal safety & boundary:", "Theorem 1 holds in both recalibrated sim (98.0% <= 4.92% risk) and real clutter (98.6% <= 5.0% risk) at 52.4 J / 191.1 J — and visibly breaks (44.0%) when exchangeability is violated."),
    ], size=10.0, space_after=5)

    # Right: Failure modes & alternative explanations
    add_card(s7, 6.75, 1.42, 6.13, 3.62, "Failure Conditions & Alternative Explanations", title_bg=CRIMSON, body_bg=CRIMSON_LIGHT, border_color=CRIMSON)
    add_bullets(s7, 6.88, 1.86, 5.88, 3.10, [
        ("Failure 1 — Unseen 004_sugar_box (0.0% SR):", "PI-CLAW led unseen OOD (38.7% overall; 66.7% bowl/mug) but failed 004_sugar_box because its 90 mm width exceeds the Panda 80 mm jaw clearance (kinematic, not perceptual, failure)."),
        ("Failure 2 — Uncalibrated layout shift (44.0% abort):", "Stale pre-shift lambda=0.0004 violates exchangeability; requires 60-trial recalibration or online adaptive tracking."),
        ("Alternative explanation checked:", "Early S1 parity with GeomRayNBV/MLP was explained by noise-free simulated depth masks, resolved via S5 real Xtion dropouts."),
    ], size=10.0, space_after=5)

    # Bottom full-width: Calibrated Scientific Claim box
    add_rect(s7, 0.45, 5.22, 12.43, 1.78, NAVY, border_color=TEAL, border_pt=2.0, rounded=True)
    add_text(s7, 0.65, 5.30, 12.0, 0.28, "CALIBRATED SCIENTIFIC CLAIM (STRICTLY BOUNDED)", size=11, bold=True, color=RGBColor(134, 224, 220))
    add_text(s7, 0.65, 5.62, 12.0, 1.28,
             "• SUPPORTED: On multi-view RGB-D tabletop clutter (ManiSkill 3 dual-occluder physics + real Asus Xtion BOP YCB-Video), fusing a 3D voxel ray prior with a 252K-param GRU ensemble and Split Conformal Risk Control cuts coupled energy by 31.5%–94.6% vs. exhaustive scanning while keeping absent-target unsafe grasp <= 5% under calibrated exchangeability.\n"
             "• NOT CLAIMED: We do not claim closed-loop physical robot-arm execution, transparent/refractive glassware handling, or universal zero-shot grasping across arbitrary gripper-exceeding geometries.",
             size=10.0, color=WHITE)

    add_notes(s7,
        "Slide 7 (~75s): Explicitly separate observed evidence from interpretation, highlight our two documented failure conditions (004_sugar_box kinematic jaw width and uncalibrated conformal shift), "
        "and state a strictly bounded, calibrated scientific claim—explicitly noting what is NOT claimed."
    )

    # =========================================================================
    # SLIDE 8: Transfer Hypothesis, Revised Team Research Plan & Team Contributions
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "08 / Transfer Limits, Revised Plan & Team Contributions",
        "Cross-Domain Transfer Hypothesis, Revised Team Research Plan & Reproducibility",
        "Transferring the energy-bounded conformal active-sensing mechanism — not the tabletop cup",
        8,
    )
    # Top Left: Cross-domain transfer hypothesis
    add_card(s8, 0.45, 1.42, 6.05, 2.75, "Cross-Domain Transfer Hypothesis (Not Yet Proved)", title_bg=TEAL)
    add_bullets(s8, 0.58, 1.84, 5.80, 2.25, [
        ("What might transfer & why:", "Cost-bounded active information gain + distribution-free conformal abstention applies wherever sensing has physical cost and false action is hazardous."),
        ("Candidate domains:", "(1) Self-Driving Wet-Labs (occluded reagent vials); (2) Warehouse bin-picking; (3) Surgical endoscopy & orbital inspection."),
        ("Domain differences (limits):", "Transparent glass refraction, liquid sloshing, deformable tissue, and microgravity dynamics are absent from our tabletop model."),
    ], size=9.6, space_after=4)

    # Top Right: Revised Team Research Plan
    add_card(s8, 6.75, 1.42, 6.13, 2.75, "Proposed Second-Domain Pilot & Revised Team Research Plan", title_bg=NAVY)
    add_bullets(s8, 6.88, 1.84, 5.88, 2.25, [
        ("1. Second-domain SDL pilot:", "Evaluate PI-CLAW with optical + tactile sensing on transparent/occluded lab vials to measure refractive depth failure vs. multimodal fusion."),
        ("2. Adaptive Conformal Inference (ACI):", "Replace static calibration with online quantile updates so layout shifts auto-recover without a 60-trial recalibration pause."),
        ("3. Physical 7-DoF arm + NAS edge models:", "Deploy neural-architecture-searched lightweight active encoders for sub-5 ms closed-loop physical grasping."),
    ], size=9.6, space_after=4)

    # Bottom: Team Contributions + Reproducibility Package
    add_card(s8, 0.45, 4.35, 8.20, 2.68, "Individual Team Contributions (All 5 NUIST Members)", title_bg=NAVY_MID)
    team = [
        ("Abdullah Al Rakib (202651200012):", "Team Lead — problem abstraction, PI-CLAW world model, conformal Theorem 1, real BOP YCB-Video validation, final report synthesis."),
        ("Riaz (202651200015):", "ManiSkill 3 HiddenCupLab-v5 env, 5 non-AI baselines, multi-seed Colab L4 execution & raw episode log verification."),
        ("Sewwandi (202651200005):", "Verified 2015–2026 literature matrix (IROS'25 / CVPR'26 checks), GO/REFINE/STOP justification & AI4S transfer framing."),
        ("Kashmeri (202651200016):", "Offline & 10 online controlled ablations, depth-noise & Pareto sweeps, paired seed-level statistics & failure analysis."),
        ("Bichi (202651200014):", "NVML + SAPIEN energy metering validation, core unit tests (TEST_RESULTS.txt), 7 publication figures, 8-slide deck & peer-review guide."),
    ]
    add_bullets(s8, 0.56, 4.76, 7.98, 2.22, team, size=8.8, space_after=3)

    add_card(s8, 8.85, 4.35, 4.03, 2.68, "Complete Submission Package", title_bg=GREEN, body_bg=GREEN_LIGHT, border_color=GREEN)
    add_bullets(s8, 8.95, 4.76, 3.83, 2.22, [
        ("4-Page Capstone Report PDF", "+ Extended 7-Page IEEE PDF"),
        ("6 Raw CSVs (2,700 eps + Real)", "+ Frozen seeds_and_config.json"),
        ("Runnable Code & Colab", "+ TEST_RESULTS.txt (ALL PASS)"),
        ("Process Logs:", "AI_Use_Log, Team_Contributions, Reading_Notes, Peer_Review_Checklist"),
    ], size=9.0, space_after=4)

    add_notes(s8,
        "Slide 8 (~75s): Conclude with our cross-domain transfer hypothesis (explicitly noting transfer is hypothesized, not proved), our 3-step revised team research plan "
        "(second-domain SDL transparent-vial pilot, Adaptive Conformal Inference, and physical 7-DoF arm + NAS deployment), individual contributions of all 5 NUIST team members, "
        "and our complete reproducible submission package. Ready for the 5-minute peer review and Q&A."
    )

    prs.save(str(OUT_PPTX))
    print(f"[PPTX] Saved 8-slide capstone presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_deck()
