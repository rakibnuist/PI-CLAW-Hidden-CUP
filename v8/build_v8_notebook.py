#!/usr/bin/env python3
"""Build Hidden_CUP_v8_Unified_Colab.ipynb and unpack unified v8 codebase from v7.1.

Reads notebooks/Hidden_CUP_v7_Fixed_Colab.ipynb (never modifies v6 or v7), applies
the 3 evidence-backed v8 upgrades discovered from v6/v7/v7.1 diagnostics:
  1. Rim-grasp wall depth: z_max - 0.015 -> z_max - 0.030 (restores 024_bowl & 007_tuna_fish_can on unshifted Z).
  2. Overhead XY priority: use views with elev_w >= 0.85 and v_obs >= 0.25 for XY when available
     (prevents occluded cam_0 partial slivers from dragging overhead cam_3 centroids off-center).
  3. Wide-baseline triangulation steering: w_triang 0.06 -> 0.12 (guides active views toward cam_4/cam_5).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V7_NB_PATH = PROJECT_ROOT / "notebooks" / "Hidden_CUP_v7_Fixed_Colab.ipynb"
V8_NB_PATH = PROJECT_ROOT / "notebooks" / "Hidden_CUP_v8_Unified_Colab.ipynb"
V8_DIR = PROJECT_ROOT / "v8"


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise AssertionError(f"[v8 patch FAILED] Snippet not found for: {label}")
    count = text.count(old)
    if count != 1:
        raise AssertionError(f"[v8 patch FAILED] Expected 1 match for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_config(src: str) -> str:
    src = _replace_exact(
        src,
        "    w_triang: float = 0.06             # 3D multi-view azimuth diversity bonus",
        "    w_triang: float = 0.12             # v8: stronger wide-baseline steering toward cam_4/cam_5",
        "config.w_triang 0.06 -> 0.12",
    )
    return src


def patch_physics_3d(src: str) -> str:
    # Fix 1: Deeper rim-wall grip on unshifted surface Z (restores 024_bowl & 007_tuna_fish_can)
    src = _replace_exact(
        src,
        "    grasp_z = float(np.clip(z_max - 0.015, 0.018, 0.125))",
        "    grasp_z = float(np.clip(z_max - 0.030, 0.018, 0.125))  # v8: deeper rim wall grip on unshifted Z",
        "physics_3d rim grasp z_max - 0.030",
    )

    # Fix 2: Overhead XY priority (prevents occluded cam_0 slivers from dragging cam_3 XY)
    old_fusion = """        # v7 elevation-weighted multi-view fusion across all views where target was seen
        all_pts = []
        xy_list, w_list = [], []
        z_top_candidates = []

        for pts, v_obs, elev_meta in self.target_pts_history:
            if len(pts) < 4:
                continue
            all_pts.append(pts)
            med_xy = np.median(pts[:, :2], axis=0)
            elev_w = (1.0 if elev_meta else 0.0) if isinstance(elev_meta, bool) else float(np.clip(elev_meta, 0.0, 1.0))
            xy_list.append(med_xy)
            w_list.append(max(float(v_obs), 1e-3) * (1.0 + 0.5 * elev_w))
            z_top_candidates.append(float(np.percentile(pts[:, 2], 90)))

        if not all_pts:
            return None

        cloud = np.concatenate(all_pts, axis=0)
        z_max = float(np.percentile(cloud[:, 2], 92))
        z_min = max(0.0, float(np.percentile(cloud[:, 2], 8)))
        est_height = max(0.025, z_max - min(z_min, 0.015))

        w = np.asarray(w_list, dtype=np.float32)
        xy = np.sum(np.stack(xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)"""

    new_fusion = """        # v8 overhead-priority multi-view fusion: clean overhead views (elev_w >= 0.85, v_obs >= 0.25)
        # own the XY centroid so occluded front slivers (cam_0) do not drag overhead grasps off-center.
        all_pts = []
        xy_list, w_list = [], []
        oh_xy_list, oh_w_list = [], []
        z_top_candidates = []

        for pts, v_obs, elev_meta in self.target_pts_history:
            if len(pts) < 4:
                continue
            all_pts.append(pts)
            med_xy = np.median(pts[:, :2], axis=0)
            elev_w = (1.0 if elev_meta else 0.0) if isinstance(elev_meta, bool) else float(np.clip(elev_meta, 0.0, 1.0))
            v_f = max(float(v_obs), 1e-3)
            xy_list.append(med_xy)
            w_list.append(v_f * (1.0 + 0.5 * elev_w))
            if elev_w >= 0.85 and float(v_obs) >= 0.25:
                oh_xy_list.append(med_xy)
                oh_w_list.append(v_f)
            z_top_candidates.append(float(np.percentile(pts[:, 2], 90)))

        if not all_pts:
            return None

        cloud = np.concatenate(all_pts, axis=0)
        z_max = float(np.percentile(cloud[:, 2], 92))
        z_min = max(0.0, float(np.percentile(cloud[:, 2], 8)))
        est_height = max(0.025, z_max - min(z_min, 0.015))

        if oh_xy_list:
            w = np.asarray(oh_w_list, dtype=np.float32)
            xy = np.sum(np.stack(oh_xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)
        else:
            w = np.asarray(w_list, dtype=np.float32)
            xy = np.sum(np.stack(xy_list, axis=0) * w[:, None], axis=0) / max(float(w.sum()), 1e-6)"""

    src = _replace_exact(src, old_fusion, new_fusion, "physics_3d v8 overhead XY priority")
    return src


def patch_real_ycbv(src: str) -> str:
    src = src.replace("v7_real_ycbv_results.json", "v8_real_ycbv_results.json")
    src = src.replace("paper_figures_v7", "paper_figures_v8")
    return src


def patch_tests(src: str) -> str:
    src = _replace_exact(
        src,
        'assert "v7_real_ycbv_has_belief_current_guard" or True',
        'assert "v7_real_ycbv_has_belief_current_guard"',
        "noop",
    ) if 'assert "v7_real_ycbv_has_belief_current_guard" or True' in src else src

    src = _replace_exact(
        src,
        'assert "v7_real_ycbv_results.json" in txt',
        'assert "v8_real_ycbv_results.json" in txt',
        "tests/test_core.py update real_ycbv json name to v8",
    )

    v8_test = '''

def test_v8_overhead_xy_priority_and_rim_depth():
    from src.physics_3d import compute_rim_grasp_if_too_wide
    cfg = ExperimentConfig()
    assert abs(cfg.w_triang - 0.12) < 1e-9, f"Expected w_triang=0.12, got {cfg.w_triang}"

    # (a) Overhead XY priority: occluded side sliver (+3 cm) must not drag clean overhead (0, 0)
    rng = np.random.default_rng(21)
    v = PersistentWorkspaceVoxelMap(cfg)
    sliver = np.column_stack([
        rng.uniform(0.025, 0.035, 40),
        rng.uniform(0.025, 0.035, 40),
        rng.uniform(0.015, 0.055, 40),
    ]).astype(np.float32)
    overhead = np.column_stack([
        rng.uniform(-0.025, 0.025, 160),
        rng.uniform(-0.025, 0.025, 160),
        rng.uniform(0.055, 0.062, 160),
    ]).astype(np.float32)
    v.target_pts_history.append((sliver, 0.15, 0.40))
    v.target_pts_history.append((overhead, 0.75, 0.96))
    g = v.synthesize_adaptive_3d_grasp()
    err_m = float(np.hypot(g["x"], g["y"]))
    assert g is not None and err_m < 0.002, f"Expected XY within 2 mm of (0,0), got ({g['x']:.4f}, {g['y']:.4f}) err={err_m*1000:.2f} mm"

    # (b) Rim-grasp depth on unshifted surface Z
    theta = rng.uniform(0, 2 * np.pi, 300)
    bowl_xy = np.column_stack([0.080 * np.cos(theta), 0.080 * np.sin(theta)]).astype(np.float32)
    g_bowl = compute_rim_grasp_if_too_wide(bowl_xy, 0.055)
    assert g_bowl is not None and abs(g_bowl["z"] - 0.025) < 1e-4, f"Expected bowl rim z~0.025m, got {g_bowl}"

    tuna_xy = np.column_stack([0.04275 * np.cos(theta), 0.04275 * np.sin(theta)]).astype(np.float32)
    g_tuna = compute_rim_grasp_if_too_wide(tuna_xy, 0.0335)
    assert g_tuna is not None and abs(g_tuna["z"] - 0.018) < 1e-4, f"Expected tuna rim z=0.018m clamped, got {g_tuna}"
    print(f"[PASS] test_v8_overhead_xy_priority_and_rim_depth (oh_err={err_m*1000:.2f}mm, bowl_z={g_bowl['z']:.3f}m, tuna_z={g_tuna['z']:.3f}m, w_triang={cfg.w_triang})")
'''

    src = _replace_exact(
        src,
        '    test_v7_real_ycbv_has_belief_current_guard()\n    print("\\nALL 11 V7 CORE + REGRESSION UNIT TESTS PASSED!")',
        '    test_v7_real_ycbv_has_belief_current_guard()\n    test_v8_overhead_xy_priority_and_rim_depth()\n    print("\\nALL 12 V8 CORE + REGRESSION UNIT TESTS PASSED!")',
        "tests/test_core.py add v8 test call",
    )
    anchor = '\nif __name__ == "__main__":'
    src = _replace_exact(src, anchor, v8_test + anchor, "tests/test_core.py add v8 test function")
    return src


def build() -> None:
    nb = json.loads(V7_NB_PATH.read_text(encoding="utf-8"))
    c3 = "".join(nb["cells"][3]["source"])
    tree = ast.parse(c3)
    pkg = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PACKAGE_FILES":
                    pkg = ast.literal_eval(node.value)
    assert pkg is not None, "PACKAGE_FILES dict not found in Cell 3!"

    pkg["src/config.py"] = patch_config(pkg["src/config.py"])
    pkg["src/physics_3d.py"] = patch_physics_3d(pkg["src/physics_3d.py"])
    pkg["src/real_ycbv_experiment.py"] = patch_real_ycbv(pkg["src/real_ycbv_experiment.py"])
    pkg["tests/test_core.py"] = patch_tests(pkg["tests/test_core.py"])

    for rel, content in pkg.items():
        dst = V8_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    split_marker = "\n}\n\nfor rel_path, content in PACKAGE_FILES.items():"
    pkg_start = c3.index("PACKAGE_FILES = {")
    tail_start = c3.index(split_marker)
    header = (
        c3[:pkg_start]
        .replace("v7_results_", "v8_results_")
        .replace("Hidden_CUP_v7_PICLAW", "Hidden_CUP_v8_PICLAW")
        .replace("checkpoints_v7_", "checkpoints_v8_")
    )
    tail = c3[tail_start + len("\n}\n"):]
    dict_lines = ["PACKAGE_FILES = {"]
    for k, v in pkg.items():
        dict_lines.append(f"  {json.dumps(k)}: {json.dumps(v)},")
    dict_lines.append("}")
    new_c3 = header + "\n".join(dict_lines) + "\n" + tail
    nb["cells"][3]["source"] = new_c3.splitlines(keepends=True)

    c0_text = "".join(nb["cells"][0]["source"])
    v8_banner = (
        "# Hidden CUP: PI-CLAW benchmark (v8 — unified best-of-all model)\n\n"
        "> **What changed from v7.1 → v8** (combining the best proven mechanisms of v6, v7, and v7.1):\n"
        "> 1. **Deeper rim-grasp wall grip** (`src/physics_3d.py`): `grasp_z = z_max - 0.030` (restores `024_bowl` & `007_tuna_fish_can` on unshifted surface Z).\n"
        "> 2. **Overhead XY priority** (`src/physics_3d.py`): clean overhead views (`elev_w >= 0.85, v_obs >= 0.25`) own the XY centroid so occluded `cam_0` slivers do not pull overhead grasps off-center.\n"
        "> 3. **Stronger wide-baseline steering** (`src/config.py`): `w_triang = 0.12` (steers active view selection toward `cam_4`/`cam_5`).\n"
        "> 4. **Regression test** (`tests/test_core.py`, **12/12 tests**).\n\n"
        "---\n\n"
    )
    nb["cells"][0]["source"] = (v8_banner + c0_text).splitlines(keepends=True)

    for i in range(4, len(nb["cells"])):
        if nb["cells"][i]["cell_type"] != "code":
            continue
        s = "".join(nb["cells"][i]["source"])
        s = s.replace("paper_figures_v7", "paper_figures_v8")
        s = s.replace("v7_real_ycbv_results.json", "v8_real_ycbv_results.json")
        s = s.replace("hidden_cup_v7_results_", "hidden_cup_v8_results_")
        s = s.replace("v7_results_", "v8_results_")
        s = s.replace("checkpoints_v7_", "checkpoints_v8_")
        nb["cells"][i]["source"] = s.splitlines(keepends=True)

    V8_NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Built v8 notebook: {V8_NB_PATH} ({V8_NB_PATH.stat().st_size:,} bytes)")
    print(f"Unpacked {len(pkg)} unified v8 modules into: {V8_DIR}/")


if __name__ == "__main__":
    build()
