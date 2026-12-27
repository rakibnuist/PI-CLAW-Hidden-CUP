"""Builds a clean, self-contained Google Colab notebook (notebooks/Hidden_CUP_v5_AI4Science_Colab.ipynb)
by cleanly embedding the modular src/*.py package with zero regex monkey-patching."""

from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_FILES = [
    "src/__init__.py",
    "src/config.py",
    "src/physics_3d.py",
    "src/conformal_safety.py",
    "src/energy_meter.py",
    "src/models.py",
    "src/env_maniskill.py",
    "src/policies.py",
    "src/benchmark_runner.py",
    "src/plotting.py",
    "src/recalibrate_conformal_v5.py",
]


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def build_notebook():
    pkg_dict = {}
    for rel in SRC_FILES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            pkg_dict[rel] = f.read()

    cells = [
        md_cell(
            """# Hidden CUP v5 — PI-CLAW (Physics-Informed Conformal Latent Active World Model)
**NUIST Graduate Research Project · AI for Science & Trustworthy Embodied Perception**

### Key Scientific Upgrades over v4.1
1. **Physics-Informed 3D Persistent Voxel Ray-Cast Prior (`src/physics_3d.py`)**: Back-projects noisy RGB-D into a 3D occupancy grid (`24×30×12`) across moves and traces analytical 3D rays to compute unoccluded visibility & unexplored shadow-gain priors.
2. **Real SAPIEN Dynamics Energy & Actual Simulated Physics Time (`src/energy_meter.py`, `src/env_maniskill.py`)**: Eliminates v4.1's hardcoded `base_tau` and fixed `4.20 s` grasp constant.
3. **Dual-Occluder Multi-Step Scientific Workspace (`HiddenCupLab-v5`)**: 2 occluder barriers, 8 viewpoints, up to 4 active moves, lighting/color domain randomization, and **5 strictly held-out unseen YCB objects** (fixing the 1-box MLP parity and tall-object grasp failure via geometry-aware adaptive 3D grasp synthesis).
4. **Split Conformal Risk-Controlled Safe-Abort (`src/conformal_safety.py`)**: Distribution-free finite-sample safety bound $\\Pr(\\text{Unsafe Grasp} \\mid E=0) \\le \\delta$ calibrated on disjoint $\\mathcal{D}_{\\text{cal}}$ — zero `< 0.03` backdoors, plus fair Vision-Only Abort baselines!
5. **Full Controlled Single-Component Ablations**: World model (`NoPhys3D`, `NoGRU`, `M=1`, `SimpleMLP`, `Real3D_VoxelRayPrior`), Policy (`w/o UCB`, `w/o Energy`, `w/o Time`, `w/o Ortho`, `w/o Adaptive 3D Grasp`, `VisOnly Abort`), Depth-Noise sweep (`0–10 mm`), and Multi-Seed Pareto!

> **Runtime Tip:** Select **L4 or A100 GPU** on Colab. Every stage saves cleanly to Google Drive (`Hidden_CUP_v5_ckpts/`). Set `MODE = "quick"` for a ~4 min smoke test or `MODE = "full"` for the complete publication run (~25–35 min on L4)."""
        ),
        code_cell(
            """# ==============================================================================
# 1. PYTHON 3.11 + MANISKILL 3 + VULKAN + YCB SETUP (Python 3.13-Safe Auto-Skip)
# ==============================================================================
import json, os, pathlib, shutil, subprocess, sys

if shutil.which("apt-get") and os.geteuid() == 0:
    if not shutil.which("vulkaninfo"):
        subprocess.run(["apt-get", "-qq", "update"], check=False)
        subprocess.run(["apt-get", "-qq", "install", "-y", "libvulkan1", "vulkan-tools"], check=False)

icd_path = pathlib.Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
if not icd_path.exists() and os.geteuid() == 0:
    icd_path.parent.mkdir(parents=True, exist_ok=True)
    icd_path.write_text(json.dumps({
        "file_format_version": "1.0.0",
        "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.2.155"}
    }, indent=2))

VENV_DIR = "/content/ms3_py311" if os.path.exists("/content") else os.path.expanduser("~/ms3_py311")
CANDIDATE_PY = os.path.join(VENV_DIR, "bin", "python")

def _env_ready(py_bin: str) -> bool:
    if not os.path.exists(py_bin):
        return False
    r = subprocess.run([py_bin, "-c", "import torch, mani_skill, scipy, matplotlib, gymnasium"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0

if sys.version_info >= (3, 13):
    if _env_ready(CANDIDATE_PY):
        PY_BIN = CANDIDATE_PY
        print(f"Reusing existing Python 3.11 ManiSkill env: {PY_BIN}")
    else:
        print(f"Detected Python {sys.version.split()[0]} -> creating Python 3.11 venv via uv...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
        subprocess.check_call(["uv", "venv", VENV_DIR, "--python", "3.11", "--seed"])
        PY_BIN = CANDIDATE_PY
        subprocess.check_call(["uv", "pip", "install", "--python", PY_BIN, "torch", "torchvision",
                               "--index-url", "https://download.pytorch.org/whl/cu124"])
        subprocess.check_call(["uv", "pip", "install", "--python", PY_BIN,
                               "mani-skill", "nvidia-ml-py", "scipy", "matplotlib", "gymnasium"])
else:
    PY_BIN = sys.executable
    if not _env_ready(PY_BIN):
        subprocess.check_call([PY_BIN, "-m", "pip", "install", "-q",
                               "mani-skill", "nvidia-ml-py", "scipy", "matplotlib", "gymnasium"])

subprocess.run([PY_BIN, "-m", "mani_skill.utils.download_asset", "ycb", "-y"], check=False)
subprocess.check_call([PY_BIN, "-c",
    "import torch, mani_skill; print('PyTorch:', torch.__version__, '| GPU:', "
    "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"])
print("READY! PY_BIN =", PY_BIN)"""
        ),
        code_cell(
            f"""# ==============================================================================
# 2. UNPACK CLEAN MODULAR src/ PACKAGE & MOUNT GOOGLE DRIVE CHECKPOINTS
# ==============================================================================
import os, shutil, subprocess, sys

MODE = "full"   # Change to "quick" for ~4-min verification test
OUT_JSON = f"v5_results_{{MODE}}.json"

try:
    from google.colab import drive
    drive.mount("/content/drive")
    CKPT_DIR = "/content/drive/MyDrive/Hidden_CUP_v5_PICLAW_AI4Science/checkpoints_v5"
except Exception:
    CKPT_DIR = "checkpoints_v5"
os.makedirs(CKPT_DIR, exist_ok=True)

PACKAGE_FILES = {json.dumps(pkg_dict, indent=2)}

for rel_path, content in PACKAGE_FILES.items():
    os.makedirs(os.path.dirname(rel_path), exist_ok=True)
    with open(rel_path, "w", encoding="utf-8") as f:
        f.write(content)
print(f"Unpacked {{len(PACKAGE_FILES)}} clean Python modules to src/ | MODE={{MODE}} | CKPT_DIR={{CKPT_DIR}}")

def run_stage(stage: str):
    venv_dir = "/content/ms3_py311" if os.path.exists("/content") else os.path.expanduser("~/ms3_py311")
    py_bin = os.path.join(venv_dir, "bin", "python") if os.path.exists(os.path.join(venv_dir, "bin", "python")) else sys.executable
    cmd = [py_bin, "-u", "-m", "src.benchmark_runner", "--mode", MODE, "--stage", stage, "--ckpt-dir", CKPT_DIR, "--out", OUT_JSON]
    print("Running:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    rc = proc.wait()
    assert rc == 0, f"Stage {{stage}} failed with exit code {{rc}}"
    if stage == "ablations_pareto" and os.path.exists(OUT_JSON):
        shutil.copy2(OUT_JSON, os.path.join(CKPT_DIR, OUT_JSON))
        print(f"Backed up {{OUT_JSON}} to {{CKPT_DIR}}/")
    print(f"\\n[DONE] Stage {{stage}} checkpointed cleanly!")"""
        ),
        code_cell('# Stage 1: Collect dual-occluder 3-step scenes + train & validate CupBoxSegNet\nrun_stage("segnet")'),
        code_cell('# Stage 2: Train PI-CLAW (Full) + Controlled Ablations (NoPhys3D, NoGRU, M=1) + SimpleMLP\nrun_stage("worldmodel")'),
        code_cell('# Stage 3: Split Conformal Risk Control Calibration on disjoint D_cal (delta = 0.05)\nrun_stage("calibrate")'),
        code_cell('# Stage 4: Main 9-Method Paired Benchmark (5 independent seeds, auto-resumes per seed)\nrun_stage("eval")'),
        code_cell('# Stage 5: 5-Object Strictly Held-Out Unseen OOD + Fair 150-Trial Missing-Target Safety\nrun_stage("unseen_missing")'),
        code_cell('# Stage 6: Controlled Policy Ablations + Depth Noise Sweep + Multi-Seed Pareto + Export JSON\nrun_stage("ablations_pareto")'),
        code_cell(
            """# ==============================================================================
# 7. GENERATE 300-DPI PUBLICATION FIGURES + DOWNLOAD v5_results_full.json
# ==============================================================================
import os, subprocess, sys
from IPython.display import Image, display

venv_dir = "/content/ms3_py311" if os.path.exists("/content") else os.path.expanduser("~/ms3_py311")
py_bin = os.path.join(venv_dir, "bin", "python") if os.path.exists(os.path.join(venv_dir, "bin", "python")) else sys.executable
subprocess.check_call([py_bin, "-c", f"from src.plotting import generate_all_figures; generate_all_figures('{OUT_JSON}', 'paper_figures_v5')"])
if os.path.exists("paper_figures_v5.zip"):
    import shutil
    shutil.copy2("paper_figures_v5.zip", os.path.join(CKPT_DIR, "paper_figures_v5.zip"))
    print(f"Backed up paper_figures_v5.zip to {CKPT_DIR}/")

for fn in sorted(os.listdir("paper_figures_v5")):
    if fn.endswith(".png"):
        print("---", fn, "---")
        display(Image(filename=os.path.join("paper_figures_v5", fn), width=860))

try:
    from google.colab import files
    for dl in [OUT_JSON, "paper_figures_v5.zip"]:
        if os.path.exists(dl):
            files.download(dl)
except Exception:
    print("Files saved locally:", OUT_JSON, "paper_figures_v5.zip")"""
        ),
        code_cell(
            """# ==============================================================================
# 8. FAST (~3 MIN) POST-SHIFT CONFORMAL RECALIBRATION & RECOVERY CHECK
# ==============================================================================
# Reuses already-saved Drive models (no retraining!) to calibrate lambda_hat on
# post-fix HiddenCupLab-v5 and verify >= 95% Conformal Safe-Abort (<= 5% bound)
# + ~0% Present-Target False-Abort. Saves conformal_recal_v5.json directly to Drive.
import os, subprocess, sys

venv_dir = "/content/ms3_py311" if os.path.exists("/content") else os.path.expanduser("~/ms3_py311")
py_bin = os.path.join(venv_dir, "bin", "python") if os.path.exists(os.path.join(venv_dir, "bin", "python")) else sys.executable
cmd = [py_bin, "-u", "-m", "src.recalibrate_conformal_v5", "--ckpt-dir", CKPT_DIR, "--delta", "0.05", "--n-cal", "60"]
print("Running:", " ".join(cmd))
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="")
rc = proc.wait()
assert rc == 0, f"Recalibration failed with exit code {rc}"
print("\\n[DONE] Saved conformal_recal_v5.json directly to Drive!")"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    out_path = os.path.join(ROOT, "notebooks", "Hidden_CUP_v5_AI4Science_Colab.ipynb")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    build_notebook()
