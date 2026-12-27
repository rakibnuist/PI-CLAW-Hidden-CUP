#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="/home/rakib/.conda/envs/hidden_cup"
export HF_ENDPOINT="https://hf-mirror.com"
export MPLBACKEND="Agg"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [1/4] Environment & Kernel Setup (hidden_cup) ==="
echo "Started: $(date) | Host: $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  /opt/conda/bin/conda create --override-channels -c conda-forge -y -p "$ENV_DIR" python=3.11 pip
fi
export PATH="$ENV_DIR/bin:$PATH"
"$ENV_DIR/bin/python" -V

if ! "$ENV_DIR/bin/python" -c "import torch, mani_skill, sapien, pynvml, scipy, matplotlib, gymnasium, pandas, PIL, huggingface_hub, papermill, ipykernel" >/dev/null 2>&1; then
  echo "Installing missing Python dependencies into hidden_cup..."
  "$ENV_DIR/bin/pip" install --upgrade pip
  "$ENV_DIR/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  "$ENV_DIR/bin/pip" install mani-skill nvidia-ml-py scipy matplotlib gymnasium pandas pillow huggingface_hub papermill ipykernel jupyter_client
else
  echo "All required Python packages already installed in hidden_cup."
fi

"$ENV_DIR/bin/python" -m ipykernel install --user --name hidden_cup --display-name "Python (EvoLab hidden_cup)"
"$ENV_DIR/bin/python" -c "import torch, mani_skill, sapien, pynvml, scipy, matplotlib, gymnasium, pandas, PIL, huggingface_hub, papermill; print(\"IMPORTS OK | torch:\", torch.__version__, \"| cuda_compiled:\", torch.version.cuda, \"| mani_skill:\", getattr(mani_skill, \"__version__\", \"?\"))"

echo "=== [2/4] Download ManiSkill 3 YCB Assets via hf-mirror.com ==="
"$ENV_DIR/bin/python" -m mani_skill.utils.download_asset ycb -y
YCB_DIR="$HOME/.maniskill/data/assets/mani_skill2_ycb"
echo "Checking YCB directory: $YCB_DIR"
for m in 065-a_cups 006_mustard_bottle 004_sugar_box; do
  if [ -d "$YCB_DIR/models/$m" ] || [ -d "$YCB_DIR/$m" ]; then
    echo "  [OK] found mesh $m"
  else
    echo "  [WARN] mesh $m not found in expected subdir; listing top-level:"
    find "$YCB_DIR" -maxdepth 2 -name "*$m*" 2>/dev/null || true
  fi
done

echo "=== [3/4] ManiSkill 3 GPU + Vulkan Smoke Test ==="
"$ENV_DIR/bin/python" - <<'PY'
import torch, gymnasium as gym, mani_skill.envs
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
env = gym.make("PickCube-v1", obs_mode="rgbd", render_mode="rgb_array", sim_backend="gpu")
obs, info = env.reset(seed=0)
frame = env.render()
print("PickCube-v1 reset & render OK | frame:", getattr(frame, "shape", type(frame)))
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"CUDA mem_get_info: free={free/1024**2:.1f} MiB / total={total/1024**2:.1f} MiB (used={(total-free)/1024**2:.1f} MiB)")
env.close()
PY
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader

echo "=== [4/4] Execute Hidden_CUP_v6_Corrected_Colab.ipynb via Papermill ==="
echo "YCB-Video real scenes present: $(ls data/ycbv_real/test/00*/scene_camera.json 2>/dev/null | wc -l) (expected 12)"
"$ENV_DIR/bin/papermill" -k hidden_cup --log-output --autosave-cell-every 30 \
  Hidden_CUP_v6_Corrected_Colab.ipynb \
  Hidden_CUP_v6_Corrected_Colab_executed.ipynb
echo "=== ALL DONE: $(date) ==="
