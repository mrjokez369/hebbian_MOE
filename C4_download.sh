#!/bin/bash
#SBATCH --job-name=datapro_step1
#SBATCH --output=logs/step1.%j.out
#SBATCH --error=logs/step1.%j.err
#SBATCH --partition=general
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=3-00:00:00
#SBATCH --mem=16G

set -euo pipefail

# ===== 缓存目录 =====
CACHE_ROOT="/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/model"
export HF_HOME="$CACHE_ROOT"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export HF_HUB_CACHE="$CACHE_ROOT/hub"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" logs

# 可选：若有HF_TOKEN可解除限速
# export HF_TOKEN="YOUR_HF_TOKEN"
python - <<'PY'
from datasets import load_dataset

# 完整 C4.en（clean）
ds = load_dataset("allenai/c4", "en", split="train")
print(ds)
PY
