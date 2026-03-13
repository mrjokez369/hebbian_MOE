#!/bin/bash
# ============================================================
# EFR-MoE 环形Router连接实验（layers 19-27，9层并行）
#
# 对比基准：moe_checkpoints/efr_moe/
# 本次结果：moe_checkpoints_ring/efr_moe/
#
# Array layout（9 tasks）：
#   task_id  →  layer
#      0     →  19
#      1     →  20
#      ...
#      8     →  27
#
# 提交：sbatch scripts/slurm_efr_ring.sh
# ============================================================
#SBATCH --job-name=efr_ring
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-10:00:00
#SBATCH --mem=256G
#SBATCH --array=0-8

set -eo pipefail

cd /project/cy324/gz72/Research_2025_down/DeepSeek_Distillation
mkdir -p logs

set +u
source /project/cy324/gz72/anaconda3/bin/activate
conda activate base
set -u

CACHE_ROOT="/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/model"
export HF_HOME="$CACHE_ROOT"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export HF_HUB_CACHE="$CACHE_ROOT/hub"

MODEL_PATH="$CACHE_ROOT/deepseek-llm-7b-base"

LAYERS=(19 20 21 22 23 24 25 26 27)
LAYER_IDX="${LAYERS[$SLURM_ARRAY_TASK_ID]}"

echo "============================================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "Layer      : layers.$LAYER_IDX.mlp"
echo "Node       : $(hostname)"
echo "Start time : $(date)"
echo "============================================================"

python scripts/efr_moe_distill_deepseek.py \
  --model_path    "$MODEL_PATH" \
  --cache_dir     "$HF_DATASETS_CACHE" \
  --layer_idx     "$LAYER_IDX" \
  --seq_len       128 \
  --train_samples 50000 \
  --val_samples   5000 \
  --batch_size    32 \
  --max_epochs    100 \
  --patience      5 \
  --min_delta     1e-4 \
  --lr            1e-4 \
  --num_experts   16 \
  --top_k_peaks   3 \
  --max_active_experts 8 \
  --moe_type      efr_moe \
  --device        cuda \
  --save_dir      "./moe_checkpoints_ring"

echo "Finished: $(date)"
