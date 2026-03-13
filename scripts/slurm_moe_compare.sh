#!/bin/bash
# ============================================================
# 三种 MoE 机制 × 9 层并行蒸馏（layers 19-27）
#
# Array layout（27 tasks）：
#   task_id = moe_idx * 9 + layer_pos
#   moe_idx    = task_id // 9    →  0=efr_moe, 1=topk, 2=expert_choice
#   layer_pos  = task_id % 9     →  0..8  →  layer 19..27
#
# Checkpoint 路径：
#   ./moe_checkpoints/efr_moe/layers.{19..27}.mlp/
#   ./moe_checkpoints/topk/layers.{19..27}.mlp/
#   ./moe_checkpoints/expert_choice/layers.{19..27}.mlp/
#
# 提交：
#   sbatch scripts/slurm_moe_compare.sh
#
# 进度查看：
#   squeue -u $USER
#   tail -f logs/moe_compare_<JOBID>_<TASKID>.out
# ============================================================
#SBATCH --job-name=moe_compare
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
#SBATCH --array=0-26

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

# ---- 从 array index 解析 MoE 类型和层号 ----
MOE_TYPES=("efr_moe" "topk" "expert_choice")
LAYERS=(19 20 21 22 23 24 25 26 27)

MOE_IDX=$(( SLURM_ARRAY_TASK_ID / 9 ))
LAYER_POS=$(( SLURM_ARRAY_TASK_ID % 9 ))

MOE_TYPE="${MOE_TYPES[$MOE_IDX]}"
LAYER_IDX="${LAYERS[$LAYER_POS]}"

echo "============================================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "MoE type   : $MOE_TYPE  (moe_idx=$MOE_IDX)"
echo "Layer      : layers.$LAYER_IDX.mlp  (layer_pos=$LAYER_POS)"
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
  --moe_type      "$MOE_TYPE" \
  --device        cuda \
  --save_dir      "./moe_checkpoints"

echo "Finished: $(date)"
