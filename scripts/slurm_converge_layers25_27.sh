#!/bin/bash
# ============================================================
# 重跑 layers 25-27：GraphMoE-Hebbian v2 + DeepSeekMoE
# max_epochs=10000，仅靠早停决定收敛
#
# Task 0-2 : graph_hebbian  layers 25, 26, 27
# Task 3-5 : deepseek       layers 25, 26, 27
#
# Checkpoints:
#   graph_hebbian → ./moe_checkpoints_64shared/graph_hebbian_v2/graph_hebbian/
#   deepseek      → ./moe_checkpoints_64shared/deepseek/
#
# Submit: sbatch scripts/slurm_converge_layers25_27.sh
# ============================================================
#SBATCH --job-name=converge_25_27
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --mem=256G
#SBATCH --array=0-5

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

LAYERS=(25 26 27 25 26 27)
MOE_TYPES=(graph_hebbian graph_hebbian graph_hebbian deepseek deepseek deepseek)
SAVE_DIRS=(
  "./moe_checkpoints_64shared/graph_hebbian_v2"
  "./moe_checkpoints_64shared/graph_hebbian_v2"
  "./moe_checkpoints_64shared/graph_hebbian_v2"
  "./moe_checkpoints_64shared"
  "./moe_checkpoints_64shared"
  "./moe_checkpoints_64shared"
)

LAYER_IDX="${LAYERS[$SLURM_ARRAY_TASK_ID]}"
MOE_TYPE="${MOE_TYPES[$SLURM_ARRAY_TASK_ID]}"
SAVE_DIR="${SAVE_DIRS[$SLURM_ARRAY_TASK_ID]}"

echo "============================================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "MoE type   : $MOE_TYPE"
echo "Layer      : layers.$LAYER_IDX.mlp"
echo "Save dir   : $SAVE_DIR"
echo "Max epochs : 10000 (early stopping only)"
echo "Node       : $(hostname)"
echo "Start time : $(date)"
echo "============================================================"

python scripts/efr_moe_distill_deepseek.py \
  --model_path         "$MODEL_PATH" \
  --cache_dir          "$HF_DATASETS_CACHE" \
  --layer_idx          "$LAYER_IDX" \
  --seq_len            128 \
  --train_samples      50000 \
  --val_samples        5000 \
  --batch_size         32 \
  --max_epochs         10000 \
  --patience           5 \
  --min_delta          1e-4 \
  --lr                 1e-4 \
  --num_experts        64 \
  --expert_d_ff        344 \
  --max_active_experts 32 \
  --num_shared_experts 2 \
  --moe_type           "$MOE_TYPE" \
  --device             cuda \
  --save_dir           "$SAVE_DIR"

echo "Finished: $(date)"
