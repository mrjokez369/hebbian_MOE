#!/bin/bash
# ============================================================
# GraphMoE: 全连接图结构 Expert 路由（两个版本对比）
#
# Task 0-8  : graph_hebbian (layers 19-27, Hebbian 边权更新)
# Task 9-17 : graph_grad    (layers 19-27, 梯度下降边权训练)
#
# 与 DeepSeekMoE 相同的 expert 配置（64+2 shared, top_k=30）
# 差异仅在图聚合方式和边权学习机制
#
# Checkpoint: ./moe_checkpoints_64shared/{graph_hebbian,graph_grad}/
#
# Submit: sbatch scripts/slurm_graph_moe.sh
# ============================================================
#SBATCH --job-name=graph_moe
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
#SBATCH --array=0-17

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
MOE_TYPES=("graph_hebbian" "graph_grad")

MOE_IDX=$(( SLURM_ARRAY_TASK_ID / 9 ))
LAYER_POS=$(( SLURM_ARRAY_TASK_ID % 9 ))

MOE_TYPE="${MOE_TYPES[$MOE_IDX]}"
LAYER_IDX="${LAYERS[$LAYER_POS]}"

echo "============================================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "MoE type   : $MOE_TYPE"
echo "Layer      : layers.$LAYER_IDX.mlp"
echo "Config     : 64 experts (d_ff=344) + 2 shared, top_k_routed=30"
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
  --max_epochs         100 \
  --patience           5 \
  --min_delta          1e-4 \
  --lr                 1e-4 \
  --num_experts        64 \
  --expert_d_ff        344 \
  --max_active_experts 32 \
  --num_shared_experts 2 \
  --moe_type           "$MOE_TYPE" \
  --device             cuda \
  --save_dir           "./moe_checkpoints_64shared"

echo "Finished: $(date)"
