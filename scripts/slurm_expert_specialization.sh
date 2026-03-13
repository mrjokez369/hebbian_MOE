#!/bin/bash
# ============================================================
# Expert Specialization Analysis
#
# 分析 DeepSeekMoE 与 GraphMoE-Hebbian 在不同文本类别下的
# expert 激活特异性
#
# 输出（./expert_analysis/）：
#   heatmap_{method}_L{layer}.png         -- 激活率热图
#   specialization_{method}_L{layer}.png  -- 特异性分布
#   graph_embedding_layer{layer}.png      -- Hebbian图结构降维（仅Hebbian）
#   specialization_comparison_layer{layer}.png
#   summary_L{layer}.json
#
# 默认分析 layers 19, 22, 25（代表性层）
# Task 0: layer 19
# Task 1: layer 22
# Task 2: layer 25
#
# Submit: sbatch scripts/slurm_expert_specialization.sh
# ============================================================
#SBATCH --job-name=expert_spec
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-04:00:00
#SBATCH --mem=256G
#SBATCH --array=0-2

set -eo pipefail

cd /project/cy324/gz72/Research_2025_down/DeepSeek_Distillation
mkdir -p logs expert_analysis

set +u
source /project/cy324/gz72/anaconda3/bin/activate
conda activate base
set -u

CACHE_ROOT="/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/model"
export HF_HOME="$CACHE_ROOT"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export HF_HUB_CACHE="$CACHE_ROOT/hub"

MODEL_PATH="$CACHE_ROOT/deepseek-llm-7b-base"

LAYERS=(19 22 25)
LAYER_IDX="${LAYERS[$SLURM_ARRAY_TASK_ID]}"

echo "============================================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "Layer      : $LAYER_IDX"
echo "Node       : $(hostname)"
echo "Start time : $(date)"
echo "============================================================"

python scripts/analyze_expert_specialization.py \
  --model_path    "$MODEL_PATH" \
  --cache_dir     "$HF_DATASETS_CACHE" \
  --layer_idx     "$LAYER_IDX" \
  --n_per_cat     300 \
  --batch_size    8 \
  --seq_len       128 \
  --num_experts   64 \
  --expert_d_ff   344 \
  --num_shared    2 \
  --top_k         6 \
  --ckpt_deepseek "./moe_checkpoints_k6/deepseek/deepseek/layers_{layer}_mlp/best_model.pt" \
  --ckpt_hebbian  "./moe_checkpoints_k6/graph_hebbian/graph_hebbian/layers_{layer}_mlp/best_model.pt" \
  --out_dir       "./expert_analysis" \
  --device        cuda

echo "Finished: $(date)"
