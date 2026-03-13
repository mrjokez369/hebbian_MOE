#!/bin/bash
# ============================================================
# DeepSeekMoE + 自适应 K（排序曲率法）
#
# 核心改动：以固定 top-K 替换为曲率 elbow 自适应 K
#   - router 输出降序排列，rank=0 为 peak
#   - 二阶差分找 elbow（下降速率最突然放缓处）
#   - k = clamp(elbow+2, 1, 30)，随输入动态变化
#   - 结构与 DeepSeekMoE 相同（64+2 shared, max_k_routed=30）
#
# 对比基准：deepseek（固定 top-30）
# Checkpoint: ./moe_checkpoints_64shared/deepseek_adaptive/
#
# Submit: sbatch scripts/slurm_deepseek_adaptive.sh
# ============================================================
#SBATCH --job-name=ds_adaptive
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
echo "MoE type   : deepseek_adaptive (曲率 elbow 自适应 K)"
echo "Layer      : layers.$LAYER_IDX.mlp"
echo "Config     : 64 experts (d_ff=344) + 2 shared, max_k_routed=30, min_k=1"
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
  --moe_type           deepseek_adaptive \
  --device             cuda \
  --save_dir           "./moe_checkpoints_64shared"

echo "Finished: $(date)"
