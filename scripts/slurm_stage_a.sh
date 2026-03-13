#!/bin/bash
#SBATCH --job-name=efr_stageA
#SBATCH --output=logs/stage_a_%A_%a.out
#SBATCH --error=logs/stage_a_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --array=3-27

# ==========================================================
# Stage A: 并行逐层蒸馏
#
# 使用 SLURM job array，每个 task 蒸馏一个目标层
# --array=3-27 对应 layers.3.mlp ~ layers.27.mlp（共 25 层）
# 每个 task 独立申请 1 块 GPU
#
# 资源估算（每个 task）：
#   - GPU: 1× A100 80G（teacher ~14GB + student ~3GB）
#   - RAM: ~128G（teacher I/O 提取：50K × 128 × 4096 × 4 bytes × 2 ≈ 50GB）
#   - 时间: 浅层 ~4h（early stop ~10 epochs），深层 ~12h（~30 epochs）
# ==========================================================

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
LAYER_IDX=$SLURM_ARRAY_TASK_ID

echo "============================================"
echo "Stage A: Distilling layer ${LAYER_IDX}"
echo "Job array ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname), GPU: ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

python scripts/efr_moe_distill_deepseek.py \
  --model_path "$MODEL_PATH" \
  --cache_dir "$HF_DATASETS_CACHE" \
  --layer_idx "$LAYER_IDX" \
  --seq_len 128 \
  --train_samples 50000 \
  --val_samples 5000 \
  --batch_size 32 \
  --max_epochs 1000 \
  --patience 3 \
  --min_delta 1e-3 \
  --lr 1e-4 \
  --num_experts 16 \
  --top_k_peaks 3 \
  --device cuda \
  --save_dir "./efr_moe_checkpoints"

echo "Layer ${LAYER_IDX} distillation complete."
