#!/bin/bash
#SBATCH --job-name=efr_stageB
#SBATCH --output=logs/stage_b_%j.out
#SBATCH --error=logs/stage_b_%j.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00

# ==========================================================
# Stage B: 模型组装 + 联合微调 + Expert 激活分析
#
# 需要 4× GPU 来装载完整的组装模型：
#   - 原始模型非 MoE 部分 ~10GB
#   - 25 个 EFR-MoE 层 (16 experts × full d_ff) ~75GB
#   - 总计 ~85GB (fp16)，需分布在多块 GPU 上
#
# Stage B 微调参数量远小于总参数量（冻结非 MoE 层）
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

echo "============================================"
echo "Stage B: Assembly + Joint Fine-tuning"
echo "Node: $(hostname)"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

python scripts/efr_moe_stage_b.py \
  --model_path "$MODEL_PATH" \
  --checkpoint_dir "./efr_moe_checkpoints" \
  --cache_dir "$HF_DATASETS_CACHE" \
  --skip_first 3 \
  --skip_last 2 \
  --seq_len 128 \
  --train_samples 10000 \
  --val_samples 2000 \
  --batch_size 4 \
  --stage_b_epochs 3 \
  --stage_b_lr 1e-5 \
  --kl_temperature 2.0 \
  --stage_b_save_dir "./stage_b_checkpoints" \
  --output_json "./stage_b_results.json" \
  --device cuda
