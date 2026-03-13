#!/bin/bash
#SBATCH --job-name=efr_eval
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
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
# Benchmark 评估
#
# 在 Stage B 完成后运行
# 同时评估 EFR-MoE 模型和原始 teacher 基线
#
# 需要先安装: pip install lm-eval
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
EFR_MODEL="./stage_b_checkpoints/assembled_model"

echo "============================================"
echo "Benchmark Evaluation"
echo "Node: $(hostname)"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

python scripts/eval_benchmarks.py \
  --model_path "$EFR_MODEL" \
  --baseline_path "$MODEL_PATH" \
  --tasks "mmlu,hellaswag,arc_challenge,winogrande,gsm8k" \
  --batch_size 8 \
  --output_dir "./evaluation_results" \
  --device cuda
