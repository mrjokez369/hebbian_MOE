#!/bin/bash
#SBATCH --job-name=efr_moe
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --account=cy324
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --mem=256G

set -eo pipefail

# 切换到项目根目录（确保相对路径正确）
cd /project/cy324/gz72/Research_2025_down/DeepSeek_Distillation

# logs 目录必须在 sbatch 提交前已存在，这里做一次保险性创建
mkdir -p logs

# conda 激活脚本内部存在未定义变量，暂时关闭 nounset 检查
set +u
source /project/cy324/gz72/anaconda3/bin/activate
conda activate base
set -u

CACHE_ROOT="/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/model"
export HF_HOME="$CACHE_ROOT"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export HF_HUB_CACHE="$CACHE_ROOT/hub"

MODEL_PATH="$CACHE_ROOT/deepseek-llm-7b-base"

python - <<'PY'
import sys
import huggingface_hub
import transformers
print("python:", sys.executable)
print("huggingface_hub:", huggingface_hub.__version__)
print("transformers:", transformers.__version__)
PY

# 多层蒸馏：跳过前3层（dense）和后2层（dense），蒸馏 layers.3~27 的 MLP
# DeepSeek-LLM-7B-base: 30 layers, target = layers 3-27 (25 layers)
#
# 数据量估算（layer I/O 存 CPU RAM）:
#   50K samples × (128 × 4096 × 2 bytes) × 2(in+out) ≈ 100 GB
#   + teacher model + overhead → 需要 ~150-200 GB，256G 足够
#
# 训练时间估算 (with early stopping):
#   50K samples / batch_size 32 = 1562 batches/epoch
#   浅层 ~5-8 epochs early stop, 深层可能跑满 30 epochs
#   平均 ~15 epochs/layer × ~0.5s/step × 1562 steps/epoch ≈ 3.3h/layer
#   25 layers × 3.3h ≈ 82h ≈ 3.4 天
#
# Checkpoint 路径: ./moe_checkpoints/efr_moe/
python scripts/efr_moe_distill_deepseek.py \
  --model_path "$MODEL_PATH" \
  --cache_dir "$HF_DATASETS_CACHE" \
  --skip_first 3 \
  --skip_last 2 \
  --seq_len 128 \
  --train_samples 50000 \
  --val_samples 5000 \
  --batch_size 32 \
  --max_epochs 30 \
  --patience 3 \
  --min_delta 1e-4 \
  --lr 1e-4 \
  --num_experts 16 \
  --top_k_peaks 3 \
  --max_active_experts 8 \
  --moe_type efr_moe \
  --device cuda \
  --save_dir "./moe_checkpoints"
