#!/bin/bash
# ============================================================
# EFR-MoE: 64 fine-grained experts + 2 shared experts
# (layers 19-27, 9 parallel jobs)
#
# Design vs 16-expert baseline:
#   experts   : 16  → 64   (fine-grained, expert_d_ff: 1376 → 344)
#   shared    :  0  →  2   (always-activated, DeepSeekMoE style)
#   max_active:  8  → 32   (same active compute ~90M per token)
#   top_k_peaks: 3  →  5   (finer ring supports more peaks)
#   r_min/max : auto-scaled ×4 by create_moe() (0.5→2.0, 3.0→12.0)
#   sigma     : auto-scaled ×4 by create_moe() (1.0→4.0)
#
# Total params per layer: ~197M → ~203M  (comparable)
#
# Checkpoint: ./moe_checkpoints_64shared/efr_moe/
#
# Submit: sbatch scripts/slurm_efr_64shared.sh
# ============================================================
#SBATCH --job-name=efr_64shared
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
echo "Config     : 64 experts (d_ff=344) + 2 shared, max_active=32"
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
  --top_k_peaks        5 \
  --num_shared_experts 2 \
  --moe_type           efr_moe \
  --device             cuda \
  --save_dir           "./moe_checkpoints_64shared"

echo "Finished: $(date)"
