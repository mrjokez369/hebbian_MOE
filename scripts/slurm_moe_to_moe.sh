#!/bin/bash
#SBATCH --job-name=moe-to-moe
#SBATCH --nodes=2
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --mem=256G
#SBATCH --partition=gpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# MoE → MoE requires more resources due to large teacher model

# Load modules (adjust for your HPC)
module load cuda/12.1
module load python/3.10
module load gcc/11.2.0
module load nccl/2.18.0

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate deepseek-distill

# Set environment variables
export TRANSFORMERS_CACHE=./cache
export HF_HOME=./cache
export TOKENIZERS_PARALLELISM=false

# Multi-node setup
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
echo "GPUs per node: $SLURM_GPUS_ON_NODE"
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "Start time: $(date)"

# Navigate to project directory
cd $SLURM_SUBMIT_DIR

# Run training with distributed setup
python train_moe_to_moe.py \
    --config configs/moe_to_moe_config.yaml

echo "End time: $(date)"
