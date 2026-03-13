#!/bin/bash
#SBATCH --job-name=dense-to-moe
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# Load modules (adjust for your HPC)
module load cuda/12.1
module load python/3.10
module load gcc/11.2.0

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate deepseek-distill

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TRANSFORMERS_CACHE=./cache
export HF_HOME=./cache
export TOKENIZERS_PARALLELISM=false

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start time: $(date)"

# Navigate to project directory
cd $SLURM_SUBMIT_DIR

# Run training
python train_dense_to_moe.py \
    --config configs/dense_to_moe_config.yaml

echo "End time: $(date)"
