# Quick Start Guide

## Setup (5 minutes)

### 1. Install Dependencies

```bash
# Create environment
conda create -n deepseek-distill python=3.10 -y
conda activate deepseek-distill

# Install packages
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

## Quick Test Run (10 minutes)

### Option A: Dense → MoE (Recommended for testing)

```bash
# Edit config for quick test (optional)
# Set max_samples: 1000 in configs/dense_to_moe_config.yaml

# Run training
python train_dense_to_moe.py --config configs/dense_to_moe_config.yaml
```

### Option B: Test with Smaller Model

Create a test config `configs/test_config.yaml`:

```yaml
student_model:
  vocab_size: 32000
  d_model: 256        # Smaller
  num_layers: 4       # Fewer layers
  num_experts: 4      # Fewer experts
  d_ff: 1024
  top_k: 2
  max_seq_len: 512
  dropout: 0.1

teacher_model:
  name: "deepseek-ai/deepseek-coder-6.7b-base"

tokenizer:
  name: "deepseek-ai/deepseek-coder-6.7b-base"

dataset:
  name: "wikitext"
  max_length: 256
  batch_size: 4
  num_workers: 2
  max_samples: 500    # Very small for testing

training:
  num_epochs: 1
  router_lr: 3.0e-4
  expert_lr: 1.0e-4
  lr: 1.0e-4
  use_wandb: false    # Disable for testing
  log_interval: 10
  save_interval: 100
  checkpoint_dir: "./ckpts/test"

hardware:
  device: "cuda"
  precision: "bf16"
```

Then run:

```bash
python train_dense_to_moe.py --config configs/test_config.yaml
```

## HPC Submission

### For Dense → MoE

```bash
# Make script executable
chmod +x scripts/slurm_dense_to_moe.sh

# Submit job
sbatch scripts/slurm_dense_to_moe.sh

# Check status
squeue -u $USER

# View logs
tail -f logs/slurm_*.out
```

### For MoE → MoE

```bash
chmod +x scripts/slurm_moe_to_moe.sh
sbatch scripts/slurm_moe_to_moe.sh
```

## Monitor Training

### Using WandB (Recommended)

1. Login to WandB:
```bash
wandb login
```

2. Enable in config:
```yaml
training:
  use_wandb: true
  wandb_project: "deepseek-distillation"
```

3. View at: https://wandb.ai/

### Using TensorBoard

```bash
tensorboard --logdir logs/ --port 6006
```

## Evaluation

After training completes:

```bash
# Evaluate best checkpoint
python evaluate.py \
    --config configs/dense_to_moe_config.yaml \
    --checkpoint ckpts/dense_to_moe/best_model.pt \
    --output results/eval.json

# View results
cat results/eval.json
```

## Common Issues

### 1. Out of Memory

**Solution**: Reduce batch size or model size in config

```yaml
dataset:
  batch_size: 2  # Reduce from 8

student_model:
  d_model: 512   # Reduce from 768
  num_layers: 8  # Reduce from 12
```

### 2. Teacher Model Download Fails

**Solution**: Pre-download models

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# This will cache the model
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-6.7b-base")
model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-6.7b-base")
```

### 3. CUDA Out of Memory on HPC

**Solution**: Request more GPU memory in SLURM script

```bash
#SBATCH --gres=gpu:a100:4  # Request specific GPU type
#SBATCH --mem=256G          # More RAM
```

### 4. Dataset Download Slow

**Solution**: Pre-download to cache

```python
from datasets import load_dataset

# Download to cache directory
ds = load_dataset('wikitext', 'wikitext-103-raw-v1', cache_dir='./cache')
```

## Next Steps

1. **Tune Hyperparameters**: Adjust learning rates, loss weights in config
2. **Scale Up**: Increase model size, dataset size for full training
3. **Experiment**: Try different datasets (C4, GSM8K)
4. **Analyze**: Use evaluation metrics to understand model behavior

## Estimated Training Times

| Configuration | GPUs | Time | Notes |
|--------------|------|------|-------|
| Test (500 samples) | 1x V100 | 10 min | Quick validation |
| Dense→MoE (WikiText) | 4x V100 | 24 hours | Full training |
| MoE→MoE (C4 subset) | 8x A100 | 72 hours | Large-scale |

## Help

For issues:
1. Check logs in `logs/` directory
2. Review configuration files
3. Verify GPU availability: `nvidia-smi`
4. Check HuggingFace cache: `ls -lh cache/`

## Resource Requirements

### Minimum (Testing)
- 1x GPU (16GB VRAM)
- 32GB RAM
- 50GB storage

### Recommended (Dense→MoE)
- 4x GPU (V100 or A100)
- 128GB RAM
- 500GB storage

### Required (MoE→MoE)
- 8x GPU (A100 80GB)
- 256GB RAM
- 1TB storage

Good luck with your distillation experiments!
