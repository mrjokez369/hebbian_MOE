# DeepSeek Distillation into Continual-Learning MoE Framework

This project implements knowledge distillation from DeepSeek models into a custom Continual-Learning Mixture-of-Experts (CL-MoE) architecture.

## Project Overview

This framework supports two distillation scenarios:

1. **Dense → MoE**: Distilling DeepSeek-Coder-6.7B (dense model) into CL-MoE
2. **MoE → MoE**: Distilling DeepSeek-V2 (MoE model) into CL-MoE, including routing behavior

## Key Features

- **Energy-Field Router**: Spatial positioning-based routing mechanism
- **Null-Space Tracking**: Monitor remaining capacity for continual learning
- **Multi-Loss Distillation**: Combines hard loss, soft loss, hidden state distillation, and routing distillation
- **Temperature Annealing**: Gradual temperature reduction for better routing learning
- **Comprehensive Evaluation**: Perplexity, routing metrics, load balance, and representation similarity

## Directory Structure

```
DeepSeek_Distillation/
├── configs/                  # Configuration files
│   ├── dense_to_moe_config.yaml
│   └── moe_to_moe_config.yaml
├── src/
│   ├── models/              # Model implementations
│   │   ├── router.py        # Energy-field router
│   │   ├── cl_moe.py        # CL-MoE model
│   │   └── __init__.py
│   ├── data/                # Data loading
│   │   ├── data_loader.py
│   │   └── __init__.py
│   ├── training/            # Training logic
│   │   ├── distillation_losses.py
│   │   ├── dense_to_moe_trainer.py
│   │   ├── moe_to_moe_trainer.py
│   │   └── __init__.py
│   └── evaluation/          # Evaluation metrics
│       ├── metrics.py
│       └── __init__.py
├── data/                    # Dataset storage
├── cache/                   # HuggingFace cache
├── logs/                    # Training logs
├── ckpts/                   # Model checkpoints
├── train_dense_to_moe.py   # Dense→MoE training script
├── train_moe_to_moe.py     # MoE→MoE training script
├── evaluate.py             # Evaluation script
├── requirements.txt
└── README.md
```

## Installation

### 1. Environment Setup

```bash
# Create virtual environment (recommended)
conda create -n deepseek-distill python=3.10
conda activate deepseek-distill

# Install dependencies
pip install -r requirements.txt
```

### 2. Optional: Flash Attention (for better performance)

```bash
# Requires CUDA
pip install flash-attn --no-build-isolation
```

## Usage

### Training Dense → MoE

```bash
python train_dense_to_moe.py --config configs/dense_to_moe_config.yaml
```

#### Resume from checkpoint:

```bash
python train_dense_to_moe.py \
    --config configs/dense_to_moe_config.yaml \
    --checkpoint ckpts/dense_to_moe/checkpoint_step_10000.pt
```

### Training MoE → MoE

```bash
python train_moe_to_moe.py --config configs/moe_to_moe_config.yaml
```

### Evaluation

```bash
# Evaluate student model only
python evaluate.py \
    --config configs/dense_to_moe_config.yaml \
    --checkpoint ckpts/dense_to_moe/best_model.pt \
    --output results/dense_to_moe_eval.json

# Compare with teacher model
python evaluate.py \
    --config configs/dense_to_moe_config.yaml \
    --checkpoint ckpts/dense_to_moe/best_model.pt \
    --compare-teacher \
    --output results/comparison.json
```

## Configuration

### Key Configuration Parameters

#### Model Configuration

```yaml
student_model:
  d_model: 768           # Hidden dimension
  num_layers: 12         # Number of MoE layers
  num_experts: 8         # Number of experts per layer
  top_k: 4               # Number of active experts
  router_config:
    temperature: 2.0     # Initial routing temperature
    spatial_dim: 64      # Spatial embedding dimension
```

#### Training Configuration

```yaml
training:
  num_epochs: 10
  router_lr: 3.0e-4      # Router learning rate
  expert_lr: 1.0e-4      # Expert learning rate

  loss_weights:
    hard: 0.5            # Ground truth loss
    soft: 0.5            # Teacher KL loss
    hidden: 0.1          # Hidden state distillation
    routing: 0.1         # Routing distillation (MoE→MoE)
    load_balance: 0.01   # Load balance regularization
```

#### Dataset Configuration

```yaml
dataset:
  name: "wikitext"       # wikitext, c4, or gsm8k
  max_length: 512
  batch_size: 8
  max_samples: null      # null for full dataset
```

## HPC Usage

This project is designed for HPC environments with GPUs. Example SLURM script:

```bash
#!/bin/bash
#SBATCH --job-name=deepseek-distill
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --mem=64G

module load cuda/12.1
module load python/3.10

conda activate deepseek-distill

# For Dense → MoE
python train_dense_to_moe.py --config configs/dense_to_moe_config.yaml

# For MoE → MoE (requires more GPUs)
python train_moe_to_moe.py --config configs/moe_to_moe_config.yaml
```

## Supported Datasets

1. **WikiText-103**: Language modeling (100M tokens)
2. **C4**: General text modeling (streaming, large-scale)
3. **GSM8K**: Math reasoning (evaluation)

## Evaluation Metrics

### Representation Quality
- **Perplexity**: Language modeling performance
- **Representation Similarity**: Cosine similarity with teacher

### Routing Quality
- **Shannon Entropy**: Expert utilization diversity
- **Gini Coefficient**: Expert load inequality
- **Load Variance**: Deviation from uniform distribution
- **Active Expert Ratio**: Fraction of utilized experts

### Continual Learning
- **Null-Space Capacity**: Remaining capacity per expert

## Model Architecture

### CL-MoE Layer

```
Input → LayerNorm → Router (Energy-Field)
                      ↓
        [Expert 1, Expert 2, ..., Expert N]
                      ↓
              Weighted Aggregation
                      ↓
              Residual Connection → Output
```

### Energy-Field Router

- Fixed spatial positions for experts in latent space
- Token queries projected to spatial space
- Routing based on spatial distance (similarity)
- Temperature-controlled softmax for routing probabilities

## Logging and Monitoring

### Weights & Biases

Enable in config:

```yaml
training:
  use_wandb: true
  wandb_project: "deepseek-distillation"
  wandb_run_name: "dense-to-moe-wikitext"
```

Tracked metrics:
- Training/validation loss components
- Learning rate
- Routing temperature
- Expert utilization
- Null-space capacity

### TensorBoard

```bash
tensorboard --logdir logs/
```

## Troubleshooting

### Out of Memory (OOM)

1. Reduce batch size in config
2. Enable gradient checkpointing
3. Use mixed precision (bf16)
4. Reduce model size (num_layers, d_model)

### Slow Training

1. Increase batch size (if memory allows)
2. Use multiple GPUs with DDP
3. Enable flash-attention
4. Reduce logging frequency

### Poor Routing Balance

1. Increase load_balance loss weight
2. Adjust router learning rate
3. Anneal temperature more slowly
4. Increase spatial_dim

## Citation

If you use this code, please cite:

```bibtex
@misc{deepseek-clmoe-distillation,
  title={Distilling DeepSeek Models into Continual-Learning MoE},
  author={Your Name},
  year={2025},
  institution={Your Institution}
}
```

## References

- [DeepSeek-Coder](https://github.com/deepseek-ai/DeepSeek-Coder)
- [DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2)
- [Knowledge Distillation](https://arxiv.org/abs/1503.02531)
- [Mixture of Experts](https://arxiv.org/abs/1701.06538)

## License

MIT License

## Contact

For questions or issues, please open an issue on GitHub or contact the author.
