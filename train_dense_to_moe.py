"""
Training script for Dense -> MoE Distillation
"""

import argparse
import yaml
import logging
import torch
from pathlib import Path
from transformers import AutoTokenizer

from src.models import CLMoEModel
from src.data import create_dataloader_from_config
from src.training import DenseToMoETrainer


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    # Set device
    device = config['hardware']['device']
    if not torch.cuda.is_available() and device == 'cuda':
        logger.warning("CUDA not available, falling back to CPU")
        device = 'cpu'

    # Load tokenizer
    tokenizer_name = config['tokenizer']['name']
    logger.info(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    # Update vocab size in config
    config['student_model']['vocab_size'] = len(tokenizer)

    # Create student model
    logger.info("Creating student model...")
    student_model = CLMoEModel(
        **config['student_model']
    )

    num_params = sum(p.numel() for p in student_model.parameters())
    logger.info(f"Student model created with {num_params / 1e6:.2f}M parameters")

    # Create dataloaders
    logger.info("Loading datasets...")
    train_dataloader = create_dataloader_from_config(
        config=config['dataset'],
        tokenizer=tokenizer,
        split='train'
    )

    val_dataloader = create_dataloader_from_config(
        config=config['dataset'],
        tokenizer=tokenizer,
        split='validation'
    )

    logger.info(f"Train batches: {len(train_dataloader)}")
    logger.info(f"Val batches: {len(val_dataloader)}")

    # Create trainer
    logger.info("Initializing trainer...")
    trainer = DenseToMoETrainer(
        student_model=student_model,
        teacher_model_name=config['teacher_model']['name'],
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config['training'],
        device=device
    )

    # Load checkpoint if specified
    if args.checkpoint:
        logger.info(f"Loading checkpoint from {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)

    # Start training
    logger.info("Starting training...")
    trainer.train(num_epochs=config['training']['num_epochs'])

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Dense -> MoE distillation")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dense_to_moe_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    args = parser.parse_args()
    main(args)
