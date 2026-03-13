"""
Evaluation script for distilled models
"""

import argparse
import yaml
import logging
import torch
import json
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.models import CLMoEModel
from src.data import create_dataloader_from_config
from src.evaluation import evaluate_model, compare_models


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

    # Create student model
    logger.info("Creating student model...")
    config['student_model']['vocab_size'] = len(tokenizer)
    student_model = CLMoEModel(**config['student_model'])

    # Load checkpoint
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    student_model.load_state_dict(checkpoint['model_state_dict'])
    student_model = student_model.to(device)
    student_model.eval()

    # Load test dataloader
    logger.info("Loading test dataset...")
    test_dataloader = create_dataloader_from_config(
        config=config['dataset'],
        tokenizer=tokenizer,
        split='test'
    )

    # Evaluate student model
    if args.compare_teacher:
        # Load teacher model for comparison
        logger.info("Loading teacher model for comparison...")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            config['teacher_model']['name'],
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        )
        teacher_model.eval()

        # Compare models
        logger.info("Comparing student and teacher models...")
        results = compare_models(
            student_model=student_model,
            teacher_model=teacher_model,
            dataloader=test_dataloader,
            device=device
        )
    else:
        # Evaluate student only
        logger.info("Evaluating student model...")
        results = {
            'student': evaluate_model(
                model=student_model,
                teacher_model=None,
                dataloader=test_dataloader,
                device=device,
                compute_routing=True
            )
        }

    # Print results
    logger.info("\n" + "="*50)
    logger.info("EVALUATION RESULTS")
    logger.info("="*50)

    for model_name, metrics in results.items():
        logger.info(f"\n{model_name.upper()}:")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {metric_name}: {value:.4f}")
            else:
                logger.info(f"  {metric_name}: {value}")

    # Save results to file
    output_path = Path(args.output) if args.output else Path("evaluation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate distilled model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--compare-teacher",
        action="store_true",
        help="Compare with teacher model"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Path to save evaluation results"
    )

    args = parser.parse_args()
    main(args)
