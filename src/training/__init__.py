"""
Training module for distillation
"""

from .dense_to_moe_trainer import DenseToMoETrainer
from .moe_to_moe_trainer import MoEToMoETrainer
from .distillation_losses import (
    compute_hidden_distillation_loss,
    compute_kl_divergence_loss,
    compute_routing_distillation_loss
)

__all__ = [
    'DenseToMoETrainer',
    'MoEToMoETrainer',
    'compute_hidden_distillation_loss',
    'compute_kl_divergence_loss',
    'compute_routing_distillation_loss',
]
