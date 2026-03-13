"""
Evaluation module for CL-MoE models
"""

from .metrics import (
    compute_perplexity,
    compute_routing_metrics,
    compute_representation_similarity,
    evaluate_model
)

__all__ = [
    'compute_perplexity',
    'compute_routing_metrics',
    'compute_representation_similarity',
    'evaluate_model',
]
