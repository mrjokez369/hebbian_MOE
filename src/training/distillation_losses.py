"""
Distillation loss functions for CL-MoE training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


def compute_hidden_distillation_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    loss_type: str = 'mse'
) -> torch.Tensor:
    """
    Compute distillation loss between hidden states.

    Args:
        student_hidden: Student hidden states [batch_size, seq_len, d_model]
        teacher_hidden: Teacher hidden states [batch_size, seq_len, d_model_teacher]
        loss_type: 'mse' or 'cosine'

    Returns:
        Loss scalar
    """
    # Project to same dimension if needed
    if student_hidden.shape[-1] != teacher_hidden.shape[-1]:
        # Simple linear projection
        projection = nn.Linear(
            teacher_hidden.shape[-1],
            student_hidden.shape[-1],
            bias=False
        ).to(teacher_hidden.device)
        teacher_hidden = projection(teacher_hidden)

    if loss_type == 'mse':
        # Mean squared error
        loss = F.mse_loss(student_hidden, teacher_hidden)
    elif loss_type == 'cosine':
        # Cosine similarity loss
        student_norm = F.normalize(student_hidden, p=2, dim=-1)
        teacher_norm = F.normalize(teacher_hidden, p=2, dim=-1)
        similarity = (student_norm * teacher_norm).sum(dim=-1)
        loss = (1 - similarity).mean()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    return loss


def compute_kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0
) -> torch.Tensor:
    """
    Compute KL divergence loss between student and teacher output distributions.

    Args:
        student_logits: Student logits [batch_size, seq_len, vocab_size]
        teacher_logits: Teacher logits [batch_size, seq_len, vocab_size]
        temperature: Temperature for softening distributions

    Returns:
        Loss scalar
    """
    # Apply temperature
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)

    # KL divergence: D_KL(P || Q) = sum(P * log(P/Q))
    kl_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction='batchmean'
    )

    # Scale by temperature^2 to maintain magnitude
    kl_loss = kl_loss * (temperature ** 2)

    return kl_loss


def compute_routing_distillation_loss(
    student_routing_probs: torch.Tensor,
    teacher_routing_probs: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Compute KL divergence between student and teacher routing distributions.

    Args:
        student_routing_probs: Student routing probs [batch_size, seq_len, num_experts_student]
        teacher_routing_probs: Teacher routing probs [batch_size, seq_len, num_experts_teacher]
        temperature: Temperature for softening

    Returns:
        Loss scalar
    """
    # If different number of experts, we need to match dimensions
    # Simple strategy: take top-k from teacher and match with student's top-k
    if student_routing_probs.shape[-1] != teacher_routing_probs.shape[-1]:
        # Match by taking top-k from both and computing KL on renormalized distributions
        k = min(student_routing_probs.shape[-1], teacher_routing_probs.shape[-1])

        # Get top-k from both
        student_topk_probs, _ = torch.topk(student_routing_probs, k, dim=-1)
        teacher_topk_probs, _ = torch.topk(teacher_routing_probs, k, dim=-1)

        # Renormalize
        student_topk_probs = student_topk_probs / student_topk_probs.sum(dim=-1, keepdim=True)
        teacher_topk_probs = teacher_topk_probs / teacher_topk_probs.sum(dim=-1, keepdim=True)

        student_routing_probs = student_topk_probs
        teacher_routing_probs = teacher_topk_probs

    # Apply temperature
    student_log_probs = torch.log(student_routing_probs / temperature + 1e-9)
    teacher_probs = teacher_routing_probs / temperature
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)

    # KL divergence
    kl_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction='batchmean'
    )

    return kl_loss


def compute_layer_wise_distillation_loss(
    student_hidden_states: List[torch.Tensor],
    teacher_hidden_states: List[torch.Tensor],
    layer_mapping: List[Tuple[int, int]],
    loss_type: str = 'mse'
) -> torch.Tensor:
    """
    Compute layer-wise distillation loss with flexible layer mapping.

    Args:
        student_hidden_states: List of student hidden states per layer
        teacher_hidden_states: List of teacher hidden states per layer
        layer_mapping: List of (student_layer_id, teacher_layer_id) pairs
        loss_type: Type of loss ('mse' or 'cosine')

    Returns:
        Average loss across mapped layers
    """
    total_loss = 0.0
    num_pairs = len(layer_mapping)

    for student_idx, teacher_idx in layer_mapping:
        student_h = student_hidden_states[student_idx]
        teacher_h = teacher_hidden_states[teacher_idx]

        loss = compute_hidden_distillation_loss(student_h, teacher_h, loss_type)
        total_loss += loss

    return total_loss / num_pairs if num_pairs > 0 else torch.tensor(0.0)


def compute_load_balance_loss(
    routing_probs: torch.Tensor,
    num_experts: int
) -> torch.Tensor:
    """
    Compute load balance loss to encourage uniform expert utilization.

    Args:
        routing_probs: Routing probabilities [batch_size, seq_len, num_experts]
        num_experts: Number of experts

    Returns:
        Load balance loss
    """
    # Average probability per expert
    mean_probs = routing_probs.mean(dim=[0, 1])  # [num_experts]

    # Target uniform distribution
    target = torch.ones_like(mean_probs) / num_experts

    # Squared difference
    loss = ((mean_probs - target) ** 2).sum()

    return loss


def compute_total_distillation_loss(
    student_outputs: dict,
    teacher_outputs: dict,
    labels: torch.Tensor,
    loss_weights: dict,
    temperature: float = 2.0
) -> Tuple[torch.Tensor, dict]:
    """
    Compute total distillation loss combining multiple objectives.

    Args:
        student_outputs: Dictionary with student model outputs
        teacher_outputs: Dictionary with teacher model outputs
        labels: Ground truth labels (for hard loss)
        loss_weights: Dictionary of loss weight coefficients
        temperature: Temperature for KL divergence

    Returns:
        total_loss: Combined loss scalar
        loss_dict: Dictionary of individual loss components
    """
    loss_dict = {}

    # 1. Hard loss (cross-entropy with ground truth)
    if 'logits' in student_outputs and labels is not None:
        hard_loss = F.cross_entropy(
            student_outputs['logits'].view(-1, student_outputs['logits'].size(-1)),
            labels.view(-1),
            ignore_index=-100
        )
        loss_dict['hard_loss'] = hard_loss.item()
    else:
        hard_loss = torch.tensor(0.0)

    # 2. Soft loss (KL divergence from teacher logits)
    if 'logits' in student_outputs and 'logits' in teacher_outputs:
        soft_loss = compute_kl_divergence_loss(
            student_outputs['logits'],
            teacher_outputs['logits'],
            temperature=temperature
        )
        loss_dict['soft_loss'] = soft_loss.item()
    else:
        soft_loss = torch.tensor(0.0)

    # 3. Hidden state distillation
    if 'hidden_states' in student_outputs and 'hidden_states' in teacher_outputs:
        hidden_loss = compute_hidden_distillation_loss(
            student_outputs['hidden_states'][-1],
            teacher_outputs['hidden_states'][-1]
        )
        loss_dict['hidden_loss'] = hidden_loss.item()
    else:
        hidden_loss = torch.tensor(0.0)

    # 4. Routing distillation (if MoE teacher)
    if 'routing_probs' in teacher_outputs and 'routing_info' in student_outputs:
        # Average routing loss across layers
        routing_losses = []
        for student_route in student_outputs['routing_info']:
            routing_loss = compute_routing_distillation_loss(
                student_route['routing_probs'],
                teacher_outputs['routing_probs']
            )
            routing_losses.append(routing_loss)

        routing_loss = torch.stack(routing_losses).mean()
        loss_dict['routing_loss'] = routing_loss.item()
    else:
        routing_loss = torch.tensor(0.0)

    # 5. Load balance loss
    if 'routing_info' in student_outputs:
        load_balance_losses = []
        for route_info in student_outputs['routing_info']:
            lb_loss = compute_load_balance_loss(
                route_info['routing_probs'],
                route_info['routing_probs'].shape[-1]
            )
            load_balance_losses.append(lb_loss)

        load_balance_loss = torch.stack(load_balance_losses).mean()
        loss_dict['load_balance_loss'] = load_balance_loss.item()
    else:
        load_balance_loss = torch.tensor(0.0)

    # Combine losses with weights
    total_loss = (
        loss_weights.get('hard', 0.5) * hard_loss +
        loss_weights.get('soft', 0.5) * soft_loss +
        loss_weights.get('hidden', 0.1) * hidden_loss +
        loss_weights.get('routing', 0.1) * routing_loss +
        loss_weights.get('load_balance', 0.01) * load_balance_loss
    )

    loss_dict['total_loss'] = total_loss.item()

    return total_loss, loss_dict
