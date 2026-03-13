"""
Evaluation metrics for distillation quality and model performance
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
import numpy as np
from tqdm import tqdm
import math


def compute_perplexity(
    model,
    dataloader: DataLoader,
    device: str = 'cuda'
) -> float:
    """
    Compute perplexity on a dataset.

    Args:
        model: Language model
        dataloader: DataLoader
        device: Device

    Returns:
        Perplexity score
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing perplexity"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Get logits
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs.logits

            # Shift for language modeling
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            # Compute loss
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none'
            )

            # Apply mask
            loss = loss.view(shift_labels.shape)
            loss = (loss * shift_mask).sum()

            total_loss += loss.item()
            total_tokens += shift_mask.sum().item()

    # Compute perplexity
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return perplexity


def compute_routing_metrics(
    routing_probs: torch.Tensor,
    num_experts: int
) -> Dict[str, float]:
    """
    Compute routing quality metrics.

    Args:
        routing_probs: Routing probabilities [batch_size, seq_len, num_experts]
        num_experts: Number of experts

    Returns:
        Dictionary of metrics
    """
    # Average probability per expert
    mean_probs = routing_probs.mean(dim=[0, 1])  # [num_experts]

    # Shannon entropy (normalized)
    entropy = -(mean_probs * torch.log(mean_probs + 1e-9)).sum()
    max_entropy = math.log(num_experts)
    normalized_entropy = (entropy / max_entropy).item()

    # Gini coefficient (inequality measure)
    sorted_probs, _ = torch.sort(mean_probs)
    n = len(sorted_probs)
    cumsum = torch.cumsum(sorted_probs, dim=0)
    gini = (n + 1 - 2 * torch.sum(cumsum) / cumsum[-1]) / n
    gini = gini.item()

    # Expert utilization (ratio of experts used > threshold)
    threshold = 1.0 / (num_experts * 2)  # Half of uniform
    active_experts = (mean_probs > threshold).float().mean().item()

    # Load balance variance
    uniform_prob = 1.0 / num_experts
    load_variance = ((mean_probs - uniform_prob) ** 2).mean().item()

    return {
        'routing_entropy': normalized_entropy,
        'gini_coefficient': gini,
        'active_expert_ratio': active_experts,
        'load_variance': load_variance
    }


def compute_representation_similarity(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    metric: str = 'cosine'
) -> float:
    """
    Compute similarity between student and teacher representations.

    Args:
        student_hidden: Student hidden states [batch_size, seq_len, d_model]
        teacher_hidden: Teacher hidden states [batch_size, seq_len, d_model_teacher]
        metric: 'cosine' or 'l2'

    Returns:
        Similarity score
    """
    # Flatten
    student_flat = student_hidden.reshape(-1, student_hidden.size(-1))
    teacher_flat = teacher_hidden.reshape(-1, teacher_hidden.size(-1))

    # Project if dimensions don't match
    if student_flat.shape[-1] != teacher_flat.shape[-1]:
        # Simple projection
        teacher_flat = teacher_flat[:, :student_flat.shape[-1]]

    if metric == 'cosine':
        # Cosine similarity
        student_norm = F.normalize(student_flat, p=2, dim=-1)
        teacher_norm = F.normalize(teacher_flat, p=2, dim=-1)
        similarity = (student_norm * teacher_norm).sum(dim=-1).mean()
        return similarity.item()

    elif metric == 'l2':
        # Negative L2 distance (higher is better)
        l2_dist = torch.norm(student_flat - teacher_flat, p=2, dim=-1).mean()
        return -l2_dist.item()

    else:
        raise ValueError(f"Unknown metric: {metric}")


@torch.no_grad()
def evaluate_model(
    model,
    teacher_model,
    dataloader: DataLoader,
    device: str = 'cuda',
    compute_routing: bool = True
) -> Dict[str, float]:
    """
    Comprehensive evaluation of student model.

    Args:
        model: Student model
        teacher_model: Teacher model (for comparison)
        dataloader: Evaluation dataloader
        device: Device
        compute_routing: Whether to compute routing metrics

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    if teacher_model is not None:
        teacher_model.eval()

    total_loss = 0.0
    total_tokens = 0
    all_routing_probs = []
    representation_similarities = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        # Student forward
        student_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_hidden_states=True
        )

        # Teacher forward
        if teacher_model is not None:
            teacher_outputs = teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

            # Compute representation similarity
            similarity = compute_representation_similarity(
                student_outputs['hidden_states'][-1],
                teacher_outputs.hidden_states[-1]
            )
            representation_similarities.append(similarity)

        # Compute loss
        logits = student_outputs['logits']
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction='none'
        )

        loss = loss.view(shift_labels.shape)
        loss = (loss * shift_mask).sum()

        total_loss += loss.item()
        total_tokens += shift_mask.sum().item()

        # Collect routing info
        if compute_routing and 'routing_info' in student_outputs:
            for route_info in student_outputs['routing_info']:
                all_routing_probs.append(route_info['routing_probs'].cpu())

    # Compute perplexity
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    metrics = {
        'perplexity': perplexity,
        'avg_loss': avg_loss,
    }

    # Representation similarity
    if representation_similarities:
        metrics['representation_similarity'] = np.mean(representation_similarities)

    # Routing metrics
    if compute_routing and all_routing_probs:
        # Concatenate all routing probs
        all_routing_probs = torch.cat(all_routing_probs, dim=0)
        num_experts = all_routing_probs.shape[-1]

        routing_metrics = compute_routing_metrics(all_routing_probs, num_experts)
        metrics.update(routing_metrics)

        # Null-space capacity
        if hasattr(model, 'get_all_null_space_stats'):
            null_space_stats = model.get_all_null_space_stats()
            avg_capacity = sum(
                sum(expert_caps.values()) / len(expert_caps)
                for expert_caps in null_space_stats.values()
            ) / len(null_space_stats)
            metrics['null_space_capacity'] = avg_capacity

    return metrics


def compare_models(
    student_model,
    teacher_model,
    dataloader: DataLoader,
    device: str = 'cuda'
) -> Dict[str, Dict[str, float]]:
    """
    Compare student and teacher models side-by-side.

    Args:
        student_model: Student model
        teacher_model: Teacher model
        dataloader: Evaluation dataloader
        device: Device

    Returns:
        Dictionary with metrics for both models
    """
    print("Evaluating student model...")
    student_metrics = evaluate_model(
        student_model,
        teacher_model=None,
        dataloader=dataloader,
        device=device
    )

    print("Evaluating teacher model...")
    teacher_metrics = {
        'perplexity': compute_perplexity(teacher_model, dataloader, device)
    }

    # Compute relative performance
    perplexity_ratio = student_metrics['perplexity'] / teacher_metrics['perplexity']

    return {
        'student': student_metrics,
        'teacher': teacher_metrics,
        'comparison': {
            'perplexity_ratio': perplexity_ratio,
            'perplexity_gap': student_metrics['perplexity'] - teacher_metrics['perplexity']
        }
    }
