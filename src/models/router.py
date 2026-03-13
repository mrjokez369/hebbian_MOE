"""
Energy-Field Based Router for CL-MoE
Implements spatial positioning and energy-based routing mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EnergyFieldRouter(nn.Module):
    """
    Energy-field based router with fixed spatial expert positions.

    Args:
        d_model: Hidden dimension
        num_experts: Number of experts
        top_k: Number of experts to activate per token
        temperature: Temperature for softmax (annealed during training)
        spatial_dim: Dimension of spatial embedding space
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 4,
        temperature: float = 2.0,
        spatial_dim: int = 64
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.temperature = temperature
        self.spatial_dim = spatial_dim

        # Project input to spatial query space
        self.query_proj = nn.Linear(d_model, spatial_dim)

        # Fixed spatial positions for experts (learnable but slowly updated)
        self.expert_positions = nn.Parameter(
            torch.randn(num_experts, spatial_dim) * 0.01
        )

        # Energy field parameters
        self.energy_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor):
        """
        Route tokens to experts based on spatial distance.

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]

        Returns:
            routing_weights: Top-k routing weights [batch_size, seq_len, top_k]
            selected_experts: Top-k expert indices [batch_size, seq_len, top_k]
            all_scores: All expert scores for KL loss [batch_size, seq_len, num_experts]
        """
        batch_size, seq_len, _ = x.shape

        # Project to spatial query space
        query = self.query_proj(x)  # [B, S, spatial_dim]

        # Normalize query and expert positions
        query_norm = F.normalize(query, p=2, dim=-1)
        positions_norm = F.normalize(self.expert_positions, p=2, dim=-1)

        # Compute similarity (negative distance acts as energy)
        # Higher similarity = closer = higher routing probability
        logits = torch.matmul(query_norm, positions_norm.t())  # [B, S, num_experts]
        logits = logits * self.energy_scale

        # Apply temperature
        logits = logits / self.temperature

        # Compute routing probabilities
        routing_probs = F.softmax(logits, dim=-1)

        # Select top-k experts
        top_k_probs, top_k_indices = torch.topk(
            routing_probs, self.top_k, dim=-1
        )

        # Renormalize top-k weights
        top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-9)

        return top_k_probs, top_k_indices, routing_probs

    def set_temperature(self, temperature: float):
        """Update routing temperature (for annealing)"""
        self.temperature = temperature

    def get_load_balance_loss(self, routing_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute load balance loss to encourage uniform expert utilization.

        Args:
            routing_probs: Full routing probabilities [batch_size, seq_len, num_experts]

        Returns:
            Load balance loss (scalar)
        """
        # Average probability of routing to each expert
        mean_probs = routing_probs.mean(dim=[0, 1])  # [num_experts]

        # We want uniform distribution (1/num_experts for each expert)
        target = torch.ones_like(mean_probs) / self.num_experts

        # KL divergence from uniform
        kl_loss = F.kl_div(
            torch.log(mean_probs + 1e-9),
            target,
            reduction='batchmean'
        )

        return kl_loss

    def compute_expert_entropy(self, routing_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute Shannon entropy of expert utilization.
        Higher entropy = more balanced usage.

        Args:
            routing_probs: Full routing probabilities [batch_size, seq_len, num_experts]

        Returns:
            entropy: Shannon entropy (scalar)
        """
        mean_probs = routing_probs.mean(dim=[0, 1])  # [num_experts]
        entropy = -(mean_probs * torch.log(mean_probs + 1e-9)).sum()

        # Normalize by max entropy
        max_entropy = math.log(self.num_experts)
        normalized_entropy = entropy / max_entropy

        return normalized_entropy
