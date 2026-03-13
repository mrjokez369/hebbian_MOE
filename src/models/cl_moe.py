"""
Continual-Learning Mixture-of-Experts (CL-MoE) Model

Implements:
- Fixed spatial expert positions
- Energy-field based router
- Null-space capacity tracking for continual learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from .router import EnergyFieldRouter


class ExpertFFN(nn.Module):
    """
    Single Feed-Forward Expert with null-space tracking.

    Args:
        d_model: Hidden dimension
        d_ff: Intermediate dimension (typically 4x d_model)
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        # Null-space tracking (for continual learning capacity)
        self.register_buffer('activation_history', torch.zeros(d_ff))
        self.register_buffer('update_count', torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]

        Returns:
            output: [batch_size, seq_len, d_model]
        """
        # Up-projection
        hidden = self.w1(x)  # [B, S, d_ff]
        hidden = self.activation(hidden)

        # Track activations for null-space computation (during training)
        if self.training:
            with torch.no_grad():
                # Average activation magnitude across batch and sequence
                activation_mag = hidden.abs().mean(dim=[0, 1])  # [d_ff]
                self.activation_history = (
                    0.99 * self.activation_history + 0.01 * activation_mag
                )
                self.update_count += 1

        # Down-projection
        output = self.w2(hidden)  # [B, S, d_model]
        output = self.dropout(output)

        return output

    def get_null_space_capacity(self) -> float:
        """
        Estimate remaining capacity based on neuron utilization.
        Returns fraction of "unused" neurons (low activation).
        """
        if self.update_count == 0:
            return 1.0  # Completely unused

        # Threshold for considering a neuron "unused"
        threshold = 0.1

        unused_ratio = (self.activation_history < threshold).float().mean().item()
        return unused_ratio


class CLMoELayer(nn.Module):
    """
    Single CL-MoE layer with routing and expert execution.

    Args:
        d_model: Hidden dimension
        num_experts: Number of experts
        d_ff: Expert intermediate dimension
        top_k: Number of experts to activate
        dropout: Dropout probability
        router_config: Configuration for the router
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int = 8,
        d_ff: int = None,
        top_k: int = 4,
        dropout: float = 0.1,
        router_config: Optional[Dict] = None
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.d_ff = d_ff or 4 * d_model
        self.top_k = top_k

        # Create experts
        self.experts = nn.ModuleList([
            ExpertFFN(d_model, self.d_ff, dropout)
            for _ in range(num_experts)
        ])

        # Create router
        router_config = router_config or {}
        self.router = EnergyFieldRouter(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            **router_config
        )

        # Layer normalization
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: Input tensor [batch_size, seq_len, d_model]

        Returns:
            output: Output tensor [batch_size, seq_len, d_model]
            routing_info: Dictionary with routing statistics
        """
        batch_size, seq_len, d_model = x.shape

        # Normalize input
        x_norm = self.norm(x)

        # Route tokens
        top_k_weights, top_k_indices, all_scores = self.router(x_norm)
        # top_k_weights: [B, S, top_k]
        # top_k_indices: [B, S, top_k]
        # all_scores: [B, S, num_experts]

        # Flatten for expert processing
        x_flat = x_norm.reshape(-1, d_model)  # [B*S, d_model]
        top_k_weights_flat = top_k_weights.reshape(-1, self.top_k)  # [B*S, top_k]
        top_k_indices_flat = top_k_indices.reshape(-1, self.top_k)  # [B*S, top_k]

        # Initialize output
        output = torch.zeros_like(x_flat)  # [B*S, d_model]

        # Process each token through its top-k experts
        for k in range(self.top_k):
            expert_ids = top_k_indices_flat[:, k]  # [B*S]
            weights = top_k_weights_flat[:, k].unsqueeze(-1)  # [B*S, 1]

            # Group tokens by expert for efficient batch processing
            for expert_id in range(self.num_experts):
                mask = (expert_ids == expert_id)
                if mask.any():
                    expert_input = x_flat[mask]  # [num_tokens, d_model]
                    expert_output = self.experts[expert_id](expert_input)  # [num_tokens, d_model]

                    # Weighted contribution
                    output[mask] += weights[mask] * expert_output

        # Reshape back
        output = output.reshape(batch_size, seq_len, d_model)

        # Residual connection
        output = x + output

        # Gather routing info
        routing_info = {
            'routing_probs': all_scores,  # [B, S, num_experts]
            'selected_experts': top_k_indices,  # [B, S, top_k]
            'routing_weights': top_k_weights,  # [B, S, top_k]
        }

        return output, routing_info

    def get_null_space_stats(self) -> Dict[int, float]:
        """
        Get null-space capacity for each expert.

        Returns:
            Dictionary mapping expert_id to capacity ratio
        """
        return {
            i: expert.get_null_space_capacity()
            for i, expert in enumerate(self.experts)
        }


class CLMoEModel(nn.Module):
    """
    Full CL-MoE student model for distillation.

    Args:
        vocab_size: Vocabulary size
        d_model: Hidden dimension
        num_layers: Number of MoE layers
        num_experts: Number of experts per layer
        d_ff: Expert intermediate dimension
        top_k: Number of experts to activate
        max_seq_len: Maximum sequence length
        dropout: Dropout probability
        router_config: Configuration for routers
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        num_layers: int = 12,
        num_experts: int = 8,
        d_ff: int = None,
        top_k: int = 4,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
        router_config: Optional[Dict] = None
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers

        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embeddings
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        # MoE layers
        self.layers = nn.ModuleList([
            CLMoELayer(
                d_model=d_model,
                num_experts=num_experts,
                d_ff=d_ff,
                top_k=top_k,
                dropout=dropout,
                router_config=router_config
            )
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

        # Language modeling head (optional, for end-to-end training)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.token_embedding.weight

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] (optional)
            return_hidden_states: Whether to return intermediate hidden states

        Returns:
            Dictionary containing:
                - logits: [batch_size, seq_len, vocab_size]
                - hidden_states: List of [batch_size, seq_len, d_model] if requested
                - routing_info: List of routing info dicts per layer
        """
        batch_size, seq_len = input_ids.shape

        # Embeddings
        token_emb = self.token_embedding(input_ids)  # [B, S, d_model]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)  # [1, S, d_model]

        hidden = token_emb + pos_emb
        hidden = self.dropout(hidden)

        # Store hidden states and routing info
        all_hidden_states = [hidden] if return_hidden_states else None
        all_routing_info = []

        # Pass through MoE layers
        for layer in self.layers:
            hidden, routing_info = layer(hidden)
            all_routing_info.append(routing_info)

            if return_hidden_states:
                all_hidden_states.append(hidden)

        # Final normalization
        hidden = self.final_norm(hidden)

        # Language modeling logits
        logits = self.lm_head(hidden)

        output = {
            'logits': logits,
            'routing_info': all_routing_info,
        }

        if return_hidden_states:
            output['hidden_states'] = all_hidden_states

        return output

    def get_all_null_space_stats(self) -> Dict[int, Dict[int, float]]:
        """
        Get null-space capacity for all experts in all layers.

        Returns:
            Nested dictionary: {layer_id: {expert_id: capacity}}
        """
        return {
            layer_id: layer.get_null_space_stats()
            for layer_id, layer in enumerate(self.layers)
        }
