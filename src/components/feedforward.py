"""
Feed-Forward Networks for Transformer Models

Required baseline scope in this file:
1. Standard Position-wise Feed-Forward Network (FFN)
2. One working FFN path for the baseline, usually the standard FFN

Optional extension in this file:
3. Gated Linear Unit (GLU) variants such as SwiGLU / GeGLU
4. Simple Mixture of Experts (MoE)

Feed-forward networks are applied position-wise (independently to each position)
and provide the model with non-linear transformations.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import get_activation


class PositionWiseFeedForward(nn.Module):
    """
    Standard Position-wise Feed-Forward Network.

    This is the FFN used in the original Transformer paper. It consists of two
    linear transformations with an activation function in between.

    Formula:
        FFN(x) = activation(xW1 + b1)W2 + b2

    Structure:
        Linear(d_model -> d_ff) -> Activation -> Dropout -> Linear(d_ff -> d_model)

    Args:
        d_model: Dimension of the model (input and output dimension)
        d_ff: Dimension of the feed-forward layer (hidden dimension)
        dropout: Dropout probability
        activation: Activation function name ("relu", "gelu", "silu")
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = torch.sigmoid if activation == "sigmoid" else get_activation(activation)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply position-wise feed-forward network.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.linear2(x)


class GLUFeedForward(nn.Module):
    """
    Gated Linear Unit (GLU) Feed-Forward Network.

    GLU variants use a gating mechanism to control information flow. They have been
    shown to improve performance in language models.

    There are several variants:
    - GLU: gate with sigmoid activation
    - SwiGLU: gate with SiLU/Swish activation (used in LLaMA)
    - GeGLU: gate with GELU activation (used in some transformers)

    Formula:
        GLU(x) = (xW1 + b1) ⊗ activation(xW2 + b2)
    where ⊗ is element-wise multiplication.

    In practice, we can compute both projections together and split:
        GLU(x) = Linear(x)[:, :d_ff] ⊗ activation(Linear(x)[:, d_ff:])

    Structure:
        Linear(d_model -> 2*d_ff) -> Split -> [Identity, Activation] -> Multiply -> Linear(d_ff -> d_model)

    Args:
        d_model: Dimension of the model
        d_ff: Dimension of the feed-forward layer
        dropout: Dropout probability
        activation: Activation function for gating ("sigmoid", "silu", "gelu")
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "silu",
    ):
        super().__init__()

        self.linear1 = nn.Linear(d_model, 2 * d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = get_activation(activation)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply GLU feed-forward network.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        x = self.linear1(x)
        x1, x2 = torch.chunk(x, 2, dim=-1)
        x = x1 * self.activation(x2)
        x = self.dropout(x)
        return self.linear2(x)


class MixtureOfExperts(nn.Module):
    """
    OPTIONAL EXTENSION.

    Simple Mixture of Experts (MoE) Feed-Forward Network.

    MoE uses multiple "expert" networks and a gating mechanism to route inputs
    to different experts. This allows the model to specialize different experts
    for different types of inputs.

    Structure:
    1. Gating network: Computes routing probabilities for each expert
    2. Expert networks: Multiple FFN networks
    3. Routing: Select top-k experts for each token
    4. Combination: Weighted sum of expert outputs

    This is a simplified version. Production MoE systems (like in Switch Transformer)
    have additional features like load balancing losses and more sophisticated routing.

    Args:
        d_model: Dimension of the model
        d_ff: Dimension of each expert's feed-forward layer
        num_experts: Number of expert networks
        top_k: Number of experts to route each token to
        dropout: Dropout probability
        activation: Activation function for experts
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
        self.num_experts = num_experts

        self.gate = nn.Linear(d_model, num_experts)

        self.experts = nn.ModuleList(
            [
                PositionWiseFeedForward(
                    d_model=d_model,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(num_experts)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_aux_loss: bool = False,
    ):
        """
        Apply mixture of experts.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            return_aux_loss: Whether to also return the load balancing loss

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        _, _, _ = x.shape

        gate_logits = self.gate(x)

        gate_scores, expert_indices = torch.topk(
            gate_logits,
            self.top_k,
            dim=-1,
        )

        gate_probs = F.softmax(gate_scores, dim=-1)

        # Initialize output
        output = torch.zeros_like(x)

        expert_outputs = [expert(x) for expert in self.experts]
        for k in range(self.top_k):
            expert_prob = gate_probs[:, :, k : k + 1]
            selected_experts = expert_indices[:, :, k]

            for expert_idx, expert_output in enumerate(expert_outputs):
                mask = (selected_experts == expert_idx).unsqueeze(-1).to(x.dtype)
                output = output + (expert_output * expert_prob * mask)

        if return_aux_loss:
            aux_loss = self.load_balancing_loss(gate_logits)
            return output, aux_loss

        return output

    def load_balancing_loss(self, gate_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage uniform expert usage.

        This auxiliary loss encourages the model to use all experts equally,
        preventing the model from only using a few experts.

        Args:
            gate_logits: Gate logits of shape (batch_size, seq_len, num_experts)

        Returns:
            Scalar load balancing loss
        """
        expert_probs = F.softmax(gate_logits, dim=-1)
        expert_usage = expert_probs.mean(dim=(0, 1))

        usage_mean = torch.mean(expert_usage)
        usage_std = torch.std(expert_usage, unbiased=False)
        loss = usage_std / (usage_mean + 1e-8)

        return loss


# Factory function to create FFN based on type
def create_ffn(
    ffn_type: str,
    d_model: int,
    d_ff: int,
    dropout: float = 0.1,
    activation: str = "relu",
    **kwargs,
) -> nn.Module:
    """
    Factory function to create feed-forward network of specified type.

    Args:
        ffn_type: Type of FFN ("standard", "glu", "swiglu", "geglu", "moe")
        d_model: Model dimension
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        activation: Activation function
        **kwargs: Additional arguments for specific FFN types (e.g., num_experts for MoE)

    Returns:
        Feed-forward network module
    """
    if ffn_type == "standard":
        return PositionWiseFeedForward(d_model, d_ff, dropout=dropout, activation=activation)
    elif ffn_type == "glu":
        return GLUFeedForward(d_model, d_ff, dropout=dropout, activation="sigmoid")
    elif ffn_type == "swiglu":
        return GLUFeedForward(d_model, d_ff, dropout=dropout, activation="silu")
    elif ffn_type == "geglu":
        return GLUFeedForward(d_model, d_ff, dropout=dropout, activation="gelu")
    elif ffn_type == "moe":
        return MixtureOfExperts(
            d_model,
            d_ff,
            num_experts=kwargs.get("num_experts", 8),
            top_k=kwargs.get("top_k_experts", kwargs.get("top_k", 2)),
            dropout=dropout,
            activation=activation,
        )
    else:
        raise ValueError(f"Unknown FFN type: {ffn_type}")


# Test function
def test_ffn():
    """
    Test different FFN implementations.

    This function helps students verify their implementations.
    """
    batch_size, seq_len, d_model, d_ff = 2, 10, 64, 256

    x = torch.randn(batch_size, seq_len, d_model)

    print("Testing Feed-Forward Networks:")
    print(f"Input shape: {x.shape}\n")

    # Test standard FFN
    ffn_standard = PositionWiseFeedForward(d_model, d_ff)
    out_standard = ffn_standard(x)
    print(f"Standard FFN output shape: {out_standard.shape}")

    # Test GLU FFN
    ffn_glu = GLUFeedForward(d_model, d_ff)
    out_glu = ffn_glu(x)
    print(f"GLU FFN output shape: {out_glu.shape}")

    # Test MoE FFN
    ffn_moe = MixtureOfExperts(d_model, d_ff, num_experts=4, top_k=2)
    out_moe = ffn_moe(x)
    print(f"MoE FFN output shape: {out_moe.shape}")

    # Count parameters
    def count_params(model):
        return sum(p.numel() for p in model.parameters())

    print(f"\nParameter counts:")
    print(f"Standard FFN: {count_params(ffn_standard):,}")
    print(f"GLU FFN: {count_params(ffn_glu):,}")
    print(f"MoE FFN: {count_params(ffn_moe):,}")
