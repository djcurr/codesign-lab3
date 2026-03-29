"""
Positional Encoding for Transformer Models

Required baseline scope in this file:
1. Sinusoidal positional encoding

Optional extension in this file:
2. Rotary Position Embedding (RoPE)
3. Learned positional embeddings

Positional encodings are crucial for transformers because the attention mechanism
itself is permutation-invariant and doesn't have a notion of token order.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding from "Attention is All You Need".

    This encoding uses sine and cosine functions of different frequencies to encode
    position information. The encoding is deterministic and doesn't require learning.

    For position pos and dimension i:
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Properties:
    - Each dimension corresponds to a sinusoid with wavelength forming a geometric progression
    - The model can easily learn to attend to relative positions
    - Works well for sequences of varying lengths

    Args:
        d_model: Dimension of the model (embedding dimension)
        max_len: Maximum sequence length to pre-compute encodings for
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        # Create a matrix of shape (max_len, d_model) to store positional encodings
        pe = torch.zeros(max_len, d_model)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        # Register as buffer (not a parameter, but should be saved with the model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor of shape (batch_size, seq_len, d_model) with positional encoding added
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class RotaryPositionalEmbedding(nn.Module):
    """
    OPTIONAL EXTENSION.

    Rotary Position Embedding (RoPE) from "RoFormer: Enhanced Transformer with Rotary Position Embedding".

    RoPE encodes position information by rotating the query and key representations using
    a rotation matrix. This approach has several advantages:
    - Naturally encodes relative position information
    - Decays with increasing relative distance
    - Can extrapolate to longer sequences than seen during training

    The rotation is applied in the complex plane. For each pair of dimensions (2i, 2i+1),
    we treat them as a complex number and rotate by an angle that depends on the position.

    For position m and dimension pair (2i, 2i+1):
        θ_i = 10000^(-2i/d)
        Rotation angle = m * θ_i

    Args:
        dim: Dimension of each attention head
        max_len: Maximum sequence length
        base: Base for the geometric progression (default: 10000)
    """

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.base = base

        inv_freq = base ** (-torch.arange(0, dim, 2).float() / dim)

        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute rotation matrices for efficiency
        self._set_cos_sin_cache(max_len)

    def _set_cos_sin_cache(self, seq_len: int):
        """
        Pre-compute cos and sin values for all positions up to seq_len.

        Args:
            seq_len: Sequence length to cache
        """
        self.max_seq_len_cached = seq_len

        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)

        # TODO: Compute cos and sin of the frequencies
        # These will be used to rotate the query and key vectors
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate half the hidden dimensions of the input.

        This is a helper function for applying the rotation. It rearranges the tensor
        so that when we multiply by sin, we get the imaginary part of the rotation.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Rotated tensor of shape (..., dim)
        """
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding to query and key tensors.

        Args:
            q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
            k: Key tensor of shape (batch_size, num_heads, seq_len, head_dim)

        Returns:
            Tuple of (rotated_q, rotated_k) with the same shapes as inputs
        """
        seq_len = q.shape[2]

        # Extend cache if needed
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)

        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)

        return q_embed, k_embed


class LearnedPositionalEmbedding(nn.Module):
    """
    OPTIONAL EXTENSION.

    Learned Positional Embedding.

    Instead of using fixed sinusoidal encodings, this approach learns position embeddings
    as parameters during training. This is simpler but requires training data to cover
    the full range of positions.

    Args:
        max_len: Maximum sequence length
        d_model: Dimension of the model
    """

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add learned positional embeddings to input.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor with positional embeddings added
        """
        _, seq_len, _ = x.size()
        positions = torch.arange(seq_len, device=x.device)
        return x + self.pos_embedding(positions)


# Utility function to visualize positional encodings
def visualize_positional_encoding(
    encoding_type: str = "sinusoidal",
    d_model: int = 128,
    max_len: int = 100,
):
    """
    Visualize positional encodings.

    This function is provided for students to understand how different positional
    encodings look. It's not required for the model implementation.

    Args:
        encoding_type: Type of encoding ("sinusoidal" or "learned")
        d_model: Model dimension
        max_len: Maximum sequence length to visualize

    Returns:
        Positional encoding matrix of shape (max_len, d_model)
    """
    import matplotlib.pyplot as plt

    if encoding_type == "sinusoidal":
        pe_module = SinusoidalPositionalEncoding(d_model, max_len)
        # Extract the positional encoding matrix
        pe = pe_module.pe.squeeze(0).numpy()
    else:
        raise ValueError(f"Visualization not implemented for {encoding_type}")

    plt.figure(figsize=(15, 5))
    plt.imshow(pe, cmap="RdBu", aspect="auto")
    plt.xlabel("Dimension")
    plt.ylabel("Position")
    plt.colorbar()
    plt.title(f"{encoding_type.capitalize()} Positional Encoding")
    plt.tight_layout()
    plt.savefig(f"positional_encoding_{encoding_type}.png")
    plt.close()

    return pe
