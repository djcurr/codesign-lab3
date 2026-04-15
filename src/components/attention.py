"""
Attention Mechanisms for Transformer Models

Required baseline scope in this file:
1. Scaled Dot-Product Attention
2. Multi-Head Attention (MHA)
3. Causal and padding masks

Optional extension in this file:
4. Grouped Query Attention (GQA)
5. Exclusive Self-Attention (XSA)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.

    The attention mechanism computes:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    where:
        Q: Query matrix of shape (batch_size, num_heads, seq_len, head_dim)
        K: Key matrix of shape (batch_size, num_heads, seq_len, head_dim)
        V: Value matrix of shape (batch_size, num_heads, seq_len, head_dim)
        d_k: Dimension of the key vectors (head_dim)

    Args:
        dropout: Dropout probability applied to attention weights
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.

        Args:
            query: Query tensor of shape (batch_size, num_heads, seq_len_q, head_dim)
            key: Key tensor of shape (batch_size, num_heads, seq_len_k, head_dim)
            value: Value tensor of shape (batch_size, num_heads, seq_len_v, head_dim)
            mask: Optional mask tensor of shape (batch_size, 1, seq_len_q, seq_len_k)
                  or (batch_size, num_heads, seq_len_q, seq_len_k)
                  In the released baseline path, masks use 1 for valid positions
                  and 0 for masked positions.

        Returns:
            output: Attention output of shape (batch_size, num_heads, seq_len_q, head_dim)
            attention_weights: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.

    Multi-head attention allows the model to jointly attend to information from different
    representation subspaces at different positions.

    The mechanism works as follows:
    1. Project input to Q, K, V using learned linear transformations
    2. Split Q, K, V into multiple heads
    3. Apply scaled dot-product attention for each head in parallel
    4. Concatenate the outputs from all heads
    5. Apply a final linear projection

    Args:
        d_model: Dimension of the model (embedding dimension)
        num_heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Attention mechanism
        self.attention = ScaledDotProductAttention(dropout)

        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, head_dim) and transpose.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads back into a single dimension.

        Args:
            x: Input tensor of shape (batch_size, num_heads, seq_len, head_dim)

        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2)
        return x.contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of multi-head attention.

        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor

        Returns:
            output: Attention output of shape (batch_size, seq_len_q, d_model)
            attention_weights: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        Q = self._split_heads(self.q_proj(query))
        K = self._split_heads(self.k_proj(key))
        V = self._split_heads(self.v_proj(value))

        if rope is not None:
            Q, K = rope(Q, K)

        attn_output, attention_weights = self.attention(Q, K, V, mask=mask)
        attn_output = self._combine_heads(attn_output)
        output = self.out_proj(attn_output)

        return output, attention_weights


class ExclusiveSelfAttention(MultiHeadAttention):
    """
    OPTIONAL EXTENSION.

    Multi-head causal Exclusive Self-Attention (XSA).

    XSA starts from the standard multi-head attention output Y, then removes the
    component of Y that lies along the normalized value direction:

        Vn = normalize(V)
        Z = Y - <Y, Vn> Vn

    This keeps the same parameterization as MHA while changing the head-wise
    attention output transformation.
    """

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Q = self._split_heads(self.q_proj(query))
        K = self._split_heads(self.k_proj(key))
        V = self._split_heads(self.v_proj(value))

        if rope is not None:
            Q, K = rope(Q, K)

        attn_output, attention_weights = self.attention(Q, K, V, mask=mask)

        Vn = F.normalize(V, dim=-1)
        attn_output = attn_output - (attn_output * Vn).sum(dim=-1, keepdim=True) * Vn

        attn_output = self._combine_heads(attn_output)
        output = self.out_proj(attn_output)
        return output, attention_weights


class GroupedQueryAttention(nn.Module):
    """
    OPTIONAL EXTENSION.

    Grouped Query Attention (GQA) mechanism.

    GQA is a more memory-efficient variant of multi-head attention that reduces the number
    of key-value heads while maintaining the same number of query heads. This reduces the
    KV cache size during inference, making it more efficient for deployment.

    In standard MHA: num_kv_heads = num_heads
    In GQA: num_kv_heads < num_heads (typically num_heads // 2 or num_heads // 4)
    In MQA (Multi-Query Attention): num_kv_heads = 1

    Each KV head is shared across multiple query heads.

    Args:
        d_model: Dimension of the model (embedding dimension)
        num_heads: Number of query heads
        num_kv_heads: Number of key-value heads (must divide num_heads evenly)
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, head_dim) and transpose.

        Args:
            x: Input tensor of shape (batch_size, seq_len, num_heads * head_dim)
            num_heads: Number of heads to split into

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, num_heads, self.head_dim)
        x = x.transpose(1, 2)
        return x

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeat key or value heads to match the number of query heads.

        This is the key operation that makes GQA work: each KV head is repeated
        to be used by multiple query heads.

        Args:
            x: Input tensor of shape (batch_size, num_kv_heads, seq_len, head_dim)

        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, num_kv_heads, seq_len, head_dim = x.size()

        if self.num_queries_per_kv == 1:
            return x

        x = x.unsqueeze(2).expand(
            batch_size,
            num_kv_heads,
            self.num_queries_per_kv,
            seq_len,
            head_dim,
        )
        return x.reshape(batch_size, self.num_heads, seq_len, head_dim)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Combine heads back into a single dimension."""
        batch_size, num_heads, seq_len, head_dim = x.size()
        x = x.transpose(1, 2)
        x = x.contiguous().view(batch_size, seq_len, self.d_model)
        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of grouped query attention.

        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor

        Returns:
            output: Attention output of shape (batch_size, seq_len_q, d_model)
            attention_weights: Attention weights
        """
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        Q = self._split_heads(Q, self.num_heads)
        K = self._split_heads(K, self.num_kv_heads)
        V = self._split_heads(V, self.num_kv_heads)

        if rope is not None:
            Q, K = rope(Q, K)

        K = self._repeat_kv(K)
        V = self._repeat_kv(V)

        attn_output, attention_weights = self.attention(Q, K, V, mask=mask)
        attn_output = self._combine_heads(attn_output)
        output = self.out_proj(attn_output)

        return output, attention_weights


class ExclusiveGroupedQueryAttention(GroupedQueryAttention):
    """
    OPTIONAL EXTENSION.

    GQA-backed Exclusive Self-Attention.

    This combines grouped query attention with the XSA projection-removal step
    after the attention output is computed. The exclusive step is applied in the
    repeated query-head-aligned value space.
    """

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rope=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        Q = self._split_heads(Q, self.num_heads)
        K = self._split_heads(K, self.num_kv_heads)
        V = self._split_heads(V, self.num_kv_heads)

        if rope is not None:
            Q, K = rope(Q, K)

        K = self._repeat_kv(K)
        V = self._repeat_kv(V)

        attn_output, attention_weights = self.attention(Q, K, V, mask=mask)

        Vn = F.normalize(V, dim=-1)
        attn_output = attn_output - (attn_output * Vn).sum(dim=-1, keepdim=True) * Vn

        attn_output = self._combine_heads(attn_output)
        output = self.out_proj(attn_output)
        return output, attention_weights


# Helper function to create causal mask
def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal (lower triangular) mask for autoregressive attention.

    The mask ensures that position i can only attend to positions <= i.

    Args:
        seq_len: Sequence length
        device: Device to create the mask on

    Returns:
        Mask tensor of shape (1, 1, seq_len, seq_len) with 1s in lower triangle and 0s above
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


# Helper function to create padding mask
def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create a padding mask from a sequence with padding tokens.

    Args:
        seq: Input sequence of shape (batch_size, seq_len) with token indices
        pad_idx: Index of the padding token

    Returns:
        Mask tensor of shape (batch_size, 1, 1, seq_len) with 1s for real tokens and 0s for padding
    """
    mask = (seq != pad_idx).to(torch.float32)
    return mask.unsqueeze(1).unsqueeze(2)
