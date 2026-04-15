from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    max_seq_len: int
    num_layers: int
    num_heads: int
    d_ff: int
    dropout: float = 0.1
    attention_type: str = "gqa"
    num_kv_heads: Optional[int] = None
    pos_encoding_type: str = "rope"
    norm_type: str = "rmsnorm"
    norm_position: str = "pre"
    ffn_type: str = "swiglu"
    activation: str = "silu"
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        allowed = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = base ** (-torch.arange(0, dim, 2).float() / dim)
        self.register_buffer("inv_freq", inv_freq)
        self._set_cos_sin_cache(max_len)

    def _set_cos_sin_cache(self, seq_len: int):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len = q.shape[2]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        output = torch.matmul(attention_weights, value)
        return output, attention_weights


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.1):
        super().__init__()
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

    def _split_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_kv_heads, seq_len, head_dim = x.size()
        if self.num_queries_per_kv == 1:
            return x
        x = x.unsqueeze(2).expand(batch_size, num_kv_heads, self.num_queries_per_kv, seq_len, head_dim)
        return x.reshape(batch_size, self.num_heads, seq_len, head_dim)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2)
        return x.contiguous().view(batch_size, seq_len, self.d_model)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None, rope=None):
        q = self._split_heads(self.q_proj(query), self.num_heads)
        k = self._split_heads(self.k_proj(key), self.num_kv_heads)
        v = self._split_heads(self.v_proj(value), self.num_kv_heads)
        if rope is not None:
            q, k = rope(q, k)
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)
        attn_output, attention_weights = self.attention(q, k, v, mask=mask)
        attn_output = self._combine_heads(attn_output)
        return self.out_proj(attn_output), attention_weights


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).view(1, 1, seq_len, seq_len)


class GLUFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation: str = "silu"):
        super().__init__()
        self.linear1 = nn.Linear(d_model, 2 * d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        if activation != "silu":
            raise ValueError("Modern packaged runtime only supports SwiGLU (SiLU)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x1, x2 = torch.chunk(x, 2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.dropout(x)
        return self.linear2(x)


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm_position = "pre"
        self.self_attention = GroupedQueryAttention(d_model, num_heads, num_kv_heads, dropout=dropout)
        self.ffn = GLUFeedForward(d_model, d_ff, dropout=dropout, activation="silu")
        self.norm1 = RMSNorm(d_model)
        self.norm3 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, self_attn_mask: Optional[torch.Tensor] = None, rotary_emb=None) -> torch.Tensor:
        normed = self.norm1(x)
        attn_output, _ = self.self_attention(normed, normed, normed, mask=self_attn_mask, rope=rotary_emb)
        x = x + self.dropout(attn_output)
        normed = self.norm3(x)
        ffn_output = self.ffn(normed)
        x = x + self.dropout(ffn_output)
        return x


class TransformerLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
        self.pos_encoding = RotaryPositionalEmbedding(config.head_dim, max_len=config.max_seq_len)
        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    num_kv_heads=config.num_kv_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor):
        x = self.token_embedding(input_ids)
        mask = create_causal_mask(input_ids.size(1), input_ids.device)
        rotary_emb = self.pos_encoding
        for layer in self.layers:
            x = layer(x, self_attn_mask=mask, rotary_emb=rotary_emb)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits


def build_config_from_checkpoint(
    checkpoint: dict,
    vocab_size: int,
    pad_token_id: int,
    bos_token_id: int,
    eos_token_id: int,
) -> ModelConfig:
    checkpoint_cfg = checkpoint.get("config", {})
    if isinstance(checkpoint_cfg, dict) and "model_config" in checkpoint_cfg:
        model_cfg = checkpoint_cfg["model_config"]
        if hasattr(model_cfg, "to_dict"):
            model_cfg = model_cfg.to_dict()
        cfg = ModelConfig.from_dict(model_cfg)
    elif isinstance(checkpoint_cfg, dict) and "model" in checkpoint_cfg:
        cfg = ModelConfig.from_dict(checkpoint_cfg["model"])
    else:
        raise ValueError("Checkpoint does not contain a recognized model config")

    cfg.vocab_size = vocab_size
    cfg.pad_token_id = pad_token_id
    cfg.bos_token_id = bos_token_id
    cfg.eos_token_id = eos_token_id

    if cfg.attention_type != "gqa" or cfg.pos_encoding_type != "rope" or cfg.norm_type != "rmsnorm" or cfg.ffn_type != "swiglu":
        raise ValueError("This packaged runtime only supports the modern architecture")
    if cfg.num_kv_heads is None:
        raise ValueError("Modern packaged runtime requires num_kv_heads in checkpoint config")

    return cfg
