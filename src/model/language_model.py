"""
Transformer Language Model

Required baseline scope in this file:
- token embeddings
- one positional-encoding path
- decoder stack
- final LM head
- forward pass for next-token prediction

Optional extension in this file:
- RoPE integration
- extra architecture variants beyond the baseline path
- more advanced generation helpers
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..components import (
    LearnedPositionalEmbedding,
    RotaryPositionalEmbedding,
    SinusoidalPositionalEncoding,
    TransformerDecoderLayer,
    create_causal_mask,
    create_padding_mask,
)
from .config import ModelConfig


class TransformerLanguageModel(nn.Module):
    """
    Transformer-based Language Model.

    This is a decoder-only transformer model for autoregressive language modeling.
    It predicts the next token given the previous tokens.

    Architecture:
    1. Token Embedding
    2. Positional Encoding
    3. Stack of Transformer Decoder Layers
    4. Output Layer (projects to vocabulary)

    Args:
        config: Model configuration
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )

        if config.pos_encoding_type == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(
                config.d_model,
                max_len=config.max_seq_len,
                dropout=config.dropout,
            )
        elif config.pos_encoding_type == "rope":
            self.pos_encoding = RotaryPositionalEmbedding(config.head_dim, max_len=config.max_seq_len)
        elif config.pos_encoding_type == "learned":
            self.pos_encoding = LearnedPositionalEmbedding(config.max_seq_len, config.d_model)
        else:
            raise ValueError(f"Unknown pos_encoding_type: {config.pos_encoding_type}")

        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                    norm_type=config.norm_type,
                    norm_position=config.norm_position,
                    attention_type=config.attention_type,
                    num_kv_heads=config.num_kv_heads,
                    ffn_type=config.ffn_type,
                    num_experts=config.num_experts,
                    top_k_experts=config.top_k_experts,
                )
                for _ in range(config.num_layers)
            ]
        )

        if config.norm_type == "layernorm":
            from ..components import LayerNorm
            self.final_norm = LayerNorm(config.d_model)
        elif config.norm_type == "rmsnorm":
            from ..components import RMSNorm
            self.final_norm = RMSNorm(config.d_model)
        else:
            raise ValueError(f"Unknown norm_type: {config.norm_type}")

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Initialize weights using Xavier/Glorot initialization.

        This is called automatically for all modules via self.apply().
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        return_aux_loss: bool = False,
    ):
        """
        Forward pass of the language model.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Optional attention mask of shape (batch_size, seq_len)
                           1 for tokens to attend to, 0 for padding tokens
            return_hidden_states: Whether to return hidden states from all layers
            return_aux_loss: Whether to also return aggregated MoE auxiliary loss

        Returns:
            logits: Output logits of shape (batch_size, seq_len, vocab_size)
            hidden_states: Optional list of hidden states from each layer
        """
        _, seq_len = input_ids.shape
        x = self.token_embedding(input_ids)

        if self.config.pos_encoding_type in ["sinusoidal", "learned"]:
            x = self.pos_encoding(x)

        causal_mask = create_causal_mask(seq_len, input_ids.device)

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                padding_mask = attention_mask[:, None, None, :].to(causal_mask.dtype)
            else:
                padding_mask = attention_mask.to(causal_mask.dtype)
            mask = causal_mask * padding_mask
        else:
            mask = causal_mask

        hidden_states = [] if return_hidden_states else None
        rotary_emb = self.pos_encoding if self.config.pos_encoding_type == "rope" else None
        moe_aux_losses = []

        for layer in self.layers:
            if return_aux_loss:
                x, layer_aux_loss = layer(
                    x,
                    self_attn_mask=mask,
                    rotary_emb=rotary_emb,
                    return_aux_loss=True,
                )
                moe_aux_losses.append(layer_aux_loss)
            else:
                x = layer(x, self_attn_mask=mask, rotary_emb=rotary_emb)
            if return_hidden_states:
                hidden_states.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if return_aux_loss:
            if moe_aux_losses:
                aux_loss = torch.stack(moe_aux_losses).mean()
            else:
                aux_loss = logits.new_zeros(())
            return logits, hidden_states, aux_loss

        return logits, hidden_states

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        This is a simple generation method. Students will implement more sophisticated
        generation strategies in the generation module.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k tokens
            top_p: If set, only sample from top p probability mass
            do_sample: Whether to sample or use greedy decoding

        Returns:
            Generated token IDs of shape (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        generated = input_ids

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits, _ = self(generated)
                logits = logits[:, -1, :]
                logits = logits / max(temperature, 1e-5)

                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    top_k_values, _ = torch.topk(logits, k, dim=-1)
                    threshold = top_k_values[:, [-1]]
                    logits = logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)

                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = torch.zeros_like(sorted_indices_to_remove, dtype=torch.bool)
                    indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
                    logits = logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)

                if do_sample:
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    next_token = torch.argmax(logits, dim=-1)

                generated = torch.cat([generated, next_token.unsqueeze(-1)], dim=-1)

                if (next_token == self.config.eos_token_id).all():
                    break

        return generated

    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Get the number of parameters in the model.

        Args:
            non_embedding: If True, exclude embedding parameters

        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_embedding.weight.numel()
        return n_params

    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float) -> float:
        """
        Estimate model flops utilization (MFU).

        This helps students understand the computational efficiency of their model.

        Args:
            fwdbwd_per_iter: Number of forward-backward passes per iteration
            dt: Time per iteration in seconds

        Returns:
            MFU as a fraction of peak FLOPS
        """
        # Estimate FLOPs per token
        # This is a rough estimate based on the model architecture
        N = self.get_num_params()
        L, H, Q, T = (
            self.config.num_layers,
            self.config.num_heads,
            self.config.d_model // self.config.num_heads,
            self.config.max_seq_len,
        )

        # Approximate FLOPs per token (forward pass)
        # Attention: 2 * 2 * L * H * Q * T (QK^T and attention * V)
        # FFN: 2 * 2 * L * d_model * d_ff
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T * fwdbwd_per_iter * 3  # 3x for backward
        flops_per_iter = flops_per_fwdbwd
        flops_achieved = flops_per_iter / dt

        # Get peak FLOPS for the device (rough estimate)
        # A100: ~312 TFLOPS (fp16), V100: ~125 TFLOPS (fp16), T4: ~65 TFLOPS (fp16)
        # For CPU or unknown GPU, use a conservative estimate
        flops_promised = 65e12  # 65 TFLOPS (T4 GPU)

        mfu = flops_achieved / flops_promised
        return mfu


# Test function
def test_language_model():
    """
    Test the language model implementation.

    This function helps students verify their implementation.
    """
    from .config import get_small_config

    config = get_small_config()
    model = TransformerLanguageModel(config)

    print("Testing Transformer Language Model:")
    print(f"Configuration: {config.to_dict()}\n")

    # Test forward pass
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"Input shape: {input_ids.shape}")

    logits, hidden_states = model(input_ids, return_hidden_states=True)
    print(f"Output logits shape: {logits.shape}")
    print(f"Number of hidden states: {len(hidden_states)}")

    # Test generation
    print("\nTesting generation:")
    prompt = torch.randint(0, config.vocab_size, (1, 5))
    generated = model.generate(prompt, max_new_tokens=10, do_sample=False)
    print(f"Prompt shape: {prompt.shape}")
    print(f"Generated shape: {generated.shape}")

    # Model statistics
    print(f"\nModel statistics:")
    print(f"Total parameters: {model.get_num_params():,}")
    print(f"Non-embedding parameters: {model.get_num_params(non_embedding=True):,}")
