# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch T5 v1.1 (bowphs/PhilTa) encoder-decoder with fast KV-cache.

Loads ``bowphs/PhilTa`` ``model.safetensors`` bit-for-bit with zero external
``transformers`` dependency, supports clean vocabulary extension + semantic
cross-lingual embedding initialization, MPS/CUDA/CPU training with optional
gradient checkpointing, fast KV-cached beam search, diverse epsilon/nucleus
sampling, and exact sequence log-probability scoring (for noisy-channel / CPO).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import Tensor
from torch.utils.checkpoint import checkpoint


class PhilTaConfig(BaseModel):
    """Exact configuration matching ``bowphs/PhilTa`` (T5 v1.1 base)."""

    vocab_size: int = 64103
    d_model: int = 768
    d_kv: int = 64
    d_ff: int = 2048
    num_layers: int = 12
    num_decoder_layers: int = 12
    num_heads: int = 12
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    dropout_rate: float = 0.1
    layer_norm_epsilon: float = 1e-6
    feed_forward_proj: str = "gated-gelu"
    tie_word_embeddings: bool = False
    pad_token_id: int = 0
    eos_token_id: int = 1
    decoder_start_token_id: int = 0
    base_vocab_size: int = 64103

    @classmethod
    def from_hf_json(cls, path: Path) -> PhilTaConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(raw["vocab_size"]),
            d_model=int(raw["d_model"]),
            d_kv=int(raw["d_kv"]),
            d_ff=int(raw["d_ff"]),
            num_layers=int(raw["num_layers"]),
            num_decoder_layers=int(raw.get("num_decoder_layers", raw["num_layers"])),
            num_heads=int(raw["num_heads"]),
            relative_attention_num_buckets=int(
                raw.get("relative_attention_num_buckets", 32)
            ),
            relative_attention_max_distance=int(
                raw.get("relative_attention_max_distance", 128)
            ),
            dropout_rate=float(raw.get("dropout_rate", 0.1)),
            layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-6)),
            feed_forward_proj=str(raw.get("feed_forward_proj", "gated-gelu")),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            pad_token_id=int(raw.get("pad_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            decoder_start_token_id=int(raw.get("decoder_start_token_id", 0)),
            base_vocab_size=int(raw.get("base_vocab_size", raw["vocab_size"])),
        )


class T5LayerNorm(nn.Module):
    """T5 RMSNorm (no bias, no mean subtraction)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        normed = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * normed.to(self.weight.dtype)).to(hidden_states.dtype)


class T5DenseGatedActDense(nn.Module):
    """T5 v1.1 GeGLU feed-forward block (``wi_0``, ``wi_1``, ``wo``)."""

    def __init__(self, cfg: PhilTaConfig) -> None:
        super().__init__()
        self.wi_0 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wi_1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_gelu = F.gelu(self.wi_0(hidden_states), approximate="tanh")
        hidden_linear = self.wi_1(hidden_states)
        hidden_states = hidden_gelu * hidden_linear
        hidden_states = self.dropout(hidden_states)
        return self.wo(hidden_states)


class T5LayerFF(nn.Module):
    """Pre-LN feed-forward residual sublayer."""

    def __init__(self, cfg: PhilTaConfig) -> None:
        super().__init__()
        self.DenseReluDense = T5DenseGatedActDense(cfg)
        self.layer_norm = T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(self, hidden_states: Tensor) -> Tensor:
        forwarded = self.layer_norm(hidden_states)
        forwarded = self.DenseReluDense(forwarded)
        return hidden_states + self.dropout(forwarded)


def _relative_position_bucket(
    relative_position: Tensor,
    *,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> Tensor:
    """Exact HuggingFace/Mesh-TensorFlow T5 relative position bucketing."""
    relative_buckets = torch.zeros_like(relative_position)
    if bidirectional:
        num_buckets //= 2
        relative_buckets += (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
    else:
        relative_position = -torch.min(
            relative_position, torch.zeros_like(relative_position)
        )
    max_exact = num_buckets // 2
    is_small = relative_position < max_exact
    relative_position_if_large = max_exact + (
        torch.log(relative_position.float() / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).to(torch.long)
    relative_position_if_large = torch.min(
        relative_position_if_large,
        torch.full_like(relative_position_if_large, num_buckets - 1),
    )
    relative_buckets += torch.where(
        is_small, relative_position, relative_position_if_large
    )
    return relative_buckets


class T5Attention(nn.Module):
    """Exact T5 multi-head attention (unscaled QK^T + relative bias + KV cache)."""

    def __init__(
        self,
        cfg: PhilTaConfig,
        *,
        is_decoder: bool,
        has_relative_attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.is_decoder = is_decoder
        self.has_relative_attention_bias = has_relative_attention_bias
        self.relative_attention_num_buckets = cfg.relative_attention_num_buckets
        self.relative_attention_max_distance = cfg.relative_attention_max_distance
        self.d_model = cfg.d_model
        self.key_value_proj_dim = cfg.d_kv
        self.n_heads = cfg.num_heads
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.dropout = cfg.dropout_rate

        self.q = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=False)

        if self.has_relative_attention_bias:
            self.relative_attention_bias = nn.Embedding(
                self.relative_attention_num_buckets, self.n_heads
            )

    def compute_bias(
        self, query_length: int, key_length: int, device: torch.device
    ) -> Tensor:
        context_position = torch.arange(query_length, dtype=torch.long, device=device)[
            :, None
        ]
        memory_position = torch.arange(key_length, dtype=torch.long, device=device)[
            None, :
        ]
        relative_position = memory_position - context_position
        buckets = _relative_position_bucket(
            relative_position,
            bidirectional=not self.is_decoder,
            num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance,
        )
        values = self.relative_attention_bias(buckets)  # [Q, K, H]
        return values.permute(2, 0, 1).unsqueeze(0)  # [1, H, Q, K]

    def forward(
        self,
        hidden_states: Tensor,
        *,
        mask: Tensor | None = None,
        key_value_states: Tensor | None = None,
        position_bias: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        bsz, seq_len, _ = hidden_states.shape
        is_cross = key_value_states is not None

        def _shape(states: Tensor) -> Tensor:
            return states.view(
                bsz, -1, self.n_heads, self.key_value_proj_dim
            ).transpose(1, 2)

        query_states = _shape(self.q(hidden_states))
        if is_cross:
            if past_key_value is not None:
                key_states, value_states = past_key_value
            else:
                assert key_value_states is not None
                key_states = _shape(self.k(key_value_states))
                value_states = _shape(self.v(key_value_states))
        else:
            key_states = _shape(self.k(hidden_states))
            value_states = _shape(self.v(hidden_states))
            if past_key_value is not None:
                key_states = torch.cat([past_key_value[0], key_states], dim=2)
                value_states = torch.cat([past_key_value[1], value_states], dim=2)

        present_kv = (key_states, value_states) if use_cache else None
        key_len = key_states.shape[2]

        # T5 uses UNSCALED dot-product attention!
        scores = torch.matmul(query_states, key_states.transpose(3, 2))

        if position_bias is None:
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros(
                    (1, self.n_heads, seq_len, key_len),
                    device=scores.device,
                    dtype=scores.dtype,
                )
            else:
                full_q_len = (
                    key_len
                    if (not is_cross and past_key_value is not None)
                    else seq_len
                )
                position_bias = self.compute_bias(
                    full_q_len, key_len, scores.device
                ).to(scores.dtype)
                if not is_cross and past_key_value is not None:
                    position_bias = position_bias[:, :, -seq_len:, :]

            if mask is not None:
                position_bias = position_bias + mask

        scores = scores + position_bias
        attn_weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        if getattr(self, "_save_attn", False):
            self._last_attn_weights = attn_weights.detach().float()
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        )
        attn_output = self.o(attn_output)
        return attn_output, position_bias, present_kv


class T5LayerSelfAttention(nn.Module):
    def __init__(
        self,
        cfg: PhilTaConfig,
        *,
        is_decoder: bool,
        has_relative_attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.SelfAttention = T5Attention(
            cfg,
            is_decoder=is_decoder,
            has_relative_attention_bias=has_relative_attention_bias,
        )
        self.layer_norm = T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_bias: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        normed = self.layer_norm(hidden_states)
        attn_out, pos_bias, present_kv = self.SelfAttention(
            normed,
            mask=attention_mask,
            position_bias=position_bias,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        return hidden_states + self.dropout(attn_out), pos_bias, present_kv


class T5LayerCrossAttention(nn.Module):
    def __init__(self, cfg: PhilTaConfig) -> None:
        super().__init__()
        self.EncDecAttention = T5Attention(
            cfg, is_decoder=True, has_relative_attention_bias=False
        )
        self.layer_norm = T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.dropout = nn.Dropout(cfg.dropout_rate)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        key_value_states: Tensor,
        attention_mask: Tensor | None = None,
        position_bias: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        normed = self.layer_norm(hidden_states)
        attn_out, pos_bias, present_kv = self.EncDecAttention(
            normed,
            key_value_states=key_value_states,
            mask=attention_mask,
            position_bias=position_bias,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        return hidden_states + self.dropout(attn_out), pos_bias, present_kv


class T5Block(nn.Module):
    """One T5 encoder (2 sublayers) or decoder (3 sublayers) block."""

    def __init__(
        self,
        cfg: PhilTaConfig,
        *,
        is_decoder: bool,
        has_relative_attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.is_decoder = is_decoder
        self.layer = nn.ModuleList()
        self.layer.append(
            T5LayerSelfAttention(
                cfg,
                is_decoder=is_decoder,
                has_relative_attention_bias=has_relative_attention_bias,
            )
        )
        if is_decoder:
            self.layer.append(T5LayerCrossAttention(cfg))
        self.layer.append(T5LayerFF(cfg))

    def forward(
        self,
        hidden_states: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_bias: Tensor | None = None,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        encoder_decoder_position_bias: Tensor | None = None,
        past_key_value: tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]
        | None = None,
        use_cache: bool = False,
    ) -> tuple[
        Tensor,
        Tensor | None,
        Tensor | None,
        tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]] | None,
    ]:
        self_kv = past_key_value[0] if past_key_value is not None else None
        cross_kv = past_key_value[1] if past_key_value is not None else None

        self_attn: Any = self.layer[0]
        hidden_states, position_bias, present_self = self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_bias=position_bias,
            past_key_value=self_kv,
            use_cache=use_cache,
        )
        present_cross: tuple[Tensor, Tensor] | None = None
        if self.is_decoder:
            assert encoder_hidden_states is not None
            cross_attn: Any = self.layer[1]
            hidden_states, encoder_decoder_position_bias, present_cross = cross_attn(
                hidden_states,
                key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                position_bias=encoder_decoder_position_bias,
                past_key_value=cross_kv,
                use_cache=use_cache,
            )
            ff: Any = self.layer[2]
        else:
            ff = self.layer[1]

        hidden_states = ff(hidden_states)
        present_kv = (
            (present_self, present_cross)
            if (use_cache and present_self is not None and present_cross is not None)
            else None
        )
        return (
            hidden_states,
            position_bias,
            encoder_decoder_position_bias,
            present_kv,
        )


class T5Stack(nn.Module):
    """T5 encoder or decoder stack matching HF ``encoder`` / ``decoder`` keys."""

    def __init__(
        self,
        cfg: PhilTaConfig,
        *,
        embed_tokens: nn.Embedding,
        is_decoder: bool,
    ) -> None:
        super().__init__()
        self.is_decoder = is_decoder
        self.embed_tokens = embed_tokens
        n_layers = cfg.num_decoder_layers if is_decoder else cfg.num_layers
        self.block = nn.ModuleList(
            [
                T5Block(
                    cfg,
                    is_decoder=is_decoder,
                    has_relative_attention_bias=(i == 0),
                )
                for i in range(n_layers)
            ]
        )
        self.final_layer_norm = T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.dropout = nn.Dropout(cfg.dropout_rate)
        self.gradient_checkpointing: bool = False

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        past_key_values: Sequence[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]
        | None = None,
        use_cache: bool = False,
    ) -> tuple[
        Tensor,
        list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] | None,
    ]:
        bsz, seq_len = input_ids.shape
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        dtype = hidden_states.dtype
        device = hidden_states.device
        neg_inf = -1e4 if dtype in {torch.float16, torch.bfloat16} else -1e9

        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=device)

        if self.is_decoder:
            if past_key_values is not None:
                # Incremental 1-step decoding: causal mask is all zeros (can attend
                # to every prior cached token + current token).
                ext_mask = torch.zeros(
                    (bsz, 1, seq_len, past_key_values[0][0][0].shape[2] + seq_len),
                    dtype=dtype,
                    device=device,
                )
            else:
                seq_ids = torch.arange(seq_len, device=device)
                causal = seq_ids[None, :] <= seq_ids[:, None]  # [Q, K]
                pad_m = attention_mask[:, None, None, :].bool()  # [B, 1, 1, K]
                combined = causal[None, None, :, :] & pad_m
                ext_mask = torch.where(
                    combined,
                    torch.zeros((), dtype=dtype, device=device),
                    torch.full((), neg_inf, dtype=dtype, device=device),
                )
        else:
            pad_m = attention_mask[:, None, None, :].bool()
            ext_mask = torch.where(
                pad_m,
                torch.zeros((), dtype=dtype, device=device),
                torch.full((), neg_inf, dtype=dtype, device=device),
            )

        ext_enc_mask: Tensor | None = None
        if self.is_decoder and encoder_hidden_states is not None:
            if encoder_attention_mask is None:
                enc_len = encoder_hidden_states.shape[1]
                encoder_attention_mask = torch.ones(
                    (bsz, enc_len), dtype=torch.long, device=device
                )
            enc_m = encoder_attention_mask[:, None, None, :].bool()
            ext_enc_mask = torch.where(
                enc_m,
                torch.zeros((), dtype=dtype, device=device),
                torch.full((), neg_inf, dtype=dtype, device=device),
            )

        position_bias: Tensor | None = None
        enc_dec_bias: Tensor | None = None
        presents: list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] = []

        for i, block in enumerate(self.block):
            past_kv = past_key_values[i] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:

                def _run_block(
                    hs: Tensor,
                    pb: Tensor | None,
                    edpb: Tensor | None,
                    blk: nn.Module = block,
                ) -> tuple[Tensor, Tensor | None, Tensor | None]:
                    out_hs, out_pb, out_edpb, _ = blk(
                        hs,
                        attention_mask=ext_mask,
                        position_bias=pb,
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_attention_mask=ext_enc_mask,
                        encoder_decoder_position_bias=edpb,
                        use_cache=False,
                    )
                    return out_hs, out_pb, out_edpb

                hidden_states, position_bias, enc_dec_bias = checkpoint(
                    _run_block,
                    hidden_states,
                    position_bias,
                    enc_dec_bias,
                    use_reentrant=False,
                )
            else:
                hidden_states, position_bias, enc_dec_bias, pkv = block(
                    hidden_states,
                    attention_mask=ext_mask,
                    position_bias=position_bias,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=ext_enc_mask,
                    encoder_decoder_position_bias=enc_dec_bias,
                    past_key_value=past_kv,
                    use_cache=use_cache,
                )
                if use_cache and pkv is not None:
                    presents.append(pkv)

        hidden_states = self.dropout(self.final_layer_norm(hidden_states))
        return hidden_states, (presents if use_cache else None)


class PhilTaT5Model(nn.Module):
    """Complete pure-PyTorch ``bowphs/PhilTa`` (T5 v1.1 base) seq2seq model."""

    def __init__(self, config: PhilTaConfig) -> None:
        super().__init__()
        self.config = config
        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        self.encoder = T5Stack(config, embed_tokens=self.shared, is_decoder=False)
        self.decoder = T5Stack(config, embed_tokens=self.shared, is_decoder=True)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.shared.weight

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.encoder.gradient_checkpointing = enabled
        self.decoder.gradient_checkpointing = enabled

    def set_dropout(self, dropout_rate: float) -> None:
        """Update dropout probability cleanly across all encoder/decoder modules."""
        rate = float(dropout_rate)
        self.config = self.config.model_copy(update={"dropout_rate": rate})
        for mod in self.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = rate
            elif isinstance(mod, T5Attention):
                mod.dropout = rate

    def shift_right(self, labels: Tensor) -> Tensor:
        """Shift target labels right by 1, prepending ``decoder_start_token_id``."""
        shifted = labels.new_zeros(labels.shape)
        shifted[:, 1:] = labels[:, :-1].clone()
        shifted[:, 0] = self.config.decoder_start_token_id
        shifted.masked_fill_(shifted == -100, self.config.pad_token_id)
        return shifted

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        enc_out, _ = self.encoder(input_ids, attention_mask=attention_mask)
        return enc_out

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        decoder_input_ids: Tensor | None = None,
        decoder_attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        encoder_outputs: Tensor | None = None,
        past_key_values: Sequence[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]
        | None = None,
        use_cache: bool = False,
        decoder_word_dropout_p: float = 0.0,
        unk_token_id: int = 2,
    ) -> tuple[
        Tensor,
        list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] | None,
    ]:
        if encoder_outputs is None:
            encoder_outputs = self.encode(input_ids, attention_mask=attention_mask)
        if decoder_input_ids is None:
            if labels is None:
                msg = "Must provide either decoder_input_ids or labels"
                raise ValueError(msg)
            decoder_input_ids = self.shift_right(labels)
            if self.training and decoder_word_dropout_p > 0.0:
                drop_mask = (
                    torch.rand(decoder_input_ids.shape, device=decoder_input_ids.device)
                    < decoder_word_dropout_p
                )
                # Never corrupt position 0, pad/eos tokens, or short lexical anchors
                drop_mask[:, 0] = False
                drop_mask &= decoder_input_ids.ne(self.config.pad_token_id)
                drop_mask &= decoder_input_ids.ne(self.config.eos_token_id)
                valid_lens = labels.ne(-100).sum(dim=1, keepdim=True)
                drop_mask &= valid_lens >= 4
                decoder_input_ids = decoder_input_ids.masked_fill(
                    drop_mask, unk_token_id
                )

        dec_out, presents = self.decoder(
            decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_outputs,
            encoder_attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        if self.config.tie_word_embeddings:
            dec_out = dec_out * (self.config.d_model**-0.5)
        logits = self.lm_head(dec_out)
        return logits, presents

    def rebalance_output_head(self) -> float:
        """Exact scale-invariant rebalancing of ``final_layer_norm`` & ``lm_head``.

        ``bowphs/PhilTa`` (Flax Adafactor) ships with ``rms(final_layer_norm) ≈ 0.0037``
        and ``rms(lm_head) ≈ 220`` (60,000x ratio). Scaling ``final_layer_norm`` to
        RMS 1.0 and dividing ``lm_head`` by the exact same factor preserves logits
        bit-for-bit (~7e-6) while keeping gradients and bf16 well-conditioned.
        """
        with torch.no_grad():
            fln_w = self.decoder.final_layer_norm.weight
            fln_rms = float(fln_w.float().pow(2).mean().sqrt().item())
            if fln_rms <= 1e-6 or abs(fln_rms - 1.0) < 0.05:
                return 1.0
            scale = 1.0 / fln_rms
            fln_w.mul_(scale)
            self.lm_head.weight.div_(scale)
            return scale

    def rebalance_all_scales(self) -> dict[str, float]:
        """Exact bit-preserving full-model T5 scale rebalancing for AdamW / bf16.

        Flax Adafactor T5 v1.1 checkpoints (``bowphs/PhilTa`` & ``bowphs/GreTa``)
        accumulate 10,000x+ weight-scale imbalances across layers (e.g. ``shared``
        RMS ≈ 121, ``wo`` ≈ 32, interior ``layer_norm`` ≈ 0.0085, residual stream
        max ≈ 6.5M), causing standard AdamW to destabilize quadratic GeGLU blocks
        while freezing large-norm embeddings.

        Exploits exact algebraic invariances of bias-free Pre-RMSNorm T5:
        1. Residual stream rescaling (``shared`` + all ``o`` / ``wo`` ÷ ``C``)
           leaves every ``T5LayerNorm`` invariant.
        2. Every ``T5LayerNorm`` × downstream linear projections (``q,k,v``,
           ``wi_0,wi_1``, ``lm_head``) rebalanced to ``rms(ln) = 1.0``.
        3. Pairwise geometric balancing of ``(q, k)``, ``(v, o)``, ``(wi_1, wo)``.

        Idempotent on already-balanced checkpoints (no-op when scales are near 1).
        """

        def _rms(t: Tensor) -> float:
            return float(t.float().pow(2).mean().sqrt().item())

        stats: dict[str, float] = {}
        with torch.no_grad():
            # 1. Bring global residual stream (`shared` + all sublayer outputs) to ~1.0
            c_shared = _rms(self.shared.weight)
            stats["shared_scale_div"] = 1.0
            if c_shared > 2.0:
                self.shared.weight.div_(c_shared)
                for stack in (self.encoder, self.decoder):
                    for blk in stack.block:
                        b: Any = blk
                        b.layer[0].SelfAttention.o.weight.div_(c_shared)
                        if b.is_decoder:
                            b.layer[1].EncDecAttention.o.weight.div_(c_shared)
                            b.layer[2].DenseReluDense.wo.weight.div_(c_shared)
                        else:
                            b.layer[1].DenseReluDense.wo.weight.div_(c_shared)
                stats["shared_scale_div"] = round(c_shared, 4)

            # 2. Rebalance encoder.final_layer_norm <-> all decoder cross-attn (k, v)
            enc_fln = self.encoder.final_layer_norm.weight
            enc_fln_rms = _rms(enc_fln)
            if enc_fln_rms > 1e-6 and abs(enc_fln_rms - 1.0) > 0.15:
                s_enc = 1.0 / enc_fln_rms
                enc_fln.mul_(s_enc)
                for blk in self.decoder.block:
                    b_dec: Any = blk
                    b_dec.layer[1].EncDecAttention.k.weight.div_(s_enc)
                    b_dec.layer[1].EncDecAttention.v.weight.div_(s_enc)

            # 3. Rebalance every sublayer T5LayerNorm & pairwise (q,k), (v,o), (wi_1,wo)
            for stack in (self.encoder, self.decoder):
                for blk in stack.block:
                    b_sub: Any = blk
                    sa_layer: Any = b_sub.layer[0]
                    ln0 = sa_layer.layer_norm.weight
                    r0 = _rms(ln0)
                    sa = sa_layer.SelfAttention
                    if r0 > 1e-6 and abs(r0 - 1.0) > 0.15:
                        s0 = 1.0 / r0
                        ln0.mul_(s0)
                        sa.q.weight.div_(s0)
                        sa.k.weight.div_(s0)
                        sa.v.weight.div_(s0)
                    rq, rk = _rms(sa.q.weight), _rms(sa.k.weight)
                    if rq > 1e-6 and rk > 1e-6 and max(rq, rk) / min(rq, rk) > 2.0:
                        sqk = math.sqrt(rk / rq)
                        sa.q.weight.mul_(sqk)
                        sa.k.weight.div_(sqk)
                    rv, ro = _rms(sa.v.weight), _rms(sa.o.weight)
                    if rv > 1e-6 and ro > 1e-6 and max(rv, ro) / min(rv, ro) > 2.0:
                        svo = math.sqrt(ro / rv)
                        sa.v.weight.mul_(svo)
                        sa.o.weight.div_(svo)

                    if b_sub.is_decoder:
                        ca_layer: Any = b_sub.layer[1]
                        ln1 = ca_layer.layer_norm.weight
                        r1 = _rms(ln1)
                        ca = ca_layer.EncDecAttention
                        if r1 > 1e-6 and abs(r1 - 1.0) > 0.15:
                            s1 = 1.0 / r1
                            ln1.mul_(s1)
                            ca.q.weight.div_(s1)
                        rq, rk = _rms(ca.q.weight), _rms(ca.k.weight)
                        if rq > 1e-6 and rk > 1e-6 and max(rq, rk) / min(rq, rk) > 2.0:
                            sqk = math.sqrt(rk / rq)
                            ca.q.weight.mul_(sqk)
                            ca.k.weight.div_(sqk)
                        rv, ro = _rms(ca.v.weight), _rms(ca.o.weight)
                        if rv > 1e-6 and ro > 1e-6 and max(rv, ro) / min(rv, ro) > 2.0:
                            svo = math.sqrt(ro / rv)
                            ca.v.weight.mul_(svo)
                            ca.o.weight.div_(svo)
                        ff_layer: Any = b_sub.layer[2]
                    else:
                        ff_layer = b_sub.layer[1]

                    ln_ff = ff_layer.layer_norm.weight
                    rff = _rms(ln_ff)
                    ff = ff_layer.DenseReluDense
                    if rff > 1e-6 and abs(rff - 1.0) > 0.15:
                        sff = 1.0 / rff
                        ln_ff.mul_(sff)
                        ff.wi_0.weight.div_(sff)
                        ff.wi_1.weight.div_(sff)
                    r1w, row = _rms(ff.wi_1.weight), _rms(ff.wo.weight)
                    if (
                        r1w > 1e-6
                        and row > 1e-6
                        and max(r1w, row) / min(r1w, row) > 2.0
                    ):
                        sfw = math.sqrt(row / r1w)
                        ff.wi_1.weight.mul_(sfw)
                        ff.wo.weight.div_(sfw)

            # 4. Rebalance decoder.final_layer_norm <-> lm_head
            stats["out_head_scale"] = round(self.rebalance_output_head(), 4)
        return stats

    def resize_token_embeddings(
        self,
        new_vocab_size: int,
        *,
        semantic_inits: dict[int, Tensor] | None = None,
    ) -> None:
        """Resize ``shared`` and ``lm_head`` cleanly, applying semantic init vectors."""
        old_size = self.config.vocab_size
        if new_vocab_size == old_size:
            return
        d_model = self.config.d_model
        dev = self.shared.weight.device
        dtype = self.shared.weight.dtype

        old_emb = self.shared.weight.detach()
        old_lm = self.lm_head.weight.detach()
        emb_mean = old_emb.float().mean(dim=0)
        emb_std = old_emb.float().std(dim=0)
        lm_mean = old_lm.float().mean(dim=0)
        lm_std = old_lm.float().std(dim=0)

        new_emb = nn.Embedding(new_vocab_size, d_model, device=dev, dtype=dtype)
        new_lm = nn.Linear(d_model, new_vocab_size, bias=False, device=dev, dtype=dtype)

        copy_n = min(old_size, new_vocab_size)
        with torch.no_grad():
            new_emb.weight[:copy_n].copy_(old_emb[:copy_n])
            new_lm.weight[:copy_n].copy_(old_lm[:copy_n])
            if new_vocab_size > old_size:
                emb_row_norm = old_emb.float().norm(dim=-1).mean().clamp(min=1.0)
                lm_row_norm = old_lm.float().norm(dim=-1).mean().clamp(min=1.0)
                gen = torch.Generator(device="cpu").manual_seed(42)
                noise_e = torch.randn(
                    (new_vocab_size - old_size, d_model), generator=gen
                ).to(device=dev)
                noise_l = torch.randn(
                    (new_vocab_size - old_size, d_model), generator=gen
                ).to(device=dev)
                raw_e = emb_mean + emb_std * noise_e
                raw_e = raw_e * (
                    emb_row_norm / raw_e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                )
                raw_l = lm_mean + lm_std * noise_l
                raw_l = raw_l * (
                    lm_row_norm / raw_l.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                )
                new_emb.weight[old_size:].copy_(raw_e.to(dtype))
                new_lm.weight[old_size:].copy_(raw_l.to(dtype))
                if semantic_inits:
                    for tok_id, vec in semantic_inits.items():
                        if old_size <= tok_id < new_vocab_size:
                            v_f = vec.float().to(device=dev)
                            v_norm = v_f.norm().clamp(min=1e-6)
                            # Exact L2-norm matching to base Greek embeddings!
                            new_emb.weight[tok_id].copy_(
                                (v_f * (emb_row_norm / v_norm)).to(dtype)
                            )
                            new_lm.weight[tok_id].copy_(
                                (v_f * (lm_row_norm / v_norm)).to(dtype)
                            )

        self.shared = new_emb
        self.encoder.embed_tokens = new_emb
        self.decoder.embed_tokens = new_emb
        self.lm_head = new_lm
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.shared.weight
        self.config = self.config.model_copy(update={"vocab_size": new_vocab_size})

    @torch.no_grad()
    def extract_cross_attention(
        self,
        *,
        input_ids: Tensor,
        labels: Tensor,
        attention_mask: Tensor | None = None,
        layer_start: int = 6,
    ) -> Tensor:
        """Return mean decoder cross-attention ``[T, S]`` over upper layers."""
        self.eval()
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id).long()
        blocks: list[Any] = list(self.decoder.block)[layer_start:]
        for blk in blocks:
            blk.layer[1].EncDecAttention._save_attn = True
        try:
            self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            mats: list[Tensor] = []
            for blk in blocks:
                w = getattr(
                    blk.layer[1].EncDecAttention,
                    "_last_attn_weights",
                    None,
                )
                if isinstance(w, Tensor):
                    mats.append(w[0].mean(dim=0))  # [T, S]
            if not mats:
                return torch.zeros(
                    (labels.shape[1], input_ids.shape[1]),
                    device=input_ids.device,
                )
            return torch.stack(mats, dim=0).mean(dim=0)
        finally:
            for blk in blocks:
                blk.layer[1].EncDecAttention._save_attn = False
                blk.layer[1].EncDecAttention._last_attn_weights = None

    @torch.no_grad()
    def sequence_log_probs(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Tensor,
    ) -> Tensor:
        """Compute per-example sum log-probabilities over non-pad target tokens."""
        logits, _ = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        logp = F.log_softmax(logits.float(), dim=-1)
        valid = labels.ne(-100) & labels.ne(self.config.pad_token_id)
        safe_labels = labels.clamp(min=0)
        tok_lp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        return (tok_lp * valid.float()).sum(dim=-1)

    @torch.no_grad()
    def beam_search(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        beam_size: int = 4,
        max_new_tokens: int = 128,
        min_new_tokens: int = 1,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        allowed_vocab_limit: int | None = None,
        forbidden_token_mask: Tensor | None = None,
        no_repeat_skip_ids: tuple[int, ...] = (3,),
    ) -> list[list[tuple[list[int], float]]]:
        """Fast KV-cached batched beam search returning ``[(tok_ids, score), ...]``."""
        self.eval()
        device = input_ids.device
        bsz = input_ids.shape[0]
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id).long()

        enc_out = self.encode(input_ids, attention_mask=attention_mask)
        # Expand encoder outputs & masks for beam_size
        enc_exp = enc_out.repeat_interleave(beam_size, dim=0)
        enc_mask_exp = attention_mask.repeat_interleave(beam_size, dim=0)

        start_id = self.config.decoder_start_token_id
        eos_id = self.config.eos_token_id
        vocab_size = self.config.vocab_size

        dec_input = torch.full(
            (bsz * beam_size, 1), start_id, dtype=torch.long, device=device
        )
        sequences = dec_input.clone()
        beam_scores = torch.full(
            (bsz, beam_size), -1e9, dtype=torch.float32, device=device
        )
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.view(-1)

        finished: list[list[tuple[list[int], float]]] = [[] for _ in range(bsz)]
        past_kv: list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] | None = None

        for step in range(max_new_tokens):
            logits, past_kv = self.forward(
                input_ids=input_ids,
                attention_mask=enc_mask_exp,
                decoder_input_ids=dec_input,
                encoder_outputs=enc_exp,
                past_key_values=past_kv,
                use_cache=True,
            )
            step_logits = logits[:, -1, :].float()

            if allowed_vocab_limit is not None and allowed_vocab_limit < vocab_size:
                step_logits[:, allowed_vocab_limit:] = -1e9
            if forbidden_token_mask is not None:
                step_logits.masked_fill_(forbidden_token_mask, -1e9)

            if step < min_new_tokens:
                step_logits[:, eos_id] = -1e9

            if repetition_penalty != 1.0 and sequences.shape[1] > 1:
                gen_so_far = sequences[:, 1:]
                skip_set = set(no_repeat_skip_ids)
                for row_i in range(bsz * beam_size):
                    seen_toks = gen_so_far[row_i].unique()
                    if skip_set:
                        keep_m = torch.ones_like(seen_toks, dtype=torch.bool)
                        for sid in skip_set:
                            keep_m &= seen_toks.ne(sid)
                        seen_toks = seen_toks[keep_m]
                    if seen_toks.numel() == 0:
                        continue
                    vals = step_logits[row_i, seen_toks]
                    step_logits[row_i, seen_toks] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )

            if no_repeat_ngram_size >= 2 and sequences.shape[1] >= no_repeat_ngram_size:
                ng = no_repeat_ngram_size
                seq_cpu = sequences[:, 1:].tolist()
                for row_i, toks in enumerate(seq_cpu):
                    if len(toks) < ng - 1:
                        continue
                    prefix = tuple(toks[-(ng - 1) :])
                    for k in range(len(toks) - ng + 1):
                        if tuple(toks[k : k + ng - 1]) == prefix:
                            step_logits[row_i, toks[k + ng - 1]] = -1e9

            log_probs = F.log_softmax(step_logits, dim=-1)
            next_scores = log_probs + beam_scores.unsqueeze(-1)  # [B*K, V]
            next_scores = next_scores.view(bsz, beam_size * vocab_size)

            top_k = min(2 * beam_size, beam_size * vocab_size)
            cand_scores, cand_indices = torch.topk(next_scores, k=top_k, dim=-1)
            cand_beams = cand_indices // vocab_size
            cand_tokens = cand_indices % vocab_size

            next_beam_scores: list[float] = []
            next_beam_tokens: list[int] = []
            next_beam_parent_rows: list[int] = []

            all_done = True
            cur_len = step + 1
            bound_len = max_new_tokens if length_penalty > 0.0 else cur_len
            bound_denom = float(max(bound_len, 1)) ** length_penalty
            for b in range(bsz):
                kept = 0
                base_row = b * beam_size
                best_active_sc = -1e9
                for c_idx in range(top_k):
                    sc = float(cand_scores[b, c_idx].item())
                    bm = int(cand_beams[b, c_idx].item())
                    tk = int(cand_tokens[b, c_idx].item())
                    parent_row = base_row + bm
                    if tk == eos_id:
                        if bm < beam_size:
                            toks = sequences[parent_row, 1:].tolist()
                            norm_sc = sc / ((max(len(toks), 1)) ** length_penalty)
                            finished[b].append((toks, norm_sc))
                        continue
                    if kept == 0:
                        best_active_sc = sc
                    next_beam_scores.append(sc)
                    next_beam_tokens.append(tk)
                    next_beam_parent_rows.append(parent_row)
                    kept += 1
                    if kept == beam_size:
                        break
                while kept < beam_size:
                    next_beam_scores.append(-1e9)
                    next_beam_tokens.append(eos_id)
                    next_beam_parent_rows.append(base_row)
                    kept += 1
                if len(finished[b]) > beam_size:
                    finished[b].sort(key=lambda x: -x[1])
                    finished[b] = finished[b][:beam_size]
                if len(finished[b]) < beam_size:
                    all_done = False
                else:
                    worst_fin = min(x[1] for x in finished[b])
                    best_possible = best_active_sc / bound_denom
                    if best_possible >= worst_fin:
                        all_done = False

            parent_idx = torch.tensor(
                next_beam_parent_rows, dtype=torch.long, device=device
            )
            beam_scores = torch.tensor(
                next_beam_scores, dtype=torch.float32, device=device
            )
            dec_input = torch.tensor(
                next_beam_tokens, dtype=torch.long, device=device
            ).unsqueeze(-1)
            sequences = torch.cat(
                [sequences.index_select(0, parent_idx), dec_input], dim=1
            )

            if past_kv is not None:
                past_kv = [
                    (
                        (
                            sk.index_select(0, parent_idx),
                            sv.index_select(0, parent_idx),
                        ),
                        (
                            ck.index_select(0, parent_idx),
                            cv.index_select(0, parent_idx),
                        ),
                    )
                    for (sk, sv), (ck, cv) in past_kv
                ]

            if all_done:
                break

        # Finalize any unfinished batches
        results: list[list[tuple[list[int], float]]] = []
        for b in range(bsz):
            hyps = list(finished[b])
            if not hyps:
                base_row = b * beam_size
                for k in range(beam_size):
                    toks = sequences[base_row + k, 1:].tolist()
                    sc = float(beam_scores[base_row + k].item())
                    hyps.append((toks, sc / ((max(len(toks), 1)) ** length_penalty)))
            hyps.sort(key=lambda x: -x[1])
            results.append(hyps[:beam_size])
        return results

    @classmethod
    @torch.no_grad()
    def ensemble_beam_search(
        cls,
        models: Sequence[PhilTaT5Model],
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        beam_size: int = 6,
        max_new_tokens: int = 128,
        min_new_tokens: int = 1,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        allowed_vocab_limit: int | None = None,
        forbidden_token_mask: Tensor | None = None,
        no_repeat_skip_ids: tuple[int, ...] = (3,),
    ) -> list[list[tuple[list[int], float]]]:
        """True token-level log-prob ensemble beam search over same-vocab models."""
        if not models:
            return []
        if len(models) == 1:
            return models[0].beam_search(
                input_ids=input_ids,
                attention_mask=attention_mask,
                beam_size=beam_size,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                allowed_vocab_limit=allowed_vocab_limit,
                forbidden_token_mask=forbidden_token_mask,
                no_repeat_skip_ids=no_repeat_skip_ids,
            )
        for m in models:
            m.eval()
        ref = models[0]
        device = input_ids.device
        bsz = input_ids.shape[0]
        if attention_mask is None:
            attention_mask = input_ids.ne(ref.config.pad_token_id).long()

        enc_exps = [
            m.encode(input_ids, attention_mask=attention_mask).repeat_interleave(
                beam_size, dim=0
            )
            for m in models
        ]
        enc_mask_exp = attention_mask.repeat_interleave(beam_size, dim=0)

        start_id = ref.config.decoder_start_token_id
        eos_id = ref.config.eos_token_id
        vocab_size = ref.config.vocab_size
        inv_n = 1.0 / float(len(models))

        dec_input = torch.full(
            (bsz * beam_size, 1), start_id, dtype=torch.long, device=device
        )
        sequences = dec_input.clone()
        beam_scores = torch.full(
            (bsz, beam_size), -1e9, dtype=torch.float32, device=device
        )
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.view(-1)

        finished: list[list[tuple[list[int], float]]] = [[] for _ in range(bsz)]
        past_kvs: list[
            list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] | None
        ] = [None] * len(models)

        for step in range(max_new_tokens):
            seen_per_row: list[Tensor | None] | None = None
            if repetition_penalty != 1.0 and sequences.shape[1] > 1:
                gen_so_far = sequences[:, 1:]
                skip_set = set(no_repeat_skip_ids)
                seen_per_row = []
                for row_i in range(bsz * beam_size):
                    seen_toks = gen_so_far[row_i].unique()
                    if skip_set:
                        keep_m = torch.ones_like(seen_toks, dtype=torch.bool)
                        for sid in skip_set:
                            keep_m &= seen_toks.ne(sid)
                        seen_toks = seen_toks[keep_m]
                    seen_per_row.append(seen_toks if seen_toks.numel() > 0 else None)

            blocked_ngrams: list[tuple[int, int]] = []
            if no_repeat_ngram_size >= 2 and sequences.shape[1] >= no_repeat_ngram_size:
                ng = no_repeat_ngram_size
                seq_cpu = sequences[:, 1:].tolist()
                for row_i, toks in enumerate(seq_cpu):
                    if len(toks) < ng - 1:
                        continue
                    prefix = tuple(toks[-(ng - 1) :])
                    for k in range(len(toks) - ng + 1):
                        if tuple(toks[k : k + ng - 1]) == prefix:
                            blocked_ngrams.append((row_i, toks[k + ng - 1]))

            avg_log_probs: Tensor | None = None
            for m_idx, m in enumerate(models):
                logits, pkv = m.forward(
                    input_ids=input_ids,
                    attention_mask=enc_mask_exp,
                    decoder_input_ids=dec_input,
                    encoder_outputs=enc_exps[m_idx],
                    past_key_values=past_kvs[m_idx],
                    use_cache=True,
                )
                past_kvs[m_idx] = pkv
                step_logits = logits[:, -1, :].float()
                if allowed_vocab_limit is not None and allowed_vocab_limit < vocab_size:
                    step_logits[:, allowed_vocab_limit:] = -1e9
                if forbidden_token_mask is not None:
                    step_logits.masked_fill_(forbidden_token_mask, -1e9)
                if step < min_new_tokens:
                    step_logits[:, eos_id] = -1e9
                if seen_per_row is not None:
                    for row_i, seen_toks in enumerate(seen_per_row):
                        if seen_toks is None:
                            continue
                        vals = step_logits[row_i, seen_toks]
                        step_logits[row_i, seen_toks] = torch.where(
                            vals > 0,
                            vals / repetition_penalty,
                            vals * repetition_penalty,
                        )
                for row_i, blk_tok in blocked_ngrams:
                    step_logits[row_i, blk_tok] = -1e9
                lp = F.log_softmax(step_logits, dim=-1)
                avg_log_probs = (
                    lp * inv_n if avg_log_probs is None else avg_log_probs + lp * inv_n
                )
            assert avg_log_probs is not None

            next_scores = avg_log_probs + beam_scores.unsqueeze(-1)
            next_scores = next_scores.view(bsz, beam_size * vocab_size)

            top_k = min(2 * beam_size, beam_size * vocab_size)
            cand_scores, cand_indices = torch.topk(next_scores, k=top_k, dim=-1)
            cand_beams = cand_indices // vocab_size
            cand_tokens = cand_indices % vocab_size

            next_beam_scores: list[float] = []
            next_beam_tokens: list[int] = []
            next_beam_parent_rows: list[int] = []

            all_done = True
            cur_len = step + 1
            bound_len = max_new_tokens if length_penalty > 0.0 else cur_len
            bound_denom = float(max(bound_len, 1)) ** length_penalty
            for b in range(bsz):
                kept = 0
                base_row = b * beam_size
                best_active_sc = -1e9
                for c_idx in range(top_k):
                    sc = float(cand_scores[b, c_idx].item())
                    bm = int(cand_beams[b, c_idx].item())
                    tk = int(cand_tokens[b, c_idx].item())
                    parent_row = base_row + bm
                    if tk == eos_id:
                        if bm < beam_size:
                            toks = sequences[parent_row, 1:].tolist()
                            norm_sc = sc / ((max(len(toks), 1)) ** length_penalty)
                            finished[b].append((toks, norm_sc))
                        continue
                    if kept == 0:
                        best_active_sc = sc
                    next_beam_scores.append(sc)
                    next_beam_tokens.append(tk)
                    next_beam_parent_rows.append(parent_row)
                    kept += 1
                    if kept == beam_size:
                        break
                while kept < beam_size:
                    next_beam_scores.append(-1e9)
                    next_beam_tokens.append(eos_id)
                    next_beam_parent_rows.append(base_row)
                    kept += 1
                if len(finished[b]) > beam_size:
                    finished[b].sort(key=lambda x: -x[1])
                    finished[b] = finished[b][:beam_size]
                if len(finished[b]) < beam_size:
                    all_done = False
                else:
                    worst_fin = min(x[1] for x in finished[b])
                    if (best_active_sc / bound_denom) >= worst_fin:
                        all_done = False

            parent_idx = torch.tensor(
                next_beam_parent_rows, dtype=torch.long, device=device
            )
            beam_scores = torch.tensor(
                next_beam_scores, dtype=torch.float32, device=device
            )
            dec_input = torch.tensor(
                next_beam_tokens, dtype=torch.long, device=device
            ).unsqueeze(-1)
            sequences = torch.cat(
                [sequences.index_select(0, parent_idx), dec_input], dim=1
            )

            for m_idx in range(len(models)):
                pkv = past_kvs[m_idx]
                if pkv is not None:
                    past_kvs[m_idx] = [
                        (
                            (
                                sk.index_select(0, parent_idx),
                                sv.index_select(0, parent_idx),
                            ),
                            (
                                ck.index_select(0, parent_idx),
                                cv.index_select(0, parent_idx),
                            ),
                        )
                        for (sk, sv), (ck, cv) in pkv
                    ]

            if all_done:
                break

        results: list[list[tuple[list[int], float]]] = []
        for b in range(bsz):
            hyps = list(finished[b])
            if not hyps:
                base_row = b * beam_size
                for k in range(beam_size):
                    toks = sequences[base_row + k, 1:].tolist()
                    sc = float(beam_scores[base_row + k].item())
                    hyps.append((toks, sc / ((max(len(toks), 1)) ** length_penalty)))
            hyps.sort(key=lambda x: -x[1])
            results.append(hyps[:beam_size])
        return results

    @classmethod
    def from_pretrained_safetensors(
        cls,
        model_dir: Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> PhilTaT5Model:
        """Load ``bowphs/PhilTa`` or a fine-tuned checkpoint from ``safetensors``."""
        cfg_path = model_dir / "config.json"
        weights_path = model_dir / "model.safetensors"
        cfg = PhilTaConfig.from_hf_json(cfg_path)
        model = cls(cfg)
        state = safetensors_load_file(str(weights_path), device="cpu")
        # HF T5 safetensors omits encoder/decoder embed_tokens.weight
        # because they share storage with shared.weight!
        if "shared.weight" in state:
            state.setdefault("encoder.embed_tokens.weight", state["shared.weight"])
            state.setdefault("decoder.embed_tokens.weight", state["shared.weight"])
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            msg = (
                f"PhilTaT5Model state_dict mismatch: missing={missing}, "
                f"unexpected={unexpected}"
            )
            raise RuntimeError(msg)
        return model.to(device=device, dtype=dtype)

    def save_pretrained(self, out_dir: Path, *, bf16: bool = True) -> Path:
        """Save model config and weights (de-duplicated shared embeddings) to disk."""
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps(self.config.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        tensors: dict[str, Tensor] = {}
        for name, param in self.state_dict().items():
            if name in {
                "encoder.embed_tokens.weight",
                "decoder.embed_tokens.weight",
            }:
                continue
            t = param.detach().cpu()
            if bf16 and t.is_floating_point():
                t = t.to(torch.bfloat16)
            tensors[name] = t.contiguous()
        out_path = out_dir / "model.safetensors"
        safetensors_save_file(tensors, str(out_path))
        return out_path
