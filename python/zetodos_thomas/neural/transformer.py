# SPDX-License-Identifier: Apache-2.0
"""Compact Pre-LN Encoder-Decoder Transformer & Causal Koine LM (from scratch)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from safetensors.torch import load_file, save_file
from torch import Tensor, nn


def resolve_torch_device(device: torch.device | str = "cpu") -> torch.device:
    """Resolve ``auto`` to MPS/CUDA when available, otherwise use requested device."""
    if isinstance(device, torch.device):
        return device
    req = str(device).strip().lower()
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


class Seq2SeqConfig(BaseModel):
    """Serializable architecture configuration for ``KoineSeq2SeqTransformer``."""

    vocab_size: int = 8000
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    num_enc_layers: int = 5
    num_dec_layers: int = 5
    dropout: float = 0.30
    attn_dropout: float = 0.15
    max_len: int = 512
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    greekify_source: bool = False
    unaccented_target: bool = False
    use_gloss_hints: bool = False
    use_target_lang_tag: bool = False
    canonicalize_preps: bool = False
    explicit_morph_cues: bool = False
    decompose_compounds: bool = False
    reverse_pure_coptic: bool = False
    gloss_dropout_prob: float = 0.0
    punct_dropout_prob: float = 0.0
    homograph_safe_gloss: bool = False
    multi_sense_gloss: bool = False
    explicit_morph_cues_v6: bool = False
    enhanced_unpunctuated_splits: bool = False


class KoineCausalLMConfig(BaseModel):
    """Serializable configuration for standalone from-scratch Koine Causal LM."""

    vocab_size: int = 8000
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    num_layers: int = 4
    dropout: float = 0.25
    attn_dropout: float = 0.15
    max_len: int = 512
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unaccented_target: bool = False


class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor, *, offset: int = 0) -> Tensor:
        pe_buf = self.get_buffer("pe")
        return x + pe_buf[:, offset : offset + x.size(1), :].to(dtype=x.dtype)


class _PreLNEncoderLayer(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_dropout: float
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, src_key_padding_mask: Tensor | None) -> Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(
            h,
            h,
            h,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class _PreLNDecoderLayer(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_dropout: float
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def precompute_cross_kv(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Project encoder memory once into `[B, H, S, d_h]` cross-attention K/V."""
        bsz, s_len, d_model = memory.shape
        n_heads = self.cross_attn.num_heads
        d_head = d_model // n_heads
        w = self.cross_attn.in_proj_weight
        b = self.cross_attn.in_proj_bias
        kv = F.linear(
            memory,
            w[d_model:, :],
            b[d_model:] if b is not None else None,
        )
        k, v = kv.chunk(2, dim=-1)
        k = k.view(bsz, s_len, n_heads, d_head).transpose(1, 2).contiguous()
        v = v.view(bsz, s_len, n_heads, d_head).transpose(1, 2).contiguous()
        return k, v

    def forward_step(
        self,
        x_step: Tensor,
        *,
        past_self_kv: tuple[Tensor, Tensor] | None,
        cross_kv: tuple[Tensor, Tensor],
        memory_key_padding_mask: Tensor | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Single-token incremental decode step with KV-caching (eval mode)."""
        bsz, _, d_model = x_step.shape
        n_heads = self.self_attn.num_heads
        d_head = d_model // n_heads

        # 1. Incremental self-attention using cached past K/V
        h = self.norm1(x_step)
        qkv = F.linear(h, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k_new, v_new = qkv.chunk(3, dim=-1)
        q = q.view(bsz, 1, n_heads, d_head).transpose(1, 2)
        k_new = k_new.view(bsz, 1, n_heads, d_head).transpose(1, 2)
        v_new = v_new.view(bsz, 1, n_heads, d_head).transpose(1, 2)
        if past_self_kv is not None:
            k_all = torch.cat([past_self_kv[0], k_new], dim=2)
            v_all = torch.cat([past_self_kv[1], v_new], dim=2)
        else:
            k_all = k_new
            v_all = v_new
        sa_ctx = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        sa_ctx = sa_ctx.transpose(1, 2).contiguous().view(bsz, 1, d_model)
        sa_out = self.self_attn.out_proj(sa_ctx)
        x = x_step + self.drop1(sa_out)

        # 2. Cross-attention using precomputed encoder K/V
        h2 = self.norm2(x)
        cw = self.cross_attn.in_proj_weight
        cb = self.cross_attn.in_proj_bias
        cq = F.linear(h2, cw[:d_model, :], cb[:d_model] if cb is not None else None)
        cq = cq.view(bsz, 1, n_heads, d_head).transpose(1, 2)
        ck, cv = cross_kv
        if ck.size(0) == 1 and bsz > 1:
            ck = ck.expand(bsz, -1, -1, -1)
            cv = cv.expand(bsz, -1, -1, -1)
        ca_mask: Tensor | None = None
        if memory_key_padding_mask is not None and bool(memory_key_padding_mask.any()):
            mask_b = (
                memory_key_padding_mask.expand(bsz, -1)
                if memory_key_padding_mask.size(0) == 1 and bsz > 1
                else memory_key_padding_mask
            )
            ca_mask = (~mask_b).unsqueeze(1).unsqueeze(2)
        ca_ctx = F.scaled_dot_product_attention(
            cq, ck, cv, attn_mask=ca_mask, is_causal=False
        )
        ca_ctx = ca_ctx.transpose(1, 2).contiguous().view(bsz, 1, d_model)
        ca_out = self.cross_attn.out_proj(ca_ctx)
        x = x + self.drop2(ca_out)
        x = x + self.ffn(self.norm3(x))
        return x, (k_all, v_all)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        *,
        tgt_causal_mask: Tensor,
        tgt_key_padding_mask: Tensor | None,
        memory_key_padding_mask: Tensor | None,
        need_cross_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        h = self.norm1(x)
        sa_out, _ = self.self_attn(
            h,
            h,
            h,
            attn_mask=tgt_causal_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop1(sa_out)

        h2 = self.norm2(x)
        ca_out, ca_weights = self.cross_attn(
            h2,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_cross_weights,
            average_attn_weights=True,
        )
        x = x + self.drop2(ca_out)
        x = x + self.ffn(self.norm3(x))
        return x, ca_weights


class KoineSeq2SeqTransformer(nn.Module):
    """From-scratch Pre-LN Encoder-Decoder Transformer with cross-attn export."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.config = config
        self.scale = math.sqrt(config.d_model)
        self.embed = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.pos_enc = _SinusoidalPositionalEncoding(
            config.d_model, max_len=max(config.max_len * 2, 1024)
        )
        self.embed_drop = nn.Dropout(config.dropout)
        self.encoder_layers = nn.ModuleList(
            [
                _PreLNEncoderLayer(
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    config.dropout,
                    config.attn_dropout,
                )
                for _ in range(config.num_enc_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(config.d_model)
        self.decoder_layers = nn.ModuleList(
            [
                _PreLNDecoderLayer(
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    config.dropout,
                    config.attn_dropout,
                )
                for _ in range(config.num_dec_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying between shared BPE embedding and output projection
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=self.config.d_model**-0.5)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()

    def encode(self, src_ids: Tensor) -> tuple[Tensor, Tensor]:
        src_pad_mask = src_ids.eq(self.config.pad_id)
        x = self.embed_drop(self.pos_enc(self.embed(src_ids) * self.scale))
        for layer in self.encoder_layers:
            x = layer(x, src_pad_mask)
        return self.enc_norm(x), src_pad_mask

    def precompute_cross_kv(self, memory: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Precompute per-layer cross-attention K/V tensors from encoder memory."""
        out: list[tuple[Tensor, Tensor]] = []
        for layer in self.decoder_layers:
            assert isinstance(layer, _PreLNDecoderLayer)
            out.append(layer.precompute_cross_kv(memory))
        return out

    def decode_step(
        self,
        next_tok_ids: Tensor,
        *,
        step_idx: int,
        cross_kv: list[tuple[Tensor, Tensor]],
        src_pad_mask: Tensor | None,
        past_self_kv: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor]]]:
        """Incremental 1-token decode returning `(logits, dec_hidden, new_past_kv)`."""
        if next_tok_ids.dim() == 1:
            next_tok_ids = next_tok_ids.unsqueeze(1)
        x = self.embed_drop(
            self.pos_enc(self.embed(next_tok_ids) * self.scale, offset=step_idx)
        )
        new_past: list[tuple[Tensor, Tensor]] = []
        for idx, layer in enumerate(self.decoder_layers):
            assert isinstance(layer, _PreLNDecoderLayer)
            layer_past = past_self_kv[idx] if past_self_kv is not None else None
            x, updated_kv = layer.forward_step(
                x,
                past_self_kv=layer_past,
                cross_kv=cross_kv[idx],
                memory_key_padding_mask=src_pad_mask,
            )
            new_past.append(updated_kv)
        hidden = self.dec_norm(x).squeeze(1)
        logits = self.lm_head(hidden)
        return logits, hidden, new_past

    def decode_with_hidden(
        self,
        tgt_ids: Tensor,
        memory: Tensor,
        src_pad_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Full teacher-forced decode returning `(logits, pre_lm_hidden [B, T, d])`."""
        t_len = tgt_ids.size(1)
        tgt_pad_mask = tgt_ids.eq(self.config.pad_id)
        causal_mask = torch.triu(
            torch.ones((t_len, t_len), device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.embed_drop(self.pos_enc(self.embed(tgt_ids) * self.scale))
        for layer in self.decoder_layers:
            x, _ = layer(
                x,
                memory,
                tgt_causal_mask=causal_mask,
                tgt_key_padding_mask=tgt_pad_mask,
                memory_key_padding_mask=src_pad_mask,
                need_cross_weights=False,
            )
        hidden = self.dec_norm(x)
        return self.lm_head(hidden), hidden

    def decode(
        self,
        tgt_ids: Tensor,
        memory: Tensor,
        src_pad_mask: Tensor,
        *,
        return_cross_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        t_len = tgt_ids.size(1)
        tgt_pad_mask = tgt_ids.eq(self.config.pad_id)
        causal_mask = torch.triu(
            torch.ones((t_len, t_len), device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.embed_drop(self.pos_enc(self.embed(tgt_ids) * self.scale))
        n_dec = len(self.decoder_layers)
        attn_accum: list[Tensor] = []
        for idx, layer in enumerate(self.decoder_layers):
            want_w = return_cross_attn and idx >= max(0, n_dec - 2)
            x, w = layer(
                x,
                memory,
                tgt_causal_mask=causal_mask,
                tgt_key_padding_mask=tgt_pad_mask,
                memory_key_padding_mask=src_pad_mask,
                need_cross_weights=want_w,
            )
            if want_w and w is not None:
                attn_accum.append(w)
        logits = self.lm_head(self.dec_norm(x))
        avg_attn = torch.stack(attn_accum, dim=0).mean(dim=0) if attn_accum else None
        return logits, avg_attn

    def forward(
        self,
        src_ids: Tensor,
        tgt_in_ids: Tensor,
        *,
        return_cross_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        memory, src_pad_mask = self.encode(src_ids)
        return self.decode(
            tgt_in_ids,
            memory,
            src_pad_mask,
            return_cross_attn=return_cross_attn,
        )

    def save_safetensors(self, path: Path, *, fp16: bool = True) -> None:
        """Persist weights safely (de-tying lm_head.weight for safetensors)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_state = self.state_dict()
        tensors: dict[str, Tensor] = {}
        for k, v in raw_state.items():
            if k == "lm_head.weight":
                continue  # tied to embed.weight
            t = v.detach().cpu().contiguous()
            if fp16 and t.is_floating_point():
                t = t.half()
            tensors[k] = t
        save_file(tensors, str(path))

    @classmethod
    def load_safetensors(
        cls,
        path: Path,
        config: Seq2SeqConfig,
        *,
        device: torch.device | str = "cpu",
    ) -> KoineSeq2SeqTransformer:
        model = cls(config)
        loaded = load_file(str(path), device="cpu")
        float_state = {
            k: (v.float() if v.is_floating_point() else v) for k, v in loaded.items()
        }
        float_state["lm_head.weight"] = float_state["embed.weight"]
        model.load_state_dict(float_state, strict=True)
        model.lm_head.weight = model.embed.weight
        model.to(device)
        model.eval()
        return model


class _PreLNCausalBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_dropout: float
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: Tensor, causal_mask: Tensor, key_padding_mask: Tensor | None
    ) -> Tensor:
        h = self.norm1(x)
        out, _ = self.self_attn(
            h,
            h,
            h,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop1(out)
        x = x + self.ffn(self.norm2(x))
        return x


class KoineCausalLM(nn.Module):
    """Standalone from-scratch Koine Greek causal LM for noisy-channel reranking."""

    def __init__(self, config: KoineCausalLMConfig) -> None:
        super().__init__()
        self.config = config
        self.scale = math.sqrt(config.d_model)
        self.embed = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.pos_enc = _SinusoidalPositionalEncoding(
            config.d_model, max_len=max(config.max_len * 2, 1024)
        )
        self.embed_drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [
                _PreLNCausalBlock(
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    config.dropout,
                    config.attn_dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=self.config.d_model**-0.5)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()

    def forward(self, input_ids: Tensor) -> Tensor:
        t_len = input_ids.size(1)
        pad_mask = input_ids.eq(self.config.pad_id)
        causal_mask = torch.triu(
            torch.ones((t_len, t_len), device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.embed_drop(self.pos_enc(self.embed(input_ids) * self.scale))
        for layer in self.layers:
            x = layer(x, causal_mask, pad_mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def score_token_seqs(
        self, seqs: list[list[int]], *, device: torch.device | str = "cpu"
    ) -> list[float]:
        """Return total log-probability for each ``[BOS, ..., EOS]`` token sequence."""
        if not seqs:
            return []
        max_l = max(len(s) for s in seqs)
        if max_l < 2:
            return [0.0 for _ in seqs]
        batch = torch.full(
            (len(seqs), max_l), self.config.pad_id, dtype=torch.long, device=device
        )
        for idx, seq in enumerate(seqs):
            batch[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        logits = self.forward(batch[:, :-1])
        log_probs = F.log_softmax(logits, dim=-1)
        targets = batch[:, 1:]
        tok_lp = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        mask = targets.ne(self.config.pad_id).float()
        totals = (tok_lp * mask).sum(dim=1)
        return [float(x) for x in totals.cpu().tolist()]

    def save_safetensors(self, path: Path, *, fp16: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, Tensor] = {}
        for k, v in self.state_dict().items():
            if k == "lm_head.weight":
                continue
            t = v.detach().cpu().contiguous()
            if fp16 and t.is_floating_point():
                t = t.half()
            tensors[k] = t
        save_file(tensors, str(path))

    @classmethod
    def load_safetensors(
        cls,
        path: Path,
        config: KoineCausalLMConfig,
        *,
        device: torch.device | str = "cpu",
    ) -> KoineCausalLM:
        model = cls(config)
        loaded = load_file(str(path), device="cpu")
        float_state = {
            k: (v.float() if v.is_floating_point() else v) for k, v in loaded.items()
        }
        float_state["lm_head.weight"] = float_state["embed.weight"]
        model.load_state_dict(float_state, strict=True)
        model.lm_head.weight = model.embed.weight
        model.to(device)
        model.eval()
        return model
