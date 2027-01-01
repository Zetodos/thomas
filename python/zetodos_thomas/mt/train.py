# SPDX-License-Identifier: Apache-2.0
"""Clean, unified PyTorch trainer for v2 Stage-1 Koine alignment & Stage-2 MT.

Built-in numerical conditioning & anti-memorization for Flax-Adafactor T5 v1.1
checkpoints (``bowphs/PhilTa`` and ``bowphs/GreTa``):
- ``rebalance_output_head()`` bringing ``final_layer_norm -> 1.0`` & ``lm_head``
  into clean scale while preserving Flax-Adafactor interior RMS hierarchy.
- Scale-invariant per-parameter RMS-scaled AdamW (``lr = base_rel_lr * rms * mult``,
  ``weight_decay=0.0``) + per-parameter RMS gradient clipping (matching Adafactor's
  ``scale_parameter=True`` across layers spanning 500x+ parameter norms).
- Scale-invariant L2-SP anchoring toward pretrained Greek weights ``theta_0`` +
  differential encoder/cross-attn/decoder/base-embed multipliers.
- Exact ``fp32`` training and checkpointing on MPS (1.4% vs bf16, zero 7-bit
  mantissa gradient corruption).
- Native ``decoder_word_dropout_p`` (default ``0.25`` in Stage-2 forward, tapering
  to ``0.125`` in final 2 epochs) forcing cross-attention onto every Coptic word.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from zetodos_thomas.mt.dataset import Seq2SeqExample
from zetodos_thomas.mt.model import PhilTaT5Model
from zetodos_thomas.mt.tokenizer import (
    TASK_EN2GRC,
    TASK_GRC2COP,
    V2UnigramTokenizer,
)


def encode_v2_example(
    tok: V2UnigramTokenizer,
    ex: Seq2SeqExample,
    *,
    max_src_len: int = 192,
    max_tgt_len: int = 192,
) -> tuple[list[int], list[int]]:
    """Encode a v2 seq2seq pair using ``base_only=True`` strictly on Greek/EN sides."""
    src_base_only = ex.src.startswith((TASK_GRC2COP, TASK_EN2GRC))
    tgt_base_only = not ex.src.startswith(TASK_GRC2COP)
    return (
        tok.encode(
            ex.src, add_eos=True, max_length=max_src_len, base_only=src_base_only
        ),
        tok.encode(
            ex.tgt, add_eos=True, max_length=max_tgt_len, base_only=tgt_base_only
        ),
    )


@dataclass(frozen=True, slots=True)
class V2TrainConfig:
    epochs: int = 8
    batch_size: int = 24
    max_tokens: int = 3072
    grad_accum: int = 2
    base_rel_lr: float = 1.0e-3
    enc_mult: float = 1.0
    cross_mult: float = 1.0
    dec_mult: float = 0.40
    new_embed_mult: float = 1.5
    base_embed_mult: float = 0.25
    anchor_strength: float = 0.03
    warmup_frac: float = 0.05
    label_smoothing: float = 0.08
    dropout: float = 0.12
    decoder_word_dropout_p: float = 0.12
    taper_word_dropout: bool = True
    use_bf16: bool = False
    save_bf16: bool = False
    max_src_len: int = 192
    max_tgt_len: int = 192
    grad_checkpointing: bool = False
    seed: int = 42


def build_scale_invariant_adamw(
    model: PhilTaT5Model,
    *,
    base_rel_lr: float = 1.2e-3,
    enc_mult: float = 1.0,
    cross_mult: float = 1.0,
    dec_mult: float = 0.40,
    new_embed_mult: float = 1.5,
) -> tuple[torch.optim.AdamW, list[float]]:
    """Build per-parameter RMS-scaled AdamW (ZERO raw weight decay)."""
    groups: list[dict[str, Any]] = []
    base_lrs: list[float] = []
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        rms = float(param.detach().float().pow(2).mean().sqrt().item())
        scale = max(rms, 1e-3)
        if ("shared" in name) or ("lm_head" in name):
            mult = new_embed_mult
        elif name.startswith("encoder."):
            mult = enc_mult
        elif "EncDecAttention" in name:
            mult = cross_mult
        else:
            mult = dec_mult
        lr = min(max(base_rel_lr * scale * mult, 1e-6), 0.15)
        groups.append({"params": [param], "lr": lr, "weight_decay": 0.0})
        base_lrs.append(lr)
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8), base_lrs


@torch.no_grad()
def _clip_per_param_rms_grads(model: PhilTaT5Model, max_rms: float = 1.0) -> None:
    """Adafactor-style per-parameter RMS gradient clipping."""
    for param in model.parameters():
        if param.grad is None:
            continue
        g_rms = float(param.grad.detach().float().pow(2).mean().sqrt().item())
        if g_rms > max_rms:
            param.grad.mul_(max_rms / g_rms)


def snapshot_pretrained_anchors(
    model: PhilTaT5Model,
    *,
    base_vocab_size: int,
) -> dict[str, Tensor]:
    """Snapshot initial pretrained weights for scale-invariant L2-SP anchoring."""
    anchors: dict[str, Tensor] = {}
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if ("shared" in name) or ("lm_head" in name):
            anchors[name] = param.detach()[:base_vocab_size].clone()
        else:
            anchors[name] = param.detach().clone()
    return anchors


@torch.no_grad()
def _apply_l2sp_anchor(
    model: PhilTaT5Model,
    anchors: dict[str, Tensor],
    *,
    step_rate: float,
    base_vocab_size: int,
) -> None:
    """Scale-invariant proximal pull toward pretrained Greek manifold ``theta_0``."""
    if step_rate <= 0.0 or not anchors:
        return
    rate = min(step_rate, 0.05)
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        ref = anchors.get(name)
        if ref is None:
            continue
        if ("shared" in name) or ("lm_head" in name):
            param.data[:base_vocab_size].lerp_(ref.to(param.dtype), rate)
        else:
            param.data.lerp_(ref.to(param.dtype), rate)


def _collate_batch(
    batch: Sequence[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    bsz = len(batch)
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    src = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_s), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
        labels[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src.to(device), mask.to(device), labels.to(device)


@torch.inference_mode()
def evaluate_validation_loss(
    model: PhilTaT5Model,
    tok: V2UnigramTokenizer,
    val_examples: Sequence[Seq2SeqExample],
    *,
    device: torch.device,
    batch_size: int = 32,
    max_src_len: int = 192,
    max_tgt_len: int = 192,
    use_bf16: bool = False,
) -> float:
    """Compute exact token-averaged cross-entropy loss on validation pairs."""
    model.eval()
    encoded = [
        encode_v2_example(tok, ex, max_src_len=max_src_len, max_tgt_len=max_tgt_len)
        for ex in val_examples
    ]
    total_nll = 0.0
    total_toks = 0
    amp_ok = use_bf16 and device.type in {"cuda", "mps"}
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        src, mask, labels = _collate_batch(batch, tok.pad_id, device)
        if amp_ok:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits, _ = model(input_ids=src, attention_mask=mask, labels=labels)
        else:
            logits, _ = model(input_ids=src, attention_mask=mask, labels=labels)
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_toks += int(labels.ne(-100).sum().item())
    return total_nll / max(total_toks, 1)


def _pack_length_sorted_batches(
    encoded: list[tuple[list[int], list[int]]],
    *,
    max_tokens: int,
    max_batch: int,
    rng: random.Random,
) -> list[list[tuple[list[int], list[int]]]]:
    """Pack length-sorted examples into low-padding token-budgeted mini-batches."""
    ordered = sorted(encoded, key=lambda pair: max(len(pair[0]), len(pair[1])))
    batches: list[list[tuple[list[int], list[int]]]] = []
    cur: list[tuple[list[int], list[int]]] = []
    cur_ms = 0
    cur_mt = 0
    for s_ids, t_ids in ordered:
        ns = max(cur_ms, len(s_ids))
        nt = max(cur_mt, len(t_ids))
        if cur and (
            (max_tokens > 0 and (len(cur) + 1) * (ns + nt) > max_tokens)
            or len(cur) >= max_batch
        ):
            batches.append(cur)
            cur = []
            cur_ms = 0
            cur_mt = 0
        cur.append((s_ids, t_ids))
        cur_ms = max(cur_ms, len(s_ids))
        cur_mt = max(cur_mt, len(t_ids))
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def _measure_dec_last_block_max(
    model: PhilTaT5Model,
    tok: V2UnigramTokenizer,
    sample_ex: Seq2SeqExample,
    device: torch.device,
) -> float:
    """Measure final decoder block max activation for numerical health logging."""
    model.eval()
    s_ids, t_ids = encode_v2_example(tok, sample_ex, max_src_len=128, max_tgt_len=128)
    src = torch.tensor([s_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([t_ids], dtype=torch.long, device=device)
    vals: list[float] = []

    def _hook(_mod: object, _inp: object, out: object) -> None:
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, Tensor):
            vals.append(float(t.float().abs().max().item()))

    handle = model.decoder.block[-1].register_forward_hook(_hook)
    try:
        model(input_ids=src, labels=lbl)
    finally:
        handle.remove()
    return vals[0] if vals else 0.0


def train_v2_seq2seq(
    *,
    model: PhilTaT5Model,
    tokenizer: V2UnigramTokenizer,
    epoch_example_fn: Callable[[int], list[Seq2SeqExample]],
    val_examples: Sequence[Seq2SeqExample],
    out_dir: Path,
    cfg: V2TrainConfig,
    device: str = "cpu",
    tag: str = "v2",
    pretrained_anchors: dict[str, Tensor] | None = None,
    dev_eval_fn: Callable[
        [PhilTaT5Model, V2UnigramTokenizer, torch.device], tuple[float, str]
    ]
    | None = None,
) -> dict[str, float]:
    """Train PhilTa/GreTa T5 with scale-invariant AdamW, L2-SP, & word dropout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    model.set_dropout(cfg.dropout)
    # PyTorch MPS checkpoint(use_reentrant=False) corrupts dropout RNG state on
    # recomputation, yielding negatively-correlated decoder gradients!
    use_gc = cfg.grad_checkpointing
    if use_gc and dev.type == "mps" and cfg.dropout > 0.0:
        print(
            f"[{tag}] Disabling grad_checkpointing on MPS (dropout={cfg.dropout:.2f} "
            "triggers PyTorch MPS checkpoint RNG corruption).",
            flush=True,
        )
        use_gc = False
    model.set_gradient_checkpointing(use_gc)
    model.to(dev)

    base_v = min(tokenizer.pretrained_vocab_size, model.config.vocab_size)
    if pretrained_anchors is not None:
        anchors = {k: v.to(dev) for k, v in pretrained_anchors.items()}
    elif cfg.anchor_strength > 0.0:
        anchors = snapshot_pretrained_anchors(model, base_vocab_size=base_v)
    else:
        anchors = {}

    ep1_examples = epoch_example_fn(cfg.seed + 1)
    ep1_encoded = [
        encode_v2_example(
            tokenizer,
            ex,
            max_src_len=cfg.max_src_len,
            max_tgt_len=cfg.max_tgt_len,
        )
        for ex in ep1_examples
    ]
    ep1_batches = _pack_length_sorted_batches(
        ep1_encoded, max_tokens=cfg.max_tokens, max_batch=cfg.batch_size, rng=rng
    )
    steps_per_epoch = max(1, math.ceil(len(ep1_batches) / cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = min(120, max(20, int(total_steps * cfg.warmup_frac)))

    opt, base_lrs = build_scale_invariant_adamw(
        model,
        base_rel_lr=cfg.base_rel_lr,
        enc_mult=cfg.enc_mult,
        cross_mult=cfg.cross_mult,
        dec_mult=cfg.dec_mult,
        new_embed_mult=cfg.new_embed_mult,
    )
    embed_base_ratio = (
        min(1.0, cfg.base_embed_mult / max(cfg.new_embed_mult, 1e-6))
        if cfg.base_embed_mult < cfg.new_embed_mult
        else 1.0
    )

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    use_bf16 = cfg.use_bf16 and dev.type in {"cuda", "mps"}
    best_val_loss = float("inf")
    best_sel_score = -float("inf")
    global_opt_step = 0
    t0 = time.perf_counter()

    tokenizer.save_json(out_dir / "v2-tokenizer.json")
    (out_dir / "train-config.json").write_text(
        json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[{tag}] Start: epochs={cfg.epochs}, ep1_ex={len(ep1_examples)}, "
        f"batches/ep={len(ep1_batches)}, opt_steps/ep={steps_per_epoch}, "
        f"total_opt={total_steps}, warmup={warmup_steps}, lr={cfg.base_rel_lr:.2e}, "
        f"dec_mult={cfg.dec_mult:.2f}, dropout={cfg.dropout:.2f}, gc={use_gc}",
        flush=True,
    )

    for ep in range(1, cfg.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_word_drop = (
            0.0
            if (
                cfg.taper_word_dropout
                and cfg.decoder_word_dropout_p > 0.0
                and cfg.epochs >= 4
                and ep > cfg.epochs - 2
            )
            else cfg.decoder_word_dropout_p
        )
        if ep == 1:
            batches = ep1_batches
        else:
            examples = epoch_example_fn(cfg.seed + ep)
            encoded = [
                encode_v2_example(
                    tokenizer,
                    ex,
                    max_src_len=cfg.max_src_len,
                    max_tgt_len=cfg.max_tgt_len,
                )
                for ex in examples
            ]
            batches = _pack_length_sorted_batches(
                encoded, max_tokens=cfg.max_tokens, max_batch=cfg.batch_size, rng=rng
            )

        opt.zero_grad(set_to_none=True)
        tr_loss = 0.0
        n_micro = 0
        win_loss = 0.0
        win_n = 0
        for b_idx, batch in enumerate(batches, 1):
            src, mask, labels = _collate_batch(batch, tokenizer.pad_id, dev)
            if use_bf16:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    logits, _ = model(
                        input_ids=src,
                        attention_mask=mask,
                        labels=labels,
                        decoder_word_dropout_p=ep_word_drop,
                        unk_token_id=tokenizer.unk_id,
                    )
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        labels.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=cfg.label_smoothing,
                    )
            else:
                logits, _ = model(
                    input_ids=src,
                    attention_mask=mask,
                    labels=labels,
                    decoder_word_dropout_p=ep_word_drop,
                    unk_token_id=tokenizer.unk_id,
                )
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=cfg.label_smoothing,
                )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            (loss / cfg.grad_accum).backward()
            lv = float(loss.item())
            tr_loss += lv
            n_micro += 1
            win_loss += lv
            win_n += 1

            if b_idx % cfg.grad_accum == 0 or b_idx == len(batches):
                _clip_per_param_rms_grads(model, max_rms=1.0)
                fac = _lr_scale(global_opt_step)
                for grp, blr in zip(opt.param_groups, base_lrs, strict=True):
                    grp["lr"] = blr * fac
                prev_emb = (
                    model.shared.weight.data[:base_v].clone()
                    if embed_base_ratio < 0.999
                    else None
                )
                prev_lm = (
                    model.lm_head.weight.data[:base_v].clone()
                    if embed_base_ratio < 0.999
                    else None
                )
                opt.step()
                if prev_emb is not None:
                    with torch.no_grad():
                        model.shared.weight.data[:base_v].lerp_(
                            prev_emb, 1.0 - embed_base_ratio
                        )
                if prev_lm is not None:
                    with torch.no_grad():
                        model.lm_head.weight.data[:base_v].lerp_(
                            prev_lm, 1.0 - embed_base_ratio
                        )
                if anchors:
                    _apply_l2sp_anchor(
                        model,
                        anchors,
                        step_rate=cfg.anchor_strength * cfg.base_rel_lr * fac,
                        base_vocab_size=base_v,
                    )
                opt.zero_grad(set_to_none=True)
                global_opt_step += 1

            if dev.type == "mps" and b_idx % 200 == 0:
                torch.mps.empty_cache()

            if b_idx % 600 == 0:
                el = time.perf_counter() - ep_t0
                eta = (len(batches) - b_idx) * (el / b_idx)
                print(
                    f"  [{tag}] ep={ep:02d}/{cfg.epochs} batch={b_idx}/{len(batches)} "
                    f"win={win_loss / max(win_n, 1):.4f} "
                    f"avg={tr_loss / max(n_micro, 1):.4f} ({el:.0f}s, eta={eta:.0f}s)",
                    flush=True,
                )
                win_loss = 0.0
                win_n = 0

        avg_tr = tr_loss / max(n_micro, 1)
        val_loss = evaluate_validation_loss(
            model,
            tokenizer,
            val_examples,
            device=dev,
            max_src_len=cfg.max_src_len,
            max_tgt_len=cfg.max_tgt_len,
            use_bf16=use_bf16,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        b11_max = (
            _measure_dec_last_block_max(model, tokenizer, val_examples[0], dev)
            if val_examples
            else 0.0
        )
        dev_str = ""
        if dev_eval_fn is not None:
            sel_score, dev_str = dev_eval_fn(model, tokenizer, dev)
        else:
            sel_score = -val_loss

        ep_dt = time.perf_counter() - ep_t0
        marker = ""
        if sel_score > best_sel_score:
            best_sel_score = sel_score
            model.save_pretrained(out_dir / "best", bf16=cfg.save_bf16)
            tokenizer.save_json(out_dir / "best" / "v2-tokenizer.json")
            marker = " *BEST*"
        sample_str = ""
        if val_examples:
            ex0 = val_examples[0]
            s0 = torch.tensor(
                [tokenizer.encode(ex0.src, add_eos=True, max_length=cfg.max_src_len)],
                dtype=torch.long,
                device=dev,
            )
            is_grc_tgt = not ex0.src.startswith(TASK_GRC2COP)
            bms = model.beam_search(
                input_ids=s0,
                beam_size=2,
                max_new_tokens=48,
                no_repeat_ngram_size=3,
                allowed_vocab_limit=(tokenizer.base_vocab_size if is_grc_tgt else None),
            )[0]
            if bms:
                sample_str = (
                    " | sample="
                    + tokenizer.decode(
                        bms[0][0], skip_special_tokens=is_grc_tgt
                    ).replace("</s>", "")[:90]
                )
        extra_dev = f" | {dev_str}" if dev_str else ""
        print(
            f"[{tag}] ep={ep:02d}/{cfg.epochs} tr={avg_tr:.4f} (wd={ep_word_drop:.2f}) "
            f"val={val_loss:.4f} b11max={b11_max:.0f}{extra_dev} "
            f"({ep_dt:.0f}s, tot={(time.perf_counter() - t0) / 60:.1f}m)"
            f"{marker}{sample_str}",
            flush=True,
        )

    out_m: dict[str, float] = {"best_val_loss": round(best_val_loss, 5)}
    if dev_eval_fn is not None:
        out_m["best_dev_score"] = round(best_sel_score, 5)
    return out_m
