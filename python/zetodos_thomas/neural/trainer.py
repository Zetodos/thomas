# SPDX-License-Identifier: Apache-2.0
"""MPS/CPU training loops for from-scratch Seq2Seq NMT, Back-Translation & LM."""

from __future__ import annotations

import copy
import gc
import math
import random
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import Tensor

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.constrained_beam import (
    CONTENT_COPTIC_POS,
    _strip_bare,
    build_coptic_content_candidate_sets,
    count_greek_negations,
    extract_coptic_negation_events,
)
from zetodos_thomas.neural.corpus import (
    _KNOWN_POS_SET,
    ParallelExample,
    _is_clean_greek_sentence,
    degreekify_coptic,
    flatten_primary_gloss_hints,
    normalize_greek_for_model,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import (
    KoineCausalLM,
    KoineCausalLMConfig,
    KoineSeq2SeqTransformer,
    Seq2SeqConfig,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python and PyTorch."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto', 'mps', or 'cpu' cleanly."""
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _clear_mps_cache(device: torch.device) -> None:
    """Release fragmented Apple Metal buffers during long training runs."""
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _quick_chrf(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Lightweight char 1-6 chrF (beta=2) for NT dev checkpoint selection."""
    tot_p = tot_r = 0.0
    n_orders = 6
    for order in range(1, n_orders + 1):
        matched = pred_n = gold_n = 0
        for ref, hyp in zip(refs, hyps, strict=True):
            r_s = ref.replace(" ", "")
            h_s = hyp.replace(" ", "")
            rc = Counter(
                r_s[i : i + order] for i in range(max(0, len(r_s) - order + 1))
            )
            hc = Counter(
                h_s[i : i + order] for i in range(max(0, len(h_s) - order + 1))
            )
            matched += sum((rc & hc).values())
            pred_n += sum(hc.values())
            gold_n += sum(rc.values())
        tot_p += matched / max(pred_n, 1)
        tot_r += matched / max(gold_n, 1)
    avg_p = tot_p / n_orders
    avg_r = tot_r / n_orders
    if avg_p + avg_r <= 0.0:
        return 0.0
    beta2 = 4.0
    return (1.0 + beta2) * avg_p * avg_r / (beta2 * avg_p + avg_r)


def _iter_dynamic_pair_batches(
    pairs: list[tuple[list[int], list[int]]],
    *,
    max_tokens: int,
    max_batch: int,
    pad_id: int,
    rng: random.Random,
    shuffle: bool = True,
) -> list[tuple[Tensor, Tensor]]:
    """Length-bucketed dynamic batching for fast, low-padding Transformer training."""
    indexed = list(pairs)
    if shuffle:
        # Sort with tiny random noise so batches stay tight in length yet varied
        indexed.sort(key=lambda item: len(item[0]) + len(item[1]) + rng.randint(0, 12))
    else:
        indexed.sort(key=lambda item: len(item[0]) + len(item[1]))

    batches_raw: list[list[tuple[list[int], list[int]]]] = []
    cur: list[tuple[list[int], list[int]]] = []
    cur_max_s = 0
    cur_max_t = 0
    for s_ids, t_ids in indexed:
        nxt_s = max(cur_max_s, len(s_ids))
        nxt_t = max(cur_max_t, len(t_ids))
        if cur and (
            (len(cur) + 1) * (nxt_s + nxt_t) > max_tokens or len(cur) >= max_batch
        ):
            batches_raw.append(cur)
            cur = []
            cur_max_s = 0
            cur_max_t = 0
        cur.append((s_ids, t_ids))
        cur_max_s = max(cur_max_s, len(s_ids))
        cur_max_t = max(cur_max_t, len(t_ids))
    if cur:
        batches_raw.append(cur)

    if shuffle:
        rng.shuffle(batches_raw)

    tensors: list[tuple[Tensor, Tensor]] = []
    for batch in batches_raw:
        bsz = len(batch)
        ms = max(len(s) for s, _ in batch)
        mt = max(len(t) for _, t in batch)
        src_t = torch.full((bsz, ms), pad_id, dtype=torch.long)
        tgt_t = torch.full((bsz, mt), pad_id, dtype=torch.long)
        for i, (s, t) in enumerate(batch):
            src_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tensors.append((src_t, tgt_t))
    return tensors


@torch.no_grad()
def _greedy_decode_batch(
    model: KoineSeq2SeqTransformer,
    src_batch: Tensor,
    *,
    max_new_tokens: int,
    repetition_penalty: float = 1.0,
) -> list[list[int]]:
    """Fast batched greedy decoding for dev validation & back-translation."""
    model.eval()
    device = src_batch.device
    bsz = src_batch.size(0)
    memory, src_pad_mask = model.encode(src_batch)
    ys = torch.full((bsz, 1), model.config.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        logits, _ = model.decode(ys, memory, src_pad_mask, return_cross_attn=False)
        step_logits = logits[:, -1, :]
        if repetition_penalty > 1.0 and ys.size(1) > 1:
            # Penalize recently emitted tokens (12-token window) to stop BT loops
            recent = ys[:, max(1, ys.size(1) - 12) :]
            step_logits = step_logits.clone()
            for row_i in range(bsz):
                if bool(finished[row_i]):
                    continue
                seen_ids = recent[row_i].unique()
                vals = step_logits[row_i, seen_ids]
                step_logits[row_i, seen_ids] = torch.where(
                    vals > 0.0,
                    vals / repetition_penalty,
                    vals * repetition_penalty,
                )
        next_tok = step_logits.argmax(dim=-1)
        next_tok = torch.where(
            finished,
            torch.full_like(next_tok, model.config.pad_id),
            next_tok,
        )
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished = finished | next_tok.eq(model.config.eos_id)
        if bool(finished.all()):
            break

    out: list[list[int]] = []
    for row in ys.cpu().tolist():
        seq: list[int] = []
        for tid in row[1:]:
            if tid == model.config.eos_id or tid == model.config.pad_id:
                break
            seq.append(int(tid))
        out.append(seq)
    return out


@torch.no_grad()
def _beam_decode_batch(
    model: KoineSeq2SeqTransformer,
    src_batch: Tensor,
    *,
    max_new_tokens: int,
    beam_size: int = 3,
    len_alpha: float = 0.8,
    repetition_penalty: float = 1.08,
) -> list[list[int]]:
    """Vectorized batched beam search for higher-fidelity back-translation."""
    if beam_size <= 1:
        return _greedy_decode_batch(
            model,
            src_batch,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
        )
    model.eval()
    device = src_batch.device
    bsz = src_batch.size(0)
    k = beam_size
    pad_id = model.config.pad_id
    bos_id = model.config.bos_id
    eos_id = model.config.eos_id

    memory, src_pad_mask = model.encode(src_batch)
    mem_k = memory.repeat_interleave(k, dim=0)
    mask_k = src_pad_mask.repeat_interleave(k, dim=0)

    ys = torch.full((bsz * k, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((bsz, k), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((bsz, k), dtype=torch.bool, device=device)
    lengths = torch.ones((bsz, k), dtype=torch.float32, device=device)
    vocab_size = model.config.vocab_size

    for _ in range(max_new_tokens):
        logits, _ = model.decode(ys, mem_k, mask_k, return_cross_attn=False)
        step_logits = logits[:, -1, :]
        if repetition_penalty > 1.0 and ys.size(1) > 1:
            recent = ys[:, max(1, ys.size(1) - 10) :]
            step_logits = step_logits.clone()
            flat_fin = finished.reshape(-1)
            for row_i in range(bsz * k):
                if bool(flat_fin[row_i]):
                    continue
                seen_ids = recent[row_i].unique()
                vals = step_logits[row_i, seen_ids]
                step_logits[row_i, seen_ids] = torch.where(
                    vals > 0.0,
                    vals / repetition_penalty,
                    vals * repetition_penalty,
                )
        log_p = F.log_softmax(step_logits, dim=-1).view(bsz, k, vocab_size)
        if bool(finished.any()):
            fin_lp = torch.full((vocab_size,), -1e9, device=device)
            fin_lp[pad_id] = 0.0
            log_p = torch.where(finished.unsqueeze(-1), fin_lp, log_p)

        cand_scores = scores.unsqueeze(-1) + log_p
        cand_flat = cand_scores.view(bsz, k * vocab_size)
        top_scores, top_idx = cand_flat.topk(k, dim=-1)
        beam_idx = top_idx // vocab_size
        tok_idx = top_idx % vocab_size

        batch_offsets = torch.arange(bsz, device=device).unsqueeze(1) * k
        gather_rows = (batch_offsets + beam_idx).reshape(-1)
        ys = torch.cat([ys[gather_rows], tok_idx.reshape(-1, 1)], dim=1)
        scores = top_scores
        prev_fin = finished.gather(1, beam_idx)
        prev_len = lengths.gather(1, beam_idx)
        lengths = prev_len + (~prev_fin).to(torch.float32)
        finished = prev_fin | tok_idx.eq(eos_id)
        if bool(finished.all()):
            break

    norm_scores = scores / (lengths.clamp(min=1.0) ** len_alpha)
    best_beam = norm_scores.argmax(dim=-1)
    ys_3d = ys.view(bsz, k, -1).cpu().tolist()
    best_idx_list = best_beam.cpu().tolist()
    out: list[list[int]] = []
    for b_i, k_i in enumerate(best_idx_list):
        seq: list[int] = []
        for tid in ys_3d[b_i][k_i][1:]:
            if tid == eos_id or tid == pad_id:
                break
            seq.append(int(tid))
        out.append(seq)
    return out


def _apply_span_noise(
    ids: list[int],
    *,
    mask_id: int,
    mask_prob: float,
    rng: random.Random,
) -> list[int]:
    """mBART-style contiguous span masking on interior token IDs."""
    if len(ids) <= 4:
        return list(ids)
    bos, body, eos = ids[0], ids[1:-1], ids[-1]
    out: list[int] = [bos]
    i = 0
    n = len(body)
    while i < n:
        if rng.random() < mask_prob:
            span_len = min(n - i, rng.choice((1, 1, 2, 2, 3)))
            out.append(mask_id)
            i += span_len
        else:
            out.append(body[i])
            i += 1
    out.append(eos)
    return out


@dataclass
class TrainHistory:
    best_epoch: int
    best_dev_loss: float
    best_dev_chrf: float


def pretrain_denoising(
    *,
    model: KoineSeq2SeqTransformer,
    tokenizer: BilingualTokenizer,
    mono_texts: Sequence[str],
    epochs: int = 8,
    lr: float = 6e-4,
    max_tokens: int = 3072,
    max_len: int = 256,
    seed: int = 17,
    device: torch.device,
    log_fn: Callable[[str], None] | None = None,
) -> KoineSeq2SeqTransformer:
    """mBART-style span-masking denoising pretraining on clean mono Greek+Coptic."""
    seed_everything(seed)
    rng = random.Random(seed)
    model.to(device)

    encoded_clean: list[list[int]] = []
    for txt in mono_texts:
        ids = tokenizer.encode(txt)
        if 4 <= len(ids) <= max_len:
            encoded_clean.append(ids)
    if not encoded_clean:
        return model

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05
    )
    est_steps_per_ep = max(1, len(encoded_clean) // 48)
    total_steps = max(1, epochs * est_steps_per_ep)
    warmup = max(20, int(0.1 * total_steps))
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        noisy_pairs = [
            (
                _apply_span_noise(
                    seq, mask_id=tokenizer.mask_id, mask_prob=0.18, rng=rng
                ),
                seq,
            )
            for seq in encoded_clean
        ]
        batches = _iter_dynamic_pair_batches(
            noisy_pairs,
            max_tokens=max_tokens,
            max_batch=64,
            pad_id=model.config.pad_id,
            rng=rng,
            shuffle=True,
        )
        tot_loss = 0.0
        tot_toks = 0
        for src_b, tgt_b in batches:
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            src_b = src_b.to(device)
            tgt_b = tgt_b.to(device)
            tgt_in = tgt_b[:, :-1]
            tgt_out = tgt_b[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(src_b, tgt_in, return_cross_attn=False)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=model.config.pad_id,
                label_smoothing=0.1,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ntok = int(tgt_out.ne(model.config.pad_id).sum().item())
            tot_loss += float(loss.item()) * ntok
            tot_toks += ntok
            del logits, loss
            if step % 150 == 0:
                _clear_mps_cache(device)

        _clear_mps_cache(device)
        if log_fn is not None:
            log_fn(
                f"  [denoise ep {ep}/{epochs}] loss={tot_loss / max(tot_toks, 1):.4f}"
            )
    model.to("cpu")
    del optimizer
    gc.collect()
    _clear_mps_cache(device)
    return model


@dataclass(frozen=True)
class SupervisedPair:
    """One serialized Coptic -> Greek pair with optional coverage/alignment spans."""

    src_text: str
    tgt_text: str
    content_spans: tuple[tuple[int, int, int], ...] = ()
    content_cand_sets: tuple[tuple[int, frozenset[str]], ...] = ()


def _encode_supervised_pair(
    pair: SupervisedPair,
    *,
    tokenizer: BilingualTokenizer,
    inflector: GreekInflector | None,
    max_len: int,
    surf_cache: dict[str, tuple[str, str]] | None = None,
) -> tuple[list[int], list[int], list[int], list[int]] | None:
    """Encode a supervised pair into (src_ids, tgt_ids, src_groups, align_tgts)."""
    tgt_ids = tokenizer.encode(pair.tgt_text)
    if not (2 <= len(tgt_ids) <= max_len):
        return None
    if not pair.content_spans:
        src_ids = tokenizer.encode(pair.src_text)
        if not (2 <= len(src_ids) <= max_len):
            return None
        return (src_ids, tgt_ids, [0] * len(src_ids), [0] * (len(tgt_ids) - 1))

    src_ids, tok_to_seq = tokenizer.encode_with_coptic_seq_map(
        pair.src_text, pair.content_spans
    )
    if not (2 <= len(src_ids) <= max_len):
        return None

    # Map distinct content Coptic seqs to 1..M (0 = non-content / pad / tag / <V1>)
    seq_to_grp: dict[int, int] = {}
    for seq, _, _ in pair.content_spans:
        if seq not in seq_to_grp:
            seq_to_grp[seq] = len(seq_to_grp) + 1
    src_groups = [seq_to_grp.get(sq, 0) if sq is not None else 0 for sq in tok_to_seq]

    # Build sparse monotonic lexical alignment targets on tgt_in positions (0..T-2)
    align_tgts = [0] * (len(tgt_ids) - 1)
    if pair.content_cand_sets and inflector is not None:
        n_src_c = max(len(pair.content_cand_sets), 1)
        word_groups = tokenizer.piece_word_groups(tgt_ids)
        n_tgt_w = max(len(word_groups), 1)
        cand_list = [
            (seq_to_grp[sq], (idx + 0.5) / n_src_c, cands)
            for idx, (sq, cands) in enumerate(pair.content_cand_sets)
            if sq in seq_to_grp
        ]
        used_grps: set[int] = set()
        for w_idx, (word_raw, piece_positions) in enumerate(word_groups):
            w_clean = word_raw.strip()
            if not w_clean:
                continue
            cached_a = surf_cache.get(w_clean) if surf_cache is not None else None
            if cached_a is None:
                lem, mf, _lp = inflector.analyze_surface(w_clean)[0]
                cached_a = (_strip_bare(lem), mf.pos)
                if surf_cache is not None:
                    surf_cache[w_clean] = cached_a
            b_lem, pos_tag = cached_a
            if pos_tag not in {"N-", "V-", "A-", "D-"}:
                continue
            b_surf = _strip_bare(w_clean)
            w_frac = (w_idx + 0.5) / n_tgt_w
            best_g = 0
            best_dist = 1e9
            for g_id, s_frac, cands in cand_list:
                if b_lem in cands or b_surf in cands:
                    dist = abs(s_frac - w_frac) + (0.35 if g_id in used_grps else 0.0)
                    if dist < best_dist:
                        best_dist = dist
                        best_g = g_id
            if best_g > 0:
                used_grps.add(best_g)
                for t_pos in piece_positions:
                    row_idx = t_pos - 1
                    if 0 <= row_idx < len(align_tgts):
                        align_tgts[row_idx] = best_g
    return (src_ids, tgt_ids, src_groups, align_tgts)


def _iter_dynamic_supervised_batches(
    items: list[tuple[list[int], list[int], list[int], list[int]]],
    *,
    max_tokens: int,
    max_batch: int,
    pad_id: int,
    rng: random.Random,
    shuffle: bool = True,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Dynamic length-bucketed batching with content-group & alignment tensors."""
    indexed = list(items)
    if shuffle:
        indexed.sort(key=lambda it: len(it[0]) + len(it[1]) + rng.randint(0, 12))
    else:
        indexed.sort(key=lambda it: len(it[0]) + len(it[1]))

    batches_raw: list[list[tuple[list[int], list[int], list[int], list[int]]]] = []
    cur: list[tuple[list[int], list[int], list[int], list[int]]] = []
    cur_ms = cur_mt = 0
    for it in indexed:
        ns = max(cur_ms, len(it[0]))
        nt = max(cur_mt, len(it[1]))
        if cur and ((len(cur) + 1) * (ns + nt) > max_tokens or len(cur) >= max_batch):
            batches_raw.append(cur)
            cur = []
            cur_ms = cur_mt = 0
        cur.append(it)
        cur_ms = max(cur_ms, len(it[0]))
        cur_mt = max(cur_mt, len(it[1]))
    if cur:
        batches_raw.append(cur)
    if shuffle:
        rng.shuffle(batches_raw)

    tensors: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    for batch in batches_raw:
        bsz = len(batch)
        ms = max(len(x[0]) for x in batch)
        mt = max(len(x[1]) for x in batch)
        max_g = max((max(x[2], default=0) for x in batch), default=0)
        src_t = torch.full((bsz, ms), pad_id, dtype=torch.long)
        tgt_t = torch.full((bsz, mt), pad_id, dtype=torch.long)
        grp_t = torch.zeros((bsz, ms), dtype=torch.long)
        aln_t = torch.zeros((bsz, max(mt - 1, 1)), dtype=torch.long)
        gmask_t = torch.zeros((bsz, max(max_g, 1)), dtype=torch.float32)
        for i, (s, t, sg, al) in enumerate(batch):
            src_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
            grp_t[i, : len(sg)] = torch.tensor(sg, dtype=torch.long)
            if al:
                aln_t[i, : len(al)] = torch.tensor(al, dtype=torch.long)
            n_g = max(sg, default=0)
            if n_g > 0:
                gmask_t[i, :n_g] = 1.0
        tensors.append((src_t, tgt_t, grp_t, aln_t, gmask_t))
    return tensors


def _compute_cov_and_align_loss(
    cross_attn: Tensor,
    tgt_out: Tensor,
    src_groups: Tensor,
    align_tgts: Tensor,
    group_valid_mask: Tensor,
    *,
    pad_id: int,
    cov_tau: float = 0.65,
) -> tuple[Tensor, Tensor]:
    """Compute morpheme-level attention coverage loss and guided alignment NLL."""
    bsz, t_len, _s_len = cross_attn.shape
    n_groups = group_valid_mask.size(1) + 1  # group 0 = non-content
    # Aggregate BPE source attention into per-content-morpheme attention [B, T, G]
    a_morph = torch.zeros(
        (bsz, t_len, n_groups), device=cross_attn.device, dtype=cross_attn.dtype
    )
    idx_exp = src_groups.unsqueeze(1).expand(bsz, t_len, src_groups.size(1))
    a_morph.scatter_add_(2, idx_exp, cross_attn)

    # 1. Under-translation coverage loss: combine sum mass + peak focused attention
    # so diffuse background attention can never mask a genuinely dropped morpheme!
    tgt_valid = tgt_out.ne(pad_id).to(cross_attn.dtype).unsqueeze(-1)
    a_valid = a_morph * tgt_valid
    morph_sum = a_valid.sum(dim=1)[:, 1:]  # [B, G-1]
    morph_peak = a_valid.max(dim=1).values[:, 1:]  # [B, G-1]
    under_sum = F.relu(cov_tau - morph_sum)
    under_peak = F.relu(0.35 - morph_peak)
    denom_g = group_valid_mask.sum().clamp(min=1.0)
    cov_loss = (
        ((under_sum * under_sum) + 3.0 * (under_peak * under_peak)) * group_valid_mask
    ).sum() / denom_g

    # 2. Guided alignment NLL over target content tokens with lexical anchor
    valid_aln = align_tgts.gt(0) & tgt_out.ne(pad_id)
    if bool(valid_aln.any()):
        log_a = torch.log(a_morph.clamp(min=1e-4))
        gathered = log_a.gather(2, align_tgts.unsqueeze(-1)).squeeze(-1)
        aln_loss = -(gathered * valid_aln.to(cross_attn.dtype)).sum() / valid_aln.to(
            cross_attn.dtype
        ).sum().clamp(min=1.0)
    else:
        aln_loss = cross_attn.new_zeros(())
    return cov_loss, aln_loss


def train_seq2seq_faithful(
    *,
    config: Seq2SeqConfig,
    tokenizer: BilingualTokenizer,
    train_pairs_fn: Callable[[random.Random], list[SupervisedPair]],
    dev_pairs: Sequence[tuple[str, str]],
    epochs: int,
    lr: float = 6e-4,
    min_lr_ratio: float = 0.05,
    max_tokens: int = 3072,
    max_len: int = 320,
    seed: int = 42,
    device: torch.device,
    init_model: KoineSeq2SeqTransformer | None = None,
    inflector: GreekInflector | None = None,
    coverage_loss_weight: float = 0.35,
    align_loss_weight: float = 0.25,
    dev_score_fn: Callable[[Sequence[str]], float] | None = None,
    patience: int = 8,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[KoineSeq2SeqTransformer, TrainHistory]:
    """Train ``KoineSeq2SeqTransformer`` with cross-attention coverage & alignment."""
    seed_everything(seed)
    rng = random.Random(seed)
    model = (
        copy.deepcopy(init_model)
        if init_model is not None
        else KoineSeq2SeqTransformer(config)
    )
    model.to(device)

    dev_encoded: list[tuple[list[int], list[int], str]] = []
    for s_txt, t_txt in dev_pairs:
        s_ids = tokenizer.encode(s_txt)[:max_len]
        t_ids = tokenizer.encode(t_txt)[:max_len]
        if len(s_ids) >= 2 and len(t_ids) >= 2:
            dev_encoded.append((s_ids, t_ids, t_txt))
    dev_batches = _iter_dynamic_pair_batches(
        [(s, t) for s, t, _ in dev_encoded],
        max_tokens=max_tokens,
        max_batch=32,
        pad_id=config.pad_id,
        rng=random.Random(0),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05
    )

    total_steps = max(1, epochs)
    warmup = 40
    step = 0

    best_state = copy.deepcopy(
        {k: v.detach().cpu() for k, v in model.state_dict().items()}
    )
    best_dev_loss = float("inf")
    best_dev_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    need_attn = (coverage_loss_weight > 0.0) or (align_loss_weight > 0.0)
    surf_cache: dict[str, tuple[str, str]] = {}

    for ep in range(1, epochs + 1):
        model.train()
        raw_pairs = train_pairs_fn(rng)
        encoded_train: list[tuple[list[int], list[int], list[int], list[int]]] = []
        for sp in raw_pairs:
            enc = _encode_supervised_pair(
                sp,
                tokenizer=tokenizer,
                inflector=inflector,
                max_len=max_len,
                surf_cache=surf_cache,
            )
            if enc is not None:
                encoded_train.append(enc)

        batches = _iter_dynamic_supervised_batches(
            encoded_train,
            max_tokens=max_tokens,
            max_batch=56,
            pad_id=config.pad_id,
            rng=rng,
            shuffle=True,
        )
        if ep == 1:
            total_steps = max(1, epochs * max(len(batches), 1))
            warmup = max(40, int(0.08 * total_steps))
        tot_loss = tot_cov = tot_aln = 0.0
        tot_toks = n_batches = 0
        for src_b, tgt_b, grp_b, aln_b, gmask_b in batches:
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
                cur_lr = lr * (
                    min_lr_ratio
                    + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
                )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            src_b = src_b.to(device)
            tgt_b = tgt_b.to(device)
            tgt_in = tgt_b[:, :-1]
            tgt_out = tgt_b[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            logits, cross_attn = model(src_b, tgt_in, return_cross_attn=need_attn)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=config.pad_id,
                label_smoothing=0.08,
            )
            loss = ce_loss
            if need_attn and cross_attn is not None:
                cov_l, aln_l = _compute_cov_and_align_loss(
                    cross_attn,
                    tgt_out,
                    grp_b.to(device),
                    aln_b.to(device),
                    gmask_b.to(device),
                    pad_id=config.pad_id,
                )
                loss = (
                    ce_loss + coverage_loss_weight * cov_l + align_loss_weight * aln_l
                )
                tot_cov += float(cov_l.item())
                tot_aln += float(aln_l.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ntok = int(tgt_out.ne(config.pad_id).sum().item())
            tot_loss += float(ce_loss.item()) * ntok
            tot_toks += ntok
            n_batches += 1
            del logits, cross_attn, ce_loss, loss
            if step % 150 == 0:
                _clear_mps_cache(device)

        _clear_mps_cache(device)
        model.eval()
        dev_loss_sum = 0.0
        dev_toks = 0
        with torch.no_grad():
            for src_b, tgt_b in dev_batches:
                src_b = src_b.to(device)
                tgt_b = tgt_b.to(device)
                logits, _ = model(src_b, tgt_b[:, :-1], return_cross_attn=False)
                loss_d = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_b[:, 1:].reshape(-1),
                    ignore_index=config.pad_id,
                    reduction="sum",
                )
                dev_loss_sum += float(loss_d.item())
                dev_toks += int(tgt_b[:, 1:].ne(config.pad_id).sum().item())
        dev_loss = dev_loss_sum / max(dev_toks, 1)

        refs: list[str] = []
        hyps: list[str] = []
        for start in range(0, len(dev_encoded), 32):
            chunk = dev_encoded[start : start + 32]
            ms = max(len(s) for s, _, _ in chunk)
            sb = torch.full((len(chunk), ms), config.pad_id, dtype=torch.long)
            for idx_c, (s, _, r_txt) in enumerate(chunk):
                sb[idx_c, : len(s)] = torch.tensor(s, dtype=torch.long)
                refs.append(r_txt)
            pred_seqs = _greedy_decode_batch(
                model, sb.to(device), max_new_tokens=min(160, max_len)
            )
            for p_ids in pred_seqs:
                hyps.append(
                    normalize_greek_for_model(
                        tokenizer.decode(p_ids),
                        unaccented=config.unaccented_target,
                    )
                )
        dev_chrf = _quick_chrf(refs, hyps)
        dev_score = dev_score_fn(hyps) if dev_score_fn is not None else dev_chrf

        if dev_score > best_dev_score + 1e-4:
            best_dev_loss = dev_loss
            best_dev_score = dev_score
            best_epoch = ep
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            stale_epochs = 0
        else:
            stale_epochs += 1

        if log_fn is not None:
            tr_l = tot_loss / max(tot_toks, 1)
            avg_c = tot_cov / max(n_batches, 1)
            avg_a = tot_aln / max(n_batches, 1)
            log_fn(
                f"  [ep {ep:02d}/{epochs}] ce={tr_l:.4f} cov={avg_c:.4f} "
                f"aln={avg_a:.4f} dev_loss={dev_loss:.4f} "
                f"dev_chrF={dev_chrf:.4f} dev_score={dev_score:.4f} "
                f"(best_ep={best_epoch}, best={best_dev_score:.4f})"
            )
        if stale_epochs >= patience:
            break
        _clear_mps_cache(device)

    model.to("cpu")
    model.load_state_dict(best_state, strict=True)
    model.lm_head.weight = model.embed.weight
    model.eval()
    del optimizer
    gc.collect()
    _clear_mps_cache(device)
    return model, TrainHistory(
        best_epoch=best_epoch,
        best_dev_loss=round(best_dev_loss, 4),
        best_dev_chrf=round(best_dev_score, 4),
    )


_TAG_WITH_ARG = frozenset({"<LEM>", "<LOAN>", "<GLOSS>", "<GLOSS_ALT>"})
_MORPH_FOCUS_POS = frozenset(
    {
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "VIMP",
        "ACOND",
        "ACOND_PPERS",
    }
)
_EXIST_NEG_LEMMAS = frozenset({"ⲙⲛ", "ⲙⲙⲛ", "ⲙⲛⲧⲉ", "ⲙⲛⲧⲁ", "ⲙⲙⲛⲧⲉ", "ⲙⲙⲛⲧⲁ"})
_CONJ_NEG_LEMMAS = frozenset({"ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏ"})


def _has_morph_focus(morphemes: Sequence[CopticMorpheme]) -> bool:
    """Return True if sequence contains negation, imperative, or conditional cues."""
    for m in morphemes:
        if m.pos in _MORPH_FOCUS_POS:
            return True
        if m.pos == "EXIST":
            norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
            lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
            if norm_s in _EXIST_NEG_LEMMAS or lem_s in _EXIST_NEG_LEMMAS:
                return True
        elif m.pos == "CONJ":
            norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
            lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
            if norm_s in _CONJ_NEG_LEMMAS or lem_s in _CONJ_NEG_LEMMAS:
                return True
    return False


def count_coptic_head_tokens(serialized_coptic: str) -> list[str]:
    """Return Coptic head morpheme tokens, excluding ``<...>`` tags & hint args.

    Prevents Greek arguments after ``<LEM>``, ``<LOAN>``, and ``<GLOSS>`` from
    inflating synthetic Coptic token counts in faithfulness BT filtering.
    """
    heads: list[str] = []
    skip_next = False
    for tok in serialized_coptic.split():
        if tok in _TAG_WITH_ARG:
            skip_next = True
            continue
        if skip_next:
            skip_next = False
            continue
        if tok.startswith("<"):
            continue
        heads.append(tok)
    return heads


def _has_bt_ngram_loop(tokens: Sequence[str], n: int = 3) -> bool:
    """Return True if a back-translated sequence exhibits a stuttering loop.

    Allows natural biblical parallelism (two clauses starting with the same
    short conjunction-subject prefix far apart) while catching:
    1) Any ``n``-gram repeated within a tight local window (``dist <= 6``),
    2) Any ``n``-gram occurring ``>= 3`` times in the same sentence, or
    3) Any longer ``(n + 2)``-gram (default 5-gram) repeated anywhere.
    """
    m = len(tokens)
    if m < n * 2:
        return False
    last_pos: dict[tuple[str, ...], int] = {}
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(m - n + 1):
        ng = tuple(tokens[i : i + n])
        prev_i = last_pos.get(ng)
        if prev_i is not None and i - prev_i <= 6:
            return True
        last_pos[ng] = i
        counts[ng] += 1
        if counts[ng] >= 3:
            return True
    long_n = n + 2
    if m >= long_n * 2:
        seen_long: set[tuple[str, ...]] = set()
        for i in range(m - long_n + 1):
            lng = tuple(tokens[i : i + long_n])
            if lng in seen_long:
                return True
            seen_long.add(lng)
    return False


def make_faithful_forward_pairs_epoch(
    *,
    nt_train: Sequence[ParallelExample],
    ot_train: Sequence[ParallelExample],
    clause_aug: Sequence[ParallelExample],
    multiverse_aug: Sequence[ParallelExample],
    lex_aug: Sequence[tuple[str, str]],
    bt_pairs: Sequence[tuple[str, str] | tuple[CopticUnit, str] | ParallelExample],
    ccl_lexicon: CclLexicon,
    lexical_model: LexicalTranslationModel | None = None,
    v1_drafts: Mapping[str, str] | None = None,
    draft_vocab_pool: Sequence[str] = (),
    draft_drop_p: float = 0.25,
    nt_repeat: int = 2,
    max_bt_per_epoch: int = 12000,
    rng: random.Random,
    greekify: bool = True,
    unaccented_hints: bool = False,
    native_gloss_hints: Mapping[str, str] | None = None,
    target_tag: str | None = None,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = False,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    gloss_drop_p: float = 0.0,
    punct_drop_p: float = 0.0,
    bt_domain_tag: str = "<DOM_BT>",
    neg_imp_oversample: float = 0.0,
    multitask_pairs: Sequence[tuple[str, str]] = (),
    known_coptic_lemmas: Collection[str] | None = None,
) -> list[SupervisedPair]:
    """Build one faithfulness-first training epoch (zero word dropping + spans)."""
    primary_gloss_hints = flatten_primary_gloss_hints(native_gloss_hints)

    def _pick_draft(unit_id: str) -> str | None:
        if not v1_drafts:
            return None
        raw = v1_drafts.get(unit_id)
        if not raw or rng.random() < draft_drop_p:
            return None
        # Zero word dropping (drop_p=0.0!) so model never learns to omit words
        return corrupt_v1_draft(
            raw,
            vocab_pool=draft_vocab_pool,
            rng=rng,
            drop_p=0.0,
            swap_p=0.06,
            sub_p=0.04,
        )

    def _serialize_ex(ex: ParallelExample) -> SupervisedPair:
        s_txt, spans = serialize_coptic_morphemes(
            ex.coptic_morphemes,
            ccl_lexicon=ccl_lexicon,
            domain_tag=ex.domain_tag,
            v1_draft=_pick_draft(ex.unit_id),
            loan_drop_p=0.0,
            gloss_drop_p=gloss_drop_p,
            punct_drop_p=punct_drop_p,
            morpheme_drop_p=0.0,
            rng=rng,
            greekify=greekify,
            unaccented_hints=unaccented_hints,
            native_gloss_hints=native_gloss_hints,
            target_tag=target_tag,
            canonicalize_preps=canonicalize_preps,
            explicit_morph_cues=explicit_morph_cues,
            explicit_morph_cues_v6=explicit_morph_cues_v6,
            decompose_compounds=decompose_compounds,
            multi_sense_gloss=multi_sense_gloss,
            v6_compound_rules=v6_compound_rules,
            cross_pos_homographs=cross_pos_homographs,
            script_collision_lemmas=script_collision_lemmas,
            known_coptic_lemmas=known_coptic_lemmas,
        )
        content_seq_set = {
            m.seq for m in ex.coptic_morphemes if m.pos in CONTENT_COPTIC_POS
        }
        c_spans = tuple(sp for sp in spans if sp[0] in content_seq_set)
        cand_sets_raw = build_coptic_content_candidate_sets(
            ex.coptic_morphemes,
            ccl_lexicon=ccl_lexicon,
            lexical_model=lexical_model,
            native_gloss_hints=primary_gloss_hints,
            top_k=8,
        )
        cand_sets = tuple((sq, frozenset(cs)) for sq, cs in cand_sets_raw)
        return SupervisedPair(
            src_text=s_txt,
            tgt_text=ex.greek_target,
            content_spans=c_spans,
            content_cand_sets=cand_sets,
        )

    def _serialize_bt_morphemes(
        morphemes: Sequence[CopticMorpheme], domain: str, g_txt: str
    ) -> SupervisedPair:
        s_bt, _ = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=ccl_lexicon,
            domain_tag=domain,
            loan_drop_p=0.0,
            gloss_drop_p=gloss_drop_p,
            punct_drop_p=punct_drop_p,
            morpheme_drop_p=0.0,
            rng=rng,
            greekify=greekify,
            unaccented_hints=unaccented_hints,
            native_gloss_hints=native_gloss_hints,
            target_tag=target_tag,
            canonicalize_preps=canonicalize_preps,
            explicit_morph_cues=explicit_morph_cues,
            explicit_morph_cues_v6=explicit_morph_cues_v6,
            decompose_compounds=decompose_compounds,
            multi_sense_gloss=multi_sense_gloss,
            v6_compound_rules=v6_compound_rules,
            cross_pos_homographs=cross_pos_homographs,
            script_collision_lemmas=script_collision_lemmas,
            known_coptic_lemmas=known_coptic_lemmas,
        )
        return SupervisedPair(src_text=s_bt, tgt_text=g_txt)

    pairs: list[SupervisedPair] = []
    for _ in range(nt_repeat):
        for ex in nt_train:
            pairs.append(_serialize_ex(ex))
    if neg_imp_oversample > 0.0:
        for ex in nt_train:
            if (
                _has_morph_focus(ex.coptic_morphemes)
                and rng.random() < neg_imp_oversample
            ):
                pairs.append(_serialize_ex(ex))
    for ex in ot_train:
        pairs.append(_serialize_ex(ex))
        if (
            neg_imp_oversample > 0.0
            and _has_morph_focus(ex.coptic_morphemes)
            and rng.random() < neg_imp_oversample
        ):
            pairs.append(_serialize_ex(ex))
    for ex in clause_aug:
        pairs.append(_serialize_ex(ex))
    for ex in multiverse_aug:
        pairs.append(_serialize_ex(ex))

    if bt_pairs:
        bt_pool = (
            rng.sample(list(bt_pairs), max_bt_per_epoch)
            if len(bt_pairs) > max_bt_per_epoch
            else list(bt_pairs)
        )
        for bt_item in bt_pool:
            if isinstance(bt_item, ParallelExample):
                pairs.append(
                    _serialize_bt_morphemes(
                        bt_item.coptic_morphemes,
                        bt_item.domain_tag,
                        bt_item.greek_target,
                    )
                )
            else:
                left, g_bt = bt_item
                if isinstance(left, CopticUnit):
                    pairs.append(
                        _serialize_bt_morphemes(left.morphemes, bt_domain_tag, g_bt)
                    )
                else:
                    pairs.append(SupervisedPair(src_text=left, tgt_text=g_bt))

    for s_mt, t_mt in multitask_pairs:
        pairs.append(SupervisedPair(src_text=s_mt, tgt_text=t_mt))

    if lex_aug:
        k_lex = min(len(lex_aug), 4000)
        for s_l, g_l in rng.sample(list(lex_aug), k_lex):
            pairs.append(SupervisedPair(src_text=s_l, tgt_text=g_l))
    return pairs


def train_seq2seq(
    *,
    config: Seq2SeqConfig,
    tokenizer: BilingualTokenizer,
    train_pairs_fn: Callable[[random.Random], list[tuple[str, str]]],
    dev_pairs: Sequence[tuple[str, str]],
    epochs: int,
    lr: float = 6e-4,
    min_lr_ratio: float = 0.05,
    max_tokens: int = 3072,
    max_len: int = 280,
    seed: int = 42,
    device: torch.device,
    init_model: KoineSeq2SeqTransformer | None = None,
    select_by_chrf: bool = True,
    patience: int = 8,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[KoineSeq2SeqTransformer, TrainHistory]:
    """Train or fine-tune ``KoineSeq2SeqTransformer`` selecting best on NT dev."""
    seed_everything(seed)
    rng = random.Random(seed)
    model = (
        copy.deepcopy(init_model)
        if init_model is not None
        else KoineSeq2SeqTransformer(config)
    )
    model.to(device)

    dev_encoded: list[tuple[list[int], list[int], str]] = []
    for s_txt, t_txt in dev_pairs:
        s_ids = tokenizer.encode(s_txt)[:max_len]
        t_ids = tokenizer.encode(t_txt)[:max_len]
        if len(s_ids) >= 2 and len(t_ids) >= 2:
            dev_encoded.append((s_ids, t_ids, t_txt))
    dev_batches = _iter_dynamic_pair_batches(
        [(s, t) for s, t, _ in dev_encoded],
        max_tokens=max_tokens,
        max_batch=32,
        pad_id=config.pad_id,
        rng=random.Random(0),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05
    )

    total_steps = max(1, epochs)
    warmup = 40
    step = 0

    best_state = copy.deepcopy(
        {k: v.detach().cpu() for k, v in model.state_dict().items()}
    )
    best_dev_loss = float("inf")
    best_dev_chrf = -1.0
    best_epoch = 0
    stale_epochs = 0

    for ep in range(1, epochs + 1):
        model.train()
        raw_pairs = train_pairs_fn(rng)
        encoded_train: list[tuple[list[int], list[int]]] = []
        for s_txt, t_txt in raw_pairs:
            s_ids = tokenizer.encode(s_txt)
            t_ids = tokenizer.encode(t_txt)
            if 2 <= len(s_ids) <= max_len and 2 <= len(t_ids) <= max_len:
                encoded_train.append((s_ids, t_ids))

        batches = _iter_dynamic_pair_batches(
            encoded_train,
            max_tokens=max_tokens,
            max_batch=64,
            pad_id=config.pad_id,
            rng=rng,
            shuffle=True,
        )
        if ep == 1:
            total_steps = max(1, epochs * max(len(batches), 1))
            warmup = max(40, int(0.08 * total_steps))
        tot_loss = 0.0
        tot_toks = 0
        for src_b, tgt_b in batches:
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
                cur_lr = lr * (
                    min_lr_ratio
                    + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
                )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            src_b = src_b.to(device)
            tgt_b = tgt_b.to(device)
            tgt_in = tgt_b[:, :-1]
            tgt_out = tgt_b[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(src_b, tgt_in, return_cross_attn=False)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=config.pad_id,
                label_smoothing=0.1,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ntok = int(tgt_out.ne(config.pad_id).sum().item())
            tot_loss += float(loss.item()) * ntok
            tot_toks += ntok
            del logits, loss
            if step % 150 == 0:
                _clear_mps_cache(device)

        _clear_mps_cache(device)
        # Evaluate strictly on NT dev split
        model.eval()
        dev_loss_sum = 0.0
        dev_toks = 0
        with torch.no_grad():
            for src_b, tgt_b in dev_batches:
                src_b = src_b.to(device)
                tgt_b = tgt_b.to(device)
                logits, _ = model(src_b, tgt_b[:, :-1], return_cross_attn=False)
                loss_d = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_b[:, 1:].reshape(-1),
                    ignore_index=config.pad_id,
                    reduction="sum",
                )
                dev_loss_sum += float(loss_d.item())
                dev_toks += int(tgt_b[:, 1:].ne(config.pad_id).sum().item())
        dev_loss = dev_loss_sum / max(dev_toks, 1)

        dev_chrf = 0.0
        if select_by_chrf and dev_encoded:
            refs: list[str] = []
            hyps: list[str] = []
            for start in range(0, len(dev_encoded), 32):
                chunk = dev_encoded[start : start + 32]
                ms = max(len(s) for s, _, _ in chunk)
                sb = torch.full((len(chunk), ms), config.pad_id, dtype=torch.long)
                for idx_c, (s, _, r_txt) in enumerate(chunk):
                    sb[idx_c, : len(s)] = torch.tensor(s, dtype=torch.long)
                    refs.append(r_txt)
                pred_seqs = _greedy_decode_batch(
                    model, sb.to(device), max_new_tokens=min(140, max_len)
                )
                for p_ids in pred_seqs:
                    hyps.append(
                        normalize_greek_for_model(
                            tokenizer.decode(p_ids),
                            unaccented=config.unaccented_target,
                        )
                    )
            dev_chrf = _quick_chrf(refs, hyps)

        improved = (
            (dev_chrf > best_dev_chrf + 1e-4)
            if select_by_chrf
            else (dev_loss < best_dev_loss - 1e-4)
        )
        if improved:
            best_dev_loss = dev_loss
            best_dev_chrf = dev_chrf
            best_epoch = ep
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            stale_epochs = 0
        else:
            stale_epochs += 1

        if log_fn is not None:
            tr_loss = tot_loss / max(tot_toks, 1)
            log_fn(
                f"  [ep {ep:02d}/{epochs}] train_loss={tr_loss:.4f} "
                f"dev_loss={dev_loss:.4f} dev_chrF={dev_chrf:.4f} "
                f"(best_ep={best_epoch}, best_chrF={best_dev_chrf:.4f})"
            )
        if stale_epochs >= patience:
            break
        _clear_mps_cache(device)

    model.to("cpu")
    model.load_state_dict(best_state, strict=True)
    model.lm_head.weight = model.embed.weight
    model.eval()
    del optimizer
    gc.collect()
    _clear_mps_cache(device)
    return model, TrainHistory(
        best_epoch=best_epoch,
        best_dev_loss=round(best_dev_loss, 4),
        best_dev_chrf=round(best_dev_chrf, 4),
    )


_BT_STRIP_PREFIXES: tuple[str, ...] = (
    "<DOM_NT>",
    "<DOM_OT>",
    "<DOM_BT>",
    "<DOM_PAT>",
    "<DOM_APOP>",
    "<DOM_LEX>",
    "<TGT_GRC>",
    "<TGT_ENG>",
)
_UNAMBIGUOUS_EXIST_NEG = frozenset({"ⲙⲙⲛ", "ⲙⲛⲧⲉ", "ⲙⲛⲧⲁ", "ⲙⲙⲛⲧⲉ", "ⲙⲙⲛⲧⲁ"})


def _hint_matches_greek(h_bare: str, g_bare_set: Collection[str]) -> bool:
    """Return True if a bare Greek hint matches or shares a root with ``g_bare_set``."""
    if not h_bare:
        return False
    if h_bare in g_bare_set:
        return True
    if len(h_bare) >= 4:
        for gb in g_bare_set:
            if len(gb) < 4:
                continue
            min_p = 4 if min(len(h_bare), len(gb)) <= 6 else 5
            if gb[:min_p] == h_bare[:min_p]:
                return True
            if len(h_bare) >= 5 and gb.endswith(h_bare):
                return True
            if len(gb) >= 5 and h_bare.endswith(gb):
                return True
    return False


def _infer_bt_coptic_pos(
    head_cop: str,
    lem_cop: str,
    prev_pos: str,
    *,
    coptic_analyzer: CopticAnalyzer | None,
    ccl_lexicon: CclLexicon | None,
    native_gloss_hints: Mapping[str, str] | None,
) -> str:
    """Infer Coptic POS for a pure-Coptic BT morpheme without consulting Greek."""
    if head_cop in _UNAMBIGUOUS_EXIST_NEG or lem_cop in _UNAMBIGUOUS_EXIST_NEG:
        return "EXIST"
    if head_cop in _CONJ_NEG_LEMMAS or lem_cop in _CONJ_NEG_LEMMAS:
        return "CONJ"
    if coptic_analyzer is not None:
        tables = coptic_analyzer._tables
        cands: list[tuple[float, str]] = []
        for surf_k in (head_cop, lem_cop) if lem_cop != head_cop else (head_cop,):
            for c_lem, c_pos, sc in tables.stem_lex.get(surf_k, ()):
                bi = tables.bigram_pos.get((prev_pos, c_pos), -3.5)
                bonus = 0.6 if c_lem == lem_cop else 0.0
                cands.append((sc + bi + bonus, c_pos))
            for _n, c_lem, c_pos, sc in tables.proclitic_lex.get(surf_k, ()):
                bi = tables.bigram_pos.get((prev_pos, c_pos), -3.5)
                bonus = 0.6 if c_lem == lem_cop else 0.0
                cands.append((sc + bi + bonus, c_pos))
            for _n, c_lem, c_pos, sc in tables.suffix_lex.get(surf_k, ()):
                bi = tables.bigram_pos.get((prev_pos, c_pos), -3.5)
                bonus = 0.6 if c_lem == lem_cop else 0.0
                cands.append((sc + bi + bonus, c_pos))
        if cands:
            cands.sort(key=lambda item: -item[0])
            return cands[0][1]
    if head_cop in {"ⲙⲛ"} or lem_cop in {"ⲙⲛ"}:
        return (
            "EXIST" if prev_pos in {"<s>", "PUNCT", "CONJ", "CREL", "CCIRC"} else "PREP"
        )
    if head_cop in {"ⲁⲛ", "ⲙⲡⲣ", "ⲙⲡⲉ", "ⲙⲡ"}:
        return "NEG"
    if ccl_lexicon is not None:
        hits = ccl_lexicon.resolve(norm=head_cop, lemma=lem_cop, pos="N")
        if hits:
            gp = hits[0].greek_pos
            if gp == "V-":
                return "V"
            if gp == "D-":
                return "ADV"
            return "N"
    if native_gloss_hints is not None:
        for cand_p, suffix in (
            ("V", "V"),
            ("N", "N"),
            ("VSTAT", "VS"),
            ("ADV", "ADV"),
            ("NUM", "NUM"),
        ):
            if f"{lem_cop}|{suffix}" in native_gloss_hints:
                return cand_p
    return "N" if len(lem_cop) >= 3 else "OTHER"


def reannotate_bt_to_morphemes(
    c_txt: str,
    g_txt: str,
    *,
    ccl_lexicon: CclLexicon,
    native_gloss_hints: Mapping[str, str] | None,
    inflector: GreekInflector,
    coptic_analyzer: CopticAnalyzer | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    domain_tag: str = "<DOM_BT>",
    target_tag: str | None = None,
    unaccented_hints: bool = False,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = True,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    ratio_bounds: tuple[float, float] = (0.40, 1.35),
    strict_greek_v6: bool = False,
    semantic_filter_fn: (
        Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]] | None
    ) = None,
) -> tuple[list[CopticMorpheme] | None, str | None, str]:
    """Deterministically parse, re-annotate, and semantically verify BT Coptic.

    Returns ``(morphemes_or_None, annotated_source_or_None, status_reason)``.
    When ``semantic_filter_fn`` is provided, it is invoked directly on the
    parsed ``morphemes`` list and ``g_txt`` after fast heuristic gates pass.
    """
    if not _is_clean_greek_sentence(g_txt, strict_v6=strict_greek_v6):
        return None, None, "dirty_greek"
    cleaned = c_txt.strip()
    changed = True
    while changed:
        changed = False
        for dom in _BT_STRIP_PREFIXES:
            if cleaned.startswith(dom):
                cleaned = cleaned[len(dom) :].strip()
                changed = True
    if not cleaned:
        return None, None, "empty"

    # Strip any stray <LOAN>/<GLOSS>/<GLOSS_ALT> tags and parse pure-Coptic morphemes
    raw_toks = cleaned.split()
    morphemes: list[CopticMorpheme] = []
    prev_pos = "<s>"
    i = 0
    n_toks = len(raw_toks)
    while i < n_toks:
        tok = raw_toks[i]
        if tok in {"<LOAN>", "<GLOSS>", "<GLOSS_ALT>", "<LEM>"}:
            i += 2
            continue
        if tok == "<PUNCT>":
            seq_idx = len(morphemes)
            morphemes.append(
                CopticMorpheme(
                    seq=seq_idx,
                    group_seq=seq_idx,
                    norm=".",
                    lemma=".",
                    pos="PUNCT",
                    lang="Coptic",
                )
            )
            prev_pos = "PUNCT"
            i += 1
            continue
        if tok.startswith("<"):
            i += 1
            continue
        head_raw = tok
        lem_raw: str | None = None
        pos_raw: str | None = None
        i += 1
        while i < n_toks:
            nxt = raw_toks[i]
            if nxt == "<LEM>" and i + 1 < n_toks:
                lem_raw = raw_toks[i + 1]
                i += 2
            elif nxt in {"<LOAN>", "<GLOSS>", "<GLOSS_ALT>"} and i + 1 < n_toks:
                i += 2
            elif nxt.startswith("<POS_") and nxt.endswith(">"):
                pos_raw = nxt[5:-1]
                i += 1
            elif nxt in {"<ART_PL>", "<CREL_OBJ>", "<PL>", "<CMPD>", "<STEM>"}:
                i += 1
            else:
                break
        head_cop = normalize_coptic(degreekify_coptic(head_raw)).replace("\u2cff", "")
        lem_cop = (
            normalize_coptic(degreekify_coptic(lem_raw)).replace("\u2cff", "")
            if lem_raw
            else head_cop
        )
        if not head_cop:
            continue
        if pos_raw is not None and pos_raw in _KNOWN_POS_SET:
            pos = pos_raw
        else:
            pos = _infer_bt_coptic_pos(
                head_cop,
                lem_cop or head_cop,
                prev_pos,
                coptic_analyzer=coptic_analyzer,
                ccl_lexicon=ccl_lexicon,
                native_gloss_hints=native_gloss_hints,
            )
        seq_idx = len(morphemes)
        morphemes.append(
            CopticMorpheme(
                seq=seq_idx,
                group_seq=seq_idx,
                norm=head_cop,
                lemma=lem_cop or head_cop,
                pos=pos,
                lang="Coptic",
            )
        )
        prev_pos = pos

    if len(morphemes) < 3:
        return None, None, "short"

    annotated, spans = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=ccl_lexicon,
        domain_tag=domain_tag,
        target_tag=target_tag,
        greekify=True,
        unaccented_hints=unaccented_hints,
        native_gloss_hints=native_gloss_hints,
        canonicalize_preps=canonicalize_preps,
        explicit_morph_cues=explicit_morph_cues,
        explicit_morph_cues_v6=explicit_morph_cues_v6,
        decompose_compounds=decompose_compounds,
        multi_sense_gloss=multi_sense_gloss,
        v6_compound_rules=v6_compound_rules,
        cross_pos_homographs=cross_pos_homographs,
        script_collision_lemmas=script_collision_lemmas,
        known_coptic_lemmas=known_coptic_lemmas,
    )
    g_toks = g_txt.split()
    vis_toks = count_coptic_head_tokens(annotated)
    if len(vis_toks) < 3:
        return None, None, "short"
    min_ratio, max_ratio = ratio_bounds
    ratio = len(g_toks) / max(len(vis_toks), 1)
    if ratio < min_ratio or ratio > max_ratio:
        return None, None, "ratio"
    if _has_bt_ngram_loop(vis_toks, n=3):
        return None, None, "loop"
    if "α <POS_NPROP>" in annotated:
        return None, None, "bad_nprop"

    # Strict polarity verification: reject polarity inversions or >1 negation drift
    g_negs = count_greek_negations(g_toks)
    c_negs = len(extract_coptic_negation_events(morphemes))
    if (g_negs > 0) != (c_negs > 0) or abs(g_negs - c_negs) > 1:
        return None, None, "polarity"

    # Analyze target Greek sentence once to corroborate every injected <LOAN>/<GLOSS>
    g_bare_set: set[str] = set()
    for gw in g_toks:
        g_bare_set.add(_strip_bare(gw))
        for lem, _mf, _lp in inflector.analyze_surface(gw)[:2]:
            if lem:
                g_bare_set.add(_strip_bare(lem))

    morph_by_seq = {m.seq: m for m in morphemes}
    for seq_id, start_c, end_c in spans:
        seg_toks = annotated[start_c:end_c].split()
        for t_idx, st in enumerate(seg_toks):
            if st == "<LOAN>" and t_idx + 1 < len(seg_toks):
                h_bare = _strip_bare(seg_toks[t_idx + 1])
                if not _hint_matches_greek(h_bare, g_bare_set):
                    return None, None, "fake_loan"
            elif st == "<GLOSS>" and t_idx + 1 < len(seg_toks):
                h_bare = _strip_bare(seg_toks[t_idx + 1])
                if _hint_matches_greek(h_bare, g_bare_set):
                    continue
                if (
                    t_idx + 3 < len(seg_toks)
                    and seg_toks[t_idx + 2] == "<GLOSS_ALT>"
                    and _hint_matches_greek(
                        _strip_bare(seg_toks[t_idx + 3]), g_bare_set
                    )
                ):
                    continue
                syn_ok = False
                if lexical_model is not None and seq_id in morph_by_seq:
                    m_obj = morph_by_seq[seq_id]
                    for lc in lexical_model.lookup(
                        coptic_lemma=m_obj.lemma,
                        coptic_pos=m_obj.pos,
                        coptic_norm=m_obj.norm,
                        lang=m_obj.lang,
                        ccl_lexicon=ccl_lexicon,
                    )[:4]:
                        if float(lc.prob_g_given_c) >= 0.12 and _hint_matches_greek(
                            _strip_bare(lc.greek_lemma), g_bare_set
                        ):
                            syn_ok = True
                            break
                if not syn_ok:
                    return None, None, "fake_gloss"

    if semantic_filter_fn is not None:
        ok_sem, sem_reason, _sem_score = semantic_filter_fn(morphemes, g_txt)
        if not ok_sem:
            return None, None, sem_reason or "semantic_reject"

    return morphemes, annotated, "ok"


@overload
def reannotate_and_verify_bt_coptic(
    c_txt: str,
    g_txt: str,
    *,
    ccl_lexicon: CclLexicon,
    native_gloss_hints: Mapping[str, str] | None,
    inflector: GreekInflector,
    coptic_analyzer: CopticAnalyzer | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    domain_tag: str = "<DOM_BT>",
    target_tag: str | None = None,
    unaccented_hints: bool = False,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = True,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    ratio_bounds: tuple[float, float] = (0.40, 1.35),
    strict_greek_v6: bool = False,
    semantic_filter_fn: (
        Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]] | None
    ) = None,
    return_morphemes: Literal[False] = False,
) -> tuple[str | None, str]: ...


@overload
def reannotate_and_verify_bt_coptic(
    c_txt: str,
    g_txt: str,
    *,
    ccl_lexicon: CclLexicon,
    native_gloss_hints: Mapping[str, str] | None,
    inflector: GreekInflector,
    coptic_analyzer: CopticAnalyzer | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    domain_tag: str = "<DOM_BT>",
    target_tag: str | None = None,
    unaccented_hints: bool = False,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = True,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    ratio_bounds: tuple[float, float] = (0.40, 1.35),
    strict_greek_v6: bool = False,
    semantic_filter_fn: (
        Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]] | None
    ) = None,
    return_morphemes: Literal[True],
) -> tuple[str | None, str, list[CopticMorpheme] | None]: ...


def reannotate_and_verify_bt_coptic(
    c_txt: str,
    g_txt: str,
    *,
    ccl_lexicon: CclLexicon,
    native_gloss_hints: Mapping[str, str] | None,
    inflector: GreekInflector,
    coptic_analyzer: CopticAnalyzer | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    domain_tag: str = "<DOM_BT>",
    target_tag: str | None = None,
    unaccented_hints: bool = False,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = True,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    ratio_bounds: tuple[float, float] = (0.40, 1.35),
    strict_greek_v6: bool = False,
    semantic_filter_fn: (
        Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]] | None
    ) = None,
    return_morphemes: bool = False,
) -> tuple[str | None, str] | tuple[str | None, str, list[CopticMorpheme] | None]:
    """Deterministically re-annotate pure-Coptic BT and verify faithfulness.

    Parses synthetic pure-Coptic tokens produced by the reverse model, strips
    any stray ``<LOAN>``/``<GLOSS>`` hints, re-injects test-time hints via
    ``serialize_coptic_morphemes``, enforces strict zero-hallucination gates,
    and optionally runs ``semantic_filter_fn(morphemes, g_txt)``.
    """
    morphemes, annotated, reason = reannotate_bt_to_morphemes(
        c_txt,
        g_txt,
        ccl_lexicon=ccl_lexicon,
        native_gloss_hints=native_gloss_hints,
        inflector=inflector,
        coptic_analyzer=coptic_analyzer,
        lexical_model=lexical_model,
        known_coptic_lemmas=known_coptic_lemmas,
        domain_tag=domain_tag,
        target_tag=target_tag,
        unaccented_hints=unaccented_hints,
        canonicalize_preps=canonicalize_preps,
        explicit_morph_cues=explicit_morph_cues,
        explicit_morph_cues_v6=explicit_morph_cues_v6,
        decompose_compounds=decompose_compounds,
        multi_sense_gloss=multi_sense_gloss,
        v6_compound_rules=v6_compound_rules,
        cross_pos_homographs=cross_pos_homographs,
        script_collision_lemmas=script_collision_lemmas,
        ratio_bounds=ratio_bounds,
        strict_greek_v6=strict_greek_v6,
        semantic_filter_fn=semantic_filter_fn,
    )
    if return_morphemes:
        return annotated, reason, morphemes
    return annotated, reason


@torch.no_grad()
def generate_backtranslations(
    *,
    reverse_model: KoineSeq2SeqTransformer,
    tokenizer: BilingualTokenizer,
    greek_texts: Sequence[str],
    batch_size: int = 64,
    max_len: int = 240,
    device: torch.device,
    domain_tag: str = "<DOM_BT>",
    target_tag: str | None = None,
    filter_faithful: bool = False,
    beam_size: int = 1,
    repetition_penalty: float = 1.0,
    ratio_bounds: tuple[float, float] = (0.42, 1.30),
    ccl_lexicon: CclLexicon | None = None,
    native_gloss_hints: Mapping[str, str] | None = None,
    inflector: GreekInflector | None = None,
    coptic_analyzer: CopticAnalyzer | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
    canonicalize_preps: bool = True,
    explicit_morph_cues: bool = True,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    strict_greek_v6: bool = False,
    blind_policy: BlindExclusionPolicy | None = None,
    semantic_filter_fn: (
        Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]] | None
    ) = None,
    morpheme_examples_out: list[ParallelExample] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> list[tuple[str, str]]:
    """Back-translate clean Koine sentences into synthetic Coptic inputs."""
    reverse_model.to(device)
    reverse_model.eval()

    encoded: list[tuple[list[int], str]] = []
    for g_txt in greek_texts:
        if blind_policy is not None and blind_policy.should_exclude_greek_text(g_txt):
            continue
        s_ids = tokenizer.encode(f"<REV_COPTIC> {g_txt}")
        if 4 <= len(s_ids) <= max_len:
            encoded.append((s_ids, g_txt))
    encoded.sort(key=lambda item: len(item[0]))

    prefix = f"{domain_tag} {target_tag}" if target_tag else domain_tag
    min_ratio, max_ratio = ratio_bounds
    use_reannotate = (
        filter_faithful and ccl_lexicon is not None and inflector is not None
    )
    stats: Counter[str] = Counter()

    bt_pairs: list[tuple[str, str]] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        ms = max(len(s) for s, _ in chunk)
        sb = torch.full((len(chunk), ms), reverse_model.config.pad_id, dtype=torch.long)
        for i, (s, _) in enumerate(chunk):
            sb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        if beam_size > 1:
            pred_seqs = _beam_decode_batch(
                reverse_model,
                sb.to(device),
                max_new_tokens=min(240, ms * 3),
                beam_size=beam_size,
                repetition_penalty=max(repetition_penalty, 1.05),
            )
        else:
            pred_seqs = _greedy_decode_batch(
                reverse_model,
                sb.to(device),
                max_new_tokens=min(240, ms * 3),
                repetition_penalty=repetition_penalty,
            )
        for p_ids, (_, g_txt) in zip(pred_seqs, chunk, strict=True):
            c_txt = tokenizer.decode(p_ids).strip()
            # Filter degenerate empty or runaway-loop synthetic outputs
            c_toks = c_txt.split()
            g_toks = g_txt.split()
            if len(c_toks) < 3 or len(c_toks) > max(180, len(g_toks) * 9):
                stats["len_bound"] += 1
                continue
            if len(set(c_toks)) < max(2, len(c_toks) // 5):
                stats["low_uniq"] += 1
                continue
            if use_reannotate:
                assert ccl_lexicon is not None and inflector is not None
                bt_morphs, reann, reason = reannotate_bt_to_morphemes(
                    c_txt,
                    g_txt,
                    ccl_lexicon=ccl_lexicon,
                    native_gloss_hints=native_gloss_hints,
                    inflector=inflector,
                    coptic_analyzer=coptic_analyzer,
                    lexical_model=lexical_model,
                    known_coptic_lemmas=known_coptic_lemmas,
                    domain_tag=domain_tag,
                    target_tag=target_tag,
                    unaccented_hints=reverse_model.config.unaccented_target,
                    canonicalize_preps=canonicalize_preps,
                    explicit_morph_cues=explicit_morph_cues,
                    explicit_morph_cues_v6=explicit_morph_cues_v6,
                    decompose_compounds=decompose_compounds,
                    multi_sense_gloss=multi_sense_gloss,
                    v6_compound_rules=v6_compound_rules,
                    cross_pos_homographs=cross_pos_homographs,
                    script_collision_lemmas=script_collision_lemmas,
                    ratio_bounds=ratio_bounds,
                    strict_greek_v6=strict_greek_v6,
                    semantic_filter_fn=semantic_filter_fn,
                )
                stats[reason] += 1
                if reann is not None:
                    bt_pairs.append((reann, g_txt))
                    if morpheme_examples_out is not None and bt_morphs is not None:
                        morpheme_examples_out.append(
                            ParallelExample(
                                unit_id=f"bt.{len(morpheme_examples_out)}",
                                domain_tag=domain_tag,
                                coptic_morphemes=tuple(bt_morphs),
                                greek_target=g_txt,
                            )
                        )
                continue
            changed = True
            while changed:
                changed = False
                for dom in _BT_STRIP_PREFIXES:
                    if c_txt.startswith(dom):
                        c_txt = c_txt[len(dom) :].strip()
                        changed = True
            if not c_txt:
                continue
            if filter_faithful:
                vis_toks = count_coptic_head_tokens(c_txt)
                if len(vis_toks) < 3:
                    continue
                ratio = len(g_toks) / max(len(vis_toks), 1)
                if ratio < min_ratio or ratio > max_ratio:
                    continue
                if _has_bt_ngram_loop(vis_toks, n=3):
                    continue
                if "α <POS_NPROP>" in c_txt:
                    continue
            bt_pairs.append((f"{prefix} {c_txt}", g_txt))
        if (start // batch_size) % 25 == 0:
            _clear_mps_cache(device)
    if log_fn is not None and use_reannotate:
        sem_rej = sum(cnt for k, cnt in stats.items() if k.startswith("semantic_"))
        log_fn(
            f"  [BT verify {domain_tag}] kept={stats['ok']}/{len(encoded)} "
            f"(polarity={stats['polarity']}, fake_loan={stats['fake_loan']}, "
            f"fake_gloss={stats['fake_gloss']}, ratio={stats['ratio']}, "
            f"loop={stats['loop']}, dirty={stats['dirty_greek']}, "
            f"semantic={sem_rej})"
        )
    reverse_model.to("cpu")
    _clear_mps_cache(device)
    return bt_pairs


def train_causal_koine_lm(
    *,
    config: KoineCausalLMConfig,
    tokenizer: BilingualTokenizer,
    train_greek_texts: Sequence[str],
    dev_greek_texts: Sequence[str],
    epochs: int = 12,
    lr: float = 6e-4,
    max_tokens: int = 4096,
    max_len: int = 256,
    seed: int = 101,
    device: torch.device,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[KoineCausalLM, float]:
    """Train standalone from-scratch Koine Greek causal Transformer LM."""
    seed_everything(seed)
    rng = random.Random(seed)
    lm = KoineCausalLM(config).to(device)

    train_seqs = [
        ids
        for t in train_greek_texts
        if 3 <= len(ids := tokenizer.encode(t)) <= max_len
    ]
    dev_seqs = [
        ids for t in dev_greek_texts if 3 <= len(ids := tokenizer.encode(t)) <= max_len
    ]

    optimizer = torch.optim.AdamW(
        lm.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05
    )
    total_steps = max(1, epochs)
    warmup = 30
    step = 0

    best_state = copy.deepcopy(
        {k: v.detach().cpu() for k, v in lm.state_dict().items()}
    )
    best_dev_loss = float("inf")

    for ep in range(1, epochs + 1):
        lm.train()
        order = list(train_seqs)
        order.sort(key=lambda s: len(s) + rng.randint(0, 10))
        batches: list[list[list[int]]] = []
        cur: list[list[int]] = []
        cur_m = 0
        for s in order:
            nm = max(cur_m, len(s))
            if cur and ((len(cur) + 1) * nm > max_tokens or len(cur) >= 64):
                batches.append(cur)
                cur = []
                cur_m = 0
            cur.append(s)
            cur_m = max(cur_m, len(s))
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        if ep == 1:
            total_steps = max(1, epochs * max(len(batches), 1))
            warmup = max(30, int(0.08 * total_steps))

        tot_loss = 0.0
        tot_toks = 0
        for b in batches:
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            ml = max(len(s) for s in b)
            x = torch.full((len(b), ml), config.pad_id, dtype=torch.long)
            for i, s in enumerate(b):
                x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = lm(x[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                ignore_index=config.pad_id,
                label_smoothing=0.05,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            optimizer.step()
            nt = int(x[:, 1:].ne(config.pad_id).sum().item())
            tot_loss += float(loss.item()) * nt
            tot_toks += nt
            del logits, loss
            if step % 150 == 0:
                _clear_mps_cache(device)

        _clear_mps_cache(device)
        lm.eval()
        dev_sum = 0.0
        dev_nt = 0
        with torch.no_grad():
            for start in range(0, len(dev_seqs), 32):
                b = dev_seqs[start : start + 32]
                ml = max(len(s) for s in b)
                x = torch.full((len(b), ml), config.pad_id, dtype=torch.long)
                for i, s in enumerate(b):
                    x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                x = x.to(device)
                logits = lm(x[:, :-1])
                loss_d = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    x[:, 1:].reshape(-1),
                    ignore_index=config.pad_id,
                    reduction="sum",
                )
                dev_sum += float(loss_d.item())
                dev_nt += int(x[:, 1:].ne(config.pad_id).sum().item())
        dev_loss = dev_sum / max(dev_nt, 1)
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in lm.state_dict().items()}
            )
        if log_fn is not None:
            tr_l = tot_loss / max(tot_toks, 1)
            log_fn(
                f"  [lm ep {ep:02d}/{epochs}] train_loss={tr_l:.4f} "
                f"dev_loss={dev_loss:.4f} (ppl={math.exp(min(dev_loss, 20.0)):.2f})"
            )

    lm.to("cpu")
    lm.load_state_dict(best_state, strict=True)
    lm.lm_head.weight = lm.embed.weight
    lm.eval()
    del optimizer
    gc.collect()
    _clear_mps_cache(device)
    return lm, best_dev_loss


def corrupt_v1_draft(
    draft: str,
    *,
    vocab_pool: Sequence[str],
    rng: random.Random,
    drop_p: float = 0.15,
    swap_p: float = 0.10,
    sub_p: float = 0.06,
) -> str:
    """Apply stochastic noise to model-v1 draft to prevent copy-overfitting."""
    words = draft.split()
    if len(words) <= 2:
        return draft
    out: list[str] = []
    n_pool = len(vocab_pool)
    for w in words:
        if rng.random() < drop_p:
            continue
        if n_pool > 0 and rng.random() < sub_p:
            out.append(vocab_pool[rng.randrange(n_pool)])
        else:
            out.append(w)
    if not out:
        return draft
    # Occasional adjacent word swaps so the neural decoder learns true Koine order
    i = 0
    while i + 1 < len(out):
        if rng.random() < swap_p:
            out[i], out[i + 1] = out[i + 1], out[i]
            i += 2
        else:
            i += 1
    return " ".join(out)


def make_forward_pairs_epoch(
    *,
    nt_train: Sequence[ParallelExample],
    ot_train: Sequence[ParallelExample],
    clause_aug: Sequence[ParallelExample],
    lex_aug: Sequence[tuple[str, str]],
    bt_pairs: Sequence[tuple[str, str]],
    ccl_lexicon: CclLexicon | None,
    v1_drafts: Mapping[str, str] | None = None,
    draft_vocab_pool: Sequence[str] = (),
    draft_drop_p: float = 0.25,
    nt_repeat: int = 2,
    loan_drop_p: float = 0.05,
    gloss_drop_p: float = 0.0,
    punct_drop_p: float = 0.0,
    morpheme_drop_p: float = 0.03,
    rng: random.Random,
    greekify: bool = False,
    unaccented_hints: bool = False,
    native_gloss_hints: Mapping[str, str] | None = None,
    target_tag: str | None = None,
    multitask_pairs: Sequence[tuple[str, str]] = (),
    canonicalize_preps: bool = False,
    explicit_morph_cues: bool = False,
    explicit_morph_cues_v6: bool = False,
    decompose_compounds: bool = False,
    multi_sense_gloss: bool = False,
    v6_compound_rules: bool = False,
    cross_pos_homographs: frozenset[str] | None = None,
    script_collision_lemmas: frozenset[str] | None = None,
    known_coptic_lemmas: Collection[str] | None = None,
) -> list[tuple[str, str]]:
    """Build one randomized-augmentation epoch of Coptic -> Koine training pairs."""

    def _pick_draft(unit_id: str) -> str | None:
        if not v1_drafts:
            return None
        raw = v1_drafts.get(unit_id)
        if not raw or rng.random() < draft_drop_p:
            return None
        return corrupt_v1_draft(raw, vocab_pool=draft_vocab_pool, rng=rng)

    pairs: list[tuple[str, str]] = []
    for _ in range(nt_repeat):
        for ex in nt_train:
            s_txt, _ = serialize_coptic_morphemes(
                ex.coptic_morphemes,
                ccl_lexicon=ccl_lexicon,
                domain_tag=ex.domain_tag,
                v1_draft=_pick_draft(ex.unit_id),
                loan_drop_p=loan_drop_p,
                gloss_drop_p=gloss_drop_p,
                punct_drop_p=punct_drop_p,
                morpheme_drop_p=morpheme_drop_p,
                rng=rng,
                greekify=greekify,
                unaccented_hints=unaccented_hints,
                native_gloss_hints=native_gloss_hints,
                target_tag=target_tag,
                canonicalize_preps=canonicalize_preps,
                explicit_morph_cues=explicit_morph_cues,
                explicit_morph_cues_v6=explicit_morph_cues_v6,
                decompose_compounds=decompose_compounds,
                multi_sense_gloss=multi_sense_gloss,
                v6_compound_rules=v6_compound_rules,
                cross_pos_homographs=cross_pos_homographs,
                script_collision_lemmas=script_collision_lemmas,
                known_coptic_lemmas=known_coptic_lemmas,
            )
            pairs.append((s_txt, ex.greek_target))
    for ex in ot_train:
        s_txt, _ = serialize_coptic_morphemes(
            ex.coptic_morphemes,
            ccl_lexicon=ccl_lexicon,
            domain_tag=ex.domain_tag,
            v1_draft=_pick_draft(ex.unit_id),
            loan_drop_p=loan_drop_p,
            gloss_drop_p=gloss_drop_p,
            punct_drop_p=punct_drop_p,
            morpheme_drop_p=morpheme_drop_p,
            rng=rng,
            greekify=greekify,
            unaccented_hints=unaccented_hints,
            native_gloss_hints=native_gloss_hints,
            target_tag=target_tag,
            canonicalize_preps=canonicalize_preps,
            explicit_morph_cues=explicit_morph_cues,
            explicit_morph_cues_v6=explicit_morph_cues_v6,
            decompose_compounds=decompose_compounds,
            multi_sense_gloss=multi_sense_gloss,
            v6_compound_rules=v6_compound_rules,
            cross_pos_homographs=cross_pos_homographs,
            script_collision_lemmas=script_collision_lemmas,
            known_coptic_lemmas=known_coptic_lemmas,
        )
        pairs.append((s_txt, ex.greek_target))
    for ex in clause_aug:
        s_txt, _ = serialize_coptic_morphemes(
            ex.coptic_morphemes,
            ccl_lexicon=ccl_lexicon,
            domain_tag=ex.domain_tag,
            v1_draft=_pick_draft(ex.unit_id),
            loan_drop_p=loan_drop_p,
            gloss_drop_p=gloss_drop_p,
            punct_drop_p=punct_drop_p,
            morpheme_drop_p=0.0,
            rng=rng,
            greekify=greekify,
            unaccented_hints=unaccented_hints,
            native_gloss_hints=native_gloss_hints,
            target_tag=target_tag,
            canonicalize_preps=canonicalize_preps,
            explicit_morph_cues=explicit_morph_cues,
            explicit_morph_cues_v6=explicit_morph_cues_v6,
            decompose_compounds=decompose_compounds,
            multi_sense_gloss=multi_sense_gloss,
            v6_compound_rules=v6_compound_rules,
            cross_pos_homographs=cross_pos_homographs,
            script_collision_lemmas=script_collision_lemmas,
            known_coptic_lemmas=known_coptic_lemmas,
        )
        pairs.append((s_txt, ex.greek_target))
    pairs.extend(bt_pairs)
    if multitask_pairs:
        pairs.extend(multitask_pairs)
    # Sample CCL + native gloss-bridge lexical pairs per epoch to reinforce rare lemmas
    if lex_aug:
        k_lex = min(len(lex_aug), 3000)
        pairs.extend(rng.sample(list(lex_aug), k_lex))
    return pairs
