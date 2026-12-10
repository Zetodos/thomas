# SPDX-License-Identifier: Apache-2.0
"""Train & benchmark PhilTa-Coptic (298M Apache-2.0 T5-base) on Apple Silicon MPS.

Stage 1: Trilingual (Coptic<->English<->Koine Greek) + RAG-augmented SFT with
         semantic Coptic embedding initialization and RMS-scaled AdamW.
Stage 2: Optional 298M Reverse Back-Translation (Swete + AF + First1K Epictetus/Philo,
         filtered by sealed BidirectionalSemanticVerifier) + Sequence-Level CPO
         preference optimization to collapse the oracle gap into the weights.

Runnable via::

    uv run python -m zetodos_thomas.neural.t5_koine.train --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.paths import require_repo_root
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.t5_koine.corpus_builder import (
    BitextRecord,
    CopticLemmaRetriever,
    TrilingualPhilTaDataset,
    build_semantic_coptic_inits,
    build_trilingual_philta_dataset,
    format_coptic_for_philta,
    format_rag_source,
    make_task_pair,
)
from zetodos_thomas.neural.t5_koine.decoder import (
    PhilTaDecoderAdapter,
    _lcs_len,
    _strip_bare,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import (
    TASK_COP_TO_ENG,
    TASK_COP_TO_GRC,
    TASK_ENG_TO_GRC,
    TASK_GRC_TO_COP,
    PhilTaTokenizer,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit


def _score_nt_dev_sealed(
    decoder: PhilTaDecoderAdapter,
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
) -> tuple[float, float, float]:
    """Sealed NT Dev (51) ordered content-lemma & surface F1 for checkpointing."""
    lm_m = lm_p = lm_g = 0
    sf_m = sf_p = sf_g = 0
    content_pos = {"N-", "V-", "A-", "D-"}
    for c_u, g_u in pairs:
        gen = decoder.decode_unit(c_u)
        p_lem = [_strip_bare(t.lemma) for t in gen.tokens if t.morph.pos in content_pos]
        g_lem = [_strip_bare(t.lemma) for t in g_u.tokens if t.morph.pos in content_pos]
        p_srf = [_strip_bare(t.surface) for t in gen.tokens if t.morph.pos != "X-"]
        g_srf = [
            _strip_bare(t.normalized or t.surface)
            for t in g_u.tokens
            if t.morph.pos != "X-"
        ]
        lm_m += _lcs_len(p_lem, g_lem)
        lm_p += len(p_lem)
        lm_g += len(g_lem)
        sf_m += _lcs_len(p_srf, g_srf)
        sf_p += len(p_srf)
        sf_g += len(g_srf)
    lf1 = 2.0 * lm_m / max(lm_p + lm_g, 1)
    sf1 = 2.0 * sf_m / max(sf_p + sf_g, 1)
    return 0.60 * lf1 + 0.40 * sf1, lf1, sf1


def resolve_device(requested: str = "auto") -> torch.device:
    req = requested.strip().lower()
    if req in {"auto", "mps"} and torch.backends.mps.is_available():
        return torch.device("mps")
    if req in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_rms_scaled_adamw(
    model: PhilTaT5Model,
    *,
    base_rel_lr: float = 1.2e-3,
    embed_rel_mult: float = 1.5,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Per-tensor RMS-scaled AdamW for Flax/Adafactor-pretrained T5 v1.1 weights.

    ``bowphs/PhilTa`` has heterogeneous layer norms (``rms(shared) ≈ 121``,
    ``rms(decoder.o) ≈ 20..51``, ``rms(encoder.q) ≈ 0.08``). Scaling each
    tensor's LR proportionally to its initial RMS preserves exact Adafactor
    relative update magnitudes across every layer without starving embeddings
    or blowing up LayerNorms.
    """
    groups: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        rms = float(param.detach().float().pow(2).mean().sqrt().item())
        scale = max(rms, 1e-2)
        is_embed = ("shared" in name) or ("lm_head" in name)
        is_norm_or_bias = (
            (param.ndim < 2)
            or ("layer_norm" in name)
            or ("relative_attention_bias" in name)
        )
        lr = base_rel_lr * scale * (embed_rel_mult if is_embed else 1.0)
        lr = min(max(lr, 1e-5), 0.15)
        wd = 0.0 if (is_norm_or_bias or is_embed) else weight_decay
        groups.append({"params": [param], "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)


def _clip_per_param_rms_grads(model: PhilTaT5Model, max_rms: float = 1.0) -> None:
    """Scale-invariant per-parameter RMS gradient clipping (Adafactor-style)."""
    for param in model.parameters():
        if param.grad is None:
            continue
        g_rms = float(param.grad.detach().float().pow(2).mean().sqrt().item())
        if g_rms > max_rms:
            param.grad.mul_(max_rms / g_rms)


def _cosine_lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def _build_rag_cache(
    records: Sequence[BitextRecord],
    retriever: CopticLemmaRetriever,
    *,
    top_k: int = 2,
) -> dict[str, list[BitextRecord]]:
    cache: dict[str, list[BitextRecord]] = {}
    for rec in records:
        cache[rec.unit_id] = retriever.retrieve(
            rec.morphemes, top_k=top_k, exclude_unit_id=rec.unit_id
        )
    return cache


def _make_epoch_pairs(
    *,
    ds: TrilingualPhilTaDataset,
    rag_cache: dict[str, list[BitextRecord]],
    ccl_lexicon: CclLexicon,
    rng: random.Random,
    phase: str,
    bt_pairs: Sequence[tuple[str, str]] = (),
    bt_rev_pairs: Sequence[tuple[str, str]] = (),
    use_gram_sentinels: bool = False,
    skip_english: bool = False,
) -> list[tuple[str, str]]:
    """Build one randomized trilingual + distractor-hardened RAG epoch."""
    pairs: list[tuple[str, str]] = []
    distractor_pool: list[BitextRecord] = [*ds.nt_train, *ds.ot_train]

    def _add_cop_grc(
        rec: BitextRecord,
        *,
        rag_prob: float,
        punct_drop_p: float = 0.35,
        loan_drop_p: float = 0.30,
    ) -> None:
        drop_p = rng.random() < punct_drop_p
        c_txt = format_coptic_for_philta(
            rec.morphemes,
            ccl_lexicon=ccl_lexicon,
            drop_punct=drop_p,
            loan_drop_rng=rng,
            loan_drop_p=loan_drop_p,
            use_gram_sentinels=use_gram_sentinels,
        )
        if not c_txt:
            return
        demos: list[BitextRecord] = []
        if rng.random() < rag_prob:
            base_demos = list(rag_cache.get(rec.unit_id, ()))
            # On 50% of RAG prompts, inject a random distractor demo & shuffle so
            # the model learns NEVER to blindly copy unaligned Bible verse endings!
            if base_demos and distractor_pool and rng.random() < 0.50:
                dist = rng.choice(distractor_pool)
                if dist.unit_id != rec.unit_id:
                    demos = [base_demos[0], dist]
                    rng.shuffle(demos)
                else:
                    demos = base_demos
            else:
                demos = base_demos
        src = format_rag_source(c_txt, demos)
        pairs.append((src, rec.greek_natural))

    if phase == "joint":
        # 1. Clean NT train (3x): 60% standalone + 40% distractor-hardened RAG
        for _ in range(3):
            for rec in ds.nt_train:
                _add_cop_grc(rec, rag_prob=0.40)
        # 2. Clean v6 OT train (1x)
        for rec in ds.ot_train:
            _add_cop_grc(rec, rag_prob=0.38)
        # 3. Clean clause sub-pairs (2x, distractor-hardened RAG!) & 2-verse windows
        for _ in range(2):
            for rec in ds.clause_aug:
                _add_cop_grc(rec, rag_prob=0.45)
        win_sample = (
            rng.sample(ds.window_aug, min(len(ds.window_aug), 3000))
            if ds.window_aug
            else []
        )
        for rec in win_sample:
            _add_cop_grc(rec, rag_prob=0.0)
        # 4. CCL loanword & high-precision empirical native lexicon anchors
        for c_lem, g_lem in ds.ccl_lex_cop_grc:
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_lem, g_lem))
        for c_lem, g_lem in ds.native_lex_cop_grc:
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_lem, g_lem))
            pairs.append(make_task_pair(TASK_GRC_TO_COP, g_lem, c_lem))
        # 5. Verifier-filtered 298M Round-2 BT pairs (Swete + AF + Epictetus/Philo)
        if bt_pairs:
            bt_sample = rng.sample(list(bt_pairs), min(len(bt_pairs), 9000))
            for src_s, grc_s in bt_sample:
                pairs.append((src_s, grc_s))
        # 6. Bidirectional Reverse grc -> cop (all NT + sampled OT, plain Coptic tgt)
        for rec in ds.nt_train:
            c_plain = format_coptic_for_philta(rec.morphemes, ccl_lexicon=None)
            pairs.append(make_task_pair(TASK_GRC_TO_COP, rec.greek_natural, c_plain))
        for rec in rng.sample(ds.ot_train, min(len(ds.ot_train), 4000)):
            c_plain = format_coptic_for_philta(rec.morphemes, ccl_lexicon=None)
            pairs.append(make_task_pair(TASK_GRC_TO_COP, rec.greek_natural, c_plain))
        if bt_rev_pairs:
            for g_s, c_s in rng.sample(
                list(bt_rev_pairs), min(len(bt_rev_pairs), 3500)
            ):
                pairs.append(make_task_pair(TASK_GRC_TO_COP, g_s, c_s))
        if not skip_english:
            # 7. Trilingual non-biblical cop -> eng (Pistis Sophia / Shenoute!)
            if ds.lit_cop_eng_pairs:
                for c_s, en_s in rng.sample(
                    ds.lit_cop_eng_pairs, min(len(ds.lit_cop_eng_pairs), 8000)
                ):
                    pairs.append(make_task_pair(TASK_COP_TO_ENG, c_s, en_s))
            for c_s, en_s in rng.sample(
                ds.cop_eng_pairs, min(len(ds.cop_eng_pairs), 4000)
            ):
                pairs.append(make_task_pair(TASK_COP_TO_ENG, c_s, en_s))
            # 8. Trilingual eng -> grc (7,000 / epoch)
            for en_s, g_s in rng.sample(
                ds.eng_grc_pairs, min(len(ds.eng_grc_pairs), 7000)
            ):
                pairs.append(make_task_pair(TASK_ENG_TO_GRC, en_s, g_s))
    else:
        # Phase 1B: High-precision NT + clean OT + clauses + windows + BT retention
        for _ in range(3):
            for rec in ds.nt_train:
                _add_cop_grc(rec, rag_prob=0.42, punct_drop_p=0.30, loan_drop_p=0.25)
        for rec in rng.sample(ds.ot_train, min(len(ds.ot_train), 6000)):
            _add_cop_grc(rec, rag_prob=0.35, punct_drop_p=0.30, loan_drop_p=0.25)
        for rec in rng.sample(ds.clause_aug, min(len(ds.clause_aug), 4000)):
            _add_cop_grc(rec, rag_prob=0.20, punct_drop_p=0.30, loan_drop_p=0.25)
        for rec in rng.sample(ds.window_aug, min(len(ds.window_aug), 2000)):
            _add_cop_grc(rec, rag_prob=0.0, punct_drop_p=0.30, loan_drop_p=0.25)
        for c_lem, g_lem in ds.ccl_lex_cop_grc:
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_lem, g_lem))
        for c_lem, g_lem in ds.native_lex_cop_grc:
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_lem, g_lem))
            pairs.append(make_task_pair(TASK_GRC_TO_COP, g_lem, c_lem))
        if bt_pairs:
            for src_s, grc_s in rng.sample(list(bt_pairs), min(len(bt_pairs), 4500)):
                pairs.append((src_s, grc_s))
        for rec in rng.sample(ds.nt_train, min(len(ds.nt_train), 3500)):
            c_plain = format_coptic_for_philta(rec.morphemes, ccl_lexicon=None)
            pairs.append(make_task_pair(TASK_GRC_TO_COP, rec.greek_natural, c_plain))
        if bt_rev_pairs:
            for g_s, c_s in rng.sample(
                list(bt_rev_pairs), min(len(bt_rev_pairs), 1500)
            ):
                pairs.append(make_task_pair(TASK_GRC_TO_COP, g_s, c_s))
        if not skip_english:
            for c_s, en_s in rng.sample(
                ds.cop_eng_pairs, min(len(ds.cop_eng_pairs), 2000)
            ):
                pairs.append(make_task_pair(TASK_COP_TO_ENG, c_s, en_s))

    rng.shuffle(pairs)
    return pairs


def _pack_length_sorted_batches(
    encoded: list[tuple[list[int], list[int]]],
    *,
    max_tokens: int,
    max_batch: int,
    rng: random.Random,
) -> list[list[tuple[list[int], list[int]]]]:
    """Bucket by length to minimize padding waste, then shuffle batch order."""
    encoded.sort(key=lambda pair: max(len(pair[0]), len(pair[1])))
    batches: list[list[tuple[list[int], list[int]]]] = []
    cur: list[tuple[list[int], list[int]]] = []
    cur_ms = 0
    cur_mt = 0
    for s_ids, t_ids in encoded:
        ns = max(cur_ms, len(s_ids))
        nt = max(cur_mt, len(t_ids))
        if cur and ((len(cur) + 1) * (ns + nt) > max_tokens or len(cur) >= max_batch):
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


def _run_sft_phase(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    ds: TrilingualPhilTaDataset,
    rag_cache: dict[str, list[BitextRecord]],
    retriever: CopticLemmaRetriever,
    ccl_lexicon: CclLexicon,
    analyzer_inflector: GreekInflector,
    device: torch.device,
    phase: str,
    epochs: int,
    base_rel_lr: float,
    max_src_len: int,
    max_tgt_len: int,
    max_tokens: int,
    max_batch: int,
    grad_accum: int,
    label_smoothing: float,
    out_dir: Path,
    seed: int = 42,
    bt_pairs: Sequence[tuple[str, str]] = (),
    bt_rev_pairs: Sequence[tuple[str, str]] = (),
    best_dev_score: float = -1.0,
    use_gram_sentinels: bool = False,
    skip_english: bool = False,
) -> float:
    """Train one SFT phase on MPS/CUDA/CPU, checkpointing best NT Dev model."""
    rng = random.Random(seed)
    optimizer = build_rms_scaled_adamw(model, base_rel_lr=base_rel_lr)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    # Estimate total optimizer steps for cosine schedule
    probe_pairs = _make_epoch_pairs(
        ds=ds,
        rag_cache=rag_cache,
        ccl_lexicon=ccl_lexicon,
        rng=random.Random(seed),
        phase=phase,
        bt_pairs=bt_pairs,
        bt_rev_pairs=bt_rev_pairs,
        use_gram_sentinels=use_gram_sentinels,
        skip_english=skip_english,
    )
    est_batches_per_ep = max(1, len(probe_pairs) // max(max_batch // 2, 8))
    total_opt_steps = max(1, (est_batches_per_ep * epochs) // max(grad_accum, 1))
    warmup_steps = min(100, max(20, int(0.03 * total_opt_steps)))

    pad_id = tokenizer.pad_id
    eos_id = tokenizer.eos_id
    use_amp = device.type in {"mps", "cuda"}
    amp_dtype = torch.bfloat16

    global_opt_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        raw_pairs = _make_epoch_pairs(
            ds=ds,
            rag_cache=rag_cache,
            ccl_lexicon=ccl_lexicon,
            rng=rng,
            phase=phase,
            bt_pairs=bt_pairs,
            bt_rev_pairs=bt_rev_pairs,
            use_gram_sentinels=use_gram_sentinels,
            skip_english=skip_english,
        )
        encoded: list[tuple[list[int], list[int]]] = []
        for s_txt, t_txt in raw_pairs:
            s_ids = tokenizer.encode(s_txt, add_eos=True)
            t_ids = tokenizer.encode(t_txt, add_eos=True)
            if len(s_ids) > max_src_len:
                s_ids = [*s_ids[: max_src_len - 1], eos_id]
            if len(t_ids) > max_tgt_len:
                t_ids = [*t_ids[: max_tgt_len - 1], eos_id]
            if len(s_ids) >= 2 and len(t_ids) >= 2:
                encoded.append((s_ids, t_ids))

        batches = _pack_length_sorted_batches(
            encoded, max_tokens=max_tokens, max_batch=max_batch, rng=rng
        )
        # Update total_opt_steps smoothly on epoch 1 with exact batch count
        if ep == 1:
            total_opt_steps = max(1, (len(batches) * epochs) // max(grad_accum, 1))
            warmup_steps = min(100, max(20, int(0.03 * total_opt_steps)))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0
        win_loss = 0.0
        win_n = 0

        for b_idx, batch in enumerate(batches):
            bsz = len(batch)
            ms = max(len(s) for s, _ in batch)
            mt = max(len(t) for _, t in batch)
            src_t = torch.full((bsz, ms), pad_id, dtype=torch.long, device=device)
            lbl_t = torch.full((bsz, mt), -100, dtype=torch.long, device=device)
            for i, (s_ids, t_ids) in enumerate(batch):
                src_t[i, : len(s_ids)] = torch.tensor(
                    s_ids, dtype=torch.long, device=device
                )
                lbl_t[i, : len(t_ids)] = torch.tensor(
                    t_ids, dtype=torch.long, device=device
                )
            src_mask = src_t.ne(pad_id).long()

            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits, _ = model(
                        input_ids=src_t,
                        attention_mask=src_mask,
                        labels=lbl_t,
                        use_cache=False,
                    )
                    loss = F.cross_entropy(
                        logits.float().view(-1, logits.size(-1)),
                        lbl_t.view(-1),
                        ignore_index=-100,
                        label_smoothing=label_smoothing,
                    )
            else:
                logits, _ = model(
                    input_ids=src_t,
                    attention_mask=src_mask,
                    labels=lbl_t,
                    use_cache=False,
                )
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    lbl_t.view(-1),
                    ignore_index=-100,
                    label_smoothing=label_smoothing,
                )

            if not torch.isfinite(loss):
                print(
                    f"  [WARN] Non-finite loss at ep={ep} b={b_idx}, skipping step",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_val = float(loss.item())
            loss_sum += loss_val
            n_batches += 1
            win_loss += loss_val
            win_n += 1

            (loss / float(grad_accum)).backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=15.0)
                fac = _cosine_lr_factor(global_opt_step, total_opt_steps, warmup_steps)
                for g, blr in zip(optimizer.param_groups, base_lrs, strict=True):
                    g["lr"] = blr * fac
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if device.type == "mps" and (b_idx + 1) % 200 == 0:
                torch.mps.empty_cache()

            if (b_idx + 1) % 200 == 0 or (b_idx + 1) == 50:
                elapsed = time.perf_counter() - ep_t0
                rate = (b_idx + 1) / max(elapsed, 1e-3)
                eta_s = (len(batches) - b_idx - 1) / max(rate, 1e-3)
                print(
                    f"  [{phase}] ep {ep}/{epochs} step {b_idx + 1}/{len(batches)} "
                    f"win_loss={win_loss / max(win_n, 1):.4f} "
                    f"avg_loss={loss_sum / max(n_batches, 1):.4f} "
                    f"({elapsed:.0f}s, eta={eta_s:.0f}s)",
                    flush=True,
                )
                win_loss = 0.0
                win_n = 0

        # Score strictly on 51-verse NT DEV after every epoch
        model.eval()
        dev_adapter = PhilTaDecoderAdapter(
            model=model,
            tokenizer=tokenizer,
            analyzer_inflector=analyzer_inflector,
            ccl_lexicon=ccl_lexicon,
            proper_bare_lemmas=ds.proper_bare_lemmas,
            retriever=retriever,
            device=device,
            beam_size=4,
            use_rag=False,
            rag_top_k=0,
            use_reverse_rerank=False,
            use_gram_sentinels=use_gram_sentinels,
        )
        dev_score, ord_lem_f1, ord_surf_f1 = _score_nt_dev_sealed(
            dev_adapter, ds.nt_dev_units
        )
        ep_s = time.perf_counter() - ep_t0
        improved = dev_score > best_dev_score
        if improved:
            best_dev_score = dev_score
            model.save_pretrained(out_dir / "best", bf16=True)
            tokenizer.save_json(out_dir / "best" / "philta-tokenizer.json")
            (out_dir / "best" / "philta-meta.json").write_text(
                json.dumps(
                    {
                        "use_gram_sentinels": use_gram_sentinels,
                        "skip_english": skip_english,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        avg_loss = loss_sum / max(n_batches, 1)
        print(
            f"[{phase}] ep {ep}/{epochs} train_loss={avg_loss:.4f} | "
            f"NT_DEV(51): ord_lem_F1={ord_lem_f1:.4f} "
            f"surf_F1={ord_surf_f1:.4f} score={dev_score:.4f} "
            f"{'*BEST*' if improved else ''} ({ep_s:.0f}s)",
            flush=True,
        )
        for c_u, g_u in ds.nt_dev_units[:2]:
            pred_s = dev_adapter.decode_unit(c_u).greek_text
            gold_s = g_u.normalized_text or " ".join(t.surface for t in g_u.tokens)
            print(f"    DEV {c_u.unit_id} GOLD: {gold_s}", flush=True)
            print(f"    DEV {c_u.unit_id} PRED: {pred_s}", flush=True)
    return best_dev_score


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train PhilTa-Coptic on Apple Silicon MPS"
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/experiments/philta_v1"),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--joint-epochs", type=int, default=5)
    parser.add_argument("--polish-epochs", type=int, default=2)
    parser.add_argument("--base-rel-lr", type=float, default=1.2e-3)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--max-batch", type=int, default=24)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-coptic-pieces", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=Path("data/downloads/philta"),
    )
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--bt-path", type=Path, nargs="+", default=None)
    parser.add_argument("--gram-sentinels", action="store_true")
    parser.add_argument("--skip-english", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-blind-policy", action="store_true")
    args = parser.parse_args(argv)

    root = require_repo_root(args.repo_root)
    out_dir = (
        (root / args.out_dir).resolve()
        if not args.out_dir.is_absolute()
        else args.out_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(f"[philta] device={device}, out_dir={out_dir}", flush=True)

    # Load clean v5 auxiliary analyzer/inflector/CCL/aligner for parsing & init
    v5_dir = root / "data/mappings/model-v5"
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    analyzer_inflector = load_analyzer_inflector(v5_dir)
    lexical_model = LexicalTranslationModel.load_shards(v5_dir)

    print("[philta] Building zero-leakage trilingual + RAG dataset...", flush=True)
    ds = build_trilingual_philta_dataset(
        repo_root=root,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        analyzer_inflector=analyzer_inflector,
        lexical_model=lexical_model,
        use_blind_policy=not args.no_blind_policy,
        use_gram_sentinels=args.gram_sentinels,
    )
    print(f"[philta] Dataset stats: {json.dumps(ds.stats, indent=2)}", flush=True)

    retriever = CopticLemmaRetriever([*ds.nt_train, *ds.ot_train])

    philta_base_dir = (
        (root / args.base_model_dir).resolve()
        if not args.base_model_dir.is_absolute()
        else args.base_model_dir
    )
    best_dir = out_dir / "best"

    bt_pairs: list[tuple[str, str]] = []
    bt_rev_pairs: list[tuple[str, str]] = []
    if args.bt_path:
        for raw_bt in args.bt_path:
            bt_p = (root / raw_bt).resolve() if not raw_bt.is_absolute() else raw_bt
            n_loaded = 0
            for line in bt_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                g_txt = str(row.get("greek_natural") or "")
                c_plain_row = str(row.get("coptic_plain") or "")
                raw_ms = row.get("morphemes")
                if isinstance(raw_ms, list) and raw_ms:
                    ms = [
                        CopticMorpheme(
                            seq=i,
                            group_seq=i,
                            orig=str(m[0]),
                            norm=str(m[0]),
                            lemma=str(m[1]),
                            pos=str(m[2]),
                            lang=str(m[3]) if len(m) > 3 and m[3] else None,
                        )
                        for i, m in enumerate(raw_ms)
                    ]
                    c_txt = format_coptic_for_philta(
                        ms,
                        ccl_lexicon=ccl_lexicon,
                        drop_punct=False,
                        use_gram_sentinels=args.gram_sentinels,
                    )
                    if not c_plain_row:
                        c_plain_row = format_coptic_for_philta(
                            ms, ccl_lexicon=None, drop_punct=True
                        )
                else:
                    c_txt = str(
                        row.get("coptic_with_loans") or row.get("coptic_plain") or ""
                    )
                if c_txt and g_txt:
                    bt_pairs.append((format_rag_source(c_txt, ()), g_txt))
                    if c_plain_row:
                        bt_rev_pairs.append((g_txt, c_plain_row))
                    n_loaded += 1
            print(
                f"[philta] Loaded {n_loaded} verified pairs from {bt_p}",
                flush=True,
            )

    if not args.eval_only:
        if args.init_from is not None:
            init_dir = (
                (root / args.init_from).resolve()
                if not args.init_from.is_absolute()
                else args.init_from
            )
            print(
                f"[philta] Initializing weights & tokenizer from {init_dir}...",
                flush=True,
            )
            ext_tok = PhilTaTokenizer.load_json(init_dir / "philta-tokenizer.json")
            model = PhilTaT5Model.from_pretrained_safetensors(
                init_dir, device=device, dtype=torch.float32
            )
        else:
            print(
                f"[philta] Loading pretrained base model from {philta_base_dir}...",
                flush=True,
            )
            base_tok = PhilTaTokenizer.from_hf_tokenizer_json(
                philta_base_dir / "tokenizer.json"
            )
            ext_tok, added_pieces = base_tok.extend_with_coptic_corpus(
                ds.coptic_vocab_texts,
                num_coptic_pieces=args.num_coptic_pieces,
            )
            print(
                f"[philta] Extended tokenizer: {base_tok.vocab_size} -> "
                f"{ext_tok.vocab_size} (+{len(added_pieces)} Coptic pieces)",
                flush=True,
            )
            model = PhilTaT5Model.from_pretrained_safetensors(
                philta_base_dir, device="cpu", dtype=torch.float32
            )
            reb_scale = model.rebalance_output_head()
            print(
                f"[philta] Rebalanced output head (scale={reb_scale:.1f}x; "
                "final_ln->1.0, lm_head->0.82)",
                flush=True,
            )
            ccl_xml = (
                root
                / "data/downloads/ccl-ddglc/Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
            )
            from zetodos_thomas.neural.t5_koine.corpus_builder import (
                load_ccl_coptic_english_pairs,
            )

            ccl_cop_eng = load_ccl_coptic_english_pairs(ccl_xml)
            sem_inits, n_sem = build_semantic_coptic_inits(
                added_pieces=added_pieces,
                base_tokenizer=base_tok,
                base_embeddings=model.shared.weight,
                ccl_lexicon=ccl_lexicon,
                lexical_model=lexical_model,
                ccl_cop_eng=ccl_cop_eng,
            )
            print(
                f"[philta] Semantically initialized {n_sem}/{len(added_pieces)} Coptic "
                "embeddings from pretrained Greek/English space!",
                flush=True,
            )
            model.resize_token_embeddings(ext_tok.vocab_size, semantic_inits=sem_inits)
            model.to(device)

        print(
            "[philta] Precomputing leak-free top-2 RAG retrieval cache...",
            flush=True,
        )
        rag_cache = _build_rag_cache(
            [*ds.nt_train, *ds.ot_train, *ds.clause_aug],
            retriever,
            top_k=2,
        )

        best_score = _run_sft_phase(
            model=model,
            tokenizer=ext_tok,
            ds=ds,
            rag_cache=rag_cache,
            retriever=retriever,
            ccl_lexicon=ccl_lexicon,
            analyzer_inflector=analyzer_inflector,
            device=device,
            phase="joint",
            epochs=args.joint_epochs,
            base_rel_lr=args.base_rel_lr,
            max_src_len=256,
            max_tgt_len=144,
            max_tokens=args.max_tokens,
            max_batch=args.max_batch,
            grad_accum=args.grad_accum,
            label_smoothing=0.05,
            out_dir=out_dir,
            seed=args.seed,
            bt_pairs=bt_pairs,
            bt_rev_pairs=bt_rev_pairs,
            use_gram_sentinels=args.gram_sentinels,
            skip_english=args.skip_english,
        )

        # Reload best joint checkpoint for Phase 1B polishing
        if args.polish_epochs > 0 and (best_dir / "model.safetensors").is_file():
            model = PhilTaT5Model.from_pretrained_safetensors(
                best_dir, device=device, dtype=torch.float32
            )
            best_score = _run_sft_phase(
                model=model,
                tokenizer=ext_tok,
                ds=ds,
                rag_cache=rag_cache,
                retriever=retriever,
                ccl_lexicon=ccl_lexicon,
                analyzer_inflector=analyzer_inflector,
                device=device,
                phase="polish",
                epochs=args.polish_epochs,
                base_rel_lr=args.base_rel_lr * 0.25,
                max_src_len=256,
                max_tgt_len=144,
                max_tokens=args.max_tokens,
                max_batch=args.max_batch,
                grad_accum=args.grad_accum,
                label_smoothing=0.05,
                out_dir=out_dir,
                seed=args.seed + 100,
                best_dev_score=best_score,
                bt_pairs=bt_pairs,
                bt_rev_pairs=bt_rev_pairs,
                use_gram_sentinels=args.gram_sentinels,
                skip_english=args.skip_english,
            )

    print(
        f"[philta] Training complete. Best checkpoint saved to {best_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
