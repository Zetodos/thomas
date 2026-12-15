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
    _clean_coptic_norm,
    build_semantic_coptic_inits,
    build_trilingual_philta_dataset,
    format_coptic_for_philta,
    format_rag_source,
    greek_sentence_to_coptic_bare,
    make_task_pair,
    split_coptic_light_verb,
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
    TASK_UNACC_TO_GRC,
    PhilTaTokenizer,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit


def _score_nt_dev_sealed(
    decoder: PhilTaDecoderAdapter,
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
) -> tuple[float, float, float]:
    """Sealed dev ordered content-lemma & surface F1 (handles MorphGNT & Swete)."""
    lm_m = lm_p = lm_g = 0
    sf_m = sf_p = sf_g = 0
    content_pos = {"N-", "V-", "A-", "D-"}
    inflector = decoder.inflector
    for c_u, g_u in pairs:
        gen = decoder.decode_unit(c_u)
        p_lem = [_strip_bare(t.lemma) for t in gen.tokens if t.morph.pos in content_pos]
        g_lem: list[str] = []
        for t in g_u.tokens:
            if t.morph.pos in content_pos:
                g_lem.append(_strip_bare(t.lemma))
            elif t.morph.pos == "UNK":
                lem, mf, _ = inflector.analyze_surface(t.surface or t.normalized)[0]
                if mf.pos in content_pos:
                    g_lem.append(_strip_bare(lem))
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


@torch.no_grad()
def _eval_records_nll(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    records: Sequence[BitextRecord],
    device: torch.device,
) -> tuple[float, float]:
    """Compute exact per-token NLL and perplexity on a BitextRecord slice."""
    if not records:
        return 0.0, 1.0
    model.eval()
    use_amp = device.type in {"mps", "cuda"}
    tot_lp = 0.0
    tot_tok = 0
    for rec in records:
        s_ids = tokenizer.encode(format_rag_source(rec.coptic_clean, ()), add_eos=True)
        t_ids = tokenizer.encode(rec.greek_natural, add_eos=True)
        if not s_ids or not t_ids:
            continue
        s_t = torch.tensor([s_ids], dtype=torch.long, device=device)
        t_t = torch.tensor([t_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(s_t)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                lp = model.sequence_log_probs(
                    input_ids=s_t, attention_mask=mask, labels=t_t
                )
        else:
            lp = model.sequence_log_probs(
                input_ids=s_t, attention_mask=mask, labels=t_t
            )
        tot_lp += float(lp[0].item())
        tot_tok += len(t_ids)
    nll = -tot_lp / float(max(tot_tok, 1))
    return nll, math.exp(min(nll, 20.0))


def resolve_device(requested: str = "auto") -> torch.device:
    req = requested.strip().lower()
    if req == "mps":
        if not torch.backends.mps.is_available():
            msg = "MPS backend requested but unavailable"
            raise RuntimeError(msg)
        return torch.device("mps")
    if req == "cuda":
        if not torch.cuda.is_available():
            msg = "CUDA backend requested but unavailable"
            raise RuntimeError(msg)
        return torch.device("cuda")
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def build_scale_invariant_adamw(
    model: PhilTaT5Model,
    *,
    base_rel_lr: float = 1.0e-3,
    enc_mult: float = 1.0,
    cross_mult: float = 1.0,
    dec_mult: float = 0.25,
    new_embed_mult: float = 1.5,
) -> torch.optim.AdamW:
    """Scale-invariant differential-LR AdamW with ZERO raw weight decay.

    Fixes the Flax-Adafactor weight-decay bug where unscaled ``lr * wd`` collapsed
    high-RMS decoder tensors by up to 31x. Regularization is instead applied via
    scale-invariant L2-SP anchoring toward pretrained weights ``theta_0``.
    """
    groups: list[dict[str, Any]] = []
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
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)


def _snapshot_pretrained_anchors(
    model: PhilTaT5Model,
    *,
    base_vocab_size: int,
) -> dict[str, torch.Tensor]:
    """Snapshot pretrained weights (bf16 on device) for scale-invariant L2-SP."""
    anchors: dict[str, torch.Tensor] = {}
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if ("shared" in name) or ("lm_head" in name):
            anchors[name] = param.detach()[:base_vocab_size].to(torch.bfloat16).clone()
        else:
            anchors[name] = param.detach().to(torch.bfloat16).clone()
    return anchors


@torch.no_grad()
def _apply_l2sp_anchor(
    model: PhilTaT5Model,
    anchors: dict[str, torch.Tensor],
    *,
    step_rate: float,
    base_vocab_size: int,
) -> None:
    """Scale-invariant proximal pull toward pretrained Greek manifold ``theta_0``."""
    if step_rate <= 0.0:
        return
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        ref = anchors.get(name)
        if ref is None:
            continue
        if ("shared" in name) or ("lm_head" in name):
            sub = param.data[:base_vocab_size]
            sub.add_(sub - ref.to(sub.dtype), alpha=-step_rate)
        else:
            param.data.add_(param.data - ref.to(param.dtype), alpha=-step_rate)


_DEMOTIC_CHARS = frozenset("ϣϥϧϩϫϭϯ")
_GREEK_LOAN_VERB_ENDINGS = ("ει", "αζε", "ιζε", "ευε", "υε", "α", "ε")


def _format_record_with_sahidic_light_verb_aug(
    rec: BitextRecord,
    *,
    rng: random.Random,
    greek_bare_vocab: set[str],
    greek_lv_stems: frozenset[str] | None = None,
    aug_prob: float = 0.35,
) -> str:
    """Apply clean Southern/Nag-Hammadi Sahidic light-verb dialect augmentation.

    Always preserves exact Coptic clause boundaries (no quotative dropping) and
    applies uniform ``split_coptic_light_verb`` morphological spacing while
    randomly exposing the encoder to spaced light-verb rho before borrowed Greek
    verbs so bare and light-verb-prefixed Sahidic verbs share one representation.
    """
    if not rec.morphemes or rng.random() >= aug_prob:
        return rec.coptic_clean
    parts: list[str] = []
    for m in rec.morphemes:
        if m.pos == "PUNCT":
            continue
        w = _clean_coptic_norm(m.norm, unified_script=True)
        if not w:
            continue
        split_toks = (
            split_coptic_light_verb(w, m.pos, greek_lv_stems)
            if greek_lv_stems is not None
            else [w]
        )
        if len(split_toks) == 2:
            parts.extend(split_toks)
            continue
        is_borrowed_v = (
            m.pos == "V"
            and len(w) >= 5
            and not w.startswith("ρ")
            and not any(ch in _DEMOTIC_CHARS for ch in w)
            and (w in greek_bare_vocab or w.endswith(_GREEK_LOAN_VERB_ENDINGS))
        )
        if is_borrowed_v and rng.random() < 0.70:
            parts.append("ρ")
            parts.append(w)
        else:
            parts.append(w)
    return " ".join(parts) if parts else rec.coptic_clean


def _make_clean_v7_epoch_pairs(
    *,
    ds: TrilingualPhilTaDataset,
    rng: random.Random,
    skip_english: bool = False,
    v7_bt_pairs: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    """Build one clean, balanced, anti-overfitting unified-script epoch.

    Synthesizes the proven v7b balanced training distribution with uniform
    Coptic rho-/ti- morphological decompounding: zero RAG, zero <extra_id_7>
    loanword hacks, zero noisy POS sentinels, zero synthetic BT.
    """
    pairs: list[tuple[str, str]] = []
    gbv = ds.greek_bare_vocab
    lv_stems = ds.greek_lv_stems if ds.greek_lv_stems else None

    # 1. Balanced 1.5x NT + 1x ALL OT + 1x clauses + 3k windows
    for rec in ds.nt_train:
        c_s = _format_record_with_sahidic_light_verb_aug(
            rec, rng=rng, greek_bare_vocab=gbv, greek_lv_stems=lv_stems, aug_prob=0.35
        )
        pairs.append(make_task_pair(TASK_COP_TO_GRC, c_s, rec.greek_natural))
    for rec in rng.sample(ds.nt_train, min(len(ds.nt_train), len(ds.nt_train) // 2)):
        c_s = _format_record_with_sahidic_light_verb_aug(
            rec, rng=rng, greek_bare_vocab=gbv, greek_lv_stems=lv_stems, aug_prob=0.35
        )
        pairs.append(make_task_pair(TASK_COP_TO_GRC, c_s, rec.greek_natural))
    for rec in ds.ot_train:
        c_s = _format_record_with_sahidic_light_verb_aug(
            rec, rng=rng, greek_bare_vocab=gbv, greek_lv_stems=lv_stems, aug_prob=0.35
        )
        pairs.append(make_task_pair(TASK_COP_TO_GRC, c_s, rec.greek_natural))
    for rec in ds.clause_aug:
        c_s = _format_record_with_sahidic_light_verb_aug(
            rec, rng=rng, greek_bare_vocab=gbv, greek_lv_stems=lv_stems, aug_prob=0.35
        )
        pairs.append(make_task_pair(TASK_COP_TO_GRC, c_s, rec.greek_natural))
    if ds.window_aug:
        for rec in rng.sample(ds.window_aug, min(len(ds.window_aug), 3000)):
            c_s = _format_record_with_sahidic_light_verb_aug(
                rec,
                rng=rng,
                greek_bare_vocab=gbv,
                greek_lv_stems=lv_stems,
                aug_prob=0.30,
            )
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_s, rec.greek_natural))

    if v7_bt_pairs:
        bt_sample = rng.sample(list(v7_bt_pairs), min(len(v7_bt_pairs), 4500))
        for c_bt, g_bt in bt_sample:
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_bt, g_bt))

    # 2. Proven modest in-task lexical anchors (exact v7b balance)
    if ds.native_lex_cop_grc:
        for c_l, g_l in rng.sample(
            ds.native_lex_cop_grc, min(len(ds.native_lex_cop_grc), 1500)
        ):
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_l, g_l))
    if ds.ccl_lex_cop_grc:
        for c_l, g_l in rng.sample(
            ds.ccl_lex_cop_grc, min(len(ds.ccl_lex_cop_grc), 1000)
        ):
            pairs.append(make_task_pair(TASK_COP_TO_GRC, c_l, g_l))

    # 3. Clean blind-screened unaccented (+ deterministic rough-breathing hori) -> Koine
    if ds.unacc_grc_pairs:
        for bare_g, poly_g in rng.sample(
            ds.unacc_grc_pairs, min(len(ds.unacc_grc_pairs), 4000)
        ):
            src_g = (
                greek_sentence_to_coptic_bare(poly_g) if rng.random() < 0.50 else bare_g
            )
            pairs.append(make_task_pair(TASK_UNACC_TO_GRC, src_g, poly_g))

    # 4. Gold-only balanced reverse grc -> cop (bidirectional grounding & noisy channel)
    for rec in rng.sample(ds.nt_train, min(len(ds.nt_train), 3000)):
        pairs.append(
            make_task_pair(TASK_GRC_TO_COP, rec.greek_natural, rec.coptic_clean)
        )
    if ds.ot_train:
        for rec in rng.sample(ds.ot_train, min(len(ds.ot_train), 3000)):
            pairs.append(
                make_task_pair(TASK_GRC_TO_COP, rec.greek_natural, rec.coptic_clean)
            )

    # 5. Clean non-biblical literary Coptic <-> English <-> Greek bridge (PhilTa only)
    if not skip_english:
        if ds.lit_cop_eng_pairs:
            for c_s, en_s in rng.sample(
                ds.lit_cop_eng_pairs, min(len(ds.lit_cop_eng_pairs), 6000)
            ):
                pairs.append(make_task_pair(TASK_COP_TO_ENG, c_s, en_s))
        if ds.cop_eng_pairs:
            for c_s, en_s in rng.sample(
                ds.cop_eng_pairs, min(len(ds.cop_eng_pairs), 2000)
            ):
                pairs.append(make_task_pair(TASK_COP_TO_ENG, c_s, en_s))
        if ds.eng_grc_pairs:
            for en_s, g_s in rng.sample(
                ds.eng_grc_pairs, min(len(ds.eng_grc_pairs), 4000)
            ):
                pairs.append(make_task_pair(TASK_ENG_TO_GRC, en_s, g_s))

    rng.shuffle(pairs)
    return pairs


def _run_clean_v7_stage(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    ds: TrilingualPhilTaDataset,
    anchors: dict[str, torch.Tensor],
    ccl_lexicon: CclLexicon,
    analyzer_inflector: GreekInflector,
    device: torch.device,
    stage_name: str,
    epochs: int,
    base_rel_lr: float,
    enc_mult: float,
    cross_mult: float,
    dec_mult: float,
    new_embed_mult: float,
    base_embed_mult: float,
    anchor_strength: float,
    max_src_len: int,
    max_tgt_len: int,
    max_tokens: int,
    max_batch: int,
    grad_accum: int,
    label_smoothing: float,
    out_dir: Path,
    seed: int,
    best_val_score: float,
    skip_english: bool,
    v7_bt_pairs: Sequence[tuple[str, str]] = (),
) -> float:
    """Run one decoder-protected, scale-invariant L2-SP stage with multi-domain eval."""
    rng = random.Random(seed)
    optimizer = build_scale_invariant_adamw(
        model,
        base_rel_lr=base_rel_lr,
        enc_mult=enc_mult,
        cross_mult=cross_mult,
        dec_mult=dec_mult,
        new_embed_mult=new_embed_mult,
    )
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    base_v = tokenizer.base_vocab_size
    embed_base_ratio = max(0.0, min(1.0, base_embed_mult / max(new_embed_mult, 1e-8)))

    probe_pairs = _make_clean_v7_epoch_pairs(
        ds=ds,
        rng=random.Random(seed),
        skip_english=skip_english,
        v7_bt_pairs=v7_bt_pairs,
    )
    est_batches_per_ep = max(1, len(probe_pairs) // max(max_batch // 2, 8))
    total_opt_steps = max(1, (est_batches_per_ep * epochs) // max(grad_accum, 1))
    warmup_steps = min(100, max(20, int(0.04 * total_opt_steps)))

    pad_id = tokenizer.pad_id
    eos_id = tokenizer.eos_id
    use_amp = device.type in {"mps", "cuda"}
    amp_dtype = torch.bfloat16
    global_opt_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        raw_pairs = _make_clean_v7_epoch_pairs(
            ds=ds, rng=rng, skip_english=skip_english, v7_bt_pairs=v7_bt_pairs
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
        if ep == 1:
            total_opt_steps = max(1, (len(batches) * epochs) // max(grad_accum, 1))
            warmup_steps = min(100, max(20, int(0.04 * total_opt_steps)))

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
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_val = float(loss.item())
            loss_sum += loss_val
            n_batches += 1
            win_loss += loss_val
            win_n += 1
            (loss / float(grad_accum)).backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(batches):
                _clip_per_param_rms_grads(model, max_rms=1.0)
                fac = _cosine_lr_factor(global_opt_step, total_opt_steps, warmup_steps)
                for g, blr in zip(optimizer.param_groups, base_lrs, strict=True):
                    g["lr"] = blr * fac
                # Protect base Greek embedding & lm_head rows with exact lower step size
                prev_emb_base = (
                    model.shared.weight.data[:base_v].clone()
                    if embed_base_ratio < 0.999
                    else None
                )
                prev_lm_base = (
                    model.lm_head.weight.data[:base_v].clone()
                    if embed_base_ratio < 0.999
                    else None
                )
                optimizer.step()
                if prev_emb_base is not None:
                    with torch.no_grad():
                        model.shared.weight.data[:base_v].lerp_(
                            prev_emb_base, 1.0 - embed_base_ratio
                        )
                if prev_lm_base is not None:
                    with torch.no_grad():
                        model.lm_head.weight.data[:base_v].lerp_(
                            prev_lm_base, 1.0 - embed_base_ratio
                        )
                _apply_l2sp_anchor(
                    model,
                    anchors,
                    step_rate=anchor_strength * base_rel_lr * fac,
                    base_vocab_size=base_v,
                )
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if device.type == "mps" and (b_idx + 1) % 200 == 0:
                torch.mps.empty_cache()

            if (b_idx + 1) % 250 == 0 or (b_idx + 1) == 50:
                elapsed = time.perf_counter() - ep_t0
                rate = (b_idx + 1) / max(elapsed, 1e-3)
                eta_s = (len(batches) - b_idx - 1) / max(rate, 1e-3)
                print(
                    f"  [{stage_name}] ep {ep}/{epochs} "
                    f"step {b_idx + 1}/{len(batches)} "
                    f"win_loss={win_loss / max(win_n, 1):.4f} "
                    f"avg_loss={loss_sum / max(n_batches, 1):.4f} "
                    f"({elapsed:.0f}s, eta={eta_s:.0f}s)",
                    flush=True,
                )
                win_loss = 0.0
                win_n = 0

        # Multi-domain validation: NT_DEV (51) + carved-out OT_DEV (150) + NLL/PPL!
        model.eval()
        dev_adapter = PhilTaDecoderAdapter(
            model=model,
            tokenizer=tokenizer,
            analyzer_inflector=analyzer_inflector,
            ccl_lexicon=ccl_lexicon,
            proper_bare_lemmas=ds.proper_bare_lemmas,
            device=device,
            beam_size=4,
            use_rag=False,
            rag_top_k=0,
            use_reverse_rerank=False,
            use_gram_sentinels=False,
            unified_script=True,
            split_light_verbs=bool(ds.greek_lv_stems),
        )
        nt_sc, nt_lf1, nt_sf1 = _score_nt_dev_sealed(dev_adapter, ds.nt_dev_units)
        if ds.ot_dev_units:
            ot_sc, ot_lf1, ot_sf1 = _score_nt_dev_sealed(dev_adapter, ds.ot_dev_units)
            val_score = 0.50 * nt_sc + 0.50 * ot_sc
        else:
            ot_sc = ot_lf1 = ot_sf1 = 0.0
            val_score = nt_sc

        _tr_nll, tr_ppl = _eval_records_nll(
            model=model, tokenizer=tokenizer, records=ds.nt_train[:80], device=device
        )
        _nt_nll, nt_ppl = _eval_records_nll(
            model=model, tokenizer=tokenizer, records=ds.nt_dev, device=device
        )
        _ot_nll, ot_ppl = _eval_records_nll(
            model=model, tokenizer=tokenizer, records=ds.ot_dev[:80], device=device
        )

        ep_s = time.perf_counter() - ep_t0
        improved = val_score > best_val_score
        if improved:
            best_val_score = val_score
            model.save_pretrained(out_dir / "best", bf16=True)
            tokenizer.save_json(out_dir / "best" / "philta-tokenizer.json")
            (out_dir / "best" / "philta-meta.json").write_text(
                json.dumps(
                    {
                        "use_gram_sentinels": False,
                        "unified_script": True,
                        "split_light_verbs": bool(ds.greek_lv_stems),
                        "drop_punct": True,
                        "use_loans": False,
                        "use_rag": False,
                        "skip_english": skip_english,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        avg_loss = loss_sum / max(n_batches, 1)
        print(
            f"[{stage_name}] ep {ep}/{epochs} loss={avg_loss:.4f} | "
            f"PPL(tr={tr_ppl:.2f}, nt_dev={nt_ppl:.2f}, ot_dev={ot_ppl:.2f}) | "
            f"NT_DEV={nt_sc:.4f} (lem={nt_lf1:.4f} srf={nt_sf1:.4f}) | "
            f"OT_DEV={ot_sc:.4f} (lem={ot_lf1:.4f} srf={ot_sf1:.4f}) | "
            f"MULTI={val_score:.4f} {'*BEST*' if improved else ''} ({ep_s:.0f}s)",
            flush=True,
        )
        for c_u, g_u in ds.nt_dev_units[:1]:
            pred_s = dev_adapter.decode_unit(c_u).greek_text
            gold_s = g_u.normalized_text or " ".join(t.surface for t in g_u.tokens)
            print(f"    NT_DEV {c_u.unit_id} GOLD: {gold_s}", flush=True)
            print(f"    NT_DEV {c_u.unit_id} PRED: {pred_s}", flush=True)
        for c_u, g_u in ds.ot_dev_units[:1]:
            pred_s = dev_adapter.decode_unit(c_u).greek_text
            gold_s = g_u.normalized_text or " ".join(t.surface for t in g_u.tokens)
            print(f"    OT_DEV {c_u.unit_id} GOLD: {gold_s}", flush=True)
            print(f"    OT_DEV {c_u.unit_id} PRED: {pred_s}", flush=True)
    return best_val_score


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
    parser.add_argument(
        "--clean-v7",
        action="store_true",
        help=(
            "Run foundational clean v7 training: unified Greekified script, "
            "zero <extra_id_7>/POS hacks, zero RAG, scale-invariant L2-SP "
            "2-stage decoder-protected training, multi-domain NT+OT dev."
        ),
    )
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--stage2-epochs", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--anchor-strength", type=float, default=0.03)
    parser.add_argument("--ot-dev-size", type=int, default=150)
    parser.add_argument("--v7-bt-path", type=Path, default=None)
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

    print("[philta] Building zero-leakage dataset...", flush=True)
    ds = build_trilingual_philta_dataset(
        repo_root=root,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        analyzer_inflector=analyzer_inflector,
        lexical_model=lexical_model,
        use_blind_policy=not args.no_blind_policy,
        use_gram_sentinels=False if args.clean_v7 else args.gram_sentinels,
        unified_script=args.clean_v7,
        split_light_verbs=args.clean_v7,
        ot_dev_size=args.ot_dev_size if args.clean_v7 else 0,
        include_unacc_greek=args.clean_v7,
    )
    print(f"[philta] Dataset stats: {json.dumps(ds.stats, indent=2)}", flush=True)

    retriever = CopticLemmaRetriever([*ds.nt_train, *ds.ot_train])

    philta_base_dir = (
        (root / args.base_model_dir).resolve()
        if not args.base_model_dir.is_absolute()
        else args.base_model_dir
    )
    best_dir = out_dir / "best"

    if args.clean_v7 and not args.eval_only:
        print(
            f"[v7-clean] Loading pretrained base model from {philta_base_dir}...",
            flush=True,
        )
        base_tok = PhilTaTokenizer.from_hf_tokenizer_json(
            philta_base_dir / "tokenizer.json"
        )
        ext_tok, added_pieces = base_tok.extend_with_unified_coptic_corpus(
            ds.coptic_vocab_texts,
            min_count=8,
            max_added=2400,
            exclude_greek_words=ds.greek_bare_vocab,
        )
        print(
            f"[v7-clean] Unified tokenizer: {base_tok.vocab_size} -> "
            f"{ext_tok.vocab_size} (+{len(added_pieces)} Demotic/native Coptic pieces)",
            flush=True,
        )
        model = PhilTaT5Model.from_pretrained_safetensors(
            philta_base_dir, device="cpu", dtype=torch.float32
        )
        reb_scale = model.rebalance_output_head()
        print(
            f"[v7-clean] Rebalanced output head (scale={reb_scale:.1f}x)",
            flush=True,
        )
        ccl_xml = (
            root / "data/downloads/ccl-ddglc/Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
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
            f"[v7-clean] Semantically initialized {n_sem}/{len(added_pieces)} Coptic "
            "embeddings (exact L2-norm matched to base Greek space!)",
            flush=True,
        )
        model.resize_token_embeddings(ext_tok.vocab_size, semantic_inits=sem_inits)
        model.set_dropout(args.dropout)
        model.to(device)

        anchors = _snapshot_pretrained_anchors(
            model, base_vocab_size=base_tok.vocab_size
        )

        v7_bt_pairs: list[tuple[str, str]] = []
        if args.v7_bt_path is not None:
            v7_bt_p = (
                (root / args.v7_bt_path).resolve()
                if not args.v7_bt_path.is_absolute()
                else args.v7_bt_path
            )
            for raw_l in v7_bt_p.read_text(encoding="utf-8").splitlines():
                if not raw_l.strip():
                    continue
                row = json.loads(raw_l)
                c_bt = str(row.get("coptic_unified") or "").strip()
                g_bt = str(row.get("greek_natural") or "").strip()
                if c_bt and g_bt:
                    v7_bt_pairs.append((c_bt, g_bt))
            print(
                f"[v7-clean] Loaded {len(v7_bt_pairs)} round-trip verified "
                f"authentic-Koine BT pairs from {v7_bt_p}",
                flush=True,
            )

        # Stage 1: Align Coptic encoder + cross-attention + new Coptic embeddings
        # while protecting the pretrained Ancient Greek decoder & base embeddings!
        best_val = -1.0
        if args.stage1_epochs > 0:
            best_val = _run_clean_v7_stage(
                model=model,
                tokenizer=ext_tok,
                ds=ds,
                anchors=anchors,
                ccl_lexicon=ccl_lexicon,
                analyzer_inflector=analyzer_inflector,
                device=device,
                stage_name="v7_stage1_align",
                epochs=args.stage1_epochs,
                base_rel_lr=args.base_rel_lr * 1.5,
                enc_mult=1.0,
                cross_mult=1.0,
                dec_mult=0.10,
                new_embed_mult=1.5,
                base_embed_mult=0.05,
                anchor_strength=args.anchor_strength,
                max_src_len=256,
                max_tgt_len=144,
                max_tokens=args.max_tokens,
                max_batch=args.max_batch,
                grad_accum=args.grad_accum,
                label_smoothing=0.08,
                out_dir=out_dir,
                seed=args.seed,
                best_val_score=best_val,
                skip_english=args.skip_english,
                v7_bt_pairs=v7_bt_pairs,
            )

        # Stage 2: Gentle full-model adaptation with low decoder/base-embed LR
        # and scale-invariant L2-SP anchoring toward pretrained Greek theta_0.
        if args.stage2_epochs > 0:
            if (best_dir / "model.safetensors").is_file():
                model = PhilTaT5Model.from_pretrained_safetensors(
                    best_dir, device=device, dtype=torch.float32
                )
                model.set_dropout(args.dropout)
            best_val = _run_clean_v7_stage(
                model=model,
                tokenizer=ext_tok,
                ds=ds,
                anchors=anchors,
                ccl_lexicon=ccl_lexicon,
                analyzer_inflector=analyzer_inflector,
                device=device,
                stage_name="v7_stage2_adapt",
                epochs=args.stage2_epochs,
                base_rel_lr=args.base_rel_lr,
                enc_mult=1.0,
                cross_mult=1.0,
                dec_mult=0.40,
                new_embed_mult=1.0,
                base_embed_mult=0.25,
                anchor_strength=args.anchor_strength,
                max_src_len=256,
                max_tgt_len=144,
                max_tokens=args.max_tokens,
                max_batch=args.max_batch,
                grad_accum=args.grad_accum,
                label_smoothing=0.08,
                out_dir=out_dir,
                seed=args.seed + 100,
                best_val_score=best_val,
                skip_english=args.skip_english,
                v7_bt_pairs=v7_bt_pairs,
            )
        print(
            f"[v7-clean] Complete. Best multi-domain val={best_val:.4f} -> {best_dir}",
            flush=True,
        )
        return 0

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
