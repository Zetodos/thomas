# SPDX-License-Identifier: Apache-2.0
"""Diverse zero-retrain candidate generation and cross-generation pooling.

Implements 5 composable zero-retrain candidate generators over frozen ``model-v5``
and ``model-v4`` weights, plus unified batched cross-scoring:

1. ``v5_wide_beam``: KV-cached constrained/unconstrained beam search on ``model-v5``
   with ``beam_size=16`` (``max_total_beams=64``) arithmetic-mean decoding plus
   geometric-mean (``mean(log_softmax)``) ensemble decoding.
2. ``v5_per_seed``: Independent KV-cached beam search (``beam_size=4``) on each of
   the 5 individual ``model-v5`` forward seeds (``forward-0``..``forward-4``).
3. ``v5_eps_sample``: Deterministic batched KV-cached Hewitt et al. (2022) epsilon
   sampling (``epsilon=0.02``, ``T=0.9``, ``n_samples=24``, ``seed=42``) over the
   5-seed ``model-v5`` ensemble with banned-token and local-loop filtering.
4. ``v5_sense_branch``: Counterfactual ``<GLOSS>`` source views driven strictly by
   empirical ``LexicalTranslationModel`` + ``native_gloss_hints`` statistics:
   - ``gloss_masked``: drop all ``<GLOSS>`` hints (keep ``<LOAN>``), ``beam_size=6``.
   - ``sense_alt``: detect up to 2 highest-ambiguity content morphemes (gloss
     conflict, strong competing top-2 senses, or high-entropy diffuse polysemy),
     substitute an alternate sense as the single inline ``<GLOSS>``, and decode
     with ``beam_size=4``.
5. ``v4_cross_gen`` (``source_generator="v4_beam"``): Frozen ``model-v4`` Pass-1 +
   Pass-2 candidate generation on the exact same chunk under legacy inference.

Every unique candidate in the merged pool is enriched via ``enrich_pool_features``
with batched ``v5_fwd_arith_n``, ``v5_fwd_geom_n``, ``v5_seed_std``, ``v5_rev_n``,
``v5_lm_n``, ``v4_fwd_n``, ``v4_lm_n``, and ``n_generators_agree``.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import Tensor

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.neural.constrained_beam import (
    _DEMOTIC_CHARS,
    CONTENT_COPTIC_POS,
    ConstraintTrie,
    _apply_passive_match,
    _count_trie_words,
    _last_word_tuple,
    _verified_bank,
    bind_legacy_inference,
    build_chunk_lexical_constraints,
    build_missing_content_constraints,
    build_missing_negation_constraints,
    constrained_ensemble_beam_search,
    filter_hard_loan_hyps,
    finished_hypothesis_bpe_len,
    has_local_loop_repeat,
    is_grammaticalized_prep_noun,
    legacy_inference,
    reset_legacy_inference,
    satisfies_hard_loans,
    select_constrained_hypotheses,
)
from zetodos_thomas.neural.corpus import (
    make_sub_coptic_unit,
    normalize_greek_target,
    resolve_morpheme_loan_hint,
    serialize_coptic_morphemes,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, _strip_bare
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

ALL_POOL_GENERATORS: tuple[str, ...] = (
    "v5_wide_beam",
    "v5_per_seed",
    "v5_eps_sample",
    "v5_sense_branch",
    "v4_beam",
)

_CONTENT_GREEK_POS: frozenset[str] = frozenset({"N-", "V-", "A-", "D-", "NPROP"})
_COMPAT_GREEK_POS: dict[str, frozenset[str]] = {
    "V": frozenset({"V-", "A-"}),
    "VIMP": frozenset({"V-", "A-"}),
    "VBD": frozenset({"V-", "A-"}),
    "VSTAT": frozenset({"V-", "A-", "N-"}),
    "N": frozenset({"N-", "A-"}),
    "NPROP": frozenset({"NPROP", "N-"}),
    "ADV": frozenset({"D-", "A-"}),
    "NUM": frozenset({"A-", "N-"}),
}

EncodedCache = tuple[list[tuple[Tensor, Tensor]], list[list[tuple[Tensor, Tensor]]]]


def resolve_safe_torch_device(requested: str | torch.device = "auto") -> torch.device:
    """Resolve Torch device, probing MPS/CUDA with a small tensor before committing."""
    if isinstance(requested, torch.device):
        return requested
    req = str(requested).strip().lower()

    def _probe(dev_str: str) -> bool:
        try:
            a = torch.ones((2, 2), dtype=torch.float32, device=dev_str)
            b = torch.ones((2, 2), dtype=torch.float32, device=dev_str)
            out = (a @ b).cpu()
            return bool(out.shape == (2, 2) and float(out[0, 0].item()) == 2.0)
        except Exception:
            return False

    if req in {"auto", "mps"}:
        if torch.backends.mps.is_available() and _probe("mps"):
            return torch.device("mps")
        if req == "auto" and torch.cuda.is_available() and _probe("cuda"):
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "cuda":
        if torch.cuda.is_available() and _probe("cuda"):
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


class DiversePoolConfig(BaseModel):
    """Configuration for the 5 composable diverse candidate generators."""

    wide_beam_size: int = 16
    wide_max_total_beams: int = 64
    wide_geom_beam_size: int = 8
    wide_geom_max_total_beams: int = 24
    per_seed_beam_size: int = 4
    per_seed_max_total_beams: int = 16
    eps_n_samples: int = 24
    eps_epsilon: float = 0.02
    eps_temperature: float = 0.9
    eps_seed: int = 42
    gloss_masked_beam_size: int = 6
    gloss_masked_max_total_beams: int = 24
    sense_alt_beam_size: int = 4
    sense_alt_max_total_beams: int = 16
    max_ambiguous_morphemes: int = 2
    max_sense_alt_branches: int = 3
    v4_beam_size: int = 8
    score_batch_size: int = 32
    enable_wide_beam: bool = True
    enable_per_seed: bool = True
    enable_eps_sample: bool = True
    enable_sense_branch: bool = True
    enable_v4_cross_gen: bool = True


# Ensemble component, not a product-level engine gate. PR 51
# (21a6c45327217274ee9877bd1c282a52e7ce764f) deletes bind_legacy_inference
# and the legacy_engine argument. S4's v4_beam generator still needs both:
# source serialization passes legacy_engine, and beam search plus v4
# cross-scoring bind this context. Do not drop v4_beam or these calls.
V4_GENERATOR_BINDS_LEGACY_INFERENCE = True


@dataclass(frozen=True)
class AmbiguousMorphemeSpec:
    """Data-driven ambiguity record for one content morpheme in a chunk."""

    morpheme_idx: int
    seq: int
    coptic_lemma: str
    coptic_pos: str
    default_gloss: str | None
    # Tuple of (greek_lemma, greek_pos, prob_g_given_c, norm_share)
    top_senses: tuple[tuple[str, str, float, float], ...]
    entropy_bits: float
    gloss_conflict: bool
    competing_top2: bool
    diffuse_polysemy: bool
    priority_score: float


@dataclass
class RawHypothesis:
    """One raw candidate returned by a single generator before pooling."""

    text: str
    token_ids: list[int] | None
    source_generator: str
    stage: str
    raw_score: float = 0.0


@dataclass
class ChunkPoolResult:
    """Pooled candidates plus per-generator timing and ambiguity diagnostics."""

    trace: ChunkTrace
    generator_timings: dict[str, float] = field(default_factory=dict)
    ambiguous_morphemes: list[AmbiguousMorphemeSpec] = field(default_factory=list)


def write_chunk_traces_jsonl(traces: Sequence[ChunkTrace], path: Path) -> None:
    """Write ``ChunkTrace`` records as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")


def load_chunk_traces_jsonl(path: Path) -> list[ChunkTrace]:
    """Read ``ChunkTrace`` records from a JSONL file."""
    out: list[ChunkTrace] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(ChunkTrace.model_validate_json(s))
    return out


def _build_banned_token_ids(
    tokenizer: BilingualTokenizer, device: torch.device
) -> tuple[set[int], Tensor]:
    """Precompute control-tag and Demotic token IDs banned from Greek decoding."""
    pad_id = tokenizer.pad_id
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    unk_id = tokenizer.unk_id
    banned: set[int] = {pad_id, bos_id}
    if unk_id >= 0:
        banned.add(unk_id)
    for tid in range(tokenizer.vocab_size):
        if tid in {pad_id, bos_id, eos_id, unk_id}:
            continue
        piece = tokenizer.id_to_piece(tid)
        if (piece.startswith("<") and not piece.startswith("<0x")) or any(
            ch in _DEMOTIC_CHARS for ch in piece
        ):
            banned.add(tid)
    banned_t = torch.tensor(sorted(banned), dtype=torch.long, device=device)
    return banned, banned_t


@torch.no_grad()
def _precompute_encoder_cache(
    models: Sequence[KoineSeq2SeqTransformer],
    src_ids: list[int],
    device: torch.device,
) -> EncodedCache:
    """Encode ``src_ids`` and precompute per-layer cross-attention K/V once."""
    src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
    encoded = [m.encode(src_t) for m in models]
    cross_kvs = [
        m.precompute_cross_kv(mem)
        for m, (mem, _spm) in zip(models, encoded, strict=True)
    ]
    return encoded, cross_kvs


def _combine_ensemble_log_probs(
    lp_list: list[Tensor],
    *,
    ensemble_mode: Literal["arith", "geom"] = "arith",
) -> Tensor:
    """Combine per-model log-probabilities via arithmetic mixture or geometric mean."""
    n_models = len(lp_list)
    if n_models == 1:
        return lp_list[0]
    stacked = torch.stack(lp_list, dim=0)
    if ensemble_mode == "geom":
        return stacked.mean(dim=0)
    return torch.logsumexp(stacked, dim=0) - math.log(n_models)


@torch.no_grad()
def kv_unconstrained_beam_search(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    beam_size: int,
    max_new_tokens: int,
    min_new_tokens: int = 1,
    len_alpha: float = 0.95,
    device: torch.device,
    ensemble_mode: Literal["arith", "geom"] = "arith",
    word_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    prefix_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    encoded_cache: EncodedCache | None = None,
    banned_cache: tuple[set[int], Tensor] | None = None,
) -> list[tuple[list[int], float]]:
    """KV-cached beam search supporting arithmetic or geometric ensemble averaging."""
    if not forward_models:
        return []
    encoded, cross_kvs = (
        encoded_cache
        if encoded_cache is not None
        else _precompute_encoder_cache(forward_models, src_ids, device)
    )
    banned_set, banned_t = (
        banned_cache
        if banned_cache is not None
        else _build_banned_token_ids(tokenizer, device)
    )
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in forward_models]
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    word_starts = tokenizer.word_start_flags()

    active: list[tuple[list[int], float]] = [([bos_id], 0.0)]
    finished: list[tuple[list[int], float]] = []

    for step in range(max_new_tokens):
        if not active:
            break
        seq_len = len(active[0][0])
        last_toks = torch.tensor(
            [seq[-1] for seq, _ in active], dtype=torch.long, device=device
        )
        lp_list: list[Tensor] = []
        step_kvs: list[list[tuple[Tensor, Tensor]]] = []
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(forward_models, encoded, cross_kvs, strict=True)
        ):
            logits, _hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        step_lp = _combine_ensemble_log_probs(lp_list, ensemble_mode=ensemble_mode)
        step_lp[:, banned_t] = -1e9

        top_vals, top_idx = torch.topk(
            step_lp, k=min(beam_size * 2, step_lp.size(-1)), dim=-1
        )
        top_vals_cpu = top_vals.cpu().tolist()
        top_idx_cpu = top_idx.cpu().tolist()

        next_cands: list[tuple[list[int], float, int]] = []
        for b_i, (seq, score) in enumerate(active):
            cur_w = (
                _last_word_tuple(seq, word_starts)
                if len(seq) > 1
                and (word_penalty_fn is not None or prefix_penalty_fn is not None)
                else ()
            )
            closed_w_pen = (
                word_penalty_fn(cur_w) if word_penalty_fn is not None and cur_w else 0.0
            )
            for val, tid in zip(top_vals_cpu[b_i], top_idx_cpu[b_i], strict=True):
                itid = int(tid)
                if itid in banned_set:
                    continue
                if itid != eos_id and has_local_loop_repeat(seq, itid):
                    continue
                if (
                    itid != eos_id
                    and not word_starts[itid]
                    and len(seq) > 1
                    and seq[-1] == itid
                ):
                    continue
                new_seq = [*seq, itid]
                if itid == eos_id:
                    if seq_len < min_new_tokens:
                        continue
                    new_score = score + closed_w_pen + float(val)
                    finished.append(
                        (new_seq, new_score / (max(seq_len, 1) ** len_alpha))
                    )
                else:
                    if word_starts[itid]:
                        w_pen = closed_w_pen + (
                            prefix_penalty_fn((itid,))
                            if prefix_penalty_fn is not None
                            else 0.0
                        )
                    else:
                        w_pen = (
                            prefix_penalty_fn((*cur_w, itid))
                            if prefix_penalty_fn is not None
                            else 0.0
                        )
                    next_cands.append((new_seq, score + w_pen + float(val), b_i))

        next_cands.sort(
            key=lambda item: item[1] / (max(len(item[0]) - 1, 1) ** len_alpha),
            reverse=True,
        )
        kept = next_cands[:beam_size]
        if kept:
            parent_idx_t = torch.tensor(
                [item[2] for item in kept], dtype=torch.long, device=device
            )
            past_kvs = [
                [
                    (k.index_select(0, parent_idx_t), v.index_select(0, parent_idx_t))
                    for k, v in pkv
                ]
                for pkv in step_kvs
            ]
        else:
            past_kvs = [None for _ in forward_models]
        active = [(s, sc) for s, sc, _ in kept]
        if len(finished) >= beam_size * 2:
            best_fin = max(sc for _, sc in finished)
            best_act = (
                max(sc / (max(len(s) - 1, 1) ** len_alpha) for s, sc in active)
                if active
                else -1e9
            )
            if best_act < best_fin - 0.5:
                break

    for seq, sc in active:
        finished.append(([*seq, eos_id], sc / (max(len(seq), 1) ** len_alpha)))

    finished.sort(key=lambda item: item[1], reverse=True)
    dedup: list[tuple[list[int], float]] = []
    seen: set[tuple[int, ...]] = set()
    for seq, sc in finished:
        key = tuple(seq)
        if key not in seen:
            seen.add(key)
            dedup.append((seq, sc))
        if len(dedup) >= beam_size:
            break
    return dedup


@torch.no_grad()
def kv_constrained_beam_search(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    constraints: Sequence[ConstraintTrie],
    beam_size: int,
    max_new_tokens: int,
    min_new_tokens: int = 1,
    len_alpha: float = 0.95,
    device: torch.device,
    max_total_beams: int = 24,
    est_tgt_len: int | None = None,
    ensemble_mode: Literal["arith", "geom"] = "arith",
    word_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    prefix_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    encoded_cache: EncodedCache | None = None,
    banned_cache: tuple[set[int], Tensor] | None = None,
) -> list[tuple[list[int], float]]:
    """Banked lexically-constrained KV-cached beam with arith/geom ensemble mode."""
    if not constraints:
        return kv_unconstrained_beam_search(
            forward_models=forward_models,
            tokenizer=tokenizer,
            src_ids=src_ids,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            len_alpha=len_alpha,
            device=device,
            ensemble_mode=ensemble_mode,
            word_penalty_fn=word_penalty_fn,
            prefix_penalty_fn=prefix_penalty_fn,
            encoded_cache=encoded_cache,
            banned_cache=banned_cache,
        )
    if ensemble_mode == "arith" and encoded_cache is None:
        return constrained_ensemble_beam_search(
            forward_models=forward_models,
            tokenizer=tokenizer,
            src_ids=src_ids,
            constraints=constraints,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            len_alpha=len_alpha,
            device=device,
            max_total_beams=max_total_beams,
            est_tgt_len=est_tgt_len,
            word_penalty_fn=word_penalty_fn,
            prefix_penalty_fn=prefix_penalty_fn,
        )

    n_c = len(constraints)
    full_mask = (1 << n_c) - 1
    word_starts = tokenizer.word_start_flags()
    encoded, cross_kvs = (
        encoded_cache
        if encoded_cache is not None
        else _precompute_encoder_cache(forward_models, src_ids, device)
    )
    banned_set, banned_t = (
        banned_cache
        if banned_cache is not None
        else _build_banned_token_ids(tokenizer, device)
    )
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in forward_models]
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id

    active: list[tuple[list[int], float, int, int, int]] = [([bos_id], 0.0, 0, -1, 0)]
    finished_by_bank: dict[int, list[tuple[list[int], float]]] = defaultdict(list)

    def _norm(raw_sc: float, length: int) -> float:
        return raw_sc / (max(length, 1) ** len_alpha)

    tgt_len_est = (
        est_tgt_len if est_tgt_len is not None else max(min_new_tokens * 2, 10)
    )

    def _in_force_window(c_idx: int, cur_step: int) -> bool:
        ct = constraints[c_idx]
        lo = ct.min_step
        if legacy_inference() and lo == 0 and ct.rel_pos >= 0.08:
            lo = max(2, int((ct.rel_pos - 0.16) * tgt_len_est) - 1)
        if cur_step < lo:
            return False
        if ct.max_step is not None and cur_step > ct.max_step:
            return False
        return True

    for step in range(max_new_tokens):
        if not active:
            break
        seq_len = len(active[0][0])
        last_toks = torch.tensor(
            [item[0][-1] for item in active], dtype=torch.long, device=device
        )
        lp_list: list[Tensor] = []
        step_kvs: list[list[tuple[Tensor, Tensor]]] = []
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(forward_models, encoded, cross_kvs, strict=True)
        ):
            logits, _hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        step_lp = _combine_ensemble_log_probs(lp_list, ensemble_mode=ensemble_mode)
        step_lp[:, banned_t] = -1e9

        top_k = min(beam_size * 2, step_lp.size(-1))
        top_vals, top_idx = torch.topk(step_lp, k=top_k, dim=-1)
        top_vals_cpu = top_vals.cpu().tolist()
        top_idx_cpu = top_idx.cpu().tolist()
        step_lp_cpu = step_lp.cpu()

        next_free: dict[int, list[tuple[list[int], float, int, int, int, int]]] = (
            defaultdict(list)
        )
        next_inprog: dict[int, list[tuple[list[int], float, int, int, int, int]]] = (
            defaultdict(list)
        )
        rem_steps = max_new_tokens - step

        for b_i, (seq, score, mask, act_c, act_node) in enumerate(active):
            row_lp = step_lp_cpu[b_i]
            if act_c >= 0:
                ct = constraints[act_c]
                if act_node in ct.terminals:
                    if (
                        ct.min_count <= 1
                        or _count_trie_words(seq, ct.token_tuples, word_starts)
                        >= ct.min_count
                    ):
                        done_mask = mask | (1 << act_c)
                    else:
                        done_mask = mask
                    done_bank = done_mask.bit_count()
                    for val, tid in zip(
                        top_vals_cpu[b_i], top_idx_cpu[b_i], strict=True
                    ):
                        itid = int(tid)
                        if itid in banned_set:
                            continue
                        if itid == eos_id:
                            if seq_len >= min_new_tokens:
                                fin_bk = _verified_bank(
                                    seq, done_mask, constraints, word_starts
                                )
                                finished_by_bank[fin_bk].append(
                                    ([*seq, eos_id], _norm(score + float(val), seq_len))
                                )
                            continue
                        if not word_starts[itid] or has_local_loop_repeat(seq, itid):
                            continue
                        next_free[done_bank].append(
                            ([*seq, itid], score + float(val), done_mask, -1, 0, b_i)
                        )
                    if done_mask != full_mask and rem_steps >= 2:
                        for c_j in range(n_c):
                            if (done_mask & (1 << c_j)) or not _in_force_window(
                                c_j, step
                            ):
                                continue
                            roots = constraints[c_j].root_children
                            scored_roots = sorted(
                                (
                                    (float(row_lp[rt]), rt, nxt)
                                    for rt, nxt in roots.items()
                                ),
                                key=lambda x: -x[0],
                            )[:3]
                            for r_lp, rt, nxt_n in scored_roots:
                                if has_local_loop_repeat(seq, rt):
                                    continue
                                next_inprog[done_bank].append(
                                    (
                                        [*seq, rt],
                                        score + r_lp,
                                        done_mask,
                                        c_j,
                                        nxt_n,
                                        b_i,
                                    )
                                )
                child_map = ct.edges.get(act_node, {})
                if child_map:
                    bank_k = mask.bit_count()
                    scored_ch = sorted(
                        ((float(row_lp[t]), t, nxt) for t, nxt in child_map.items()),
                        key=lambda x: -x[0],
                    )[:4]
                    for c_lp, tid, nxt_n in scored_ch:
                        if has_local_loop_repeat(seq, tid):
                            continue
                        next_inprog[bank_k].append(
                            ([*seq, tid], score + c_lp, mask, act_c, nxt_n, b_i)
                        )
                continue

            cur_w = (
                _last_word_tuple(seq, word_starts)
                if len(seq) > 1
                and (word_penalty_fn is not None or prefix_penalty_fn is not None)
                else ()
            )
            closed_w_pen = (
                word_penalty_fn(cur_w) if word_penalty_fn is not None and cur_w else 0.0
            )
            for val, tid in zip(top_vals_cpu[b_i], top_idx_cpu[b_i], strict=True):
                itid = int(tid)
                if itid in banned_set:
                    continue
                if itid == eos_id:
                    if seq_len < min_new_tokens:
                        continue
                    end_mask = _apply_passive_match(
                        seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                    )
                    end_bank = _verified_bank(seq, end_mask, constraints, word_starts)
                    finished_by_bank[end_bank].append(
                        (
                            [*seq, eos_id],
                            _norm(score + closed_w_pen + float(val), seq_len),
                        )
                    )
                    continue
                if has_local_loop_repeat(seq, itid):
                    continue
                if not word_starts[itid] and len(seq) > 1 and seq[-1] == itid:
                    continue
                if word_starts[itid]:
                    w_pen = closed_w_pen + (
                        prefix_penalty_fn((itid,))
                        if prefix_penalty_fn is not None
                        else 0.0
                    )
                else:
                    w_pen = (
                        prefix_penalty_fn((*cur_w, itid))
                        if prefix_penalty_fn is not None
                        else 0.0
                    )
                new_mask = (
                    _apply_passive_match(
                        seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                    )
                    if word_starts[itid]
                    else mask
                )
                next_free[new_mask.bit_count()].append(
                    ([*seq, itid], score + w_pen + float(val), new_mask, -1, 0, b_i)
                )

            if mask != full_mask and rem_steps >= 2:
                closed_mask = _apply_passive_match(
                    seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
                )
                closed_bank = closed_mask.bit_count()
                for c_j in range(n_c):
                    if (closed_mask & (1 << c_j)) or not _in_force_window(c_j, step):
                        continue
                    roots = constraints[c_j].root_children
                    scored_roots = sorted(
                        ((float(row_lp[rt]), rt, nxt) for rt, nxt in roots.items()),
                        key=lambda x: -x[0],
                    )[:4]
                    for r_lp, rt, nxt_n in scored_roots:
                        if has_local_loop_repeat(seq, rt):
                            continue
                        next_inprog[closed_bank].append(
                            (
                                [*seq, rt],
                                score + closed_w_pen + r_lp,
                                closed_mask,
                                c_j,
                                nxt_n,
                                b_i,
                            )
                        )

        new_active_p: list[tuple[list[int], float, int, int, int, int]] = []
        seen_states: set[tuple[tuple[int, ...], int, int, int]] = set()

        def _push(
            cands: list[tuple[list[int], float, int, int, int, int]],
            limit: int,
            dest: list[tuple[list[int], float, int, int, int, int]],
            seen: set[tuple[tuple[int, ...], int, int, int]],
            *,
            max_per_parent: int = 2,
        ) -> None:
            cands.sort(key=lambda item: _norm(item[1], len(item[0]) - 1), reverse=True)
            parent_counts: dict[tuple[int, ...], int] = defaultdict(int)
            added = 0
            overflow: list[tuple[list[int], float, int, int, int, int]] = []
            for item in cands:
                st_key = (tuple(item[0]), item[2], item[3], item[4])
                if st_key in seen:
                    continue
                p_key = tuple(item[0][:-1])
                if parent_counts[p_key] >= max_per_parent:
                    overflow.append(item)
                    continue
                parent_counts[p_key] += 1
                seen.add(st_key)
                dest.append(item)
                added += 1
                if added >= limit:
                    return
            for item in overflow:
                if added >= limit:
                    return
                st_key = (tuple(item[0]), item[2], item[3], item[4])
                if st_key in seen:
                    continue
                seen.add(st_key)
                dest.append(item)
                added += 1

        eff_max_beams = max(max_total_beams, beam_size * 3)
        populated_bks = sorted(
            {bk for bk, v in next_free.items() if v}
            | {bk for bk, v in next_inprog.items() if v},
            reverse=True,
        )
        n_pop = max(len(populated_bks), 1)
        base_quota = max(3, max_total_beams // max(n_c + 2, 2))
        free_quota = max(2, min(base_quota, eff_max_beams // max(min(n_pop, 8) + 1, 2)))
        inprog_quota = 2
        for bk in populated_bks:
            if len(new_active_p) >= eff_max_beams and bk not in {0, n_c}:
                continue
            rem_budget = max(2, eff_max_beams - len(new_active_p))
            lim = min(
                rem_budget,
                max(free_quota, beam_size // 2) if bk in {0, n_c} else free_quota,
            )
            if next_free.get(bk):
                _push(next_free[bk], lim, new_active_p, seen_states, max_per_parent=2)
            if bk < n_c and next_inprog.get(bk):
                ip_lim = min(inprog_quota, max(2, eff_max_beams - len(new_active_p)))
                _push(
                    next_inprog[bk],
                    ip_lim,
                    new_active_p,
                    seen_states,
                    max_per_parent=2,
                )

        if new_active_p:
            parent_idx_t = torch.tensor(
                [item[5] for item in new_active_p], dtype=torch.long, device=device
            )
            past_kvs = [
                [
                    (k.index_select(0, parent_idx_t), v.index_select(0, parent_idx_t))
                    for k, v in pkv
                ]
                for pkv in step_kvs
            ]
        else:
            past_kvs = [None for _ in forward_models]
        active = [(s, sc, mk, ac, an) for s, sc, mk, ac, an, _ in new_active_p]

        full_fin = finished_by_bank.get(n_c, [])
        if len(full_fin) >= beam_size * 2:
            best_fin = max(sc for _, sc in full_fin)
            best_act = (
                max(_norm(sc, len(s) - 1) for s, sc, _, _, _ in active)
                if active
                else -1e9
            )
            if best_act < best_fin - 0.5:
                break
        if n_c >= 8 and step >= max(min_new_tokens + 20, int(tgt_len_est * 1.65) + 20):
            top_fin_bk = max(
                (bk for bk, hyps_bk in finished_by_bank.items() if hyps_bk),
                default=-1,
            )
            if top_fin_bk >= 0 and len(finished_by_bank[top_fin_bk]) >= beam_size * 2:
                has_hl_ok = any(
                    satisfies_hard_loans(seq, constraints, word_starts, eos_id=eos_id)
                    for seq, _ in finished_by_bank[top_fin_bk]
                )
                if has_hl_ok:
                    best_fin = max(sc for _, sc in finished_by_bank[top_fin_bk])
                    best_act = (
                        max(_norm(sc, len(s) - 1) for s, sc, _, _, _ in active)
                        if active
                        else -1e9
                    )
                    if best_act < best_fin - 0.35:
                        break

    for seq, sc, mask, act_c, act_node in active:
        if act_c >= 0 and act_node in constraints[act_c].terminals:
            end_mask = mask | (1 << act_c)
        elif act_c == -1:
            end_mask = _apply_passive_match(
                seq, mask, constraints, word_starts, est_tgt_len=tgt_len_est
            )
        else:
            continue
        fin_bk = _verified_bank(seq, end_mask, constraints, word_starts)
        finished_by_bank[fin_bk].append(([*seq, eos_id], _norm(sc, len(seq))))

    return select_constrained_hypotheses(
        finished_by_bank,
        constraints,
        word_starts,
        beam_size=beam_size,
        eos_id=eos_id,
        n_constraints=n_c,
    )


@torch.no_grad()
def epsilon_sample_ensemble(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    n_samples: int = 24,
    epsilon: float = 0.02,
    temperature: float = 0.9,
    seed: int = 42,
    max_new_tokens: int = 96,
    min_new_tokens: int = 1,
    len_alpha: float = 0.95,
    device: torch.device,
    encoded_cache: EncodedCache | None = None,
    banned_cache: tuple[set[int], Tensor] | None = None,
) -> list[tuple[list[int], float, int]]:
    """Deterministic batched KV-cached Hewitt et al. (2022) epsilon sampling.

    Decodes all ``n_samples`` hypotheses in a single batched KV-cached pass,
    shrinking the active batch whenever samples hit EOS, while filtering banned
    tokens and local repetition loops.

    Returns unique ``(token_ids, norm_log_prob, sample_count)`` sorted by
    ``(sample_count, norm_log_prob)`` descending.
    """
    if not forward_models or n_samples <= 0:
        return []
    encoded, cross_kvs = (
        encoded_cache
        if encoded_cache is not None
        else _precompute_encoder_cache(forward_models, src_ids, device)
    )
    banned_set, banned_t = (
        banned_cache
        if banned_cache is not None
        else _build_banned_token_ids(tokenizer, device)
    )
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    word_starts = tokenizer.word_start_flags()
    eff_temp = max(float(temperature), 1e-4)
    eff_eps = max(float(epsilon), 0.0)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    seqs: list[list[int]] = [[bos_id] for _ in range(n_samples)]
    scores: list[float] = [0.0 for _ in range(n_samples)]
    active_ids: list[int] = list(range(n_samples))
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in forward_models]

    for step in range(max_new_tokens):
        if not active_ids:
            break
        last_toks = torch.tensor(
            [seqs[i][-1] for i in active_ids], dtype=torch.long, device=device
        )
        lp_list: list[Tensor] = []
        step_kvs: list[list[tuple[Tensor, Tensor]]] = []
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(forward_models, encoded, cross_kvs, strict=True)
        ):
            logits, _hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        step_lp = _combine_ensemble_log_probs(lp_list, ensemble_mode="arith")
        step_lp[:, banned_t] = -1e9
        if step + 1 < min_new_tokens:
            step_lp[:, eos_id] = -1e9

        scaled_probs = F.softmax(step_lp / eff_temp, dim=-1).cpu()
        step_lp_cpu = step_lp.cpu()

        still_active_local: list[int] = []
        next_active_ids: list[int] = []

        for local_i, sample_i in enumerate(active_ids):
            seq = seqs[sample_i]
            probs_row = scaled_probs[local_i]
            lp_row = step_lp_cpu[local_i]

            # Gather indices surviving epsilon threshold (fallback to top-8 if empty)
            cand_idx_t = torch.nonzero(probs_row >= eff_eps, as_tuple=False).squeeze(-1)
            if cand_idx_t.numel() == 0:
                _, cand_idx_t = torch.topk(probs_row, k=min(8, probs_row.numel()))
            cand_ids = [int(t) for t in cand_idx_t.tolist()]

            # Filter banned tokens, non-word-start immediate repeats, and local loops
            valid_ids: list[int] = []
            for tid in cand_ids:
                if tid in banned_set:
                    continue
                if tid == eos_id and step + 1 < min_new_tokens:
                    continue
                if tid != eos_id:
                    if not word_starts[tid] and len(seq) > 1 and seq[-1] == tid:
                        continue
                    if has_local_loop_repeat(seq, tid):
                        continue
                valid_ids.append(tid)

            if not valid_ids:
                # Fall back to highest-probability legal non-loop token
                _, fb_idx = torch.topk(lp_row, k=min(32, lp_row.numel()))
                for tid in (int(t) for t in fb_idx.tolist()):
                    if tid in banned_set:
                        continue
                    if tid == eos_id and step + 1 < min_new_tokens:
                        continue
                    if tid != eos_id and (
                        (not word_starts[tid] and len(seq) > 1 and seq[-1] == tid)
                        or has_local_loop_repeat(seq, tid)
                    ):
                        continue
                    valid_ids.append(tid)
                    break

            if not valid_ids:
                chosen = eos_id
            elif len(valid_ids) == 1:
                chosen = valid_ids[0]
            else:
                sel_probs = probs_row[valid_ids]
                p_sum = float(sel_probs.sum().item())
                if p_sum <= 0.0 or not math.isfinite(p_sum):
                    chosen = valid_ids[0]
                else:
                    norm_p = sel_probs / p_sum
                    draw = int(
                        torch.multinomial(norm_p, num_samples=1, generator=gen).item()
                    )
                    chosen = valid_ids[draw]

            seq.append(chosen)
            scores[sample_i] += float(lp_row[chosen].item())
            if chosen != eos_id:
                still_active_local.append(local_i)
                next_active_ids.append(sample_i)

        if still_active_local:
            if len(still_active_local) == len(active_ids):
                past_kvs = list(step_kvs)
            else:
                keep_t = torch.tensor(
                    still_active_local, dtype=torch.long, device=device
                )
                past_kvs = [
                    [
                        (k.index_select(0, keep_t), v.index_select(0, keep_t))
                        for k, v in pkv
                    ]
                    for pkv in step_kvs
                ]
        else:
            past_kvs = [None for _ in forward_models]
        active_ids = next_active_ids

    # Close any sample that hit max_new_tokens without EOS
    counts: Counter[tuple[int, ...]] = Counter()
    best_score: dict[tuple[int, ...], float] = {}
    for seq, raw_sc in zip(seqs, scores, strict=True):
        if seq[-1] != eos_id:
            seq = [*seq, eos_id]
        key = tuple(seq)
        norm_sc = raw_sc / (max(len(seq) - 1, 1) ** len_alpha)
        counts[key] += 1
        if key not in best_score or norm_sc > best_score[key]:
            best_score[key] = norm_sc

    out = [(list(k), best_score[k], cnt) for k, cnt in counts.items()]
    out.sort(key=lambda item: (item[2], item[1]), reverse=True)
    return out


def detect_ambiguous_morphemes(
    morphemes: Sequence[CopticMorpheme],
    *,
    lexical_model: LexicalTranslationModel | None,
    ccl_lexicon: CclLexicon | None,
    native_gloss_hints: Mapping[str, str] | None,
    base_serialized_text: str,
    char_spans: Sequence[tuple[int, int, int]],
    max_morphemes: int = 2,
    min_alt_prob: float = 0.14,
    min_alt_ratio: float = 0.33,
    min_diffuse_entropy: float = 1.35,
) -> list[AmbiguousMorphemeSpec]:
    """Strictly data-driven polysemy/homograph detector from eflomal + gloss hints.

    Flags content morphemes (excluding explicit Greek loanwords) where:
      1. ``native_gloss_hints`` emitted a static ``<GLOSS>`` disagreeing with
         ``LexicalTranslationModel``'s highest-probability content lemma
         (``p1 >= min_alt_prob``), OR
      2. ``LexicalTranslationModel`` has competing top-2 compatible content
         lemmas with ``p2 >= min_alt_prob`` and ``p2 / p1 >= min_alt_ratio``, OR
      3. ``LexicalTranslationModel`` has high-entropy diffuse polysemy
         (``H >= min_diffuse_entropy`` bits, normalized 2nd share ``>= 0.20``,
         raw ``p2 >= 0.05``, and ``p2 / p1 >= 0.35``).
    """
    if lexical_model is None or max_morphemes <= 0:
        return []
    span_by_seq: dict[int, tuple[int, int]] = {
        sq: (st, en) for sq, st, en in char_spans
    }
    flagged: list[AmbiguousMorphemeSpec] = []

    for m_idx, m in enumerate(morphemes):
        if m.pos not in CONTENT_COPTIC_POS:
            continue
        if is_grammaticalized_prep_noun(morphemes, m_idx):
            continue
        if resolve_morpheme_loan_hint(m, ccl_lexicon, legacy=False):
            continue
        norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
        lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
        key_lem = lem_s or norm_s
        if not key_lem or len(key_lem) < 2:
            continue

        raw_hits = lexical_model.lookup(
            coptic_lemma=key_lem,
            coptic_pos=m.pos,
            coptic_norm=norm_s,
            lang=m.lang,
            ccl_lexicon=None,
        )
        compat = _COMPAT_GREEK_POS.get(m.pos, _CONTENT_GREEK_POS)
        dedup: dict[str, tuple[str, str, float]] = {}
        for lc in raw_hits:
            if lc.greek_pos not in compat:
                continue
            if m.pos != "NPROP" and (
                lc.greek_pos == "NPROP"
                or (lc.greek_lemma and lc.greek_lemma[0].isupper())
            ):
                continue
            if (lc.count_nt + lc.count_ot) < 2.0 or lc.prob_g_given_c < 0.04:
                continue
            bk = _strip_bare(lc.greek_lemma)
            if not bk:
                continue
            if bk not in dedup or lc.prob_g_given_c > dedup[bk][2]:
                dedup[bk] = (lc.greek_lemma, lc.greek_pos, float(lc.prob_g_given_c))

        ranked = sorted(dedup.values(), key=lambda item: -item[2])
        if not ranked:
            continue

        default_gloss: str | None = None
        if m.seq in span_by_seq:
            st, en = span_by_seq[m.seq]
            seg = base_serialized_text[st:en]
            if "<GLOSS> " in seg:
                default_gloss = seg.split("<GLOSS> ", 1)[1].strip() or None
        elif native_gloss_hints:
            c_pos_key = (
                "VS"
                if m.pos == "VSTAT"
                else "N"
                if m.pos == "NPROP"
                else "V"
                if m.pos in {"VBD", "VIMP"}
                else m.pos
            )
            default_gloss = native_gloss_hints.get(f"{key_lem}|{c_pos_key}")

        top5 = ranked[:5]
        tot_p = sum(item[2] for item in top5)
        if tot_p <= 0.0:
            continue
        norm_senses = tuple(
            (lem, gpos, round(pgc, 4), round(pgc / tot_p, 4)) for lem, gpos, pgc in top5
        )
        entropy = -sum(q * math.log2(q) for _, _, _, q in norm_senses if q > 0.0)
        p1 = norm_senses[0][2]
        p2 = norm_senses[1][2] if len(norm_senses) >= 2 else 0.0
        q2 = norm_senses[1][3] if len(norm_senses) >= 2 else 0.0
        ratio = p2 / max(p1, 1e-6)

        gloss_conflict = bool(
            default_gloss is not None
            and _strip_bare(default_gloss) != _strip_bare(norm_senses[0][0])
            and p1 >= min_alt_prob
        )
        competing_top2 = (
            len(norm_senses) >= 2 and p2 >= min_alt_prob and ratio >= min_alt_ratio
        )
        diffuse_polysemy = (
            len(norm_senses) >= 2
            and entropy >= min_diffuse_entropy
            and q2 >= 0.20
            and p2 >= 0.05
            and ratio >= 0.35
        )

        if gloss_conflict or competing_top2 or diffuse_polysemy:
            priority = (2.0 if gloss_conflict else 0.0) + entropy * ratio
            flagged.append(
                AmbiguousMorphemeSpec(
                    morpheme_idx=m_idx,
                    seq=m.seq,
                    coptic_lemma=key_lem,
                    coptic_pos=m.pos,
                    default_gloss=default_gloss,
                    top_senses=norm_senses,
                    entropy_bits=round(entropy, 4),
                    gloss_conflict=gloss_conflict,
                    competing_top2=competing_top2,
                    diffuse_polysemy=diffuse_polysemy,
                    priority_score=round(priority, 4),
                )
            )

    flagged.sort(key=lambda item: (-item.priority_score, item.morpheme_idx))
    return flagged[:max_morphemes]


def build_counterfactual_gloss_source(
    base_serialized_text: str,
    char_spans: Sequence[tuple[int, int, int]],
    *,
    target_seq: int,
    alt_gloss: str | None,
) -> str:
    """Substitute, insert, or remove a single inline ``<GLOSS>`` on ``target_seq``.

    Preserves ``serialize_coptic_morphemes`` format identically for every other
    morpheme and never modifies ``<LOAN>`` segments.
    """
    for sq, st, en in char_spans:
        if sq != target_seq:
            continue
        seg = base_serialized_text[st:en]
        if "<LOAN>" in seg:
            return base_serialized_text
        base_seg = seg.split("<GLOSS>")[0].rstrip() if "<GLOSS>" in seg else seg
        if alt_gloss:
            new_seg = f"{base_seg} <GLOSS> {alt_gloss}"
        else:
            new_seg = base_seg
        return base_serialized_text[:st] + new_seg + base_serialized_text[en:]
    return base_serialized_text


class DiverseCandidatePooler:
    """Zero-retrain 5-generator diverse candidate pooler + cross-scorer."""

    def __init__(
        self,
        *,
        v5_decoder: NeuralKoineDecoder,
        v4_decoder: NeuralKoineDecoder | None = None,
        config: DiversePoolConfig | None = None,
    ) -> None:
        self.v5 = v5_decoder
        self.v4 = v4_decoder
        self.config = config or DiversePoolConfig()
        self._v5_banned = _build_banned_token_ids(self.v5.tokenizer, self.v5.device)
        self._v4_banned = (
            _build_banned_token_ids(self.v4.tokenizer, self.v4.device)
            if self.v4 is not None
            else None
        )

    @classmethod
    def from_model_dirs(
        cls,
        *,
        v5_dir: Path,
        v4_dir: Path | None = None,
        device: str | torch.device = "auto",
        config: DiversePoolConfig | None = None,
    ) -> DiverseCandidatePooler:
        """Load frozen ``model-v5`` and optional ``model-v4`` onto a safe device."""
        safe_dev = resolve_safe_torch_device(device)
        dev_str = str(safe_dev)
        v5_dec = NeuralKoineDecoder.from_model_dir(
            v5_dir, device=dev_str, enable_s4=False
        )
        v4_dec = (
            NeuralKoineDecoder.from_model_dir(v4_dir, device=dev_str, enable_s4=False)
            if v4_dir is not None and v4_dir.is_dir()
            else None
        )
        return cls(v5_decoder=v5_dec, v4_decoder=v4_dec, config=config)

    def _serialize_v5_chunk(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        domain_tag: str = "<DOM_NT>",
        drop_glosses: bool = False,
    ) -> tuple[str, list[tuple[int, int, int]]]:
        return serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=self.v5.ccl_lexicon,
            domain_tag=domain_tag,
            v1_draft=None,
            greekify=self.v5._greekify,
            unaccented_hints=self.v5._unaccented,
            native_gloss_hints=None if drop_glosses else self.v5.native_gloss_hints,
            target_tag=self.v5._tgt_grc_tag,
            canonicalize_preps=self.v5._canonicalize_preps,
            explicit_morph_cues=self.v5._explicit_morph_cues,
            decompose_compounds=self.v5._decompose_compounds,
            known_coptic_lemmas=self.v5._known_coptic_lemmas or None,
            legacy_engine=False,
        )

    def _serialize_v5_coptic_only(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        domain_tag: str = "<DOM_NT>",
    ) -> str:
        coptic_only, _ = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=None if self.v5._reverse_pure_coptic else self.v5.ccl_lexicon,
            domain_tag=domain_tag,
            greekify=self.v5._greekify,
            unaccented_hints=self.v5._unaccented,
            native_gloss_hints=(
                None if self.v5._reverse_pure_coptic else self.v5.native_gloss_hints
            ),
            canonicalize_preps=self.v5._canonicalize_preps,
            explicit_morph_cues=self.v5._explicit_morph_cues,
            decompose_compounds=self.v5._decompose_compounds,
            known_coptic_lemmas=self.v5._known_coptic_lemmas or None,
            legacy_engine=False,
        )
        return coptic_only

    def _decode_seq_to_clean_greek(
        self,
        decoder: NeuralKoineDecoder,
        seq: Sequence[int],
    ) -> str:
        raw = decoder._norm_model_greek(decoder.tokenizer.decode(list(seq)))
        if not raw:
            return ""
        restored = normalize_greek_target(decoder._restore_surface_sentence(raw))
        if not restored or any(ch in _DEMOTIC_CHARS for ch in restored):
            return ""
        return restored

    def _chunk_len_bounds(
        self, morphemes: Sequence[CopticMorpheme]
    ) -> tuple[int, int, int]:
        n_non_punct = sum(1 for m in morphemes if m.pos != "PUNCT")
        min_new = max(2, int(n_non_punct * 0.45)) if n_non_punct >= 5 else 1
        max_new = min(135, max(24, int(len(morphemes) * 1.85) + 18))
        est_tgt = max(int(n_non_punct * 0.85), 8)
        return min_new, max_new, est_tgt

    # ------------------------------------------------------------------
    # Generator 1: v5_wide_beam (arith beam=16/64 + geom mean)
    # ------------------------------------------------------------------
    def generate_v5_wide_beam(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        src_ids: list[int],
        constraints: Sequence[ConstraintTrie],
        word_pen_fn: Callable[[tuple[int, ...]], float] | None,
        prefix_pen_fn: Callable[[tuple[int, ...]], float] | None,
        encoded_cache: EncodedCache,
    ) -> list[RawHypothesis]:
        """Wide KV-cached arithmetic (beam=16) + geometric-mean ensemble search."""
        cfg = self.config
        min_new, max_new, est_tgt = self._chunk_len_bounds(morphemes)
        out: list[RawHypothesis] = []

        arith_hyps = kv_constrained_beam_search(
            forward_models=self.v5.forward_models,
            tokenizer=self.v5.tokenizer,
            src_ids=src_ids,
            constraints=constraints,
            beam_size=cfg.wide_beam_size,
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            len_alpha=self.v5.weights.len_alpha,
            device=self.v5.device,
            max_total_beams=cfg.wide_max_total_beams,
            est_tgt_len=est_tgt,
            ensemble_mode="arith",
            word_penalty_fn=word_pen_fn,
            prefix_penalty_fn=prefix_pen_fn,
            encoded_cache=encoded_cache,
            banned_cache=self._v5_banned,
        )
        for seq, sc in arith_hyps:
            txt = self._decode_seq_to_clean_greek(self.v5, seq)
            if txt:
                out.append(
                    RawHypothesis(
                        text=txt,
                        token_ids=list(seq),
                        source_generator="v5_wide_beam",
                        stage="wide_arith",
                        raw_score=float(sc),
                    )
                )

        if len(self.v5.forward_models) > 1 and cfg.wide_geom_beam_size > 0:
            geom_hyps = kv_constrained_beam_search(
                forward_models=self.v5.forward_models,
                tokenizer=self.v5.tokenizer,
                src_ids=src_ids,
                constraints=constraints,
                beam_size=cfg.wide_geom_beam_size,
                max_new_tokens=max_new,
                min_new_tokens=min_new,
                len_alpha=self.v5.weights.len_alpha,
                device=self.v5.device,
                max_total_beams=cfg.wide_geom_max_total_beams,
                est_tgt_len=est_tgt,
                ensemble_mode="geom",
                word_penalty_fn=word_pen_fn,
                prefix_penalty_fn=prefix_pen_fn,
                encoded_cache=encoded_cache,
                banned_cache=self._v5_banned,
            )
            for seq, sc in geom_hyps:
                txt = self._decode_seq_to_clean_greek(self.v5, seq)
                if txt:
                    out.append(
                        RawHypothesis(
                            text=txt,
                            token_ids=list(seq),
                            source_generator="v5_wide_beam",
                            stage="wide_geom",
                            raw_score=float(sc),
                        )
                    )
        return out

    # ------------------------------------------------------------------
    # Generator 2: v5_per_seed (independent beam=4 per forward seed)
    # ------------------------------------------------------------------
    def generate_v5_per_seed(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        src_ids: list[int],
        constraints: Sequence[ConstraintTrie],
        word_pen_fn: Callable[[tuple[int, ...]], float] | None,
        prefix_pen_fn: Callable[[tuple[int, ...]], float] | None,
        encoded_cache: EncodedCache,
    ) -> list[RawHypothesis]:
        """Run fast KV-cached beam independently on each ``model-v5`` seed."""
        cfg = self.config
        min_new, max_new, est_tgt = self._chunk_len_bounds(morphemes)
        enc_list, ckv_list = encoded_cache
        out: list[RawHypothesis] = []
        for s_idx, model in enumerate(self.v5.forward_models):
            single_cache: EncodedCache = ([enc_list[s_idx]], [ckv_list[s_idx]])
            hyps = kv_constrained_beam_search(
                forward_models=[model],
                tokenizer=self.v5.tokenizer,
                src_ids=src_ids,
                constraints=constraints,
                beam_size=cfg.per_seed_beam_size,
                max_new_tokens=max_new,
                min_new_tokens=min_new,
                len_alpha=self.v5.weights.len_alpha,
                device=self.v5.device,
                max_total_beams=cfg.per_seed_max_total_beams,
                est_tgt_len=est_tgt,
                ensemble_mode="arith",
                word_penalty_fn=word_pen_fn,
                prefix_penalty_fn=prefix_pen_fn,
                encoded_cache=single_cache,
                banned_cache=self._v5_banned,
            )
            for seq, sc in hyps:
                txt = self._decode_seq_to_clean_greek(self.v5, seq)
                if txt:
                    out.append(
                        RawHypothesis(
                            text=txt,
                            token_ids=list(seq),
                            source_generator="v5_per_seed",
                            stage=f"seed_{s_idx}",
                            raw_score=float(sc),
                        )
                    )
        return out

    # ------------------------------------------------------------------
    # Generator 3: v5_eps_sample (batched KV-cached epsilon sampling)
    # ------------------------------------------------------------------
    def generate_v5_eps_sample(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        src_ids: list[int],
        encoded_cache: EncodedCache,
    ) -> tuple[list[RawHypothesis], dict[str, float]]:
        """Run deterministic batched epsilon sampling over the 5-seed ensemble."""
        cfg = self.config
        min_new, max_new, _est_tgt = self._chunk_len_bounds(morphemes)
        samples = epsilon_sample_ensemble(
            forward_models=self.v5.forward_models,
            tokenizer=self.v5.tokenizer,
            src_ids=src_ids,
            n_samples=cfg.eps_n_samples,
            epsilon=cfg.eps_epsilon,
            temperature=cfg.eps_temperature,
            seed=cfg.eps_seed,
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            len_alpha=self.v5.weights.len_alpha,
            device=self.v5.device,
            encoded_cache=encoded_cache,
            banned_cache=self._v5_banned,
        )
        out: list[RawHypothesis] = []
        freq_by_text: dict[str, float] = {}
        denom = float(max(cfg.eps_n_samples, 1))
        for seq, sc, cnt in samples:
            txt = self._decode_seq_to_clean_greek(self.v5, seq)
            if not txt:
                continue
            freq_by_text[txt] = freq_by_text.get(txt, 0.0) + (cnt / denom)
            out.append(
                RawHypothesis(
                    text=txt,
                    token_ids=list(seq),
                    source_generator="v5_eps_sample",
                    stage="eps_sample",
                    raw_score=float(sc),
                )
            )
        return out, freq_by_text

    # ------------------------------------------------------------------
    # Generator 4: v5_sense_branch (gloss_masked + data-driven sense_alt)
    # ------------------------------------------------------------------
    def generate_v5_sense_branch(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        base_src_text: str,
        char_spans: Sequence[tuple[int, int, int]],
        constraints: Sequence[ConstraintTrie],
        word_pen_fn: Callable[[tuple[int, ...]], float] | None,
        prefix_pen_fn: Callable[[tuple[int, ...]], float] | None,
        baseline_top1_text: str = "",
        domain_tag: str = "<DOM_NT>",
    ) -> tuple[list[RawHypothesis], list[AmbiguousMorphemeSpec]]:
        """Counterfactual ``<GLOSS>`` source views (masked + alt-sense)."""
        cfg = self.config
        min_new, max_new, est_tgt = self._chunk_len_bounds(morphemes)
        out: list[RawHypothesis] = []

        # View 1: gloss_masked (drop ALL <GLOSS>, keep <LOAN>) when any <GLOSS> exists
        if "<GLOSS>" in base_src_text and cfg.gloss_masked_beam_size > 0:
            masked_src, _ = self._serialize_v5_chunk(
                morphemes, domain_tag=domain_tag, drop_glosses=True
            )
            masked_ids = self.v5.tokenizer.encode(masked_src)
            masked_hyps = kv_constrained_beam_search(
                forward_models=self.v5.forward_models,
                tokenizer=self.v5.tokenizer,
                src_ids=masked_ids,
                constraints=constraints,
                beam_size=cfg.gloss_masked_beam_size,
                max_new_tokens=max_new,
                min_new_tokens=min_new,
                len_alpha=self.v5.weights.len_alpha,
                device=self.v5.device,
                max_total_beams=cfg.gloss_masked_max_total_beams,
                est_tgt_len=est_tgt,
                ensemble_mode="arith",
                word_penalty_fn=word_pen_fn,
                prefix_penalty_fn=prefix_pen_fn,
                banned_cache=self._v5_banned,
            )
            for seq, sc in masked_hyps:
                txt = self._decode_seq_to_clean_greek(self.v5, seq)
                if txt:
                    out.append(
                        RawHypothesis(
                            text=txt,
                            token_ids=list(seq),
                            source_generator="v5_sense_branch",
                            stage="gloss_masked",
                            raw_score=float(sc),
                        )
                    )

        # View 2: sense_alt (up to 2 highest-ambiguity content morphemes)
        ambiguous = detect_ambiguous_morphemes(
            morphemes,
            lexical_model=self.v5.lexical_model,
            ccl_lexicon=self.v5.ccl_lexicon,
            native_gloss_hints=self.v5.native_gloss_hints,
            base_serialized_text=base_src_text,
            char_spans=char_spans,
            max_morphemes=cfg.max_ambiguous_morphemes,
        )
        if not ambiguous or cfg.sense_alt_beam_size <= 0:
            return out, ambiguous

        emitted_bare: set[str] = set()
        if baseline_top1_text:
            for w in normalize_greek_target(baseline_top1_text).split():
                lem, _mf, _lp = self.v5.inflector.analyze_surface(w)[0]
                emitted_bare.add(_strip_bare(lem))
                emitted_bare.add(_strip_bare(w))

        n_morphs = max(len(morphemes), 1)
        n_branches_run = 0
        for spec in ambiguous:
            if n_branches_run >= cfg.max_sense_alt_branches:
                break
            # Build candidate alternate senses for this morpheme
            max_senses_pool = 3 if spec.diffuse_polysemy else 2
            cand_senses: list[tuple[str, str]] = []
            for idx_s, (g_lem, g_pos, pgc, q_share) in enumerate(
                spec.top_senses[:max_senses_pool]
            ):
                if idx_s == 2 and (q_share < 0.15 or pgc < 0.05):
                    continue
                cand_senses.append((g_lem, g_pos))

            # Prioritize senses not already emitted in baseline top-1 (and different
            # from default_gloss when default_gloss was emitted)
            unemitted = [
                (gl, gp)
                for gl, gp in cand_senses
                if _strip_bare(gl) not in emitted_bare
            ]
            if not unemitted:
                default_bare = (
                    _strip_bare(spec.default_gloss) if spec.default_gloss else ""
                )
                unemitted = [
                    (gl, gp)
                    for gl, gp in cand_senses
                    if _strip_bare(gl) != default_bare
                ]
            max_for_this = 2 if spec.diffuse_polysemy else 1
            chosen_alts = unemitted[:max_for_this]

            for alt_lemma, alt_gpos in chosen_alts:
                if n_branches_run >= cfg.max_sense_alt_branches:
                    break
                alt_src = build_counterfactual_gloss_source(
                    base_src_text,
                    char_spans,
                    target_seq=spec.seq,
                    alt_gloss=alt_lemma,
                )
                alt_ids = self.v5.tokenizer.encode(alt_src)

                # Attach positional inflected trie for alt_lemma so senses unseen in
                # <GLOSS> pretraining are reliably explored with base constraints.
                g_pos_arg = (
                    alt_gpos if alt_gpos in {"N-", "A-", "V-", "NPROP"} else None
                )
                forms = self.v5.paradigm_inflector.all_inflected_forms(
                    alt_lemma,
                    pos=g_pos_arg,
                    max_forms=64 if g_pos_arg == "V-" else 32,
                )
                if not forms:
                    forms = [alt_lemma]
                rel_p = (spec.morpheme_idx + 0.5) / n_morphs
                min_st = max(0, int((rel_p - 0.25) * est_tgt))
                max_st = (
                    None
                    if rel_p >= 0.65
                    else max(min_st + 12, int((rel_p + 0.25) * est_tgt) + 6)
                )
                alt_trie = ConstraintTrie.from_surfaces(
                    label=alt_lemma,
                    lemma=alt_lemma,
                    surfaces=forms,
                    tokenizer=self.v5.tokenizer,
                    source_seq=spec.seq,
                    rel_pos=rel_p,
                    unaccented=self.v5._unaccented,
                    is_repair=True,
                    min_step=min_st,
                    max_step=max_st,
                    min_count=1,
                )
                branch_constraints = (
                    [*constraints, alt_trie]
                    if alt_trie is not None
                    else list(constraints)
                )
                b_wp, b_pp = self.v5._build_beam_penalty_fns(
                    morphemes, branch_constraints
                )
                alt_hyps = kv_constrained_beam_search(
                    forward_models=self.v5.forward_models,
                    tokenizer=self.v5.tokenizer,
                    src_ids=alt_ids,
                    constraints=branch_constraints,
                    beam_size=cfg.sense_alt_beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=min_new,
                    len_alpha=self.v5.weights.len_alpha,
                    device=self.v5.device,
                    max_total_beams=cfg.sense_alt_max_total_beams,
                    est_tgt_len=est_tgt,
                    ensemble_mode="arith",
                    word_penalty_fn=b_wp,
                    prefix_penalty_fn=b_pp,
                    banned_cache=self._v5_banned,
                )
                for seq, sc in alt_hyps:
                    txt = self._decode_seq_to_clean_greek(self.v5, seq)
                    if txt:
                        out.append(
                            RawHypothesis(
                                text=txt,
                                token_ids=list(seq),
                                source_generator="v5_sense_branch",
                                stage="sense_alt",
                                raw_score=float(sc),
                            )
                        )
                n_branches_run += 1

        return out, ambiguous

    # ------------------------------------------------------------------
    # Generator 5: v4_cross_gen (model-v4 Pass-1 + Pass-2 on exact chunk)
    # ------------------------------------------------------------------
    def _prepare_v4_chunk_src(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        unit: CopticUnit | None = None,
        domain_tag: str = "<DOM_NT>",
    ) -> tuple[list[int], EncodedCache]:
        assert self.v4 is not None
        sub_u = (
            unit
            if unit is not None
            else make_sub_coptic_unit(morphemes, unit_id="chunk", source_id="chunk")
        )
        v1_greek = (
            self.v4._v1_draft_for_chunk(sub_u, morphemes)
            if self.v4.weights.use_v1_draft
            else None
        )
        v4_src_text, _ = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=self.v4.ccl_lexicon,
            domain_tag=domain_tag,
            v1_draft=v1_greek,
            greekify=self.v4._greekify,
            unaccented_hints=self.v4._unaccented,
            native_gloss_hints=self.v4.native_gloss_hints,
            target_tag=self.v4._tgt_grc_tag,
            canonicalize_preps=self.v4._canonicalize_preps,
            explicit_morph_cues=self.v4._explicit_morph_cues,
            decompose_compounds=self.v4._decompose_compounds,
            known_coptic_lemmas=self.v4._known_coptic_lemmas or None,
            legacy_engine=V4_GENERATOR_BINDS_LEGACY_INFERENCE,
        )
        v4_src_ids = self.v4.tokenizer.encode(v4_src_text)
        v4_cache = _precompute_encoder_cache(
            self.v4.forward_models, v4_src_ids, self.v4.device
        )
        return v4_src_ids, v4_cache

    def generate_v4_cross_gen(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        unit: CopticUnit | None = None,
        domain_tag: str = "<DOM_NT>",
    ) -> tuple[list[RawHypothesis], list[int] | None, EncodedCache | None]:
        """Run frozen ``model-v4`` Pass-1 + Pass-2 on ``morphemes``."""
        if self.v4 is None:
            return [], None, None
        cfg = self.config
        v4 = self.v4
        tok_ctx = bind_legacy_inference(V4_GENERATOR_BINDS_LEGACY_INFERENCE)
        try:
            v4_src_ids, v4_cache = self._prepare_v4_chunk_src(
                morphemes, unit=unit, domain_tag=domain_tag
            )
            min_new, max_new, est_tgt = self._chunk_len_bounds(morphemes)
            if v4.weights.use_constrained_beam:
                constraints = build_chunk_lexical_constraints(
                    morphemes,
                    ccl_lexicon=v4.ccl_lexicon,
                    inflector=v4.paradigm_inflector,
                    tokenizer=v4.tokenizer,
                    lexical_model=v4.lexical_model,
                    unaccented=v4._unaccented,
                    native_gloss_hints=v4.native_gloss_hints,
                    analyzer_inflector=v4.inflector,
                )
            else:
                constraints = []
            wp, pp = v4._build_beam_penalty_fns(morphemes, constraints)
            p1_hyps = kv_constrained_beam_search(
                forward_models=v4.forward_models,
                tokenizer=v4.tokenizer,
                src_ids=v4_src_ids,
                constraints=constraints,
                beam_size=cfg.v4_beam_size,
                max_new_tokens=max_new,
                min_new_tokens=min_new,
                len_alpha=v4.weights.len_alpha,
                device=v4.device,
                max_total_beams=max(24, cfg.v4_beam_size * 3),
                est_tgt_len=est_tgt,
                ensemble_mode="arith",
                word_penalty_fn=wp,
                prefix_penalty_fn=pp,
                encoded_cache=v4_cache,
                banned_cache=self._v4_banned,
            )
            out: list[RawHypothesis] = []
            for seq, sc in p1_hyps:
                txt = self._decode_seq_to_clean_greek(v4, seq)
                if txt:
                    out.append(
                        RawHypothesis(
                            text=txt,
                            token_ids=None,
                            source_generator="v4_beam",
                            stage="v4_pass1",
                            raw_score=float(sc),
                        )
                    )

            # Pass-2 coverage + negation repair matching model-v4
            if (
                v4.weights.use_coverage_repair
                and v4.lexical_model is not None
                and p1_hyps
            ):
                p1_top_txt = self._decode_seq_to_clean_greek(v4, p1_hyps[0][0])
                p1_words = p1_top_txt.split()
                p1_content_lems: list[str] = []
                for gw in p1_words:
                    lem, mf, _ = v4.inflector.analyze_surface(gw)[0]
                    if mf.pos in {"N-", "V-", "A-", "D-", "X-"}:
                        p1_content_lems.append(_strip_bare(lem))
                est_repair = finished_hypothesis_bpe_len(p1_hyps[0][0])
                miss_c = build_missing_content_constraints(
                    morphemes,
                    existing_constraints=constraints,
                    predicted_greek_lemmas=p1_content_lems,
                    ccl_lexicon=v4.ccl_lexicon,
                    lexical_model=v4.lexical_model,
                    inflector=v4.paradigm_inflector,
                    tokenizer=v4.tokenizer,
                    native_gloss_hints=v4.native_gloss_hints,
                    unaccented=v4._unaccented,
                    min_prob=0.50,
                    max_added=None,
                    est_tgt_len=est_repair,
                )
                miss_neg = build_missing_negation_constraints(
                    morphemes,
                    predicted_greek_words=p1_words,
                    tokenizer=v4.tokenizer,
                    unaccented=v4._unaccented,
                    max_added=3,
                    est_tgt_len=est_repair,
                )
                miss_all = [*miss_c, *miss_neg]
                if miss_all:
                    all_p2_c = [*constraints, *miss_all]
                    wp2, pp2 = v4._build_beam_penalty_fns(morphemes, all_p2_c)
                    p2_hyps = kv_constrained_beam_search(
                        forward_models=v4.forward_models,
                        tokenizer=v4.tokenizer,
                        src_ids=v4_src_ids,
                        constraints=all_p2_c,
                        beam_size=cfg.v4_beam_size,
                        max_new_tokens=max_new,
                        min_new_tokens=min_new,
                        len_alpha=v4.weights.len_alpha,
                        device=v4.device,
                        max_total_beams=max(24, cfg.v4_beam_size * 3),
                        est_tgt_len=est_repair,
                        ensemble_mode="arith",
                        word_penalty_fn=wp2,
                        prefix_penalty_fn=pp2,
                        encoded_cache=v4_cache,
                        banned_cache=self._v4_banned,
                    )
                    p2_hyps = filter_hard_loan_hyps(
                        p2_hyps,
                        constraints,
                        v4.tokenizer.word_start_flags(),
                        eos_id=v4.tokenizer.eos_id,
                    )
                    for seq, sc in p2_hyps:
                        txt = self._decode_seq_to_clean_greek(v4, seq)
                        if txt:
                            out.append(
                                RawHypothesis(
                                    text=txt,
                                    token_ids=None,
                                    source_generator="v4_beam",
                                    stage="v4_pass2",
                                    raw_score=float(sc),
                                )
                            )
            return out, v4_src_ids, v4_cache
        finally:
            reset_legacy_inference(tok_ctx)

    # ------------------------------------------------------------------
    # Unified Batched Cross-Scoring (`enrich_pool_features`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _score_seq2seq_detailed(
        self,
        *,
        models: Sequence[KoineSeq2SeqTransformer],
        tokenizer: BilingualTokenizer,
        src_ids: list[int],
        tgt_seqs: Sequence[list[int]],
        len_alpha: float,
        device: torch.device,
        encoded_cache: EncodedCache | None = None,
        batch_size: int = 32,
    ) -> tuple[list[float], list[float], list[float]]:
        """Return batched ``(arith_n, geom_n, seed_std)`` over ``models``."""
        n = len(tgt_seqs)
        if n == 0 or not models:
            return [0.0] * n, [0.0] * n, [0.0] * n

        if encoded_cache is not None:
            encoded = encoded_cache[0]
        else:
            src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
            encoded = [m.encode(src_t) for m in models]

        pad_id = tokenizer.pad_id
        n_models = len(models)
        arith_out: list[float] = []
        geom_out: list[float] = []
        std_out: list[float] = []

        for start in range(0, n, batch_size):
            batch_seqs = tgt_seqs[start : start + batch_size]
            bsz = len(batch_seqs)
            max_l = max(len(s) for s in batch_seqs)
            if max_l < 2:
                arith_out.extend([0.0] * bsz)
                geom_out.extend([0.0] * bsz)
                std_out.extend([0.0] * bsz)
                continue

            tgt_b = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            for i, seq in enumerate(batch_seqs):
                tgt_b[i, : len(seq)] = torch.tensor(
                    seq, dtype=torch.long, device=device
                )
            tgt_in = tgt_b[:, :-1]
            tgt_out = tgt_b[:, 1:]
            mask = tgt_out.ne(pad_id).float()
            lengths = mask.sum(dim=1).clamp(min=1.0)
            len_denom = lengths.pow(len_alpha)

            # Collect per-model token log-probs `[M, B, T]` for exact arith, geom, std
            per_model_tok_lp: list[Tensor] = []
            for m, (mem, spm_mask) in zip(models, encoded, strict=True):
                logits, _ = m.decode(
                    tgt_in,
                    mem.expand(bsz, -1, -1),
                    spm_mask.expand(bsz, -1),
                    return_cross_attn=False,
                )
                lp = F.log_softmax(logits, dim=-1)
                tok_lp = lp.gather(2, tgt_out.unsqueeze(-1)).squeeze(-1)
                per_model_tok_lp.append(tok_lp)

            # [M, B, T]
            tok_stack = torch.stack(per_model_tok_lp, dim=0)
            if n_models == 1:
                arith_tok = tok_stack[0]
            else:
                arith_tok = torch.logsumexp(tok_stack, dim=0) - math.log(n_models)
            arith_seq_n = (arith_tok * mask).sum(dim=1) / len_denom

            # Per-seed length-normalized sequence log-probs: [M, B]
            per_seed_n = (tok_stack * mask.unsqueeze(0)).sum(
                dim=2
            ) / len_denom.unsqueeze(0)
            geom_seq_n = per_seed_n.mean(dim=0)
            if n_models > 1:
                seed_std = per_seed_n.std(dim=0, unbiased=False)
            else:
                seed_std = torch.zeros(bsz, dtype=torch.float32, device=device)

            arith_out.extend(float(x) for x in arith_seq_n.cpu().tolist())
            geom_out.extend(float(x) for x in geom_seq_n.cpu().tolist())
            std_out.extend(float(x) for x in seed_std.cpu().tolist())

        return arith_out, geom_out, std_out

    @torch.no_grad()
    def enrich_pool_features(
        self,
        candidates: list[ScoredCandidate],
        *,
        morphemes: Sequence[CopticMorpheme],
        v5_src_ids: list[int] | None = None,
        v5_encoded_cache: EncodedCache | None = None,
        v4_src_ids: list[int] | None = None,
        v4_encoded_cache: EncodedCache | None = None,
        unit: CopticUnit | None = None,
        domain_tag: str = "<DOM_NT>",
    ) -> list[ScoredCandidate]:
        """Compute unified batched v5 + v4 cross-scoring features for every candidate.

        Populates:
          - ``v5_fwd_arith_n``, ``v5_fwd_geom_n``, ``v5_seed_std``,
          - ``v5_rev_n``, ``v5_lm_n``,
          - ``v4_fwd_n``, ``v4_lm_n``,
          - ``n_generators_agree`` (preserved if already populated, else >= 1.0),
          - ``bpe_len``, ``word_count``,
          - ``v5_v4_consensus_raw`` (``v5_fwd_geom_n + v4_fwd_n + v5_lm_n``),
          - ``v5_v4_consensus_wlm`` (``v5_fwd_geom_n + v4_fwd_n + 0.08 * v5_lm_n``).
        """
        if not candidates:
            return []
        bsz = max(1, int(self.config.score_batch_size))

        if v5_src_ids is None:
            v5_src_txt, _ = self._serialize_v5_chunk(
                morphemes, domain_tag=domain_tag, drop_glosses=False
            )
            v5_src_ids = self.v5.tokenizer.encode(v5_src_txt)

        v5_txts = [self.v5._norm_model_greek(c.text) for c in candidates]
        v5_seqs: list[list[int]] = [
            list(c.token_ids)
            if c.token_ids is not None and len(c.token_ids) >= 2
            else self.v5.tokenizer.encode(txt)
            for c, txt in zip(candidates, v5_txts, strict=True)
        ]

        v5_arith, v5_geom, v5_std = self._score_seq2seq_detailed(
            models=self.v5.forward_models,
            tokenizer=self.v5.tokenizer,
            src_ids=v5_src_ids,
            tgt_seqs=v5_seqs,
            len_alpha=self.v5.weights.len_alpha,
            device=self.v5.device,
            encoded_cache=v5_encoded_cache,
            batch_size=bsz,
        )

        # Batched v5 reverse log-prob
        v5_rev = [0.0 for _ in candidates]
        if self.v5.reverse_model is not None:
            coptic_only = self._serialize_v5_coptic_only(
                morphemes, domain_tag=domain_tag
            )
            c_tgt_ids = self.v5.tokenizer.encode(coptic_only)
            for start in range(0, len(v5_txts), bsz):
                chunk_txts = v5_txts[start : start + bsz]
                v5_rev[start : start + len(chunk_txts)] = self.v5._score_reverse_batch(
                    chunk_txts, c_tgt_ids
                )

        # Batched v5 6L Koine LM log-prob
        v5_lm = [0.0 for _ in candidates]
        if self.v5.koine_lm is not None:
            for start in range(0, len(v5_seqs), bsz):
                chunk_seqs = v5_seqs[start : start + bsz]
                raw_lm = self.v5.koine_lm.score_token_seqs(
                    chunk_seqs, device=self.v5.device
                )
                for offset, (seq, val) in enumerate(
                    zip(chunk_seqs, raw_lm, strict=True)
                ):
                    v5_lm[start + offset] = val / (
                        max(len(seq) - 1, 1) ** self.v5.weights.len_alpha
                    )

        # Batched v4 forward & 4L Koine LM log-probs
        v4_fwd = [0.0 for _ in candidates]
        v4_lm = [0.0 for _ in candidates]
        if self.v4 is not None:
            tok_ctx = bind_legacy_inference(V4_GENERATOR_BINDS_LEGACY_INFERENCE)
            try:
                if v4_src_ids is None or v4_encoded_cache is None:
                    v4_src_ids, v4_encoded_cache = self._prepare_v4_chunk_src(
                        morphemes, unit=unit, domain_tag=domain_tag
                    )
                v4_seqs = [
                    self.v4.tokenizer.encode(self.v4._norm_model_greek(c.text))
                    for c in candidates
                ]
                v4_fwd, _v4_geom, _v4_std = self._score_seq2seq_detailed(
                    models=self.v4.forward_models,
                    tokenizer=self.v4.tokenizer,
                    src_ids=v4_src_ids,
                    tgt_seqs=v4_seqs,
                    len_alpha=self.v4.weights.len_alpha,
                    device=self.v4.device,
                    encoded_cache=v4_encoded_cache,
                    batch_size=bsz,
                )
                if self.v4.koine_lm is not None:
                    for start in range(0, len(v4_seqs), bsz):
                        chunk_seqs = v4_seqs[start : start + bsz]
                        raw_lm4 = self.v4.koine_lm.score_token_seqs(
                            chunk_seqs, device=self.v4.device
                        )
                        for offset, (seq, val) in enumerate(
                            zip(chunk_seqs, raw_lm4, strict=True)
                        ):
                            v4_lm[start + offset] = val / (
                                max(len(seq) - 1, 1) ** self.v4.weights.len_alpha
                            )
            finally:
                reset_legacy_inference(tok_ctx)

        enriched: list[ScoredCandidate] = []
        for idx, cand in enumerate(candidates):
            feats = dict(cand.features)
            feats["v5_fwd_arith_n"] = round(v5_arith[idx], 6)
            feats["v5_fwd_geom_n"] = round(v5_geom[idx], 6)
            feats["v5_seed_std"] = round(v5_std[idx], 6)
            feats["v5_rev_n"] = round(v5_rev[idx], 6)
            feats["v5_lm_n"] = round(v5_lm[idx], 6)
            feats["v4_fwd_n"] = round(v4_fwd[idx], 6)
            feats["v4_lm_n"] = round(v4_lm[idx], 6)
            feats["n_generators_agree"] = float(feats.get("n_generators_agree", 1.0))
            feats["bpe_len"] = float(max(len(v5_seqs[idx]) - 1, 0))
            feats["word_count"] = float(len(cand.text.split()))
            consensus_raw = v5_geom[idx] + v4_fwd[idx] + v5_lm[idx]
            consensus_wlm = (
                v5_geom[idx] + v4_fwd[idx] + self.v5.weights.w_lm * v5_lm[idx]
            )
            feats["v5_v4_consensus_raw"] = round(consensus_raw, 6)
            feats["v5_v4_consensus_wlm"] = round(consensus_wlm, 6)
            enriched.append(
                cand.model_copy(
                    update={
                        "token_ids": v5_seqs[idx],
                        "features": feats,
                        "total_score": round(consensus_wlm, 6),
                    }
                )
            )
        return enriched

    # ------------------------------------------------------------------
    # Full Chunk & Unit Orchestration
    # ------------------------------------------------------------------
    def pool_chunk(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        unit_id: str = "",
        chunk_idx: int = 0,
        unit: CopticUnit | None = None,
        domain_tag: str = "<DOM_NT>",
        extra_hyps: Sequence[RawHypothesis] = (),
        baseline_top1_hint: str = "",
    ) -> ChunkPoolResult:
        """Run all enabled generators on one chunk, merge uniquely, and cross-score."""
        cfg = self.config
        timings: dict[str, float] = {}
        tok_ctx = bind_legacy_inference(False)
        try:
            base_src, char_spans = self._serialize_v5_chunk(
                morphemes, domain_tag=domain_tag, drop_glosses=False
            )
            v5_src_ids = self.v5.tokenizer.encode(base_src)
            v5_cache = _precompute_encoder_cache(
                self.v5.forward_models, v5_src_ids, self.v5.device
            )
            if self.v5.weights.use_constrained_beam:
                constraints = build_chunk_lexical_constraints(
                    morphemes,
                    ccl_lexicon=self.v5.ccl_lexicon,
                    inflector=self.v5.paradigm_inflector,
                    tokenizer=self.v5.tokenizer,
                    lexical_model=self.v5.lexical_model,
                    unaccented=self.v5._unaccented,
                    native_gloss_hints=self.v5.native_gloss_hints,
                    analyzer_inflector=self.v5.inflector,
                )
            else:
                constraints = []
            wp, pp = self.v5._build_beam_penalty_fns(morphemes, constraints)

            raw_all: list[RawHypothesis] = list(extra_hyps)
            stage_winners: dict[str, str] = {}
            eps_freqs: dict[str, float] = {}
            ambiguous: list[AmbiguousMorphemeSpec] = []

            # 1. v5_wide_beam
            baseline_top1 = baseline_top1_hint
            if cfg.enable_wide_beam:
                t0 = time.perf_counter()
                wide_hyps = self.generate_v5_wide_beam(
                    morphemes,
                    src_ids=v5_src_ids,
                    constraints=constraints,
                    word_pen_fn=wp,
                    prefix_pen_fn=pp,
                    encoded_cache=v5_cache,
                )
                timings["v5_wide_beam"] = round(time.perf_counter() - t0, 4)
                raw_all.extend(wide_hyps)
                for h in wide_hyps:
                    if h.stage == "wide_arith" and "wide_arith" not in stage_winners:
                        stage_winners["wide_arith"] = h.text
                        baseline_top1 = h.text
                    elif h.stage == "wide_geom" and "wide_geom" not in stage_winners:
                        stage_winners["wide_geom"] = h.text

            # 2. v5_per_seed
            if cfg.enable_per_seed:
                t0 = time.perf_counter()
                seed_hyps = self.generate_v5_per_seed(
                    morphemes,
                    src_ids=v5_src_ids,
                    constraints=constraints,
                    word_pen_fn=wp,
                    prefix_pen_fn=pp,
                    encoded_cache=v5_cache,
                )
                timings["v5_per_seed"] = round(time.perf_counter() - t0, 4)
                raw_all.extend(seed_hyps)
                if seed_hyps:
                    stage_winners["v5_per_seed"] = max(
                        seed_hyps, key=lambda h: h.raw_score
                    ).text

            # 3. v5_eps_sample
            if cfg.enable_eps_sample:
                t0 = time.perf_counter()
                eps_hyps, eps_freqs = self.generate_v5_eps_sample(
                    morphemes,
                    src_ids=v5_src_ids,
                    encoded_cache=v5_cache,
                )
                timings["v5_eps_sample"] = round(time.perf_counter() - t0, 4)
                raw_all.extend(eps_hyps)
                if eps_hyps:
                    stage_winners["v5_eps_sample"] = eps_hyps[0].text

            # 4. v5_sense_branch
            if cfg.enable_sense_branch:
                t0 = time.perf_counter()
                sense_hyps, ambiguous = self.generate_v5_sense_branch(
                    morphemes,
                    base_src_text=base_src,
                    char_spans=char_spans,
                    constraints=constraints,
                    word_pen_fn=wp,
                    prefix_pen_fn=pp,
                    baseline_top1_text=baseline_top1,
                    domain_tag=domain_tag,
                )
                timings["v5_sense_branch"] = round(time.perf_counter() - t0, 4)
                raw_all.extend(sense_hyps)
                for h in sense_hyps:
                    if h.stage not in stage_winners:
                        stage_winners[h.stage] = h.text
        finally:
            reset_legacy_inference(tok_ctx)

        # 5. v4_cross_gen
        v4_src_ids: list[int] | None = None
        v4_cache: EncodedCache | None = None
        if cfg.enable_v4_cross_gen and self.v4 is not None:
            t0 = time.perf_counter()
            v4_hyps, v4_src_ids, v4_cache = self.generate_v4_cross_gen(
                morphemes, unit=unit, domain_tag=domain_tag
            )
            timings["v4_beam"] = round(time.perf_counter() - t0, 4)
            raw_all.extend(v4_hyps)
            if v4_hyps:
                stage_winners["v4_beam"] = v4_hyps[0].text

        # Deduplicate across all 5 generators while preserving full provenance flags
        merged_order: list[str] = []
        primary_rec: dict[str, RawHypothesis] = {}
        gens_by_text: dict[str, set[str]] = defaultdict(set)
        stages_by_text: dict[str, set[str]] = defaultdict(set)
        seed_votes_by_text: dict[str, set[str]] = defaultdict(set)

        for hyp in raw_all:
            txt = normalize_greek_target(hyp.text)
            if not txt:
                continue
            if txt not in primary_rec:
                merged_order.append(txt)
                primary_rec[txt] = hyp
            elif primary_rec[txt].token_ids is None and hyp.token_ids is not None:
                primary_rec[txt] = RawHypothesis(
                    text=txt,
                    token_ids=hyp.token_ids,
                    source_generator=primary_rec[txt].source_generator,
                    stage=primary_rec[txt].stage,
                    raw_score=primary_rec[txt].raw_score,
                )
            gens_by_text[txt].add(hyp.source_generator)
            stages_by_text[txt].add(hyp.stage)
            if hyp.source_generator == "v5_per_seed":
                seed_votes_by_text[txt].add(hyp.stage)

        merged_cands: list[ScoredCandidate] = []
        for txt in merged_order:
            prim = primary_rec[txt]
            gset = gens_by_text[txt]
            sset = stages_by_text[txt]
            feats: dict[str, float] = {
                "n_generators_agree": float(len(gset)),
                "gen_v5_beam8": 1.0 if "v5_beam8" in gset else 0.0,
                "gen_v5_wide_beam": 1.0 if "v5_wide_beam" in gset else 0.0,
                "gen_v5_wide_arith": 1.0 if "wide_arith" in sset else 0.0,
                "gen_v5_wide_geom": 1.0 if "wide_geom" in sset else 0.0,
                "gen_v5_per_seed": 1.0 if "v5_per_seed" in gset else 0.0,
                "v5_per_seed_votes": float(len(seed_votes_by_text[txt])),
                "gen_v5_eps_sample": 1.0 if "v5_eps_sample" in gset else 0.0,
                "eps_sample_freq": round(eps_freqs.get(txt, 0.0), 6),
                "gen_v5_sense_branch": 1.0 if "v5_sense_branch" in gset else 0.0,
                "gen_gloss_masked": 1.0 if "gloss_masked" in sset else 0.0,
                "gen_sense_alt": 1.0 if "sense_alt" in sset else 0.0,
                "gen_v4_beam": 1.0 if "v4_beam" in gset else 0.0,
            }
            merged_cands.append(
                ScoredCandidate(
                    text=txt,
                    token_ids=prim.token_ids,
                    source_generator=prim.source_generator,
                    stage=prim.stage,
                    features=feats,
                )
            )

        # Unified batched cross-scoring
        t0 = time.perf_counter()
        enriched = self.enrich_pool_features(
            merged_cands,
            morphemes=morphemes,
            v5_src_ids=v5_src_ids,
            v5_encoded_cache=v5_cache,
            v4_src_ids=v4_src_ids,
            v4_encoded_cache=v4_cache,
            unit=unit,
            domain_tag=domain_tag,
        )
        timings["enrich_features"] = round(time.perf_counter() - t0, 4)

        enriched.sort(
            key=lambda c: (
                float(c.features.get("v5_v4_consensus_wlm", -1e9)),
                float(c.features.get("v5_fwd_geom_n", -1e9)),
                c.text,
            ),
            reverse=True,
        )
        sel_text = enriched[0].text if enriched else ""
        if sel_text:
            stage_winners["v5_v4_consensus_wlm"] = sel_text
        if enriched:
            raw_best = max(
                enriched,
                key=lambda c: float(c.features.get("v5_v4_consensus_raw", -1e9)),
            )
            stage_winners["v5_v4_consensus_raw"] = raw_best.text

        trace = ChunkTrace(
            unit_id=unit_id,
            chunk_idx=chunk_idx,
            coptic_seqs=[m.seq for m in morphemes],
            coptic_text=" ".join(m.norm for m in morphemes if m.norm),
            selected_text=sel_text,
            selected_stage="v5_v4_consensus_wlm",
            stage_winners=stage_winners,
            hard_loan_labels=[ct.label for ct in constraints if ct.is_hard_loan],
            candidates=enriched,
        )
        return ChunkPoolResult(
            trace=trace,
            generator_timings=timings,
            ambiguous_morphemes=ambiguous,
        )

    def pool_unit(
        self,
        unit: CopticUnit,
        *,
        domain_tag: str = "<DOM_NT>",
    ) -> list[ChunkPoolResult]:
        """Split ``unit`` identically to ``model-v5`` and pool every chunk."""
        chunks = split_coptic_unit_for_neural(
            unit,
            max_morphemes=self.v5.weights.max_morphemes,
            min_tail_morphemes=self.v5.weights.min_tail_morphemes,
            legacy_clause_split=False,
        )
        return [
            self.pool_chunk(
                ch_ms,
                unit_id=unit.unit_id,
                chunk_idx=ch_idx,
                unit=unit,
                domain_tag=domain_tag,
            )
            for ch_idx, ch_ms in enumerate(chunks)
        ]
