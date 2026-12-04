# SPDX-License-Identifier: Apache-2.0
"""Adaptive domain-weighted kNN-MT beam decoder over frozen model-v5.

Integrates step-level kNN probability interpolation directly into KV-cached
ensemble beam search (both unconstrained and hard-loan-constrained DBA) using
``forward-0``'s ``dec_norm`` hidden state ``h_t`` returned by ``decode_step``.
Reuses ``model-v5``'s exact serialization, constraint tries, reranker, and
post-repair pipeline for a strictly apples-to-apples comparison.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import Tensor

from zetodos_thomas.experiments.knn_mt.datastore import (
    KnnDatastore,
    KnnSearchResult,
    resolve_safe_torch_device,
)
from zetodos_thomas.neural.accent_restorer import _accent_class, _bare_key
from zetodos_thomas.neural.constrained_beam import (
    _DEMOTIC_CHARS,
    ConstraintTrie,
    _apply_passive_match,
    _count_trie_words,
    _last_word_tuple,
    _verified_bank,
    assign_bound_group_coptic_seqs,
    bind_legacy_inference,
    build_chunk_lexical_constraints,
    build_missing_content_constraints,
    build_missing_negation_constraints,
    count_greek_negations,
    extract_coptic_negation_events,
    filter_hard_loan_hyps,
    finished_hypothesis_bpe_len,
    has_local_loop_repeat,
    legacy_inference,
    propose_polarity_repairs,
    reset_legacy_inference,
    satisfies_hard_loans,
    select_constrained_hypotheses,
)
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    resolve_morpheme_loan_hint,
    serialize_coptic_morphemes,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, _strip_bare
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.generated import (
    GeneratedToken,
    GeneratedUnit,
    TokenAlternative,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)


class KnnDecodeConfig(BaseModel):
    """Hyperparameters for Adaptive Domain-Weighted kNN-MT decoding."""

    mode: Literal["adaptive", "fixed"] = "adaptive"
    nt_only: bool = False
    exclude_synoptic: bool = False
    k: int = 16
    temperature: float = 0.05
    domain_bonus_nt: float = 0.03
    # Fixed-lambda mode weight
    lambda_fixed: float = 0.15
    # Adaptive distance + entropy gating parameters:
    #   lambda_t = lambda_max * sigmoid(sim_scale * (max_cos - sim_threshold))
    #              * (0.5 + 0.5 * min(1, H(P_ens) / entropy_scale))
    lambda_max: float = 0.35
    sim_threshold: float = 0.78
    sim_scale: float = 15.0
    entropy_scale: float = 1.5
    # Whether to also apply kNN-interpolated forward log-prob during reranking
    use_knn_in_rerank: bool = False
    # Optional override for constrained decoding (None = inherit base decoder weights)
    use_constrained_beam: bool | None = None
    use_coverage_repair: bool | None = None
    beam_size: int | None = None

    def effective_max_lambda(self) -> float:
        """Return the upper bound on ``lambda_t`` under this config."""
        if self.mode == "fixed":
            return max(0.0, min(1.0, float(self.lambda_fixed)))
        return max(0.0, min(1.0, float(self.lambda_max)))


@dataclass
class KnnStepStats:
    """Running telemetry collected across kNN-MT beam steps."""

    total_steps: int = 0
    total_beam_queries: int = 0
    sum_lambda: float = 0.0
    sum_max_cos: float = 0.0
    sum_entropy: float = 0.0
    sum_nt_frac: float = 0.0
    top1_changed_count: int = 0
    search_seconds: float = 0.0

    def merge(self, other: KnnStepStats) -> None:
        self.total_steps += other.total_steps
        self.total_beam_queries += other.total_beam_queries
        self.sum_lambda += other.sum_lambda
        self.sum_max_cos += other.sum_max_cos
        self.sum_entropy += other.sum_entropy
        self.sum_nt_frac += other.sum_nt_frac
        self.top1_changed_count += other.top1_changed_count
        self.search_seconds += other.search_seconds

    def summary_dict(self) -> dict[str, float]:
        n = max(self.total_beam_queries, 1)
        st = max(self.total_steps, 1)
        return {
            "total_steps": float(self.total_steps),
            "total_beam_queries": float(self.total_beam_queries),
            "mean_lambda": round(self.sum_lambda / n, 5),
            "mean_max_cos": round(self.sum_max_cos / n, 5),
            "mean_entropy": round(self.sum_entropy / n, 5),
            "mean_nt_neighbor_frac": round(self.sum_nt_frac / n, 5),
            "top1_change_rate": round(self.top1_changed_count / n, 5),
            "search_seconds": round(self.search_seconds, 4),
            "avg_step_search_ms": round((self.search_seconds / st) * 1000.0, 3),
        }


def compute_adaptive_lambda(
    max_cos: Tensor,
    entropy: Tensor,
    config: KnnDecodeConfig,
) -> Tensor:
    """Compute per-beam interpolation weight ``lambda_t`` in ``[0, 1]``.

    - ``mode == "fixed"``: constant ``config.lambda_fixed``.
    - ``mode == "adaptive"``:
      ``lambda_max * sigmoid(sim_scale * (max_cos - sim_threshold))``
      ``* (0.5 + 0.5 * min(1, entropy / entropy_scale))``
    """
    if config.mode == "fixed":
        val = max(0.0, min(1.0, float(config.lambda_fixed)))
        return torch.full_like(max_cos, val, dtype=torch.float32)

    lam_max = max(0.0, min(1.0, float(config.lambda_max)))
    if lam_max <= 0.0:
        return torch.zeros_like(max_cos, dtype=torch.float32)

    sim_gate = torch.sigmoid(
        float(config.sim_scale) * (max_cos.float() - float(config.sim_threshold))
    )
    h0 = max(float(config.entropy_scale), 1e-4)
    ent_ratio = torch.clamp(entropy.float() / h0, min=0.0, max=1.0)
    ent_gate = 0.5 + 0.5 * ent_ratio
    return torch.clamp(lam_max * sim_gate * ent_gate, min=0.0, max=1.0)


@torch.no_grad()
def interpolate_knn_log_probs(
    step_lp_ens: Tensor,
    hidden_anchor: Tensor,
    datastore: KnnDatastore,
    config: KnnDecodeConfig,
    *,
    banned_t: Tensor | None = None,
    stats: KnnStepStats | None = None,
) -> tuple[Tensor, Tensor, KnnSearchResult | None]:
    """Interpolate ensemble log-probs with kNN datastore distribution.

    Returns ``(combined_log_probs [B, V], lambda_t [B], search_result_or_None)``.
    """
    bsz = int(step_lp_ens.size(0))
    if config.effective_max_lambda() <= 0.0:
        out_lp = step_lp_ens.clone() if banned_t is not None else step_lp_ens
        if banned_t is not None:
            out_lp[:, banned_t] = -1e9
        zeros = torch.zeros((bsz,), dtype=torch.float32, device=step_lp_ens.device)
        return out_lp, zeros, None

    p_ens = step_lp_ens.exp()
    entropy = (-(p_ens * step_lp_ens.clamp_min(-50.0)).sum(dim=-1)).clamp_min(0.0)

    t0 = time.perf_counter()
    res = datastore.search(
        hidden_anchor,
        k=config.k,
        temperature=config.temperature,
        domain_bonus_nt=config.domain_bonus_nt,
        exclude_synoptic=config.exclude_synoptic,
        nt_only=config.nt_only,
    )
    dt_search = time.perf_counter() - t0

    lam_t = compute_adaptive_lambda(res.max_cos, entropy, config)
    lam_col = lam_t.unsqueeze(-1)
    p_comb = (1.0 - lam_col) * p_ens + lam_col * res.probs
    comb_lp = torch.where(
        lam_col <= 0.0,
        step_lp_ens,
        torch.log(p_comb.clamp_min(1e-12)),
    )

    if banned_t is not None:
        comb_lp[:, banned_t] = -1e9

    if stats is not None:
        if banned_t is not None:
            ens_masked = step_lp_ens.clone()
            ens_masked[:, banned_t] = -1e9
            ens_top1 = ens_masked.argmax(dim=-1)
        else:
            ens_top1 = step_lp_ens.argmax(dim=-1)
        comb_top1 = comb_lp.argmax(dim=-1)
        stats.total_steps += 1
        stats.total_beam_queries += bsz
        stats.sum_lambda += float(lam_t.sum().item())
        stats.sum_max_cos += float(res.max_cos.sum().item())
        stats.sum_entropy += float(entropy.sum().item())
        stats.sum_nt_frac += float(res.nt_neighbor_frac.sum().item())
        stats.top1_changed_count += int(ens_top1.ne(comb_top1).sum().item())
        stats.search_seconds += dt_search

    return comb_lp, lam_t, res


def _build_banned_tokens(
    tokenizer: BilingualTokenizer, device: torch.device
) -> tuple[set[int], Tensor]:
    """Match ``decoder_v2`` / ``constrained_beam`` banned control & Demotic IDs."""
    pad_id = tokenizer.pad_id
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    banned_set: set[int] = {pad_id, bos_id}
    if tokenizer.unk_id >= 0:
        banned_set.add(tokenizer.unk_id)
    for tid in range(tokenizer.vocab_size):
        if tid in {pad_id, bos_id, eos_id, tokenizer.unk_id}:
            continue
        p_str = tokenizer.id_to_piece(tid)
        if (p_str.startswith("<") and not p_str.startswith("<0x")) or any(
            ch in _DEMOTIC_CHARS for ch in p_str
        ):
            banned_set.add(tid)
    banned_t = torch.tensor(sorted(banned_set), dtype=torch.long, device=device)
    return banned_set, banned_t


@torch.no_grad()
def knn_ensemble_beam_search(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    datastore: KnnDatastore,
    knn_config: KnnDecodeConfig,
    beam_size: int,
    max_new_tokens: int,
    min_new_tokens: int = 1,
    len_alpha: float = 0.95,
    device: torch.device | None = None,
    word_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    prefix_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    stats: KnnStepStats | None = None,
) -> list[tuple[list[int], float]]:
    """KV-cached ensemble beam search with step-level adaptive kNN interpolation."""
    dev = device if device is not None else torch.device("cpu")
    use_models = list(forward_models)
    src_t = torch.tensor([src_ids], dtype=torch.long, device=dev)
    encoded = [m.encode(src_t) for m in use_models]
    cross_kvs = [
        m.precompute_cross_kv(mem)
        for m, (mem, _spm) in zip(use_models, encoded, strict=True)
    ]
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in use_models]
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    n_models = len(use_models)
    word_starts = tokenizer.word_start_flags()
    banned_set, banned_t = _build_banned_tokens(tokenizer, dev)

    active: list[tuple[list[int], float]] = [([bos_id], 0.0)]
    finished: list[tuple[list[int], float]] = []

    def _last_wtup(s: list[int]) -> tuple[int, ...]:
        n = len(s)
        if n <= 1:
            return ()
        idx = n - 1
        while idx > 1 and not word_starts[s[idx]]:
            idx -= 1
        return tuple(s[idx:])

    for step in range(max_new_tokens):
        if not active:
            break
        seq_len = len(active[0][0])
        last_toks = torch.tensor(
            [seq[-1] for seq, _ in active], dtype=torch.long, device=dev
        )
        lp_list: list[Tensor] = []
        step_kvs: list[list[tuple[Tensor, Tensor]]] = []
        anchor_hidden: Tensor | None = None
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(use_models, encoded, cross_kvs, strict=True)
        ):
            logits, hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            if m_idx == 0:
                anchor_hidden = hidden
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        assert anchor_hidden is not None
        if n_models == 1:
            step_lp_ens = lp_list[0]
        else:
            step_lp_ens = torch.logsumexp(
                torch.stack(lp_list, dim=0), dim=0
            ) - math.log(n_models)

        step_lp, _lam, _res = interpolate_knn_log_probs(
            step_lp_ens,
            anchor_hidden,
            datastore,
            knn_config,
            banned_t=banned_t,
            stats=stats,
        )

        top_vals, top_idx = torch.topk(
            step_lp, k=min(beam_size * 2, step_lp.size(-1)), dim=-1
        )
        top_vals_cpu = top_vals.cpu().tolist()
        top_idx_cpu = top_idx.cpu().tolist()

        next_cands: list[tuple[list[int], float, int]] = []
        for b_i, (seq, score) in enumerate(active):
            cur_w = (
                _last_wtup(seq)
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
                    norm_sc = new_score / (max(seq_len, 1) ** len_alpha)
                    finished.append((new_seq, norm_sc))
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
                [item[2] for item in kept], dtype=torch.long, device=dev
            )
            past_kvs = [
                [
                    (k.index_select(0, parent_idx_t), v.index_select(0, parent_idx_t))
                    for k, v in pkv
                ]
                for pkv in step_kvs
            ]
        else:
            past_kvs = [None for _ in use_models]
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
        closed = [*seq, eos_id]
        finished.append((closed, sc / (max(len(seq), 1) ** len_alpha)))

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
def knn_constrained_ensemble_beam_search(
    *,
    forward_models: Sequence[KoineSeq2SeqTransformer],
    tokenizer: BilingualTokenizer,
    src_ids: list[int],
    constraints: Sequence[ConstraintTrie],
    datastore: KnnDatastore,
    knn_config: KnnDecodeConfig,
    beam_size: int,
    max_new_tokens: int,
    min_new_tokens: int,
    len_alpha: float,
    device: torch.device,
    max_total_beams: int = 24,
    est_tgt_len: int | None = None,
    word_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    prefix_penalty_fn: Callable[[tuple[int, ...]], float] | None = None,
    stats: KnnStepStats | None = None,
) -> list[tuple[list[int], float]]:
    """Banked lexically-constrained ensemble beam search with step-level kNN."""
    n_c = len(constraints)
    full_mask = (1 << n_c) - 1
    word_starts = tokenizer.word_start_flags()

    src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
    encoded = [m.encode(src_t) for m in forward_models]
    cross_kvs = [
        m.precompute_cross_kv(mem)
        for m, (mem, _spm) in zip(forward_models, encoded, strict=True)
    ]
    past_kvs: list[list[tuple[Tensor, Tensor]] | None] = [None for _ in forward_models]
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id
    n_models = len(forward_models)
    banned_set, banned_t = _build_banned_tokens(tokenizer, device)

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
        anchor_hidden: Tensor | None = None
        for m_idx, (m, (_mem, spm_mask), ckv) in enumerate(
            zip(forward_models, encoded, cross_kvs, strict=True)
        ):
            logits, hidden, new_pkv = m.decode_step(
                last_toks,
                step_idx=step,
                cross_kv=ckv,
                src_pad_mask=spm_mask,
                past_self_kv=past_kvs[m_idx],
            )
            if m_idx == 0:
                anchor_hidden = hidden
            step_kvs.append(new_pkv)
            lp_list.append(F.log_softmax(logits, dim=-1))

        assert anchor_hidden is not None
        if n_models == 1:
            step_lp_ens = lp_list[0]
        else:
            step_lp_ens = torch.logsumexp(
                torch.stack(lp_list, dim=0), dim=0
            ) - math.log(n_models)

        step_lp, _lam, _res = interpolate_knn_log_probs(
            step_lp_ens,
            anchor_hidden,
            datastore,
            knn_config,
            banned_t=banned_t,
            stats=stats,
        )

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
                        if not word_starts[itid]:
                            continue
                        if has_local_loop_repeat(seq, itid):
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

        eff_max_beams = max(max_total_beams, beam_size * 4, 36)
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


class KnnKoineDecoder:
    """Adaptive Domain-Weighted kNN-MT decoder wrapping frozen ``model-v5``."""

    def __init__(
        self,
        *,
        base_decoder: NeuralKoineDecoder,
        datastore: KnnDatastore,
        knn_config: KnnDecodeConfig | None = None,
    ) -> None:
        self.base_decoder = base_decoder
        self.datastore = datastore
        self.knn_config = knn_config or KnnDecodeConfig()
        self.datastore.prepare_search_device(base_decoder.device)
        self.stats = KnnStepStats()

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        datastore: KnnDatastore,
        knn_config: KnnDecodeConfig | None = None,
        v1_model_dir: Path | None = None,
        device: str = "auto",
    ) -> KnnKoineDecoder:
        """Load frozen ``model-v5`` and wrap it with ``datastore``."""
        dev = resolve_safe_torch_device(device)
        base = NeuralKoineDecoder.from_model_dir(
            model_dir,
            v1_model_dir=v1_model_dir,
            device=str(dev),
            enable_s4=False,
        )
        return cls(
            base_decoder=base,
            datastore=datastore,
            knn_config=knn_config,
        )

    def reset_stats(self) -> None:
        """Zero accumulated step-level kNN telemetry."""
        self.stats = KnnStepStats()

    @property
    def _eff_beam_size(self) -> int:
        if self.knn_config.beam_size is not None:
            return int(self.knn_config.beam_size)
        return int(self.base_decoder.weights.beam_size)

    @property
    def _eff_use_constrained(self) -> bool:
        if self.knn_config.use_constrained_beam is not None:
            return bool(self.knn_config.use_constrained_beam)
        return bool(self.base_decoder.weights.use_constrained_beam)

    @property
    def _eff_use_coverage_repair(self) -> bool:
        if self.knn_config.use_coverage_repair is not None:
            return bool(self.knn_config.use_coverage_repair)
        return bool(self.base_decoder.weights.use_coverage_repair)

    @torch.no_grad()
    def _score_seq2seq_knn(
        self,
        src_ids: list[int],
        tgt_seqs: list[list[int]],
    ) -> tuple[list[float], list[float], list[float]]:
        """Teacher-forced kNN-MT log-likelihood ``log P_kNN-MT(tgt | src)``."""
        base = self.base_decoder
        if not tgt_seqs:
            return [], [], []
        max_l = max(len(s) for s in tgt_seqs)
        if max_l < 2:
            z = [0.0 for _ in tgt_seqs]
            return z, z, z

        pad_id = base.tokenizer.pad_id
        src_t = torch.tensor([src_ids], dtype=torch.long, device=base.device)
        bsz = len(tgt_seqs)
        tgt_b = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=base.device)
        for i, seq in enumerate(tgt_seqs):
            tgt_b[i, : len(seq)] = torch.tensor(
                seq, dtype=torch.long, device=base.device
            )
        tgt_in = tgt_b[:, :-1]
        tgt_out = tgt_b[:, 1:]
        valid = tgt_out.ne(pad_id)

        lp_stack: list[Tensor] = []
        anchor_hidden: Tensor | None = None
        for m_idx, m in enumerate(base.forward_models):
            mem, spm = m.encode(src_t)
            mem_exp = mem.expand(bsz, -1, -1)
            spm_exp = spm.expand(bsz, -1)
            if m_idx == 0:
                logits, hidden = m.decode_with_hidden(tgt_in, mem_exp, spm_exp)
                anchor_hidden = hidden
            else:
                logits, _ = m.decode(tgt_in, mem_exp, spm_exp, return_cross_attn=False)
            lp_stack.append(F.log_softmax(logits, dim=-1))

        assert anchor_hidden is not None
        if len(lp_stack) == 1:
            ens_lp = lp_stack[0]
        else:
            ens_lp = torch.logsumexp(torch.stack(lp_stack, dim=0), dim=0) - math.log(
                len(lp_stack)
            )

        t_len = int(tgt_in.size(1))
        flat_valid = valid.reshape(-1)
        flat_ens_lp = ens_lp.reshape(bsz * t_len, -1)[flat_valid]
        flat_hidden = anchor_hidden.reshape(bsz * t_len, -1)[flat_valid]
        flat_out = tgt_out.reshape(-1)[flat_valid]

        comb_lp_flat, lam_flat, res = interpolate_knn_log_probs(
            flat_ens_lp,
            flat_hidden,
            self.datastore,
            self.knn_config,
            banned_t=None,
            stats=None,
        )
        tok_lp_flat = comb_lp_flat.gather(1, flat_out.unsqueeze(-1)).squeeze(-1)

        tok_lp_grid = torch.zeros((bsz, t_len), dtype=torch.float32, device=base.device)
        lam_grid = torch.zeros((bsz, t_len), dtype=torch.float32, device=base.device)
        cos_grid = torch.zeros((bsz, t_len), dtype=torch.float32, device=base.device)
        tok_lp_grid[valid] = tok_lp_flat
        lam_grid[valid] = lam_flat
        if res is not None:
            cos_grid[valid] = res.max_cos

        counts = valid.float().sum(dim=1).clamp_min(1.0)
        totals = [float(x) for x in tok_lp_grid.sum(dim=1).cpu().tolist()]
        mean_lams = [float(x) for x in (lam_grid.sum(dim=1) / counts).cpu().tolist()]
        mean_cos = [float(x) for x in (cos_grid.sum(dim=1) / counts).cpu().tolist()]
        return totals, mean_lams, mean_cos

    def _rerank_candidates(
        self,
        *,
        src_ids: list[int],
        coptic_only_text: str,
        morphemes: Sequence[CopticMorpheme],
        beam_hyps: list[tuple[list[int], float]],
        v1_candidate_text: str | None = None,
        tok_to_seq: Sequence[int | None] | None = None,
        strict_polarity: bool = False,
        stage_records: list[ScoredCandidate] | None = None,
        stage_name: str = "pass1",
    ) -> list[tuple[list[int], str, float]]:
        """Reuse ``model-v5`` reranker with optional kNN-interpolated ``fwd_n``."""
        base = self.base_decoder
        use_knn_rr = (
            self.knn_config.use_knn_in_rerank
            and self.knn_config.effective_max_lambda() > 0.0
        )
        local_records: list[ScoredCandidate] | None = (
            [] if (stage_records is not None or use_knn_rr) else None
        )
        ranked = base._rerank_candidates(
            src_ids=src_ids,
            coptic_only_text=coptic_only_text,
            morphemes=morphemes,
            beam_hyps=beam_hyps,
            v1_candidate_text=v1_candidate_text,
            tok_to_seq=tok_to_seq,
            strict_polarity=strict_polarity,
            stage_records=local_records,
            stage_name=stage_name,
            source_generator="knn_mt",
        )
        if not use_knn_rr or local_records is None or not local_records:
            if stage_records is not None and local_records is not None:
                stage_records.extend(local_records)
            return ranked

        w = base.weights
        cand_seqs = [
            list(rec.token_ids) if rec.token_ids is not None else []
            for rec in local_records
        ]
        knn_raw, mean_lams, mean_cos = self._score_seq2seq_knn(src_ids, cand_seqs)

        updated_ranked: list[tuple[list[int], str, float]] = []
        for idx, rec in enumerate(local_records):
            seq = cand_seqs[idx]
            bpe_len = max(len(seq) - 1, 1)
            knn_fwd_n = knn_raw[idx] / (bpe_len**w.len_alpha)
            base_fwd_n = float(rec.features.get("fwd_n", 0.0))
            base_tot = float(rec.total_score or 0.0)
            new_tot = base_tot + w.w_fwd * (knn_fwd_n - base_fwd_n)
            rec.features["knn_fwd_raw"] = round(knn_raw[idx], 6)
            rec.features["knn_fwd_n"] = round(knn_fwd_n, 6)
            rec.features["knn_delta_fwd_n"] = round(knn_fwd_n - base_fwd_n, 6)
            rec.features["knn_mean_lambda"] = round(mean_lams[idx], 6)
            rec.features["knn_mean_max_cos"] = round(mean_cos[idx], 6)
            rec.total_score = round(new_tot, 6)
            g_txt = base._norm_model_greek(base.tokenizer.decode(seq))
            updated_ranked.append((seq, g_txt, new_tot))

        if stage_records is not None:
            stage_records.extend(local_records)
        updated_ranked.sort(key=lambda item: item[2], reverse=True)
        return updated_ranked

    def _decode_chunk(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        domain_tag: str = "<DOM_NT>",
        v1_chunk_greek: str | None = None,
        trace_out: list[ChunkTrace] | None = None,
        unit_id: str = "",
        chunk_idx: int = 0,
    ) -> tuple[list[GeneratedToken], list[str]]:
        """Decode one Coptic morpheme chunk using adaptive kNN-MT beam search."""
        base = self.base_decoder
        beam_size = self._eff_beam_size
        use_constrained = self._eff_use_constrained
        use_cov_repair = self._eff_use_coverage_repair
        trace_records: list[ScoredCandidate] | None = (
            [] if trace_out is not None else None
        )
        stage_winners: dict[str, str] = {}
        selected_stage = "pass1"

        coptic_only_text, _ = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=None if base._reverse_pure_coptic else base.ccl_lexicon,
            domain_tag=domain_tag,
            greekify=base._greekify,
            unaccented_hints=base._unaccented,
            native_gloss_hints=(
                None if base._reverse_pure_coptic else base.native_gloss_hints
            ),
            canonicalize_preps=base._canonicalize_preps,
            explicit_morph_cues=base._explicit_morph_cues,
            decompose_compounds=base._decompose_compounds,
            known_coptic_lemmas=base._known_coptic_lemmas or None,
            legacy_engine=base._inference_generation != "v5",
        )
        draft_arg = v1_chunk_greek if base.weights.use_v1_draft else None
        src_text, char_spans = serialize_coptic_morphemes(
            morphemes,
            ccl_lexicon=base.ccl_lexicon,
            domain_tag=domain_tag,
            v1_draft=draft_arg,
            greekify=base._greekify,
            unaccented_hints=base._unaccented,
            native_gloss_hints=base.native_gloss_hints,
            target_tag=base._tgt_grc_tag,
            canonicalize_preps=base._canonicalize_preps,
            explicit_morph_cues=base._explicit_morph_cues,
            decompose_compounds=base._decompose_compounds,
            known_coptic_lemmas=base._known_coptic_lemmas or None,
            legacy_engine=base._inference_generation != "v5",
        )
        src_ids, tok_to_seq = base.tokenizer.encode_with_coptic_seq_map(
            src_text, char_spans
        )
        n_non_punct = sum(1 for m in morphemes if m.pos != "PUNCT")
        min_new = max(2, int(n_non_punct * 0.45)) if n_non_punct >= 5 else 1
        max_new = min(135, max(24, int(len(morphemes) * 1.85) + 18))
        est_tgt = max(int(n_non_punct * 0.85), 8)

        if use_constrained:
            constraints = build_chunk_lexical_constraints(
                morphemes,
                ccl_lexicon=base.ccl_lexicon,
                inflector=base.paradigm_inflector,
                tokenizer=base.tokenizer,
                lexical_model=base.lexical_model,
                unaccented=base._unaccented,
                native_gloss_hints=base.native_gloss_hints,
                analyzer_inflector=base.inflector,
            )
        else:
            constraints = []

        orig_use_cb = base.weights.use_constrained_beam
        if use_constrained != orig_use_cb:
            base.weights = base.weights.model_copy(
                update={"use_constrained_beam": use_constrained}
            )
        try:
            word_pen_fn, prefix_pen_fn = base._build_beam_penalty_fns(
                morphemes, constraints
            )
            if constraints:
                beam_hyps = knn_constrained_ensemble_beam_search(
                    forward_models=base.forward_models,
                    tokenizer=base.tokenizer,
                    src_ids=src_ids,
                    constraints=constraints,
                    datastore=self.datastore,
                    knn_config=self.knn_config,
                    beam_size=beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=min_new,
                    len_alpha=base.weights.len_alpha,
                    device=base.device,
                    est_tgt_len=est_tgt,
                    word_penalty_fn=word_pen_fn,
                    prefix_penalty_fn=prefix_pen_fn,
                    stats=self.stats,
                )
            else:
                beam_hyps = knn_ensemble_beam_search(
                    forward_models=base.forward_models,
                    tokenizer=base.tokenizer,
                    src_ids=src_ids,
                    datastore=self.datastore,
                    knn_config=self.knn_config,
                    beam_size=beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=min_new,
                    len_alpha=base.weights.len_alpha,
                    device=base.device,
                    word_penalty_fn=word_pen_fn,
                    prefix_penalty_fn=prefix_pen_fn,
                    stats=self.stats,
                )

            ranked = self._rerank_candidates(
                src_ids=src_ids,
                coptic_only_text=coptic_only_text,
                morphemes=morphemes,
                beam_hyps=beam_hyps,
                v1_candidate_text=v1_chunk_greek,
                tok_to_seq=tok_to_seq,
                stage_records=trace_records,
                stage_name="pass1",
            )
            if trace_records is not None and ranked and ranked[0][1]:
                stage_winners["pass1"] = base._restore_surface_sentence(ranked[0][1])

            est_tgt_repair = est_tgt
            if base._inference_generation == "v5" and ranked and ranked[0][0]:
                est_tgt_repair = finished_hypothesis_bpe_len(ranked[0][0])

            # Pass-2 Coverage Repair (identical logic to NeuralKoineDecoder)
            if (
                use_cov_repair
                and use_constrained
                and base.lexical_model is not None
                and ranked
                and ranked[0][1]
            ):
                p1_restored = base._restore_surface_sentence(ranked[0][1])
                p1_words = p1_restored.split()
                p1_content_lems: list[str] = []
                for gw in p1_words:
                    lem, mf, _ = base.inflector.analyze_surface(gw)[0]
                    if mf.pos in {"N-", "V-", "A-", "D-", "X-"}:
                        p1_content_lems.append(_strip_bare(lem))
                missing_tries = build_missing_content_constraints(
                    morphemes,
                    existing_constraints=constraints,
                    predicted_greek_lemmas=p1_content_lems,
                    ccl_lexicon=base.ccl_lexicon,
                    lexical_model=base.lexical_model,
                    inflector=base.paradigm_inflector,
                    tokenizer=base.tokenizer,
                    native_gloss_hints=base.native_gloss_hints,
                    unaccented=base._unaccented,
                    min_prob=0.50,
                    max_added=None,
                    est_tgt_len=est_tgt_repair,
                )
                missing_neg_tries = build_missing_negation_constraints(
                    morphemes,
                    predicted_greek_words=p1_words,
                    tokenizer=base.tokenizer,
                    unaccented=base._unaccented,
                    max_added=3,
                    est_tgt_len=est_tgt_repair,
                )
                missing_tries = [*missing_tries, *missing_neg_tries]
                if missing_tries:
                    all_p2_c = [*constraints, *missing_tries]
                    word_pen_p2, prefix_pen_p2 = base._build_beam_penalty_fns(
                        morphemes, all_p2_c
                    )
                    repair_hyps = knn_constrained_ensemble_beam_search(
                        forward_models=base.forward_models,
                        tokenizer=base.tokenizer,
                        src_ids=src_ids,
                        constraints=all_p2_c,
                        datastore=self.datastore,
                        knn_config=self.knn_config,
                        beam_size=beam_size,
                        max_new_tokens=max_new,
                        min_new_tokens=min_new,
                        len_alpha=base.weights.len_alpha,
                        device=base.device,
                        est_tgt_len=est_tgt_repair,
                        word_penalty_fn=word_pen_p2,
                        prefix_penalty_fn=prefix_pen_p2,
                        stats=self.stats,
                    )
                    merged_hyps: list[tuple[list[int], float]] = list(beam_hyps)
                    seen_h = {tuple(s) for s, _ in merged_hyps}
                    for s, sc in repair_hyps:
                        if tuple(s) not in seen_h:
                            seen_h.add(tuple(s))
                            merged_hyps.append((s, sc))
                    merged_hyps = filter_hard_loan_hyps(
                        merged_hyps,
                        constraints,
                        base.tokenizer.word_start_flags(),
                        eos_id=base.tokenizer.eos_id,
                    )
                    ranked = self._rerank_candidates(
                        src_ids=src_ids,
                        coptic_only_text=coptic_only_text,
                        morphemes=morphemes,
                        beam_hyps=merged_hyps,
                        v1_candidate_text=v1_chunk_greek,
                        tok_to_seq=tok_to_seq,
                        stage_records=trace_records,
                        stage_name="pass2",
                    )
                    if trace_records is not None and ranked and ranked[0][1]:
                        w_txt = base._restore_surface_sentence(ranked[0][1])
                        stage_winners["pass2"] = w_txt
                        if w_txt != stage_winners.get("pass1"):
                            selected_stage = "pass2"

                    if ranked and ranked[0][1] and len(all_p2_c) <= 8:
                        p2_restored = base._restore_surface_sentence(ranked[0][1])
                        p2_lems = [
                            _strip_bare(lem)
                            for gw in p2_restored.split()
                            for lem, mf, _ in [base.inflector.analyze_surface(gw)[0]]
                            if mf.pos in {"N-", "V-", "A-", "D-", "X-"}
                        ]
                        missing_p3 = build_missing_content_constraints(
                            morphemes,
                            existing_constraints=all_p2_c,
                            predicted_greek_lemmas=p2_lems,
                            ccl_lexicon=base.ccl_lexicon,
                            lexical_model=base.lexical_model,
                            inflector=base.paradigm_inflector,
                            tokenizer=base.tokenizer,
                            native_gloss_hints=base.native_gloss_hints,
                            unaccented=base._unaccented,
                            min_prob=0.50,
                            max_added=2,
                            est_tgt_len=est_tgt_repair,
                        )
                        if missing_p3:
                            all_p3_c = [*all_p2_c, *missing_p3]
                            word_pen_p3, prefix_pen_p3 = base._build_beam_penalty_fns(
                                morphemes, all_p3_c
                            )
                            p3_hyps = knn_constrained_ensemble_beam_search(
                                forward_models=base.forward_models,
                                tokenizer=base.tokenizer,
                                src_ids=src_ids,
                                constraints=all_p3_c,
                                datastore=self.datastore,
                                knn_config=self.knn_config,
                                beam_size=beam_size,
                                max_new_tokens=max_new,
                                min_new_tokens=min_new,
                                len_alpha=base.weights.len_alpha,
                                device=base.device,
                                est_tgt_len=est_tgt_repair,
                                word_penalty_fn=word_pen_p3,
                                prefix_penalty_fn=prefix_pen_p3,
                                stats=self.stats,
                            )
                            for s, sc in p3_hyps:
                                if tuple(s) not in seen_h:
                                    seen_h.add(tuple(s))
                                    merged_hyps.append((s, sc))
                            merged_hyps = filter_hard_loan_hyps(
                                merged_hyps,
                                constraints,
                                base.tokenizer.word_start_flags(),
                                eos_id=base.tokenizer.eos_id,
                            )
                            ranked = self._rerank_candidates(
                                src_ids=src_ids,
                                coptic_only_text=coptic_only_text,
                                morphemes=morphemes,
                                beam_hyps=merged_hyps,
                                v1_candidate_text=v1_chunk_greek,
                                tok_to_seq=tok_to_seq,
                                stage_records=trace_records,
                                stage_name="pass2b",
                            )
                            if trace_records is not None and ranked and ranked[0][1]:
                                w_txt = base._restore_surface_sentence(ranked[0][1])
                                stage_winners["pass2b"] = w_txt
                                if w_txt != stage_winners.get("pass2"):
                                    selected_stage = "pass2b"

            # Pass-3 Polarity Repair
            if use_constrained and ranked and ranked[0][1]:
                n_cop_ev = len(extract_coptic_negation_events(morphemes))
                if n_cop_ev > 0:
                    ws_flags_pol = base.tokenizer.word_start_flags()
                    has_hl_pol = any(ct.is_hard_loan for ct in constraints)
                    for _pol_round in range(min(n_cop_ev, 3)):
                        top_words = base._restore_surface_sentence(ranked[0][1]).split()
                        if count_greek_negations(top_words) >= n_cop_ev:
                            break
                        pol_pool: list[tuple[list[int], float]] = [
                            (seq, sc) for seq, _txt, sc in ranked[:3]
                        ]
                        seen_pol = {tuple(s) for s, _ in pol_pool}
                        added_pol = False
                        for _seq, r_txt, r_sc in ranked[:3]:
                            if not r_txt:
                                continue
                            r_words = base._restore_surface_sentence(r_txt).split()
                            for pol_words in propose_polarity_repairs(
                                r_words,
                                morphemes,
                                base.inflector,
                                max_candidates=10,
                            ):
                                pol_txt = base._norm_model_greek(" ".join(pol_words))
                                if not pol_txt:
                                    continue
                                pol_ids = base.tokenizer.encode(pol_txt)
                                if tuple(pol_ids) in seen_pol:
                                    continue
                                if has_hl_pol and not satisfies_hard_loans(
                                    pol_ids,
                                    constraints,
                                    ws_flags_pol,
                                    eos_id=base.tokenizer.eos_id,
                                ):
                                    continue
                                seen_pol.add(tuple(pol_ids))
                                pol_pool.append((pol_ids, r_sc))
                                added_pol = True
                        if not added_pol:
                            break
                        new_ranked = self._rerank_candidates(
                            src_ids=src_ids,
                            coptic_only_text=coptic_only_text,
                            morphemes=morphemes,
                            beam_hyps=pol_pool,
                            v1_candidate_text=v1_chunk_greek,
                            tok_to_seq=tok_to_seq,
                            strict_polarity=True,
                            stage_records=trace_records,
                            stage_name="pass3_pol",
                        )
                        if not new_ranked or new_ranked[0][1] == ranked[0][1]:
                            break
                        ranked = new_ranked
                        if trace_records is not None and ranked and ranked[0][1]:
                            stage_winners["pass3_pol"] = base._restore_surface_sentence(
                                ranked[0][1]
                            )
                            selected_stage = "pass3_pol"

            # Pass-3 Agreement Repair
            if base.weights.w_agree > 0.0 and ranked and ranked[0][1]:
                ws_flags = base.tokenizer.word_start_flags()
                has_hl = any(ct.is_hard_loan for ct in constraints)
                rep_pool: list[tuple[list[int], float]] = [
                    (seq, sc) for seq, _txt, sc in ranked[:4]
                ]
                seen_rep = {tuple(s) for s, _ in rep_pool}
                added_any = False
                for _seq, r_txt, r_sc in ranked[:4]:
                    if not r_txt:
                        continue
                    r_words = base._restore_surface_sentence(r_txt).split()
                    for fixed_words in base.agreement_critic.propose_repairs(
                        r_words, max_candidates=6
                    ):
                        fixed_txt = base._norm_model_greek(" ".join(fixed_words))
                        if not fixed_txt:
                            continue
                        fixed_ids = base.tokenizer.encode(fixed_txt)
                        if tuple(fixed_ids) in seen_rep:
                            continue
                        if has_hl and not satisfies_hard_loans(
                            fixed_ids,
                            constraints,
                            ws_flags,
                            eos_id=base.tokenizer.eos_id,
                        ):
                            continue
                        seen_rep.add(tuple(fixed_ids))
                        rep_pool.append((fixed_ids, r_sc))
                        added_any = True
                if added_any:
                    prev_winner_txt = ranked[0][1]
                    ranked = self._rerank_candidates(
                        src_ids=src_ids,
                        coptic_only_text=coptic_only_text,
                        morphemes=morphemes,
                        beam_hyps=rep_pool,
                        v1_candidate_text=v1_chunk_greek,
                        tok_to_seq=tok_to_seq,
                        strict_polarity=True,
                        stage_records=trace_records,
                        stage_name="pass3_agree",
                    )
                    if trace_records is not None and ranked and ranked[0][1]:
                        stage_winners["pass3_agree"] = base._restore_surface_sentence(
                            ranked[0][1]
                        )
                        if ranked[0][1] != prev_winner_txt:
                            selected_stage = "pass3_agree"
        finally:
            if base.weights.use_constrained_beam != orig_use_cb:
                base.weights = base.weights.model_copy(
                    update={"use_constrained_beam": orig_use_cb}
                )

        if trace_out is not None and trace_records is not None:
            sel_txt = (
                base._restore_surface_sentence(ranked[0][1])
                if ranked and ranked[0][1]
                else ""
            )
            trace_out.append(
                ChunkTrace(
                    unit_id=unit_id,
                    chunk_idx=chunk_idx,
                    coptic_seqs=[m.seq for m in morphemes],
                    coptic_text=" ".join(m.norm for m in morphemes if m.norm),
                    selected_text=sel_txt,
                    selected_stage=selected_stage,
                    stage_winners=stage_winners,
                    hard_loan_labels=[
                        ct.label for ct in constraints if ct.is_hard_loan
                    ],
                    candidates=trace_records,
                )
            )

        if not ranked or not ranked[0][1]:
            fallback_seqs = [m.seq for m in morphemes[:1]] or [0]
            return (
                [
                    GeneratedToken(
                        seq=0,
                        surface="λόγος",
                        lemma="λόγος",
                        morph=GreekMorphFeatures(pos="N-"),
                        coptic_seqs=fallback_seqs,
                        provenance="N",
                        confidence=0.1,
                    )
                ],
                ["λόγος"],
            )

        return self._materialize_chunk_tokens(
            morphemes=morphemes,
            src_ids=src_ids,
            tok_to_seq=tok_to_seq,
            ranked=ranked,
            v1_chunk_greek=v1_chunk_greek,
        )

    def _materialize_chunk_tokens(
        self,
        *,
        morphemes: Sequence[CopticMorpheme],
        src_ids: list[int],
        tok_to_seq: Sequence[int | None],
        ranked: list[tuple[list[int], str, float]],
        v1_chunk_greek: str | None,
    ) -> tuple[list[GeneratedToken], list[str]]:
        """Convert winning hypothesis into aligned ``GeneratedToken`` objects."""
        base = self.base_decoder
        best_ids, _best_txt, best_score = ranked[0]
        attn = base._extract_cross_attention(src_ids, best_ids)
        word_groups = base.tokenizer.piece_word_groups(best_ids)
        chunk_seqs = [m.seq for m in morphemes if m.pos != "PUNCT"] or [
            m.seq for m in morphemes
        ]
        n_words = max(len(word_groups), 1)

        alt_beams: list[list[tuple[str, str, str, float]]] = []
        for _a_ids, a_txt, a_sc in ranked[1:6]:
            a_words: list[tuple[str, str, str, float]] = []
            for aw in base._restore_surface_sentence(a_txt).split():
                lem, mf, _ = base.inflector.analyze_surface(aw)[0]
                a_words.append((aw, lem, mf.signature(), round(a_sc, 3)))
            if a_words:
                alt_beams.append(a_words)
        if v1_chunk_greek:
            v1_words: list[tuple[str, str, str, float]] = []
            for vw in normalize_greek_target(v1_chunk_greek).split():
                lem, mf, _ = base.inflector.analyze_surface(vw)[0]
                v1_words.append((vw, lem, mf.signature(), round(best_score - 0.5, 3)))
            if v1_words:
                alt_beams.append(v1_words)

        loan_bare_set: set[str] = set()
        loan_surface_to_meta: dict[str, tuple[str, str]] = {}
        for m in morphemes:
            g_hint = resolve_morpheme_loan_hint(
                m,
                base.ccl_lexicon,
                legacy=base._inference_generation != "v5",
            )
            if g_hint:
                loan_bare_set.add(_strip_bare(g_hint))
                g_pos_h = (
                    "V-"
                    if m.pos in {"V", "VSTAT", "VIMP"}
                    else "N-"
                    if m.pos in {"N", "NPROP"}
                    else "A-"
                    if m.pos == "ADJ"
                    else "D-"
                )
                for form in base.paradigm_inflector.all_inflected_forms(
                    g_hint, pos=g_pos_h, max_forms=64
                ):
                    loan_surface_to_meta.setdefault(
                        _strip_bare(form), (g_hint, g_pos_h)
                    )

        n_rows = len(attn)
        n_cols = len(attn[0]) if attn else 0
        col_mean: list[float] = [0.0] * n_cols
        if n_rows > 0 and n_cols > 0:
            for r in attn:
                for c_i, val in enumerate(r):
                    col_mean[c_i] += val
            inv_r = 1.0 / n_rows
            col_mean = [v * inv_r for v in col_mean]

        seq_to_rel: dict[int, float] = {
            sq: (idx + 0.5) / max(len(chunk_seqs), 1)
            for idx, sq in enumerate(chunk_seqs)
        }
        norm_words = [base._norm_model_greek(wr) for wr, _piece_pos in word_groups]
        bare_for_ctx = [_bare_key(w) for w in norm_words]
        prev_acc = "BOS"

        out_tokens: list[GeneratedToken] = []
        for w_idx, ((_word_raw, piece_positions), model_word) in enumerate(
            zip(word_groups, norm_words, strict=True)
        ):
            if not model_word:
                continue
            if base._unaccented and base.accent_restorer is not None:
                prev_b = (
                    bare_for_ctx[w_idx - 1]
                    if w_idx > 0 and bare_for_ctx[w_idx - 1]
                    else "<BOS>"
                )
                next_b = (
                    bare_for_ctx[w_idx + 1]
                    if w_idx + 1 < len(bare_for_ctx) and bare_for_ctx[w_idx + 1]
                    else "<EOS>"
                )
                word = base.accent_restorer.restore_word(
                    model_word,
                    prev_bare=prev_b,
                    next_bare=next_b,
                    prev_accent=prev_acc,
                )
                prev_acc = _accent_class(word)
            else:
                word = normalize_greek_target(model_word)
            if not word:
                continue

            w_frac = (w_idx + 0.5) / n_words
            seq_mass: dict[int, float] = {}
            for t_pos in piece_positions:
                row_idx = t_pos - 1
                if 0 <= row_idx < len(attn):
                    row = attn[row_idx]
                    for s_pos, weight in enumerate(row):
                        if s_pos < len(tok_to_seq) and tok_to_seq[s_pos] is not None:
                            c_sq = tok_to_seq[s_pos]
                            if c_sq is not None:
                                excess = max(
                                    0.0, float(weight) - 0.75 * col_mean[s_pos]
                                )
                                if excess <= 0.0:
                                    continue
                                s_frac = seq_to_rel.get(c_sq, w_frac)
                                mono_w = math.exp(
                                    -0.5 * ((s_frac - w_frac) / 0.30) ** 2
                                )
                                seq_mass[c_sq] = (
                                    seq_mass.get(c_sq, 0.0) + excess * mono_w
                                )
            if seq_mass:
                top_seqs = [
                    sorted(seq_mass.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                ]
            else:
                frac_idx = min(
                    len(chunk_seqs) - 1,
                    int((w_idx / n_words) * len(chunk_seqs)),
                )
                top_seqs = [chunk_seqs[frac_idx]]

            lem, mf, _lp = base.inflector.analyze_surface(word)[0]
            if mf.pos == "UNK":
                loan_meta = loan_surface_to_meta.get(_strip_bare(word))
                if loan_meta is not None:
                    lem, loan_pos = loan_meta
                    mf = GreekMorphFeatures(pos=loan_pos)
                else:
                    mf = GreekMorphFeatures(pos="UNK")
                    lem = word.lower()
            prov = "L" if _strip_bare(lem) in loan_bare_set else "N"

            rel_pos = w_idx / n_words
            alts: list[TokenAlternative] = []
            seen_alt_lem = {_strip_bare(lem)}
            for ab in alt_beams:
                ab_n = max(len(ab), 1)
                for a_i, (a_surf, a_lem, a_sig, a_sc) in enumerate(ab):
                    if abs((a_i / ab_n) - rel_pos) <= 0.25:
                        bl = _strip_bare(a_lem)
                        if bl not in seen_alt_lem and a_sig.startswith(
                            ("N-", "V-", "A-", "D-")
                        ):
                            seen_alt_lem.add(bl)
                            alts.append(
                                TokenAlternative(
                                    surface=a_surf,
                                    lemma=a_lem,
                                    morph_sig=a_sig,
                                    score=a_sc,
                                    provenance="N",
                                )
                            )
                            if len(alts) >= 3:
                                break
                if len(alts) >= 3:
                    break

            out_tokens.append(
                GeneratedToken(
                    seq=w_idx,
                    surface=word,
                    lemma=lem,
                    morph=mf,
                    coptic_seqs=sorted(top_seqs),
                    provenance=prov,
                    confidence=round(
                        1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, best_score)))), 4
                    ),
                    alternatives=alts,
                )
            )

        if base.weights.multi_morpheme_align and out_tokens:
            prim = [t.coptic_seqs[0] for t in out_tokens if t.coptic_seqs]
            if len(prim) == len(out_tokens):
                spans = assign_bound_group_coptic_seqs(prim, morphemes)
                out_tokens = [
                    tok.model_copy(update={"coptic_seqs": sp})
                    for tok, sp in zip(out_tokens, spans, strict=True)
                ]

        alt_strings = [
            base._restore_surface_sentence(txt) for _, txt, _ in ranked[:3] if txt
        ]
        return out_tokens, alt_strings

    def decode_unit(
        self,
        unit: CopticUnit,
        *,
        trace_out: list[ChunkTrace] | None = None,
    ) -> GeneratedUnit:
        """Deterministically decode one Coptic unit using kNN-MT beam search."""
        base = self.base_decoder
        legacy_engine = base._inference_generation != "v5"
        engine_token = bind_legacy_inference(legacy_engine)
        try:
            chunks = split_coptic_unit_for_neural(
                unit,
                max_morphemes=base.weights.max_morphemes,
                min_tail_morphemes=base.weights.min_tail_morphemes,
                legacy_clause_split=legacy_engine,
            )
            all_tokens: list[GeneratedToken] = []
            all_alts: list[str] = []
            for ch_idx, ch_ms in enumerate(chunks):
                v1_greek = base._v1_draft_for_chunk(unit, ch_ms)
                ch_toks, ch_alts = self._decode_chunk(
                    ch_ms,
                    domain_tag="<DOM_NT>",
                    v1_chunk_greek=v1_greek,
                    trace_out=trace_out,
                    unit_id=unit.unit_id,
                    chunk_idx=ch_idx,
                )
                for tok in ch_toks:
                    all_tokens.append(tok.model_copy(update={"seq": len(all_tokens)}))
                if ch_alts:
                    all_alts.append(ch_alts[0])

            greek_text = " ".join(t.surface for t in all_tokens)
            return GeneratedUnit(
                unit_id=unit.unit_id,
                coptic_source_id=unit.source_id,
                coptic_text=unit.normalized_text,
                greek_text=greek_text,
                tokens=all_tokens,
                clause_alternatives=all_alts[:4],
            )
        finally:
            reset_legacy_inference(engine_token)

    def decode_unit_with_trace(
        self, unit: CopticUnit
    ) -> tuple[GeneratedUnit, list[ChunkTrace], UnitTrace]:
        """Decode one unit and return ``(GeneratedUnit, chunk_traces, UnitTrace)``."""
        chunk_traces: list[ChunkTrace] = []
        gen = self.decode_unit(unit, trace_out=chunk_traces)
        ut = UnitTrace(
            unit_id=unit.unit_id,
            model_id="knn_mt_v5",
            coptic_text=unit.normalized_text,
            selected_text=gen.greek_text,
            chunks=chunk_traces,
        )
        return gen, chunk_traces, ut


def write_chunk_traces_jsonl(traces: Sequence[ChunkTrace], path: Path) -> None:
    """Persist ``ChunkTrace`` records as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")


def load_chunk_traces_jsonl(path: Path) -> list[ChunkTrace]:
    """Load ``ChunkTrace`` records from a JSONL file."""
    out: list[ChunkTrace] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(ChunkTrace.model_validate_json(s))
    return out


# Keep dataclasses imported cleanly for type checkers / downstream callers
_ = dataclasses
