# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""Wave 2B full pipeline: Hybrid MBR tuning (NT Dev only), Clause Splicing & Round-Trip.

Strict zero-leakage protocol:
- All MBR hyperparameters (posterior mode, temperature tau, LM weight beta, utility
  mix, generator weights, hybrid weights) are tuned STRICTLY on NT Dev (51 verses).
- NT Holdout (41 verses) and P.Oxy. 1/654/655 (20 units / 29 spans) are evaluated
  blindly using locked NT Dev-selected configurations only.
- Reuses Wave 1 cached pools on disk (``oracle``, ``knn_mt``, ``pbsmt``,
  ``greek_tagger``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    CONTENT_POS,
    FRAGMENT_CLAUSE_MAP_REL,
    NtHoldoutMetrics,
    SpanEvalSummary,
    _AttestedGreekLemmatiser,
    _lcs_len,
    _morph_matches,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    evaluate_poxy_fragments_detailed,
    normalize_polytonic_surface,
    score_fragment_span_lacuna_aware,
)
from zetodos_thomas.eval.oracle import (
    _align_chunk_candidates_with_decoder,
    _build_loan_surface_to_meta,
    analyze_greek_text_tokens,
    load_unit_traces_jsonl,
)
from zetodos_thomas.experiments.mbr.clause_splicer import (
    ClauseSpliceConfig,
    ClauseSpliceResult,
    rescore_candidates_with_v5,
    splice_and_rescore_chunk,
)
from zetodos_thomas.experiments.mbr.roundtrip import (
    RoundTripChunkRecord,
    compute_roundtrip_gap_deltas,
    load_roundtrip_jsonl,
    save_roundtrip_jsonl,
    verify_chunk_roundtrip,
)
from zetodos_thomas.experiments.mbr.selector import (
    MbrConfig,
    QualityAwareMbrSelector,
    _MergedCandidate,
    canonical_generator_family,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import (
    NON_SYNOPTIC_POXY_THOMAS_UNITS,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit

DEFAULT_OUT_DIR_REL = Path("data/experiments/mbr")
MODEL_V5_REL = Path("data/mappings/model-v5")
TAGGER_REL = Path("data/experiments/greek_tagger/morph_tagger.json")

PrecomputedPool = dict[
    tuple[str, int],
    tuple[
        list[_MergedCandidate],
        list[list[float]],
        list[list[float]],
        list[list[float]],
    ],
]


def _cnt_int(counts: Mapping[str, object], key: str) -> int:
    val = counts.get(key, 0)
    return int(val) if isinstance(val, int | float) else 0


class _StaticUnitDecoder:
    """Minimal ``DecoderProtocol`` wrapper over precomputed ``GeneratedUnit`` map."""

    def __init__(self, by_id: dict[str, GeneratedUnit]) -> None:
        self._by_id = by_id

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        return self._by_id[unit.unit_id]


def _load_chunk_traces_jsonl(path: Path) -> dict[tuple[str, int], ChunkTrace]:
    out: dict[tuple[str, int], ChunkTrace] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ch = ChunkTrace.model_validate(json.loads(line))
            out[(ch.unit_id, ch.chunk_idx)] = ch
    return out


def _load_v5_chunk_traces(
    path: Path,
) -> tuple[list[UnitTrace], dict[tuple[str, int], ChunkTrace]]:
    unit_traces = load_unit_traces_jsonl(path)
    by_key: dict[tuple[str, int], ChunkTrace] = {}
    for ut in unit_traces:
        for ch in ut.chunks:
            by_key[(ch.unit_id, ch.chunk_idx)] = ch
    return unit_traces, by_key


def _load_nt_split_pairs(
    repo_root: Path,
    coptic_analyzer: CopticAnalyzer,
    role: PassageRole,
) -> list[tuple[CopticUnit, GreekUnit]]:
    downloads = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    target_ids = {uid for p in split.passages if p.role is role for uid in p.unit_ids}
    raw_pairs = pair_horner_morphgnt(
        sword_root=downloads / "sword",
        morphgnt_dir=downloads / "morphgnt-sblgnt",
    )
    selected = [(c_u, g_u) for c_u, g_u in raw_pairs if g_u.unit_id in target_ids]
    analyzed_c = coptic_analyzer.analyze_units([c for c, _ in selected])
    c_by_id = {c.unit_id: c for c in analyzed_c}
    return [(c_by_id[g.unit_id], g) for _, g in selected if g.unit_id in c_by_id]


def _dedup_v5_chunk_candidates(ch: ChunkTrace) -> list[ScoredCandidate]:
    """Deduplicate Wave 1A v5 candidates across stages, keeping richest features."""
    by_norm: dict[str, ScoredCandidate] = {}
    order: list[str] = []
    sel_norm = normalize_greek_target(ch.selected_text)
    for c in ch.candidates:
        norm = normalize_greek_target(c.text)
        if not norm:
            continue
        tagged = c.model_copy(update={"source_generator": "v5"})
        if norm not in by_norm:
            order.append(norm)
            by_norm[norm] = tagged
        else:
            prev = by_norm[norm]
            if norm == sel_norm:
                if c.stage == ch.selected_stage:
                    by_norm[norm] = tagged
            elif prev.stage != ch.selected_stage:
                by_norm[norm] = tagged
    return [by_norm[k] for k in order]


def _dedup_generator_candidates(
    ch: ChunkTrace | None,
    gen_label: str,
) -> list[ScoredCandidate]:
    if ch is None:
        return []
    by_norm: dict[str, ScoredCandidate] = {}
    order: list[str] = []
    for c in ch.candidates:
        norm = normalize_greek_target(c.text)
        if not norm:
            continue
        tagged = c.model_copy(update={"source_generator": gen_label})
        if norm not in by_norm:
            order.append(norm)
            by_norm[norm] = tagged
        else:
            prev_sc = by_norm[norm].total_score
            cur_sc = c.total_score
            if cur_sc is not None and (prev_sc is None or cur_sc > prev_sc):
                by_norm[norm] = tagged
    return [by_norm[k] for k in order]


def _enrich_pbsmt_with_v5_scores(
    decoder: NeuralKoineDecoder,
    morphemes: Sequence[CopticMorpheme],
    pbsmt_cands: Sequence[ScoredCandidate],
    existing_norms: set[str],
    *,
    domain_tag: str = "<DOM_NT>",
) -> list[ScoredCandidate]:
    """Score PBSMT-only candidates with frozen model-v5 for feature parity."""
    if not pbsmt_cands:
        return []
    to_score: list[ScoredCandidate] = []
    passthrough: list[ScoredCandidate] = []
    for c in pbsmt_cands:
        norm = normalize_greek_target(c.text)
        if not norm:
            continue
        if norm in existing_norms or "fwd_n" in c.features:
            passthrough.append(c)
        else:
            to_score.append(c)

    if not to_score:
        return list(passthrough)

    rescored = rescore_candidates_with_v5(
        decoder,
        morphemes,
        [c.text for c in to_score],
        source_generator="pbsmt",
        stage_name="pbsmt_v5_scored",
        domain_tag=domain_tag,
    )
    by_norm_v5 = {normalize_greek_target(r.text): r for r in rescored}
    merged_out: list[ScoredCandidate] = list(passthrough)
    for orig in to_score:
        norm = normalize_greek_target(orig.text)
        v5_r = by_norm_v5.get(norm)
        if v5_r is not None:
            feats = dict(orig.features)
            feats.update(v5_r.features)
            merged_out.append(
                v5_r.model_copy(
                    update={
                        "source_generator": "pbsmt",
                        "stage": orig.stage,
                        "features": feats,
                    }
                )
            )
        else:
            merged_out.append(orig)
    return merged_out


def _text_to_generated_tokens(
    text: str,
    ch_ms: Sequence[CopticMorpheme],
    decoder: NeuralKoineDecoder,
) -> list[GeneratedToken]:
    legacy = decoder._inference_generation != "v5"
    lmap = _build_loan_surface_to_meta(
        ch_ms,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
    )
    non_punct_seqs = [m.seq for m in ch_ms if m.pos != "PUNCT"] or [
        m.seq for m in ch_ms
    ]
    return analyze_greek_text_tokens(
        text,
        decoder.inflector,
        loan_surface_to_meta=lmap,
        default_coptic_seqs=non_punct_seqs,
    )


def _build_nt_generated_units(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    v5_traces: Sequence[UnitTrace],
    selected_text_by_chunk: Mapping[tuple[str, int], str],
    decoder: NeuralKoineDecoder,
    tok_cache: dict[tuple[str, int, str], list[GeneratedToken]],
) -> dict[str, GeneratedUnit]:
    c_by_id = {c.unit_id: c for c, _ in pairs}
    out: dict[str, GeneratedUnit] = {}
    for ut in v5_traces:
        c_unit = c_by_id[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        all_toks: list[GeneratedToken] = []
        for ch in ut.chunks:
            txt = selected_text_by_chunk[(ch.unit_id, ch.chunk_idx)]
            norm = normalize_greek_target(txt)
            ckey = (ch.unit_id, ch.chunk_idx, norm)
            ch_toks = tok_cache.get(ckey)
            if ch_toks is None:
                ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
                ch_toks = _text_to_generated_tokens(norm, ch_ms, decoder)
                tok_cache[ckey] = ch_toks
            for tok in ch_toks:
                all_toks.append(tok.model_copy(update={"seq": len(all_toks)}))
        out[ut.unit_id] = GeneratedUnit(
            unit_id=ut.unit_id,
            coptic_source_id=c_unit.source_id,
            coptic_text=c_unit.normalized_text,
            greek_text=" ".join(t.surface for t in all_toks),
            tokens=all_toks,
        )
    return out


def _evaluate_nt_pairs(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    generated_by_id: Mapping[str, GeneratedUnit],
) -> NtHoldoutMetrics:
    non_empty = 0
    under_translated = 0
    cl_matched = cl_pred = cl_gold = cl_ord_matched = 0
    all_matched = all_pred = all_gold = 0
    surf_matched = surf_pred = surf_gold = surf_ord_matched = 0
    morph_checked = morph_ok = 0
    refs: list[str] = []
    hyps: list[str] = []

    for _c_u, g_unit in pairs:
        gen = generated_by_id[g_unit.unit_id]
        if gen.greek_text.strip() and gen.tokens:
            non_empty += 1
        refs.append(
            g_unit.normalized_text or " ".join(t.surface for t in g_unit.tokens)
        )
        hyps.append(gen.greek_text)

        p_content = [
            _norm_lemma(t.lemma) for t in gen.tokens if t.morph.pos in CONTENT_POS
        ]
        g_content = [
            _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
        ]
        m_c, p_c, g_c = _multiset_overlap(p_content, g_content)
        cl_matched += m_c
        cl_pred += p_c
        cl_gold += g_c
        cl_ord_matched += _lcs_len(p_content, g_content)
        if g_c >= 4 and p_c < int(0.75 * g_c):
            under_translated += 1

        p_all = [_norm_lemma(t.lemma) for t in gen.tokens if t.morph.pos != "X-"]
        g_all = [_norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos != "X-"]
        m_a, p_a, g_a = _multiset_overlap(p_all, g_all)
        all_matched += m_a
        all_pred += p_a
        all_gold += g_a

        p_surf = [
            normalize_polytonic_surface(t.surface)
            for t in gen.tokens
            if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
        ]
        g_surf = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_unit.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        m_s, p_s, g_s = _multiset_overlap(p_surf, g_surf)
        surf_matched += m_s
        surf_pred += p_s
        surf_gold += g_s
        surf_ord_matched += _lcs_len(p_surf, g_surf)

        used_gold: set[int] = set()
        for pt in gen.tokens:
            if pt.morph.pos == "X-":
                continue
            plem = _norm_lemma(pt.lemma)
            for idx, gt in enumerate(g_unit.tokens):
                if idx in used_gold or gt.morph.pos == "X-":
                    continue
                if _norm_lemma(gt.lemma) == plem:
                    used_gold.add(idx)
                    morph_checked += 1
                    if _morph_matches(pt, gt.morph):
                        morph_ok += 1
                    break

    cp, cr, cf1 = _prf(cl_matched, cl_pred, cl_gold)
    cl_ord_p, cl_ord_r, cl_ord_f1 = _prf(cl_ord_matched, cl_pred, cl_gold)
    _, _, af1 = _prf(all_matched, all_pred, all_gold)
    _, _, sf1 = _prf(surf_matched, surf_pred, surf_gold)
    _, _, s_ord_f1 = _prf(surf_ord_matched, surf_pred, surf_gold)
    return NtHoldoutMetrics(
        unit_count=len(pairs),
        coverage=round(non_empty / max(len(pairs), 1), 4),
        ordered_content_lemma_precision=cl_ord_p,
        ordered_content_lemma_recall=cl_ord_r,
        ordered_content_lemma_f1=cl_ord_f1,
        ordered_inflected_surface_f1=s_ord_f1,
        morph_accuracy_on_matched_lemmas=round(morph_ok / max(morph_checked, 1), 4),
        chrf_pp=compute_chrf_pp(refs, hyps),
        bleu_4=compute_bleu_4(refs, hyps),
        content_lemma_precision=cp,
        content_lemma_recall=cr,
        content_lemma_f1=cf1,
        all_token_lemma_f1=af1,
        inflected_surface_f1=sf1,
        content_length_ratio=round(cl_pred / max(cl_gold, 1), 4),
        under_translated_count=under_translated,
    )


def _cand_ord_lemma_f1(
    tokens: Sequence[GeneratedToken],
    gold_unit: GreekUnit,
) -> float:
    p_content = [_norm_lemma(t.lemma) for t in tokens if t.morph.pos in CONTENT_POS]
    g_content = [
        _norm_lemma(t.lemma) for t in gold_unit.tokens if t.morph.pos in CONTENT_POS
    ]
    _, _, f1 = _prf(_lcs_len(p_content, g_content), len(p_content), len(g_content))
    return f1


def _evaluate_nt_pool_oracle(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    v5_traces: Sequence[UnitTrace],
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    decoder: NeuralKoineDecoder,
    tok_cache: dict[tuple[str, int, str], list[GeneratedToken]],
) -> tuple[NtHoldoutMetrics, dict[str, tuple[str, str, float]]]:
    """Select exact per-chunk oracle candidate maximizing Ord Lemma F1."""
    c_by_id = {c.unit_id: c for c, _ in pairs}
    g_by_id = {g.unit_id: g for _, g in pairs}
    oracle_texts: dict[tuple[str, int], str] = {}
    oracle_info: dict[str, tuple[str, str, float]] = {}

    for ut in v5_traces:
        c_unit = c_by_id[ut.unit_id]
        g_unit = g_by_id[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        for ch in ut.chunks:
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            cands = pool_by_chunk[(ch.unit_id, ch.chunk_idx)]
            best_norm = normalize_greek_target(ch.selected_text)
            best_gen = "v5"
            best_f1 = -1.0
            seen: set[str] = set()
            for c in cands:
                norm = normalize_greek_target(c.text)
                if not norm or norm in seen:
                    continue
                seen.add(norm)
                ckey = (ch.unit_id, ch.chunk_idx, norm)
                toks = tok_cache.get(ckey)
                if toks is None:
                    toks = _text_to_generated_tokens(norm, ch_ms, decoder)
                    tok_cache[ckey] = toks
                f1 = _cand_ord_lemma_f1(toks, g_unit)
                if f1 > best_f1 + 1e-9:
                    best_f1 = f1
                    best_norm = norm
                    best_gen = canonical_generator_family(c.source_generator)
            oracle_texts[(ch.unit_id, ch.chunk_idx)] = best_norm
            oracle_info[ut.unit_id] = (best_norm, best_gen, best_f1)

    gen_units = _build_nt_generated_units(
        pairs, v5_traces, oracle_texts, decoder, tok_cache
    )
    return _evaluate_nt_pairs(pairs, gen_units), oracle_info


def _build_poxy_generated_units(
    thomas_units: Mapping[str, CopticUnit],
    poxy_traces: Sequence[UnitTrace],
    selected_text_by_chunk: Mapping[tuple[str, int], str],
    decoder: NeuralKoineDecoder,
    align_cache: dict[tuple[str, int, str], list[GeneratedToken]],
) -> dict[str, GeneratedUnit]:
    """Reconstruct P.Oxy. GeneratedUnits with exact cross-attention token alignment."""
    out: dict[str, GeneratedUnit] = {}
    legacy = decoder._inference_generation != "v5"
    for ut in poxy_traces:
        c_unit = thomas_units[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        all_toks: list[GeneratedToken] = []
        for ch in ut.chunks:
            txt = selected_text_by_chunk[(ch.unit_id, ch.chunk_idx)]
            norm = normalize_greek_target(txt)
            ckey = (ch.unit_id, ch.chunk_idx, norm)
            ch_toks = align_cache.get(ckey)
            if ch_toks is None:
                ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
                lmap = _build_loan_surface_to_meta(
                    ch_ms,
                    ccl_lexicon=decoder.ccl_lexicon,
                    paradigm_inflector=decoder.paradigm_inflector,
                    legacy=legacy,
                )
                aligned = _align_chunk_candidates_with_decoder(
                    decoder,
                    ch_ms,
                    [ScoredCandidate(text=norm)],
                    loan_surface_to_meta=lmap,
                )
                ch_toks = aligned.get(norm, [])
                align_cache[ckey] = ch_toks
            for tok in ch_toks:
                all_toks.append(tok.model_copy(update={"seq": len(all_toks)}))
        out[ut.unit_id] = GeneratedUnit(
            unit_id=ut.unit_id,
            coptic_source_id=c_unit.source_id,
            coptic_text=c_unit.normalized_text,
            greek_text=" ".join(t.surface for t in all_toks),
            tokens=all_toks,
        )
    return out


def _eval_poxy_map(
    repo_root: Path,
    by_id: dict[str, GeneratedUnit],
) -> tuple[dict[str, Any], list[SpanEvalSummary]]:
    cv, ns, sy, dv, ov, spans = evaluate_poxy_fragments_detailed(
        repo_root=repo_root,
        decoder=_StaticUnitDecoder(by_id),
    )
    return (
        {
            "convergent": cv.model_dump(),
            "convergent_non_synoptic": ns.model_dump(),
            "convergent_synoptic": sy.model_dump(),
            "divergent": dv.model_dump(),
            "overall": ov.model_dump(),
        },
        spans,
    )


def _evaluate_poxy_pool_oracle(
    *,
    repo_root: Path,
    thomas_units: Mapping[str, CopticUnit],
    poxy_traces: Sequence[UnitTrace],
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    decoder: NeuralKoineDecoder,
    align_cache: dict[tuple[str, int, str], list[GeneratedToken]],
    clause_map: FragmentClauseMap,
    frag_by_id: Mapping[str, Any],
    lemmatiser: _AttestedGreekLemmatiser,
) -> tuple[dict[str, Any], dict[str, tuple[str, str, float]]]:
    """Compute exact P.Oxy. pool oracle (choosing best candidate per chunk/span)."""
    # Identify partial chunks needing cross-attention alignment
    partial_chunks: set[tuple[str, int]] = set()
    spans_by_unit: dict[str, list[Any]] = defaultdict(list)
    tr_by_uid = {ut.unit_id: ut for ut in poxy_traces}
    for sp in clause_map.spans:
        spans_by_unit[sp.unit_id].append(sp)
        ut = tr_by_uid.get(sp.unit_id)
        if ut is None:
            continue
        sp_seqs = set(range(sp.coptic_start, sp.coptic_end))
        for ch in ut.chunks:
            ch_seqs = set(ch.coptic_seqs)
            if (ch_seqs & sp_seqs) and not (ch_seqs <= sp_seqs):
                partial_chunks.add((ch.unit_id, ch.chunk_idx))

    legacy = decoder._inference_generation != "v5"
    # Pre-align all uncached unique candidates for partial chunks in one batch per chunk
    for ut in poxy_traces:
        c_unit = thomas_units[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        for ch in ut.chunks:
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            lmap = _build_loan_surface_to_meta(
                ch_ms,
                ccl_lexicon=decoder.ccl_lexicon,
                paradigm_inflector=decoder.paradigm_inflector,
                legacy=legacy,
            )
            cands = pool_by_chunk[(ch.unit_id, ch.chunk_idx)]
            missing: list[ScoredCandidate] = []
            seen: set[str] = set()
            for c in cands:
                norm = normalize_greek_target(c.text)
                if not norm or norm in seen:
                    continue
                seen.add(norm)
                if (ch.unit_id, ch.chunk_idx, norm) not in align_cache:
                    missing.append(c)
            if missing:
                if (ch.unit_id, ch.chunk_idx) in partial_chunks:
                    aligned = _align_chunk_candidates_with_decoder(
                        decoder, ch_ms, missing, loan_surface_to_meta=lmap
                    )
                    for norm, toks in aligned.items():
                        align_cache[(ch.unit_id, ch.chunk_idx, norm)] = toks
                else:
                    non_punct = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
                        ch.coptic_seqs
                    )
                    for c in missing:
                        norm = normalize_greek_target(c.text)
                        align_cache[(ch.unit_id, ch.chunk_idx, norm)] = (
                            analyze_greek_text_tokens(
                                norm,
                                decoder.inflector,
                                loan_surface_to_meta=lmap,
                                default_coptic_seqs=non_punct,
                            )
                        )

    # Pick candidate maximizing mean span Ord Lemma F1 (+ clear char F1 tie-break)
    oracle_texts: dict[tuple[str, int], str] = {}
    oracle_span_info: dict[str, tuple[str, str, float]] = {}

    for ut in poxy_traces:
        c_unit = thomas_units[ut.unit_id]
        u_spans = spans_by_unit.get(ut.unit_id, [])
        for ch in ut.chunks:
            ch_seqs = set(ch.coptic_seqs)
            rel_spans = [
                sp
                for sp in u_spans
                if set(range(sp.coptic_start, sp.coptic_end)) & ch_seqs
            ]
            if not rel_spans:
                oracle_texts[(ch.unit_id, ch.chunk_idx)] = normalize_greek_target(
                    ch.selected_text
                )
                continue

            cands = pool_by_chunk[(ch.unit_id, ch.chunk_idx)]
            best_norm = normalize_greek_target(ch.selected_text)
            best_gen = "v5"
            best_obj = (-1.0, -1.0)
            seen_n: set[str] = set()
            for c in cands:
                norm = normalize_greek_target(c.text)
                if not norm or norm in seen_n:
                    continue
                seen_n.add(norm)
                toks = align_cache.get((ch.unit_id, ch.chunk_idx, norm), [])
                ord_sum = 0.0
                char_sum = 0.0
                for sp in rel_spans:
                    sp_seqs = set(range(sp.coptic_start, sp.coptic_end))
                    sp_toks = [t for t in toks if set(t.coptic_seqs) & sp_seqs]
                    c_slice = c_unit.morphemes[sp.coptic_start : sp.coptic_end]
                    loans = [
                        (m.seq, m.lemma or m.norm)
                        for m in c_slice
                        if m.lang == "Greek"
                        and m.pos in {"N", "NPROP", "V", "VSTAT", "ADV"}
                    ]
                    tx = frag_by_id[sp.transcription_id]
                    counts, _ = score_fragment_span_lacuna_aware(
                        span=sp,
                        frag_words=tx.words,
                        pred_tokens=sp_toks,
                        lemmatiser=lemmatiser,
                        greek_loan_morphemes=loans,
                    )
                    _, _, sf1 = _prf(
                        _cnt_int(counts, "so_ord_matched"),
                        _cnt_int(counts, "so_pred"),
                        _cnt_int(counts, "so_gold"),
                    )
                    _, _, cf1 = _prf(
                        _cnt_int(counts, "clr_m"),
                        _cnt_int(counts, "clr_pa"),
                        _cnt_int(counts, "clr_tot"),
                    )
                    ord_sum += sf1
                    char_sum += cf1
                obj = (ord_sum / len(rel_spans), char_sum / len(rel_spans))
                if obj > best_obj:
                    best_obj = obj
                    best_norm = norm
                    best_gen = canonical_generator_family(c.source_generator)
            oracle_texts[(ch.unit_id, ch.chunk_idx)] = best_norm
            oracle_span_info[f"{ch.unit_id}#{ch.chunk_idx}"] = (
                best_norm,
                best_gen,
                round(best_obj[0], 4),
            )

    gen_units = _build_poxy_generated_units(
        thomas_units, poxy_traces, oracle_texts, decoder, align_cache
    )
    poxy_metrics, _ = _eval_poxy_map(repo_root, gen_units)
    return poxy_metrics, oracle_span_info


def _precompute_split_matrices(
    selector: QualityAwareMbrSelector,
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    *,
    symmetric_chrf: bool = True,
) -> dict[
    tuple[str, int],
    tuple[
        list[_MergedCandidate],
        list[list[float]],
        list[list[float]],
        list[list[float]],
    ],
]:
    out: dict[
        tuple[str, int],
        tuple[
            list[_MergedCandidate],
            list[list[float]],
            list[list[float]],
            list[list[float]],
        ],
    ] = {}
    for key, cands in pool_by_chunk.items():
        out[key] = selector.precompute_chunk(
            cands, chrf_beta=2.0, symmetric_chrf=symmetric_chrf
        )
    return out


def _select_split_with_config(
    selector: QualityAwareMbrSelector,
    precomp: Mapping[
        tuple[str, int],
        tuple[
            list[_MergedCandidate],
            list[list[float]],
            list[list[float]],
            list[list[float]],
        ],
    ],
    config: MbrConfig,
) -> tuple[
    dict[tuple[str, int], str], dict[tuple[str, int], dict[str, dict[str, float]]]
]:
    """Run MBR over precomputed chunks, returning winner texts & exported features."""
    winners: dict[tuple[str, int], str] = {}
    exported_feats: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    for key, (merged, l_mat, c_mat, m_mat) in precomp.items():
        res = selector.score_precomputed(merged, l_mat, c_mat, m_mat, config=config)
        winners[key] = res.selected.norm_text if res.selected is not None else ""
        exported_feats[key] = {
            r.norm_text: {k: v for k, v in r.features.items() if k.startswith("mbr_")}
            for r in res.ranked
        }
    return winners, exported_feats


def _dev_objective(m: NtHoldoutMetrics) -> tuple[float, float, float]:
    """Composite Dev objective prioritizing Ord Lemma F1 + chrF++ + Surf F1."""
    comp = (
        0.55 * m.ordered_content_lemma_f1
        + 0.25 * m.chrf_pp
        + 0.20 * m.ordered_inflected_surface_f1
    )
    return (round(comp, 6), m.ordered_content_lemma_f1, m.chrf_pp)


def _tune_mbr_strictly_on_dev(
    *,
    label: str,
    is_multi_gen: bool,
    selector: QualityAwareMbrSelector,
    dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    dev_traces: Sequence[UnitTrace],
    dev_pool: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    decoder: NeuralKoineDecoder,
    tok_cache: dict[tuple[str, int, str], list[GeneratedToken]],
    include_rt_grid: bool = False,
) -> tuple[MbrConfig, MbrConfig, MbrConfig, list[dict[str, Any]]]:
    """Grid-search MBR hyperparameters STRICTLY on NT Dev (51 verses).

    Uses precomputed per-candidate exact LCS counts for fast corpus-level
    shortlisting, then exact ``_evaluate_nt_pairs`` (including chrF++ & BLEU-4)
    on the top-24 shortlisted configs.
    Returns ``(best_pure_mbr, best_hybrid_mbr, best_hybrid_rt_mbr, sweep_log)``.
    """
    precomp_sym = _precompute_split_matrices(selector, dev_pool, symmetric_chrf=True)
    precomp_dir = _precompute_split_matrices(selector, dev_pool, symmetric_chrf=False)

    # Precompute exact per-candidate (ord_lem_m, cl_p, cl_g, ord_surf_m, s_p, s_g)
    c_by_id = {c.unit_id: c for c, _ in dev_pairs}
    g_by_id = {g.unit_id: g for _, g in dev_pairs}
    fast_counts: dict[tuple[str, int, str], tuple[int, int, int, int, int, int]] = {}
    for ut in dev_traces:
        c_unit = c_by_id[ut.unit_id]
        g_unit = g_by_id[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        g_content = [
            _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
        ]
        g_surf = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_unit.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        for ch in ut.chunks:
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            merged = precomp_sym[(ch.unit_id, ch.chunk_idx)][0]
            for mc in merged:
                ckey = (ch.unit_id, ch.chunk_idx, mc.norm_text)
                toks = tok_cache.get(ckey)
                if toks is None:
                    toks = _text_to_generated_tokens(mc.norm_text, ch_ms, decoder)
                    tok_cache[ckey] = toks
                p_content = [
                    _norm_lemma(t.lemma) for t in toks if t.morph.pos in CONTENT_POS
                ]
                p_surf = [
                    normalize_polytonic_surface(t.surface)
                    for t in toks
                    if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
                ]
                fast_counts[ckey] = (
                    _lcs_len(p_content, g_content),
                    len(p_content),
                    len(g_content),
                    _lcs_len(p_surf, g_surf),
                    len(p_surf),
                    len(g_surf),
                )

    def _fast_proxy_score(cfg: MbrConfig) -> float:
        pc = precomp_sym if cfg.symmetric_chrf else precomp_dir
        winners, _ = _select_split_with_config(selector, pc, cfg)
        lm = lp = lg = sm = sp = sg = 0
        for (uid, cid), norm in winners.items():
            a, b, c, d, e, f = fast_counts[(uid, cid, norm)]
            lm += a
            lp += b
            lg += c
            sm += d
            sp += e
            sg += f
        _, _, lf1 = _prf(lm, lp, lg)
        _, _, sf1 = _prf(sm, sp, sg)
        return 0.65 * lf1 + 0.35 * sf1

    def _eval_cfg(cfg: MbrConfig) -> NtHoldoutMetrics:
        pc = precomp_sym if cfg.symmetric_chrf else precomp_dir
        winners, _ = _select_split_with_config(selector, pc, cfg)
        gen_units = _build_nt_generated_units(
            dev_pairs, dev_traces, winners, decoder, tok_cache
        )
        return _evaluate_nt_pairs(dev_pairs, gen_units)

    def _pick_best_from_list(
        stage_name: str,
        cfgs: Sequence[tuple[str, MbrConfig]],
        top_k: int = 24,
    ) -> tuple[MbrConfig, tuple[float, float, float], NtHoldoutMetrics]:
        scored_fast = [(_fast_proxy_score(cfg), tag, cfg) for tag, cfg in cfgs]
        scored_fast.sort(key=lambda item: item[0], reverse=True)
        shortlist = scored_fast[:top_k]
        best_cfg = shortlist[0][2]
        best_obj = (-1.0, -1.0, -1.0)
        best_m = _eval_cfg(best_cfg)
        best_obj = _dev_objective(best_m)
        for _fast, tag, cfg in shortlist:
            m = _eval_cfg(cfg)
            obj = _dev_objective(m)
            if obj > best_obj:
                best_obj = obj
                best_cfg = cfg
                best_m = m
                sweep_log.append(
                    {
                        "stage": stage_name,
                        "tag": tag,
                        "dev_ord_f1": m.ordered_content_lemma_f1,
                        "dev_surf_f1": m.ordered_inflected_surface_f1,
                        "dev_chrf": m.chrf_pp,
                        "dev_bleu4": m.bleu_4,
                        "dev_morph_acc": m.morph_accuracy_on_matched_lemmas,
                        "composite": obj[0],
                    }
                )
        return best_cfg, best_obj, best_m

    sweep_log: list[dict[str, Any]] = []

    # Stage 1: Pure MBR over composite Koine utilities (lem_lcs + chrF++ + morph)
    utility_mixes = [
        (0.50, 0.35, 0.15),
        (0.60, 0.30, 0.10),
        (0.40, 0.45, 0.15),
        (0.45, 0.35, 0.20),
    ]
    taus = [0.10, 0.20, 0.35, 0.60]

    stage1_configs: list[tuple[str, MbrConfig]] = []
    if not is_multi_gen:
        for mode in ("neural", "noisy_channel"):
            betas = [0.0] if mode == "neural" else [0.08, 0.20]
            for tau in taus:
                for beta in betas:
                    for wl, wc, wm in utility_mixes:
                        for sym in (True, False):
                            stage1_configs.append(
                                (
                                    f"pure_{mode}_t{tau}_b{beta}_"
                                    f"u{wl:.2f}-{wc:.2f}-{wm:.2f}_s{int(sym)}",
                                    MbrConfig(
                                        w_lem_lcs=wl,
                                        w_chrf=wc,
                                        w_morph_f1=wm,
                                        symmetric_chrf=sym,
                                        posterior_mode=mode,
                                        tau=tau,
                                        beta_lm=beta,
                                        gamma_fwd=0.0,
                                        gamma_lm=0.0,
                                        gamma_pen=0.0,
                                    ),
                                )
                            )
        # Quality-aware single-generator posterior (no rev_n!)
        for tau in [0.15, 0.30, 0.50]:
            for aq in (0.35, 0.70):
                for wl, wc, wm in utility_mixes:
                    stage1_configs.append(
                        (
                            f"pure_qual_t{tau}_aq{aq}_u{wl:.2f}-{wc:.2f}-{wm:.2f}",
                            MbrConfig(
                                w_lem_lcs=wl,
                                w_chrf=wc,
                                w_morph_f1=wm,
                                symmetric_chrf=True,
                                posterior_mode="multi_gen",
                                tau=tau,
                                beta_lm=0.08,
                                alpha_qual=aq,
                                gamma_fwd=0.0,
                                gamma_lm=0.0,
                                gamma_pen=0.0,
                            ),
                        )
                    )
    else:
        gen_weight_sets = [
            ("v10_k06_p02", {"v5": 1.0, "knn_mt": 0.6, "pbsmt": 0.20, "spliced": 0.15}),
            (
                "v10_k07_p035",
                {"v5": 1.0, "knn_mt": 0.7, "pbsmt": 0.35, "spliced": 0.20},
            ),
            ("v10_k10_p05", {"v5": 1.0, "knn_mt": 1.0, "pbsmt": 0.50, "spliced": 0.25}),
            ("v10_k10_p10", {"v5": 1.0, "knn_mt": 1.0, "pbsmt": 1.00, "spliced": 0.30}),
        ]
        for mode in ("neural", "noisy_channel", "multi_gen"):
            if mode == "multi_gen":
                for gw_name, gw in gen_weight_sets:
                    for unif in (False, True):
                        t_list = [0.25] if unif else [0.15, 0.30, 0.50]
                        aq_list = [0.0] if unif else [0.0, 0.40, 0.75]
                        for tau in t_list:
                            for aq in aq_list:
                                for wl, wc, wm in utility_mixes:
                                    stage1_configs.append(
                                        (
                                            f"pure_mgen_{gw_name}_u{int(unif)}_"
                                            f"t{tau}_aq{aq}_"
                                            f"{wl:.2f}-{wc:.2f}-{wm:.2f}",
                                            MbrConfig(
                                                w_lem_lcs=wl,
                                                w_chrf=wc,
                                                w_morph_f1=wm,
                                                symmetric_chrf=True,
                                                posterior_mode="multi_gen",
                                                tau=tau,
                                                beta_lm=0.08,
                                                alpha_qual=aq,
                                                multi_gen_uniform=unif,
                                                generator_weights=gw,
                                                gamma_fwd=0.0,
                                                gamma_lm=0.0,
                                                gamma_pen=0.0,
                                            ),
                                        )
                                    )
            else:
                betas = [0.0] if mode == "neural" else [0.08, 0.20]
                for tau in [0.15, 0.30, 0.55]:
                    for beta in betas:
                        for wl, wc, wm in utility_mixes:
                            stage1_configs.append(
                                (
                                    f"pure_{mode}_t{tau}_b{beta}_"
                                    f"u{wl:.2f}-{wc:.2f}-{wm:.2f}",
                                    MbrConfig(
                                        w_lem_lcs=wl,
                                        w_chrf=wc,
                                        w_morph_f1=wm,
                                        symmetric_chrf=True,
                                        posterior_mode=mode,
                                        tau=tau,
                                        beta_lm=beta,
                                        gamma_fwd=0.0,
                                        gamma_lm=0.0,
                                        gamma_pen=0.0,
                                    ),
                                )
                            )

    best_pure_cfg, _best_pure_obj, best_pure_m = _pick_best_from_list(
        "pure_mbr", stage1_configs, top_k=24
    )
    print(
        f"[mbr-dev-tune:{label}] Stage 1 pure MBR ({len(stage1_configs)} cfgs): "
        f"mode={best_pure_cfg.posterior_mode} tau={best_pure_cfg.tau} "
        f"aq={best_pure_cfg.alpha_qual} "
        f"u=({best_pure_cfg.w_lem_lcs},{best_pure_cfg.w_chrf},"
        f"{best_pure_cfg.w_morph_f1}) -> "
        f"OrdF1={best_pure_m.ordered_content_lemma_f1:.4f} "
        f"chrF++={best_pure_m.chrf_pp:.4f} "
        f"SurfF1={best_pure_m.ordered_inflected_surface_f1:.4f}",
        flush=True,
    )

    # Stage 2: Quality-Aware Hybrid MBR (strictly tuned on NT Dev 51)
    base_candidates = [best_pure_cfg]
    if best_pure_cfg.posterior_mode != "multi_gen":
        for aq_cand in (0.0, 0.50):
            base_candidates.append(
                best_pure_cfg.model_copy(
                    update={
                        "posterior_mode": "multi_gen",
                        "tau": 0.25,
                        "beta_lm": 0.08 if aq_cand > 0.0 else 0.0,
                        "alpha_qual": aq_cand,
                        "multi_gen_uniform": False,
                        "generator_weights": {
                            "v5": 1.0,
                            "knn_mt": 0.7,
                            "pbsmt": 0.35,
                            "spliced": 0.20,
                        },
                    }
                )
            )

    stage2_configs: list[tuple[str, MbrConfig]] = [("pure_base", best_pure_cfg)]
    for b_idx, base in enumerate(base_candidates):
        for g_fwd in (0.0, 0.10, 0.20, 0.30):
            for g_lm in (0.0, 0.02, 0.05):
                for g_pen in (0.0, 0.05, 0.15, 0.30):
                    neg_opts = (False,) if g_pen == 0.0 else (False, True)
                    for inc_neg in neg_opts:
                        for g_loan_bip in ((0.0, 0.0), (0.15, 0.15), (0.25, 0.25)):
                            stage2_configs.append(
                                (
                                    f"hyb_b{b_idx}_f{g_fwd}_l{g_lm}_p{g_pen}_"
                                    f"n{int(inc_neg)}_lb{g_loan_bip[0]}",
                                    base.model_copy(
                                        update={
                                            "gamma_fwd": g_fwd,
                                            "gamma_lm": g_lm,
                                            "gamma_pen": g_pen,
                                            "include_neg_in_pen": inc_neg,
                                            "gamma_loan": g_loan_bip[0],
                                            "gamma_bip": g_loan_bip[1],
                                        }
                                    ),
                                )
                            )

    best_hybrid_cfg, _best_hyb_obj, best_hybrid_m = _pick_best_from_list(
        "hybrid_mbr", stage2_configs, top_k=24
    )
    print(
        f"[mbr-dev-tune:{label}] Stage 2 hybrid MBR ({len(stage2_configs)} cfgs): "
        f"mode={best_hybrid_cfg.posterior_mode} aq={best_hybrid_cfg.alpha_qual} "
        f"g_fwd={best_hybrid_cfg.gamma_fwd} g_lm={best_hybrid_cfg.gamma_lm} "
        f"g_pen={best_hybrid_cfg.gamma_pen} g_lb={best_hybrid_cfg.gamma_loan} -> "
        f"OrdF1={best_hybrid_m.ordered_content_lemma_f1:.4f} "
        f"chrF++={best_hybrid_m.chrf_pp:.4f} "
        f"SurfF1={best_hybrid_m.ordered_inflected_surface_f1:.4f}",
        flush=True,
    )

    best_rt_cfg = best_hybrid_cfg
    if include_rt_grid:
        rt_configs: list[tuple[str, MbrConfig]] = [("rt_base", best_hybrid_cfg)]
        for g_rt in (0.0, 0.04, 0.10, 0.20, 0.32):
            for g_rt_neg in (0.0, 0.03, 0.08):
                if g_rt == 0.0 and g_rt_neg == 0.0:
                    continue
                rt_configs.append(
                    (
                        f"rt{g_rt}_neg{g_rt_neg}",
                        best_hybrid_cfg.model_copy(
                            update={"gamma_rt": g_rt, "gamma_rt_neg": g_rt_neg}
                        ),
                    )
                )
        best_rt_cfg, _, best_rt_m = _pick_best_from_list(
            "hybrid_mbr_rt", rt_configs, top_k=len(rt_configs)
        )
        print(
            f"[mbr-dev-tune:{label}] Stage 3 hybrid+RT ({len(rt_configs)} cfgs): "
            f"g_rt={best_rt_cfg.gamma_rt} g_rt_neg={best_rt_cfg.gamma_rt_neg} -> "
            f"OrdF1={best_rt_m.ordered_content_lemma_f1:.4f} "
            f"chrF++={best_rt_m.chrf_pp:.4f} "
            f"SurfF1={best_rt_m.ordered_inflected_surface_f1:.4f}",
            flush=True,
        )

    return best_pure_cfg, best_hybrid_cfg, best_rt_cfg, sweep_log


def _attach_rt_features(
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    rt_records: Sequence[RoundTripChunkRecord],
) -> dict[tuple[str, int], list[ScoredCandidate]]:
    rt_by_chunk: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    for rec in rt_records:
        rt_by_chunk[(rec.unit_id, rec.chunk_idx)] = {
            c.norm_text: dict(c.features) for c in rec.candidates
        }
    out: dict[tuple[str, int], list[ScoredCandidate]] = {}
    for key, cands in pool_by_chunk.items():
        rmap = rt_by_chunk.get(key, {})
        enriched: list[ScoredCandidate] = []
        for c in cands:
            norm = normalize_greek_target(c.text)
            rf = rmap.get(norm)
            if rf:
                nf = dict(c.features)
                nf.update(rf)
                enriched.append(c.model_copy(update={"features": nf}))
            else:
                enriched.append(c)
        out[key] = enriched
    return out


def _attach_mbr_to_rt_records(
    rt_records: Sequence[RoundTripChunkRecord],
    mbr_feats_by_chunk: Mapping[tuple[str, int], Mapping[str, Mapping[str, float]]],
) -> list[RoundTripChunkRecord]:
    out: list[RoundTripChunkRecord] = []
    for rec in rt_records:
        mmap = mbr_feats_by_chunk.get((rec.unit_id, rec.chunk_idx), {})
        new_cands = []
        for c in rec.candidates:
            mf = mmap.get(c.norm_text)
            if mf:
                nf = dict(c.features)
                nf.update(mf)
                new_cands.append(c.model_copy(update={"features": nf}))
            else:
                new_cands.append(c)
        out.append(rec.model_copy(update={"candidates": new_cands}))
    return out


def _save_spliced_jsonl(
    traces: Sequence[UnitTrace],
    splice_results: Mapping[tuple[str, int], ClauseSpliceResult],
    mbr_feats_by_chunk: Mapping[tuple[str, int], Mapping[str, Mapping[str, float]]],
    rt_by_chunk: Mapping[tuple[str, int], Mapping[str, Mapping[str, float]]],
    path: Path,
) -> Path:
    """Save spliced candidate pool & provenance metadata to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ut in traces:
            for ch in ut.chunks:
                key = (ch.unit_id, ch.chunk_idx)
                sres = splice_results.get(key)
                if sres is None:
                    continue
                mmap = mbr_feats_by_chunk.get(key, {})
                rmap = rt_by_chunk.get(key, {})
                cands_payload = []
                for sc in sres.spliced_candidates:
                    norm = normalize_greek_target(sc.text)
                    feats = dict(sc.features)
                    if norm in rmap:
                        feats.update(rmap[norm])
                    if norm in mmap:
                        feats.update(mmap[norm])
                    meta = sres.spliced_meta.get(norm)
                    cands_payload.append(
                        {
                            **sc.model_copy(update={"features": feats}).model_dump(
                                mode="json"
                            ),
                            "splice_meta": (
                                {
                                    "parent_a_text": meta.parent_a_text,
                                    "parent_a_gen": meta.parent_a_gen,
                                    "parent_b_text": meta.parent_b_text,
                                    "parent_b_gen": meta.parent_b_gen,
                                    "splice_kind": meta.splice_kind,
                                    "clause_boundary_idx": meta.clause_boundary_idx,
                                    "left_segment": meta.left_segment,
                                    "right_segment": meta.right_segment,
                                    "middle_segment": meta.middle_segment,
                                    "boundary_marker": meta.boundary_marker,
                                    "alignment_score": meta.alignment_score,
                                    "cross_generator": meta.cross_generator,
                                }
                                if meta is not None
                                else None
                            ),
                        }
                    )
                row = {
                    "unit_id": ch.unit_id,
                    "chunk_idx": ch.chunk_idx,
                    "coptic_seqs": ch.coptic_seqs,
                    "coptic_text": ch.coptic_text,
                    "num_coptic_clauses": sres.num_coptic_clauses,
                    "n_spliced_candidates": len(cands_payload),
                    "candidates": cands_payload,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _collect_concrete_splice_examples_nt(
    *,
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    traces: Sequence[UnitTrace],
    pool_3way: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    splice_results: Mapping[tuple[str, int], ClauseSpliceResult],
    selected_3way_spliced: Mapping[tuple[str, int], str],
    decoder: NeuralKoineDecoder,
    tok_cache: dict[tuple[str, int, str], list[GeneratedToken]],
) -> list[dict[str, Any]]:
    """Find concrete NT Holdout examples where a spliced candidate improves F1."""
    c_by_id = {c.unit_id: c for c, _ in pairs}
    g_by_id = {g.unit_id: g for _, g in pairs}
    examples: list[dict[str, Any]] = []

    for ut in traces:
        c_unit = c_by_id[ut.unit_id]
        g_unit = g_by_id[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        gold_txt = g_unit.normalized_text or " ".join(t.surface for t in g_unit.tokens)

        for ch in ut.chunks:
            key = (ch.unit_id, ch.chunk_idx)
            sres = splice_results.get(key)
            if sres is None or not sres.spliced_candidates:
                continue
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            v5_sel_norm = normalize_greek_target(ch.selected_text)
            v5_toks = tok_cache.get((ch.unit_id, ch.chunk_idx, v5_sel_norm))
            if v5_toks is None:
                v5_toks = _text_to_generated_tokens(v5_sel_norm, ch_ms, decoder)
                tok_cache[(ch.unit_id, ch.chunk_idx, v5_sel_norm)] = v5_toks
            v5_f1 = _cand_ord_lemma_f1(v5_toks, g_unit)

            # Best non-spliced 3-way oracle F1
            best_3way_f1 = v5_f1
            for c in pool_3way[key]:
                cn = normalize_greek_target(c.text)
                ctoks = tok_cache.get((ch.unit_id, ch.chunk_idx, cn))
                if ctoks is None:
                    ctoks = _text_to_generated_tokens(cn, ch_ms, decoder)
                    tok_cache[(ch.unit_id, ch.chunk_idx, cn)] = ctoks
                f1 = _cand_ord_lemma_f1(ctoks, g_unit)
                if f1 > best_3way_f1:
                    best_3way_f1 = f1

            mbr_win = selected_3way_spliced.get(key, "")
            best_sp: tuple[float, ScoredCandidate] | None = None
            for sc in sres.spliced_candidates:
                sn = normalize_greek_target(sc.text)
                stoks = tok_cache.get((ch.unit_id, ch.chunk_idx, sn))
                if stoks is None:
                    stoks = _text_to_generated_tokens(sn, ch_ms, decoder)
                    tok_cache[(ch.unit_id, ch.chunk_idx, sn)] = stoks
                sf1 = _cand_ord_lemma_f1(stoks, g_unit)
                if best_sp is None or sf1 > best_sp[0]:
                    best_sp = (sf1, sc)

            if best_sp is not None and (
                best_sp[0] > best_3way_f1 + 1e-6 or best_sp[0] > v5_f1 + 0.02
            ):
                sf1, sc = best_sp
                sn = normalize_greek_target(sc.text)
                meta = sres.spliced_meta.get(sn)
                examples.append(
                    {
                        "unit_id": ut.unit_id,
                        "coptic_text": ch.coptic_text,
                        "gold_text": gold_txt,
                        "v5_selected": v5_sel_norm,
                        "v5_f1": round(v5_f1, 4),
                        "pool_3way_oracle_f1": round(best_3way_f1, 4),
                        "spliced_text": sn,
                        "spliced_f1": round(sf1, 4),
                        "gain_vs_v5": round(sf1 - v5_f1, 4),
                        "gain_vs_3way_oracle": round(sf1 - best_3way_f1, 4),
                        "selected_by_mbr": sn == mbr_win,
                        "parent_a": meta.parent_a_text if meta else "",
                        "parent_a_gen": meta.parent_a_gen if meta else "",
                        "parent_b": meta.parent_b_text if meta else "",
                        "parent_b_gen": meta.parent_b_gen if meta else "",
                        "splice_kind": meta.splice_kind if meta else "",
                        "boundary_marker": meta.boundary_marker if meta else "",
                        "spliced_fwd_n": sc.features.get("fwd_n"),
                        "spliced_lm_n": sc.features.get("lm_n"),
                        "spliced_agree_pen": sc.features.get("agree_pen"),
                    }
                )

    examples.sort(
        key=lambda e: (e["gain_vs_3way_oracle"], e["gain_vs_v5"]), reverse=True
    )
    return examples


def _collect_concrete_splice_examples_poxy(
    *,
    thomas_units: Mapping[str, CopticUnit],
    poxy_traces: Sequence[UnitTrace],
    pool_3way: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    splice_results: Mapping[tuple[str, int], ClauseSpliceResult],
    selected_3way_spliced: Mapping[tuple[str, int], str],
    align_cache: dict[tuple[str, int, str], list[GeneratedToken]],
    clause_map: FragmentClauseMap,
    frag_by_id: Mapping[str, Any],
    lemmatiser: _AttestedGreekLemmatiser,
) -> list[dict[str, Any]]:
    """Find concrete P.Oxy. examples where a spliced candidate improves surviving F1."""
    spans_by_uid: dict[str, list[Any]] = defaultdict(list)
    for sp in clause_map.spans:
        spans_by_uid[sp.unit_id].append(sp)

    examples: list[dict[str, Any]] = []
    for ut in poxy_traces:
        c_unit = thomas_units[ut.unit_id]
        u_spans = spans_by_uid.get(ut.unit_id, [])
        for ch in ut.chunks:
            key = (ch.unit_id, ch.chunk_idx)
            sres = splice_results.get(key)
            if sres is None or not sres.spliced_candidates:
                continue
            ch_seqs = set(ch.coptic_seqs)
            rel_spans = [
                sp
                for sp in u_spans
                if set(range(sp.coptic_start, sp.coptic_end)) & ch_seqs
            ]
            if not rel_spans:
                continue

            def _score_cand(
                norm_txt: str,
                *,
                ch_uid: str = ch.unit_id,
                ch_idx: int = ch.chunk_idx,
                spans_list: Sequence[Any] = rel_spans,
                unit_obj: CopticUnit = c_unit,
            ) -> tuple[float, float, str]:
                toks = align_cache.get((ch_uid, ch_idx, norm_txt), [])
                ord_s = 0.0
                char_s = 0.0
                surv_str = ""
                for sp in spans_list:
                    sp_seqs = set(range(sp.coptic_start, sp.coptic_end))
                    sp_toks = [t for t in toks if set(t.coptic_seqs) & sp_seqs]
                    c_slice = unit_obj.morphemes[sp.coptic_start : sp.coptic_end]
                    loans = [
                        (m.seq, m.lemma or m.norm)
                        for m in c_slice
                        if m.lang == "Greek"
                        and m.pos in {"N", "NPROP", "V", "VSTAT", "ADV"}
                    ]
                    tx = frag_by_id[sp.transcription_id]
                    counts, summ = score_fragment_span_lacuna_aware(
                        span=sp,
                        frag_words=tx.words,
                        pred_tokens=sp_toks,
                        lemmatiser=lemmatiser,
                        greek_loan_morphemes=loans,
                    )
                    _, _, sf1 = _prf(
                        _cnt_int(counts, "so_ord_matched"),
                        _cnt_int(counts, "so_pred"),
                        _cnt_int(counts, "so_gold"),
                    )
                    _, _, cf1 = _prf(
                        _cnt_int(counts, "clr_m"),
                        _cnt_int(counts, "clr_pa"),
                        _cnt_int(counts, "clr_tot"),
                    )
                    ord_s += sf1
                    char_s += cf1
                    if not surv_str:
                        surv_str = summ.attested_surviving
                return ord_s / len(spans_list), char_s / len(spans_list), surv_str

            v5_norm = normalize_greek_target(ch.selected_text)
            v5_f1, v5_cf1, surv_txt = _score_cand(v5_norm)
            best_3way_f1 = v5_f1
            for c in pool_3way[key]:
                cn = normalize_greek_target(c.text)
                cf, _, _ = _score_cand(cn)
                if cf > best_3way_f1:
                    best_3way_f1 = cf

            mbr_win = selected_3way_spliced.get(key, "")
            best_sp: tuple[float, float, ScoredCandidate] | None = None
            for sc in sres.spliced_candidates:
                sn = normalize_greek_target(sc.text)
                sf, scf, _ = _score_cand(sn)
                if best_sp is None or (sf, scf) > (best_sp[0], best_sp[1]):
                    best_sp = (sf, scf, sc)

            if best_sp is not None and (
                best_sp[0] > best_3way_f1 + 1e-6 or best_sp[0] > v5_f1 + 0.02
            ):
                sf, scf, sc = best_sp
                sn = normalize_greek_target(sc.text)
                meta = sres.spliced_meta.get(sn)
                examples.append(
                    {
                        "unit_id": ut.unit_id,
                        "chunk_idx": ch.chunk_idx,
                        "non_synoptic": ut.unit_id in NON_SYNOPTIC_POXY_THOMAS_UNITS,
                        "attested_surviving": surv_txt,
                        "v5_selected": v5_norm,
                        "v5_f1": round(v5_f1, 4),
                        "v5_clear_char": round(v5_cf1, 4),
                        "pool_3way_oracle_f1": round(best_3way_f1, 4),
                        "spliced_text": sn,
                        "spliced_f1": round(sf, 4),
                        "spliced_clear_char": round(scf, 4),
                        "gain_vs_v5": round(sf - v5_f1, 4),
                        "gain_vs_3way_oracle": round(sf - best_3way_f1, 4),
                        "selected_by_mbr": sn == mbr_win,
                        "parent_a": meta.parent_a_text if meta else "",
                        "parent_a_gen": meta.parent_a_gen if meta else "",
                        "parent_b": meta.parent_b_text if meta else "",
                        "parent_b_gen": meta.parent_b_gen if meta else "",
                        "splice_kind": meta.splice_kind if meta else "",
                        "boundary_marker": meta.boundary_marker if meta else "",
                    }
                )

    examples.sort(
        key=lambda e: (e["gain_vs_3way_oracle"], e["gain_vs_v5"]), reverse=True
    )
    return examples


def _build_nt_gap_items(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    traces: Sequence[UnitTrace],
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    decoder: NeuralKoineDecoder,
    tok_cache: dict[tuple[str, int, str], list[GeneratedToken]],
) -> list[tuple[str, list[tuple[str, float, Mapping[str, float]]], str]]:
    """Build ``(item_id, [(norm, f1, feats), ...], sel_norm)`` for gap analysis."""
    c_by_id = {c.unit_id: c for c, _ in pairs}
    g_by_id = {g.unit_id: g for _, g in pairs}
    items: list[tuple[str, list[tuple[str, float, Mapping[str, float]]], str]] = []
    for ut in traces:
        c_unit = c_by_id[ut.unit_id]
        g_unit = g_by_id[ut.unit_id]
        seq2m = {m.seq: m for m in c_unit.morphemes}
        for ch in ut.chunks:
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            cands = pool_by_chunk[(ch.unit_id, ch.chunk_idx)]
            sel_norm = normalize_greek_target(ch.selected_text)
            rows: list[tuple[str, float, Mapping[str, float]]] = []
            seen: set[str] = set()
            for c in cands:
                cn = normalize_greek_target(c.text)
                if not cn or cn in seen:
                    continue
                seen.add(cn)
                ckey = (ch.unit_id, ch.chunk_idx, cn)
                toks = tok_cache.get(ckey)
                if toks is None:
                    toks = _text_to_generated_tokens(cn, ch_ms, decoder)
                    tok_cache[ckey] = toks
                f1 = _cand_ord_lemma_f1(toks, g_unit)
                rows.append((cn, f1, c.features))
            items.append((f"{ch.unit_id}#{ch.chunk_idx}", rows, sel_norm))
    return items


def _build_poxy_conv_gap_items(
    *,
    thomas_units: Mapping[str, CopticUnit],
    poxy_traces: Sequence[UnitTrace],
    pool_by_chunk: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    align_cache: dict[tuple[str, int, str], list[GeneratedToken]],
    clause_map: FragmentClauseMap,
    frag_by_id: Mapping[str, Any],
    lemmatiser: _AttestedGreekLemmatiser,
) -> list[tuple[str, list[tuple[str, float, Mapping[str, float]]], str]]:
    """Build P.Oxy. Convergent span-level items for round-trip gap-pair analysis."""
    tr_by_uid = {ut.unit_id: ut for ut in poxy_traces}
    items: list[tuple[str, list[tuple[str, float, Mapping[str, float]]], str]] = []
    for sp in clause_map.spans:
        if sp.divergent_witness:
            continue
        ut = tr_by_uid.get(sp.unit_id)
        if ut is None:
            continue
        c_unit = thomas_units[sp.unit_id]
        sp_seqs = set(range(sp.coptic_start, sp.coptic_end))
        # Find chunk covering the largest portion of this span
        rel_chunks = [ch for ch in ut.chunks if set(ch.coptic_seqs) & sp_seqs]
        if len(rel_chunks) != 1:
            continue
        ch = rel_chunks[0]
        cands = pool_by_chunk[(ch.unit_id, ch.chunk_idx)]
        sel_norm = normalize_greek_target(ch.selected_text)
        c_slice = c_unit.morphemes[sp.coptic_start : sp.coptic_end]
        loans = [
            (m.seq, m.lemma or m.norm)
            for m in c_slice
            if m.lang == "Greek" and m.pos in {"N", "NPROP", "V", "VSTAT", "ADV"}
        ]
        tx = frag_by_id[sp.transcription_id]
        rows: list[tuple[str, float, Mapping[str, float]]] = []
        seen: set[str] = set()
        for c in cands:
            cn = normalize_greek_target(c.text)
            if not cn or cn in seen:
                continue
            seen.add(cn)
            toks = align_cache.get((ch.unit_id, ch.chunk_idx, cn), [])
            sp_toks = [t for t in toks if set(t.coptic_seqs) & sp_seqs]
            counts, _ = score_fragment_span_lacuna_aware(
                span=sp,
                frag_words=tx.words,
                pred_tokens=sp_toks,
                lemmatiser=lemmatiser,
                greek_loan_morphemes=loans,
            )
            _, _, sf1 = _prf(
                _cnt_int(counts, "so_ord_matched"),
                _cnt_int(counts, "so_pred"),
                _cnt_int(counts, "so_gold"),
            )
            rows.append((cn, sf1, c.features))
        items.append((sp.span_id, rows, sel_norm))
    return items


def _format_report_markdown(summary: dict[str, Any]) -> str:
    """Format rich Markdown report for ``data/experiments/mbr/report.md``."""
    cfgs = summary["configs"]

    def _jdump(obj: object) -> str:
        return json.dumps(obj, ensure_ascii=False)

    lines: list[str] = [
        "# Wave 2B: Quality-Aware Hybrid MBR, Clause Splicing "
        "& Round-Trip Verification Report",
        "",
        "Strict zero-leakage protocol: all MBR hyperparameters (posterior "
        "temperature, utility mix, generator weights, and hybrid weights) were "
        "tuned **strictly on NT Dev (51 verses)**. NT Holdout (41 verses) and "
        "P.Oxy. 1/654/655 (20 units / 29 spans) were evaluated blindly using "
        "locked NT Dev configs.",
        "",
        "## 1. Locked NT Dev-Tuned MBR Configurations",
        "",
        f"- **`v5`-only Pure MBR**: `{_jdump(cfgs['v5_pure_mbr'])}`",
        f"- **`v5`-only Hybrid MBR**: `{_jdump(cfgs['v5_hybrid_mbr'])}`",
        f"- **3-way (`v5+kNN+PBSMT`) Pure MBR**: `{_jdump(cfgs['pool3_pure_mbr'])}`",
        f"- **3-way (`v5+kNN+PBSMT`) Hybrid MBR**: "
        f"`{_jdump(cfgs['pool3_hybrid_mbr'])}`",
        f"- **3-way Hybrid MBR + Round-Trip**: `{_jdump(cfgs['pool3_hybrid_mbr_rt'])}`",
        "",
        "## 2. NT Dev (51 verses) & NT Holdout (41 verses) Results",
        "",
    ]

    for split_key, title in [
        ("nt_dev", "### 2a. NT Dev (51 verses — tuning split)"),
        ("nt_holdout", "### 2b. NT Holdout (41 verses — blind test)"),
    ]:
        lines.append(title)
        lines.append("")
        lines.append(
            "| System | Ord Lemma F1 | Δ vs v5 | Ord Surf F1 "
            "| Morph Acc | chrF++ | BLEU-4 | Bag F1 | Len Ratio |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        block = summary[split_key]
        base_f1 = float(block["baseline_v5"]["ordered_content_lemma_f1"])
        order = [
            ("baseline_v5", "`model-v5` baseline"),
            ("v5_pure_mbr", "Pure MBR (`v5`-only)"),
            ("v5_hybrid_mbr", "Hybrid MBR (`v5`-only)"),
            ("pool3_pure_mbr", "Pure MBR (3-way `v5+kNN+PBSMT`)"),
            ("pool3_hybrid_mbr", "Hybrid MBR (3-way `v5+kNN+PBSMT`)"),
            ("pool3_hybrid_mbr_rt", "Hybrid MBR + RT (3-way)"),
            ("pool3_spliced_hybrid_mbr", "Hybrid MBR (3-way + Clause Splicing)"),
            (
                "pool3_spliced_hybrid_mbr_rt",
                "Hybrid MBR + RT (3-way + Clause Splicing)",
            ),
            ("oracle_v5", "*Oracle* (`v5`-only pool)"),
            ("oracle_3way", "*Oracle* (3-way `v5+kNN+PBSMT`)"),
            ("oracle_3way_spliced", "*Oracle* (3-way + Clause Splicing)"),
        ]
        for k, label in order:
            if k not in block:
                continue
            m = block[k]
            df1 = float(m["ordered_content_lemma_f1"]) - base_f1
            lr = m.get("content_length_ratio", 0.0)
            lines.append(
                f"| {label} | **{m['ordered_content_lemma_f1']:.4f}** | {df1:+.4f} "
                f"| {m['ordered_inflected_surface_f1']:.4f} "
                f"| {m['morph_accuracy_on_matched_lemmas']:.4f} "
                f"| {m['chrf_pp']:.4f} | {m['bleu_4']:.4f} "
                f"| {m['content_lemma_f1']:.4f} | {lr:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. P.Oxy. 1 / 654 / 655 (20 units / 29 spans — blind test)",
            "",
            "| System | Conv Ord F1 | Δ Conv | Conv Clear Char "
            "| Non-Syn Ord F1 | Δ Non-Syn | Non-Syn Clear Char "
            "| Syn Ord F1 | Overall Ord F1 | Overall Clear Char |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    pblock = summary["poxy"]
    base_cv = float(
        pblock["baseline_v5"]["convergent"]["surviving_only_ordered_content_lemma_f1"]
    )
    base_ns = float(
        pblock["baseline_v5"]["convergent_non_synoptic"][
            "surviving_only_ordered_content_lemma_f1"
        ]
    )
    p_order = [
        ("baseline_v5", "`model-v5` baseline"),
        ("v5_pure_mbr", "Pure MBR (`v5`-only)"),
        ("v5_hybrid_mbr", "Hybrid MBR (`v5`-only)"),
        ("pool3_pure_mbr", "Pure MBR (3-way `v5+kNN+PBSMT`)"),
        ("pool3_hybrid_mbr", "Hybrid MBR (3-way `v5+kNN+PBSMT`)"),
        ("pool3_hybrid_mbr_rt", "Hybrid MBR + RT (3-way)"),
        ("pool3_spliced_hybrid_mbr", "Hybrid MBR (3-way + Clause Splicing)"),
        ("pool3_spliced_hybrid_mbr_rt", "Hybrid MBR + RT (3-way + Clause Splicing)"),
        ("oracle_v5", "*Oracle* (`v5`-only pool)"),
        ("oracle_3way", "*Oracle* (3-way `v5+kNN+PBSMT`)"),
        ("oracle_3way_spliced", "*Oracle* (3-way + Clause Splicing)"),
    ]
    for k, label in p_order:
        if k not in pblock:
            continue
        pm = pblock[k]
        cv = pm["convergent"]
        ns = pm["convergent_non_synoptic"]
        sy = pm["convergent_synoptic"]
        ov = pm["overall"]
        cv_f1 = float(cv["surviving_only_ordered_content_lemma_f1"])
        ns_f1 = float(ns["surviving_only_ordered_content_lemma_f1"])
        d_cv = cv_f1 - base_cv
        d_ns = ns_f1 - base_ns
        lines.append(
            f"| {label} | **{cv_f1:.4f}** | {d_cv:+.4f} "
            f"| {cv['clear_surviving_char_f1_itacism']:.4f} "
            f"| **{ns_f1:.4f}** | {d_ns:+.4f} "
            f"| {ns['clear_surviving_char_f1_itacism']:.4f} "
            f"| {sy['surviving_only_ordered_content_lemma_f1']:.4f} "
            f"| {ov['surviving_only_ordered_content_lemma_f1']:.4f} "
            f"| {ov['clear_surviving_char_f1_itacism']:.4f} |"
        )
    lines.append("")

    # Clause splicing section
    sp_stats = summary["clause_splicing"]
    sp_dev = sp_stats["nt_dev"]
    sp_hold = sp_stats["nt_holdout"]
    sp_px = sp_stats["poxy"]
    lines.extend(
        [
            "## 4. Cross-Attention & Marker Clause-Level Splicing Analysis",
            "",
            f"- **NT Dev (51)**: multi-clause chunks = "
            f"`{sp_dev['multi_clause_chunks']}/{sp_dev['total_chunks']}`, "
            f"total splices rescored = `{sp_dev['total_splices']}`, "
            f"cross-generator splices = `{sp_dev['cross_gen_splices']}`",
            f"- **NT Holdout (41)**: multi-clause chunks = "
            f"`{sp_hold['multi_clause_chunks']}/{sp_hold['total_chunks']}`, "
            f"total splices rescored = `{sp_hold['total_splices']}`, "
            f"cross-generator splices = `{sp_hold['cross_gen_splices']}`, "
            f"oracle gain vs 3-way = `{sp_hold['oracle_gain_vs_3way']:+.4f}`, "
            f"top-1 gain vs 3-way Hybrid MBR = "
            f"`{sp_hold['top1_gain_vs_3way_mbr']:+.4f}`",
            f"- **P.Oxy. (20 units / 25 chunks)**: multi-clause chunks = "
            f"`{sp_px['multi_clause_chunks']}/{sp_px['total_chunks']}`, "
            f"total splices rescored = `{sp_px['total_splices']}`, "
            f"cross-generator splices = `{sp_px['cross_gen_splices']}`, "
            f"Conv oracle gain vs 3-way = "
            f"`{sp_px['conv_oracle_gain_vs_3way']:+.4f}`, "
            f"Conv top-1 gain vs 3-way Hybrid MBR = "
            f"`{sp_px['conv_top1_gain_vs_3way_mbr']:+.4f}`",
            "",
            "### Concrete Before/After Spliced Examples (NT Holdout)",
            "",
        ]
    )
    for ex in sp_stats["nt_holdout_examples"][:6]:
        lines.extend(
            [
                f"- **`{ex['unit_id']}`** (`v5` F1={ex['v5_f1']:.4f}, "
                f"3-way oracle={ex['pool_3way_oracle_f1']:.4f} -> "
                f"**spliced={ex['spliced_f1']:.4f}**, "
                f"Δ vs v5=`{ex['gain_vs_v5']:+.4f}`, "
                f"Δ vs 3-way=`{ex['gain_vs_3way_oracle']:+.4f}`, "
                f"kind=`{ex['splice_kind']}`, marker=`{ex['boundary_marker']}`, "
                f"MBR-selected=`{ex['selected_by_mbr']}`):",
                f"  - Gold: `{ex['gold_text']}`",
                f"  - Parent A (`{ex['parent_a_gen']}`): `{ex['parent_a']}`",
                f"  - Parent B (`{ex['parent_b_gen']}`): `{ex['parent_b']}`",
                f"  - **Spliced**: `{ex['spliced_text']}`",
            ]
        )
    lines.append("")
    lines.append("### Concrete Before/After Spliced Examples (P.Oxy. Thomas)")
    lines.append("")
    for ex in sp_stats["poxy_examples"][:6]:
        lines.extend(
            [
                f"- **`{ex['unit_id']}`** (non-syn=`{ex['non_synoptic']}`, "
                f"`v5` F1={ex['v5_f1']:.4f}, "
                f"3-way oracle={ex['pool_3way_oracle_f1']:.4f} -> "
                f"**spliced={ex['spliced_f1']:.4f}**, "
                f"Δ vs v5=`{ex['gain_vs_v5']:+.4f}`, "
                f"Δ vs 3-way=`{ex['gain_vs_3way_oracle']:+.4f}`, "
                f"marker=`{ex['boundary_marker']}`, "
                f"MBR-selected=`{ex['selected_by_mbr']}`):",
                f"  - Surviving ink: `{ex['attested_surviving']}`",
                f"  - Parent A (`{ex['parent_a_gen']}`): `{ex['parent_a']}`",
                f"  - Parent B (`{ex['parent_b_gen']}`): `{ex['parent_b']}`",
                f"  - **Spliced**: `{ex['spliced_text']}`",
            ]
        )
    lines.append("")

    # Round-trip section
    rt_diag = summary["roundtrip_verification"]
    lines.extend(
        [
            "## 5. Decoded Round-Trip Coptic Verification "
            "(`reverse.safetensors`) vs Raw `rev_n`",
            "",
            f"- **Decode latency**: `{rt_diag['latency_ms_per_cand']:.2f} ms/cand` "
            f"across `{rt_diag['total_unique_cands']}` unique candidates "
            f"(`{rt_diag['total_decode_s']:.1f}s` total on CPU).",
            "",
        ]
    )
    for key_lbl, heading in [
        (
            "nt_combined_v5_pool",
            "### 5a. NT Combined (Dev+Holdout, `v5` pool — direct Wave 1A comparison)",
        ),
        ("nt_holdout_3way_pool", "### 5b. NT Holdout (41, 3-way `v5+kNN+PBSMT` pool)"),
        (
            "poxy_convergent_v5_pool",
            "### 5c. P.Oxy. Convergent (`v5` pool — direct Wave 1A comparison)",
        ),
        (
            "poxy_convergent_3way_pool",
            "### 5d. P.Oxy. Convergent (3-way `v5+kNN+PBSMT` pool)",
        ),
    ]:
        blk = rt_diag.get(key_lbl)
        if not blk:
            continue
        lines.append(
            f"{heading} (`{blk['n_gap_pairs']}` gap pairs / "
            f"`{blk['n_evaluated']}` evaluated; "
            f"mean F1 gain `{blk['mean_f1_gain']:+.4f}`)"
        )
        lines.append("")
        lines.append(
            "| Feature | Dir | Mean Oracle | Mean Selected | Δ (O−S) "
            "| % Helps Oracle | % Hurts Oracle "
            "| Within-Chunk Pearson | Within-Chunk Spearman |"
        )
        lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in blk["rows"]:
            d_str = "↑" if row["higher_is_better"] else "↓"
            lines.append(
                f"| `{row['feature']}` | {d_str} "
                f"| {row['mean_oracle']:.4f} | {row['mean_selected']:.4f} "
                f"| **{row['delta_oracle_minus_selected']:+.4f}** "
                f"| {row['pct_helps_oracle']:.1f}% | {row['pct_hurts_oracle']:.1f}% "
                f"| {row['mean_within_chunk_pearson']:+.4f} "
                f"| {row['mean_within_chunk_spearman']:+.4f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_wave2b_evaluation(
    *,
    repo_root: Path,
    out_dir: Path | None = None,
    device: str = "cpu",
    reuse_rt: bool = False,
) -> dict[str, Any]:
    """Run full Wave 2B pipeline: MBR tuning (NT Dev only), Splicing, and Round-Trip."""
    t_start = time.perf_counter()
    target_out = out_dir or (repo_root / DEFAULT_OUT_DIR_REL)
    target_out.mkdir(parents=True, exist_ok=True)

    print(
        "[mbr] Loading frozen model-v5, CopticAnalyzer, and KoineMorphTagger...",
        flush=True,
    )
    v5_dir = repo_root / MODEL_V5_REL
    decoder = NeuralKoineDecoder.from_model_dir(v5_dir, device=device, enable_s4=False)
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    tagger = KoineMorphTagger.load_json(repo_root / TAGGER_REL)
    selector = QualityAwareMbrSelector(tagger=tagger, inflector=decoder.inflector)

    print(
        "[mbr] Loading NT Dev (51), NT Holdout (41), and P.Oxy. (20 units)...",
        flush=True,
    )
    dev_pairs = _load_nt_split_pairs(repo_root, coptic_analyzer, PassageRole.DEV)
    holdout_pairs = _load_nt_split_pairs(
        repo_root, coptic_analyzer, PassageRole.HOLDOUT
    )

    clause_map = FragmentClauseMap.model_validate(
        json.loads((repo_root / FRAGMENT_CLAUSE_MAP_REL).read_text(encoding="utf-8"))
    )
    poxy_uids = {sp.unit_id for sp in clause_map.spans}
    thomas_corpus = load_thomas_corpus(resolve_thomas_path(repo_root))
    thomas_by_id = {u.unit_id: u for u in thomas_corpus.units}

    # Load Wave 1 cached pools
    dev_v5_traces, dev_v5_by_k = _load_v5_chunk_traces(
        repo_root / "data/experiments/oracle/traces_nt_dev.jsonl"
    )
    hold_v5_traces, hold_v5_by_k = _load_v5_chunk_traces(
        repo_root / "data/experiments/oracle/traces_nt_holdout.jsonl"
    )
    all_thomas_v5_traces, _ = _load_v5_chunk_traces(
        repo_root / "data/experiments/oracle/traces_thomas.jsonl"
    )
    poxy_v5_traces = [ut for ut in all_thomas_v5_traces if ut.unit_id in poxy_uids]
    poxy_v5_by_k = {
        (ch.unit_id, ch.chunk_idx): ch for ut in poxy_v5_traces for ch in ut.chunks
    }

    dev_knn = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/knn_mt/candidates_nt_dev.jsonl"
    )
    hold_knn = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/knn_mt/candidates_nt_holdout.jsonl"
    )
    thomas_knn = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/knn_mt/candidates_thomas.jsonl"
    )

    dev_pbsmt = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/pbsmt/candidates_nt_dev.jsonl"
    )
    hold_pbsmt = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/pbsmt/candidates_nt_holdout.jsonl"
    )
    thomas_pbsmt = _load_chunk_traces_jsonl(
        repo_root / "data/experiments/pbsmt/candidates_thomas.jsonl"
    )

    dev_c_by_id = {c.unit_id: c for c, _ in dev_pairs}
    hold_c_by_id = {c.unit_id: c for c, _ in holdout_pairs}

    def _assemble_pools(
        v5_by_k: Mapping[tuple[str, int], ChunkTrace],
        knn_by_k: Mapping[tuple[str, int], ChunkTrace],
        pbsmt_by_k: Mapping[tuple[str, int], ChunkTrace],
        units_by_id: Mapping[str, CopticUnit],
        split_label: str,
    ) -> tuple[
        dict[tuple[str, int], list[ScoredCandidate]],
        dict[tuple[str, int], list[ScoredCandidate]],
    ]:
        t0 = time.perf_counter()
        v5_pool: dict[tuple[str, int], list[ScoredCandidate]] = {}
        pool_3way: dict[tuple[str, int], list[ScoredCandidate]] = {}
        for key, ch in v5_by_k.items():
            v5_cands = _dedup_v5_chunk_candidates(ch)
            knn_cands = _dedup_generator_candidates(knn_by_k.get(key), "knn_mt")
            pb_raw = _dedup_generator_candidates(pbsmt_by_k.get(key), "pbsmt")
            existing = {normalize_greek_target(c.text) for c in (*v5_cands, *knn_cands)}
            c_u = units_by_id[ch.unit_id]
            seq2m = {m.seq: m for m in c_u.morphemes}
            ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
            pb_scored = _enrich_pbsmt_with_v5_scores(decoder, ch_ms, pb_raw, existing)
            v5_pool[key] = v5_cands
            pool_3way[key] = [*v5_cands, *knn_cands, *pb_scored]
        print(
            f"[mbr] Assembled & v5-scored 3-way pools for {split_label} "
            f"({len(v5_pool)} chunks, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return v5_pool, pool_3way

    dev_v5_pool, dev_3way_pool = _assemble_pools(
        dev_v5_by_k, dev_knn, dev_pbsmt, dev_c_by_id, "nt_dev"
    )
    hold_v5_pool, hold_3way_pool = _assemble_pools(
        hold_v5_by_k, hold_knn, hold_pbsmt, hold_c_by_id, "nt_holdout"
    )
    poxy_v5_pool, poxy_3way_pool = _assemble_pools(
        poxy_v5_by_k, thomas_knn, thomas_pbsmt, thomas_by_id, "poxy_20"
    )

    # Clause-level splicing & frozen model-v5 rescoring across all 3 splits
    splice_cfg = ClauseSpliceConfig(
        max_parents_per_gen=4,
        max_total_parents=12,
        min_clause_words=2,
        max_splices_per_chunk=20,
        allow_middle_clause_splice=True,
        prefer_cross_generator=True,
    )

    def _run_splicing_split(
        traces: Sequence[UnitTrace],
        pool_3: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
        units_by_id: Mapping[str, CopticUnit],
        split_label: str,
    ) -> tuple[
        dict[tuple[str, int], ClauseSpliceResult],
        dict[tuple[str, int], list[ScoredCandidate]],
        dict[str, int],
    ]:
        t0 = time.perf_counter()
        sres_map: dict[tuple[str, int], ClauseSpliceResult] = {}
        pool_sp: dict[tuple[str, int], list[ScoredCandidate]] = {}
        multi_cl = 0
        tot_splices = 0
        cross_splices = 0
        tot_chunks = 0
        for ut in traces:
            c_u = units_by_id[ut.unit_id]
            seq2m = {m.seq: m for m in c_u.morphemes}
            for ch in ut.chunks:
                tot_chunks += 1
                key = (ch.unit_id, ch.chunk_idx)
                ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
                sres = splice_and_rescore_chunk(
                    unit_id=ch.unit_id,
                    chunk_idx=ch.chunk_idx,
                    morphemes=ch_ms,
                    candidates=pool_3[key],
                    decoder=decoder,
                    config=splice_cfg,
                )
                sres_map[key] = sres
                if sres.num_coptic_clauses >= 2:
                    multi_cl += 1
                tot_splices += len(sres.spliced_candidates)
                cross_splices += sum(
                    1 for m in sres.spliced_meta.values() if m.cross_generator
                )
                pool_sp[key] = [*pool_3[key], *sres.spliced_candidates]
        dt_sp = time.perf_counter() - t0
        print(
            f"[mbr] Spliced & rescored {split_label}: "
            f"{multi_cl}/{tot_chunks} multi-clause, "
            f"{tot_splices} splices ({cross_splices} cross-gen) in {dt_sp:.1f}s",
            flush=True,
        )
        return (
            sres_map,
            pool_sp,
            {
                "total_chunks": tot_chunks,
                "multi_clause_chunks": multi_cl,
                "total_splices": tot_splices,
                "cross_gen_splices": cross_splices,
            },
        )

    _dev_splice_map, dev_spliced_pool, dev_sp_counts = _run_splicing_split(
        dev_v5_traces, dev_3way_pool, dev_c_by_id, "nt_dev"
    )
    hold_splice_map, hold_spliced_pool, hold_sp_counts = _run_splicing_split(
        hold_v5_traces, hold_3way_pool, hold_c_by_id, "nt_holdout"
    )
    poxy_splice_map, poxy_spliced_pool, poxy_sp_counts = _run_splicing_split(
        poxy_v5_traces, poxy_3way_pool, thomas_by_id, "poxy_20"
    )

    # Decoded Round-Trip Coptic Verification on ALL unique candidates across 3 splits
    t_rt0 = time.perf_counter()
    rt_total_cands = 0

    def _run_roundtrip_split(
        traces: Sequence[UnitTrace],
        pool_all: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
        units_by_id: Mapping[str, CopticUnit],
        split_label: str,
        cache_path: Path,
    ) -> list[RoundTripChunkRecord]:
        nonlocal rt_total_cands
        if reuse_rt and cache_path.is_file():
            cached = load_roundtrip_jsonl(cache_path)
            n_c = sum(len(r.candidates) for r in cached)
            rt_total_cands += n_c
            print(
                f"[mbr] Reused cached round-trip {split_label}: {n_c} cands",
                flush=True,
            )
            return cached
        t0 = time.perf_counter()
        recs: list[RoundTripChunkRecord] = []
        n_c = 0
        for ut in traces:
            c_u = units_by_id[ut.unit_id]
            seq2m = {m.seq: m for m in c_u.morphemes}
            for ch in ut.chunks:
                key = (ch.unit_id, ch.chunk_idx)
                ch_ms = [seq2m[s] for s in ch.coptic_seqs if s in seq2m]
                rec = verify_chunk_roundtrip(
                    unit_id=ch.unit_id,
                    chunk_idx=ch.chunk_idx,
                    morphemes=ch_ms,
                    candidates=pool_all[key],
                    decoder=decoder,
                    batch_size=24,
                )
                n_c += len(rec.candidates)
                recs.append(rec)
        rt_total_cands += n_c
        dt = time.perf_counter() - t0
        print(
            f"[mbr] Round-trip decoded {split_label}: {n_c} unique cands in {dt:.1f}s "
            f"({1000.0 * dt / max(n_c, 1):.1f} ms/cand)",
            flush=True,
        )
        return recs

    dev_rt_recs = _run_roundtrip_split(
        dev_v5_traces,
        dev_spliced_pool,
        dev_c_by_id,
        "nt_dev",
        target_out / "roundtrip_nt_dev.jsonl",
    )
    hold_rt_recs = _run_roundtrip_split(
        hold_v5_traces,
        hold_spliced_pool,
        hold_c_by_id,
        "nt_holdout",
        target_out / "roundtrip_nt_holdout.jsonl",
    )
    poxy_rt_recs = _run_roundtrip_split(
        poxy_v5_traces,
        poxy_spliced_pool,
        thomas_by_id,
        "poxy_20",
        target_out / "roundtrip_thomas_poxy.jsonl",
    )
    rt_total_s = time.perf_counter() - t_rt0
    if reuse_rt:
        # Preserve measured CPU latency from prior fresh run when reusing cache
        prev_sum_p = target_out / "eval_summary.json"
        if prev_sum_p.is_file():
            prev_rt = json.loads(prev_sum_p.read_text(encoding="utf-8")).get(
                "roundtrip_verification", {}
            )
            if prev_rt.get("total_decode_s"):
                rt_total_s = float(prev_rt["total_decode_s"])

    # Attach round-trip features onto all pools
    dev_v5_pool = _attach_rt_features(dev_v5_pool, dev_rt_recs)
    dev_3way_pool = _attach_rt_features(dev_3way_pool, dev_rt_recs)
    dev_spliced_pool = _attach_rt_features(dev_spliced_pool, dev_rt_recs)

    hold_v5_pool = _attach_rt_features(hold_v5_pool, hold_rt_recs)
    hold_3way_pool = _attach_rt_features(hold_3way_pool, hold_rt_recs)
    hold_spliced_pool = _attach_rt_features(hold_spliced_pool, hold_rt_recs)

    poxy_v5_pool = _attach_rt_features(poxy_v5_pool, poxy_rt_recs)
    poxy_3way_pool = _attach_rt_features(poxy_3way_pool, poxy_rt_recs)
    poxy_spliced_pool = _attach_rt_features(poxy_spliced_pool, poxy_rt_recs)

    # STRICTLY TUNE ON NT DEV (51 verses) ONLY!
    nt_tok_cache: dict[tuple[str, int, str], list[GeneratedToken]] = {}
    poxy_align_cache: dict[tuple[str, int, str], list[GeneratedToken]] = {}

    v5_pure_cfg, v5_hybrid_cfg, _, v5_sweep = _tune_mbr_strictly_on_dev(
        label="v5_only",
        is_multi_gen=False,
        selector=selector,
        dev_pairs=dev_pairs,
        dev_traces=dev_v5_traces,
        dev_pool=dev_v5_pool,
        decoder=decoder,
        tok_cache=nt_tok_cache,
        include_rt_grid=False,
    )
    pool3_pure_cfg, pool3_hybrid_cfg, pool3_hybrid_rt_cfg, pool3_sweep = (
        _tune_mbr_strictly_on_dev(
            label="3way",
            is_multi_gen=True,
            selector=selector,
            dev_pairs=dev_pairs,
            dev_traces=dev_v5_traces,
            dev_pool=dev_3way_pool,
            decoder=decoder,
            tok_cache=nt_tok_cache,
            include_rt_grid=True,
        )
    )
    pool3_rt_sweep = [r for r in pool3_sweep if r.get("stage") == "hybrid_mbr_rt"]

    # Evaluate locked Dev-tuned configs across NT Dev, NT Holdout, and P.Oxy.
    def _eval_nt_split_all(
        pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        traces: Sequence[UnitTrace],
        v5_pool: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
        pool3: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
        pool3_sp: Mapping[tuple[str, int], Sequence[ScoredCandidate]],
    ) -> tuple[
        dict[str, Any],
        dict[tuple[str, int], str],
        dict[tuple[str, int], dict[str, dict[str, float]]],
    ]:
        base_texts = {
            (ch.unit_id, ch.chunk_idx): normalize_greek_target(ch.selected_text)
            for ut in traces
            for ch in ut.chunks
        }
        base_m = _evaluate_nt_pairs(
            pairs,
            _build_nt_generated_units(pairs, traces, base_texts, decoder, nt_tok_cache),
        )

        pc_v5_sym = _precompute_split_matrices(selector, v5_pool, symmetric_chrf=True)
        pc_v5_dir = _precompute_split_matrices(selector, v5_pool, symmetric_chrf=False)
        pc_3_sym = _precompute_split_matrices(selector, pool3, symmetric_chrf=True)
        pc_3_dir = _precompute_split_matrices(selector, pool3, symmetric_chrf=False)
        pc_sp_sym = _precompute_split_matrices(selector, pool3_sp, symmetric_chrf=True)
        pc_sp_dir = _precompute_split_matrices(selector, pool3_sp, symmetric_chrf=False)

        def _run_one(
            pc_s: PrecomputedPool, pc_d: PrecomputedPool, cfg: MbrConfig
        ) -> tuple[
            NtHoldoutMetrics,
            dict[tuple[str, int], str],
            dict[tuple[str, int], dict[str, dict[str, float]]],
        ]:
            pc = pc_s if cfg.symmetric_chrf else pc_d
            win, exp = _select_split_with_config(selector, pc, cfg)
            m = _evaluate_nt_pairs(
                pairs,
                _build_nt_generated_units(pairs, traces, win, decoder, nt_tok_cache),
            )
            return m, win, exp

        v5_pm, _, _ = _run_one(pc_v5_sym, pc_v5_dir, v5_pure_cfg)
        v5_hm, _, _ = _run_one(pc_v5_sym, pc_v5_dir, v5_hybrid_cfg)
        p3_pm, _, _ = _run_one(pc_3_sym, pc_3_dir, pool3_pure_cfg)
        p3_hm, _, _ = _run_one(pc_3_sym, pc_3_dir, pool3_hybrid_cfg)
        p3_hm_rt, _, _ = _run_one(pc_3_sym, pc_3_dir, pool3_hybrid_rt_cfg)
        sp_hm, sp_win, sp_exp = _run_one(pc_sp_sym, pc_sp_dir, pool3_hybrid_cfg)
        sp_hm_rt, _, _ = _run_one(pc_sp_sym, pc_sp_dir, pool3_hybrid_rt_cfg)

        or_v5, _ = _evaluate_nt_pool_oracle(
            pairs, traces, v5_pool, decoder, nt_tok_cache
        )
        or_3, _ = _evaluate_nt_pool_oracle(pairs, traces, pool3, decoder, nt_tok_cache)
        or_sp, _ = _evaluate_nt_pool_oracle(
            pairs, traces, pool3_sp, decoder, nt_tok_cache
        )

        res = {
            "baseline_v5": base_m.model_dump(),
            "v5_pure_mbr": v5_pm.model_dump(),
            "v5_hybrid_mbr": v5_hm.model_dump(),
            "pool3_pure_mbr": p3_pm.model_dump(),
            "pool3_hybrid_mbr": p3_hm.model_dump(),
            "pool3_hybrid_mbr_rt": p3_hm_rt.model_dump(),
            "pool3_spliced_hybrid_mbr": sp_hm.model_dump(),
            "pool3_spliced_hybrid_mbr_rt": sp_hm_rt.model_dump(),
            "oracle_v5": or_v5.model_dump(),
            "oracle_3way": or_3.model_dump(),
            "oracle_3way_spliced": or_sp.model_dump(),
        }
        return res, sp_win, sp_exp

    print("[mbr] Evaluating NT Dev (51) & NT Holdout (41)...", flush=True)
    nt_dev_res, _, dev_sp_mbr_exp = _eval_nt_split_all(
        dev_pairs, dev_v5_traces, dev_v5_pool, dev_3way_pool, dev_spliced_pool
    )
    nt_hold_res, hold_sp_win, hold_sp_mbr_exp = _eval_nt_split_all(
        holdout_pairs,
        hold_v5_traces,
        hold_v5_pool,
        hold_3way_pool,
        hold_spliced_pool,
    )

    print("[mbr] Evaluating P.Oxy. (20 units / 29 spans)...", flush=True)
    poxy_base_texts = {
        (ch.unit_id, ch.chunk_idx): normalize_greek_target(ch.selected_text)
        for ut in poxy_v5_traces
        for ch in ut.chunks
    }
    poxy_base_m, _ = _eval_poxy_map(
        repo_root,
        _build_poxy_generated_units(
            thomas_by_id, poxy_v5_traces, poxy_base_texts, decoder, poxy_align_cache
        ),
    )

    pc_px_v5_s = _precompute_split_matrices(selector, poxy_v5_pool, symmetric_chrf=True)
    pc_px_v5_d = _precompute_split_matrices(
        selector, poxy_v5_pool, symmetric_chrf=False
    )
    pc_px_3_s = _precompute_split_matrices(
        selector, poxy_3way_pool, symmetric_chrf=True
    )
    pc_px_3_d = _precompute_split_matrices(
        selector, poxy_3way_pool, symmetric_chrf=False
    )
    pc_px_sp_s = _precompute_split_matrices(
        selector, poxy_spliced_pool, symmetric_chrf=True
    )
    pc_px_sp_d = _precompute_split_matrices(
        selector, poxy_spliced_pool, symmetric_chrf=False
    )

    def _run_poxy_one(
        pc_s: PrecomputedPool, pc_d: PrecomputedPool, cfg: MbrConfig
    ) -> tuple[
        dict[str, Any],
        dict[tuple[str, int], str],
        dict[tuple[str, int], dict[str, dict[str, float]]],
    ]:
        pc = pc_s if cfg.symmetric_chrf else pc_d
        win, exp = _select_split_with_config(selector, pc, cfg)
        gen = _build_poxy_generated_units(
            thomas_by_id, poxy_v5_traces, win, decoder, poxy_align_cache
        )
        m, _ = _eval_poxy_map(repo_root, gen)
        return m, win, exp

    px_v5_pm, _, _ = _run_poxy_one(pc_px_v5_s, pc_px_v5_d, v5_pure_cfg)
    px_v5_hm, _, _ = _run_poxy_one(pc_px_v5_s, pc_px_v5_d, v5_hybrid_cfg)
    px_3_pm, _, _ = _run_poxy_one(pc_px_3_s, pc_px_3_d, pool3_pure_cfg)
    px_3_hm, _, _ = _run_poxy_one(pc_px_3_s, pc_px_3_d, pool3_hybrid_cfg)
    px_3_hm_rt, _, _ = _run_poxy_one(pc_px_3_s, pc_px_3_d, pool3_hybrid_rt_cfg)
    px_sp_hm, poxy_sp_win, poxy_sp_mbr_exp = _run_poxy_one(
        pc_px_sp_s, pc_px_sp_d, pool3_hybrid_cfg
    )
    px_sp_hm_rt, _, _ = _run_poxy_one(pc_px_sp_s, pc_px_sp_d, pool3_hybrid_rt_cfg)

    # Load P.Oxy. fragment corpus & lemmatiser once for oracle & gap-pair scoring
    frags_corpus = load_fragment_corpus(resolve_fragments_corpus_path(repo_root))
    frag_by_id = {t.id: t for t in frags_corpus.transcriptions}
    nt_split = load_nt_split(resolve_nt_split_path(repo_root))
    holdout_ids = {
        uid
        for p in nt_split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    downloads_dir = repo_root / "data" / "downloads"
    poxy_lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads_dir / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads_dir / "lxx-swete",
    )

    px_or_v5, _ = _evaluate_poxy_pool_oracle(
        repo_root=repo_root,
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_by_chunk=poxy_v5_pool,
        decoder=decoder,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )
    px_or_3, _ = _evaluate_poxy_pool_oracle(
        repo_root=repo_root,
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_by_chunk=poxy_3way_pool,
        decoder=decoder,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )
    px_or_sp, _ = _evaluate_poxy_pool_oracle(
        repo_root=repo_root,
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_by_chunk=poxy_spliced_pool,
        decoder=decoder,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )

    poxy_res = {
        "baseline_v5": poxy_base_m,
        "v5_pure_mbr": px_v5_pm,
        "v5_hybrid_mbr": px_v5_hm,
        "pool3_pure_mbr": px_3_pm,
        "pool3_hybrid_mbr": px_3_hm,
        "pool3_hybrid_mbr_rt": px_3_hm_rt,
        "pool3_spliced_hybrid_mbr": px_sp_hm,
        "pool3_spliced_hybrid_mbr_rt": px_sp_hm_rt,
        "oracle_v5": px_or_v5,
        "oracle_3way": px_or_3,
        "oracle_3way_spliced": px_or_sp,
    }

    # Concrete before/after spliced examples
    nt_hold_examples = _collect_concrete_splice_examples_nt(
        pairs=holdout_pairs,
        traces=hold_v5_traces,
        pool_3way=hold_3way_pool,
        splice_results=hold_splice_map,
        selected_3way_spliced=hold_sp_win,
        decoder=decoder,
        tok_cache=nt_tok_cache,
    )
    poxy_examples = _collect_concrete_splice_examples_poxy(
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_3way=poxy_3way_pool,
        splice_results=poxy_splice_map,
        selected_3way_spliced=poxy_sp_win,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )

    # Round-trip (oracle - selected) gap-pair diagnostics vs raw rev_n
    print(
        "[mbr] Computing round-trip (oracle - selected) correlations vs rev_n...",
        flush=True,
    )
    dev_v5_gap_items = _build_nt_gap_items(
        dev_pairs, dev_v5_traces, dev_v5_pool, decoder, nt_tok_cache
    )
    hold_v5_gap_items = _build_nt_gap_items(
        holdout_pairs, hold_v5_traces, hold_v5_pool, decoder, nt_tok_cache
    )
    hold_3way_gap_items = _build_nt_gap_items(
        holdout_pairs, hold_v5_traces, hold_3way_pool, decoder, nt_tok_cache
    )
    poxy_v5_gap_items = _build_poxy_conv_gap_items(
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_by_chunk=poxy_v5_pool,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )
    poxy_3way_gap_items = _build_poxy_conv_gap_items(
        thomas_units=thomas_by_id,
        poxy_traces=poxy_v5_traces,
        pool_by_chunk=poxy_3way_pool,
        align_cache=poxy_align_cache,
        clause_map=clause_map,
        frag_by_id=frag_by_id,
        lemmatiser=poxy_lemmatiser,
    )

    rt_verification = {
        "total_unique_cands": rt_total_cands,
        "total_decode_s": round(rt_total_s, 2),
        "latency_ms_per_cand": round(1000.0 * rt_total_s / max(rt_total_cands, 1), 2),
        "nt_dev_v5_pool": compute_roundtrip_gap_deltas(dev_v5_gap_items),
        "nt_holdout_v5_pool": compute_roundtrip_gap_deltas(hold_v5_gap_items),
        "nt_combined_v5_pool": compute_roundtrip_gap_deltas(
            [*dev_v5_gap_items, *hold_v5_gap_items]
        ),
        "nt_holdout_3way_pool": compute_roundtrip_gap_deltas(hold_3way_gap_items),
        "poxy_convergent_v5_pool": compute_roundtrip_gap_deltas(poxy_v5_gap_items),
        "poxy_convergent_3way_pool": compute_roundtrip_gap_deltas(poxy_3way_gap_items),
    }

    # Export Wave 2B artifacts (with raw mbr_utility + rt_* features for Wave 3!)
    save_roundtrip_jsonl(
        _attach_mbr_to_rt_records(dev_rt_recs, dev_sp_mbr_exp),
        target_out / "roundtrip_nt_dev.jsonl",
    )
    save_roundtrip_jsonl(
        _attach_mbr_to_rt_records(hold_rt_recs, hold_sp_mbr_exp),
        target_out / "roundtrip_nt_holdout.jsonl",
    )
    save_roundtrip_jsonl(
        _attach_mbr_to_rt_records(poxy_rt_recs, poxy_sp_mbr_exp),
        target_out / "roundtrip_thomas_poxy.jsonl",
    )

    hold_rt_map = {
        (r.unit_id, r.chunk_idx): {c.norm_text: c.features for c in r.candidates}
        for r in hold_rt_recs
    }
    poxy_rt_map = {
        (r.unit_id, r.chunk_idx): {c.norm_text: c.features for c in r.candidates}
        for r in poxy_rt_recs
    }
    _save_spliced_jsonl(
        hold_v5_traces,
        hold_splice_map,
        hold_sp_mbr_exp,
        hold_rt_map,
        target_out / "spliced_nt_holdout.jsonl",
    )
    _save_spliced_jsonl(
        poxy_v5_traces,
        poxy_splice_map,
        poxy_sp_mbr_exp,
        poxy_rt_map,
        target_out / "spliced_thomas_poxy.jsonl",
    )

    summary: dict[str, Any] = {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "device": device,
        "configs": {
            "v5_pure_mbr": v5_pure_cfg.model_dump(mode="json"),
            "v5_hybrid_mbr": v5_hybrid_cfg.model_dump(mode="json"),
            "pool3_pure_mbr": pool3_pure_cfg.model_dump(mode="json"),
            "pool3_hybrid_mbr": pool3_hybrid_cfg.model_dump(mode="json"),
            "pool3_hybrid_mbr_rt": pool3_hybrid_rt_cfg.model_dump(mode="json"),
            "clause_splice": splice_cfg.model_dump(mode="json"),
        },
        "dev_sweep_highlights": {
            "v5_only": v5_sweep[-10:],
            "pool3": pool3_sweep[-10:],
            "pool3_rt": pool3_rt_sweep[-10:],
        },
        "nt_dev": nt_dev_res,
        "nt_holdout": nt_hold_res,
        "poxy": poxy_res,
        "clause_splicing": {
            "nt_dev": {
                **dev_sp_counts,
                "oracle_gain_vs_3way": round(
                    nt_dev_res["oracle_3way_spliced"]["ordered_content_lemma_f1"]
                    - nt_dev_res["oracle_3way"]["ordered_content_lemma_f1"],
                    4,
                ),
                "top1_gain_vs_3way_mbr": round(
                    nt_dev_res["pool3_spliced_hybrid_mbr"]["ordered_content_lemma_f1"]
                    - nt_dev_res["pool3_hybrid_mbr"]["ordered_content_lemma_f1"],
                    4,
                ),
            },
            "nt_holdout": {
                **hold_sp_counts,
                "oracle_gain_vs_3way": round(
                    nt_hold_res["oracle_3way_spliced"]["ordered_content_lemma_f1"]
                    - nt_hold_res["oracle_3way"]["ordered_content_lemma_f1"],
                    4,
                ),
                "top1_gain_vs_3way_mbr": round(
                    nt_hold_res["pool3_spliced_hybrid_mbr"]["ordered_content_lemma_f1"]
                    - nt_hold_res["pool3_hybrid_mbr"]["ordered_content_lemma_f1"],
                    4,
                ),
            },
            "poxy": {
                **poxy_sp_counts,
                "conv_oracle_gain_vs_3way": round(
                    poxy_res["oracle_3way_spliced"]["convergent"][
                        "surviving_only_ordered_content_lemma_f1"
                    ]
                    - poxy_res["oracle_3way"]["convergent"][
                        "surviving_only_ordered_content_lemma_f1"
                    ],
                    4,
                ),
                "conv_top1_gain_vs_3way_mbr": round(
                    poxy_res["pool3_spliced_hybrid_mbr"]["convergent"][
                        "surviving_only_ordered_content_lemma_f1"
                    ]
                    - poxy_res["pool3_hybrid_mbr"]["convergent"][
                        "surviving_only_ordered_content_lemma_f1"
                    ],
                    4,
                ),
            },
            "nt_holdout_examples": nt_hold_examples[:12],
            "poxy_examples": poxy_examples[:12],
        },
        "roundtrip_verification": rt_verification,
    }

    (target_out / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (target_out / "report.md").write_text(
        _format_report_markdown(summary), encoding="utf-8"
    )
    print(
        f"[mbr] Done in {summary['elapsed_s']:.1f}s! Artifacts written to {target_out}",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Wave 2B Hybrid MBR, Clause Splicing & Round-Trip Verification."
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root path.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to data/experiments/mbr).",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (default: cpu).",
    )
    ap.add_argument(
        "--reuse-rt",
        action="store_true",
        help="Reuse existing roundtrip_*.jsonl files if present in out-dir.",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_wave2b_evaluation(
        repo_root=args.repo_root.resolve(),
        out_dir=args.out_dir.resolve() if args.out_dir else None,
        device=args.device,
        reuse_rt=bool(args.reuse_rt),
    )


if __name__ == "__main__":
    main()
