# SPDX-License-Identifier: Apache-2.0
"""Candidate oracle, stage-by-stage selection gap, and 5-bucket error attribution.

Strictly evaluation-only diagnostic module: traces ``NeuralKoineDecoder`` candidate
pools across NT dev (51 verses), NT holdout (41 verses), and Gospel of Thomas
(all 115 sayings including 20 P.Oxy. units / 29 spans), then quantifies:
  1. Selected vs. stage-by-stage oracle (pass1, pass1+pass2, pass1+pass2+pass2b,
     all_stages) and exact selection gap (oracle - selected).
  2. Mutually exclusive 5-bucket error attribution over 100% of missed gold
     content lemmas.
  3. Reranker feature-level (oracle - selected) delta table on gap units.
  4. Post-Wave-0 proper-name audit across all 115 Thomas sayings.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field

from zetodos_thomas.align.lemma_aligner import (
    LexicalTranslationModel,
    coarse_coptic_pos,
)
from zetodos_thomas.eval.benchmark import (
    _CONTENT_COPTIC_POS,
    CONTENT_POS,
    FRAGMENT_CLAUSE_MAP_REL,
    _aggregate_frag_stratum,
    _AttestedGreekLemmatiser,
    _coptic_to_greek_itacism,
    _lcs_len,
    _loanword_script_stem_matches,
    _morph_matches,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    koine_itacism_fold,
    normalize_polytonic_surface,
    score_fragment_span_lacuna_aware,
    strip_greek_diacritics,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import (
    NON_SYNOPTIC_POXY_THOMAS_UNITS,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.paths import (
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import (
    _CLOSED_PROCLITIC_POS,
    CopticAnalyzer,
    _expand_horner_staurograms,
    _strip_edge_punct,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.constrained_beam import (
    assign_bound_group_coptic_seqs,
    build_coptic_content_candidate_sets,
)
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    resolve_morpheme_loan_hint,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, RerankWeights
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap, FragmentClauseSpan
from zetodos_thomas.schemas.fragment import FragmentCorpus, FragmentWord
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekUnit,
)

ORACLE_OUT_DIR_REL = Path("data/experiments/oracle")

STAGE_ORDER: tuple[str, ...] = (
    "pass1",
    "pass1+pass2",
    "pass1+pass2+pass2b",
    "all_stages",
)

STAGE_SETS: dict[str, frozenset[str] | None] = {
    "pass1": frozenset({"pass1"}),
    "pass1+pass2": frozenset({"pass1", "pass2"}),
    "pass1+pass2+pass2b": frozenset({"pass1", "pass2", "pass2b"}),
    "all_stages": None,
}

# Chronological ordering of chunk decoding stages for postprocessing regression checks
CHRONO_STAGES: tuple[str, ...] = (
    "pass1",
    "pass2",
    "pass2b",
    "pass3_pol",
    "pass3_agree",
)

ERROR_BUCKETS: tuple[str, ...] = (
    "coptic_analysis_error",
    "missing_lexical_candidate",
    "pruned_or_unproposed_in_search",
    "generated_but_misranked",
    "damaged_by_postprocessing",
)

_TARGET_PROPER_SURFACES: tuple[str, ...] = (
    "Ἰησοῦς",
    "Ἰησοῦ",
    "Ἰησοῦν",
    "Σίμων",
    "Σαλώμη",
)


class NtStageOracleMetrics(BaseModel):
    """NT corpus metrics for selected output or a stage-filtered oracle pool."""

    stage: str
    unit_count: int
    avg_candidates_per_chunk: float = 0.0
    ordered_content_lemma_precision: float = 0.0
    ordered_content_lemma_recall: float = 0.0
    ordered_content_lemma_f1: float = 0.0
    ordered_inflected_surface_f1: float = 0.0
    morph_accuracy_on_matched_lemmas: float = 0.0
    chrf_pp: float = 0.0
    bleu_4: float = 0.0
    content_lemma_precision: float = 0.0
    content_lemma_recall: float = 0.0
    content_lemma_f1: float = 0.0
    # Per-metric upper-bound oracle values (optimizing each metric directly)
    per_metric_ordered_surface_f1: float = 0.0
    per_metric_chrf_pp: float = 0.0
    per_metric_content_lemma_f1: float = 0.0
    # Selection gap vs selected (stage - selected)
    selection_gap_ordered_lemma_f1: float = 0.0
    selection_gap_ordered_surface_f1: float = 0.0
    selection_gap_chrf_pp: float = 0.0
    selection_gap_content_lemma_f1: float = 0.0
    selection_gap_per_metric_surface_f1: float = 0.0
    selection_gap_per_metric_chrf_pp: float = 0.0
    selection_gap_per_metric_content_lemma_f1: float = 0.0


class PoxyStageOracleMetrics(BaseModel):
    """P.Oxy. lacuna-aware metrics for selected output or stage-filtered oracle."""

    stage: str
    stratum: str
    span_count: int
    unit_count: int
    avg_candidates_per_overlapping_chunk: float = 0.0
    surviving_only_word_count: int = 0
    surviving_only_ordered_content_lemma_precision: float = 0.0
    surviving_only_ordered_content_lemma_recall: float = 0.0
    surviving_only_ordered_content_lemma_f1: float = 0.0
    surviving_only_content_lemma_f1: float = 0.0
    clear_surviving_word_count: int = 0
    clear_surviving_char_f1_itacism: float = 0.0
    surviving_char_f1_itacism: float = 0.0
    # Direct clear-ink char F1 oracle upper bound
    per_metric_clear_char_f1_itacism: float = 0.0
    # Selection gap vs selected (stage - selected)
    selection_gap_ordered_lemma_f1: float = 0.0
    selection_gap_clear_char_f1: float = 0.0
    selection_gap_per_metric_clear_char_f1: float = 0.0


class FeatureDeltaRow(BaseModel):
    """Oracle minus selected delta statistics for one reranker feature."""

    feature: str
    rerank_signed_weight: float
    n_pairs: int
    mean_oracle: float
    mean_selected: float
    mean_delta: float
    weighted_score_delta: float
    pct_oracle_higher: float
    pct_oracle_lower: float
    pct_nonzero: float


class FeatureDeltaSummary(BaseModel):
    """Aggregated feature-level (oracle - selected) deltas on selection-gap pairs."""

    split: str
    f1_gap_threshold: float = 0.02
    total_evaluated: int
    gap_pair_count: int
    mean_f1_gain_on_gap_pairs: float
    mean_total_score_delta: float
    rows: list[FeatureDeltaRow] = Field(default_factory=list)


class MissedLemmaExample(BaseModel):
    """Concrete diagnostic example for one missed gold content lemma."""

    unit_id: str
    span_id: str | None = None
    gold_lemma: str
    bucket: str
    detail: str


class ErrorAttributionSummary(BaseModel):
    """Mutually exclusive 5-bucket error attribution over missed gold lemmas."""

    split: str
    total_gold_content_lemmas: int
    total_matched_content_lemmas: int
    total_missed_content_lemmas: int
    bucket_counts: dict[str, int] = Field(default_factory=dict)
    bucket_pcts: dict[str, float] = Field(default_factory=dict)
    postprocessing_dropped_by_stage: dict[str, int] = Field(default_factory=dict)
    unit_level_stage_regressions: dict[str, int] = Field(default_factory=dict)
    bucket4_feature_deltas: list[FeatureDeltaRow] = Field(default_factory=list)
    examples_by_bucket: dict[str, list[MissedLemmaExample]] = Field(
        default_factory=dict
    )


class ProperNameAudit(BaseModel):
    """Verification of post-Wave-0 proper-name rendering across all 115 Thomas units."""

    total_thomas_units: int
    target_surface_counts: dict[str, int] = Field(default_factory=dict)
    jesus_all_surface_counts: dict[str, int] = Field(default_factory=dict)
    simon_all_surface_counts: dict[str, int] = Field(default_factory=dict)
    salome_all_surface_counts: dict[str, int] = Field(default_factory=dict)
    coptic_source_counts: dict[str, int] = Field(default_factory=dict)
    peje_is_total: int = 0
    peje_is_nominative_jesus: int = 0
    peje_is_oblique_jesus_units: list[str] = Field(default_factory=list)
    simon_unit_texts: dict[str, str] = Field(default_factory=dict)
    salome_unit_texts: dict[str, str] = Field(default_factory=dict)
    pr50_regression_cleared: bool = False


class OracleReport(BaseModel):
    """Complete Wave 1A candidate oracle and error attribution report."""

    model_id: str
    device: str
    rerank_weights: dict[str, Any] = Field(default_factory=dict)
    nt_dev_stages: list[NtStageOracleMetrics] = Field(default_factory=list)
    nt_holdout_stages: list[NtStageOracleMetrics] = Field(default_factory=list)
    poxy_stages: dict[str, list[PoxyStageOracleMetrics]] = Field(default_factory=dict)
    error_attribution: dict[str, ErrorAttributionSummary] = Field(default_factory=dict)
    feature_deltas: dict[str, FeatureDeltaSummary] = Field(default_factory=dict)
    thomas_proper_names: ProperNameAudit


def resolve_decoder_device(requested: str = "mps") -> str:
    """Resolve requested Torch device, falling back to CPU if accelerator absent."""
    req = requested.strip().lower()
    if req == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return req


def save_unit_traces_jsonl(traces: Sequence[UnitTrace], path: Path) -> None:
    """Persist ``UnitTrace`` records as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")


def load_unit_traces_jsonl(path: Path) -> list[UnitTrace]:
    """Load ``UnitTrace`` records from a JSONL file."""
    traces: list[UnitTrace] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                traces.append(UnitTrace.model_validate_json(s))
    return traces


def rerank_signed_weights(weights: RerankWeights) -> dict[str, float]:
    """Return signed score multipliers for each feature in ``ScoredCandidate``."""
    return {
        "fwd_n": weights.w_fwd,
        "rev_n": weights.w_rev,
        "lm_n": weights.w_lm,
        "loan_bonus": weights.w_loan,
        "cov_bonus": weights.w_cov,
        "bip_bonus": weights.w_bipartite_cov,
        "attn_cov": weights.w_attn_cov,
        "under_pen": -weights.w_under_len,
        "agree_pen": -weights.w_agree,
        "bare_copy_pen": -1.0,
        "adj_rep_pen": -1.0,
        "phrase_rep_pen": -1.0,
        "neg_pen": -1.0,
        "unaccented_copy_pen": -1.0,
        "single_glyph_pen": -1.0,
        "adj_same_lem_pen": -1.0,
        "homograph_pen": -1.0,
        "unk_pen": -1.0,
    }


def _build_loan_surface_to_meta(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None,
    paradigm_inflector: GreekInflector | None,
    legacy: bool = False,
) -> dict[str, tuple[str, str]]:
    """Build bare-surface -> ``(lemma, pos)`` fallback map for chunk loanwords."""
    if ccl_lexicon is None or paradigm_inflector is None:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for m in morphemes:
        g_hint = resolve_morpheme_loan_hint(m, ccl_lexicon, legacy=legacy)
        if not g_hint:
            continue
        g_pos_h = (
            "V-"
            if m.pos in {"V", "VSTAT", "VIMP"}
            else "N-"
            if m.pos in {"N", "NPROP"}
            else "A-"
            if m.pos == "ADJ"
            else "D-"
        )
        for form in paradigm_inflector.all_inflected_forms(
            g_hint, pos=g_pos_h, max_forms=64
        ):
            out.setdefault(strip_greek_diacritics(form), (g_hint, g_pos_h))
    return out


def analyze_greek_text_tokens(
    text: str,
    inflector: GreekInflector,
    *,
    loan_surface_to_meta: Mapping[str, tuple[str, str]] | None = None,
    coptic_seqs_per_word: Sequence[list[int]] | None = None,
    default_coptic_seqs: Sequence[int] | None = None,
) -> list[GeneratedToken]:
    """Analyze a candidate Greek string into ``GeneratedToken``s matching decoder_v2."""
    norm_txt = normalize_greek_target(text)
    words = norm_txt.split()
    if not words:
        return []
    n_words = len(words)
    fallback_seqs = list(default_coptic_seqs or (0,))
    out: list[GeneratedToken] = []
    for w_idx, word in enumerate(words):
        lem, mf, _lp = inflector.analyze_surface(word)[0]
        if mf.pos == "UNK":
            loan_meta = (
                loan_surface_to_meta.get(strip_greek_diacritics(word))
                if loan_surface_to_meta
                else None
            )
            if loan_meta is not None:
                lem, loan_pos = loan_meta
                mf = GreekMorphFeatures(pos=loan_pos)
            else:
                mf = GreekMorphFeatures(pos="UNK")
                lem = word.lower()
        if coptic_seqs_per_word is not None and w_idx < len(coptic_seqs_per_word):
            c_seqs = coptic_seqs_per_word[w_idx]
        else:
            frac_idx = min(
                len(fallback_seqs) - 1,
                int((w_idx / max(n_words, 1)) * len(fallback_seqs)),
            )
            c_seqs = [fallback_seqs[frac_idx]]
        out.append(
            GeneratedToken(
                seq=w_idx,
                surface=word,
                lemma=lem,
                morph=mf,
                coptic_seqs=sorted(c_seqs),
                provenance="N",
                confidence=0.5,
            )
        )
    return out


def _deduplicated_stage_candidates(
    chunk: ChunkTrace,
    stage_name: str,
) -> list[ScoredCandidate]:
    """Return deduplicated candidates for cumulative stage ``stage_name``."""
    allowed = STAGE_SETS[stage_name]
    by_text: dict[str, ScoredCandidate] = {}
    order: list[str] = []
    for cand in chunk.candidates:
        if allowed is not None and cand.stage not in allowed:
            continue
        txt = normalize_greek_target(cand.text)
        if not txt:
            continue
        if txt not in by_text:
            order.append(txt)
            by_text[txt] = cand
        else:
            prev = by_text[txt]
            # Prefer record from the selected stage when text equals selected_text,
            # otherwise keep the latest stage record for consistent features.
            if txt == normalize_greek_target(chunk.selected_text):
                if cand.stage == chunk.selected_stage:
                    by_text[txt] = cand
                elif prev.stage != chunk.selected_stage:
                    by_text[txt] = cand
            else:
                by_text[txt] = cand

    if stage_name == "all_stages":
        sel_norm = normalize_greek_target(chunk.selected_text)
        if sel_norm and sel_norm not in by_text:
            order.append(sel_norm)
            by_text[sel_norm] = ScoredCandidate(
                text=sel_norm,
                stage=chunk.selected_stage,
            )
    return [by_text[t] for t in order]


def _pick_selected_candidate_record(chunk: ChunkTrace) -> ScoredCandidate | None:
    """Find the ``ScoredCandidate`` corresponding to ``chunk.selected_text``."""
    sel_norm = normalize_greek_target(chunk.selected_text)
    if not sel_norm:
        return None
    best_match: ScoredCandidate | None = None
    for cand in chunk.candidates:
        if normalize_greek_target(cand.text) != sel_norm:
            continue
        if cand.stage == chunk.selected_stage:
            best_match = cand
        elif best_match is None or best_match.stage != chunk.selected_stage:
            best_match = cand
    return best_match


def _pick_comparable_candidate_record(
    chunk: ChunkTrace,
    cand_text: str,
    *,
    preferred_stage: str,
    preferred_strict_polarity: float | None,
) -> ScoredCandidate | None:
    """Find the most apples-to-apples ``ScoredCandidate`` for ``cand_text``."""
    target = normalize_greek_target(cand_text)
    matches = [c for c in chunk.candidates if normalize_greek_target(c.text) == target]
    if not matches:
        return None
    # 1. Exact same stage as selected (most direct comparison)
    same_stage = [c for c in matches if c.stage == preferred_stage]
    if same_stage:
        return same_stage[-1]
    # 2. Same strict_polarity setting so neg_pen / bare_copy_pen are comparable
    if preferred_strict_polarity is not None:
        same_pol = [
            c
            for c in matches
            if c.features.get("strict_polarity") == preferred_strict_polarity
        ]
        if same_pol:
            return same_pol[-1]
    return matches[-1]


def _stage_default_text(
    chunk: ChunkTrace,
    stage_name: str,
    pool: Sequence[ScoredCandidate],
) -> str:
    """Return the stage winner text for initializing coordinate ascent."""
    if stage_name == "all_stages":
        sel = normalize_greek_target(chunk.selected_text)
        if sel:
            return sel
    if stage_name == "pass1":
        w = normalize_greek_target(chunk.stage_winners.get("pass1", ""))
        if w:
            return w
    elif stage_name == "pass1+pass2":
        for key in ("pass2", "pass1"):
            w = normalize_greek_target(chunk.stage_winners.get(key, ""))
            if w:
                return w
    elif stage_name == "pass1+pass2+pass2b":
        for key in ("pass2b", "pass2", "pass1"):
            w = normalize_greek_target(chunk.stage_winners.get(key, ""))
            if w:
                return w
    return normalize_greek_target(pool[0].text) if pool else ""


def _nt_unit_raw_counts(
    pred_tokens: Sequence[GeneratedToken],
    pred_text: str,
    g_unit: GreekUnit,
) -> dict[str, Any]:
    """Compute exact per-unit NT overlap counts matching ``eval/benchmark.py``."""
    ref_text = g_unit.normalized_text or " ".join(t.surface for t in g_unit.tokens)
    p_content = [
        _norm_lemma(t.lemma) for t in pred_tokens if t.morph.pos in CONTENT_POS
    ]
    g_content = [
        _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
    ]
    cl_m, cl_p, cl_g = _multiset_overlap(p_content, g_content)
    cl_ord_m = _lcs_len(p_content, g_content)

    p_surf = [
        normalize_polytonic_surface(t.surface)
        for t in pred_tokens
        if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
    ]
    g_surf = [
        normalize_polytonic_surface(t.normalized or t.surface)
        for t in g_unit.tokens
        if t.morph.pos != "X-"
        and normalize_polytonic_surface(t.normalized or t.surface)
    ]
    s_m, s_p, s_g = _multiset_overlap(p_surf, g_surf)
    s_ord_m = _lcs_len(p_surf, g_surf)

    morph_checked = 0
    morph_ok = 0
    used_gold: set[int] = set()
    for pt in pred_tokens:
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

    _, _, cl_ord_f1 = _prf(cl_ord_m, cl_p, cl_g)
    _, _, cl_bag_f1 = _prf(cl_m, cl_p, cl_g)
    _, _, s_ord_f1 = _prf(s_ord_m, s_p, s_g)
    return {
        "ref_text": ref_text,
        "hyp_text": pred_text,
        "cl_m": cl_m,
        "cl_ord_m": cl_ord_m,
        "cl_p": cl_p,
        "cl_g": cl_g,
        "s_m": s_m,
        "s_ord_m": s_ord_m,
        "s_p": s_p,
        "s_g": s_g,
        "morph_checked": morph_checked,
        "morph_ok": morph_ok,
        "cl_ord_f1": cl_ord_f1,
        "cl_bag_f1": cl_bag_f1,
        "s_ord_f1": s_ord_f1,
    }


def _aggregate_nt_counts(
    stage: str,
    rows: Sequence[dict[str, Any]],
    *,
    avg_cands: float,
) -> NtStageOracleMetrics:
    cl_m = sum(int(r["cl_m"]) for r in rows)
    cl_ord_m = sum(int(r["cl_ord_m"]) for r in rows)
    cl_p = sum(int(r["cl_p"]) for r in rows)
    cl_g = sum(int(r["cl_g"]) for r in rows)
    s_ord_m = sum(int(r["s_ord_m"]) for r in rows)
    s_p = sum(int(r["s_p"]) for r in rows)
    s_g = sum(int(r["s_g"]) for r in rows)
    morph_checked = sum(int(r["morph_checked"]) for r in rows)
    morph_ok = sum(int(r["morph_ok"]) for r in rows)
    refs = [str(r["ref_text"]) for r in rows]
    hyps = [str(r["hyp_text"]) for r in rows]

    cp, cr, cf1 = _prf(cl_m, cl_p, cl_g)
    op, or_, of1 = _prf(cl_ord_m, cl_p, cl_g)
    _, _, s_ord_f1 = _prf(s_ord_m, s_p, s_g)
    chrf = compute_chrf_pp(refs, hyps)
    bleu = compute_bleu_4(refs, hyps)
    return NtStageOracleMetrics(
        stage=stage,
        unit_count=len(rows),
        avg_candidates_per_chunk=round(avg_cands, 2),
        ordered_content_lemma_precision=op,
        ordered_content_lemma_recall=or_,
        ordered_content_lemma_f1=of1,
        ordered_inflected_surface_f1=s_ord_f1,
        morph_accuracy_on_matched_lemmas=round(morph_ok / max(morph_checked, 1), 4),
        chrf_pp=chrf,
        bleu_4=bleu,
        content_lemma_precision=cp,
        content_lemma_recall=cr,
        content_lemma_f1=cf1,
        per_metric_ordered_surface_f1=s_ord_f1,
        per_metric_chrf_pp=chrf,
        per_metric_content_lemma_f1=cf1,
    )


def _select_nt_unit_oracle_chunks(
    unit_trace: UnitTrace,
    g_unit: GreekUnit,
    *,
    stage_name: str,
    inflector: GreekInflector,
    chunk_loan_maps: Sequence[Mapping[str, tuple[str, str]]],
    objective: str = "ordered_lemma",
) -> tuple[list[str], list[GeneratedToken], dict[str, Any]]:
    """Select best candidate per chunk for an NT unit via coordinate ascent."""
    pools: list[list[ScoredCandidate]] = [
        _deduplicated_stage_candidates(ch, stage_name) for ch in unit_trace.chunks
    ]
    chosen_texts: list[str] = [
        _stage_default_text(ch, stage_name, pool)
        for ch, pool in zip(unit_trace.chunks, pools, strict=True)
    ]
    sel_texts: list[str] = [
        normalize_greek_target(ch.selected_text) for ch in unit_trace.chunks
    ]

    tok_cache: dict[tuple[int, str], list[GeneratedToken]] = {}

    def _chunk_tokens(c_idx: int, txt: str) -> list[GeneratedToken]:
        key = (c_idx, txt)
        hit = tok_cache.get(key)
        if hit is not None:
            return hit
        lmap = chunk_loan_maps[c_idx] if c_idx < len(chunk_loan_maps) else {}
        toks = analyze_greek_text_tokens(
            txt,
            inflector,
            loan_surface_to_meta=lmap,
            default_coptic_seqs=unit_trace.chunks[c_idx].coptic_seqs or [0],
        )
        tok_cache[key] = toks
        return toks

    def _eval_combo(
        texts: Sequence[str],
        *,
        is_sel_match: bool,
        cand_score: float,
    ) -> tuple[tuple[float, ...], list[GeneratedToken], dict[str, Any]]:
        full_toks: list[GeneratedToken] = []
        for idx, t in enumerate(texts):
            full_toks.extend(_chunk_tokens(idx, t))
        full_txt = " ".join(t for t in texts if t)
        rc = _nt_unit_raw_counts(full_toks, full_txt, g_unit)
        u_chrf = compute_chrf_pp([str(rc["ref_text"])], [full_txt])
        sel_tie = 1.0 if is_sel_match else 0.0
        if objective == "ordered_surface":
            key_t: tuple[float, ...] = (
                float(rc["s_ord_f1"]),
                float(rc["cl_ord_f1"]),
                u_chrf,
                sel_tie,
                cand_score,
            )
        elif objective == "chrf_pp":
            key_t = (
                u_chrf,
                float(rc["cl_ord_f1"]),
                float(rc["s_ord_f1"]),
                sel_tie,
                cand_score,
            )
        elif objective == "bag_lemma":
            key_t = (
                float(rc["cl_bag_f1"]),
                float(rc["cl_ord_f1"]),
                float(rc["s_ord_f1"]),
                sel_tie,
                cand_score,
            )
        else:
            key_t = (
                float(rc["cl_ord_f1"]),
                float(rc["s_ord_f1"]),
                float(rc["cl_bag_f1"]),
                u_chrf,
                sel_tie,
                cand_score,
            )
        return key_t, full_toks, rc

    n_passes = 1 if len(unit_trace.chunks) <= 1 else 2
    for _pass in range(n_passes):
        changed = False
        for c_idx, pool in enumerate(pools):
            if not pool:
                continue
            best_key: tuple[float, ...] | None = None
            best_txt = chosen_texts[c_idx]
            for cand in pool:
                c_txt = normalize_greek_target(cand.text)
                trial = list(chosen_texts)
                trial[c_idx] = c_txt
                is_sel = c_txt == sel_texts[c_idx]
                c_sc = float(cand.total_score) if cand.total_score is not None else -1e6
                k_val, _, _ = _eval_combo(trial, is_sel_match=is_sel, cand_score=c_sc)
                if best_key is None or k_val > best_key:
                    best_key = k_val
                    best_txt = c_txt
            if best_txt != chosen_texts[c_idx]:
                chosen_texts[c_idx] = best_txt
                changed = True
        if not changed:
            break

    _, final_toks, final_rc = _eval_combo(
        chosen_texts, is_sel_match=True, cand_score=0.0
    )
    return chosen_texts, final_toks, final_rc


def evaluate_nt_oracle(
    *,
    unit_traces: Sequence[UnitTrace],
    coptic_units: Mapping[str, CopticUnit],
    greek_units: Mapping[str, GreekUnit],
    selected_generated: Mapping[str, GeneratedUnit] | None,
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon | None = None,
    paradigm_inflector: GreekInflector | None = None,
    legacy: bool = False,
    weights: RerankWeights | None = None,
    split_name: str = "nt",
) -> tuple[
    list[NtStageOracleMetrics],
    FeatureDeltaSummary,
    dict[str, dict[str, Any]],
]:
    """Evaluate Selected vs Stage-by-Stage Oracle and feature deltas on NT units."""
    # Precompute loan fallback maps per chunk for analyzer parity with decoder_v2
    unit_chunk_loan_maps: dict[str, list[dict[str, tuple[str, str]]]] = {}
    for tr in unit_traces:
        c_unit = coptic_units.get(tr.unit_id)
        seq_to_m = {m.seq: m for m in c_unit.morphemes} if c_unit is not None else {}
        lmaps: list[dict[str, tuple[str, str]]] = []
        for ch in tr.chunks:
            ch_ms = [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m]
            lmaps.append(
                _build_loan_surface_to_meta(
                    ch_ms,
                    ccl_lexicon=ccl_lexicon,
                    paradigm_inflector=paradigm_inflector,
                    legacy=legacy,
                )
            )
        unit_chunk_loan_maps[tr.unit_id] = lmaps

    # 1. Selected baseline
    sel_rows: list[dict[str, Any]] = []
    sel_f1_by_unit: dict[str, float] = {}
    for tr in unit_traces:
        g_unit = greek_units[tr.unit_id]
        gen = selected_generated.get(tr.unit_id) if selected_generated else None
        if gen is not None:
            pred_toks = gen.tokens
            pred_txt = gen.greek_text
        else:
            pred_toks = []
            for c_idx, ch in enumerate(tr.chunks):
                pred_toks.extend(
                    analyze_greek_text_tokens(
                        ch.selected_text,
                        inflector,
                        loan_surface_to_meta=unit_chunk_loan_maps[tr.unit_id][c_idx],
                        default_coptic_seqs=ch.coptic_seqs or [0],
                    )
                )
            pred_txt = " ".join(
                normalize_greek_target(ch.selected_text)
                for ch in tr.chunks
                if ch.selected_text.strip()
            )
        rc = _nt_unit_raw_counts(pred_toks, pred_txt, g_unit)
        sel_rows.append(rc)
        sel_f1_by_unit[tr.unit_id] = float(rc["cl_ord_f1"])

    sel_metrics = _aggregate_nt_counts("selected", sel_rows, avg_cands=1.0)
    results: list[NtStageOracleMetrics] = [sel_metrics]

    # Track per-unit all_stages oracle details for feature delta & diagnostics
    all_stage_oracle_info: dict[str, dict[str, Any]] = {}
    gap_pairs: list[tuple[ScoredCandidate, ScoredCandidate, float]] = []

    for stage_name in STAGE_ORDER:
        joint_rows: list[dict[str, Any]] = []
        surf_rows: list[dict[str, Any]] = []
        chrf_rows: list[dict[str, Any]] = []
        bag_rows: list[dict[str, Any]] = []
        cand_counts: list[int] = []

        for tr in unit_traces:
            g_unit = greek_units[tr.unit_id]
            lmaps = unit_chunk_loan_maps[tr.unit_id]
            for ch in tr.chunks:
                cand_counts.append(len(_deduplicated_stage_candidates(ch, stage_name)))

            chosen_texts, _toks, rc_joint = _select_nt_unit_oracle_chunks(
                tr,
                g_unit,
                stage_name=stage_name,
                inflector=inflector,
                chunk_loan_maps=lmaps,
                objective="ordered_lemma",
            )
            joint_rows.append(rc_joint)

            _, _, rc_surf = _select_nt_unit_oracle_chunks(
                tr,
                g_unit,
                stage_name=stage_name,
                inflector=inflector,
                chunk_loan_maps=lmaps,
                objective="ordered_surface",
            )
            surf_rows.append(rc_surf)

            _, _, rc_chrf = _select_nt_unit_oracle_chunks(
                tr,
                g_unit,
                stage_name=stage_name,
                inflector=inflector,
                chunk_loan_maps=lmaps,
                objective="chrf_pp",
            )
            chrf_rows.append(rc_chrf)

            _, _, rc_bag = _select_nt_unit_oracle_chunks(
                tr,
                g_unit,
                stage_name=stage_name,
                inflector=inflector,
                chunk_loan_maps=lmaps,
                objective="bag_lemma",
            )
            bag_rows.append(rc_bag)

            if stage_name == "all_stages":
                u_oracle_f1 = float(rc_joint["cl_ord_f1"])
                u_sel_f1 = sel_f1_by_unit[tr.unit_id]
                f1_gain = u_oracle_f1 - u_sel_f1
                all_stage_oracle_info[tr.unit_id] = {
                    "selected_f1": u_sel_f1,
                    "oracle_f1": u_oracle_f1,
                    "f1_gain": round(f1_gain, 4),
                    "oracle_chunks": chosen_texts,
                }
                if f1_gain > 0.02:
                    for c_idx, ch in enumerate(tr.chunks):
                        o_txt = chosen_texts[c_idx]
                        s_txt = normalize_greek_target(ch.selected_text)
                        if o_txt == s_txt:
                            continue
                        sel_rec = _pick_selected_candidate_record(ch)
                        if sel_rec is None:
                            continue
                        orc_rec = _pick_comparable_candidate_record(
                            ch,
                            o_txt,
                            preferred_stage=sel_rec.stage,
                            preferred_strict_polarity=sel_rec.features.get(
                                "strict_polarity"
                            ),
                        )
                        if orc_rec is not None:
                            gap_pairs.append((orc_rec, sel_rec, f1_gain))

        avg_c = sum(cand_counts) / max(len(cand_counts), 1)
        m = _aggregate_nt_counts(stage_name, joint_rows, avg_cands=avg_c)
        m_surf = _aggregate_nt_counts(stage_name, surf_rows, avg_cands=avg_c)
        m_chrf = _aggregate_nt_counts(stage_name, chrf_rows, avg_cands=avg_c)
        m_bag = _aggregate_nt_counts(stage_name, bag_rows, avg_cands=avg_c)

        m = m.model_copy(
            update={
                "per_metric_ordered_surface_f1": m_surf.ordered_inflected_surface_f1,
                "per_metric_chrf_pp": m_chrf.chrf_pp,
                "per_metric_content_lemma_f1": m_bag.content_lemma_f1,
                "selection_gap_ordered_lemma_f1": round(
                    m.ordered_content_lemma_f1 - sel_metrics.ordered_content_lemma_f1, 4
                ),
                "selection_gap_ordered_surface_f1": round(
                    m.ordered_inflected_surface_f1
                    - sel_metrics.ordered_inflected_surface_f1,
                    4,
                ),
                "selection_gap_chrf_pp": round(m.chrf_pp - sel_metrics.chrf_pp, 4),
                "selection_gap_content_lemma_f1": round(
                    m.content_lemma_f1 - sel_metrics.content_lemma_f1, 4
                ),
                "selection_gap_per_metric_surface_f1": round(
                    m_surf.ordered_inflected_surface_f1
                    - sel_metrics.ordered_inflected_surface_f1,
                    4,
                ),
                "selection_gap_per_metric_chrf_pp": round(
                    m_chrf.chrf_pp - sel_metrics.chrf_pp, 4
                ),
                "selection_gap_per_metric_content_lemma_f1": round(
                    m_bag.content_lemma_f1 - sel_metrics.content_lemma_f1, 4
                ),
            }
        )
        results.append(m)

    feat_summary = compute_feature_deltas(
        gap_pairs,
        split_name=split_name,
        total_evaluated=len(unit_traces),
        weights=weights or RerankWeights(),
    )
    return results, feat_summary, all_stage_oracle_info


def compute_feature_deltas(
    pairs: Sequence[tuple[ScoredCandidate, ScoredCandidate, float]],
    *,
    split_name: str,
    total_evaluated: int,
    weights: RerankWeights,
    f1_gap_threshold: float = 0.02,
) -> FeatureDeltaSummary:
    """Compute average ``features[k]`` delta ``(oracle - selected)`` on gap pairs."""
    signed_w = rerank_signed_weights(weights)
    if not pairs:
        return FeatureDeltaSummary(
            split=split_name,
            f1_gap_threshold=f1_gap_threshold,
            total_evaluated=total_evaluated,
            gap_pair_count=0,
            mean_f1_gain_on_gap_pairs=0.0,
            mean_total_score_delta=0.0,
            rows=[],
        )

    all_keys: list[str] = sorted(
        {
            k
            for orc, sel, _ in pairs
            for k in (*orc.features.keys(), *sel.features.keys())
        }
    )
    rows: list[FeatureDeltaRow] = []
    n = len(pairs)
    for feat in all_keys:
        o_vals = [float(orc.features.get(feat, 0.0)) for orc, _sel, _ in pairs]
        s_vals = [float(sel.features.get(feat, 0.0)) for _orc, sel, _ in pairs]
        deltas = [o - s for o, s in zip(o_vals, s_vals, strict=True)]
        mean_o = sum(o_vals) / n
        mean_s = sum(s_vals) / n
        mean_d = sum(deltas) / n
        sw = float(signed_w.get(feat, 0.0))
        w_delta = sw * mean_d
        n_hi = sum(1 for d in deltas if d > 1e-6)
        n_lo = sum(1 for d in deltas if d < -1e-6)
        n_nz = n_hi + n_lo
        rows.append(
            FeatureDeltaRow(
                feature=feat,
                rerank_signed_weight=round(sw, 4),
                n_pairs=n,
                mean_oracle=round(mean_o, 4),
                mean_selected=round(mean_s, 4),
                mean_delta=round(mean_d, 4),
                weighted_score_delta=round(w_delta, 4),
                pct_oracle_higher=round(100.0 * n_hi / n, 1),
                pct_oracle_lower=round(100.0 * n_lo / n, 1),
                pct_nonzero=round(100.0 * n_nz / n, 1),
            )
        )

    # Sort most-hurting reranker terms first, then diagnostic features by |delta|
    rows.sort(
        key=lambda r: (
            0 if abs(r.rerank_signed_weight) > 1e-9 else 1,
            r.weighted_score_delta
            if abs(r.rerank_signed_weight) > 1e-9
            else -abs(r.mean_delta),
            r.feature,
        )
    )
    score_deltas = [
        float(orc.total_score) - float(sel.total_score)
        for orc, sel, _ in pairs
        if orc.total_score is not None and sel.total_score is not None
    ]
    mean_gain = sum(g for _, _, g in pairs) / n
    mean_sc_d = sum(score_deltas) / len(score_deltas) if score_deltas else 0.0
    return FeatureDeltaSummary(
        split=split_name,
        f1_gap_threshold=f1_gap_threshold,
        total_evaluated=total_evaluated,
        gap_pair_count=n,
        mean_f1_gain_on_gap_pairs=round(mean_gain, 4),
        mean_total_score_delta=round(mean_sc_d, 4),
        rows=rows,
    )


def _align_chunk_candidates_with_decoder(
    decoder: NeuralKoineDecoder,
    morphemes: Sequence[CopticMorpheme],
    candidates: Sequence[ScoredCandidate],
    *,
    loan_surface_to_meta: Mapping[str, tuple[str, str]],
) -> dict[str, list[GeneratedToken]]:
    """Align candidate texts to chunk Coptic seqs via exact decoder cross-attention."""
    if not candidates or not morphemes:
        return {}
    src_text, char_spans = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=decoder.ccl_lexicon,
        domain_tag="<DOM_NT>",
        v1_draft=None,
        greekify=decoder._greekify,
        unaccented_hints=decoder._unaccented,
        native_gloss_hints=decoder.native_gloss_hints,
        target_tag=decoder._tgt_grc_tag,
        canonicalize_preps=decoder._canonicalize_preps,
        explicit_morph_cues=decoder._explicit_morph_cues,
        decompose_compounds=decoder._decompose_compounds,
        known_coptic_lemmas=decoder._known_coptic_lemmas or None,
        legacy_engine=decoder._inference_generation != "v5",
    )
    src_ids, tok_to_seq = decoder.tokenizer.encode_with_coptic_seq_map(
        src_text, char_spans
    )
    chunk_seqs = [m.seq for m in morphemes if m.pos != "PUNCT"] or [
        m.seq for m in morphemes
    ]
    seq_to_rel: dict[int, float] = {
        sq: (idx + 0.5) / max(len(chunk_seqs), 1) for idx, sq in enumerate(chunk_seqs)
    }

    cand_list = list(candidates)
    tgt_seqs: list[list[int]] = [
        list(c.token_ids)
        if c.token_ids is not None and len(c.token_ids) >= 2
        else decoder.tokenizer.encode(decoder._norm_model_greek(c.text))
        for c in cand_list
    ]
    attns = decoder._extract_cross_attention_batch(src_ids, tgt_seqs)

    out: dict[str, list[GeneratedToken]] = {}
    for cand, seq, attn in zip(cand_list, tgt_seqs, attns, strict=True):
        c_norm = normalize_greek_target(cand.text)
        word_groups = decoder.tokenizer.piece_word_groups(seq)
        n_words = max(len(word_groups), 1)
        n_rows = len(attn)
        n_cols = len(attn[0]) if attn else 0
        col_mean: list[float] = [0.0] * n_cols
        if n_rows > 0 and n_cols > 0:
            for row in attn:
                for c_i, val in enumerate(row):
                    col_mean[c_i] += val
            inv_r = 1.0 / n_rows
            col_mean = [v * inv_r for v in col_mean]

        words_seq: list[str] = []
        prim_seqs: list[int] = []
        for w_idx, (word_raw, piece_positions) in enumerate(word_groups):
            w_clean = normalize_greek_target(decoder._norm_model_greek(word_raw))
            if not w_clean:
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
                top_sq = sorted(seq_mass.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                frac_idx = min(
                    len(chunk_seqs) - 1,
                    int((w_idx / n_words) * len(chunk_seqs)),
                )
                top_sq = chunk_seqs[frac_idx]
            words_seq.append(w_clean)
            prim_seqs.append(top_sq)

        if decoder.weights.multi_morpheme_align and prim_seqs:
            seq_spans = assign_bound_group_coptic_seqs(prim_seqs, morphemes)
        else:
            seq_spans = [[sq] for sq in prim_seqs]
        toks = analyze_greek_text_tokens(
            " ".join(words_seq),
            decoder.inflector,
            loan_surface_to_meta=loan_surface_to_meta,
            coptic_seqs_per_word=seq_spans,
            default_coptic_seqs=chunk_seqs,
        )
        out[c_norm] = toks
    return out


def _build_poxy_chunk_cand_tokens(
    *,
    clause_map: FragmentClauseMap,
    thomas_units: Mapping[str, CopticUnit],
    thomas_traces: Mapping[str, UnitTrace],
    selected_generated: Mapping[str, GeneratedUnit] | None,
    inflector: GreekInflector,
    decoder: NeuralKoineDecoder | None = None,
    ccl_lexicon: CclLexicon | None = None,
    paradigm_inflector: GreekInflector | None = None,
) -> dict[tuple[str, int], dict[str, list[GeneratedToken]]]:
    """Build span-sliceable token analyses for all candidates on P.Oxy. chunks."""
    ccl = ccl_lexicon or (decoder.ccl_lexicon if decoder is not None else None)
    p_inf = paradigm_inflector or (
        decoder.paradigm_inflector if decoder is not None else None
    )
    legacy = decoder._inference_generation != "v5" if decoder is not None else False

    partial_chunks: set[tuple[str, int]] = set()
    for span in clause_map.spans:
        tr = thomas_traces.get(span.unit_id)
        if tr is None:
            continue
        seq_set = set(range(span.coptic_start, span.coptic_end))
        if not seq_set:
            continue
        for c_idx, ch in enumerate(tr.chunks):
            ch_set = set(ch.coptic_seqs)
            if (ch_set & seq_set) and not (ch_set <= seq_set):
                partial_chunks.add((span.unit_id, c_idx))

    chunk_cand_tokens: dict[tuple[str, int], dict[str, list[GeneratedToken]]] = {}
    scored_unit_ids = {
        sp.unit_id for sp in clause_map.spans if sp.unit_id in thomas_traces
    }
    for uid in sorted(scored_unit_ids):
        tr = thomas_traces[uid]
        c_unit = thomas_units[uid]
        seq_to_m = {m.seq: m for m in c_unit.morphemes}
        gen = selected_generated.get(uid) if selected_generated else None

        for c_idx, ch in enumerate(tr.chunks):
            ch_ms = [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m]
            lmap = _build_loan_surface_to_meta(
                ch_ms,
                ccl_lexicon=ccl,
                paradigm_inflector=p_inf,
                legacy=legacy,
            )
            all_cands = _deduplicated_stage_candidates(ch, "all_stages")
            # Also ensure every stage_winner text is present in cand_map
            seen_txts = {normalize_greek_target(c.text) for c in all_cands}
            for w_txt in ch.stage_winners.values():
                wn = normalize_greek_target(w_txt)
                if wn and wn not in seen_txts:
                    seen_txts.add(wn)
                    all_cands.append(ScoredCandidate(text=wn, stage="stage_winner"))
            ch_seq_set = set(ch.coptic_seqs)
            non_punct_seqs = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
                ch.coptic_seqs
            )

            cand_map: dict[str, list[GeneratedToken]] = {}
            if decoder is not None and (uid, c_idx) in partial_chunks:
                cand_map = _align_chunk_candidates_with_decoder(
                    decoder,
                    ch_ms,
                    all_cands,
                    loan_surface_to_meta=lmap,
                )
            else:
                for cand in all_cands:
                    c_norm = normalize_greek_target(cand.text)
                    cand_map[c_norm] = analyze_greek_text_tokens(
                        c_norm,
                        inflector,
                        loan_surface_to_meta=lmap,
                        default_coptic_seqs=non_punct_seqs,
                    )

            sel_norm = normalize_greek_target(ch.selected_text)
            if gen is not None and sel_norm:
                sel_ch_toks = [t for t in gen.tokens if set(t.coptic_seqs) & ch_seq_set]
                if sel_ch_toks:
                    cand_map[sel_norm] = sel_ch_toks
            chunk_cand_tokens[(uid, c_idx)] = cand_map
    return chunk_cand_tokens


def _cnt_int(counts: Mapping[str, Any], key: str) -> int:
    val = counts[key]
    return int(val) if isinstance(val, (int, float)) else 0


def _score_span_prf(counts: Mapping[str, Any]) -> float:
    return _prf(
        _cnt_int(counts, "so_ord_matched"),
        _cnt_int(counts, "so_pred"),
        _cnt_int(counts, "so_gold"),
    )[2]


def evaluate_poxy_oracle(
    *,
    clause_map: FragmentClauseMap,
    frag_corpus: FragmentCorpus,
    thomas_units: Mapping[str, CopticUnit],
    thomas_traces: Mapping[str, UnitTrace],
    selected_generated: Mapping[str, GeneratedUnit] | None,
    lemmatiser: _AttestedGreekLemmatiser,
    inflector: GreekInflector,
    decoder: NeuralKoineDecoder | None = None,
    ccl_lexicon: CclLexicon | None = None,
    paradigm_inflector: GreekInflector | None = None,
    weights: RerankWeights | None = None,
    chunk_cand_tokens: dict[tuple[str, int], dict[str, list[GeneratedToken]]]
    | None = None,
) -> tuple[
    dict[str, list[PoxyStageOracleMetrics]],
    FeatureDeltaSummary,
]:
    """Evaluate Selected vs Stage-by-Stage Oracle across all P.Oxy. strata."""
    frag_by_id = {t.id: t for t in frag_corpus.transcriptions}
    if chunk_cand_tokens is None:
        chunk_cand_tokens = _build_poxy_chunk_cand_tokens(
            clause_map=clause_map,
            thomas_units=thomas_units,
            thomas_traces=thomas_traces,
            selected_generated=selected_generated,
            inflector=inflector,
            decoder=decoder,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
        )

    def _span_stratum_tags(span: FragmentClauseSpan) -> list[str]:
        tags = ["overall"]
        if span.divergent_witness:
            tags.append("divergent")
        else:
            tags.append("convergent")
            if span.unit_id in NON_SYNOPTIC_POXY_THOMAS_UNITS:
                tags.append("convergent_non_synoptic")
            else:
                tags.append("convergent_synoptic")
        return tags

    def _score_span_tokens(
        span: FragmentClauseSpan,
        tokens: list[GeneratedToken],
    ) -> dict[str, Any]:
        c_unit = thomas_units[span.unit_id]
        c_slice_ms = c_unit.morphemes[span.coptic_start : span.coptic_end]
        greek_loans = [
            (m.seq, m.lemma or m.norm)
            for m in c_slice_ms
            if m.lang == "Greek" and m.pos in _CONTENT_COPTIC_POS
        ]
        tx = frag_by_id[span.transcription_id]
        counts, _summary = score_fragment_span_lacuna_aware(
            span=span,
            frag_words=tx.words,
            pred_tokens=tokens,
            lemmatiser=lemmatiser,
            greek_loan_morphemes=greek_loans,
        )
        return counts

    def _select_span_oracle(
        span: FragmentClauseSpan,
        *,
        stage_name: str,
        objective: str,
    ) -> tuple[dict[str, Any], list[tuple[int, str]], int]:
        tr = thomas_traces[span.unit_id]
        seq_set = set(range(span.coptic_start, span.coptic_end))
        if not seq_set:
            return _score_span_tokens(span, []), [], 0
        ov_idxs = [
            c_idx for c_idx, ch in enumerate(tr.chunks) if set(ch.coptic_seqs) & seq_set
        ]
        if not ov_idxs:
            return _score_span_tokens(span, []), [], 0

        pools = [
            _deduplicated_stage_candidates(tr.chunks[c_idx], stage_name)
            for c_idx in ov_idxs
        ]
        n_cands_sum = sum(len(p) for p in pools)
        chosen = [
            _stage_default_text(tr.chunks[c_idx], stage_name, pool)
            for c_idx, pool in zip(ov_idxs, pools, strict=True)
        ]
        sel_texts = [
            normalize_greek_target(tr.chunks[c_idx].selected_text) for c_idx in ov_idxs
        ]

        def _assemble_span_tokens(texts: Sequence[str]) -> list[GeneratedToken]:
            toks: list[GeneratedToken] = []
            for c_idx, txt in zip(ov_idxs, texts, strict=True):
                c_toks = chunk_cand_tokens[(span.unit_id, c_idx)].get(txt, [])
                toks.extend(t for t in c_toks if set(t.coptic_seqs) & seq_set)
            return toks

        def _obj_key(
            counts: Mapping[str, Any],
            *,
            is_sel: bool,
            cand_score: float,
        ) -> tuple[float, ...]:
            _, _, so_ord_f1 = _prf(
                int(counts["so_ord_matched"]),
                int(counts["so_pred"]),
                int(counts["so_gold"]),
            )
            _, _, so_bag_f1 = _prf(
                int(counts["so_matched"]),
                int(counts["so_pred"]),
                int(counts["so_gold"]),
            )
            _, _, clr_f1 = _prf(
                int(counts["clr_m"]),
                int(counts["clr_pa"]),
                int(counts["clr_tot"]),
            )
            _, _, it_f1 = _prf(
                int(counts["it_m"]),
                int(counts["it_pa"]),
                int(counts["surv_it_tot"]),
            )
            sel_tie = 1.0 if is_sel else 0.0
            if objective == "clear_char":
                return (clr_f1, it_f1, so_ord_f1, sel_tie, cand_score)
            return (so_ord_f1, clr_f1, it_f1, so_bag_f1, sel_tie, cand_score)

        # Pick best candidate per overlapping chunk independently against span gold
        # (2-pass coordinate ascent when multi-chunk spans exist).
        n_passes = 1 if len(ov_idxs) <= 1 else 2
        for _p in range(n_passes):
            changed = False
            for pos_i, pool in enumerate(pools):
                if not pool:
                    continue
                best_k: tuple[float, ...] | None = None
                best_txt = chosen[pos_i]
                for cand in pool:
                    c_txt = normalize_greek_target(cand.text)
                    trial = list(chosen)
                    trial[pos_i] = c_txt
                    cnts = _score_span_tokens(span, _assemble_span_tokens(trial))
                    c_sc = (
                        float(cand.total_score)
                        if cand.total_score is not None
                        else -1e6
                    )
                    k_val = _obj_key(
                        cnts, is_sel=(c_txt == sel_texts[pos_i]), cand_score=c_sc
                    )
                    if best_k is None or k_val > best_k:
                        best_k = k_val
                        best_txt = c_txt
                if best_txt != chosen[pos_i]:
                    chosen[pos_i] = best_txt
                    changed = True
            if not changed:
                break

        final_counts = _score_span_tokens(span, _assemble_span_tokens(chosen))
        return final_counts, list(zip(ov_idxs, chosen, strict=True)), n_cands_sum

    strata_names = (
        "convergent",
        "convergent_non_synoptic",
        "convergent_synoptic",
        "divergent",
        "overall",
    )

    # 1. Selected baseline across all spans (exact benchmark.py parity)
    sel_by_stratum: dict[str, tuple[list[dict[str, Any]], list[FragmentClauseSpan]]] = {
        st: ([], []) for st in strata_names
    }
    sel_span_f1: dict[str, float] = {}
    for span in clause_map.spans:
        if span.unit_id not in thomas_traces:
            continue
        seq_set = set(range(span.coptic_start, span.coptic_end))
        gen = selected_generated.get(span.unit_id) if selected_generated else None
        if gen is not None:
            span_toks = (
                [t for t in gen.tokens if set(t.coptic_seqs) & seq_set]
                if seq_set
                else []
            )
        else:
            tr = thomas_traces[span.unit_id]
            span_toks = []
            if seq_set:
                for c_idx, ch in enumerate(tr.chunks):
                    if set(ch.coptic_seqs) & seq_set:
                        sel_t = normalize_greek_target(ch.selected_text)
                        c_toks = chunk_cand_tokens[(span.unit_id, c_idx)].get(sel_t, [])
                        span_toks.extend(
                            t for t in c_toks if set(t.coptic_seqs) & seq_set
                        )
        cnts = _score_span_tokens(span, span_toks)
        _, _, s_f1 = _prf(
            int(cnts["so_ord_matched"]), int(cnts["so_pred"]), int(cnts["so_gold"])
        )
        sel_span_f1[span.span_id] = s_f1
        for tag in _span_stratum_tags(span):
            sel_by_stratum[tag][0].append(cnts)
            sel_by_stratum[tag][1].append(span)

    def _to_poxy_stage_metrics(
        stage: str,
        stratum: str,
        rows: list[dict[str, Any]],
        spans: list[FragmentClauseSpan],
        *,
        clear_rows: list[dict[str, Any]] | None = None,
        avg_cands: float = 1.0,
        sel_ref: PoxyStageOracleMetrics | None = None,
    ) -> PoxyStageOracleMetrics:
        agg = _aggregate_frag_stratum(rows, spans)
        agg_clr = (
            _aggregate_frag_stratum(clear_rows, spans)
            if clear_rows is not None
            else agg
        )
        pm_clr = agg_clr.clear_surviving_char_f1_itacism
        gap_ord = (
            round(
                agg.surviving_only_ordered_content_lemma_f1
                - sel_ref.surviving_only_ordered_content_lemma_f1,
                4,
            )
            if sel_ref is not None
            else 0.0
        )
        gap_clr = (
            round(
                agg.clear_surviving_char_f1_itacism
                - sel_ref.clear_surviving_char_f1_itacism,
                4,
            )
            if sel_ref is not None
            else 0.0
        )
        gap_pm_clr = (
            round(pm_clr - sel_ref.clear_surviving_char_f1_itacism, 4)
            if sel_ref is not None
            else 0.0
        )
        return PoxyStageOracleMetrics(
            stage=stage,
            stratum=stratum,
            span_count=agg.span_count,
            unit_count=agg.unit_count,
            avg_candidates_per_overlapping_chunk=round(avg_cands, 2),
            surviving_only_word_count=agg.surviving_only_word_count,
            surviving_only_ordered_content_lemma_precision=(
                agg.surviving_only_ordered_content_lemma_precision
            ),
            surviving_only_ordered_content_lemma_recall=(
                agg.surviving_only_ordered_content_lemma_recall
            ),
            surviving_only_ordered_content_lemma_f1=(
                agg.surviving_only_ordered_content_lemma_f1
            ),
            surviving_only_content_lemma_f1=agg.surviving_only_content_lemma_f1,
            clear_surviving_word_count=agg.clear_surviving_word_count,
            clear_surviving_char_f1_itacism=agg.clear_surviving_char_f1_itacism,
            surviving_char_f1_itacism=agg.surviving_char_f1_itacism,
            per_metric_clear_char_f1_itacism=pm_clr,
            selection_gap_ordered_lemma_f1=gap_ord,
            selection_gap_clear_char_f1=gap_clr,
            selection_gap_per_metric_clear_char_f1=gap_pm_clr,
        )

    out_by_stratum: dict[str, list[PoxyStageOracleMetrics]] = {}
    sel_ref_by_stratum: dict[str, PoxyStageOracleMetrics] = {}
    for st in strata_names:
        s_rows, s_spans = sel_by_stratum[st]
        m_sel = _to_poxy_stage_metrics("selected", st, s_rows, s_spans, avg_cands=1.0)
        sel_ref_by_stratum[st] = m_sel
        out_by_stratum[st] = [m_sel]

    poxy_conv_gap_pairs: list[tuple[ScoredCandidate, ScoredCandidate, float]] = []
    conv_span_count = 0

    for stage_name in STAGE_ORDER:
        st_ord_rows: dict[str, list[dict[str, Any]]] = {st: [] for st in strata_names}
        st_clr_rows: dict[str, list[dict[str, Any]]] = {st: [] for st in strata_names}
        st_spans: dict[str, list[FragmentClauseSpan]] = {st: [] for st in strata_names}
        st_cand_totals: dict[str, list[int]] = {st: [] for st in strata_names}

        for span in clause_map.spans:
            if span.unit_id not in thomas_traces:
                continue
            cnts_ord, chosen_pairs, n_c = _select_span_oracle(
                span, stage_name=stage_name, objective="ordered_lemma"
            )
            cnts_clr, _, _ = _select_span_oracle(
                span, stage_name=stage_name, objective="clear_char"
            )
            for tag in _span_stratum_tags(span):
                st_ord_rows[tag].append(cnts_ord)
                st_clr_rows[tag].append(cnts_clr)
                st_spans[tag].append(span)
                if n_c > 0:
                    st_cand_totals[tag].append(n_c)

            if stage_name == "all_stages" and not span.divergent_witness:
                conv_span_count += 1
                _, _, o_f1 = _prf(
                    int(cnts_ord["so_ord_matched"]),
                    int(cnts_ord["so_pred"]),
                    int(cnts_ord["so_gold"]),
                )
                f1_gain = o_f1 - sel_span_f1[span.span_id]
                if f1_gain > 0.02:
                    tr = thomas_traces[span.unit_id]
                    for c_idx, o_txt in chosen_pairs:
                        ch = tr.chunks[c_idx]
                        if o_txt == normalize_greek_target(ch.selected_text):
                            continue
                        sel_rec = _pick_selected_candidate_record(ch)
                        if sel_rec is None:
                            continue
                        orc_rec = _pick_comparable_candidate_record(
                            ch,
                            o_txt,
                            preferred_stage=sel_rec.stage,
                            preferred_strict_polarity=sel_rec.features.get(
                                "strict_polarity"
                            ),
                        )
                        if orc_rec is not None:
                            poxy_conv_gap_pairs.append((orc_rec, sel_rec, f1_gain))

        for st in strata_names:
            c_list = st_cand_totals[st]
            avg_c = sum(c_list) / len(c_list) if c_list else 0.0
            out_by_stratum[st].append(
                _to_poxy_stage_metrics(
                    stage_name,
                    st,
                    st_ord_rows[st],
                    st_spans[st],
                    clear_rows=st_clr_rows[st],
                    avg_cands=avg_c,
                    sel_ref=sel_ref_by_stratum[st],
                )
            )

    poxy_feat_summary = compute_feature_deltas(
        poxy_conv_gap_pairs,
        split_name="poxy_convergent",
        total_evaluated=conv_span_count,
        weights=weights or RerankWeights(),
    )
    return out_by_stratum, poxy_feat_summary


_LEXICAL_CONTENT_AND_PRED_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VBD", "VIMP", "ADV", "NUM", "COP", "EXIST", "IMOD"}
)


def _morpheme_lexical_candidates(
    m: CopticMorpheme,
    *,
    ccl_lexicon: CclLexicon | None,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None,
    legacy: bool = False,
) -> set[str]:
    """Return bare Greek lemmas reachable for one morpheme's analyzed (lemma, pos)."""
    cands: set[str] = set()
    norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
    lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
    key_lem = lem_s or norm_s
    if not key_lem:
        return cands

    is_content_like = m.pos in _LEXICAL_CONTENT_AND_PRED_POS

    if ccl_lexicon is not None and is_content_like:
        gh = resolve_morpheme_loan_hint(m, ccl_lexicon, legacy=legacy)
        if gh:
            cands.add(_norm_lemma(gh))
        for entry in ccl_lexicon.resolve(
            norm=norm_s or key_lem, lemma=key_lem, pos=m.pos, lang=m.lang
        ):
            cands.add(_norm_lemma(entry.greek_lemma))

    if native_gloss_hints and is_content_like:
        c_pos_key = (
            "VS"
            if m.pos == "VSTAT"
            else "N"
            if m.pos == "NPROP"
            else "V"
            if m.pos in {"VBD", "VIMP"}
            else m.pos
        )
        for k_try in (
            f"{key_lem}|{c_pos_key}",
            f"{key_lem}|{m.pos}",
            key_lem,
            norm_s,
        ):
            gl = native_gloss_hints.get(k_try)
            if gl:
                cands.add(_norm_lemma(gl))

    if lexical_model is not None:
        cpos = coarse_coptic_pos(m.pos)
        for lc in lexical_model._by_lemma_pos.get((key_lem, cpos), []):
            cands.add(_norm_lemma(lc.greek_lemma))
        if is_content_like:
            for lc in lexical_model.lookup(
                coptic_lemma=key_lem,
                coptic_pos=m.pos,
                coptic_norm=norm_s,
                lang=m.lang,
                ccl_lexicon=ccl_lexicon,
            ):
                cands.add(_norm_lemma(lc.greek_lemma))
            if norm_s and norm_s != key_lem:
                for lc in lexical_model.lookup(
                    coptic_lemma=norm_s,
                    coptic_pos=m.pos,
                    coptic_norm=norm_s,
                    lang=m.lang,
                    ccl_lexicon=ccl_lexicon,
                ):
                    cands.add(_norm_lemma(lc.greek_lemma))
    return cands


def _unit_lexical_support(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None,
    legacy: bool = False,
) -> tuple[Counter[str], dict[int, set[str]]]:
    """Count how many analyzed morphemes support each bare Greek lemma."""
    per_seq: dict[int, set[str]] = defaultdict(set)
    # Include build_coptic_content_candidate_sets (exact decoder candidate set)
    for sq, cset in build_coptic_content_candidate_sets(
        morphemes,
        ccl_lexicon=ccl_lexicon,
        lexical_model=lexical_model,
        native_gloss_hints=native_gloss_hints,
    ):
        per_seq[sq].update(cset)
    # Also include all non-PUNCT morphemes (e.g. COP -> εἰμί, EXIST -> ἔχω, IMOD)
    for m in morphemes:
        if m.pos == "PUNCT":
            continue
        per_seq[m.seq].update(
            _morpheme_lexical_candidates(
                m,
                ccl_lexicon=ccl_lexicon,
                lexical_model=lexical_model,
                native_gloss_hints=native_gloss_hints,
                legacy=legacy,
            )
        )
    support: Counter[str] = Counter()
    for cset in per_seq.values():
        for lem in cset:
            support[lem] += 1
    return support, per_seq


_AMBIGUOUS_TINY_CLITICS: frozenset[str] = frozenset(
    {"ⲡ", "ⲧ", "ⲛ", "ⲡⲉ", "ⲧⲉ", "ⲛⲉ", "ϥ", "ⲥ", "ⲕ", "ⲩ", "ⲓ", "ⲟⲩ", "ⲙ", "ⲉ", "ⲁ"}
)


def _high_conf_lex_has_lemma(
    cands: Sequence[Any],
    gold_lemma: str,
    *,
    min_prob: float = 0.08,
    min_count: float = 2.0,
) -> bool:
    """Return True if ``cands`` contains a non-noisy alignment to ``gold_lemma``."""
    for lc in cands:
        if _norm_lemma(lc.greek_lemma) != gold_lemma:
            continue
        if lc.provenance == "L":
            return True
        if lc.prob_g_given_c >= min_prob and (lc.count_nt + lc.count_ot) >= min_count:
            return True
    return False


def _detect_coptic_analysis_error(
    gold_lemma: str,
    *,
    c_unit: CopticUnit,
    morphemes: Sequence[CopticMorpheme],
    per_seq_lex: Mapping[int, set[str]],
    coptic_analyzer: CopticAnalyzer | None,
    ccl_lexicon: CclLexicon | None,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None,
    doc_bare_stems: set[str] | None = None,
) -> str | None:
    """Return diagnostic reason if CopticAnalyzer caused missing ``gold_lemma``."""
    if coptic_analyzer is None or c_unit.source_id != "copsahhorner":
        return None

    # 1. Wrong POS or wrong lemmatization on an already-segmented morpheme:
    #    a DIFFERENT coarse POS (e.g. numeral `ⲥⲉ`="60" tagged PPERS, or verb
    #    `ⲙⲟⲩⲧⲉ`/`ⲣⲱⲧ` tagged N) recovers gold_lemma with high lexical confidence.
    for m in morphemes:
        if m.pos == "PUNCT":
            continue
        if gold_lemma in per_seq_lex.get(m.seq, ()):
            continue
        norm_s = normalize_coptic(m.norm).replace("\u2cff", "")
        lem_s = normalize_coptic(m.lemma).replace("\u2cff", "")
        cur_cpos = coarse_coptic_pos(m.pos)
        if norm_s in _AMBIGUOUS_TINY_CLITICS and lem_s in _AMBIGUOUS_TINY_CLITICS:
            continue
        if lexical_model is not None:
            for key in dict.fromkeys(k for k in (norm_s, lem_s) if k):
                if key in _AMBIGUOUS_TINY_CLITICS or len(key) < 2:
                    continue
                for alt_cpos in ("N", "V", "VS", "A", "M", "E"):
                    if alt_cpos == cur_cpos and key == lem_s:
                        continue
                    cands = lexical_model._by_lemma_pos.get((key, alt_cpos), [])
                    if _high_conf_lex_has_lemma(cands, gold_lemma):
                        return (
                            f"pos_or_lemma_error: morph={m.norm}/{m.lemma}|{m.pos} "
                            f"recovers {gold_lemma} as {key}|{alt_cpos}"
                        )
        if ccl_lexicon is not None:
            for key in dict.fromkeys(k for k in (norm_s, lem_s) if len(k) >= 3):
                for entry in ccl_lexicon.resolve(
                    norm=key, lemma=key, pos=None, lang="Greek"
                ):
                    if _norm_lemma(entry.greek_lemma) == gold_lemma:
                        return (
                            f"pos_or_lemma_error: morph={m.norm}/{m.lemma}|{m.pos} "
                            f"recovers CCL loan {gold_lemma}"
                        )
        if native_gloss_hints:
            for key in dict.fromkeys(k for k in (norm_s, lem_s) if len(k) >= 3):
                for pos_tag in ("N", "V", "VS", "ADV", "NUM", "NPROP"):
                    if coarse_coptic_pos(pos_tag) == cur_cpos and key == lem_s:
                        continue
                    gl = native_gloss_hints.get(f"{key}|{pos_tag}")
                    if gl and _norm_lemma(gl) == gold_lemma:
                        return (
                            f"pos_or_lemma_error: morph={m.norm}/{m.lemma}|{m.pos} "
                            f"recovers gloss {gold_lemma} as {key}|{pos_tag}"
                        )

    # 2. Wrong segmentation: alternate lattice candidate recovers gold_lemma
    raw_groups = [g for g in c_unit.original_text.strip().split() if g]
    bare_stems = (
        doc_bare_stems
        if doc_bare_stems is not None
        else coptic_analyzer._collect_bare_doc_stems(raw_groups)
    )
    morphemes_by_group: dict[int, list[CopticMorpheme]] = defaultdict(list)
    for m in morphemes:
        morphemes_by_group[m.group_seq].append(m)

    gold_ita = koine_itacism_fold(gold_lemma)

    for g_idx, raw_grp in enumerate(raw_groups):
        grp_ms = morphemes_by_group.get(g_idx, [])
        grp_norms = {normalize_coptic(m.norm).replace("\u2cff", "") for m in grp_ms} | {
            normalize_coptic(m.lemma).replace("\u2cff", "") for m in grp_ms
        }
        _left, core, _right = _strip_edge_punct(raw_grp)
        norm_core = _expand_horner_staurograms(normalize_coptic(core))
        grp_known_in_lex = norm_core in coptic_analyzer._tables.group_lex
        grp_has_known_content = any(
            m.pos in _LEXICAL_CONTENT_AND_PRED_POS
            and normalize_coptic(m.lemma or m.norm) in coptic_analyzer._tables.stem_lex
            for m in grp_ms
        )

        # 2a. Top-8 alternate segmentations from CopticAnalyzer
        alt_cands = coptic_analyzer._candidates_for_group(
            raw_grp, doc_bare_stems=bare_stems
        )
        seen_grp_sigs = {
            sig for sig, _ in coptic_analyzer._tables.group_lex.get(norm_core, ())
        }
        for alt_sig, _sc in alt_cands:
            if (
                grp_known_in_lex
                and grp_has_known_content
                and alt_sig not in seen_grp_sigs
            ):
                continue
            for a_norm, a_lem, a_pos in alt_sig:
                if a_pos not in _LEXICAL_CONTENT_AND_PRED_POS:
                    continue
                if a_lem in _AMBIGUOUS_TINY_CLITICS:
                    continue
                if a_lem in grp_norms or any(
                    len(a_lem) >= 3 and a_lem in gn for gn in grp_norms
                ):
                    continue
                if lexical_model is not None:
                    a_cpos = coarse_coptic_pos(a_pos)
                    cands = lexical_model._by_lemma_pos.get((a_lem, a_cpos), [])
                    if _high_conf_lex_has_lemma(cands, gold_lemma):
                        return (
                            f"alt_segmentation_recovers: group={raw_grp} "
                            f"alt={a_norm}/{a_lem}|{a_pos}"
                        )
                if ccl_lexicon is not None and len(a_lem) >= 3:
                    for entry in ccl_lexicon.resolve(
                        norm=a_norm, lemma=a_lem, pos=a_pos, lang=None
                    ):
                        if _norm_lemma(entry.greek_lemma) == gold_lemma:
                            return (
                                f"alt_segmentation_recovers: group={raw_grp} "
                                f"alt={a_norm}/{a_lem}|{a_pos}"
                            )

        # 2b. Shredded known Coptic stem or Greek loanword inside OOV bound group
        if len(norm_core) >= 4 and not (grp_known_in_lex and grp_has_known_content):
            n_len = len(norm_core)
            for start in range(n_len - 2):
                for end in range(n_len, start + 2, -1):
                    sub = norm_core[start:end]
                    if len(sub) < 4 or sub in grp_norms:
                        continue
                    if any(sub in gn for gn in grp_norms):
                        continue
                    if lexical_model is not None and sub in lexical_model._by_lemma:
                        if _high_conf_lex_has_lemma(
                            lexical_model._by_lemma[sub], gold_lemma, min_prob=0.10
                        ):
                            return (
                                f"shredded_stem: group={raw_grp} sub={sub} "
                                f"-> {gold_lemma}"
                            )
                    if ccl_lexicon is not None and sub in ccl_lexicon._loanwords:
                        if any(
                            _norm_lemma(e.greek_lemma) == gold_lemma
                            for e in ccl_lexicon._loanwords[sub]
                        ):
                            return (
                                f"shredded_ccl_loan: group={raw_grp} sub={sub} "
                                f"-> {gold_lemma}"
                            )
                    if (
                        len(sub) >= 4
                        and len(gold_ita) >= 4
                        and _loanword_script_stem_matches(
                            _coptic_to_greek_itacism(sub), gold_ita
                        )
                    ):
                        # Only flag if group did NOT preserve a content loan stem
                        has_matching_content = any(
                            m.pos in {"N", "NPROP", "V", "VSTAT", "VIMP"}
                            and _loanword_script_stem_matches(
                                _coptic_to_greek_itacism(m.lemma or m.norm), gold_ita
                            )
                            for m in grp_ms
                        )
                        if not has_matching_content:
                            return (
                                f"shredded_greek_cognate: group={raw_grp} "
                                f"sub={sub} ~ {gold_lemma}"
                            )

    # 3. Unknown/corrupted raw group shattered into all closed-class proclitics
    for g_idx, raw_grp in enumerate(raw_groups):
        _left, core, _right = _strip_edge_punct(raw_grp)
        norm_core = _expand_horner_staurograms(normalize_coptic(core))
        if len(norm_core) < 6 or norm_core in coptic_analyzer._tables.group_lex:
            continue
        grp_ms = [m for m in morphemes_by_group.get(g_idx, []) if m.pos != "PUNCT"]
        if len(grp_ms) >= 3 and all(m.pos in _CLOSED_PROCLITIC_POS for m in grp_ms):
            return f"shattered_group_all_proclitics: group={raw_grp}"

    return None


def _content_lemma_counter(
    text: str,
    inflector: GreekInflector,
    *,
    loan_surface_to_meta: Mapping[str, tuple[str, str]] | None = None,
) -> Counter[str]:
    toks = analyze_greek_text_tokens(
        text, inflector, loan_surface_to_meta=loan_surface_to_meta
    )
    return Counter(_norm_lemma(t.lemma) for t in toks if t.morph.pos in CONTENT_POS)


def compute_error_attribution_nt(
    *,
    split_name: str,
    unit_traces: Sequence[UnitTrace],
    coptic_units: Mapping[str, CopticUnit],
    greek_units: Mapping[str, GreekUnit],
    selected_generated: Mapping[str, GeneratedUnit] | None,
    inflector: GreekInflector,
    coptic_analyzer: CopticAnalyzer | None,
    ccl_lexicon: CclLexicon | None,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None,
    paradigm_inflector: GreekInflector | None = None,
    legacy: bool = False,
    weights: RerankWeights | None = None,
) -> ErrorAttributionSummary:
    """Attribute 100% of missed gold content lemmas on NT into 5 exclusive buckets."""
    bucket_counts: dict[str, int] = {b: 0 for b in ERROR_BUCKETS}
    dropped_by_stage: Counter[str] = Counter()
    unit_stage_regressions: Counter[str] = Counter()
    examples_by_bucket: dict[str, list[MissedLemmaExample]] = {
        b: [] for b in ERROR_BUCKETS
    }
    bucket4_pairs: list[tuple[ScoredCandidate, ScoredCandidate, float]] = []

    total_gold = 0
    total_matched = 0
    total_missed = 0

    # Precompute book-level bare doc stems if CopticAnalyzer is provided
    doc_stems_by_book: dict[str, set[str]] = {}
    if coptic_analyzer is not None:
        by_bk: dict[str, list[str]] = defaultdict(list)
        for tr in unit_traces:
            cu = coptic_units[tr.unit_id]
            by_bk[cu.book].extend(g for g in cu.original_text.strip().split() if g)
        for bk, grps in by_bk.items():
            doc_stems_by_book[bk] = coptic_analyzer._collect_bare_doc_stems(grps)

    for tr in unit_traces:
        c_unit = coptic_units[tr.unit_id]
        g_unit = greek_units[tr.unit_id]
        seq_to_m = {m.seq: m for m in c_unit.morphemes}
        chunk_lmaps = [
            _build_loan_surface_to_meta(
                [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m],
                ccl_lexicon=ccl_lexicon,
                paradigm_inflector=paradigm_inflector,
                legacy=legacy,
            )
            for ch in tr.chunks
        ]

        gen = selected_generated.get(tr.unit_id) if selected_generated else None
        if gen is not None:
            sel_toks = gen.tokens
            sel_txt = gen.greek_text
        else:
            sel_toks = []
            for c_idx, ch in enumerate(tr.chunks):
                sel_toks.extend(
                    analyze_greek_text_tokens(
                        ch.selected_text,
                        inflector,
                        loan_surface_to_meta=chunk_lmaps[c_idx],
                        default_coptic_seqs=ch.coptic_seqs or [0],
                    )
                )
            sel_txt = " ".join(
                normalize_greek_target(ch.selected_text)
                for ch in tr.chunks
                if ch.selected_text.strip()
            )

        sel_rc = _nt_unit_raw_counts(sel_toks, sel_txt, g_unit)
        sel_f1 = float(sel_rc["cl_ord_f1"])

        # Track unit-level stage regressions (did an earlier stage winner beat final?)
        for st_key in ("pass1", "pass2", "pass2b", "pass3_pol"):
            has_earlier = any(
                st_key in ch.stage_winners
                and normalize_greek_target(ch.stage_winners[st_key])
                != normalize_greek_target(ch.selected_text)
                for ch in tr.chunks
            )
            if not has_earlier:
                continue
            st_toks: list[GeneratedToken] = []
            st_parts: list[str] = []
            for c_idx, ch in enumerate(tr.chunks):
                w_txt = normalize_greek_target(
                    ch.stage_winners.get(st_key, ch.selected_text)
                )
                st_parts.append(w_txt)
                st_toks.extend(
                    analyze_greek_text_tokens(
                        w_txt,
                        inflector,
                        loan_surface_to_meta=chunk_lmaps[c_idx],
                        default_coptic_seqs=ch.coptic_seqs or [0],
                    )
                )
            st_rc = _nt_unit_raw_counts(st_toks, " ".join(st_parts), g_unit)
            if float(st_rc["cl_ord_f1"]) > sel_f1 + 1e-6:
                unit_stage_regressions[st_key] += 1

        gold_content = [
            _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
        ]
        pred_content = [
            _norm_lemma(t.lemma) for t in sel_toks if t.morph.pos in CONTENT_POS
        ]
        gold_cnt = Counter(gold_content)
        pred_cnt = Counter(pred_content)
        matched_cnt = sum((gold_cnt & pred_cnt).values())
        missed_counter = gold_cnt - pred_cnt

        total_gold += len(gold_content)
        total_matched += matched_cnt
        if not missed_counter:
            continue

        # Precompute per-chunk earlier-stage-winner lemma counts & max pool lemma counts
        chunk_stage_winner_cnts: dict[str, list[Counter[str]]] = {
            st: [] for st in ("pass1", "pass2", "pass2b", "pass3_pol")
        }
        chunk_cand_counters: list[list[tuple[ScoredCandidate, Counter[str]]]] = []
        for c_idx, ch in enumerate(tr.chunks):
            lmap = chunk_lmaps[c_idx]
            sel_c_norm = normalize_greek_target(ch.selected_text)
            sel_c_cnt = _content_lemma_counter(
                sel_c_norm, inflector, loan_surface_to_meta=lmap
            )
            sel_stage_idx = (
                CHRONO_STAGES.index(ch.selected_stage)
                if ch.selected_stage in CHRONO_STAGES
                else len(CHRONO_STAGES) - 1
            )
            for st in ("pass1", "pass2", "pass2b", "pass3_pol"):
                st_idx = CHRONO_STAGES.index(st)
                if st_idx < sel_stage_idx and st in ch.stage_winners:
                    w_cnt = _content_lemma_counter(
                        ch.stage_winners[st], inflector, loan_surface_to_meta=lmap
                    )
                else:
                    w_cnt = sel_c_cnt
                chunk_stage_winner_cnts[st].append(w_cnt)

            dedup_all = _deduplicated_stage_candidates(ch, "all_stages")
            chunk_cand_counters.append(
                [
                    (
                        cand,
                        _content_lemma_counter(
                            cand.text, inflector, loan_surface_to_meta=lmap
                        ),
                    )
                    for cand in dedup_all
                ]
            )

        lex_support, per_seq_lex = _unit_lexical_support(
            c_unit.morphemes,
            ccl_lexicon=ccl_lexicon,
            lexical_model=lexical_model,
            native_gloss_hints=native_gloss_hints,
            legacy=legacy,
        )

        for g_lem, miss_n in sorted(missed_counter.items()):
            base_pred = pred_cnt.get(g_lem, 0)
            for occ_i in range(miss_n):
                total_missed += 1
                target_n = base_pred + occ_i + 1

                # Bucket 5: damaged_by_postprocessing
                post_stage: str | None = None
                for st in ("pass1", "pass2", "pass2b", "pass3_pol"):
                    st_tot = sum(c.get(g_lem, 0) for c in chunk_stage_winner_cnts[st])
                    if st_tot >= target_n:
                        post_stage = st
                        break
                if post_stage is not None:
                    bkt = "damaged_by_postprocessing"
                    bucket_counts[bkt] += 1
                    dropped_by_stage[post_stage] += 1
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=tr.unit_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=(
                                    f"present in {post_stage} winner "
                                    f"(dropped by later stage)"
                                ),
                            )
                        )
                    continue

                # Bucket 4: generated_but_misranked
                max_pool_n = sum(
                    max((cnt.get(g_lem, 0) for _c, cnt in c_list), default=0)
                    for c_list in chunk_cand_counters
                )
                if max_pool_n >= target_n:
                    bkt = "generated_but_misranked"
                    bucket_counts[bkt] += 1
                    # Find highest-scoring candidate improving g_lem count vs selected
                    hurt_detail = "generated in beam/repair pool, ranked below selected"
                    for c_idx, ch in enumerate(tr.chunks):
                        lmap = chunk_lmaps[c_idx]
                        sel_c_cnt = _content_lemma_counter(
                            ch.selected_text, inflector, loan_surface_to_meta=lmap
                        ).get(g_lem, 0)
                        better = [
                            c
                            for c, cnt in chunk_cand_counters[c_idx]
                            if cnt.get(g_lem, 0) > sel_c_cnt
                        ]
                        if better:
                            best_b = max(
                                better,
                                key=lambda x: (
                                    float(x.total_score)
                                    if x.total_score is not None
                                    else -1e9
                                ),
                            )
                            sel_rec = _pick_selected_candidate_record(ch)
                            if sel_rec is not None:
                                comp_b = _pick_comparable_candidate_record(
                                    ch,
                                    best_b.text,
                                    preferred_stage=sel_rec.stage,
                                    preferred_strict_polarity=sel_rec.features.get(
                                        "strict_polarity"
                                    ),
                                )
                                if comp_b is not None:
                                    bucket4_pairs.append((comp_b, sel_rec, 1.0))
                                    hurt_detail = (
                                        f"in {comp_b.stage} cand "
                                        f"(score={comp_b.total_score} vs "
                                        f"sel={sel_rec.total_score})"
                                    )
                            break
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=tr.unit_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=hurt_detail,
                            )
                        )
                    continue

                # Bucket 3: pruned_or_unproposed_in_search
                if lex_support.get(g_lem, 0) >= target_n:
                    bkt = "pruned_or_unproposed_in_search"
                    bucket_counts[bkt] += 1
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=tr.unit_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=(
                                    f"lexicon support={lex_support[g_lem]} "
                                    "but never generated in beam/repair"
                                ),
                            )
                        )
                    continue

                # Bucket 1: coptic_analysis_error
                cop_err = _detect_coptic_analysis_error(
                    g_lem,
                    c_unit=c_unit,
                    morphemes=c_unit.morphemes,
                    per_seq_lex=per_seq_lex,
                    coptic_analyzer=coptic_analyzer,
                    ccl_lexicon=ccl_lexicon,
                    lexical_model=lexical_model,
                    native_gloss_hints=native_gloss_hints,
                    doc_bare_stems=doc_stems_by_book.get(c_unit.book),
                )
                if cop_err is not None:
                    bkt = "coptic_analysis_error"
                    bucket_counts[bkt] += 1
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=tr.unit_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=cop_err,
                            )
                        )
                    continue

                # Bucket 2: missing_lexical_candidate
                bkt = "missing_lexical_candidate"
                bucket_counts[bkt] += 1
                if len(examples_by_bucket[bkt]) < 15:
                    examples_by_bucket[bkt].append(
                        MissedLemmaExample(
                            unit_id=tr.unit_id,
                            gold_lemma=g_lem,
                            bucket=bkt,
                            detail="absent from LexicalTranslationModel+CCL+glosses",
                        )
                    )

    bucket_pcts = {
        b: round(100.0 * bucket_counts[b] / total_missed, 2)
        if total_missed > 0
        else 0.0
        for b in ERROR_BUCKETS
    }
    b4_feats = compute_feature_deltas(
        bucket4_pairs,
        split_name=f"{split_name}_bucket4",
        total_evaluated=bucket_counts["generated_but_misranked"],
        weights=weights or RerankWeights(),
    )
    return ErrorAttributionSummary(
        split=split_name,
        total_gold_content_lemmas=total_gold,
        total_matched_content_lemmas=total_matched,
        total_missed_content_lemmas=total_missed,
        bucket_counts=bucket_counts,
        bucket_pcts=bucket_pcts,
        postprocessing_dropped_by_stage=dict(dropped_by_stage),
        unit_level_stage_regressions=dict(unit_stage_regressions),
        bucket4_feature_deltas=b4_feats.rows,
        examples_by_bucket=examples_by_bucket,
    )


def compute_error_attribution_poxy_convergent(
    *,
    clause_map: FragmentClauseMap,
    frag_corpus: FragmentCorpus,
    thomas_units: Mapping[str, CopticUnit],
    thomas_traces: Mapping[str, UnitTrace],
    selected_generated: Mapping[str, GeneratedUnit] | None,
    lemmatiser: _AttestedGreekLemmatiser,
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon | None,
    lexical_model: LexicalTranslationModel | None,
    native_gloss_hints: Mapping[str, str] | None,
    paradigm_inflector: GreekInflector | None = None,
    legacy: bool = False,
    weights: RerankWeights | None = None,
    chunk_cand_tokens: dict[tuple[str, int], dict[str, list[GeneratedToken]]]
    | None = None,
) -> ErrorAttributionSummary:
    """Attribute 100% of missed surviving-only gold lemmas on P.Oxy. convergent."""
    frag_by_id = {t.id: t for t in frag_corpus.transcriptions}
    if chunk_cand_tokens is None:
        chunk_cand_tokens = _build_poxy_chunk_cand_tokens(
            clause_map=clause_map,
            thomas_units=thomas_units,
            thomas_traces=thomas_traces,
            selected_generated=selected_generated,
            inflector=inflector,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
        )
    bucket_counts: dict[str, int] = {b: 0 for b in ERROR_BUCKETS}
    dropped_by_stage: Counter[str] = Counter()
    unit_stage_regressions: Counter[str] = Counter()
    examples_by_bucket: dict[str, list[MissedLemmaExample]] = {
        b: [] for b in ERROR_BUCKETS
    }
    bucket4_pairs: list[tuple[ScoredCandidate, ScoredCandidate, float]] = []

    total_gold = 0
    total_matched = 0
    total_missed = 0

    for span in clause_map.spans:
        if span.divergent_witness or span.unit_id not in thomas_traces:
            continue
        tr = thomas_traces[span.unit_id]
        c_unit = thomas_units[span.unit_id]
        tx = frag_by_id[span.transcription_id]
        surv_words: list[FragmentWord] = tx.words[
            span.frag_word_start : span.frag_word_end
        ]

        gold_surv_only: list[str] = []
        for w in surv_words:
            if (
                w.surviving_text.strip()
                and not w.is_truncated
                and not w.restored_text.strip()
            ):
                res = lemmatiser.resolve_word(w, surviving_only=True)
                if res is not None and res[1] in CONTENT_POS:
                    gold_surv_only.append(_norm_lemma(res[0]))

        seq_set = set(range(span.coptic_start, span.coptic_end))
        ov_chunk_idxs = [
            c_idx for c_idx, ch in enumerate(tr.chunks) if set(ch.coptic_seqs) & seq_set
        ]

        def _slice_chunk_tokens(
            c_idx: int,
            txt: str,
            *,
            _uid: str = span.unit_id,
            _tr: UnitTrace = tr,
            _seq_set: set[int] = seq_set,
        ) -> list[GeneratedToken]:
            c_norm = normalize_greek_target(txt)
            toks = chunk_cand_tokens.get((_uid, c_idx), {}).get(c_norm)
            if toks is None:
                toks = analyze_greek_text_tokens(
                    c_norm,
                    inflector,
                    default_coptic_seqs=_tr.chunks[c_idx].coptic_seqs or [0],
                )
            return [t for t in toks if set(t.coptic_seqs) & _seq_set]

        gen = selected_generated.get(span.unit_id) if selected_generated else None
        if gen is not None:
            span_toks = (
                [t for t in gen.tokens if set(t.coptic_seqs) & seq_set]
                if seq_set
                else []
            )
        else:
            span_toks = []
            for c_idx in ov_chunk_idxs:
                span_toks.extend(
                    _slice_chunk_tokens(c_idx, tr.chunks[c_idx].selected_text)
                )

        # Track span-level stage regressions
        sel_counts, _ = score_fragment_span_lacuna_aware(
            span=span,
            frag_words=tx.words,
            pred_tokens=span_toks,
            lemmatiser=lemmatiser,
        )
        sel_span_f1 = _score_span_prf(sel_counts)
        for st_key in ("pass1", "pass2", "pass2b", "pass3_pol"):
            has_earlier = any(
                st_key in tr.chunks[c_idx].stage_winners
                and normalize_greek_target(tr.chunks[c_idx].stage_winners[st_key])
                != normalize_greek_target(tr.chunks[c_idx].selected_text)
                for c_idx in ov_chunk_idxs
            )
            if not has_earlier:
                continue
            st_toks: list[GeneratedToken] = []
            for c_idx in ov_chunk_idxs:
                ch = tr.chunks[c_idx]
                w_txt = ch.stage_winners.get(st_key, ch.selected_text)
                st_toks.extend(_slice_chunk_tokens(c_idx, w_txt))
            st_cnts, _ = score_fragment_span_lacuna_aware(
                span=span,
                frag_words=tx.words,
                pred_tokens=st_toks,
                lemmatiser=lemmatiser,
            )
            st_f1 = _score_span_prf(st_cnts)
            if st_f1 > sel_span_f1 + 1e-6:
                unit_stage_regressions[st_key] += 1

        pred_content = [
            _norm_lemma(t.lemma) for t in span_toks if t.morph.pos in CONTENT_POS
        ]
        gold_cnt = Counter(gold_surv_only)
        pred_cnt = Counter(pred_content)
        total_gold += len(gold_surv_only)
        total_matched += sum((gold_cnt & pred_cnt).values())
        missed_counter = gold_cnt - pred_cnt
        if not missed_counter:
            continue

        span_ms = c_unit.morphemes[span.coptic_start : span.coptic_end]
        lex_support, _per_seq = _unit_lexical_support(
            span_ms,
            ccl_lexicon=ccl_lexicon,
            lexical_model=lexical_model,
            native_gloss_hints=native_gloss_hints,
            legacy=legacy,
        )

        # Earlier stage winners & pool counts sliced strictly to span seq_set
        chunk_stage_winner_cnts: dict[str, list[Counter[str]]] = {
            st: [] for st in ("pass1", "pass2", "pass2b", "pass3_pol")
        }
        chunk_cand_counters: list[list[tuple[ScoredCandidate, Counter[str]]]] = []
        chunk_sel_counters: list[Counter[str]] = []
        for c_idx in ov_chunk_idxs:
            ch = tr.chunks[c_idx]
            sel_sl_cnt = Counter(
                _norm_lemma(t.lemma)
                for t in _slice_chunk_tokens(c_idx, ch.selected_text)
                if t.morph.pos in CONTENT_POS
            )
            chunk_sel_counters.append(sel_sl_cnt)
            sel_st_idx = (
                CHRONO_STAGES.index(ch.selected_stage)
                if ch.selected_stage in CHRONO_STAGES
                else len(CHRONO_STAGES) - 1
            )
            for st in ("pass1", "pass2", "pass2b", "pass3_pol"):
                if CHRONO_STAGES.index(st) < sel_st_idx and st in ch.stage_winners:
                    w_cnt = Counter(
                        _norm_lemma(t.lemma)
                        for t in _slice_chunk_tokens(c_idx, ch.stage_winners[st])
                        if t.morph.pos in CONTENT_POS
                    )
                else:
                    w_cnt = sel_sl_cnt
                chunk_stage_winner_cnts[st].append(w_cnt)
            chunk_cand_counters.append(
                [
                    (
                        cand,
                        Counter(
                            _norm_lemma(t.lemma)
                            for t in _slice_chunk_tokens(c_idx, cand.text)
                            if t.morph.pos in CONTENT_POS
                        ),
                    )
                    for cand in _deduplicated_stage_candidates(ch, "all_stages")
                ]
            )

        for g_lem, miss_n in sorted(missed_counter.items()):
            base_pred = pred_cnt.get(g_lem, 0)
            for occ_i in range(miss_n):
                total_missed += 1
                target_n = base_pred + occ_i + 1

                # Bucket 5
                post_stage: str | None = None
                for st in ("pass1", "pass2", "pass2b", "pass3_pol"):
                    st_tot = sum(c.get(g_lem, 0) for c in chunk_stage_winner_cnts[st])
                    if st_tot >= target_n:
                        post_stage = st
                        break
                if post_stage is not None:
                    bkt = "damaged_by_postprocessing"
                    bucket_counts[bkt] += 1
                    dropped_by_stage[post_stage] += 1
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=span.unit_id,
                                span_id=span.span_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=f"present in {post_stage} winner",
                            )
                        )
                    continue

                # Bucket 4
                max_pool_n = sum(
                    max((cnt.get(g_lem, 0) for _c, cnt in c_list), default=0)
                    for c_list in chunk_cand_counters
                )
                if max_pool_n >= target_n:
                    bkt = "generated_but_misranked"
                    bucket_counts[bkt] += 1
                    detail = "generated in pool, ranked below selected"
                    for pos_i, c_idx in enumerate(ov_chunk_idxs):
                        ch = tr.chunks[c_idx]
                        sel_c_n = chunk_sel_counters[pos_i].get(g_lem, 0)
                        better = [
                            c
                            for c, cnt in chunk_cand_counters[pos_i]
                            if cnt.get(g_lem, 0) > sel_c_n
                        ]
                        if better:
                            best_b = max(
                                better,
                                key=lambda x: (
                                    float(x.total_score)
                                    if x.total_score is not None
                                    else -1e9
                                ),
                            )
                            sel_rec = _pick_selected_candidate_record(ch)
                            if sel_rec is not None:
                                comp_b = _pick_comparable_candidate_record(
                                    ch,
                                    best_b.text,
                                    preferred_stage=sel_rec.stage,
                                    preferred_strict_polarity=sel_rec.features.get(
                                        "strict_polarity"
                                    ),
                                )
                                if comp_b is not None:
                                    bucket4_pairs.append((comp_b, sel_rec, 1.0))
                                    detail = (
                                        f"in {comp_b.stage} cand "
                                        f"(score={comp_b.total_score} vs "
                                        f"sel={sel_rec.total_score})"
                                    )
                            break
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=span.unit_id,
                                span_id=span.span_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=detail,
                            )
                        )
                    continue

                # Bucket 3
                if lex_support.get(g_lem, 0) >= target_n:
                    bkt = "pruned_or_unproposed_in_search"
                    bucket_counts[bkt] += 1
                    if len(examples_by_bucket[bkt]) < 15:
                        examples_by_bucket[bkt].append(
                            MissedLemmaExample(
                                unit_id=span.unit_id,
                                span_id=span.span_id,
                                gold_lemma=g_lem,
                                bucket=bkt,
                                detail=f"lexicon support={lex_support[g_lem]}",
                            )
                        )
                    continue

                # Bucket 1 is 0 on human-annotated Dilley Thomas; fallback is Bucket 2
                bkt = "missing_lexical_candidate"
                bucket_counts[bkt] += 1
                if len(examples_by_bucket[bkt]) < 15:
                    examples_by_bucket[bkt].append(
                        MissedLemmaExample(
                            unit_id=span.unit_id,
                            span_id=span.span_id,
                            gold_lemma=g_lem,
                            bucket=bkt,
                            detail="absent from LexicalTranslationModel+CCL+glosses",
                        )
                    )

    bucket_pcts = {
        b: round(100.0 * bucket_counts[b] / total_missed, 2)
        if total_missed > 0
        else 0.0
        for b in ERROR_BUCKETS
    }
    b4_feats = compute_feature_deltas(
        bucket4_pairs,
        split_name="poxy_convergent_bucket4",
        total_evaluated=bucket_counts["generated_but_misranked"],
        weights=weights or RerankWeights(),
    )
    return ErrorAttributionSummary(
        split="poxy_convergent",
        total_gold_content_lemmas=total_gold,
        total_matched_content_lemmas=total_matched,
        total_missed_content_lemmas=total_missed,
        bucket_counts=bucket_counts,
        bucket_pcts=bucket_pcts,
        postprocessing_dropped_by_stage=dict(dropped_by_stage),
        unit_level_stage_regressions=dict(unit_stage_regressions),
        bucket4_feature_deltas=b4_feats.rows,
        examples_by_bucket=examples_by_bucket,
    )


def audit_thomas_proper_names(
    thomas_units: Sequence[CopticUnit],
    generated_by_id: Mapping[str, GeneratedUnit],
) -> ProperNameAudit:
    """Audit proper-name counts across all 115 Thomas sayings (PR #50 verification)."""
    target_counts: dict[str, int] = {name: 0 for name in _TARGET_PROPER_SURFACES}
    jesus_surfs: Counter[str] = Counter()
    simon_surfs: Counter[str] = Counter()
    salome_surfs: Counter[str] = Counter()
    coptic_counts: Counter[str] = Counter()
    peje_is_total = 0
    peje_is_nom = 0
    peje_is_oblique_units: list[str] = []
    simon_units: dict[str, str] = {}
    salome_units: dict[str, str] = {}

    for c_unit in thomas_units:
        gen = generated_by_id[c_unit.unit_id]
        has_simon_src = False
        has_salome_src = False
        unit_peje_is = 0
        for idx, m in enumerate(c_unit.morphemes):
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if lem in {"ⲓⲏⲥⲟⲩⲥ", "ⲓⲥ"}:
                coptic_counts["ⲓⲏⲥⲟⲩⲥ"] += 1
                if idx > 0:
                    prev_lem = normalize_coptic(
                        c_unit.morphemes[idx - 1].lemma
                        or c_unit.morphemes[idx - 1].norm
                    ).replace("\u2cff", "")
                    if prev_lem == "ⲡⲉϫⲉ":
                        unit_peje_is += 1
            elif lem == "ⲥⲓⲙⲱⲛ":
                coptic_counts["ⲥⲓⲙⲱⲛ"] += 1
                has_simon_src = True
            elif lem == "ⲥⲁⲗⲱⲙⲏ":
                coptic_counts["ⲥⲁⲗⲱⲙⲏ"] += 1
                has_salome_src = True

        peje_is_total += unit_peje_is

        unit_nom_jesus = 0
        unit_has_simon_out = False
        unit_has_salome_out = False
        for tok in gen.tokens:
            surf = unicodedata.normalize("NFC", tok.surface).strip("·.,;;:!?«»\"'()[]")
            if surf in target_counts:
                target_counts[surf] += 1
            bare_s = strip_greek_diacritics(surf)
            bare_l = strip_greek_diacritics(tok.lemma)
            if bare_l == "ιησουσ" or bare_s.startswith("ιησο"):
                jesus_surfs[surf] += 1
                if surf == "Ἰησοῦς":
                    unit_nom_jesus += 1
            if bare_l == "σιμων" or bare_s.startswith("σιμων"):
                simon_surfs[surf] += 1
                unit_has_simon_out = True
            if bare_l in {"σαλωμη", "σαλωμων", "σολομων"} or bare_s.startswith(
                ("σαλωμ", "σολομ")
            ):
                salome_surfs[surf] += 1
                unit_has_salome_out = True

        if unit_peje_is > 0:
            peje_is_nom += min(unit_peje_is, unit_nom_jesus)
            if unit_nom_jesus < unit_peje_is:
                peje_is_oblique_units.append(c_unit.unit_id)
        if has_simon_src or unit_has_simon_out:
            simon_units[c_unit.unit_id] = gen.greek_text
        if has_salome_src or unit_has_salome_out:
            salome_units[c_unit.unit_id] = gen.greek_text

    # PR #50 regression was nominative Ἰησοῦς dropping to 0 and Σίμων dropping to 0
    pr50_cleared = (
        target_counts["Ἰησοῦς"] >= 90
        and target_counts["Σίμων"] >= 1
        and target_counts["Σαλώμη"] >= 1
        and salome_surfs.get("Σαλωμών", 0) == 0
    )
    return ProperNameAudit(
        total_thomas_units=len(thomas_units),
        target_surface_counts=target_counts,
        jesus_all_surface_counts=dict(jesus_surfs.most_common()),
        simon_all_surface_counts=dict(simon_surfs.most_common()),
        salome_all_surface_counts=dict(salome_surfs.most_common()),
        coptic_source_counts=dict(coptic_counts),
        peje_is_total=peje_is_total,
        peje_is_nominative_jesus=peje_is_nom,
        peje_is_oblique_jesus_units=peje_is_oblique_units,
        simon_unit_texts=simon_units,
        salome_unit_texts=salome_units,
        pr50_regression_cleared=pr50_cleared,
    )


def format_oracle_markdown(report: OracleReport) -> str:
    """Render concise, data-rich Markdown report for Wave 1A findings."""
    lines: list[str] = [
        f"# Wave 1A: Candidate Oracle & Error Attribution Report (`{report.model_id}`)",
        "",
        f"- **Device**: `{report.device}`",
        f"- **Rerank weights**: `{json.dumps(report.rerank_weights, sort_keys=True)}`",
        "",
        "## 1. Selected vs. Stage-by-Stage Oracle",
        "",
    ]

    def _append_nt_table(title: str, stages: Sequence[NtStageOracleMetrics]) -> None:
        lines.extend(
            [
                f"### {title}",
                "",
                "| Stage | Avg Cands/Chunk | Ord Lemma F1 | Gap (Ord F1) | "
                "Ord Surf F1 | Gap (Surf) | chrF++ | Gap (chrF++) | "
                "Bag Lemma F1 | Gap (Bag) | Per-Metric Surf / chrF++ / Bag |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: |",
            ]
        )
        for m in stages:
            pm = (
                f"{m.per_metric_ordered_surface_f1:.4f} / "
                f"{m.per_metric_chrf_pp:.4f} / "
                f"{m.per_metric_content_lemma_f1:.4f}"
            )
            lines.append(
                f"| `{m.stage}` | {m.avg_candidates_per_chunk:.1f} | "
                f"**{m.ordered_content_lemma_f1:.4f}** | "
                f"{m.selection_gap_ordered_lemma_f1:+.4f} | "
                f"{m.ordered_inflected_surface_f1:.4f} | "
                f"{m.selection_gap_ordered_surface_f1:+.4f} | "
                f"{m.chrf_pp:.4f} | {m.selection_gap_chrf_pp:+.4f} | "
                f"{m.content_lemma_f1:.4f} | "
                f"{m.selection_gap_content_lemma_f1:+.4f} | {pm} |"
            )
        lines.append("")

    _append_nt_table("1a. NT Dev (51 verses)", report.nt_dev_stages)
    _append_nt_table("1b. NT Holdout (41 verses)", report.nt_holdout_stages)

    lines.extend(
        ["### 1c. P.Oxy. 1 / 654 / 655 Strata (Surviving-Only & Clear Ink)", ""]
    )
    stratum_labels = [
        ("convergent", "P.Oxy. Convergent"),
        ("convergent_non_synoptic", "P.Oxy. Convergent — Non-Synoptic"),
        ("convergent_synoptic", "P.Oxy. Convergent — Synoptic"),
        ("divergent", "P.Oxy. Divergent"),
        ("overall", "P.Oxy. Overall"),
    ]
    for st_key, st_title in stratum_labels:
        rows = report.poxy_stages.get(st_key, [])
        if not rows:
            continue
        lines.extend(
            [
                (
                    f"#### {st_title} "
                    f"({rows[0].span_count} spans / {rows[0].unit_count} units)"
                ),
                "",
                "| Stage | Avg Cands/Span | Surv.-Only Ord Lemma F1 | Gap (Ord F1) | "
                "Clear Ink Char F1 | Gap (Clear) | Direct Clear Char Oracle | Gap |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in rows:
            lines.append(
                f"| `{m.stage}` | {m.avg_candidates_per_overlapping_chunk:.1f} | "
                f"**{m.surviving_only_ordered_content_lemma_f1:.4f}** | "
                f"{m.selection_gap_ordered_lemma_f1:+.4f} | "
                f"{m.clear_surviving_char_f1_itacism:.4f} | "
                f"{m.selection_gap_clear_char_f1:+.4f} | "
                f"{m.per_metric_clear_char_f1_itacism:.4f} | "
                f"{m.selection_gap_per_metric_clear_char_f1:+.4f} |"
            )
        lines.append("")

    # 2. 5-Bucket Error Attribution
    lines.extend(
        [
            "## 2. 5-Bucket Automated Error Attribution "
            "(100% of Missed Gold Content Lemmas)",
            "",
        ]
    )
    lines.extend(
        [
            "| Split | Gold | Matched | Missed | 1. Coptic Analysis | "
            "2. Missing Lexical | 3. Pruned/Unproposed | 4. Misranked | "
            "5. Damaged Postproc | Sum |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sp_key in ("nt_dev", "nt_holdout", "nt_combined", "poxy_convergent"):
        ea = report.error_attribution.get(sp_key)
        if ea is None:
            continue
        bc = ea.bucket_counts
        bp = ea.bucket_pcts
        tot_p = sum(bp.values())

        cells = [f"{bc[b_name]} ({bp[b_name]:.1f}%)" for b_name in ERROR_BUCKETS]
        lines.append(
            f"| `{sp_key}` | {ea.total_gold_content_lemmas} | "
            f"{ea.total_matched_content_lemmas} | {ea.total_missed_content_lemmas} | "
            + " | ".join(cells)
            + f" | {tot_p:.1f}% |"
        )
    lines.append("")

    for sp_key in ("nt_combined", "poxy_convergent"):
        ea = report.error_attribution.get(sp_key)
        if ea is None:
            continue
        if ea.postprocessing_dropped_by_stage or ea.unit_level_stage_regressions:
            lines.append(
                f"- **`{sp_key}` postprocessing breakdown**: "
                "lemmas dropped by earlier stage = "
                f"`{ea.postprocessing_dropped_by_stage}`, "
                f"unit-level stage regressions = `{ea.unit_level_stage_regressions}`."
            )
    lines.append("")

    # 3. Feature-Level Oracle - Selected Delta Tables
    lines.extend(
        [
            "## 3. Feature-Level Oracle − Selected Delta Table "
            "(`oracle_f1 > selected_f1 + 0.02`)",
            "",
        ]
    )
    for sp_key in ("nt_combined", "nt_dev", "nt_holdout", "poxy_convergent"):
        fd = report.feature_deltas.get(sp_key)
        if fd is None:
            continue
        lines.extend(
            [
                f"### 3.{sp_key} (`{fd.gap_pair_count}` gap pairs / "
                f"`{fd.total_evaluated}` evaluated; mean F1 gain "
                f"`{fd.mean_f1_gain_on_gap_pairs:+.4f}`, mean score delta "
                f"`{fd.mean_total_score_delta:+.4f}`)",
                "",
                "| Feature | Signed Weight | Mean Oracle | Mean Selected | "
                "Delta (O−S) | Weighted Score Delta | % O>S | % O<S |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in fd.rows:
            if r.pct_nonzero == 0.0 and abs(r.rerank_signed_weight) < 1e-9:
                continue
            lines.append(
                f"| `{r.feature}` | {r.rerank_signed_weight:+.2f} | "
                f"{r.mean_oracle:.4f} | {r.mean_selected:.4f} | "
                f"{r.mean_delta:+.4f} | **{r.weighted_score_delta:+.4f}** | "
                f"{r.pct_oracle_higher:.1f}% | {r.pct_oracle_lower:.1f}% |"
            )
        lines.append("")

    # 4. Proper Name Audit
    pn = report.thomas_proper_names
    lines.extend(
        [
            "## 4. Post-Wave-0 Proper-Name Audit Across All 115 Thomas Sayings",
            "",
            f"- **PR #50 regression cleared**: `{pn.pr50_regression_cleared}`",
            f"- **Dilley Coptic source counts**: `{pn.coptic_source_counts}`",
            f"- **`ⲡⲉϫⲉ ⲓⲥ` nominative `Ἰησοῦς` rate**: "
            f"`{pn.peje_is_nominative_jesus} / {pn.peje_is_total}` "
            f"(non-nominative units: `{pn.peje_is_oblique_jesus_units}`)",
            "",
            "| Surface Form | Count Across 115 Sayings |",
            "| --- | ---: |",
        ]
    )
    for surf in _TARGET_PROPER_SURFACES:
        lines.append(f"| `{surf}` | {pn.target_surface_counts.get(surf, 0)} |")
    lines.extend(
        [
            "",
            f"- All `Ἰησοῦς` forms: `{pn.jesus_all_surface_counts}`",
            f"- All `Σίμων` forms: `{pn.simon_all_surface_counts}`",
            f"- All `Σαλώμη` forms: `{pn.salome_all_surface_counts}`",
            "",
        ]
    )

    # 5. Representative Error Attribution Examples
    nt_comb_ea = report.error_attribution.get("nt_combined")
    if nt_comb_ea is not None:
        lines.extend(["## 5. Sample NT Missed-Lemma Diagnostics by Bucket", ""])
        for bkt in ERROR_BUCKETS:
            exs = nt_comb_ea.examples_by_bucket.get(bkt, [])[:6]
            if not exs:
                continue
            lines.append(f"### `{bkt}` ({nt_comb_ea.bucket_counts[bkt]} lemmas)")
            for ex in exs:
                lines.append(f"- `{ex.unit_id}` — `{ex.gold_lemma}`: {ex.detail}")
            lines.append("")

    return "\n".join(lines)


def _decode_units_with_traces(
    decoder: NeuralKoineDecoder,
    coptic_units: Sequence[CopticUnit],
    *,
    model_id: str,
    label: str,
) -> tuple[list[UnitTrace], dict[str, GeneratedUnit]]:
    traces: list[UnitTrace] = []
    generated: dict[str, GeneratedUnit] = {}
    t0 = time.perf_counter()
    total = len(coptic_units)
    for idx, c_unit in enumerate(coptic_units, start=1):
        chunk_traces: list[ChunkTrace] = []
        gen = decoder.decode_unit(c_unit, trace_out=chunk_traces)
        generated[c_unit.unit_id] = gen
        traces.append(
            UnitTrace(
                unit_id=c_unit.unit_id,
                model_id=model_id,
                coptic_text=c_unit.normalized_text,
                selected_text=gen.greek_text,
                chunks=chunk_traces,
            )
        )
        if idx % 15 == 0 or idx == total:
            dt = time.perf_counter() - t0
            print(
                f"[{label}] decoded {idx}/{total} units ({dt:.1f}s)",
                flush=True,
            )
    return traces, generated


def _reconstruct_generated_from_traces(
    traces: Sequence[UnitTrace],
    coptic_units: Mapping[str, CopticUnit],
    decoder: NeuralKoineDecoder,
) -> dict[str, GeneratedUnit]:
    """Reconstruct ``GeneratedUnit``s with cross-attention seqs from saved traces."""
    out: dict[str, GeneratedUnit] = {}
    legacy = decoder._inference_generation != "v5"
    for tr in traces:
        c_unit = coptic_units[tr.unit_id]
        seq_to_m = {m.seq: m for m in c_unit.morphemes}
        all_toks: list[GeneratedToken] = []
        for ch in tr.chunks:
            ch_ms = [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m]
            lmap = _build_loan_surface_to_meta(
                ch_ms,
                ccl_lexicon=decoder.ccl_lexicon,
                paradigm_inflector=decoder.paradigm_inflector,
                legacy=legacy,
            )
            sel_rec = _pick_selected_candidate_record(ch) or ScoredCandidate(
                text=ch.selected_text, stage=ch.selected_stage
            )
            aligned = _align_chunk_candidates_with_decoder(
                decoder, ch_ms, [sel_rec], loan_surface_to_meta=lmap
            )
            ch_toks = aligned.get(normalize_greek_target(ch.selected_text), [])
            for tok in ch_toks:
                all_toks.append(tok.model_copy(update={"seq": len(all_toks)}))
        out[tr.unit_id] = GeneratedUnit(
            unit_id=tr.unit_id,
            coptic_source_id=c_unit.source_id,
            coptic_text=c_unit.normalized_text,
            greek_text=" ".join(t.surface for t in all_toks),
            tokens=all_toks,
        )
    return out


def run_oracle_analysis(
    *,
    repo_root: Path,
    model_dir: Path,
    out_dir: Path,
    device: str = "mps",
    reuse_traces: bool = False,
) -> OracleReport:
    """Run full traced decoding and oracle/attribution analysis."""
    resolved_dev = resolve_decoder_device(device)
    print(
        f"Loading NeuralKoineDecoder from {model_dir} "
        f"(requested={device}, active={resolved_dev})...",
        flush=True,
    )
    v1_dir = repo_root / "data" / "mappings" / "model-v1"
    analyzer_dir = model_dir if (model_dir / "coptic-meta.json").is_file() else v1_dir
    coptic_analyzer = CopticAnalyzer.load_shards(analyzer_dir)
    decoder = NeuralKoineDecoder.from_model_dir(
        model_dir, v1_model_dir=v1_dir, device=resolved_dev, enable_s4=False
    )
    model_id = model_dir.name
    legacy = decoder._inference_generation != "v5"

    # Load NT dev (51) and holdout (41) separately to match benchmark.py
    downloads = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    raw_pairs = pair_horner_morphgnt(
        sword_root=downloads / "sword",
        morphgnt_dir=downloads / "morphgnt-sblgnt",
    )
    dev_raw = [(c_u, g_u) for c_u, g_u in raw_pairs if g_u.unit_id in dev_ids]
    holdout_raw = [(c_u, g_u) for c_u, g_u in raw_pairs if g_u.unit_id in holdout_ids]

    dev_c_units = coptic_analyzer.analyze_units([c for c, _ in dev_raw])
    dev_c_by_id = {u.unit_id: u for u in dev_c_units}
    dev_g_by_id = {g.unit_id: g for _, g in dev_raw}
    dev_c_ordered = [dev_c_by_id[g.unit_id] for _, g in dev_raw]

    holdout_c_units = coptic_analyzer.analyze_units([c for c, _ in holdout_raw])
    holdout_c_by_id = {u.unit_id: u for u in holdout_c_units}
    holdout_g_by_id = {g.unit_id: g for _, g in holdout_raw}
    holdout_c_ordered = [holdout_c_by_id[g.unit_id] for _, g in holdout_raw]

    # Load Gospel of Thomas (all 115 units) + P.Oxy. fragments & clause map
    thomas = load_thomas_corpus(resolve_thomas_path(repo_root))
    thomas_by_id = {u.unit_id: u for u in thomas.units}
    clause_map = FragmentClauseMap.model_validate(
        json.loads((repo_root / FRAGMENT_CLAUSE_MAP_REL).read_text(encoding="utf-8"))
    )
    frag_corpus = load_fragment_corpus(resolve_fragments_corpus_path(repo_root))
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads / "lxx-swete",
    )

    # Decode with traces (or reload saved JSONL traces when --reuse-traces is set)
    dev_trace_p = out_dir / "traces_nt_dev.jsonl"
    holdout_trace_p = out_dir / "traces_nt_holdout.jsonl"
    thomas_trace_p = out_dir / "traces_thomas.jsonl"
    if (
        reuse_traces
        and dev_trace_p.is_file()
        and holdout_trace_p.is_file()
        and thomas_trace_p.is_file()
    ):
        print(f"Reusing saved JSONL traces from {out_dir}...", flush=True)
        dev_traces = load_unit_traces_jsonl(dev_trace_p)
        holdout_traces = load_unit_traces_jsonl(holdout_trace_p)
        thomas_traces_list = load_unit_traces_jsonl(thomas_trace_p)
        dev_gen = _reconstruct_generated_from_traces(dev_traces, dev_c_by_id, decoder)
        holdout_gen = _reconstruct_generated_from_traces(
            holdout_traces, holdout_c_by_id, decoder
        )
        thomas_gen = _reconstruct_generated_from_traces(
            thomas_traces_list, thomas_by_id, decoder
        )
    else:
        dev_traces, dev_gen = _decode_units_with_traces(
            decoder, dev_c_ordered, model_id=model_id, label="NT-dev"
        )
        save_unit_traces_jsonl(dev_traces, dev_trace_p)

        holdout_traces, holdout_gen = _decode_units_with_traces(
            decoder, holdout_c_ordered, model_id=model_id, label="NT-holdout"
        )
        save_unit_traces_jsonl(holdout_traces, holdout_trace_p)

        thomas_traces_list, thomas_gen = _decode_units_with_traces(
            decoder, thomas.units, model_id=model_id, label="Thomas-115"
        )
        save_unit_traces_jsonl(thomas_traces_list, thomas_trace_p)
    thomas_traces_by_id = {tr.unit_id: tr for tr in thomas_traces_list}

    # Evaluate NT dev, NT holdout, and combined NT feature deltas
    nt_dev_stages, nt_dev_feats, _ = evaluate_nt_oracle(
        unit_traces=dev_traces,
        coptic_units=dev_c_by_id,
        greek_units=dev_g_by_id,
        selected_generated=dev_gen,
        inflector=decoder.inflector,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
        split_name="nt_dev",
    )
    nt_holdout_stages, nt_holdout_feats, _ = evaluate_nt_oracle(
        unit_traces=holdout_traces,
        coptic_units=holdout_c_by_id,
        greek_units=holdout_g_by_id,
        selected_generated=holdout_gen,
        inflector=decoder.inflector,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
        split_name="nt_holdout",
    )
    comb_traces = [*dev_traces, *holdout_traces]
    comb_c_by_id = {**dev_c_by_id, **holdout_c_by_id}
    comb_g_by_id = {**dev_g_by_id, **holdout_g_by_id}
    comb_gen = {**dev_gen, **holdout_gen}
    _, nt_comb_feats, _ = evaluate_nt_oracle(
        unit_traces=comb_traces,
        coptic_units=comb_c_by_id,
        greek_units=comb_g_by_id,
        selected_generated=comb_gen,
        inflector=decoder.inflector,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
        split_name="nt_combined",
    )

    # Precompute cross-attention aligned P.Oxy. candidate tokens once
    poxy_chunk_cand_tokens = _build_poxy_chunk_cand_tokens(
        clause_map=clause_map,
        thomas_units=thomas_by_id,
        thomas_traces=thomas_traces_by_id,
        selected_generated=thomas_gen,
        inflector=decoder.inflector,
        decoder=decoder,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
    )

    # Evaluate P.Oxy. oracle across strata
    poxy_stages, poxy_feats = evaluate_poxy_oracle(
        clause_map=clause_map,
        frag_corpus=frag_corpus,
        thomas_units=thomas_by_id,
        thomas_traces=thomas_traces_by_id,
        selected_generated=thomas_gen,
        lemmatiser=lemmatiser,
        inflector=decoder.inflector,
        decoder=decoder,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
        weights=decoder.weights,
        chunk_cand_tokens=poxy_chunk_cand_tokens,
    )

    # 5-bucket error attribution
    ea_dev = compute_error_attribution_nt(
        split_name="nt_dev",
        unit_traces=dev_traces,
        coptic_units=dev_c_by_id,
        greek_units=dev_g_by_id,
        selected_generated=dev_gen,
        inflector=decoder.inflector,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=decoder.ccl_lexicon,
        lexical_model=decoder.lexical_model,
        native_gloss_hints=decoder.native_gloss_hints,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
    )
    ea_holdout = compute_error_attribution_nt(
        split_name="nt_holdout",
        unit_traces=holdout_traces,
        coptic_units=holdout_c_by_id,
        greek_units=holdout_g_by_id,
        selected_generated=holdout_gen,
        inflector=decoder.inflector,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=decoder.ccl_lexicon,
        lexical_model=decoder.lexical_model,
        native_gloss_hints=decoder.native_gloss_hints,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
    )
    ea_comb = compute_error_attribution_nt(
        split_name="nt_combined",
        unit_traces=comb_traces,
        coptic_units=comb_c_by_id,
        greek_units=comb_g_by_id,
        selected_generated=comb_gen,
        inflector=decoder.inflector,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=decoder.ccl_lexicon,
        lexical_model=decoder.lexical_model,
        native_gloss_hints=decoder.native_gloss_hints,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
    )
    ea_poxy = compute_error_attribution_poxy_convergent(
        clause_map=clause_map,
        frag_corpus=frag_corpus,
        thomas_units=thomas_by_id,
        thomas_traces=thomas_traces_by_id,
        selected_generated=thomas_gen,
        lemmatiser=lemmatiser,
        inflector=decoder.inflector,
        ccl_lexicon=decoder.ccl_lexicon,
        lexical_model=decoder.lexical_model,
        native_gloss_hints=decoder.native_gloss_hints,
        paradigm_inflector=decoder.paradigm_inflector,
        legacy=legacy,
        weights=decoder.weights,
        chunk_cand_tokens=poxy_chunk_cand_tokens,
    )

    # Proper name audit across all 115 Thomas sayings
    proper_names = audit_thomas_proper_names(thomas.units, thomas_gen)

    report = OracleReport(
        model_id=model_id,
        device=resolved_dev,
        rerank_weights=decoder.weights.model_dump(mode="json"),
        nt_dev_stages=nt_dev_stages,
        nt_holdout_stages=nt_holdout_stages,
        poxy_stages=poxy_stages,
        error_attribution={
            "nt_dev": ea_dev,
            "nt_holdout": ea_holdout,
            "nt_combined": ea_comb,
            "poxy_convergent": ea_poxy,
        },
        feature_deltas={
            "nt_dev": nt_dev_feats,
            "nt_holdout": nt_holdout_feats,
            "nt_combined": nt_comb_feats,
            "poxy_convergent": poxy_feats,
        },
        thomas_proper_names=proper_names,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "oracle_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "oracle_report.md").write_text(
        format_oracle_markdown(report),
        encoding="utf-8",
    )
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Wave 1A candidate oracle & error attribution on model-v5."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data/mappings/model-v5"),
        help="Frozen model directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ORACLE_OUT_DIR_REL,
        help="Output directory for JSONL traces and reports.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        help="Torch device ('mps', 'auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--reuse-traces",
        action="store_true",
        help="Reuse existing JSONL traces under --out-dir instead of re-decoding.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    repo_root = args.repo_root.resolve()
    model_dir = (
        args.model_dir
        if args.model_dir.is_absolute()
        else (repo_root / args.model_dir).resolve()
    )
    out_dir = (
        args.out_dir
        if args.out_dir.is_absolute()
        else (repo_root / args.out_dir).resolve()
    )
    report = run_oracle_analysis(
        repo_root=repo_root,
        model_dir=model_dir,
        out_dir=out_dir,
        device=args.device,
        reuse_traces=args.reuse_traces,
    )
    print(f"Wrote oracle artifacts to {out_dir}", flush=True)
    dev_sel = report.nt_dev_stages[0]
    dev_all = report.nt_dev_stages[-1]
    ho_sel = report.nt_holdout_stages[0]
    ho_all = report.nt_holdout_stages[-1]
    print(
        f"NT dev ord_lemma_f1: selected={dev_sel.ordered_content_lemma_f1:.4f}, "
        f"oracle={dev_all.ordered_content_lemma_f1:.4f} "
        f"(gap={dev_all.selection_gap_ordered_lemma_f1:+.4f})",
        flush=True,
    )
    print(
        f"NT holdout ord_lemma_f1: selected={ho_sel.ordered_content_lemma_f1:.4f}, "
        f"oracle={ho_all.ordered_content_lemma_f1:.4f} "
        f"(gap={ho_all.selection_gap_ordered_lemma_f1:+.4f})",
        flush=True,
    )
    print(
        f"Thomas proper names: {report.thomas_proper_names.target_surface_counts} "
        f"(PR50 cleared={report.thomas_proper_names.pr50_regression_cleared})",
        flush=True,
    )


if __name__ == "__main__":
    main()
