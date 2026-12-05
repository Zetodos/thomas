# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""Wave 2D: Reranker Ablation & CV-Regularized Discriminative Calibration.

Performs feature engineering, leave-one-feature-out (LOFO) and single-feature
ablation, and 5-fold contiguous-block cross-validation on NT Dev (51 verses)
ONLY, followed by out-of-sample evaluation across:
  - NT Dev (51 verses, honest 5-fold out-of-fold CV),
  - NT Holdout (41 verses, v5-only pool AND 3-way v5+kNN-MT+PBSMT pool),
  - P.Oxy. 1 / 654 / 655 (20 units / 29 spans: Convergent, Non-Synoptic,
    Synoptic, Divergent, Overall — v5-only AND 3-way pool),
  - Fresh Blind Corpus (115 verses, Tier 1 n=46 parallel-row-excluded
    diagnostic & Overall n=115 over
    ``data/experiments/knn_mt/candidates_blind.jsonl``),
  - Post-Wave-0 proper-name audit across all 115 Thomas sayings & the 6
    documented model-v5 residual failures (thomas.49, 54, 75, 77, 96, 111).

Non-invasive by design: NEVER modifies ``decoder_v2.py`` or
``data/mappings/model-v5/rerank-weights.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from zetodos_thomas.eval.benchmark import (
    _CONTENT_COPTIC_POS,
    CONTENT_POS,
    FRAGMENT_CLAUSE_MAP_REL,
    NtHoldoutMetrics,
    _aggregate_frag_stratum,
    _AttestedGreekLemmatiser,
    _extract_ngrams,
    _lcs_len,
    _morph_matches,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    normalize_polytonic_surface,
    score_fragment_span_lacuna_aware,
)
from zetodos_thomas.eval.challenge_suite import (
    TIER_STRICT_BITEXT,
    BlindCorpusDataset,
    BlindCorpusItem,
    BlindEvalMetrics,
    _score_blind_subset,
)
from zetodos_thomas.eval.oracle import (
    ProperNameAudit,
    _align_chunk_candidates_with_decoder,
    _build_loan_surface_to_meta,
    analyze_greek_text_tokens,
    audit_thomas_proper_names,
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
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.constrained_beam import (
    bind_legacy_inference,
    extract_coptic_negation_events,
    negation_count_penalty,
    reset_legacy_inference,
)
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.decoder_v2 import (
    NeuralKoineDecoder,
    RerankWeights,
    load_analyzer_inflector,
)
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap, FragmentClauseSpan
from zetodos_thomas.schemas.fragment import FragmentCorpus, FragmentWord
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit

MODEL_V5_REL = Path("data/mappings/model-v5")
ORACLE_DIR_REL = Path("data/experiments/oracle")
KNN_DIR_REL = Path("data/experiments/knn_mt")
PBSMT_DIR_REL = Path("data/experiments/pbsmt")
BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")
RERANK_OUT_DIR_REL = Path("data/experiments/rerank")

# Objective: 0.45 * ord_lem_f1 + 0.30 * ord_surf_f1 + 0.25 * chrf
OBJ_W_LEM: float = 0.45
OBJ_W_SURF: float = 0.30
OBJ_W_CHRF: float = 0.25

LEN_ALPHA_GRID: tuple[float, ...] = (0.6, 0.75, 0.85, 0.95, 1.0)
LM_SWEEP_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
PAIRWISE_C_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.3, 1.0, 3.0)
LINEAR_REG_GRID: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)

# Determinerless indefinite pronoun-nouns that genuinely serve as ANEGOPT subjects
# in Sahidic Coptic (e.g. `ⲛⲛⲉ ⲗⲁⲁⲩ ϩⲉ` = "let no one fall").
DETERMINERLESS_ANEGOPT_SUBJECT_LEMMAS: frozenset[str] = frozenset(
    {"ⲗⲁⲁⲩ", "ⲟⲩⲟⲛ", "ⲛⲓⲙ"}
)

DOCUMENTED_RESIDUAL_THOMAS_UNITS: tuple[str, ...] = (
    "thomas.49",
    "thomas.54",
    "thomas.75",
    "thomas.77",
    "thomas.96",
    "thomas.111",
)

# Feature sets & domain sign constraints (+1 bonus/logprob, -1 penalty)
MODEL1_FEATURES: tuple[str, ...] = (
    "fwd_n",
    "lm_n",
    "rev_n",
    "loan_bonus",
    "fixed_pen_rate",
)

MODEL2_FEATURES: tuple[str, ...] = (
    "fwd_n",
    "lm_n",
    "rev_n",
    "loan_bonus",
    "bip_bonus",
    "attn_cov",
    "over_len_pen",
    "under_len_pen",
    "agree_rate",
    "neg_fixed_rate",
    "phrase_rep_rate",
    "other_pen_rate",
)

MODEL3_FEATURES: tuple[str, ...] = (
    "fwd_n",
    "lm_n",
    "rev_n",
    "loan_bonus",
    "bip_bonus",
    "attn_cov",
    "over_len_pen",
    "under_len_pen",
    "bpe_per_coptic",
    "agree_rate",
    "neg_fixed_rate",
    "phrase_rep_rate",
    "other_pen_rate",
)

FEATURE_SIGNS: dict[str, int] = {
    "fwd_n": 1,
    "lm_n": 1,
    "rev_n": 1,
    "loan_bonus": 1,
    "bip_bonus": 1,
    "attn_cov": 1,
    "fixed_pen_rate": -1,
    "over_len_pen": -1,
    "under_len_pen": -1,
    "agree_rate": -1,
    "neg_fixed_rate": -1,
    "phrase_rep_rate": -1,
    "other_pen_rate": -1,
    "bpe_per_coptic": 0,
    "abs_len_dev": -1,
}

# Reasonable search bounds for coordinate search (magnitude >= 0; sign applied via
# FEATURE_SIGNS). `fwd_n` is anchored at 1.0 for scale invariance.
FEATURE_MAG_BOUNDS: dict[str, tuple[float, float]] = {
    "fwd_n": (1.0, 1.0),
    "lm_n": (0.0, 2.0),
    "rev_n": (0.0, 1.5),
    "loan_bonus": (0.0, 2.5),
    "bip_bonus": (0.0, 2.5),
    "attn_cov": (0.0, 1.0),
    "fixed_pen_rate": (0.0, 25.0),
    "over_len_pen": (0.0, 3.0),
    "under_len_pen": (0.0, 3.0),
    "agree_rate": (0.0, 25.0),
    "neg_fixed_rate": (0.0, 25.0),
    "phrase_rep_rate": (0.0, 25.0),
    "other_pen_rate": (0.0, 25.0),
}

LOFO_FEATURES: tuple[str, ...] = (
    "w_rev",
    "w_lm",
    "w_loan",
    "w_bip",
    "w_attn",
    "w_under",
    "w_agree",
    "neg_pen",
    "bare_copy_pen",
    "bare_copy_other",
)


# ---------------------------------------------------------------------------
# Pydantic Data & Model Schemas
# ---------------------------------------------------------------------------


class PassageFold(BaseModel):
    """One validation fold in book/passage-grouped cross-validation."""

    fold_idx: int
    book_chapter: str
    verse_range: str
    train_unit_ids: list[str]
    val_unit_ids: list[str]


class PooledCandidate(BaseModel):
    """One deduplicated candidate hypothesis with raw + derived features."""

    text: str
    source_generators: list[str] = Field(default_factory=list)
    stage: str = ""
    raw_total_score: float = 0.0
    raw_features: dict[str, float] = Field(default_factory=dict)
    derived_features: dict[str, float] = Field(default_factory=dict)


class ChunkCandidatePool(BaseModel):
    """Deduplicated candidate pool for one Coptic chunk."""

    unit_id: str
    chunk_idx: int = 0
    coptic_seqs: list[int] = Field(default_factory=list)
    coptic_text: str = ""
    selected_text: str = ""
    selected_stage: str = ""
    coptic_neg_count_raw: int = 0
    coptic_neg_count_fixed: int = 0
    had_false_anegopt: bool = False
    candidates: list[PooledCandidate] = Field(default_factory=list)


class LinearRerankerModel(BaseModel):
    """Interpretable L2-regularized linear reranker fitted via 5-fold grouped CV."""

    name: str
    pool_fit_source: str
    len_alpha: float = 0.95
    reg_lambda: float = 0.0
    feature_names: list[str]
    weights: dict[str, float]
    cv_objective: float
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    train_objective: float = 0.0
    fold_weights: list[dict[str, float]] = Field(default_factory=list)
    grid_cv_scores: list[dict[str, Any]] = Field(default_factory=list)


class PairwiseRankerModel(BaseModel):
    """Convex L2-regularized Bradley-Terry / pairwise logistic ranker."""

    name: str
    pool_fit_source: str
    len_alpha: float = 0.95
    reg_c: float = 0.1
    feature_names: list[str]
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    std_weights: dict[str, float]
    raw_weights: dict[str, float]
    cv_objective: float
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    fold_raw_weights: list[dict[str, float]] = Field(default_factory=list)
    converged: bool = True
    grad_inf_norm: float = 0.0
    iterations: int = 0
    pair_count: int = 0
    grid_cv_scores: list[dict[str, Any]] = Field(default_factory=list)


class CalibratedWeightsBundle(BaseModel):
    """Serializable bundle of calibrated Model 1 and Model 2 rerankers."""

    version: str = "wave2d-v1"
    objective_formula: str = "0.45*ord_lem_f1 + 0.30*ord_surf_f1 + 0.25*chrf_pp"
    cv_folds: list[PassageFold] = Field(default_factory=list)
    model1_v5: LinearRerankerModel
    model2_v5: LinearRerankerModel
    model1_3way: LinearRerankerModel | None = None
    model2_3way: LinearRerankerModel | None = None


class PairwiseModelBundle(BaseModel):
    """Serializable bundle of Model 3 Bradley-Terry pairwise logistic rankers."""

    version: str = "wave2d-v1"
    objective_formula: str = "0.45*ord_lem_f1 + 0.30*ord_surf_f1 + 0.25*chrf_pp"
    cv_folds: list[PassageFold] = Field(default_factory=list)
    model3_v5: PairwiseRankerModel
    model3_3way: PairwiseRankerModel | None = None


class AblationRow(BaseModel):
    """Single row of LOFO or single-feature ablation across splits."""

    name: str
    category: str
    nt_dev: dict[str, float] = Field(default_factory=dict)
    nt_dev_delta: dict[str, float] = Field(default_factory=dict)
    nt_holdout: dict[str, float] = Field(default_factory=dict)
    nt_holdout_delta: dict[str, float] = Field(default_factory=dict)
    poxy_conv: dict[str, float] = Field(default_factory=dict)
    poxy_conv_delta: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Feature Engineering & Bug Fixes
# ---------------------------------------------------------------------------


def _alpha_tag(alpha: float) -> str:
    return f"{round(alpha * 100):03d}"


def _clean_coptic_lem(m: CopticMorpheme) -> str:
    return (
        normalize_coptic(m.lemma or m.norm)
        .replace("\u2cff", "")
        .replace("\u0304", "")
        .strip()
    )


def is_false_horner_anegopt(morphemes: Sequence[CopticMorpheme], idx: int) -> bool:
    """Detect Horner ``ⲛⲛⲉ+noun`` falsely tagged as ``ANEGOPT``.

    In Horner's unsegmented Sahidic NT, ``ⲛ-ⲛⲉ`` (``PREP`` + plural ``ART``)
    before a bare common noun (e.g. ``ⲛⲛⲉ-ⲣⲱⲙⲉ`` "of the men", ``ⲛⲛⲉ-ϣⲏⲣⲉ``
    "of the sons") is occasionally misanalyzed as ``ANEGOPT`` + ``N``.
    Genuine Sahidic negative optative ``ⲛⲛⲉ-`` requires a pronominal subject
    (``PPERS``), a determined noun phrase (``ART``/``PPOS``/``PDEM`` + ``N``),
    or a determinerless indefinite pronoun (``ⲗⲁⲁⲩ``, ``ⲟⲩⲟⲛ``, ``ⲛⲓⲙ``).
    """
    if idx < 0 or idx >= len(morphemes):
        return False
    m = morphemes[idx]
    if m.pos != "ANEGOPT":
        return False
    lem = _clean_coptic_lem(m)
    norm = normalize_coptic(m.norm or "").replace("\u2cff", "").replace("\u0304", "")
    if lem != "ⲛⲛⲉ" and norm != "ⲛⲛⲉ":
        return False
    if idx + 1 >= len(morphemes):
        return False
    nxt = morphemes[idx + 1]
    if nxt.pos != "N":
        return False
    nxt_lem = _clean_coptic_lem(nxt)
    return nxt_lem not in DETERMINERLESS_ANEGOPT_SUBJECT_LEMMAS


def extract_coptic_negation_events_fixed(
    morphemes: Sequence[CopticMorpheme],
) -> list[tuple[int, int, str]]:
    """Return Coptic negation events after filtering false Horner ``ⲛⲛⲉ+noun``."""
    raw_events = extract_coptic_negation_events(morphemes)
    return [ev for ev in raw_events if not is_false_horner_anegopt(morphemes, ev[0])]


def derive_candidate_features(
    raw_features: Mapping[str, float],
    *,
    coptic_neg_count_fixed: int | None = None,
) -> dict[str, float]:
    """Derive scale-normalized, bug-fixed, length-calibrated, and alpha features."""
    f = {k: float(v) for k, v in raw_features.items()}
    fwd_raw = f.get("fwd_raw", 0.0)
    fwd_n = f.get("fwd_n", 0.0)
    rev_n = f.get("rev_n", 0.0)
    lm_n = f.get("lm_n", 0.0)
    loan_bonus = f.get("loan_bonus", 0.0)
    cov_bonus = f.get("cov_bonus", 0.0)
    bip_bonus = f.get("bip_bonus", 0.0)
    attn_cov = f.get("attn_cov", 0.0)
    under_pen = f.get("under_pen", 0.0)
    agree_pen = f.get("agree_pen", 0.0)
    bare_copy_pen = f.get("bare_copy_pen", 0.0)
    adj_rep_pen = f.get("adj_rep_pen", 0.0)
    phrase_rep_pen = f.get("phrase_rep_pen", 0.0)
    neg_pen = f.get("neg_pen", 0.0)
    unaccented_copy_pen = f.get("unaccented_copy_pen", 0.0)
    single_glyph_pen = f.get("single_glyph_pen", 0.0)
    adj_same_lem_pen = f.get("adj_same_lem_pen", 0.0)
    homograph_pen = f.get("homograph_pen", 0.0)
    unk_pen = f.get("unk_pen", 0.0)
    bpe_len = f.get("bpe_len", 0.0)
    word_count = f.get("word_count", 0.0)
    content_count = f.get("content_count", 0.0)
    coptic_content_count = f.get("coptic_content_count", 0.0)
    coptic_neg_raw = round(f.get("coptic_neg_count", 0.0))
    greek_neg_count = round(f.get("greek_neg_count", 0.0))
    strict_polarity = f.get("strict_polarity", 0.0) > 0.5

    n_cop_fixed = (
        coptic_neg_raw
        if coptic_neg_count_fixed is None
        else int(coptic_neg_count_fixed)
    )
    # Uniform strict=False for pool reranking + stage-matched for exact ablation
    neg_pen_fixed = float(
        negation_count_penalty(n_cop_fixed, greek_neg_count, strict=False)
    )
    neg_pen_fixed_stage = float(
        negation_count_penalty(n_cop_fixed, greek_neg_count, strict=strict_polarity)
    )
    bare_copy_other_pen = max(0.0, bare_copy_pen - neg_pen)
    bare_copy_pen_fixed = bare_copy_other_pen + neg_pen_fixed
    bare_copy_pen_fixed_stage = bare_copy_other_pen + neg_pen_fixed_stage

    denom_w = max(word_count, 1.0)
    denom_c = max(coptic_content_count, 1.0)
    bpe_denom = max(bpe_len, 1.0)

    len_ratio = content_count / denom_c
    abs_len_dev = abs(len_ratio - 1.0)
    over_len_pen = max(0.0, len_ratio - 1.15)
    under_len_pen = max(0.0, 0.88 - len_ratio)
    bpe_per_coptic = bpe_len / denom_c

    out: dict[str, float] = {
        "fwd_raw": fwd_raw,
        "fwd_n": fwd_n,
        "rev_n": rev_n,
        "lm_n": lm_n,
        "loan_bonus": loan_bonus,
        "cov_bonus": cov_bonus,
        "bip_bonus": bip_bonus,
        "attn_cov": attn_cov,
        "under_pen": under_pen,
        "agree_pen": agree_pen,
        "bare_copy_pen": bare_copy_pen,
        "bare_copy_other_pen": bare_copy_other_pen,
        "bare_copy_pen_fixed": bare_copy_pen_fixed,
        "bare_copy_pen_fixed_stage": bare_copy_pen_fixed_stage,
        "adj_rep_pen": adj_rep_pen,
        "phrase_rep_pen": phrase_rep_pen,
        "neg_pen": neg_pen,
        "neg_pen_fixed": neg_pen_fixed,
        "neg_pen_fixed_stage": neg_pen_fixed_stage,
        "unaccented_copy_pen": unaccented_copy_pen,
        "single_glyph_pen": single_glyph_pen,
        "adj_same_lem_pen": adj_same_lem_pen,
        "homograph_pen": homograph_pen,
        "unk_pen": unk_pen,
        "bpe_len": bpe_len,
        "word_count": word_count,
        "content_count": content_count,
        "coptic_content_count": coptic_content_count,
        "coptic_neg_count": float(coptic_neg_raw),
        "coptic_neg_count_fixed": float(n_cop_fixed),
        "greek_neg_count": float(greek_neg_count),
        "strict_polarity": 1.0 if strict_polarity else 0.0,
        # Scale-normalized count-penalty rates (per Greek word)
        "agree_rate": agree_pen / denom_w,
        "adj_rep_rate": adj_rep_pen / denom_w,
        "phrase_rep_rate": phrase_rep_pen / denom_w,
        "unk_rate": unk_pen / denom_w,
        "neg_rate": neg_pen / denom_w,
        "neg_fixed_rate": neg_pen_fixed / denom_w,
        "unaccented_copy_rate": unaccented_copy_pen / denom_w,
        "single_glyph_rate": single_glyph_pen / denom_w,
        "adj_same_lem_rate": adj_same_lem_pen / denom_w,
        "homograph_rate": homograph_pen / denom_w,
        "other_pen_rate": bare_copy_other_pen / denom_w,
        "bare_copy_fixed_rate": bare_copy_pen_fixed / denom_w,
        "fixed_pen_rate": (bare_copy_pen_fixed + agree_pen) / denom_w,
        # Explicit length-calibration features
        "len_ratio": len_ratio,
        "abs_len_dev": abs_len_dev,
        "over_len_pen": over_len_pen,
        "under_len_pen": under_len_pen,
        "bpe_per_coptic": bpe_per_coptic,
    }

    # Re-normalized length-alpha variants computable directly from fwd_raw & bpe_len
    lm_raw_est = lm_n * (bpe_denom**0.95)
    for alpha in LEN_ALPHA_GRID:
        tag = _alpha_tag(alpha)
        out[f"fwd_alpha_{tag}"] = fwd_raw / (bpe_denom**alpha)
        out[f"lm_alpha_{tag}"] = lm_raw_est / (bpe_denom**alpha)

    return out


def get_feature_for_alpha(
    derived: Mapping[str, float],
    feature: str,
    *,
    len_alpha: float = 0.95,
) -> float:
    """Read ``feature``, substituting alpha-scaled fwd/lm when ``len_alpha`` varies."""
    if feature == "fwd_n" and abs(len_alpha - 0.95) > 1e-6:
        key = f"fwd_alpha_{_alpha_tag(len_alpha)}"
        if key in derived:
            return float(derived[key])
        return float(derived["fwd_raw"]) / (
            max(float(derived["bpe_len"]), 1.0) ** len_alpha
        )
    if feature == "lm_n" and abs(len_alpha - 0.95) > 1e-6:
        key = f"lm_alpha_{_alpha_tag(len_alpha)}"
        if key in derived:
            return float(derived[key])
        bpe_d = max(float(derived["bpe_len"]), 1.0)
        return float(derived["lm_n"]) * (bpe_d ** (0.95 - len_alpha))
    return float(derived.get(feature, 0.0))


def score_frozen_v5(
    derived: Mapping[str, float],
    weights: RerankWeights,
    *,
    zero_feature: str | None = None,
    use_fixed_neg: bool = False,
) -> float:
    """Reproduce frozen v5 reranker score, with optional LOFO zeroing or neg fix."""
    w_fwd = weights.w_fwd
    w_rev = 0.0 if zero_feature == "w_rev" else weights.w_rev
    w_lm = 0.0 if zero_feature == "w_lm" else weights.w_lm
    w_loan = 0.0 if zero_feature == "w_loan" else weights.w_loan
    w_cov = weights.w_cov
    w_bip = 0.0 if zero_feature == "w_bip" else weights.w_bipartite_cov
    w_attn = 0.0 if zero_feature == "w_attn" else weights.w_attn_cov
    w_under = 0.0 if zero_feature == "w_under" else weights.w_under_len
    w_agree = 0.0 if zero_feature == "w_agree" else weights.w_agree

    if zero_feature == "bare_copy_pen":
        bare_pen = 0.0
    elif zero_feature == "neg_pen":
        bare_pen = float(derived["bare_copy_other_pen"])
    elif zero_feature == "bare_copy_other":
        bare_pen = float(
            derived["neg_pen_fixed_stage"] if use_fixed_neg else derived["neg_pen"]
        )
    else:
        bare_pen = float(
            derived["bare_copy_pen_fixed_stage"]
            if use_fixed_neg
            else derived["bare_copy_pen"]
        )

    return (
        w_fwd * float(derived["fwd_n"])
        + w_rev * float(derived["rev_n"])
        + w_lm * float(derived["lm_n"])
        + w_loan * float(derived["loan_bonus"])
        + w_cov * float(derived["cov_bonus"])
        + w_bip * float(derived["bip_bonus"])
        + w_attn * float(derived["attn_cov"])
        - w_under * float(derived["under_pen"])
        - w_agree * float(derived["agree_pen"])
        - bare_pen
    )


def score_linear_model(
    derived: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    len_alpha: float = 0.95,
) -> float:
    """Compute signed dot-product score for a linear reranker."""
    total = 0.0
    for feat, w in weights.items():
        if abs(w) < 1e-12:
            continue
        total += w * get_feature_for_alpha(derived, feat, len_alpha=len_alpha)
    return total


def score_pairwise_model(
    derived: Mapping[str, float],
    model: PairwiseRankerModel,
) -> float:
    """Score a candidate with a fitted ``PairwiseRankerModel``."""
    return score_linear_model(derived, model.raw_weights, len_alpha=model.len_alpha)


# ---------------------------------------------------------------------------
# Passage-Grouped 5-Fold Cross-Validation
# ---------------------------------------------------------------------------


def parse_unit_book_chapter_verse(unit_id: str) -> tuple[str, int, int]:
    """Parse ``book.chapter.verse`` (or fallback) into sortable components."""
    parts = unit_id.split(".")
    if len(parts) >= 3:
        try:
            return (".".join(parts[:-2]), int(parts[-2]), int(parts[-1]))
        except ValueError:
            pass
    if len(parts) == 2:
        try:
            return (parts[0], 0, int(parts[1]))
        except ValueError:
            pass
    return (unit_id, 0, 0)


def build_passage_grouped_folds(
    unit_ids: Sequence[str],
    *,
    n_folds: int = 5,
) -> list[PassageFold]:
    """Build deterministic contiguous-block CV folds.

    Groups verses by ``(book, chapter)``. When there are more passages than
    folds, whole passages are packed into folds. When there are fewer passages
    than folds — the NT dev case is John 3 and Luke 6 — each passage is split
    into contiguous verse blocks. Those blocks are not independent passages:
    verses on either side of a cut stay in the same chapter and share local
    context. Use :func:`build_whole_passage_holdouts` for the sensitivity
    check that keeps each passage intact.

    The split still guarantees:
      - No fold mixes verses from different book-chapters;
      - Adjacent verses inside a block stay in the same fold;
      - Every unit appears in exactly one validation fold.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if len(unit_ids) < n_folds:
        raise ValueError(f"Need at least {n_folds} units, got {len(unit_ids)}")

    # Deduplicate preserving order
    unique_ids = list(dict.fromkeys(unit_ids))
    by_bc: dict[tuple[str, int], list[tuple[int, str]]] = {}
    bc_order: list[tuple[str, int]] = []
    for uid in unique_ids:
        book, ch, vs = parse_unit_book_chapter_verse(uid)
        key = (book, ch)
        if key not in by_bc:
            by_bc[key] = []
            bc_order.append(key)
        by_bc[key].append((vs, uid))

    for key in bc_order:
        by_bc[key].sort(key=lambda item: (item[0], item[1]))

    n_total = len(unique_ids)
    if len(bc_order) > n_folds:
        # Pack whole (book, chapter) passages greedily into n_folds balanced buckets
        # (never splitting a book-chapter when there are more passages than folds).
        bc_sizes = sorted(
            ((len(by_bc[k]), idx, k) for idx, k in enumerate(bc_order)),
            key=lambda x: (-x[0], x[1]),
        )
        buckets: list[list[tuple[str, int]]] = [[] for _ in range(n_folds)]
        bucket_counts = [0] * n_folds
        for sz, _i, key in bc_sizes:
            bi = min(range(n_folds), key=lambda b: (bucket_counts[b], b))
            buckets[bi].append(key)
            bucket_counts[bi] += sz
        val_blocks: list[tuple[str, str, list[str]]] = []
        for bkeys in buckets:
            uids_b: list[str] = []
            bc_labels: list[str] = []
            for bk in bkeys:
                bc_labels.append(f"{bk[0]}.{bk[1]}")
                uids_b.extend(u for _, u in by_bc[bk])
            val_blocks.append(
                ("+".join(bc_labels), f"{uids_b[0]}..{uids_b[-1]}", uids_b)
            )
    else:
        # Allocate folds proportionally across book-chapters (at least 1 each).
        quotas = {k: (len(by_bc[k]) * n_folds) / n_total for k in bc_order}
        alloc = {k: max(1, min(len(by_bc[k]), math.floor(quotas[k]))) for k in bc_order}
        while sum(alloc.values()) > n_folds:
            # Trim from group with smallest fractional excess above 1
            cand_k = min(
                (k for k in bc_order if alloc[k] > 1),
                key=lambda k: (quotas[k] - alloc[k], -alloc[k]),
            )
            alloc[cand_k] -= 1
        while sum(alloc.values()) < n_folds:
            cand_k = max(
                (k for k in bc_order if alloc[k] < len(by_bc[k])),
                key=lambda k: (quotas[k] - alloc[k], len(by_bc[k])),
            )
            alloc[cand_k] += 1

        val_blocks = []
        for key in bc_order:
            items = [u for _, u in by_bc[key]]
            k_blocks = alloc[key]
            base_sz, rem = divmod(len(items), k_blocks)
            pos = 0
            for b_i in range(k_blocks):
                # Place remainder in the last block(s) for clean 10/11 split on John 3
                sz = base_sz + (1 if b_i >= k_blocks - rem else 0)
                block = items[pos : pos + sz]
                pos += sz
                val_blocks.append(
                    (
                        f"{key[0]}.{key[1]}",
                        f"{block[0]}..{block[-1]}",
                        block,
                    )
                )

    all_set = list(unique_ids)
    folds: list[PassageFold] = []
    for f_idx, (bc_label, vrange, val_ids) in enumerate(val_blocks):
        val_set = set(val_ids)
        train_ids = [u for u in all_set if u not in val_set]
        folds.append(
            PassageFold(
                fold_idx=f_idx,
                book_chapter=bc_label,
                verse_range=vrange,
                train_unit_ids=train_ids,
                val_unit_ids=val_ids,
            )
        )
    return folds


def build_whole_passage_holdouts(unit_ids: Sequence[str]) -> list[PassageFold]:
    """Hold out each whole book-chapter once.

    NT dev is two passages. The five contiguous-block folds split both of
    them. These two holdouts keep every verse of a passage on the same side
    of the split. They are a sensitivity design, not a replacement for the
    five-block fit, and they do not by themselves produce a metric: that
    still needs the NT-dev candidate pool.
    """
    unique_ids = list(dict.fromkeys(unit_ids))
    by_bc: dict[tuple[str, int], list[tuple[int, str]]] = {}
    order: list[tuple[str, int]] = []
    for uid in unique_ids:
        book, ch, vs = parse_unit_book_chapter_verse(uid)
        key = (book, ch)
        if key not in by_bc:
            by_bc[key] = []
            order.append(key)
        by_bc[key].append((vs, uid))
    for key in order:
        by_bc[key].sort(key=lambda item: (item[0], item[1]))
    folds: list[PassageFold] = []
    for f_idx, key in enumerate(order):
        val_ids = [uid for _, uid in by_bc[key]]
        val_set = set(val_ids)
        train_ids = [uid for uid in unique_ids if uid not in val_set]
        folds.append(
            PassageFold(
                fold_idx=f_idx,
                book_chapter=f"{key[0]}.{key[1]}",
                verse_range=f"{val_ids[0]}..{val_ids[-1]}",
                train_unit_ids=train_ids,
                val_unit_ids=val_ids,
            )
        )
    return folds


# ---------------------------------------------------------------------------
# Loading Wave 1 Traces, PBSMT v5 Feature Rescoring Cache & Pool Merging
# ---------------------------------------------------------------------------


def load_chunk_traces_any(path: Path) -> list[ChunkTrace]:
    """Load either ``UnitTrace`` JSONL (Wave 1A) or ``ChunkTrace`` JSONL (1D/1E)."""
    out: list[ChunkTrace] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if "chunks" in obj:
                ut = UnitTrace.model_validate(obj)
                out.extend(ut.chunks)
            else:
                out.append(ChunkTrace.model_validate(obj))
    return out


def save_chunk_traces_jsonl(traces: Sequence[ChunkTrace], path: Path) -> None:
    """Persist ``ChunkTrace`` records deterministically as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")


def ensure_pbsmt_v5_feature_cache(
    *,
    pbsmt_path: Path,
    cache_path: Path,
    coptic_units: Mapping[str, CopticUnit],
    decoder: NeuralKoineDecoder | None,
    model_v5_dir: Path,
    device: str = "cpu",
    label: str = "",
) -> tuple[list[ChunkTrace], NeuralKoineDecoder | None]:
    """Score PBSMT candidates with frozen model-v5 features and cache as JSONL."""
    raw_pb = load_chunk_traces_any(pbsmt_path)
    expected_keys = {(ch.unit_id, ch.chunk_idx) for ch in raw_pb}
    if cache_path.exists():
        cached = load_chunk_traces_any(cache_path)
        cached_keys = {(ch.unit_id, ch.chunk_idx) for ch in cached}
        if cached_keys == expected_keys and all(
            c.features and "fwd_raw" in c.features and "bip_bonus" in c.features
            for ch in cached
            for c in ch.candidates
        ):
            return cached, decoder

    if decoder is None:
        decoder = NeuralKoineDecoder.from_model_dir(
            model_v5_dir, device=device, enable_s4=False
        )

    legacy = decoder._inference_generation != "v5"
    tok = bind_legacy_inference(legacy)
    rescored_chunks: list[ChunkTrace] = []
    t0 = time.perf_counter()
    try:
        for idx, ch in enumerate(raw_pb, start=1):
            c_unit = coptic_units[ch.unit_id]
            seq_map = {m.seq: m for m in c_unit.morphemes}
            ch_ms = [seq_map[s] for s in ch.coptic_seqs if s in seq_map]
            if not ch_ms:
                ch_ms = list(c_unit.morphemes)
            coptic_only, _ = serialize_coptic_morphemes(
                ch_ms,
                ccl_lexicon=(
                    None if decoder._reverse_pure_coptic else decoder.ccl_lexicon
                ),
                domain_tag="<DOM_NT>",
                greekify=decoder._greekify,
                unaccented_hints=decoder._unaccented,
                native_gloss_hints=(
                    None if decoder._reverse_pure_coptic else decoder.native_gloss_hints
                ),
                canonicalize_preps=decoder._canonicalize_preps,
                explicit_morph_cues=decoder._explicit_morph_cues,
                decompose_compounds=decoder._decompose_compounds,
                known_coptic_lemmas=decoder._known_coptic_lemmas or None,
                legacy_engine=legacy,
            )
            src_text, char_spans = serialize_coptic_morphemes(
                ch_ms,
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
                legacy_engine=legacy,
            )
            src_ids, tok_to_seq = decoder.tokenizer.encode_with_coptic_seq_map(
                src_text, char_spans
            )
            hyps: list[tuple[list[int], float]] = []
            seen_enc: set[tuple[int, ...]] = set()
            for c in ch.candidates:
                norm_g = decoder._norm_model_greek(c.text)
                if not norm_g:
                    continue
                enc = decoder.tokenizer.encode(norm_g)
                ek = tuple(enc)
                if ek in seen_enc:
                    continue
                seen_enc.add(ek)
                hyps.append((enc, 0.0))

            recs: list[ScoredCandidate] = []
            if hyps:
                decoder._rerank_candidates(
                    src_ids=src_ids,
                    coptic_only_text=coptic_only,
                    morphemes=ch_ms,
                    beam_hyps=hyps,
                    tok_to_seq=tok_to_seq,
                    strict_polarity=False,
                    stage_records=recs,
                    stage_name="pbsmt_v5_rescored",
                    source_generator="pbsmt",
                )
            rescored_chunks.append(
                ChunkTrace(
                    unit_id=ch.unit_id,
                    chunk_idx=ch.chunk_idx,
                    coptic_seqs=list(ch.coptic_seqs),
                    coptic_text=ch.coptic_text,
                    selected_text=ch.selected_text,
                    selected_stage=ch.selected_stage,
                    stage_winners=dict(ch.stage_winners),
                    hard_loan_labels=list(ch.hard_loan_labels),
                    candidates=recs,
                )
            )
            if idx % 25 == 0 or idx == len(raw_pb):
                dt = time.perf_counter() - t0
                print(
                    f"[rerank] PBSMT v5-feature cache ({label}): "
                    f"{idx}/{len(raw_pb)} chunks ({dt:.1f}s)",
                    flush=True,
                )
    finally:
        reset_legacy_inference(tok)

    save_chunk_traces_jsonl(rescored_chunks, cache_path)
    return rescored_chunks, decoder


def merge_chunk_pools(
    source_traces: Sequence[Sequence[ChunkTrace]],
    coptic_units: Mapping[str, CopticUnit],
) -> list[ChunkCandidatePool]:
    """Merge 1 or more chunk trace streams into deduplicated ``ChunkCandidatePool``s.

    The first stream is treated as the primary baseline reference (for
    ``selected_text`` and chunk ordering). Duplicate candidate texts within or
    across sources are merged cleanly, preferring records with
    ``strict_polarity == 0.0`` (uniform across candidates) and higher
    ``total_score`` as tiebreaker.
    """
    if not source_traces:
        return []
    primary = source_traces[0]
    by_key_sources: list[dict[tuple[str, int], ChunkTrace]] = [
        {(ch.unit_id, ch.chunk_idx): ch for ch in stream} for stream in source_traces
    ]

    pools: list[ChunkCandidatePool] = []
    for p_ch in primary:
        key = (p_ch.unit_id, p_ch.chunk_idx)
        c_unit = coptic_units.get(p_ch.unit_id)
        if c_unit is not None:
            seq_map = {m.seq: m for m in c_unit.morphemes}
            ch_ms = [seq_map[s] for s in p_ch.coptic_seqs if s in seq_map]
            if not ch_ms:
                ch_ms = list(c_unit.morphemes)
            n_neg_raw = len(extract_coptic_negation_events(ch_ms))
            n_neg_fixed = len(extract_coptic_negation_events_fixed(ch_ms))
        else:
            raw_c0 = p_ch.candidates[0].features if p_ch.candidates else {}
            n_neg_raw = round(raw_c0.get("coptic_neg_count", 0.0))
            n_neg_fixed = n_neg_raw

        best_by_text: dict[str, tuple[ScoredCandidate, list[str], int]] = {}
        order: list[str] = []
        for s_idx, smap in enumerate(by_key_sources):
            ch = smap.get(key)
            if ch is None:
                continue
            for cand in ch.candidates:
                txt = normalize_greek_target(cand.text)
                if not txt or not cand.features:
                    continue
                gen = cand.source_generator or f"src{s_idx}"
                if txt not in best_by_text:
                    order.append(txt)
                    best_by_text[txt] = (cand, [gen], s_idx)
                else:
                    prev_cand, gens, prev_s_idx = best_by_text[txt]
                    if gen not in gens:
                        gens.append(gen)
                    # Keep primary source record when available; within same source,
                    # prefer uniform strict_polarity == 0.0, then higher total_score.
                    if s_idx == prev_s_idx:
                        prev_sp = prev_cand.features.get("strict_polarity", 0.0) > 0.5
                        cur_sp = cand.features.get("strict_polarity", 0.0) > 0.5
                        prev_sc = float(prev_cand.total_score or -1e9)
                        cur_sc = float(cand.total_score or -1e9)
                        if (prev_sp and not cur_sp) or (
                            prev_sp == cur_sp and cur_sc > prev_sc
                        ):
                            best_by_text[txt] = (cand, gens, s_idx)

        pooled_cands: list[PooledCandidate] = []
        for txt in order:
            cand, gens, _s_idx = best_by_text[txt]
            raw_f = {k: float(v) for k, v in cand.features.items()}
            der_f = derive_candidate_features(raw_f, coptic_neg_count_fixed=n_neg_fixed)
            pooled_cands.append(
                PooledCandidate(
                    text=txt,
                    source_generators=gens,
                    stage=cand.stage,
                    raw_total_score=float(cand.total_score or 0.0),
                    raw_features=raw_f,
                    derived_features=der_f,
                )
            )

        pools.append(
            ChunkCandidatePool(
                unit_id=p_ch.unit_id,
                chunk_idx=p_ch.chunk_idx,
                coptic_seqs=list(p_ch.coptic_seqs),
                coptic_text=p_ch.coptic_text,
                selected_text=normalize_greek_target(p_ch.selected_text),
                selected_stage=p_ch.selected_stage,
                coptic_neg_count_raw=n_neg_raw,
                coptic_neg_count_fixed=n_neg_fixed,
                had_false_anegopt=(n_neg_fixed < n_neg_raw),
                candidates=pooled_cands,
            )
        )
    return pools


# ---------------------------------------------------------------------------
# Fast Vectorized NT Scoring & Precomputation (for 5-Fold CV & Ablation)
# ---------------------------------------------------------------------------


@dataclass
class UnitPrecomp:
    """Precomputed candidate metrics & derived features for one 1-chunk NT unit."""

    unit_id: str
    pool: ChunkCandidatePool
    cl_ord_matched: np.ndarray  # (C,) int64
    cl_bag_matched: np.ndarray  # (C,) int64
    cl_pred: np.ndarray  # (C,) int64
    cl_gold: int
    surf_ord_matched: np.ndarray  # (C,) int64
    surf_pred: np.ndarray  # (C,) int64
    surf_gold: int
    chrf_counts: np.ndarray  # (C, 8, 3) int64 -> [matched, p_tot, r_tot]
    unit_quality: np.ndarray  # (C,) float64 -> 0.45*lem + 0.30*surf + 0.25*chrf
    unit_ord_lem_f1: np.ndarray  # (C,) float64
    unit_ord_surf_f1: np.ndarray  # (C,) float64
    unit_chrf: np.ndarray  # (C,) float64


def compute_selection_objective(
    ord_lem_f1: float,
    ord_surf_f1: float,
    chrf_pp: float,
) -> float:
    """Combined quality metric: ``0.45*ord_lem_f1 + 0.30*ord_surf_f1 + 0.25*chrf``."""
    return OBJ_W_LEM * ord_lem_f1 + OBJ_W_SURF * ord_surf_f1 + OBJ_W_CHRF * chrf_pp


def _chrf_counts_for_pair(ref: str, hyp: str) -> np.ndarray:
    """Return (8, 3) array of [matched, hyp_tot, ref_tot] for char 1..6 + word 1..2."""
    out = np.zeros((8, 3), dtype=np.int64)
    rc = ref.replace(" ", "")
    hc = hyp.replace(" ", "")
    for n in range(1, 7):
        rg = _extract_ngrams(rc, n)
        hg = _extract_ngrams(hc, n)
        out[n - 1, 0] = sum((rg & hg).values())
        out[n - 1, 1] = sum(hg.values())
        out[n - 1, 2] = sum(rg.values())
    rw = [
        normalize_polytonic_surface(w)
        for w in ref.split()
        if normalize_polytonic_surface(w)
    ]
    hw = [
        normalize_polytonic_surface(w)
        for w in hyp.split()
        if normalize_polytonic_surface(w)
    ]
    for idx, n in enumerate((1, 2), start=6):
        rg = _extract_ngrams(rw, n)
        hg = _extract_ngrams(hw, n)
        out[idx, 0] = sum((rg & hg).values())
        out[idx, 1] = sum(hg.values())
        out[idx, 2] = sum(rg.values())
    return out


def _chrf_from_summed_counts(counts_8x3: np.ndarray, *, beta: float = 2.0) -> float:
    b2 = beta * beta
    total = 0.0
    for i in range(8):
        m = float(counts_8x3[i, 0])
        p_t = float(counts_8x3[i, 1])
        r_t = float(counts_8x3[i, 2])
        prec = m / p_t if p_t > 0.0 else 0.0
        rec = m / r_t if r_t > 0.0 else 0.0
        f = ((1.0 + b2) * prec * rec / (b2 * prec + rec)) if (prec + rec) > 0.0 else 0.0
        total += f
    return total / 8.0


def _f1_from_counts(matched: float, pred: float, gold: float) -> float:
    p = matched / pred if pred > 0.0 else 0.0
    r = matched / gold if gold > 0.0 else 0.0
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def precompute_nt_units(
    pools: Sequence[ChunkCandidatePool],
    nt_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    inflector: GreekInflector,
    *,
    ccl_lexicon: CclLexicon | None = None,
    paradigm_inflector: GreekInflector | None = None,
) -> list[UnitPrecomp]:
    """Precompute exact ordered lemma, surface, and chrF++ counts for NT candidates."""
    g_by_id = {g.unit_id: g for _, g in nt_pairs}
    c_by_id = {c.unit_id: c for c, _ in nt_pairs}
    p_inf = paradigm_inflector or inflector

    out: list[UnitPrecomp] = []
    for pool in pools:
        g_unit = g_by_id[pool.unit_id]
        c_unit = c_by_id[pool.unit_id]
        lmap = (
            _build_loan_surface_to_meta(
                c_unit.morphemes,
                ccl_lexicon=ccl_lexicon,
                paradigm_inflector=p_inf,
                legacy=False,
            )
            if ccl_lexicon is not None
            else None
        )
        ref_str = g_unit.normalized_text or " ".join(t.surface for t in g_unit.tokens)
        g_content = [
            _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
        ]
        g_surf = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_unit.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        n_c = len(pool.candidates)
        cl_ord_m = np.zeros(n_c, dtype=np.int64)
        cl_bag_m = np.zeros(n_c, dtype=np.int64)
        cl_pred = np.zeros(n_c, dtype=np.int64)
        surf_ord_m = np.zeros(n_c, dtype=np.int64)
        surf_pred = np.zeros(n_c, dtype=np.int64)
        chrf_cnt = np.zeros((n_c, 8, 3), dtype=np.int64)
        u_qual = np.zeros(n_c, dtype=np.float64)
        u_lem = np.zeros(n_c, dtype=np.float64)
        u_surf = np.zeros(n_c, dtype=np.float64)
        u_chrf = np.zeros(n_c, dtype=np.float64)

        for ci, cand in enumerate(pool.candidates):
            toks = analyze_greek_text_tokens(
                cand.text,
                inflector,
                loan_surface_to_meta=lmap,
                default_coptic_seqs=pool.coptic_seqs,
            )
            p_content = [
                _norm_lemma(t.lemma) for t in toks if t.morph.pos in CONTENT_POS
            ]
            p_surf = [
                normalize_polytonic_surface(t.surface)
                for t in toks
                if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
            ]
            m_b, p_c, _g_c = _multiset_overlap(p_content, g_content)
            m_o = _lcs_len(p_content, g_content)
            s_o = _lcs_len(p_surf, g_surf)
            cc = _chrf_counts_for_pair(ref_str, cand.text)

            cl_ord_m[ci] = m_o
            cl_bag_m[ci] = m_b
            cl_pred[ci] = p_c
            surf_ord_m[ci] = s_o
            surf_pred[ci] = len(p_surf)
            chrf_cnt[ci] = cc

            lf1 = _f1_from_counts(float(m_o), float(p_c), float(len(g_content)))
            sf1 = _f1_from_counts(float(s_o), float(len(p_surf)), float(len(g_surf)))
            ch = _chrf_from_summed_counts(cc)
            u_lem[ci] = lf1
            u_surf[ci] = sf1
            u_chrf[ci] = ch
            u_qual[ci] = compute_selection_objective(lf1, sf1, ch)

        out.append(
            UnitPrecomp(
                unit_id=pool.unit_id,
                pool=pool,
                cl_ord_matched=cl_ord_m,
                cl_bag_matched=cl_bag_m,
                cl_pred=cl_pred,
                cl_gold=len(g_content),
                surf_ord_matched=surf_ord_m,
                surf_pred=surf_pred,
                surf_gold=len(g_surf),
                chrf_counts=chrf_cnt,
                unit_quality=u_qual,
                unit_ord_lem_f1=u_lem,
                unit_ord_surf_f1=u_surf,
                unit_chrf=u_chrf,
            )
        )
    return out


def evaluate_precomp_indices(
    precomp: Sequence[UnitPrecomp],
    chosen_idxs: Sequence[int],
    unit_indices: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute exact corpus ord_lem_f1, bag_lem_f1, ord_surf_f1, chrf_pp, objective."""
    idxs = range(len(precomp)) if unit_indices is None else unit_indices
    cl_ord_m = 0
    cl_bag_m = 0
    cl_p = 0
    cl_g = 0
    s_ord_m = 0
    s_p = 0
    s_g = 0
    chrf_sum = np.zeros((8, 3), dtype=np.int64)

    for u_i in idxs:
        up = precomp[u_i]
        ci = int(chosen_idxs[u_i])
        cl_ord_m += int(up.cl_ord_matched[ci])
        cl_bag_m += int(up.cl_bag_matched[ci])
        cl_p += int(up.cl_pred[ci])
        cl_g += up.cl_gold
        s_ord_m += int(up.surf_ord_matched[ci])
        s_p += int(up.surf_pred[ci])
        s_g += up.surf_gold
        chrf_sum += up.chrf_counts[ci]

    ord_lem_f1 = _f1_from_counts(float(cl_ord_m), float(cl_p), float(cl_g))
    bag_lem_f1 = _f1_from_counts(float(cl_bag_m), float(cl_p), float(cl_g))
    ord_surf_f1 = _f1_from_counts(float(s_ord_m), float(s_p), float(s_g))
    chrf_pp = _chrf_from_summed_counts(chrf_sum)
    obj = compute_selection_objective(ord_lem_f1, ord_surf_f1, chrf_pp)
    return {
        "ord_lem_f1": round(ord_lem_f1, 4),
        "bag_lem_f1": round(bag_lem_f1, 4),
        "ord_surf_f1": round(ord_surf_f1, 4),
        "chrf_pp": round(chrf_pp, 4),
        "len_ratio": round(cl_p / max(cl_g, 1), 4),
        "objective": round(obj, 6),
    }


def compute_oracle_precomp(
    precomp: Sequence[UnitPrecomp],
    *,
    objective: str = "ord_lem_f1",
) -> dict[str, float]:
    """Compute per-unit oracle upper bound over a precomputed NT pool."""
    chosen: list[int] = []
    for up in precomp:
        if objective == "ord_lem_f1":
            # Tie-break by quality then raw score
            best_i = max(
                range(len(up.pool.candidates)),
                key=lambda i: (
                    float(up.unit_ord_lem_f1[i]),
                    float(up.unit_quality[i]),
                    float(up.pool.candidates[i].raw_total_score),
                ),
            )
        else:
            best_i = max(
                range(len(up.pool.candidates)),
                key=lambda i: (
                    float(up.unit_quality[i]),
                    float(up.unit_ord_lem_f1[i]),
                    float(up.pool.candidates[i].raw_total_score),
                ),
            )
        chosen.append(best_i)
    return evaluate_precomp_indices(precomp, chosen)


# ---------------------------------------------------------------------------
# Feature Matrix Extraction & Regularized Reranker Fitting (NT Dev CV ONLY!)
# ---------------------------------------------------------------------------


def _build_feature_matrices(
    precomp: Sequence[UnitPrecomp],
    feature_names: Sequence[str],
    *,
    len_alpha: float = 0.95,
) -> list[np.ndarray]:
    """Return list of (C_u, D) float64 feature matrices for each unit."""
    mats: list[np.ndarray] = []
    n_f = len(feature_names)
    for up in precomp:
        cands = up.pool.candidates
        mat = np.zeros((len(cands), n_f), dtype=np.float64)
        for ci, cand in enumerate(cands):
            der = cand.derived_features
            for fi, fname in enumerate(feature_names):
                mat[ci, fi] = get_feature_for_alpha(der, fname, len_alpha=len_alpha)
        mats.append(mat)
    return mats


def _within_unit_feature_scales(
    mats: Sequence[np.ndarray],
    unit_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute training-fold within-unit feature means and stds (strictly on train)."""
    centered_rows: list[np.ndarray] = []
    all_rows: list[np.ndarray] = []
    for u_i in unit_indices:
        m = mats[u_i]
        all_rows.append(m)
        if m.shape[0] > 1:
            centered_rows.append(m - m.mean(axis=0, keepdims=True))
    all_cat = np.vstack(all_rows)
    means = all_cat.mean(axis=0)
    if centered_rows:
        cent_cat = np.vstack(centered_rows)
        stds = cent_cat.std(axis=0)
    else:
        stds = all_cat.std(axis=0)
    # Guard constant features from division by zero
    stds = np.where(stds > 1e-6, stds, 1.0)
    return means, stds


def _select_by_weights(
    mats: Sequence[np.ndarray],
    w: np.ndarray,
    unit_indices: Sequence[int] | None = None,
) -> dict[int, int]:
    idxs = range(len(mats)) if unit_indices is None else unit_indices
    chosen: dict[int, int] = {}
    for u_i in idxs:
        scores = mats[u_i] @ w
        chosen[u_i] = int(np.argmax(scores))
    return chosen


def _eval_weights_on_subset(
    precomp: Sequence[UnitPrecomp],
    mats: Sequence[np.ndarray],
    w: np.ndarray,
    unit_indices: Sequence[int],
) -> float:
    """Fast exact corpus objective on ``unit_indices`` for weight vector ``w``."""
    cl_ord_m = 0
    cl_p = 0
    cl_g = 0
    s_ord_m = 0
    s_p = 0
    s_g = 0
    chrf_sum = np.zeros((8, 3), dtype=np.int64)
    for u_i in unit_indices:
        ci = int(np.argmax(mats[u_i] @ w))
        up = precomp[u_i]
        cl_ord_m += int(up.cl_ord_matched[ci])
        cl_p += int(up.cl_pred[ci])
        cl_g += up.cl_gold
        s_ord_m += int(up.surf_ord_matched[ci])
        s_p += int(up.surf_pred[ci])
        s_g += up.surf_gold
        chrf_sum += up.chrf_counts[ci]
    lf1 = _f1_from_counts(float(cl_ord_m), float(cl_p), float(cl_g))
    sf1 = _f1_from_counts(float(s_ord_m), float(s_p), float(s_g))
    ch = _chrf_from_summed_counts(chrf_sum)
    return compute_selection_objective(lf1, sf1, ch)


def fit_linear_reranker_coordinate(
    precomp: Sequence[UnitPrecomp],
    mats: Sequence[np.ndarray],
    feature_names: Sequence[str],
    train_indices: Sequence[int],
    *,
    reg_lambda: float = 0.005,
    n_passes: int = 4,
    anchor_first: bool = True,
) -> tuple[np.ndarray, float]:
    """L2-regularized sign-constrained coordinate + Powell search on training fold.

    Optimizes ``J_train(w) - reg_lambda * sum((w_j * std_j)^2 for j != 0)`` with
    ``w[0] = 1.0`` (scale-invariant anchor on ``fwd_n``). Regularization shrinks
    all secondary weights smoothly toward the pure ``fwd_n`` baseline.
    """
    n_f = len(feature_names)
    _, scales = _within_unit_feature_scales(mats, train_indices)
    signs = np.array(
        [FEATURE_SIGNS.get(fn, 1) for fn in feature_names], dtype=np.float64
    )
    lo_mags = np.array(
        [FEATURE_MAG_BOUNDS.get(fn, (0.0, 5.0))[0] for fn in feature_names],
        dtype=np.float64,
    )
    hi_mags = np.array(
        [FEATURE_MAG_BOUNDS.get(fn, (0.0, 5.0))[1] for fn in feature_names],
        dtype=np.float64,
    )

    def _reg_obj(w_vec: np.ndarray) -> float:
        raw_j = _eval_weights_on_subset(precomp, mats, w_vec, train_indices)
        start = 1 if anchor_first else 0
        ref_scale = max(float(scales[0]), 1e-6) if anchor_first else 1.0
        rel_free = (w_vec[start:] * scales[start:]) / ref_scale
        pen = reg_lambda * float(np.dot(rel_free, rel_free))
        return raw_j - pen

    # Multi-start deterministic initialization:
    # (a) pure fwd_n prior, (b) gentle balanced prior, (c) LM-stronger prior
    starts: list[np.ndarray] = []
    w0 = np.zeros(n_f, dtype=np.float64)
    w0[0] = 1.0
    starts.append(w0)

    w1 = np.zeros(n_f, dtype=np.float64)
    for j, fn in enumerate(feature_names):
        if fn == "fwd_n":
            w1[j] = 1.0
        elif fn == "lm_n":
            w1[j] = 0.25
        elif fn == "rev_n":
            w1[j] = 0.20
        elif fn == "loan_bonus":
            w1[j] = 0.50
        elif fn == "bip_bonus":
            w1[j] = 0.30
        elif fn == "fixed_pen_rate":
            w1[j] = -2.0
        elif fn in {"over_len_pen", "under_len_pen"}:
            w1[j] = -0.30
        elif fn in {
            "agree_rate",
            "neg_fixed_rate",
            "phrase_rep_rate",
            "other_pen_rate",
        }:
            w1[j] = -1.5
    starts.append(w1)

    w2 = np.zeros(n_f, dtype=np.float64)
    for j, fn in enumerate(feature_names):
        if fn == "fwd_n":
            w2[j] = 1.0
        elif fn == "lm_n":
            w2[j] = 0.60
        elif fn == "rev_n":
            w2[j] = 0.10
        elif fn == "loan_bonus":
            w2[j] = 0.80
        elif fn == "over_len_pen":
            w2[j] = -0.50
        elif fn == "fixed_pen_rate":
            w2[j] = -1.0
    starts.append(w2)

    best_overall_w = starts[0].copy()
    best_overall_val = _reg_obj(best_overall_w)

    free_dims = list(range(1 if anchor_first else 0, n_f))

    for init_w in starts:
        w = init_w.copy()
        cur_val = _reg_obj(w)
        for p_idx in range(n_passes):
            w_pass_start = w.copy()
            improved_in_pass = False
            for j in free_dims:
                sgn = signs[j] if signs[j] != 0 else 1.0
                lo_m = lo_mags[j]
                hi_m = hi_mags[j]
                cur_mag = abs(w[j])
                # Coarse-to-fine deterministic line grid
                if p_idx == 0:
                    grid = np.linspace(lo_m, hi_m, 25)
                elif p_idx == 1:
                    span = (hi_m - lo_m) * 0.25
                    grid = np.linspace(
                        max(lo_m, cur_mag - span), min(hi_m, cur_mag + span), 21
                    )
                else:
                    span = (hi_m - lo_m) * (0.08 / p_idx)
                    grid = np.linspace(
                        max(lo_m, cur_mag - span), min(hi_m, cur_mag + span), 17
                    )
                # Always include 0.0 and current value
                cand_mags = sorted({0.0, cur_mag, *(float(x) for x in grid)})
                best_j_val = cur_val
                best_j_w = w[j]
                for mag in cand_mags:
                    trial = sgn * mag
                    w[j] = trial
                    v = _reg_obj(w)
                    if v > best_j_val + 1e-9:
                        best_j_val = v
                        best_j_w = trial
                w[j] = best_j_w
                if best_j_val > cur_val + 1e-9:
                    cur_val = best_j_val
                    improved_in_pass = True

            # Powell-style conjugate direction step along pass displacement
            delta = w - w_pass_start
            if float(np.linalg.norm(delta)) > 1e-9:
                best_s_val = cur_val
                best_s_w = w.copy()
                for step in (-0.5, 0.25, 0.5, 1.0, 1.5):
                    w_try = w + step * delta
                    if anchor_first:
                        w_try[0] = 1.0
                    # Project onto domain sign & magnitude bounds
                    for j in free_dims:
                        sgn = signs[j] if signs[j] != 0 else 1.0
                        mag = min(hi_mags[j], max(lo_mags[j], sgn * w_try[j]))
                        w_try[j] = sgn * mag
                    v = _reg_obj(w_try)
                    if v > best_s_val + 1e-9:
                        best_s_val = v
                        best_s_w = w_try
                if best_s_val > cur_val + 1e-9:
                    w = best_s_w
                    cur_val = best_s_val
                    improved_in_pass = True

            if not improved_in_pass and p_idx >= 1:
                break

        if cur_val > best_overall_val + 1e-9:
            best_overall_val = cur_val
            best_overall_w = w.copy()

    return best_overall_w, best_overall_val


def _run_linear_cv_for_config(
    precomp: Sequence[UnitPrecomp],
    folds: Sequence[PassageFold],
    feature_names: Sequence[str],
    *,
    len_alpha: float,
    reg_lambda: float,
    n_passes: int = 4,
) -> tuple[float, dict[str, float], list[dict[str, float]]]:
    """Run honest 5-fold out-of-fold CV for a linear reranker config."""
    uid_to_idx = {up.unit_id: i for i, up in enumerate(precomp)}
    mats = _build_feature_matrices(precomp, feature_names, len_alpha=len_alpha)
    oof_chosen = [0] * len(precomp)
    fold_weights: list[dict[str, float]] = []

    for fold in folds:
        tr_idx = [uid_to_idx[u] for u in fold.train_unit_ids if u in uid_to_idx]
        va_idx = [uid_to_idx[u] for u in fold.val_unit_ids if u in uid_to_idx]
        w_fold, _ = fit_linear_reranker_coordinate(
            precomp,
            mats,
            feature_names,
            tr_idx,
            reg_lambda=reg_lambda,
            n_passes=n_passes,
        )
        fold_weights.append(
            {fn: round(float(w_fold[j]), 6) for j, fn in enumerate(feature_names)}
        )
        for u_i in va_idx:
            oof_chosen[u_i] = int(np.argmax(mats[u_i] @ w_fold))

    cv_metrics = evaluate_precomp_indices(precomp, oof_chosen)
    return float(cv_metrics["objective"]), cv_metrics, fold_weights


def fit_model1_cv(
    precomp: Sequence[UnitPrecomp],
    folds: Sequence[PassageFold],
    *,
    pool_fit_source: str = "v5_only",
    reg_grid: Sequence[float] = LINEAR_REG_GRID,
) -> LinearRerankerModel:
    """Fit Model 1 (Minimal 5-Weight Normalized Linear) strictly via 5-fold CV."""
    grid_rows: list[dict[str, Any]] = []
    best_cfg: tuple[float, dict[str, float], list[dict[str, float]], float] | None = (
        None
    )

    for reg in reg_grid:
        cv_obj, cv_m, fws = _run_linear_cv_for_config(
            precomp,
            folds,
            MODEL1_FEATURES,
            len_alpha=0.95,
            reg_lambda=reg,
        )
        grid_rows.append(
            {"len_alpha": 0.95, "reg_lambda": reg, "cv_objective": cv_obj, **cv_m}
        )
        # Prefer stronger regularization on exact ties (Occam's razor)
        if (
            best_cfg is None
            or cv_obj > best_cfg[0] + 1e-7
            or (abs(cv_obj - best_cfg[0]) <= 1e-7 and reg > best_cfg[3])
        ):
            best_cfg = (cv_obj, cv_m, fws, reg)

    assert best_cfg is not None
    best_cv_obj, best_cv_m, best_fws, best_reg = best_cfg

    # Refit final weights on all NT Dev units with the CV-selected reg_lambda
    mats = _build_feature_matrices(precomp, MODEL1_FEATURES, len_alpha=0.95)
    all_idx = list(range(len(precomp)))
    w_final, _ = fit_linear_reranker_coordinate(
        precomp,
        mats,
        MODEL1_FEATURES,
        all_idx,
        reg_lambda=best_reg,
    )
    train_chosen = [int(np.argmax(mats[i] @ w_final)) for i in all_idx]
    train_m = evaluate_precomp_indices(precomp, train_chosen)

    return LinearRerankerModel(
        name="model1_minimal5",
        pool_fit_source=pool_fit_source,
        len_alpha=0.95,
        reg_lambda=best_reg,
        feature_names=list(MODEL1_FEATURES),
        weights={
            fn: round(float(w_final[j]), 6) for j, fn in enumerate(MODEL1_FEATURES)
        },
        cv_objective=round(best_cv_obj, 6),
        cv_metrics=best_cv_m,
        train_objective=float(train_m["objective"]),
        fold_weights=best_fws,
        grid_cv_scores=grid_rows,
    )


def fit_model2_cv(
    precomp: Sequence[UnitPrecomp],
    folds: Sequence[PassageFold],
    *,
    pool_fit_source: str = "v5_only",
    alpha_grid: Sequence[float] = LEN_ALPHA_GRID,
    reg_grid: Sequence[float] = LINEAR_REG_GRID,
) -> LinearRerankerModel:
    """Fit Model 2 (Full Scale-Normalized Linear + len_alpha) via 5-fold CV."""
    grid_rows: list[dict[str, Any]] = []
    best_cfg: (
        tuple[float, dict[str, float], list[dict[str, float]], float, float] | None
    ) = None

    for alpha in alpha_grid:
        for reg in reg_grid:
            cv_obj, cv_m, fws = _run_linear_cv_for_config(
                precomp,
                folds,
                MODEL2_FEATURES,
                len_alpha=alpha,
                reg_lambda=reg,
                n_passes=3,
            )
            grid_rows.append(
                {
                    "len_alpha": alpha,
                    "reg_lambda": reg,
                    "cv_objective": cv_obj,
                    **cv_m,
                }
            )
            if (
                best_cfg is None
                or cv_obj > best_cfg[0] + 1e-7
                or (abs(cv_obj - best_cfg[0]) <= 1e-7 and reg > best_cfg[4])
            ):
                best_cfg = (cv_obj, cv_m, fws, alpha, reg)

    assert best_cfg is not None
    best_cv_obj, best_cv_m, best_fws, best_alpha, best_reg = best_cfg

    mats = _build_feature_matrices(precomp, MODEL2_FEATURES, len_alpha=best_alpha)
    all_idx = list(range(len(precomp)))
    w_final, _ = fit_linear_reranker_coordinate(
        precomp,
        mats,
        MODEL2_FEATURES,
        all_idx,
        reg_lambda=best_reg,
        n_passes=4,
    )
    train_chosen = [int(np.argmax(mats[i] @ w_final)) for i in all_idx]
    train_m = evaluate_precomp_indices(precomp, train_chosen)

    return LinearRerankerModel(
        name="model2_full_norm",
        pool_fit_source=pool_fit_source,
        len_alpha=best_alpha,
        reg_lambda=best_reg,
        feature_names=list(MODEL2_FEATURES),
        weights={
            fn: round(float(w_final[j]), 6) for j, fn in enumerate(MODEL2_FEATURES)
        },
        cv_objective=round(best_cv_obj, 6),
        cv_metrics=best_cv_m,
        train_objective=float(train_m["objective"]),
        fold_weights=best_fws,
        grid_cv_scores=grid_rows,
    )


def build_weighted_pairs(
    precomp: Sequence[UnitPrecomp],
    mats: Sequence[np.ndarray],
    unit_indices: Sequence[int],
    *,
    stds: np.ndarray,
    min_quality_gap: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct standardized within-verse preference pairs weighted by ``|q_i - q_j|``.

    Pairs are normalized within each verse so every active verse contributes
    unit total weight ``1.0`` (matching standard logistic regression scaling
    ``sum_{v=1}^N L_v(theta) + (1 / (2*C)) * ||theta||_2^2``) regardless of
    candidate pool size.
    """
    diffs_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []

    for u_i in unit_indices:
        mat = mats[u_i]
        q = precomp[u_i].unit_quality
        n_c = len(q)
        if n_c < 2:
            continue
        # Vectorized pairwise quality gaps (i > j in quality)
        q_diff = q[:, None] - q[None, :]
        ii, jj = np.where(q_diff > min_quality_gap)
        if len(ii) == 0:
            continue
        gaps = q_diff[ii, jj]
        gap_sum = float(gaps.sum())
        if gap_sum <= 0.0:
            continue
        d_mat = (mat[ii] - mat[jj]) / stds[None, :]
        diffs_list.append(d_mat)
        weights_list.append(gaps / gap_sum)

    if not diffs_list:
        return np.zeros((0, mats[0].shape[1]), dtype=np.float64), np.zeros(
            0, dtype=np.float64
        )
    all_diffs = np.vstack(diffs_list)
    all_weights = np.concatenate(weights_list)
    return all_diffs, all_weights


def fit_pairwise_bradley_terry(
    pair_diffs: np.ndarray,
    pair_weights: np.ndarray,
    *,
    reg_c: float,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> tuple[np.ndarray, bool, float, int]:
    """Exact convex L2-regularized Bradley-Terry / pairwise logistic regression.

    Minimizes:
        ``sum_k w_k * log(1 + exp(-d_k^T theta)) + (1 / (2 * C)) * ||theta||_2^2``

    Solved via exact damped Newton-Raphson with Armijo backtracking line search.
    Because the objective is strictly convex for all ``C > 0``, Newton-Raphson
    converges quadratically to the unique global optimum.
    """
    if reg_c <= 0.0:
        raise ValueError("reg_c must be strictly positive")
    n_pairs, n_dim = pair_diffs.shape
    theta = np.zeros(n_dim, dtype=np.float64)
    if n_pairs == 0:
        return theta, True, 0.0, 0

    inv_c = 1.0 / reg_c
    eye = np.eye(n_dim, dtype=np.float64)

    def _loss(th: np.ndarray) -> float:
        z = pair_diffs @ th
        # Numerically stable softplus(-z) = log(1 + exp(-z))
        sp = np.logaddexp(0.0, -z)
        return float(np.dot(pair_weights, sp) + 0.5 * inv_c * np.dot(th, th))

    converged = False
    grad_inf = 0.0
    it_done = 0

    for it in range(1, max_iter + 1):
        it_done = it
        z = pair_diffs @ theta
        # Stable sigmoid: p_err = sigma(-z) = 1 / (1 + exp(z))
        p_err = np.where(
            z >= 0.0,
            np.exp(-z) / (1.0 + np.exp(-z)),
            1.0 / (1.0 + np.exp(z)),
        )
        p_ok = 1.0 - p_err
        grad = -(pair_diffs.T @ (pair_weights * p_err)) + inv_c * theta
        grad_inf = float(np.max(np.abs(grad)))
        if grad_inf < tol:
            converged = True
            break

        hess_w = pair_weights * p_err * p_ok
        hess = (pair_diffs.T * hess_w[None, :]) @ pair_diffs + inv_c * eye
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(hess + 1e-8 * eye, grad, rcond=None)[0]

        cur_loss = _loss(theta)
        slope = float(np.dot(grad, step))
        alpha_step = 1.0
        while alpha_step > 1e-12:
            cand_th = theta + alpha_step * step
            if _loss(cand_th) <= cur_loss + 1e-4 * alpha_step * slope:
                theta = cand_th
                break
            alpha_step *= 0.5
        else:
            theta = theta + alpha_step * step

    # Final gradient check
    z = pair_diffs @ theta
    p_err = np.where(
        z >= 0.0,
        np.exp(-z) / (1.0 + np.exp(-z)),
        1.0 / (1.0 + np.exp(z)),
    )
    grad = -(pair_diffs.T @ (pair_weights * p_err)) + inv_c * theta
    grad_inf = float(np.max(np.abs(grad)))
    if grad_inf < tol * 10.0:
        converged = True
    return theta, converged, grad_inf, it_done


def fit_model3_cv(
    precomp: Sequence[UnitPrecomp],
    folds: Sequence[PassageFold],
    *,
    pool_fit_source: str = "v5_only",
    c_grid: Sequence[float] = PAIRWISE_C_GRID,
    alpha_grid: Sequence[float] = LEN_ALPHA_GRID,
) -> PairwiseRankerModel:
    """Fit Model 3 (Pairwise L2-Regularized Bradley-Terry) via 5-fold grouped CV."""
    uid_to_idx = {up.unit_id: i for i, up in enumerate(precomp)}
    grid_rows: list[dict[str, Any]] = []
    best_cfg: (
        tuple[float, dict[str, float], list[dict[str, float]], float, float] | None
    ) = None

    for alpha in alpha_grid:
        mats = _build_feature_matrices(precomp, MODEL3_FEATURES, len_alpha=alpha)
        # Precompute per-fold standardized pairs once per alpha
        fold_pair_cache: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]] = []
        for fold in folds:
            tr_idx = [uid_to_idx[u] for u in fold.train_unit_ids if u in uid_to_idx]
            va_idx = [uid_to_idx[u] for u in fold.val_unit_ids if u in uid_to_idx]
            _, stds = _within_unit_feature_scales(mats, tr_idx)
            diffs, pws = build_weighted_pairs(precomp, mats, tr_idx, stds=stds)
            fold_pair_cache.append((va_idx, stds, diffs, pws))

        for reg_c in c_grid:
            oof_chosen = [0] * len(precomp)
            f_raw_weights: list[dict[str, float]] = []
            for va_idx, stds, diffs, pws in fold_pair_cache:
                theta_std, _, _, _ = fit_pairwise_bradley_terry(diffs, pws, reg_c=reg_c)
                w_raw = theta_std / stds
                f_raw_weights.append(
                    {
                        fn: round(float(w_raw[j]), 6)
                        for j, fn in enumerate(MODEL3_FEATURES)
                    }
                )
                for u_i in va_idx:
                    oof_chosen[u_i] = int(np.argmax(mats[u_i] @ w_raw))
            cv_m = evaluate_precomp_indices(precomp, oof_chosen)
            cv_obj = float(cv_m["objective"])
            grid_rows.append(
                {
                    "len_alpha": alpha,
                    "reg_c": reg_c,
                    "cv_objective": cv_obj,
                    **cv_m,
                }
            )
            # On ties, prefer smaller C (stronger L2 regularization)
            if (
                best_cfg is None
                or cv_obj > best_cfg[0] + 1e-7
                or (abs(cv_obj - best_cfg[0]) <= 1e-7 and reg_c < best_cfg[4])
            ):
                best_cfg = (cv_obj, cv_m, f_raw_weights, alpha, reg_c)

    assert best_cfg is not None
    best_cv_obj, best_cv_m, best_fws, best_alpha, best_c = best_cfg

    # Refit final Bradley-Terry weights on full NT Dev with CV-selected (alpha, C)
    mats = _build_feature_matrices(precomp, MODEL3_FEATURES, len_alpha=best_alpha)
    all_idx = list(range(len(precomp)))
    means, stds = _within_unit_feature_scales(mats, all_idx)
    diffs, pws = build_weighted_pairs(precomp, mats, all_idx, stds=stds)
    theta_std, conv, g_inf, iters = fit_pairwise_bradley_terry(diffs, pws, reg_c=best_c)
    w_raw = theta_std / stds

    return PairwiseRankerModel(
        name="model3_pairwise_bt",
        pool_fit_source=pool_fit_source,
        len_alpha=best_alpha,
        reg_c=best_c,
        feature_names=list(MODEL3_FEATURES),
        feature_means={
            fn: round(float(means[j]), 6) for j, fn in enumerate(MODEL3_FEATURES)
        },
        feature_stds={
            fn: round(float(stds[j]), 6) for j, fn in enumerate(MODEL3_FEATURES)
        },
        std_weights={
            fn: round(float(theta_std[j]), 6) for j, fn in enumerate(MODEL3_FEATURES)
        },
        raw_weights={
            fn: round(float(w_raw[j]), 6) for j, fn in enumerate(MODEL3_FEATURES)
        },
        cv_objective=round(best_cv_obj, 6),
        cv_metrics=best_cv_m,
        fold_raw_weights=best_fws,
        converged=conv,
        grad_inf_norm=float(g_inf),
        iterations=iters,
        pair_count=int(diffs.shape[0]),
        grid_cv_scores=grid_rows,
    )


# ---------------------------------------------------------------------------
# Full Multi-Split Evaluation (NT, P.Oxy., Fresh Blind Corpus, Proper Names)
# ---------------------------------------------------------------------------


def select_texts_for_pools(
    pools: Sequence[ChunkCandidatePool],
    scorer: Callable[[Mapping[str, float]], float],
) -> dict[tuple[str, int], str]:
    """Select top-1 candidate text for every chunk under ``scorer``."""
    selected: dict[tuple[str, int], str] = {}
    for pool in pools:
        if not pool.candidates:
            selected[(pool.unit_id, pool.chunk_idx)] = pool.selected_text
            continue
        best = max(pool.candidates, key=lambda c: scorer(c.derived_features))
        selected[(pool.unit_id, pool.chunk_idx)] = best.text
    return selected


def build_generated_units_from_chunk_selections(
    pools: Sequence[ChunkCandidatePool],
    chunk_texts: Mapping[tuple[str, int], str],
    coptic_units: Mapping[str, CopticUnit],
    inflector: GreekInflector,
    *,
    ccl_lexicon: CclLexicon | None = None,
    paradigm_inflector: GreekInflector | None = None,
    aligned_chunk_tokens: Mapping[tuple[str, int], Mapping[str, list[GeneratedToken]]]
    | None = None,
) -> dict[str, GeneratedUnit]:
    """Assemble ``GeneratedUnit`` objects matching ``decoder_v2`` token analysis."""
    by_unit: dict[str, list[ChunkCandidatePool]] = defaultdict(list)
    for pool in pools:
        by_unit[pool.unit_id].append(pool)

    p_inf = paradigm_inflector or inflector
    out: dict[str, GeneratedUnit] = {}
    for uid, u_pools in by_unit.items():
        u_pools.sort(key=lambda p: p.chunk_idx)
        c_unit = coptic_units[uid]
        seq_map = {m.seq: m for m in c_unit.morphemes}
        all_tokens: list[GeneratedToken] = []
        for pool in u_pools:
            txt = normalize_greek_target(
                chunk_texts.get((uid, pool.chunk_idx), pool.selected_text)
            )
            if not txt:
                continue
            pre_toks = (
                aligned_chunk_tokens.get((uid, pool.chunk_idx), {}).get(txt)
                if aligned_chunk_tokens is not None
                else None
            )
            if pre_toks is not None:
                ch_toks = pre_toks
            else:
                ch_ms = [seq_map[s] for s in pool.coptic_seqs if s in seq_map]
                if not ch_ms:
                    ch_ms = list(c_unit.morphemes)
                non_punct = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
                    pool.coptic_seqs
                )
                lmap = (
                    _build_loan_surface_to_meta(
                        ch_ms,
                        ccl_lexicon=ccl_lexicon,
                        paradigm_inflector=p_inf,
                        legacy=False,
                    )
                    if ccl_lexicon is not None
                    else None
                )
                ch_toks = analyze_greek_text_tokens(
                    txt,
                    inflector,
                    loan_surface_to_meta=lmap,
                    default_coptic_seqs=non_punct,
                )
            for tok in ch_toks:
                all_tokens.append(tok.model_copy(update={"seq": len(all_tokens)}))

        greek_text = " ".join(t.surface for t in all_tokens)
        out[uid] = GeneratedUnit(
            unit_id=uid,
            coptic_source_id=c_unit.source_id,
            coptic_text=c_unit.normalized_text,
            greek_text=greek_text,
            tokens=all_tokens,
        )
    return out


def evaluate_nt_generated(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    generated_by_id: Mapping[str, GeneratedUnit],
) -> dict[str, float]:
    """Compute exact ``benchmark.py`` NT metrics (matching ``knn_mt/run_eval.py``)."""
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
    chrf = compute_chrf_pp(refs, hyps)
    bleu = compute_bleu_4(refs, hyps)
    m = NtHoldoutMetrics(
        unit_count=len(pairs),
        coverage=round(non_empty / max(len(pairs), 1), 4),
        ordered_content_lemma_precision=cl_ord_p,
        ordered_content_lemma_recall=cl_ord_r,
        ordered_content_lemma_f1=cl_ord_f1,
        ordered_inflected_surface_f1=s_ord_f1,
        morph_accuracy_on_matched_lemmas=round(morph_ok / max(morph_checked, 1), 4),
        chrf_pp=chrf,
        bleu_4=bleu,
        content_lemma_precision=cp,
        content_lemma_recall=cr,
        content_lemma_f1=cf1,
        all_token_lemma_f1=af1,
        inflected_surface_f1=sf1,
        content_length_ratio=round(cl_pred / max(cl_gold, 1), 4),
        under_translated_count=under_translated,
    )
    obj = compute_selection_objective(cl_ord_f1, s_ord_f1, chrf)
    return {
        "ord_lem_f1": m.ordered_content_lemma_f1,
        "bag_lem_f1": m.content_lemma_f1,
        "ord_surf_f1": m.ordered_inflected_surface_f1,
        "morph_acc": m.morph_accuracy_on_matched_lemmas,
        "chrf_pp": m.chrf_pp,
        "bleu_4": m.bleu_4,
        "len_ratio": float(m.content_length_ratio or 0.0),
        "objective": round(obj, 6),
    }


def ensure_poxy_aligned_token_cache(
    *,
    pools_3way: Sequence[ChunkCandidatePool],
    thomas_units: Mapping[str, CopticUnit],
    clause_map: FragmentClauseMap,
    cache_path: Path,
    decoder: NeuralKoineDecoder | None,
    model_v5_dir: Path,
    device: str = "cpu",
) -> tuple[
    dict[tuple[str, int], dict[str, list[GeneratedToken]]],
    NeuralKoineDecoder | None,
]:
    """Align partial-span P.Oxy. chunk candidates with v5 cross-attention & cache."""
    # Identify partial-span chunks (where a P.Oxy. span covers only part of a chunk)
    by_unit: dict[str, list[ChunkCandidatePool]] = defaultdict(list)
    for pool in pools_3way:
        by_unit[pool.unit_id].append(pool)

    partial_chunks: set[tuple[str, int]] = set()
    for span in clause_map.spans:
        seq_set = set(range(span.coptic_start, span.coptic_end))
        if not seq_set:
            continue
        for pool in by_unit.get(span.unit_id, []):
            ch_set = set(pool.coptic_seqs)
            if (ch_set & seq_set) and not (ch_set <= seq_set):
                partial_chunks.add((span.unit_id, pool.chunk_idx))

    cached_map: dict[tuple[str, int], dict[str, list[GeneratedToken]]] = {}
    if cache_path.exists():
        raw_obj = json.loads(cache_path.read_text(encoding="utf-8"))
        for k_str, txt_map in raw_obj.items():
            uid, ci_s = k_str.rsplit("::", 1)
            key = (uid, int(ci_s))
            cached_map[key] = {
                txt: [GeneratedToken.model_validate(t) for t in toks]
                for txt, toks in txt_map.items()
            }

    # Check if every candidate in every partial chunk is already cached
    missing_by_chunk: dict[tuple[str, int], list[str]] = {}
    pool_by_key = {(p.unit_id, p.chunk_idx): p for p in pools_3way}
    for key in sorted(partial_chunks):
        pool = pool_by_key.get(key)
        if pool is None:
            continue
        have = cached_map.get(key, {})
        missing = [c.text for c in pool.candidates if c.text and c.text not in have]
        if (
            pool.selected_text
            and pool.selected_text not in have
            and pool.selected_text not in missing
        ):
            missing.append(pool.selected_text)
        if missing:
            missing_by_chunk[key] = list(dict.fromkeys(missing))

    if not missing_by_chunk:
        return cached_map, decoder

    if decoder is None:
        decoder = NeuralKoineDecoder.from_model_dir(
            model_v5_dir, device=device, enable_s4=False
        )

    tok = bind_legacy_inference(decoder._inference_generation != "v5")
    try:
        for key, missing_txts in missing_by_chunk.items():
            uid, _ci = key
            pool = pool_by_key[key]
            c_unit = thomas_units[uid]
            seq_map = {m.seq: m for m in c_unit.morphemes}
            ch_ms = [seq_map[s] for s in pool.coptic_seqs if s in seq_map]
            lmap = _build_loan_surface_to_meta(
                ch_ms,
                ccl_lexicon=decoder.ccl_lexicon,
                paradigm_inflector=decoder.paradigm_inflector,
                legacy=decoder._inference_generation != "v5",
            )
            scands = [ScoredCandidate(text=t, stage="pool") for t in missing_txts]
            aligned = _align_chunk_candidates_with_decoder(
                decoder, ch_ms, scands, loan_surface_to_meta=lmap
            )
            cached_map.setdefault(key, {}).update(aligned)
    finally:
        reset_legacy_inference(tok)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        f"{uid}::{ci}": {
            txt: [t.model_dump(mode="json") for t in toks]
            for txt, toks in sorted(tmap.items())
        }
        for (uid, ci), tmap in sorted(cached_map.items())
    }
    cache_path.write_text(
        json.dumps(serializable, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return cached_map, decoder


@dataclass
class PoxyEvalContext:
    """Preloaded P.Oxy. reference corpus, clause map, and attested lemmatizer."""

    clause_map: FragmentClauseMap
    frag_corpus: FragmentCorpus
    frag_by_id: dict[str, Any]
    thomas_units: dict[str, CopticUnit]
    lemmatiser: _AttestedGreekLemmatiser


def load_poxy_eval_context(repo_root: Path) -> PoxyEvalContext:
    clause_map = FragmentClauseMap.model_validate(
        json.loads((repo_root / FRAGMENT_CLAUSE_MAP_REL).read_text(encoding="utf-8"))
    )
    frag_corpus = load_fragment_corpus(resolve_fragments_corpus_path(repo_root))
    frag_by_id = {t.id: t for t in frag_corpus.transcriptions}
    thomas = load_thomas_corpus(resolve_thomas_path(repo_root))
    thomas_units = {u.unit_id: u for u in thomas.units}
    split = load_nt_split(resolve_nt_split_path(repo_root))
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    downloads = repo_root / "data" / "downloads"
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads / "lxx-swete",
    )
    return PoxyEvalContext(
        clause_map=clause_map,
        frag_corpus=frag_corpus,
        frag_by_id=frag_by_id,
        thomas_units=thomas_units,
        lemmatiser=lemmatiser,
    )


def evaluate_poxy_generated(
    ctx: PoxyEvalContext,
    generated_by_id: Mapping[str, GeneratedUnit],
) -> dict[str, dict[str, float]]:
    """Evaluate ``generated_by_id`` across all 5 P.Oxy. strata."""
    conv_rows: list[dict[str, Any]] = []
    conv_spans: list[FragmentClauseSpan] = []
    ns_rows: list[dict[str, Any]] = []
    ns_spans: list[FragmentClauseSpan] = []
    syn_rows: list[dict[str, Any]] = []
    syn_spans: list[FragmentClauseSpan] = []
    div_rows: list[dict[str, Any]] = []
    div_spans: list[FragmentClauseSpan] = []

    for span in ctx.clause_map.spans:
        c_unit = ctx.thomas_units[span.unit_id]
        gen = generated_by_id[span.unit_id]
        seq_set = set(range(span.coptic_start, span.coptic_end))
        span_tokens = (
            [t for t in gen.tokens if set(t.coptic_seqs) & seq_set] if seq_set else []
        )
        c_slice_ms = c_unit.morphemes[span.coptic_start : span.coptic_end]
        greek_loans = [
            (m.seq, m.lemma or m.norm)
            for m in c_slice_ms
            if m.lang == "Greek" and m.pos in _CONTENT_COPTIC_POS
        ]
        tx = ctx.frag_by_id[span.transcription_id]
        counts, _summary = score_fragment_span_lacuna_aware(
            span=span,
            frag_words=tx.words,
            pred_tokens=span_tokens,
            lemmatiser=ctx.lemmatiser,
            greek_loan_morphemes=greek_loans,
        )
        if span.divergent_witness:
            div_rows.append(counts)
            div_spans.append(span)
        else:
            conv_rows.append(counts)
            conv_spans.append(span)
            if span.unit_id in NON_SYNOPTIC_POXY_THOMAS_UNITS:
                ns_rows.append(counts)
                ns_spans.append(span)
            else:
                syn_rows.append(counts)
                syn_spans.append(span)

    def _pack(
        rows: list[dict[str, Any]], spans: list[FragmentClauseSpan]
    ) -> dict[str, float]:
        agg = _aggregate_frag_stratum(rows, spans)
        return {
            "span_count": float(agg.span_count),
            "ord_lem_f1": agg.surviving_only_ordered_content_lemma_f1,
            "ord_lem_r": agg.surviving_only_ordered_content_lemma_recall,
            "clear_char_f1": agg.clear_surviving_char_f1_itacism,
            "loan_ret": float(agg.loanword_exact_match_rate or 0.0),
        }

    return {
        "convergent": _pack(conv_rows, conv_spans),
        "non_synoptic": _pack(ns_rows, ns_spans),
        "synoptic": _pack(syn_rows, syn_spans),
        "divergent": _pack(div_rows, div_spans),
        "overall": _pack(conv_rows + div_rows, conv_spans + div_spans),
    }


def evaluate_poxy_pool_oracle(
    ctx: PoxyEvalContext,
    pools: Sequence[ChunkCandidatePool],
    inflector: GreekInflector,
    *,
    ccl_lexicon: CclLexicon | None = None,
    aligned_chunk_tokens: Mapping[tuple[str, int], Mapping[str, list[GeneratedToken]]]
    | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-span P.Oxy. oracle upper bound across candidate pool."""
    by_unit: dict[str, list[ChunkCandidatePool]] = defaultdict(list)
    for pool in pools:
        by_unit[pool.unit_id].append(pool)
    for u_pools in by_unit.values():
        u_pools.sort(key=lambda p: p.chunk_idx)

    # Pre-analyze every candidate on P.Oxy. chunks
    cand_toks: dict[tuple[str, int], dict[str, list[GeneratedToken]]] = {}
    poxy_uids = {sp.unit_id for sp in ctx.clause_map.spans}
    for uid in sorted(poxy_uids):
        c_unit = ctx.thomas_units[uid]
        seq_map = {m.seq: m for m in c_unit.morphemes}
        for pool in by_unit.get(uid, []):
            key = (uid, pool.chunk_idx)
            pre = aligned_chunk_tokens.get(key, {}) if aligned_chunk_tokens else {}
            ch_ms = [seq_map[s] for s in pool.coptic_seqs if s in seq_map]
            non_punct = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
                pool.coptic_seqs
            )
            lmap = (
                _build_loan_surface_to_meta(
                    ch_ms,
                    ccl_lexicon=ccl_lexicon,
                    paradigm_inflector=inflector,
                    legacy=False,
                )
                if ccl_lexicon is not None
                else None
            )
            tmap: dict[str, list[GeneratedToken]] = {}
            for c in pool.candidates:
                if c.text in pre:
                    tmap[c.text] = pre[c.text]
                else:
                    tmap[c.text] = analyze_greek_text_tokens(
                        c.text,
                        inflector,
                        loan_surface_to_meta=lmap,
                        default_coptic_seqs=non_punct,
                    )
            cand_toks[key] = tmap

    conv_rows: list[dict[str, Any]] = []
    conv_spans: list[FragmentClauseSpan] = []
    ns_rows: list[dict[str, Any]] = []
    ns_spans: list[FragmentClauseSpan] = []
    syn_rows: list[dict[str, Any]] = []
    syn_spans: list[FragmentClauseSpan] = []
    div_rows: list[dict[str, Any]] = []
    div_spans: list[FragmentClauseSpan] = []

    for span in ctx.clause_map.spans:
        c_unit = ctx.thomas_units[span.unit_id]
        seq_set = set(range(span.coptic_start, span.coptic_end))
        ov_pools = [
            p for p in by_unit.get(span.unit_id, []) if set(p.coptic_seqs) & seq_set
        ]
        c_slice_ms = c_unit.morphemes[span.coptic_start : span.coptic_end]
        greek_loans = [
            (m.seq, m.lemma or m.norm)
            for m in c_slice_ms
            if m.lang == "Greek" and m.pos in _CONTENT_COPTIC_POS
        ]
        tx = ctx.frag_by_id[span.transcription_id]

        def _score_counts(
            toks: list[GeneratedToken],
            *,
            _span: FragmentClauseSpan = span,
            _words: list[FragmentWord] = tx.words,
            _loans: list[tuple[int, str]] = greek_loans,
        ) -> dict[str, Any]:
            cnts, _ = score_fragment_span_lacuna_aware(
                span=_span,
                frag_words=_words,
                pred_tokens=toks,
                lemmatiser=ctx.lemmatiser,
                greek_loan_morphemes=_loans,
            )
            return cnts

        # Coordinate ascent across overlapping chunks (typically 1 chunk per span)
        chosen_txts = [p.selected_text for p in ov_pools]
        for _pass in range(2):
            for pos_i, pool in enumerate(ov_pools):
                best_key: tuple[float, float, float] | None = None
                best_txt = chosen_txts[pos_i]
                for c in pool.candidates:
                    trial = list(chosen_txts)
                    trial[pos_i] = c.text
                    toks: list[GeneratedToken] = []
                    for p_j, t_j in zip(ov_pools, trial, strict=True):
                        c_t = cand_toks[(span.unit_id, p_j.chunk_idx)].get(t_j, [])
                        toks.extend(t for t in c_t if set(t.coptic_seqs) & seq_set)
                    cnts = _score_counts(toks)
                    _, _, f1 = _prf(
                        int(cnts["so_ord_matched"]),
                        int(cnts["so_pred"]),
                        int(cnts["so_gold"]),
                    )
                    _, _, cf1 = _prf(
                        int(cnts["clr_m"]),
                        int(cnts["clr_pa"]),
                        int(cnts["clr_tot"]),
                    )
                    k_val = (f1, cf1, float(c.raw_total_score))
                    if best_key is None or k_val > best_key:
                        best_key = k_val
                        best_txt = c.text
                chosen_txts[pos_i] = best_txt

        toks_final: list[GeneratedToken] = []
        for p_j, t_j in zip(ov_pools, chosen_txts, strict=True):
            c_t = cand_toks[(span.unit_id, p_j.chunk_idx)].get(t_j, [])
            toks_final.extend(t for t in c_t if set(t.coptic_seqs) & seq_set)
        counts = _score_counts(toks_final)
        if span.divergent_witness:
            div_rows.append(counts)
            div_spans.append(span)
        else:
            conv_rows.append(counts)
            conv_spans.append(span)
            if span.unit_id in NON_SYNOPTIC_POXY_THOMAS_UNITS:
                ns_rows.append(counts)
                ns_spans.append(span)
            else:
                syn_rows.append(counts)
                syn_spans.append(span)

    def _pack(
        rows: list[dict[str, Any]], spans: list[FragmentClauseSpan]
    ) -> dict[str, float]:
        agg = _aggregate_frag_stratum(rows, spans)
        return {
            "span_count": float(agg.span_count),
            "ord_lem_f1": agg.surviving_only_ordered_content_lemma_f1,
            "clear_char_f1": agg.clear_surviving_char_f1_itacism,
        }

    return {
        "convergent": _pack(conv_rows, conv_spans),
        "non_synoptic": _pack(ns_rows, ns_spans),
        "synoptic": _pack(syn_rows, syn_spans),
        "divergent": _pack(div_rows, div_spans),
        "overall": _pack(conv_rows + div_rows, conv_spans + div_spans),
    }


def evaluate_blind_generated(
    dataset: BlindCorpusDataset,
    generated_by_id: Mapping[str, GeneratedUnit],
    *,
    inflector: GreekInflector,
    critic: KoineAgreementCritic,
) -> dict[str, dict[str, float]]:
    """Evaluate Fresh Blind Corpus overall, Tier 1 (strict unseen), and Tier 2."""
    rows: list[tuple[BlindCorpusItem, GeneratedUnit]] = [
        (item, generated_by_id[item.unit_id])
        for item in dataset.items
        if item.unit_id in generated_by_id
    ]
    t1_rows = [pair for pair in rows if pair[0].tier == TIER_STRICT_BITEXT]
    t2_rows = [pair for pair in rows if pair[0].tier != TIER_STRICT_BITEXT]

    def _pack(sub: list[tuple[BlindCorpusItem, GeneratedUnit]]) -> dict[str, float]:
        m: BlindEvalMetrics = _score_blind_subset(
            sub, analyzer=inflector, critic=critic
        )
        obj = compute_selection_objective(
            m.ordered_content_lemma_f1,
            m.ordered_inflected_surface_f1,
            m.chrf_pp,
        )
        return {
            "unit_count": float(m.unit_count),
            "ord_lem_f1": m.ordered_content_lemma_f1,
            "ord_surf_f1": m.ordered_inflected_surface_f1,
            "morph_acc": m.morph_accuracy_on_matched_lemmas,
            "chrf_pp": m.chrf_pp,
            "bleu_4": m.bleu_4,
            "len_ratio": m.content_length_ratio,
            "agree_viol": m.agreement_violation_rate,
            "objective": round(obj, 6),
        }

    return {
        "overall": _pack(rows),
        "tier1": _pack(t1_rows),
        "tier2": _pack(t2_rows),
    }


def evaluate_blind_pool_oracle(
    dataset: BlindCorpusDataset,
    pools: Sequence[ChunkCandidatePool],
    *,
    inflector: GreekInflector,
    critic: KoineAgreementCritic,
) -> dict[str, dict[str, float]]:
    """Compute per-unit oracle upper bound over ``candidates_blind.jsonl``."""
    item_by_id = {it.unit_id: it for it in dataset.items}
    oracle_gen: dict[str, GeneratedUnit] = {}
    for pool in pools:
        item = item_by_id[pool.unit_id]
        best_gen: GeneratedUnit | None = None
        best_key: tuple[float, float, float] | None = None
        for cand in pool.candidates:
            toks = analyze_greek_text_tokens(
                cand.text, inflector, default_coptic_seqs=pool.coptic_seqs
            )
            gu = GeneratedUnit(
                unit_id=pool.unit_id,
                coptic_source_id=item.coptic_unit.source_id,
                coptic_text=item.coptic_unit.normalized_text,
                greek_text=" ".join(t.surface for t in toks),
                tokens=toks,
            )
            m = _score_blind_subset([(item, gu)], analyzer=inflector, critic=critic)
            obj = compute_selection_objective(
                m.ordered_content_lemma_f1,
                m.ordered_inflected_surface_f1,
                m.chrf_pp,
            )
            k = (m.ordered_content_lemma_f1, obj, float(cand.raw_total_score))
            if best_key is None or k > best_key:
                best_key = k
                best_gen = gu
        assert best_gen is not None
        oracle_gen[pool.unit_id] = best_gen
    return evaluate_blind_generated(
        dataset, oracle_gen, inflector=inflector, critic=critic
    )


# ---------------------------------------------------------------------------
# LOFO & Single-Feature Ablation Suite
# ---------------------------------------------------------------------------


def run_lofo_and_single_feature_ablation(
    *,
    v5_weights: RerankWeights,
    nt_dev_precomp: Sequence[UnitPrecomp],
    nt_holdout_precomp: Sequence[UnitPrecomp],
    thomas_pools_v5: Sequence[ChunkCandidatePool],
    poxy_ctx: PoxyEvalContext,
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon | None = None,
    aligned_poxy_tokens: Mapping[tuple[str, int], Mapping[str, list[GeneratedToken]]]
    | None = None,
) -> list[AblationRow]:
    """Run complete LOFO ablation, neg_pen_fixed check, and single-feature sweeps."""
    # Filter Thomas pools to the 20 P.Oxy. units for fast P.Oxy. ablation
    poxy_uids = {sp.unit_id for sp in poxy_ctx.clause_map.spans}
    poxy_pools = [p for p in thomas_pools_v5 if p.unit_id in poxy_uids]

    def _eval_scorer(
        scorer: Callable[[Mapping[str, float]], float],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        dev_c = [
            max(
                range(len(up.pool.candidates)),
                key=lambda i: scorer(up.pool.candidates[i].derived_features),
            )
            for up in nt_dev_precomp
        ]
        hold_c = [
            max(
                range(len(up.pool.candidates)),
                key=lambda i: scorer(up.pool.candidates[i].derived_features),
            )
            for up in nt_holdout_precomp
        ]
        dev_m = evaluate_precomp_indices(nt_dev_precomp, dev_c)
        hold_m = evaluate_precomp_indices(nt_holdout_precomp, hold_c)

        ch_txts = select_texts_for_pools(poxy_pools, scorer)
        gen_poxy = build_generated_units_from_chunk_selections(
            poxy_pools,
            ch_txts,
            poxy_ctx.thomas_units,
            inflector,
            ccl_lexicon=ccl_lexicon,
            aligned_chunk_tokens=aligned_poxy_tokens,
        )
        poxy_m = evaluate_poxy_generated(poxy_ctx, gen_poxy)["convergent"]
        return dev_m, hold_m, poxy_m

    def _delta(cur: Mapping[str, float], base: Mapping[str, float]) -> dict[str, float]:
        return {k: round(cur[k] - base[k], 6) for k in cur if k in base}

    base_dev, base_hold, base_poxy = _eval_scorer(
        lambda d: score_frozen_v5(d, v5_weights)
    )
    rows: list[AblationRow] = [
        AblationRow(
            name="frozen_v5_baseline",
            category="baseline",
            nt_dev=base_dev,
            nt_dev_delta=_delta(base_dev, base_dev),
            nt_holdout=base_hold,
            nt_holdout_delta=_delta(base_hold, base_hold),
            poxy_conv=base_poxy,
            poxy_conv_delta=_delta(base_poxy, base_poxy),
        )
    ]

    # Horner ⲛⲛⲉ+noun false ANEGOPT fix alone (before/after comparison)
    d_fix, h_fix, p_fix = _eval_scorer(
        lambda d: score_frozen_v5(d, v5_weights, use_fixed_neg=True)
    )
    rows.append(
        AblationRow(
            name="frozen_v5_neg_pen_fixed",
            category="bug_fix",
            nt_dev=d_fix,
            nt_dev_delta=_delta(d_fix, base_dev),
            nt_holdout=h_fix,
            nt_holdout_delta=_delta(h_fix, base_hold),
            poxy_conv=p_fix,
            poxy_conv_delta=_delta(p_fix, base_poxy),
        )
    )

    # Leave-One-Feature-Out (zeroing each frozen v5 weight one at a time)
    for feat in LOFO_FEATURES:
        d_m, h_m, p_m = _eval_scorer(
            lambda d, f_name=feat: score_frozen_v5(d, v5_weights, zero_feature=f_name)
        )
        rows.append(
            AblationRow(
                name=f"{feat}=0",
                category="lofo",
                nt_dev=d_m,
                nt_dev_delta=_delta(d_m, base_dev),
                nt_holdout=h_m,
                nt_holdout_delta=_delta(h_m, base_hold),
                poxy_conv=p_m,
                poxy_conv_delta=_delta(p_m, base_poxy),
            )
        )

    # Single-feature baselines
    for s_name, s_fn in [
        ("fwd_n_only", lambda d: float(d["fwd_n"])),
        ("lm_n_only", lambda d: float(d["lm_n"])),
        ("rev_n_only", lambda d: float(d["rev_n"])),
    ]:
        d_m, h_m, p_m = _eval_scorer(s_fn)
        rows.append(
            AblationRow(
                name=s_name,
                category="single_feature",
                nt_dev=d_m,
                nt_dev_delta=_delta(d_m, base_dev),
                nt_holdout=h_m,
                nt_holdout_delta=_delta(h_m, base_hold),
                poxy_conv=p_m,
                poxy_conv_delta=_delta(p_m, base_poxy),
            )
        )

    # Length-alpha sweep on pure fwd_raw / bpe_len^alpha
    for alpha in LEN_ALPHA_GRID:
        tag = _alpha_tag(alpha)
        d_m, h_m, p_m = _eval_scorer(lambda d, k=f"fwd_alpha_{tag}": float(d[k]))
        rows.append(
            AblationRow(
                name=f"fwd_alpha={alpha:.2f}",
                category="alpha_sweep",
                nt_dev=d_m,
                nt_dev_delta=_delta(d_m, base_dev),
                nt_holdout=h_m,
                nt_holdout_delta=_delta(h_m, base_hold),
                poxy_conv=p_m,
                poxy_conv_delta=_delta(p_m, base_poxy),
            )
        )

    # fwd_n + w_lm * lm_n sweep
    for w_lm in LM_SWEEP_GRID:
        d_m, h_m, p_m = _eval_scorer(
            lambda d, wl=w_lm: float(d["fwd_n"]) + wl * float(d["lm_n"])
        )
        rows.append(
            AblationRow(
                name=f"fwd_n+{w_lm:.1f}*lm_n",
                category="fwd_lm_sweep",
                nt_dev=d_m,
                nt_dev_delta=_delta(d_m, base_dev),
                nt_holdout=h_m,
                nt_holdout_delta=_delta(h_m, base_hold),
                poxy_conv=p_m,
                poxy_conv_delta=_delta(p_m, base_poxy),
            )
        )

    return rows


# ---------------------------------------------------------------------------
# Residual Failure Inspection & Markdown Report Generation
# ---------------------------------------------------------------------------


def inspect_thomas_residuals_and_names(
    thomas_units_list: Sequence[CopticUnit],
    generated_by_id: Mapping[str, GeneratedUnit],
    baseline_by_id: Mapping[str, GeneratedUnit],
) -> dict[str, Any]:
    """Audit proper names (all 115 sayings) and the 6 documented residual sayings."""
    pn_audit: ProperNameAudit = audit_thomas_proper_names(
        thomas_units_list, generated_by_id
    )
    residuals: dict[str, dict[str, Any]] = {}
    for uid in DOCUMENTED_RESIDUAL_THOMAS_UNITS:
        cur_txt = generated_by_id[uid].greek_text
        base_txt = baseline_by_id[uid].greek_text
        residuals[uid] = {
            "changed": cur_txt != base_txt,
            "baseline_v5": base_txt,
            "calibrated": cur_txt,
        }
    return {
        "proper_name_audit": pn_audit.model_dump(),
        "residual_sayings": residuals,
    }


def _fmt_delta(v: float) -> str:
    return f"{v:+.4f}"


def render_ablation_report_md(summary: Mapping[str, Any]) -> str:
    """Render concise, publication-grade Wave 2D markdown report."""
    lines: list[str] = [
        "# Wave 2D: Reranker Ablation & CV-Regularized Calibration Report",
        "",
        (
            "- **Zero-Leakage Protocol**: ALL feature selection, weight fitting, and "
            "regularization tuning performed **strictly on NT Dev (51 verses)** via "
            "**5-fold book/passage-grouped CV** (zero exposure to NT Holdout, P.Oxy., "
            "Thomas, or Blind Corpus during calibration)."
        ),
        (
            "- **Selection Objective**: "
            "`J = 0.45 * ord_lem_f1 + 0.30 * ord_surf_f1 + 0.25 * chrf_pp`"
        ),
        (
            "- **Non-Invasive**: `decoder_v2.py` and "
            "`data/mappings/model-v5/rerank-weights.json` untouched."
        ),
        "",
        "## 1. 5-Fold Passage-Grouped CV Splits (NT Dev 51 Verses)",
        "",
        "| Fold | Book.Chapter | Verse Range | Val Verses | Train Verses |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for f in summary["cv_folds"]:
        lines.append(
            f"| {f['fold_idx']} | `{f['book_chapter']}` | `{f['verse_range']}` | "
            f"{len(f['val_unit_ids'])} | {len(f['train_unit_ids'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Horner `ⲛⲛⲉ+noun` False `ANEGOPT` Negation Fix Audit",
            "",
            (
                "- Chunks with false `ANEGOPT` (`ⲛⲛⲉ+bare_N`) corrected: "
                f"`{summary['false_anegopt_chunks']}`"
            ),
            "",
            "## 3. Leave-One-Feature-Out (LOFO) & Single-Feature Ablation (`v5` Pool)",
            "",
            (
                "> **Reading the LOFO delta (`Ablated − Frozen v5`)**: a **positive** "
                "delta when setting a feature to `0` means that frozen `model-v5` "
                "weight actively **HURTS** accuracy; a **negative** delta means that "
                "weight **HELPS**."
            ),
            (
                "> NT Holdout & P.Oxy. Convergent are reported strictly as "
                "out-of-sample diagnostics."
            ),
            "",
            (
                "| Experiment | Category | NT Dev Ord F1 (Δ) | NT Dev Surf F1 (Δ) | "
                "NT Dev chrF++ (Δ) | NT Dev J (Δ) | NT Holdout Ord F1 (Δ) | "
                "NT Holdout J (Δ) | P.Oxy. Conv Ord F1 (Δ) | P.Oxy. Clear Char (Δ) |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["ablation_rows"]:
        nd = row["nt_dev"]
        nd_d = row["nt_dev_delta"]
        nh = row["nt_holdout"]
        nh_d = row["nt_holdout_delta"]
        px = row["poxy_conv"]
        px_d = row["poxy_conv_delta"]
        lines.append(
            f"| `{row['name']}` | {row['category']} "
            f"| {nd['ord_lem_f1']:.4f} ({_fmt_delta(nd_d['ord_lem_f1'])}) "
            f"| {nd['ord_surf_f1']:.4f} ({_fmt_delta(nd_d['ord_surf_f1'])}) "
            f"| {nd['chrf_pp']:.4f} ({_fmt_delta(nd_d['chrf_pp'])}) "
            f"| {nd['objective']:.4f} ({_fmt_delta(nd_d['objective'])}) "
            f"| {nh['ord_lem_f1']:.4f} ({_fmt_delta(nh_d['ord_lem_f1'])}) "
            f"| {nh['objective']:.4f} ({_fmt_delta(nh_d['objective'])}) "
            f"| {px['ord_lem_f1']:.4f} ({_fmt_delta(px_d['ord_lem_f1'])}) "
            f"| {px['clear_char_f1']:.4f} ({_fmt_delta(px_d['clear_char_f1'])}) |"
        )

    lines.extend(
        [
            "",
            "## 4. Calibrated Models & Learned Weights (5-Fold Grouped CV, NT Dev 51)",
            "",
        ]
    )
    for key, label in [
        ("model1_v5", "Model 1 — Minimal 5-Weight Linear (NT Dev `v5`-only)"),
        ("model2_v5", "Model 2 — Full Scale-Normalized Linear (NT Dev `v5`-only)"),
        ("model3_v5", "Model 3 — Pairwise Bradley-Terry Logistic (NT Dev `v5`-only)"),
        ("model1_3way", "Model 1 (3-Way) — Minimal 5-Weight Linear (NT Dev 3-way)"),
        (
            "model2_3way",
            "Model 2 (3-Way) — Full Scale-Normalized Linear (NT Dev 3-way)",
        ),
        ("model3_3way", "Model 3 (3-Way) — Pairwise Bradley-Terry (NT Dev 3-way)"),
    ]:
        m = summary["models"].get(key)
        if not m:
            continue
        w_dict = m.get("raw_weights") or m.get("weights") or {}
        reg_str = (
            f"`C={m['reg_c']}` (converged={m['converged']}, "
            f"iters={m['iterations']}, pairs={m['pair_count']})"
            if "reg_c" in m
            else f"`reg_lambda={m['reg_lambda']}`"
        )
        cvm = m["cv_metrics"]
        lines.append(f"### {label}")
        lines.append(f"- **CV Hyperparams**: `len_alpha={m['len_alpha']}`, {reg_str}")
        lines.append(
            f"- **NT Dev 5-Fold OOF CV**: Ord Lem F1=`{cvm['ord_lem_f1']:.4f}`, "
            f"Ord Surf F1=`{cvm['ord_surf_f1']:.4f}`, chrF++=`{cvm['chrf_pp']:.4f}`, "
            f"J=`{cvm['objective']:.4f}`, LenRatio=`{cvm['len_ratio']:.4f}`"
        )
        w_str = ", ".join(f"`{k}={v:+.4f}`" for k, v in w_dict.items())
        lines.append(f"- **Learned Weights**: {w_str}")
        if "std_weights" in m:
            sw_str = ", ".join(f"`{k}={v:+.4f}`" for k, v in m["std_weights"].items())
            lines.append(f"- **Standardized Weights (effect size per 1-SD)**: {sw_str}")
        lines.append("")

    # Main out-of-sample evaluation tables
    nt_poxy_hdr = (
        "| System | NT Dev OOF Ord F1 / Surf / chrF++ / J | "
        "NT Holdout Ord F1 / Surf / chrF++ / Morph / J | "
        "P.Oxy. Conv Ord F1 / Clear | P.Oxy. Non-Syn Ord F1 / Clear | "
        "P.Oxy. Overall Ord F1 |"
    )
    lines.extend(
        [
            "## 5. Strictly Out-of-Sample Evaluation Across All Pools & Benchmarks",
            "",
            "### 5a. `v5`-Only Pool (NT Dev OOF CV, NT Holdout 41, P.Oxy. 29 Spans)",
            "",
            nt_poxy_hdr,
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for sys_name, ev in summary["eval_v5_pool"].items():
        d = ev["nt_dev_oof"]
        h = ev["nt_holdout"]
        pc = ev["poxy"]["convergent"]
        pn = ev["poxy"]["non_synoptic"]
        po = ev["poxy"]["overall"]
        d_s = (
            f"{d['ord_lem_f1']:.4f} / {d['ord_surf_f1']:.4f} / "
            f"{d['chrf_pp']:.4f} / **{d['objective']:.4f}**"
        )
        h_s = (
            f"{h['ord_lem_f1']:.4f} / {h['ord_surf_f1']:.4f} / "
            f"{h['chrf_pp']:.4f} / {h.get('morph_acc', 0.0):.4f} / "
            f"**{h['objective']:.4f}**"
        )
        lines.append(
            f"| `{sys_name}` | {d_s} | {h_s} "
            f"| {pc['ord_lem_f1']:.4f} / {pc['clear_char_f1']:.4f} "
            f"| {pn['ord_lem_f1']:.4f} / {pn['clear_char_f1']:.4f} "
            f"| {po['ord_lem_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 5b. 3-Way Pool (`v5 + kNN-MT + PBSMT`) — NT Dev OOF, Holdout, P.Oxy.",
            "",
            nt_poxy_hdr,
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for sys_name, ev in summary["eval_3way_pool"].items():
        d = ev["nt_dev_oof"]
        h = ev["nt_holdout"]
        pc = ev["poxy"]["convergent"]
        pn = ev["poxy"]["non_synoptic"]
        po = ev["poxy"]["overall"]
        d_s = (
            f"{d['ord_lem_f1']:.4f} / {d['ord_surf_f1']:.4f} / "
            f"{d['chrf_pp']:.4f} / **{d['objective']:.4f}**"
        )
        h_s = (
            f"{h['ord_lem_f1']:.4f} / {h['ord_surf_f1']:.4f} / "
            f"{h['chrf_pp']:.4f} / {h.get('morph_acc', 0.0):.4f} / "
            f"**{h['objective']:.4f}**"
        )
        lines.append(
            f"| `{sys_name}` | {d_s} | {h_s} "
            f"| {pc['ord_lem_f1']:.4f} / {pc['clear_char_f1']:.4f} "
            f"| {pn['ord_lem_f1']:.4f} / {pn['clear_char_f1']:.4f} "
            f"| {po['ord_lem_f1']:.4f} |"
        )

    blind_hdr = (
        "| System | Overall (115) Ord F1 / Surf / chrF++ / Morph / LenR / AgreeV / J | "
        "Tier 1 (46) Ord F1 / Surf / chrF++ / Morph / LenR / J | "
        "Tier 2 (69) Ord F1 / Surf / chrF++ / J |"
    )
    lines.extend(
        [
            "",
            "### 5c. Fresh Blind Corpus (`candidates_blind.jsonl`, n=115, Tier 1=46)",
            "",
            blind_hdr,
            "| --- | --- | --- | --- |",
        ]
    )
    for sys_name, ev in summary["eval_blind_pool"].items():
        ov = ev["overall"]
        t1 = ev["tier1"]
        t2 = ev["tier2"]
        ov_s = (
            f"{ov['ord_lem_f1']:.4f} / {ov['ord_surf_f1']:.4f} / "
            f"{ov['chrf_pp']:.4f} / {ov['morph_acc']:.4f} / {ov['len_ratio']:.3f} / "
            f"{ov['agree_viol']:.3f} / **{ov['objective']:.4f}**"
        )
        t1_s = (
            f"{t1['ord_lem_f1']:.4f} / {t1['ord_surf_f1']:.4f} / "
            f"{t1['chrf_pp']:.4f} / {t1['morph_acc']:.4f} / {t1['len_ratio']:.3f} / "
            f"**{t1['objective']:.4f}**"
        )
        t2_s = (
            f"{t2['ord_lem_f1']:.4f} / {t2['ord_surf_f1']:.4f} / "
            f"{t2['chrf_pp']:.4f} / **{t2['objective']:.4f}**"
        )
        lines.append(f"| `{sys_name}` | {ov_s} | {t1_s} | {t2_s} |")

    pn_hdr = (
        "| System | PR #50 Cleared | `Ἰησοῦς` | `Ἰησοῦ` | `Ἰησοῦν` | "
        "`Σίμων` | `Σαλώμη` | `ⲡⲉϫⲉ ⲓⲥ` Nom Rate | Changed Residuals |"
    )
    lines.extend(
        [
            "",
            "## 6. Proper-Name Audit (115 Thomas Sayings) & 6 Residual Sayings",
            "",
            pn_hdr,
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for sys_name, aud in summary["thomas_audits"].items():
        pn = aud["proper_name_audit"]
        tc = pn["target_surface_counts"]
        changed = [
            uid for uid, info in aud["residual_sayings"].items() if info["changed"]
        ]
        lines.append(
            f"| `{sys_name}` | `{pn['pr50_regression_cleared']}` "
            f"| {tc.get('Ἰησοῦς', 0)} | {tc.get('Ἰησοῦ', 0)} | {tc.get('Ἰησοῦν', 0)} "
            f"| {tc.get('Σίμων', 0)} | {tc.get('Σαλώμη', 0)} "
            f"| {pn['peje_is_nominative_jesus']}/{pn['peje_is_total']} "
            f"| {', '.join(changed) if changed else 'none'} |"
        )

    lines.extend(
        [
            "",
            "### Residual Saying Diffs (`thomas.49, 54, 75, 77, 96, 111`)",
            "",
        ]
    )
    for sys_name, aud in summary["thomas_audits"].items():
        if sys_name == "v5_selected":
            continue
        diffs = [
            (uid, info)
            for uid, info in aud["residual_sayings"].items()
            if info["changed"]
        ]
        if not diffs:
            lines.append(
                f"- `{sys_name}`: identical to `model-v5` on all 6 residual sayings."
            )
        else:
            lines.append(f"- `{sys_name}` changed {len(diffs)}/6 residual sayings:")
            for uid, info in diffs:
                lines.append(
                    f"  - `{uid}`: v5=`{info['baseline_v5']}` "
                    f"-> cal=`{info['calibrated']}`"
                )

    lines.extend(
        [
            "",
            "## 7. Oracle Gap Closure Verdict",
            "",
        ]
    )
    for line in summary.get("verdict_lines", []):
        lines.append(f"- {line}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# End-to-End Experiment Runner
# ---------------------------------------------------------------------------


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


def run_wave2d_calibration(
    repo_root: Path,
    *,
    out_dir: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Execute full Wave 2D ablation, 5-fold grouped CV calibration, and eval."""
    t_start = time.perf_counter()
    out_path = out_dir or (repo_root / RERANK_OUT_DIR_REL)
    out_path.mkdir(parents=True, exist_ok=True)
    v5_dir = repo_root / MODEL_V5_REL
    v5_weights = RerankWeights.load_json(v5_dir / "rerank-weights.json")

    print("[rerank] Loading analyzers, corpora, and frozen v5 weights...", flush=True)
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    inflector = load_analyzer_inflector(v5_dir)
    paradigm_inflector = GreekInflector.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    critic = KoineAgreementCritic(
        inflector,
        paradigm_inflector,
        contract_participles=True,
        extended_predicates=True,
    )

    nt_dev_pairs = _load_nt_split_pairs(repo_root, coptic_analyzer, PassageRole.DEV)
    nt_holdout_pairs = _load_nt_split_pairs(
        repo_root, coptic_analyzer, PassageRole.HOLDOUT
    )
    nt_dev_c_map = {c.unit_id: c for c, _ in nt_dev_pairs}
    nt_hold_c_map = {c.unit_id: c for c, _ in nt_holdout_pairs}

    poxy_ctx = load_poxy_eval_context(repo_root)
    thomas_units_list = list(load_thomas_corpus(resolve_thomas_path(repo_root)).units)
    thomas_c_map = poxy_ctx.thomas_units

    blind_ds = BlindCorpusDataset.model_validate_json(
        (repo_root / BLIND_CORPUS_REL).read_text(encoding="utf-8")
    )
    blind_c_map = {item.unit_id: item.coptic_unit for item in blind_ds.items}

    # Load Wave 1A + 1D traces
    oracle_dir = repo_root / ORACLE_DIR_REL
    knn_dir = repo_root / KNN_DIR_REL
    pbsmt_dir = repo_root / PBSMT_DIR_REL

    v5_dev_tr = load_chunk_traces_any(oracle_dir / "traces_nt_dev.jsonl")
    v5_hold_tr = load_chunk_traces_any(oracle_dir / "traces_nt_holdout.jsonl")
    v5_thom_tr = load_chunk_traces_any(oracle_dir / "traces_thomas.jsonl")

    knn_dev_tr = load_chunk_traces_any(knn_dir / "candidates_nt_dev.jsonl")
    knn_hold_tr = load_chunk_traces_any(knn_dir / "candidates_nt_holdout.jsonl")
    knn_thom_tr = load_chunk_traces_any(knn_dir / "candidates_thomas.jsonl")
    knn_blind_tr = load_chunk_traces_any(knn_dir / "candidates_blind.jsonl")

    # Compute/load consistent model-v5 features for PBSMT candidates (cached)
    decoder: NeuralKoineDecoder | None = None
    pb_dev_tr, decoder = ensure_pbsmt_v5_feature_cache(
        pbsmt_path=pbsmt_dir / "candidates_nt_dev.jsonl",
        cache_path=out_path / "pbsmt_v5_features_nt_dev.jsonl",
        coptic_units=nt_dev_c_map,
        decoder=decoder,
        model_v5_dir=v5_dir,
        device=device,
        label="nt_dev",
    )
    pb_hold_tr, decoder = ensure_pbsmt_v5_feature_cache(
        pbsmt_path=pbsmt_dir / "candidates_nt_holdout.jsonl",
        cache_path=out_path / "pbsmt_v5_features_nt_holdout.jsonl",
        coptic_units=nt_hold_c_map,
        decoder=decoder,
        model_v5_dir=v5_dir,
        device=device,
        label="nt_holdout",
    )
    pb_thom_tr, decoder = ensure_pbsmt_v5_feature_cache(
        pbsmt_path=pbsmt_dir / "candidates_thomas.jsonl",
        cache_path=out_path / "pbsmt_v5_features_thomas.jsonl",
        coptic_units=thomas_c_map,
        decoder=decoder,
        model_v5_dir=v5_dir,
        device=device,
        label="thomas",
    )

    # Build v5-only, 3-way, and blind candidate pools
    pools_dev_v5 = merge_chunk_pools([v5_dev_tr], nt_dev_c_map)
    pools_hold_v5 = merge_chunk_pools([v5_hold_tr], nt_hold_c_map)
    pools_thom_v5 = merge_chunk_pools([v5_thom_tr], thomas_c_map)

    pools_dev_3way = merge_chunk_pools([v5_dev_tr, knn_dev_tr, pb_dev_tr], nt_dev_c_map)
    pools_hold_3way = merge_chunk_pools(
        [v5_hold_tr, knn_hold_tr, pb_hold_tr], nt_hold_c_map
    )
    pools_thom_3way = merge_chunk_pools(
        [v5_thom_tr, knn_thom_tr, pb_thom_tr], thomas_c_map
    )

    pools_blind = merge_chunk_pools([knn_blind_tr], blind_c_map)

    # Ensure cross-attention aligned tokens for partial-span P.Oxy. chunks
    aligned_poxy_tokens, decoder = ensure_poxy_aligned_token_cache(
        pools_3way=pools_thom_3way,
        thomas_units=thomas_c_map,
        clause_map=poxy_ctx.clause_map,
        cache_path=out_path / "poxy_aligned_tokens_cache.json",
        decoder=decoder,
        model_v5_dir=v5_dir,
        device=device,
    )

    false_anegopt_chunks = {
        "nt_dev": [p.unit_id for p in pools_dev_v5 if p.had_false_anegopt],
        "nt_holdout": [p.unit_id for p in pools_hold_v5 if p.had_false_anegopt],
        "thomas": [
            f"{p.unit_id}#ch{p.chunk_idx}" for p in pools_thom_v5 if p.had_false_anegopt
        ],
        "blind": [p.unit_id for p in pools_blind if p.had_false_anegopt],
    }
    print(f"[rerank] False Horner ANEGOPT chunks: {false_anegopt_chunks}", flush=True)

    # Precompute fast NT evaluation structures
    print("[rerank] Precomputing NT Dev & NT Holdout candidate metrics...", flush=True)
    pre_dev_v5 = precompute_nt_units(
        pools_dev_v5,
        nt_dev_pairs,
        inflector,
        ccl_lexicon=ccl_lexicon,
        paradigm_inflector=paradigm_inflector,
    )
    pre_hold_v5 = precompute_nt_units(
        pools_hold_v5,
        nt_holdout_pairs,
        inflector,
        ccl_lexicon=ccl_lexicon,
        paradigm_inflector=paradigm_inflector,
    )
    pre_dev_3way = precompute_nt_units(
        pools_dev_3way,
        nt_dev_pairs,
        inflector,
        ccl_lexicon=ccl_lexicon,
        paradigm_inflector=paradigm_inflector,
    )
    pre_hold_3way = precompute_nt_units(
        pools_hold_3way,
        nt_holdout_pairs,
        inflector,
        ccl_lexicon=ccl_lexicon,
        paradigm_inflector=paradigm_inflector,
    )

    # Build 5-fold passage-grouped CV folds strictly on NT Dev (51)
    dev_unit_ids = [up.unit_id for up in pre_dev_v5]
    folds = build_passage_grouped_folds(dev_unit_ids, n_folds=5)
    print(
        "[rerank] 5-fold grouped CV splits: "
        + ", ".join(
            f"F{f.fold_idx}({f.verse_range}, n={len(f.val_unit_ids)})" for f in folds
        ),
        flush=True,
    )

    # Step 2: Complete LOFO & Single-Feature Ablation
    print("[rerank] Running LOFO & single-feature ablation...", flush=True)
    ablation_rows = run_lofo_and_single_feature_ablation(
        v5_weights=v5_weights,
        nt_dev_precomp=pre_dev_v5,
        nt_holdout_precomp=pre_hold_v5,
        thomas_pools_v5=pools_thom_v5,
        poxy_ctx=poxy_ctx,
        inflector=inflector,
        ccl_lexicon=ccl_lexicon,
        aligned_poxy_tokens=aligned_poxy_tokens,
    )

    # Step 3: Fit 3 Regularized Reranker Families strictly via 5-fold CV on NT Dev
    print(
        "[rerank] Fitting Model 1 / 2 / 3 via 5-fold grouped CV on NT Dev (v5-only)...",
        flush=True,
    )
    m1_v5 = fit_model1_cv(pre_dev_v5, folds, pool_fit_source="v5_only")
    m2_v5 = fit_model2_cv(pre_dev_v5, folds, pool_fit_source="v5_only")
    m3_v5 = fit_model3_cv(pre_dev_v5, folds, pool_fit_source="v5_only")

    print(
        "[rerank] Fitting Model 1 / 2 / 3 via 5-fold grouped CV on NT Dev (3-way)...",
        flush=True,
    )
    m1_3way = fit_model1_cv(pre_dev_3way, folds, pool_fit_source="3way_v5_knn_pbsmt")
    m2_3way = fit_model2_cv(pre_dev_3way, folds, pool_fit_source="3way_v5_knn_pbsmt")
    m3_3way = fit_model3_cv(pre_dev_3way, folds, pool_fit_source="3way_v5_knn_pbsmt")

    # Save calibrated_weights.json and pairwise_model.json
    cal_bundle = CalibratedWeightsBundle(
        cv_folds=folds,
        model1_v5=m1_v5,
        model2_v5=m2_v5,
        model1_3way=m1_3way,
        model2_3way=m2_3way,
    )
    pw_bundle = PairwiseModelBundle(
        cv_folds=folds,
        model3_v5=m3_v5,
        model3_3way=m3_3way,
    )
    (out_path / "calibrated_weights.json").write_text(
        cal_bundle.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (out_path / "pairwise_model.json").write_text(
        pw_bundle.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Step 4: Strictly Out-of-Sample Evaluation Across ALL Pools & Benchmarks
    print(
        "[rerank] Evaluating out-of-sample across NT Holdout, P.Oxy., Blind, Thomas...",
        flush=True,
    )

    def _eval_full_nt_poxy(
        pools_dev: Sequence[ChunkCandidatePool],
        pools_hold: Sequence[ChunkCandidatePool],
        pools_thom: Sequence[ChunkCandidatePool],
        scorer: Callable[[Mapping[str, float]], float] | None,
        *,
        dev_oof_override: Mapping[str, float] | None = None,
        use_selected_text: bool = False,
    ) -> tuple[dict[str, Any], dict[str, GeneratedUnit]]:
        if use_selected_text:
            dev_txts = {(p.unit_id, p.chunk_idx): p.selected_text for p in pools_dev}
            hold_txts = {(p.unit_id, p.chunk_idx): p.selected_text for p in pools_hold}
            thom_txts = {(p.unit_id, p.chunk_idx): p.selected_text for p in pools_thom}
        else:
            assert scorer is not None
            dev_txts = select_texts_for_pools(pools_dev, scorer)
            hold_txts = select_texts_for_pools(pools_hold, scorer)
            thom_txts = select_texts_for_pools(pools_thom, scorer)

        gen_dev = build_generated_units_from_chunk_selections(
            pools_dev,
            dev_txts,
            nt_dev_c_map,
            inflector,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
        )
        gen_hold = build_generated_units_from_chunk_selections(
            pools_hold,
            hold_txts,
            nt_hold_c_map,
            inflector,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
        )
        gen_thom = build_generated_units_from_chunk_selections(
            pools_thom,
            thom_txts,
            thomas_c_map,
            inflector,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
            aligned_chunk_tokens=aligned_poxy_tokens,
        )
        dev_eval = (
            dict(dev_oof_override)
            if dev_oof_override is not None
            else evaluate_nt_generated(nt_dev_pairs, gen_dev)
        )
        hold_eval = evaluate_nt_generated(nt_holdout_pairs, gen_hold)
        poxy_eval = evaluate_poxy_generated(poxy_ctx, gen_thom)
        return (
            {
                "nt_dev_oof": dev_eval,
                "nt_holdout": hold_eval,
                "poxy": poxy_eval,
            },
            gen_thom,
        )

    # Helper for honest OOF CV on fixed scorers (zero fitting -> OOF == Dev)
    def _v5_scorer(d: Mapping[str, float]) -> float:
        return score_frozen_v5(d, v5_weights)

    def _v5_fixed_neg_scorer(d: Mapping[str, float]) -> float:
        return score_frozen_v5(d, v5_weights, use_fixed_neg=True)

    def _lin_scorer(m: LinearRerankerModel) -> Callable[[Mapping[str, float]], float]:
        return lambda d, mod=m: score_linear_model(
            d, mod.weights, len_alpha=mod.len_alpha
        )

    def _pw_scorer(m: PairwiseRankerModel) -> Callable[[Mapping[str, float]], float]:
        return lambda d, mod=m: score_pairwise_model(d, mod)

    # 4a. v5-only pool evaluations
    eval_v5_pool: dict[str, Any] = {}
    thomas_gen_by_sys: dict[str, dict[str, GeneratedUnit]] = {}

    ev_sel, gen_thom_sel = _eval_full_nt_poxy(
        pools_dev_v5, pools_hold_v5, pools_thom_v5, None, use_selected_text=True
    )
    eval_v5_pool["v5_selected"] = ev_sel
    thomas_gen_by_sys["v5_selected"] = gen_thom_sel

    for name, sc, oof_m in [
        ("v5_frozen_argmax", _v5_scorer, None),
        ("v5_neg_fixed", _v5_fixed_neg_scorer, None),
        ("model1_minimal5", _lin_scorer(m1_v5), m1_v5.cv_metrics),
        ("model2_full_norm", _lin_scorer(m2_v5), m2_v5.cv_metrics),
        ("model3_pairwise_bt", _pw_scorer(m3_v5), m3_v5.cv_metrics),
    ]:
        ev, gen_t = _eval_full_nt_poxy(
            pools_dev_v5,
            pools_hold_v5,
            pools_thom_v5,
            sc,
            dev_oof_override=oof_m,
        )
        eval_v5_pool[name] = ev
        thomas_gen_by_sys[name] = gen_t

    def _eval_fold_weights_oof(
        pre_target: Sequence[UnitPrecomp],
        fold_w_list: Sequence[Mapping[str, float]],
        *,
        len_alpha: float,
    ) -> dict[str, float]:
        uid_to_i = {up.unit_id: i for i, up in enumerate(pre_target)}
        oof_chosen = [0] * len(pre_target)
        for fold, fw in zip(folds, fold_w_list, strict=True):
            for uid in fold.val_unit_ids:
                if uid not in uid_to_i:
                    continue
                u_i = uid_to_i[uid]
                cands = pre_target[u_i].pool.candidates
                oof_chosen[u_i] = max(
                    range(len(cands)),
                    key=lambda ci: score_linear_model(
                        cands[ci].derived_features, fw, len_alpha=len_alpha
                    ),
                )
        return evaluate_precomp_indices(pre_target, oof_chosen)

    def _eval_oracle_nt_full(
        pre_target: Sequence[UnitPrecomp],
        pools_target: Sequence[ChunkCandidatePool],
        pairs_target: Sequence[tuple[CopticUnit, GreekUnit]],
        c_map_target: Mapping[str, CopticUnit],
    ) -> dict[str, float]:
        ch_txts: dict[tuple[str, int], str] = {}
        for up in pre_target:
            best_i = max(
                range(len(up.pool.candidates)),
                key=lambda i: (
                    float(up.unit_ord_lem_f1[i]),
                    float(up.unit_quality[i]),
                    float(up.pool.candidates[i].raw_total_score),
                ),
            )
            ch_txts[(up.unit_id, up.pool.chunk_idx)] = up.pool.candidates[best_i].text
        gen_orc = build_generated_units_from_chunk_selections(
            pools_target,
            ch_txts,
            c_map_target,
            inflector,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
        )
        return evaluate_nt_generated(pairs_target, gen_orc)

    # v5-only Oracle ceiling
    eval_v5_pool["oracle_v5_pool"] = {
        "nt_dev_oof": _eval_oracle_nt_full(
            pre_dev_v5, pools_dev_v5, nt_dev_pairs, nt_dev_c_map
        ),
        "nt_holdout": _eval_oracle_nt_full(
            pre_hold_v5, pools_hold_v5, nt_holdout_pairs, nt_hold_c_map
        ),
        "poxy": evaluate_poxy_pool_oracle(
            poxy_ctx,
            pools_thom_v5,
            inflector,
            ccl_lexicon=ccl_lexicon,
            aligned_chunk_tokens=aligned_poxy_tokens,
        ),
    }

    # 4b. 3-way pool evaluations (v5 + kNN-MT + PBSMT) — strictly honest OOF CV on Dev
    m1_v5_oof_3way = _eval_fold_weights_oof(
        pre_dev_3way, m1_v5.fold_weights, len_alpha=m1_v5.len_alpha
    )
    m2_v5_oof_3way = _eval_fold_weights_oof(
        pre_dev_3way, m2_v5.fold_weights, len_alpha=m2_v5.len_alpha
    )
    m3_v5_oof_3way = _eval_fold_weights_oof(
        pre_dev_3way, m3_v5.fold_raw_weights, len_alpha=m3_v5.len_alpha
    )
    eval_3way_pool: dict[str, Any] = {}
    for name, sc, oof_m in [
        ("v5_frozen_on_3way", _v5_scorer, None),
        ("v5_neg_fixed_on_3way", _v5_fixed_neg_scorer, None),
        ("model1_v5fit_on_3way", _lin_scorer(m1_v5), m1_v5_oof_3way),
        ("model2_v5fit_on_3way", _lin_scorer(m2_v5), m2_v5_oof_3way),
        ("model3_v5fit_on_3way", _pw_scorer(m3_v5), m3_v5_oof_3way),
        ("model1_3wayfit_on_3way", _lin_scorer(m1_3way), m1_3way.cv_metrics),
        ("model2_3wayfit_on_3way", _lin_scorer(m2_3way), m2_3way.cv_metrics),
        ("model3_3wayfit_on_3way", _pw_scorer(m3_3way), m3_3way.cv_metrics),
    ]:
        ev, gen_t = _eval_full_nt_poxy(
            pools_dev_3way,
            pools_hold_3way,
            pools_thom_3way,
            sc,
            dev_oof_override=oof_m,
        )
        eval_3way_pool[name] = ev
        thomas_gen_by_sys[name] = gen_t

    eval_3way_pool["oracle_3way_pool"] = {
        "nt_dev_oof": _eval_oracle_nt_full(
            pre_dev_3way, pools_dev_3way, nt_dev_pairs, nt_dev_c_map
        ),
        "nt_holdout": _eval_oracle_nt_full(
            pre_hold_3way, pools_hold_3way, nt_holdout_pairs, nt_hold_c_map
        ),
        "poxy": evaluate_poxy_pool_oracle(
            poxy_ctx,
            pools_thom_3way,
            inflector,
            ccl_lexicon=ccl_lexicon,
            aligned_chunk_tokens=aligned_poxy_tokens,
        ),
    }

    # 4c. Fresh Blind Corpus (115 verses, Tier 1 n=46 & Overall n=115)
    eval_blind_pool: dict[str, Any] = {}

    def _eval_blind_sys(
        scorer: Callable[[Mapping[str, float]], float] | None,
        *,
        use_selected_text: bool = False,
    ) -> dict[str, dict[str, float]]:
        if use_selected_text:
            ch_txts = {(p.unit_id, p.chunk_idx): p.selected_text for p in pools_blind}
        else:
            assert scorer is not None
            ch_txts = select_texts_for_pools(pools_blind, scorer)
        gen_b = build_generated_units_from_chunk_selections(
            pools_blind, ch_txts, blind_c_map, inflector, ccl_lexicon=ccl_lexicon
        )
        return evaluate_blind_generated(
            blind_ds, gen_b, inflector=inflector, critic=critic
        )

    eval_blind_pool["knn_blind_selected"] = _eval_blind_sys(
        None, use_selected_text=True
    )
    for name, sc in [
        ("v5_frozen_argmax", _v5_scorer),
        ("v5_neg_fixed", _v5_fixed_neg_scorer),
        ("model1_v5fit", _lin_scorer(m1_v5)),
        ("model2_v5fit", _lin_scorer(m2_v5)),
        ("model3_v5fit", _pw_scorer(m3_v5)),
        ("model1_3wayfit", _lin_scorer(m1_3way)),
        ("model2_3wayfit", _lin_scorer(m2_3way)),
        ("model3_3wayfit", _pw_scorer(m3_3way)),
    ]:
        eval_blind_pool[name] = _eval_blind_sys(sc)

    eval_blind_pool["oracle_blind_pool"] = evaluate_blind_pool_oracle(
        blind_ds, pools_blind, inflector=inflector, critic=critic
    )

    # 4d. Proper-Name Audit & 6 Documented Residual Sayings
    thomas_audits: dict[str, Any] = {}
    for sys_name in [
        "v5_selected",
        "v5_neg_fixed",
        "model1_minimal5",
        "model2_full_norm",
        "model3_pairwise_bt",
        "model1_3wayfit_on_3way",
        "model2_3wayfit_on_3way",
        "model3_3wayfit_on_3way",
    ]:
        thomas_audits[sys_name] = inspect_thomas_residuals_and_names(
            thomas_units_list,
            thomas_gen_by_sys[sys_name],
            thomas_gen_by_sys["v5_selected"],
        )

    # Compute oracle gap closure summary lines across all 3 reranker families
    base_h_f1 = eval_v5_pool["v5_selected"]["nt_holdout"]["ord_lem_f1"]
    base_h_j = eval_v5_pool["v5_selected"]["nt_holdout"]["objective"]
    orc_v5_h_f1 = eval_v5_pool["oracle_v5_pool"]["nt_holdout"]["ord_lem_f1"]
    orc_3w_h_f1 = eval_3way_pool["oracle_3way_pool"]["nt_holdout"]["ord_lem_f1"]
    gap_v5 = max(orc_v5_h_f1 - base_h_f1, 1e-9)
    gap_3w = max(orc_3w_h_f1 - base_h_f1, 1e-9)

    def _gap_line(
        label: str, ev_row: Mapping[str, Any], gap_denom: float, pool_tag: str
    ) -> str:
        d_j = ev_row["nt_dev_oof"]["objective"]
        h_f1 = ev_row["nt_holdout"]["ord_lem_f1"]
        h_j = ev_row["nt_holdout"]["objective"]
        df1 = h_f1 - base_h_f1
        dj = h_j - base_h_j
        pct = 100.0 * df1 / gap_denom
        return (
            f"`{label}`: NT Dev OOF J=`{d_j:.4f}` | NT Holdout Ord Lem F1="
            f"`{h_f1:.4f}` (`{df1:+.4f}`, closes `{pct:+.1f}%` of {pool_tag} "
            f"oracle gap), J=`{h_j:.4f}` (`{dj:+.4f}`)."
        )

    b_m3_ov = eval_blind_pool["model3_v5fit"]["overall"]
    b_v5_ov = eval_blind_pool["v5_frozen_argmax"]["overall"]
    b_m3_t1 = eval_blind_pool["model3_v5fit"]["tier1"]
    b_v5_t1 = eval_blind_pool["v5_frozen_argmax"]["tier1"]

    verdict_lines = [
        (
            f"NT Holdout v5-pool oracle gap: `{base_h_f1:.4f} -> {orc_v5_h_f1:.4f}` "
            f"(`+{gap_v5:.4f}` Ord Lem F1); 3-way pool oracle gap: "
            f"`{base_h_f1:.4f} -> {orc_3w_h_f1:.4f}` (`+{gap_3w:.4f}` Ord Lem F1)."
        ),
        _gap_line("model1_minimal5", eval_v5_pool["model1_minimal5"], gap_v5, "v5"),
        _gap_line("model2_full_norm", eval_v5_pool["model2_full_norm"], gap_v5, "v5"),
        _gap_line(
            "model3_pairwise_bt", eval_v5_pool["model3_pairwise_bt"], gap_v5, "v5"
        ),
        _gap_line(
            "model3_v5fit_on_3way",
            eval_3way_pool["model3_v5fit_on_3way"],
            gap_3w,
            "3-way",
        ),
        _gap_line(
            "model1_3wayfit_on_3way",
            eval_3way_pool["model1_3wayfit_on_3way"],
            gap_3w,
            "3-way",
        ),
        (
            f"Fresh Blind Corpus (`model3_v5fit` vs `v5_frozen_argmax`): "
            f"Overall J=`{b_m3_ov['objective']:.4f}` "
            f"(`{b_m3_ov['objective'] - b_v5_ov['objective']:+.4f}`, "
            f"Surf `{b_m3_ov['ord_surf_f1'] - b_v5_ov['ord_surf_f1']:+.4f}`, "
            f"Morph `{b_m3_ov['morph_acc'] - b_v5_ov['morph_acc']:+.4f}`); "
            f"Tier 1 (n=46) J=`{b_m3_t1['objective']:.4f}` "
            f"(`{b_m3_t1['objective'] - b_v5_t1['objective']:+.4f}`, "
            f"Ord F1 `{b_m3_t1['ord_lem_f1'] - b_v5_t1['ord_lem_f1']:+.4f}`)."
        ),
        (
            "Methodological verdict: smooth convex pairwise Bradley-Terry "
            "(`model3_pairwise_bt`, `len_alpha=0.6`, `C=0.01`, trained on 6,006 "
            "quality-weighted NT Dev pairs) generalizes far better than direct "
            "12-feature coordinate search (`model2_full_norm`, which suffers "
            "hyperparameter-selection optimism on 51 verses). For Wave 3 promotion, "
            "retain the Pass-3 agreement-critic guardrail alongside Model 3 weights "
            "(since `agree_rate` had near-zero variance on NT Dev)."
        ),
        f"Total wall time: `{time.perf_counter() - t_start:.1f}s`.",
    ]

    summary: dict[str, Any] = {
        "version": "wave2d-v1",
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "frozen_v5_weights": v5_weights.model_dump(),
        "cv_folds": [f.model_dump() for f in folds],
        "false_anegopt_chunks": false_anegopt_chunks,
        "pool_stats": {
            "nt_dev_v5_cands": sum(len(p.candidates) for p in pools_dev_v5),
            "nt_dev_3way_cands": sum(len(p.candidates) for p in pools_dev_3way),
            "nt_holdout_v5_cands": sum(len(p.candidates) for p in pools_hold_v5),
            "nt_holdout_3way_cands": sum(len(p.candidates) for p in pools_hold_3way),
            "thomas_v5_cands": sum(len(p.candidates) for p in pools_thom_v5),
            "thomas_3way_cands": sum(len(p.candidates) for p in pools_thom_3way),
            "blind_cands": sum(len(p.candidates) for p in pools_blind),
        },
        "ablation_rows": [r.model_dump() for r in ablation_rows],
        "models": {
            "model1_v5": m1_v5.model_dump(),
            "model2_v5": m2_v5.model_dump(),
            "model3_v5": m3_v5.model_dump(),
            "model1_3way": m1_3way.model_dump(),
            "model2_3way": m2_3way.model_dump(),
            "model3_3way": m3_3way.model_dump(),
        },
        "eval_v5_pool": eval_v5_pool,
        "eval_3way_pool": eval_3way_pool,
        "eval_blind_pool": eval_blind_pool,
        "thomas_audits": thomas_audits,
        "verdict_lines": verdict_lines,
    }

    (out_path / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_md = render_ablation_report_md(summary)
    (out_path / "ablation_report.md").write_text(report_md, encoding="utf-8")
    print(f"[rerank] Saved all Wave 2D artifacts under {out_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wave 2D: Reranker Ablation & CV-Regularized Discriminative Calibration"
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output artifact directory (default: data/experiments/rerank).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device for PBSMT v5-feature rescoring cache.",
    )
    args = parser.parse_args(argv)
    run_wave2d_calibration(args.repo_root, out_dir=args.out_dir, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
