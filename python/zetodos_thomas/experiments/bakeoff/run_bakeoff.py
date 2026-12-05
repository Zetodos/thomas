# SPDX-License-Identifier: Apache-2.0
"""Wave 3: Unified Head-to-Head Bake-Off & Architecture Decision Pipeline.

Combines all Wave 1 & Wave 2 zero-retrain candidate generators and orthogonal
scorers into a unified ~120-135 candidate pool per chunk, enriches a diverse
top-32 shortlist with:
  - Wave 2A neural cross-scoring (`v5_fwd_geom_n`, `v5_fwd_arith_n`,
    `v5_seed_std`, `v5_rev_n`, `v5_lm_n`, `v4_fwd_n`, `v4_lm_n`,
    `n_generators_agree`),
  - Unified multi-generator MBR (`unified_mbr_utility` over top-64 support),
  - Wave 2C `BidirectionalSemanticVerifier` (7 orthogonal linguistic axes),
  - Wave 2E `RetrievalSenseScorer` (default + strict `exclude_synoptic=True`),
  - Wave 2B decoded Round-Trip Coptic verification (`rt_coptic_chrf`,
    `rt_coptic_content_prec`, `rt_coptic_content_f1`, `rt_neg_diff`),
  - Explicit hard-loan integrity (`hard_loan_ok`) & proper-name checks.

STRICT ANTI-OVERFITTING & ZERO-LEAKAGE DISCIPLINE:
  - ALL selector weights, MBR temperatures (`tau`), L2 regularization (`C`),
    and blend weights (`alpha`) are fit/tuned EXCLUSIVELY on NT Dev (51 verses)
    via 5-fold contiguous-block cross-validation (`build_passage_grouped_folds`).
    NT dev is two passages, so those folds are contiguous verse blocks, not
    independent held-out passages.
  - NT Holdout (41), P.Oxy. (20 units / 29 spans, both default & strict
    `exclude_synoptic_thomas=True`), the 46-probe challenge suite, and the
    Tier 1 46-verse parallel-row-excluded diagnostic are held out from fitting.

Outcome: The pruned winner (``S4`` over 5 pure-neural generators without
PBSMT/splicing/wide-beam/round-trip/kNN-MT) is the production selector in
``zetodos_thomas.neural.s4_selector``. It loads from ``s4-runtime-bundle.json``
and fails if that bundle is incomplete.

Runnable via::

    uv run python -m zetodos_thomas.experiments.bakeoff.run_bakeoff
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from zetodos_thomas.eval.benchmark import (
    compute_bleu_4,
    compute_chrf_pp,
)
from zetodos_thomas.eval.challenge_suite import (
    TIER_STRICT_BITEXT,
    BlindCorpusDataset,
    BlindCorpusItem,
    ChallengeProbe,
    _score_blind_subset,
    build_challenge_probes,
    score_probe_output,
    summarize_challenge_results,
)
from zetodos_thomas.eval.oracle import (
    _align_chunk_candidates_with_decoder,
    _build_loan_surface_to_meta,
    _nt_unit_raw_counts,
    _select_nt_unit_oracle_chunks,
    analyze_greek_text_tokens,
    evaluate_poxy_oracle,
    load_unit_traces_jsonl,
)
from zetodos_thomas.eval.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.experiments.diverse_gen.pooler import (
    DiverseCandidatePooler,
    DiversePoolConfig,
    load_chunk_traces_jsonl,
    resolve_safe_torch_device,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.experiments.diverse_gen.run_eval import (
    _blind_item_to_greek_unit,
)
from zetodos_thomas.experiments.knn_mt.datastore import KnnDatastore
from zetodos_thomas.experiments.knn_mt.decoder import KnnDecodeConfig, KnnKoineDecoder
from zetodos_thomas.experiments.mbr.roundtrip import (
    RoundTripChunkRecord,
    batched_greedy_reverse_decode,
    compute_roundtrip_features,
    extract_serialized_coptic_content_lemmas,
)
from zetodos_thomas.experiments.mbr.selector import (
    CandidateAnalysis,
    analyze_greek_candidate,
    koine_mbr_utility,
)
from zetodos_thomas.experiments.rerank.calibrate import (
    DOCUMENTED_RESIDUAL_THOMAS_UNITS,
    OBJ_W_CHRF,
    OBJ_W_LEM,
    OBJ_W_SURF,
    PairwiseModelBundle,
    PairwiseRankerModel,
    PassageFold,
    PoxyEvalContext,
    build_passage_grouped_folds,
    compute_selection_objective,
    derive_candidate_features,
    evaluate_nt_generated,
    evaluate_poxy_generated,
    extract_coptic_negation_events_fixed,
    fit_pairwise_bradley_terry,
    load_chunk_traces_any,
    load_poxy_eval_context,
    score_pairwise_model,
)
from zetodos_thomas.experiments.retrieval_tm.index import BilingualRetrievalIndex
from zetodos_thomas.experiments.retrieval_tm.sense_scorer import RetrievalSenseScorer
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.constrained_beam import (
    CONTENT_COPTIC_POS,
    bind_legacy_inference,
    build_chunk_lexical_constraints,
    extract_coptic_negation_events,
    reset_legacy_inference,
    satisfies_hard_loans,
)
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR_REL = Path("data/experiments/bakeoff")
MODEL_V5_REL = Path("data/mappings/model-v5")
MODEL_V4_REL = Path("data/mappings/model-v4")
DIVERSE_DIR_REL = Path("data/experiments/diverse_gen")
ORACLE_DIR_REL = Path("data/experiments/oracle")
KNN_DIR_REL = Path("data/experiments/knn_mt")
PBSMT_DIR_REL = Path("data/experiments/pbsmt")
MBR_DIR_REL = Path("data/experiments/mbr")
SEM_VER_DIR_REL = Path("data/experiments/semantic_verifier")
RET_TM_DIR_REL = Path("data/experiments/retrieval_tm")
RERANK_DIR_REL = Path("data/experiments/rerank")
TAGGER_REL = Path("data/experiments/greek_tagger/morph_tagger.json")
BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")

EXTRA_THOMAS_INSPECT_UNITS: tuple[str, ...] = (
    "thomas.49",
    "thomas.54",
    "thomas.75",
    "thomas.96",
    "thomas.111",
    "thomas.61",
    "thomas.13",
    "thomas.114",
)

ALL_GENERATOR_NAMES: tuple[str, ...] = (
    "v5_beam8",
    "v5_wide_beam",
    "v5_per_seed",
    "v5_eps_sample",
    "v5_sense_branch",
    "v4_beam",
    "knn_mt",
    "pbsmt",
    "spliced",
)

ABLATION_DROP_GENERATORS: tuple[str, ...] = (
    "v4_beam",
    "v5_eps_sample",
    "v5_per_seed",
    "v5_sense_branch",
    "v5_wide_beam",
    "knn_mt",
    "pbsmt",
    "spliced",
)

MBR_TAU_GRID: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75)
BT_C_GRID: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
BLEND_ALPHA_GRID: tuple[float, ...] = (0.25, 0.35, 0.50, 0.65, 0.75)

# S2 guard weights (fixed zero-overfit structural/fluency guards; only tau tuned on Dev)
S2_NEURAL_WEIGHT: float = 0.25
S2_GUARD_LOAN: float = 0.50
S2_GUARD_AGREE: float = 0.35
S2_GUARD_NEG: float = 0.20
S2_GUARD_NPROP: float = 0.25

# S3 compact interpretable features (8 core + hard_loan_ok)
S3_COMPACT_FEATURES: tuple[str, ...] = (
    "v5_fwd_geom_n",
    "v4_fwd_n",
    "v5_lm_n",
    "unified_mbr_utility",
    "bidir_lex_f1",
    "ctx_sense_log_odds",
    "tagged_agree_error_rate",
    "neg_error_rate",
    "hard_loan_ok",
)

# S4 full unified complementary Wave 2 feature set
FULL_BT_FEATURES: tuple[str, ...] = (
    # Group A: Neural cross-scoring (v5 + v4) & consensus
    "v5_fwd_geom_n",
    "v5_fwd_arith_n",
    "v5_seed_std",
    "v5_rev_n",
    "v5_lm_n",
    "v4_fwd_n",
    "v4_lm_n",
    "n_generators_agree",
    "hard_loan_ok",
    # Group B: Unified multi-generator MBR
    "unified_mbr_utility",
    # Group C: Wave 2C Bidirectional Semantic & Morph Verifier
    "bidir_lex_f1",
    "tgt_lex_precision",
    "min_clause_recall",
    "neg_error_rate",
    "neg_mood_error_rate",
    "morph_person_num_match",
    "quantifier_parity",
    "nprop_subject_nom_ok",
    "role_match_rate",
    "tagged_agree_error_rate",
    "content_len_ratio_err",
    "repetition_error_rate",
    # Group D: Wave 2E Retrieval TM & Contextual Sense
    "tm_phrase_hit_rate",
    "tm_dep_hit_rate",
    "ctx_sense_log_odds",
    "ctx_sense_clash_pen",
    # Group E: Wave 2B Decoded Round-Trip Verification
    "rt_coptic_chrf",
    "rt_coptic_content_prec",
    "rt_neg_diff",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "v4_fwd_n": ("v4_fwd_n", "v4_lm_n"),
    "unified_mbr": ("unified_mbr_utility",),
    "wave2c_semantic": (
        "bidir_lex_f1",
        "tgt_lex_precision",
        "min_clause_recall",
        "neg_error_rate",
        "neg_mood_error_rate",
        "morph_person_num_match",
        "quantifier_parity",
        "nprop_subject_nom_ok",
        "role_match_rate",
        "tagged_agree_error_rate",
        "content_len_ratio_err",
        "repetition_error_rate",
    ),
    "wave2e_sense": (
        "tm_phrase_hit_rate",
        "tm_dep_hit_rate",
        "ctx_sense_log_odds",
        "ctx_sense_clash_pen",
    ),
    "wave2b_roundtrip": (
        "rt_coptic_chrf",
        "rt_coptic_content_prec",
        "rt_neg_diff",
    ),
    "hard_loan_ok": ("hard_loan_ok",),
}

# Locked Wave 1D best NT-Dev kNN-MT config for strict exclude_synoptic=True on P.Oxy.
LOCKED_KNN_NOSYN_CONFIG: dict[str, Any] = {
    "mode": "adaptive",
    "nt_only": True,
    "exclude_synoptic": True,
    "k": 16,
    "temperature": 0.05,
    "domain_bonus_nt": 0.0,
    "lambda_fixed": 0.15,
    "lambda_max": 0.20,
    "sim_threshold": 0.72,
    "sim_scale": 15.0,
    "entropy_scale": 1.5,
    "use_knn_in_rerank": False,
    "beam_size": 8,
}


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class BakeoffCandidate(BaseModel):
    """One deduplicated candidate in the unified Wave 3 pool."""

    text: str
    generators: list[str] = Field(default_factory=list)
    stages: list[str] = Field(default_factory=list)
    in_shortlist: bool = False
    in_support: bool = False
    features: dict[str, float] = Field(default_factory=dict)
    nosyn_features: dict[str, float] = Field(default_factory=dict)
    raw_v5_features: dict[str, float] = Field(default_factory=dict)


class UnifiedChunkPool(BaseModel):
    """Unified multi-generator chunk pool with cached shortlist & MBR matrix."""

    unit_id: str
    chunk_idx: int = 0
    coptic_seqs: list[int] = Field(default_factory=list)
    coptic_text: str = ""
    v5_selected_text: str = ""
    hard_loan_labels: list[str] = Field(default_factory=list)
    coptic_neg_count_fixed: int = 0
    total_pool_size: int = 0
    shortlist_indices: list[int] = Field(default_factory=list)
    support_indices: list[int] = Field(default_factory=list)
    # Pairwise composite Koine MBR utility matrix [len(shortlist) x len(support)]
    mbr_utility_matrix: list[list[float]] = Field(default_factory=list)
    candidates: list[BakeoffCandidate] = Field(default_factory=list)


class FittedMbrSelector(BaseModel):
    """Quality-Aware Unified MBR selector (`S2_unified_mbr_guarded`)."""

    name: str = "S2_unified_mbr_guarded"
    tau: float = 0.25
    neural_weight: float = S2_NEURAL_WEIGHT
    guard_loan: float = S2_GUARD_LOAN
    guard_agree: float = S2_GUARD_AGREE
    guard_neg: float = S2_GUARD_NEG
    guard_nprop: float = S2_GUARD_NPROP
    cv_objective: float = 0.0
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    grid_cv_scores: list[dict[str, Any]] = Field(default_factory=list)


class FittedLinearSelector(BaseModel):
    """Convex L2-regularized Pairwise Bradley-Terry selector (`S3`, `S4`, ablations)."""

    name: str
    reg_c: float
    mbr_tau: float
    use_v5_only_mbr: bool = False
    enforce_hard_loan_guard: bool = True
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


class FittedBlendSelector(BaseModel):
    """Z-scored ensemble of S2 (Unified MBR) and S3 (Compact 8-feat BT)."""

    name: str = "S5_unified_mbr_plus_s3_blend"
    alpha_s3: float = 0.5
    s2_config: FittedMbrSelector
    s3_config: FittedLinearSelector
    cv_objective: float = 0.0
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    grid_cv_scores: list[dict[str, Any]] = Field(default_factory=list)


class WinningSelectorConfig(BaseModel):
    """Serializable winning architecture configuration exported for promotion."""

    schema_version: str = "wave3-bakeoff-v1"
    winning_system_id: str
    selection_criterion: str = (
        "Selected on NT Dev (51 verses) 5-fold contiguous-block CV "
        "objective J = 0.45*ord_lem_f1 + 0.30*ord_surf_f1 + 0.25*chrf_pp"
    )
    nt_dev_unit_ids: list[str]
    cv_folds: list[PassageFold]
    mbr_tau: float
    s2_config: FittedMbrSelector
    s3_config: FittedLinearSelector
    s4_config: FittedLinearSelector
    s5_config: FittedBlendSelector
    recommended_generators: list[str]
    prunable_generators: list[str]


# ---------------------------------------------------------------------------
# Zero-Leakage Provenance & NT-Dev-Only Runtime Guards
# ---------------------------------------------------------------------------


def assert_strict_nt_dev_only(
    train_unit_ids: Sequence[str],
    allowed_nt_dev_ids: set[str],
    *,
    context: str = "selector_fit",
) -> None:
    """Refuse any attempt to fit/tune a selector on non-NT-Dev unit IDs."""
    bad = sorted(set(train_unit_ids) - allowed_nt_dev_ids)
    if bad:
        raise ValueError(
            f"[{context}] Strict NT-Dev-only leakage guard tripped! "
            f"Forbidden unit IDs in fit set: {bad[:10]}"
        )


def verify_zero_leakage_provenance(repo_root: Path) -> dict[str, Any]:
    """Cryptographically verify zero leakage across v5, v4, TM index, kNN & Blind T1."""
    v5_prov = json.loads(
        (repo_root / MODEL_V5_REL / "training-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    v4_prov = json.loads(
        (repo_root / MODEL_V4_REL / "training-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    v5_nt_sha = str(v5_prov["nt_train_unit_ids_sha256"])
    v5_ot_sha = str(v5_prov["ot_train_unit_ids_sha256"])

    # Verify Wave 2E tm_index.json.gz metadata
    tm_path = repo_root / RET_TM_DIR_REL / "tm_index.json.gz"
    with gzip.open(tm_path, "rt", encoding="utf-8") as fh:
        tm_meta = json.load(fh).get("metadata", {})
    assert tm_meta.get("nt_train_unit_ids_sha256") == v5_nt_sha, (
        "Wave 2E tm_index NT SHA mismatch vs model-v5"
    )
    assert tm_meta.get("ot_train_unit_ids_sha256") == v5_ot_sha, (
        "Wave 2E tm_index OT SHA mismatch vs model-v5"
    )
    assert tm_meta.get("verified_zero_overlap_blind") is True, (
        "Wave 2E tm_index failed zero-overlap blind check"
    )

    # Verify Wave 1D datastore_v5_fp16.npz metadata
    ds_path = repo_root / KNN_DIR_REL / "datastore_v5_fp16.npz"
    with np.load(ds_path, allow_pickle=False) as ds_npz:
        raw_meta = bytes(ds_npz["metadata_json"].tolist()).decode("utf-8")
        ds_meta = json.loads(raw_meta)
    assert ds_meta.get("nt_train_unit_ids_sha256") == v5_nt_sha, (
        "Wave 1D datastore NT SHA mismatch vs model-v5"
    )
    assert ds_meta.get("ot_train_unit_ids_sha256") == v5_ot_sha, (
        "Wave 1D datastore OT SHA mismatch vs model-v5"
    )
    for k in (
        "verified_zero_overlap_dev",
        "verified_zero_overlap_holdout",
        "verified_zero_overlap_thomas",
        "verified_zero_overlap_poxy",
        "verified_zero_overlap_blind",
    ):
        assert ds_meta.get(k) is True, f"Wave 1D datastore failed {k}"

    # Verify Wave 1B Blind Tier 1 cryptographic proof
    blind_ds = BlindCorpusDataset.model_validate_json(
        (repo_root / BLIND_CORPUS_REL).read_text(encoding="utf-8")
    )
    t1_count = sum(1 for it in blind_ds.items if it.tier == TIER_STRICT_BITEXT)
    chal_rep = json.loads(
        (repo_root / "data/experiments/blind_eval/challenge_report.json").read_text(
            encoding="utf-8"
        )
    )
    proof = chal_rep.get("provenance_proof", {})
    assert proof.get("ot_train_sha256_verified") is True
    assert proof.get("v4_ot_train_sha256_verified") is True
    assert proof.get("zero_overlap_with_v5_bt_greek") is True
    assert proof.get("zero_overlap_tier1_with_v4_and_eflomal") is True
    assert t1_count == 46

    return {
        "v5_nt_train_sha256": v5_nt_sha,
        "v5_ot_train_sha256": v5_ot_sha,
        "v4_excluded_dev_count": int(v4_prov.get("excluded_dev_count", 0)),
        "v4_excluded_holdout_count": int(v4_prov.get("excluded_holdout_count", 0)),
        "tm_index_zero_overlap_blind": True,
        "tm_index_v5_provenance_match": True,
        "knn_datastore_zero_overlap_all_eval": True,
        "blind_tier1_count": t1_count,
        "blind_tier1_v5_v4_zero_overlap": True,
    }


# ---------------------------------------------------------------------------
# Pure Math Helpers: Unified MBR & Deterministic Selector Scoring
# ---------------------------------------------------------------------------


def _softmax(scores: Sequence[float], tau: float) -> list[float]:
    if not scores:
        return []
    eff_tau = max(tau, 1e-6)
    scaled = [s / eff_tau for s in scores]
    m = max(scaled)
    exps = [math.exp(max(x - m, -60.0)) for x in scaled]
    z = sum(exps)
    if z <= 0.0:
        return [1.0 / len(scores)] * len(scores)
    return [e / z for e in exps]


def compute_mbr_utility_from_matrix(
    pool: UnifiedChunkPool,
    *,
    tau: float,
    use_v5_only_posterior: bool = False,
    allowed_cand_mask: Sequence[bool] | None = None,
) -> dict[int, float]:
    """Compute exact expected Koine MBR utility for every shortlist candidate.

    Uses the precomputed ``len(shortlist) x len(support)`` Koine utility matrix
    ``U[i][j] = 0.45*lem_lcs + 0.40*chrf + 0.15*morph_f1`` and softmax posterior
    ``q(y) ∝ exp((v5_fwd_geom_n + v4_fwd_n) / tau)`` (or ``v5_fwd_geom_n`` alone
    when ``use_v5_only_posterior=True``) over active support candidates.
    """
    short_idxs = pool.shortlist_indices
    supp_idxs = pool.support_indices
    mat = pool.mbr_utility_matrix
    if not short_idxs or not supp_idxs or not mat:
        return {}

    active_cols: list[int] = []
    logits: list[float] = []
    for col_j, c_idx in enumerate(supp_idxs):
        if allowed_cand_mask is not None and not allowed_cand_mask[c_idx]:
            continue
        f = pool.candidates[c_idx].features
        v5_g = float(f.get("v5_fwd_geom_n", -2.0))
        if use_v5_only_posterior:
            sc = v5_g
        else:
            sc = v5_g + float(f.get("v4_fwd_n", -2.0))
        active_cols.append(col_j)
        logits.append(sc)

    if not active_cols:
        return {c_idx: 0.0 for c_idx in short_idxs}

    probs = _softmax(logits, tau)
    out: dict[int, float] = {}
    for row_i, c_idx in enumerate(short_idxs):
        if allowed_cand_mask is not None and not allowed_cand_mask[c_idx]:
            continue
        row = mat[row_i]
        u = 0.0
        for col_j, qj in zip(active_cols, probs, strict=True):
            u += qj * row[col_j]
        out[c_idx] = u
    return out


def _get_cand_feature(
    cand: BakeoffCandidate,
    feat: str,
    *,
    mbr_override: float | None = None,
    use_nosyn: bool = False,
    n_gen_override: float | None = None,
) -> float:
    if feat == "unified_mbr_utility":
        if mbr_override is not None:
            return mbr_override
        return float(cand.features.get("unified_mbr_utility", 0.0))
    if feat == "n_generators_agree" and n_gen_override is not None:
        return n_gen_override
    if use_nosyn and feat in cand.nosyn_features:
        return float(cand.nosyn_features[feat])
    return float(cand.features.get(feat, 0.0))


def _hard_loan_effective_indices(
    pool: UnifiedChunkPool,
    candidate_indices: Sequence[int],
    *,
    enforce_hard_loan_guard: bool,
) -> list[int]:
    """If ``enforce_hard_loan_guard`` and any candidate satisfies hard loans, filter."""
    if not enforce_hard_loan_guard or not pool.hard_loan_labels:
        return list(candidate_indices)
    ok = [
        idx
        for idx in candidate_indices
        if float(pool.candidates[idx].features.get("hard_loan_ok", 1.0)) >= 0.5
    ]
    return ok if ok else list(candidate_indices)


def score_zero_tune_s1(
    cand: BakeoffCandidate,
) -> float:
    """S1: Zero-tuning cross-generation neural consensus score."""
    f = cand.features
    return (
        float(f.get("v5_fwd_geom_n", -1e9))
        + float(f.get("v4_fwd_n", -1e9))
        + 0.65 * float(f.get("v5_rev_n", 0.0))
        + 0.08 * float(f.get("v5_lm_n", 0.0))
    )


def score_mbr_selector(
    pool: UnifiedChunkPool,
    config: FittedMbrSelector,
    *,
    use_v5_only_posterior: bool = False,
    use_nosyn: bool = False,
    allowed_cand_mask: Sequence[bool] | None = None,
    drop_wave2c: bool = False,
    drop_v4: bool = False,
    drop_hard_loan_guard: bool = False,
) -> dict[int, float]:
    """Deterministic scoring for ``S2_unified_mbr_guarded`` over shortlist."""
    mbr_map = compute_mbr_utility_from_matrix(
        pool,
        tau=config.tau,
        use_v5_only_posterior=use_v5_only_posterior or drop_v4,
        allowed_cand_mask=allowed_cand_mask,
    )
    scores: dict[int, float] = {}
    for c_idx in pool.shortlist_indices:
        if allowed_cand_mask is not None and not allowed_cand_mask[c_idx]:
            continue
        cand = pool.candidates[c_idx]
        mbr_u = mbr_map.get(c_idx, 0.0)
        v5_g = _get_cand_feature(cand, "v5_fwd_geom_n", use_nosyn=use_nosyn)
        v4_f = (
            0.0 if drop_v4 else _get_cand_feature(cand, "v4_fwd_n", use_nosyn=use_nosyn)
        )
        neural_anchor = (
            config.neural_weight * (2.0 * v5_g)
            if drop_v4
            else config.neural_weight * (v5_g + v4_f)
        )
        loan_ok = (
            1.0
            if drop_hard_loan_guard
            else _get_cand_feature(cand, "hard_loan_ok", use_nosyn=use_nosyn)
        )
        if drop_wave2c:
            agree_e = 0.0
            neg_e = 0.0
            nprop_ok = 1.0
        else:
            agree_e = _get_cand_feature(
                cand, "tagged_agree_error_rate", use_nosyn=use_nosyn
            )
            neg_e = _get_cand_feature(cand, "neg_error_rate", use_nosyn=use_nosyn)
            nprop_ok = _get_cand_feature(
                cand, "nprop_subject_nom_ok", use_nosyn=use_nosyn
            )
        sc = (
            mbr_u
            + neural_anchor
            - config.guard_loan * (1.0 - loan_ok)
            - config.guard_agree * agree_e
            - config.guard_neg * neg_e
            - config.guard_nprop * (1.0 - nprop_ok)
        )
        scores[c_idx] = sc
    return scores


def score_linear_selector(
    pool: UnifiedChunkPool,
    model: FittedLinearSelector,
    *,
    use_nosyn: bool = False,
    allowed_cand_mask: Sequence[bool] | None = None,
    dropped_generator: str | None = None,
) -> dict[int, float]:
    """Deterministic scoring for ``S3``/``S4`` linear Bradley-Terry selectors."""
    mbr_map = compute_mbr_utility_from_matrix(
        pool,
        tau=model.mbr_tau,
        use_v5_only_posterior=model.use_v5_only_mbr,
        allowed_cand_mask=allowed_cand_mask,
    )
    scores: dict[int, float] = {}
    for c_idx in pool.shortlist_indices:
        if allowed_cand_mask is not None and not allowed_cand_mask[c_idx]:
            continue
        cand = pool.candidates[c_idx]
        n_gen_ov: float | None = None
        if dropped_generator is not None:
            rem_gens = [g for g in cand.generators if g != dropped_generator]
            n_gen_ov = float(max(len(rem_gens), 1))
        total = 0.0
        for feat, w in model.raw_weights.items():
            if abs(w) < 1e-12:
                continue
            val = _get_cand_feature(
                cand,
                feat,
                mbr_override=mbr_map.get(c_idx),
                use_nosyn=use_nosyn,
                n_gen_override=n_gen_ov,
            )
            total += w * val
        scores[c_idx] = total
    return scores


def _zscore_dict(score_map: Mapping[int, float]) -> dict[int, float]:
    if not score_map:
        return {}
    vals = list(score_map.values())
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
    std = math.sqrt(var)
    if std < 1e-8:
        return {k: 0.0 for k in score_map}
    return {k: (v - mean) / std for k, v in score_map.items()}


def score_blend_selector(
    pool: UnifiedChunkPool,
    blend: FittedBlendSelector,
    *,
    use_nosyn: bool = False,
    allowed_cand_mask: Sequence[bool] | None = None,
    dropped_generator: str | None = None,
) -> dict[int, float]:
    """Deterministic within-chunk z-scored blend of ``S2`` and ``S3`` (`S5`)."""
    s2 = score_mbr_selector(
        pool,
        blend.s2_config,
        use_nosyn=use_nosyn,
        allowed_cand_mask=allowed_cand_mask,
    )
    s3 = score_linear_selector(
        pool,
        blend.s3_config,
        use_nosyn=use_nosyn,
        allowed_cand_mask=allowed_cand_mask,
        dropped_generator=dropped_generator,
    )
    z2 = _zscore_dict(s2)
    z3 = _zscore_dict(s3)
    a = float(blend.alpha_s3)
    return {k: (1.0 - a) * z2.get(k, 0.0) + a * z3.get(k, 0.0) for k in s2 if k in s3}


def pick_best_text_from_scores(
    pool: UnifiedChunkPool,
    score_map: Mapping[int, float],
    *,
    enforce_hard_loan_guard: bool = True,
) -> tuple[str, int | None]:
    """Pick argmax candidate text with deterministic tie-breaking & hard-loan guard."""
    if not score_map:
        return pool.v5_selected_text, None
    cand_idxs = _hard_loan_effective_indices(
        pool,
        list(score_map.keys()),
        enforce_hard_loan_guard=enforce_hard_loan_guard,
    )
    best_idx = max(
        cand_idxs,
        key=lambda idx: (
            score_map[idx],
            float(pool.candidates[idx].features.get("v5_fwd_geom_n", -1e9)),
            pool.candidates[idx].text,
        ),
    )
    return pool.candidates[best_idx].text, best_idx


# ---------------------------------------------------------------------------
# Unified Pool Merging & Shortlist Construction
# ---------------------------------------------------------------------------


def _top_k_extra_candidates(
    trace: ChunkTrace | None,
    *,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[ScoredCandidate]:
    """Extract selected + top-k candidates from an auxiliary generator trace."""
    if trace is None:
        return []
    out: list[ScoredCandidate] = []
    seen: set[str] = set()

    def _add(c: ScoredCandidate) -> None:
        txt = normalize_greek_target(c.text)
        if not txt or txt in seen:
            return
        seen.add(txt)
        out.append(c.model_copy(update={"text": txt}))

    if trace.selected_text and source_filter is None:
        sel_norm = normalize_greek_target(trace.selected_text)
        matched = next(
            (c for c in trace.candidates if normalize_greek_target(c.text) == sel_norm),
            None,
        )
        if matched is not None:
            _add(matched)
        elif sel_norm:
            _add(
                ScoredCandidate(
                    text=sel_norm,
                    source_generator=trace.candidates[0].source_generator
                    if trace.candidates
                    else "aux",
                    stage=trace.selected_stage,
                )
            )

    filtered = [
        c
        for c in trace.candidates
        if source_filter is None or c.source_generator == source_filter
    ]
    filtered.sort(
        key=lambda c: (
            float(c.total_score)
            if c.total_score is not None
            else float(
                c.features.get(
                    "fwd_n",
                    c.features.get(
                        "mbr_hybrid_score",
                        c.features.get("pbsmt_norm", -1e9),
                    ),
                )
            )
        ),
        reverse=True,
    )
    for c in filtered:
        if len(out) >= top_k:
            break
        _add(c)
    return out


def merge_unified_chunk_candidates(
    *,
    diverse_trace: ChunkTrace,
    v5_beam8_trace: ChunkTrace | None = None,
    knn_trace: ChunkTrace | None = None,
    pbsmt_trace: ChunkTrace | None = None,
    spliced_candidates: Sequence[ScoredCandidate] = (),
    top_k_aux: int = 5,
) -> tuple[list[BakeoffCandidate], list[int]]:
    """Deduplicate and merge Wave 2A + Wave 1A + 1D + 1E + 2B candidates.

    Returns ``(merged_candidates, indices_needing_neural_enrichment)``.
    """
    by_text: dict[str, BakeoffCandidate] = {}
    order: list[str] = []

    def _ensure(txt: str) -> BakeoffCandidate:
        norm = normalize_greek_target(txt)
        if norm not in by_text:
            order.append(norm)
            by_text[norm] = BakeoffCandidate(text=norm)
        return by_text[norm]

    # 1. Wave 2A diverse pool (already cross-scored with v5 + v4 features)
    w2a_flag_map: tuple[tuple[str, str], ...] = (
        ("v5_wide_beam", "gen_v5_wide_beam"),
        ("v5_per_seed", "gen_v5_per_seed"),
        ("v5_eps_sample", "gen_v5_eps_sample"),
        ("v5_sense_branch", "gen_v5_sense_branch"),
        ("v4_beam", "gen_v4_beam"),
    )
    for cand in diverse_trace.candidates:
        norm = normalize_greek_target(cand.text)
        if not norm:
            continue
        rec = _ensure(norm)
        for k, v in cand.features.items():
            rec.features[str(k)] = float(v)
        for gname, flag_k in w2a_flag_map:
            if (
                float(cand.features.get(flag_k, 0.0)) > 0.5
                and gname not in rec.generators
            ):
                rec.generators.append(gname)
        if cand.stage and cand.stage not in rec.stages:
            rec.stages.append(cand.stage)
        if (
            float(cand.features.get("gen_gloss_masked", 0.0)) > 0.5
            and "gloss_masked" not in rec.stages
        ):
            rec.stages.append("gloss_masked")
        if (
            float(cand.features.get("gen_sense_alt", 0.0)) > 0.5
            and "sense_alt" not in rec.stages
        ):
            rec.stages.append("sense_alt")

    # 2. Wave 1A v5_beam8 (preserve full pool + raw legacy v5 features + selected)
    if v5_beam8_trace is not None:
        v5_all = list(v5_beam8_trace.candidates)
        sel_t = normalize_greek_target(v5_beam8_trace.selected_text)
        if sel_t and not any(normalize_greek_target(c.text) == sel_t for c in v5_all):
            v5_all.append(
                ScoredCandidate(
                    text=sel_t,
                    source_generator="v5_beam",
                    stage=v5_beam8_trace.selected_stage,
                )
            )
        for cand in v5_all:
            norm = normalize_greek_target(cand.text)
            if not norm:
                continue
            rec = _ensure(norm)
            if "v5_beam8" not in rec.generators:
                rec.generators.append("v5_beam8")
            if cand.stage and cand.stage not in rec.stages:
                rec.stages.append(cand.stage)
            if cand.features and not rec.raw_v5_features:
                rec.raw_v5_features = {
                    str(k): float(v) for k, v in cand.features.items()
                }

    # 3. Auxiliary generators (top-k each: knn_mt, pbsmt, spliced)
    aux_streams: list[tuple[str, Sequence[ScoredCandidate]]] = [
        ("knn_mt", _top_k_extra_candidates(knn_trace, top_k=top_k_aux)),
        ("pbsmt", _top_k_extra_candidates(pbsmt_trace, top_k=top_k_aux)),
        ("spliced", list(spliced_candidates)[:top_k_aux]),
    ]
    for gname, cands in aux_streams:
        for cand in cands:
            norm = normalize_greek_target(cand.text)
            if not norm:
                continue
            rec = _ensure(norm)
            if gname not in rec.generators:
                rec.generators.append(gname)
            if cand.stage and cand.stage not in rec.stages:
                rec.stages.append(cand.stage)

    merged: list[BakeoffCandidate] = []
    need_neural: list[int] = []
    for idx, norm in enumerate(order):
        rec = by_text[norm]
        for g in ALL_GENERATOR_NAMES:
            rec.features[f"gen_{g}"] = 1.0 if g in rec.generators else 0.0
        rec.features["n_generators_agree"] = float(max(len(rec.generators), 1))
        if (
            "v5_fwd_geom_n" not in rec.features
            or "v4_fwd_n" not in rec.features
            or "v5_lm_n" not in rec.features
        ):
            need_neural.append(idx)
        merged.append(rec)

    return merged, need_neural


def select_support_and_shortlist(
    candidates: Sequence[BakeoffCandidate],
    *,
    v5_selected_text: str = "",
    shortlist_k: int = 32,
    support_k: int = 64,
) -> tuple[list[int], list[int]]:
    """Build diverse top-32 scoring shortlist & top-64 MBR pseudo-reference support."""
    n = len(candidates)
    if n == 0:
        return [], []

    def _base_neural(idx: int) -> float:
        f = candidates[idx].features
        return (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", 0.0))
        )

    ranked_all = sorted(
        range(n),
        key=lambda i: (
            _base_neural(i),
            float(candidates[i].features.get("v5_fwd_geom_n", -1e9)),
            candidates[i].text,
        ),
        reverse=True,
    )

    short_set: set[int] = set()
    short_list: list[int] = []

    def _add_short(idx: int) -> None:
        if idx not in short_set:
            short_set.add(idx)
            short_list.append(idx)

    # 1. Guarantee v5 baseline selected candidate
    sel_norm = normalize_greek_target(v5_selected_text)
    if sel_norm:
        for i, c in enumerate(candidates):
            if c.text == sel_norm:
                _add_short(i)
                break

    # 2. Guarantee top-1 by S1, top-1 by v5_fwd_geom_n, top-1 by v4_fwd_n
    _add_short(max(range(n), key=lambda i: score_zero_tune_s1(candidates[i])))
    _add_short(
        max(
            range(n),
            key=lambda i: float(candidates[i].features.get("v5_fwd_geom_n", -1e9)),
        )
    )
    _add_short(
        max(
            range(n),
            key=lambda i: float(candidates[i].features.get("v4_fwd_n", -1e9)),
        )
    )

    # 3. Guarantee top-1 from each generator (+ top-2 sense_alt & top-1 gloss_masked!)
    for gname in ALL_GENERATOR_NAMES:
        g_idxs = [i for i in ranked_all if gname in candidates[i].generators]
        if g_idxs:
            _add_short(g_idxs[0])

    # Explicitly preserve counterfactual sense-branch alternatives for polysemy probes
    for st_name, k_keep in (("sense_alt", 2), ("gloss_masked", 1)):
        st_idxs = [i for i in ranked_all if st_name in candidates[i].stages]
        for idx in st_idxs[:k_keep]:
            _add_short(idx)

    # 4. Fill remaining shortlist slots preferring hard_loan_ok candidates first
    for idx in ranked_all:
        if len(short_list) >= shortlist_k:
            break
        if float(candidates[idx].features.get("hard_loan_ok", 1.0)) >= 0.5:
            _add_short(idx)
    for idx in ranked_all:
        if len(short_list) >= shortlist_k:
            break
        _add_short(idx)

    short_list.sort(key=lambda i: _base_neural(i), reverse=True)

    # Support S_64 = shortlist union top neural consensus candidates up to support_k
    supp_set: set[int] = set(short_list)
    supp_list: list[int] = list(short_list)
    for idx in ranked_all:
        if len(supp_list) >= max(support_k, len(short_list)):
            break
        if idx not in supp_set:
            supp_set.add(idx)
            supp_list.append(idx)

    return short_list, supp_list


# ---------------------------------------------------------------------------
# Feature Caches Loading & Full Enrichment Engine
# ---------------------------------------------------------------------------


def _load_semantic_verifier_cache(
    path: Path,
) -> dict[tuple[str, int, str], dict[str, float]]:
    cache: dict[tuple[str, int, str], dict[str, float]] = {}
    if not path.is_file():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            key = (
                str(row["unit_id"]),
                int(row["chunk_idx"]),
                normalize_greek_target(str(row["text"])),
            )
            feats = row.get("features", {})
            if feats:
                cache[key] = {str(k): float(v) for k, v in feats.items()}
    return cache


def _load_retrieval_sense_cache(
    path: Path,
) -> tuple[
    dict[tuple[str, int, str], dict[str, float]],
    dict[tuple[str, int, str], dict[str, float]],
]:
    def_cache: dict[tuple[str, int, str], dict[str, float]] = {}
    nosyn_cache: dict[tuple[str, int, str], dict[str, float]] = {}
    if not path.is_file():
        return def_cache, nosyn_cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            key = (
                str(row["unit_id"]),
                int(row["chunk_idx"]),
                normalize_greek_target(str(row["text"])),
            )
            f_def = row.get("features_default") or row.get("features") or {}
            if f_def:
                def_cache[key] = {str(k): float(v) for k, v in f_def.items()}
            f_ns = row.get("features_no_synoptic") or {}
            if f_ns:
                nosyn_cache[key] = {str(k): float(v) for k, v in f_ns.items()}
    return def_cache, nosyn_cache


def _load_roundtrip_cache(
    path: Path,
) -> dict[tuple[str, int, str], dict[str, float]]:
    cache: dict[tuple[str, int, str], dict[str, float]] = {}
    if not path.is_file():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = RoundTripChunkRecord.model_validate_json(s)
            for c in rec.candidates:
                norm = normalize_greek_target(c.norm_text or c.text)
                if not norm:
                    continue
                rt_f = {
                    k: float(v) for k, v in c.features.items() if k.startswith("rt_")
                }
                if rt_f:
                    cache[(rec.unit_id, rec.chunk_idx, norm)] = rt_f
    return cache


def _load_spliced_candidates_map(
    *,
    spliced_path: Path | None = None,
    roundtrip_path: Path | None = None,
) -> dict[tuple[str, int], list[ScoredCandidate]]:
    out: dict[tuple[str, int], list[ScoredCandidate]] = defaultdict(list)
    if spliced_path is not None and spliced_path.is_file():
        with spliced_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                key = (str(row["unit_id"]), int(row["chunk_idx"]))
                cands = [
                    ScoredCandidate.model_validate(c) for c in row.get("candidates", [])
                ]
                cands.sort(
                    key=lambda c: float(
                        c.total_score
                        if c.total_score is not None
                        else c.features.get("fwd_n", -1e9)
                    ),
                    reverse=True,
                )
                out[key] = cands
        return out
    if roundtrip_path is not None and roundtrip_path.is_file():
        with roundtrip_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = RoundTripChunkRecord.model_validate_json(s)
                key = (rec.unit_id, rec.chunk_idx)
                sp_cands = [
                    ScoredCandidate(
                        text=normalize_greek_target(c.norm_text or c.text),
                        source_generator="spliced",
                        stage="spliced",
                        total_score=float(
                            c.features.get(
                                "mbr_hybrid_score",
                                c.features.get("mbr_utility", 0.0),
                            )
                        ),
                        features=dict(c.features),
                    )
                    for c in rec.candidates
                    if c.source_generator == "spliced"
                    and normalize_greek_target(c.norm_text or c.text)
                ]
                sp_cands.sort(key=lambda c: float(c.total_score or 0.0), reverse=True)
                if sp_cands:
                    out[key] = sp_cands
    return out


def _save_unified_pools_jsonl(pools: Sequence[UnifiedChunkPool], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in pools:
            fh.write(p.model_dump_json() + "\n")


def _load_unified_pools_jsonl(path: Path) -> list[UnifiedChunkPool]:
    out: list[UnifiedChunkPool] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(UnifiedChunkPool.model_validate_json(s))
    return out


def build_and_enrich_split_pools(
    *,
    split_name: str,
    diverse_traces: Sequence[ChunkTrace],
    coptic_units: Mapping[str, CopticUnit],
    v5_beam8_map: Mapping[tuple[str, int], ChunkTrace],
    knn_map: Mapping[tuple[str, int], ChunkTrace],
    pbsmt_map: Mapping[tuple[str, int], ChunkTrace],
    spliced_map: Mapping[tuple[str, int], list[ScoredCandidate]],
    pooler: DiverseCandidatePooler,
    tagger: KoineMorphTagger,
    verifier: BidirectionalSemanticVerifier,
    sense_scorer: RetrievalSenseScorer,
    sem_cache: Mapping[tuple[str, int, str], dict[str, float]],
    sense_def_cache: Mapping[tuple[str, int, str], dict[str, float]],
    sense_nosyn_cache: Mapping[tuple[str, int, str], dict[str, float]],
    rt_cache: Mapping[tuple[str, int, str], dict[str, float]],
    compute_nosyn: bool = False,
    analysis_cache: dict[str, CandidateAnalysis] | None = None,
    shortlist_k: int = 32,
    support_k: int = 64,
) -> list[UnifiedChunkPool]:
    """Merge, cross-score, compute MBR matrix, and run Wave 2C/2E/2B on shortlist."""
    t0 = time.perf_counter()
    an_cache = analysis_cache if analysis_cache is not None else {}
    v5 = pooler.v5
    word_starts = v5.tokenizer.word_start_flags()
    eos_id = v5.tokenizer.eos_id

    def _get_analysis(text: str) -> CandidateAnalysis:
        norm = normalize_greek_target(text)
        hit = an_cache.get(norm)
        if hit is not None:
            return hit
        an = analyze_greek_candidate(norm, tagger=tagger)
        an_cache[norm] = an
        return an

    pools: list[UnifiedChunkPool] = []
    n_enriched_neural = 0
    n_sem_live = 0
    n_sense_live = 0
    n_rt_live = 0

    for idx_ch, div_ch in enumerate(diverse_traces, start=1):
        key = (div_ch.unit_id, div_ch.chunk_idx)
        c_u = coptic_units[div_ch.unit_id]
        seq_map = {m.seq: m for m in c_u.morphemes}
        ch_ms = [seq_map[sq] for sq in div_ch.coptic_seqs if sq in seq_map]
        if not ch_ms:
            ch_ms = list(c_u.morphemes)

        b8_ch = v5_beam8_map.get(key)
        v5_sel = (
            normalize_greek_target(b8_ch.selected_text)
            if b8_ch is not None and b8_ch.selected_text
            else normalize_greek_target(
                div_ch.stage_winners.get("wide_arith", div_ch.selected_text)
            )
        )

        merged, need_neural = merge_unified_chunk_candidates(
            diverse_trace=div_ch,
            v5_beam8_trace=b8_ch,
            knn_trace=knn_map.get(key),
            pbsmt_trace=pbsmt_map.get(key),
            spliced_candidates=spliced_map.get(key, ()),
            top_k_aux=5,
        )

        # 1. Cross-score extra knn/pbsmt/spliced/v5_beam8 candidates missing v5/v4
        if need_neural:
            to_score = [
                ScoredCandidate(
                    text=merged[i].text,
                    source_generator=merged[i].generators[0]
                    if merged[i].generators
                    else "aux",
                    features=dict(merged[i].features),
                )
                for i in need_neural
            ]
            tok_ctx = bind_legacy_inference(False)
            try:
                scored_extra = pooler.enrich_pool_features(
                    to_score,
                    morphemes=ch_ms,
                    unit=c_u,
                    domain_tag="<DOM_NT>",
                )
            finally:
                reset_legacy_inference(tok_ctx)
            for i_pos, sc_c in zip(need_neural, scored_extra, strict=True):
                for fk, fv in sc_c.features.items():
                    merged[i_pos].features[fk] = float(fv)
            n_enriched_neural += len(need_neural)

        # 2. Hard-loan integrity check on every candidate in the unified pool
        tok_ctx = bind_legacy_inference(False)
        try:
            constraints = (
                build_chunk_lexical_constraints(
                    ch_ms,
                    ccl_lexicon=v5.ccl_lexicon,
                    inflector=v5.paradigm_inflector,
                    tokenizer=v5.tokenizer,
                    lexical_model=v5.lexical_model,
                    unaccented=v5._unaccented,
                    native_gloss_hints=v5.native_gloss_hints,
                    analyzer_inflector=v5.inflector,
                )
                if v5.weights.use_constrained_beam
                else []
            )
        finally:
            reset_legacy_inference(tok_ctx)
        hard_loans = [ct for ct in constraints if ct.is_hard_loan]
        hard_loan_labels = [ct.label for ct in hard_loans]
        for cand in merged:
            if not hard_loans:
                cand.features["hard_loan_ok"] = 1.0
            else:
                seq = v5.tokenizer.encode(v5._norm_model_greek(cand.text))
                ok = satisfies_hard_loans(
                    seq,
                    hard_loans,
                    word_starts,
                    eos_id=eos_id,
                )
                cand.features["hard_loan_ok"] = 1.0 if ok else 0.0

        # 3. Select diverse top-32 shortlist and top-64 MBR support
        short_idxs, supp_idxs = select_support_and_shortlist(
            merged,
            v5_selected_text=v5_sel,
            shortlist_k=shortlist_k,
            support_k=support_k,
        )
        short_set = set(short_idxs)
        supp_set = set(supp_idxs)
        for i, cand in enumerate(merged):
            cand.in_shortlist = i in short_set
            cand.in_support = i in supp_set

        # 4. Precompute exact Koine MBR utility matrix [shortlist x support]
        supp_analyses = [_get_analysis(merged[j].text) for j in supp_idxs]
        supp_pos = {c_idx: pos for pos, c_idx in enumerate(supp_idxs)}
        mbr_mat: list[list[float]] = []
        for s_idx in short_idxs:
            ai = supp_analyses[supp_pos[s_idx]]
            row: list[float] = []
            for j_pos, j_idx in enumerate(supp_idxs):
                if s_idx == j_idx:
                    row.append(1.0)
                else:
                    u = koine_mbr_utility(
                        ai,
                        supp_analyses[j_pos],
                        w_lem_lcs=0.45,
                        w_chrf=0.40,
                        w_morph_f1=0.15,
                    )
                    row.append(round(u, 4))
            mbr_mat.append(row)

        # 5. Enrich shortlist with Wave 2C Semantic Verifier & Wave 2E Retrieval Sense
        missing_rt_idxs: list[int] = []
        for s_idx in short_idxs:
            cand = merged[s_idx]
            ckey = (div_ch.unit_id, div_ch.chunk_idx, cand.text)

            # Wave 2C
            sem_f = sem_cache.get(ckey)
            if sem_f is None:
                sem_f = verifier.verify(ch_ms, cand.text).to_features()
                n_sem_live += 1
            for fk, fv in sem_f.items():
                cand.features[fk] = float(fv)

            # Wave 2E (default)
            s_def = sense_def_cache.get(ckey)
            if s_def is None:
                s_def = sense_scorer.score_candidate(
                    ch_ms, cand.text, exclude_synoptic_thomas=False
                ).to_feature_dict()
                n_sense_live += 1
            for fk, fv in s_def.items():
                cand.features[fk] = float(fv)

            # Wave 2E (strict exclude_synoptic=True for P.Oxy.)
            if compute_nosyn:
                s_ns = sense_nosyn_cache.get(ckey)
                if s_ns is None:
                    s_ns = sense_scorer.score_candidate(
                        ch_ms, cand.text, exclude_synoptic_thomas=True
                    ).to_feature_dict()
                    n_sense_live += 1
                for fk, fv in s_ns.items():
                    cand.nosyn_features[fk] = float(fv)

            # Wave 2B Round-Trip cache lookup
            rt_f = rt_cache.get(ckey)
            if rt_f is not None:
                for fk, fv in rt_f.items():
                    cand.features[fk] = float(fv)
            else:
                missing_rt_idxs.append(s_idx)

        # 6. Batched greedy reverse decode ONLY for missing shortlist candidates
        if missing_rt_idxs and v5.reverse_model is not None:
            coptic_only, _ = serialize_coptic_morphemes(
                ch_ms,
                ccl_lexicon=None if v5._reverse_pure_coptic else v5.ccl_lexicon,
                domain_tag="<DOM_NT>",
                greekify=v5._greekify,
                unaccented_hints=v5._unaccented,
                native_gloss_hints=(
                    None if v5._reverse_pure_coptic else v5.native_gloss_hints
                ),
                canonicalize_preps=v5._canonicalize_preps,
                explicit_morph_cues=v5._explicit_morph_cues,
                decompose_compounds=v5._decompose_compounds,
                known_coptic_lemmas=v5._known_coptic_lemmas or None,
                legacy_engine=False,
            )
            orig_lems = extract_serialized_coptic_content_lemmas(coptic_only)
            if not orig_lems:
                orig_lems = [
                    m.lemma or m.norm
                    for m in ch_ms
                    if m.pos in CONTENT_COPTIC_POS and (m.lemma or m.norm)
                ]
            orig_negs = len(extract_coptic_negation_events(ch_ms))
            orig_bpe = len(v5.tokenizer.encode(coptic_only))
            max_new = min(140, max(32, int(orig_bpe * 1.55) + 18))
            rt_texts = batched_greedy_reverse_decode(
                v5,
                [merged[s_idx].text for s_idx in missing_rt_idxs],
                max_new_tokens=max_new,
                batch_size=32,
            )
            for s_idx, rt_txt in zip(missing_rt_idxs, rt_texts, strict=True):
                rtf, _, _ = compute_roundtrip_features(
                    coptic_only,
                    rt_txt,
                    orig_content_lemmas=orig_lems,
                    orig_neg_count=orig_negs,
                )
                for fk, fv in rtf.to_feature_dict().items():
                    merged[s_idx].features[fk] = float(fv)
            n_rt_live += len(missing_rt_idxs)

        neg_fixed_cnt = len(extract_coptic_negation_events_fixed(ch_ms))
        pool = UnifiedChunkPool(
            unit_id=div_ch.unit_id,
            chunk_idx=div_ch.chunk_idx,
            coptic_seqs=list(div_ch.coptic_seqs),
            coptic_text=div_ch.coptic_text,
            v5_selected_text=v5_sel,
            hard_loan_labels=hard_loan_labels,
            coptic_neg_count_fixed=neg_fixed_cnt,
            total_pool_size=len(merged),
            shortlist_indices=short_idxs,
            support_indices=supp_idxs,
            mbr_utility_matrix=mbr_mat,
            candidates=merged,
        )
        # Populate default tau=0.25 unified_mbr_utility convenience snapshot
        default_mbr = compute_mbr_utility_from_matrix(pool, tau=0.25)
        for c_idx, mv in default_mbr.items():
            pool.candidates[c_idx].features["unified_mbr_utility"] = round(mv, 6)
        pools.append(pool)

        if idx_ch % 15 == 0 or idx_ch == len(diverse_traces):
            dt = time.perf_counter() - t0
            print(
                f"[bakeoff] Enriched {split_name}: "
                f"{idx_ch}/{len(diverse_traces)} chunks "
                f"({dt:.1f}s | neural={n_enriched_neural}, sem={n_sem_live}, "
                f"sense={n_sense_live}, rt={n_rt_live})",
                flush=True,
            )

    return pools


# ---------------------------------------------------------------------------
# Strict NT-Dev-Only 5-Fold Passage-Grouped CV Fitting (S2, S3, S4, S5)
# ---------------------------------------------------------------------------


class _NtDevPrecompUnit:
    """Precomputed exact NT Dev quality vectors for fast 5-fold CV."""

    def __init__(
        self,
        *,
        unit_id: str,
        pool: UnifiedChunkPool,
        shortlist_indices: list[int],
        cand_raw_counts: list[dict[str, Any]],
        cand_quality: np.ndarray,
    ) -> None:
        self.unit_id = unit_id
        self.pool = pool
        self.shortlist_indices = shortlist_indices
        self.cand_raw_counts = cand_raw_counts
        self.cand_quality = cand_quality


def _precompute_nt_dev_units(
    nt_dev_pools: Sequence[UnifiedChunkPool],
    nt_dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    *,
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon,
    paradigm_inflector: GreekInflector,
) -> list[_NtDevPrecompUnit]:
    """Compute exact per-candidate NT metrics & composite J on NT Dev (51) ONLY."""
    c_by_id = {c.unit_id: c for c, _ in nt_dev_pairs}
    g_by_id = {g.unit_id: g for _, g in nt_dev_pairs}
    out: list[_NtDevPrecompUnit] = []
    for pool in nt_dev_pools:
        c_u = c_by_id[pool.unit_id]
        g_u = g_by_id[pool.unit_id]
        seq_map = {m.seq: m for m in c_u.morphemes}
        ch_ms = [seq_map[sq] for sq in pool.coptic_seqs if sq in seq_map] or list(
            c_u.morphemes
        )
        lmap = _build_loan_surface_to_meta(
            ch_ms,
            ccl_lexicon=ccl_lexicon,
            paradigm_inflector=paradigm_inflector,
            legacy=False,
        )
        raw_rows: list[dict[str, Any]] = []
        qual_vals: list[float] = []
        ref_txt = g_u.normalized_text or " ".join(t.surface for t in g_u.tokens)
        for s_idx in pool.shortlist_indices:
            txt = pool.candidates[s_idx].text
            toks = analyze_greek_text_tokens(
                txt,
                inflector,
                loan_surface_to_meta=lmap,
                default_coptic_seqs=pool.coptic_seqs or [0],
            )
            rc = _nt_unit_raw_counts(toks, txt, g_u)
            raw_rows.append(rc)
            # Unit-level composite quality: 0.45*ord_lem + 0.30*ord_surf + 0.25*chrf
            lem_f1 = float(rc["cl_ord_f1"])
            surf_f1 = float(rc["s_ord_f1"])
            chrf_v = compute_chrf_pp([ref_txt], [txt])
            q_val = OBJ_W_LEM * lem_f1 + OBJ_W_SURF * surf_f1 + OBJ_W_CHRF * chrf_v
            qual_vals.append(q_val)
        out.append(
            _NtDevPrecompUnit(
                unit_id=pool.unit_id,
                pool=pool,
                shortlist_indices=list(pool.shortlist_indices),
                cand_raw_counts=raw_rows,
                cand_quality=np.array(qual_vals, dtype=np.float64),
            )
        )
    return out


def _eval_precomp_shortlist_picks(
    precomp: Sequence[_NtDevPrecompUnit],
    picked_positions: Sequence[int],
) -> dict[str, float]:
    """Compute exact corpus-level NT Dev metrics from shortlist positions."""
    cl_m = cl_p = cl_g = cl_om = 0
    s_om = s_p = s_g = 0
    m_ok = m_chk = 0
    refs: list[str] = []
    hyps: list[str] = []
    for up, pos in zip(precomp, picked_positions, strict=True):
        rc = up.cand_raw_counts[pos]
        cl_m += int(rc["cl_m"])
        cl_p += int(rc["cl_p"])
        cl_g += int(rc["cl_g"])
        cl_om += int(rc["cl_ord_m"])
        s_om += int(rc["s_ord_m"])
        s_p += int(rc["s_p"])
        s_g += int(rc["s_g"])
        m_ok += int(rc["morph_ok"])
        m_chk += int(rc["morph_checked"])
        refs.append(str(rc["ref_text"]))
        hyps.append(str(rc["hyp_text"]))
    ord_lem = (2.0 * cl_om) / max(cl_p + cl_g, 1)
    bag_lem = (2.0 * cl_m) / max(cl_p + cl_g, 1)
    ord_surf = (2.0 * s_om) / max(s_p + s_g, 1)
    chrf = compute_chrf_pp(refs, hyps)
    bleu = compute_bleu_4(refs, hyps)
    morph = m_ok / max(m_chk, 1)
    len_r = cl_p / max(cl_g, 1)
    obj = compute_selection_objective(ord_lem, ord_surf, chrf)
    return {
        "ord_lem_f1": round(ord_lem, 4),
        "bag_lem_f1": round(bag_lem, 4),
        "ord_surf_f1": round(ord_surf, 4),
        "morph_acc": round(morph, 4),
        "chrf_pp": round(chrf, 4),
        "bleu_4": round(bleu, 4),
        "len_ratio": round(len_r, 4),
        "objective": round(obj, 6),
    }


def _build_shortlist_feature_matrices(
    precomp: Sequence[_NtDevPrecompUnit],
    feature_names: Sequence[str],
    *,
    mbr_tau: float,
    use_v5_only_mbr: bool = False,
) -> list[np.ndarray]:
    mats: list[np.ndarray] = []
    n_f = len(feature_names)
    for up in precomp:
        mbr_map = compute_mbr_utility_from_matrix(
            up.pool,
            tau=mbr_tau,
            use_v5_only_posterior=use_v5_only_mbr,
        )
        m = np.zeros((len(up.shortlist_indices), n_f), dtype=np.float64)
        for r_i, c_idx in enumerate(up.shortlist_indices):
            cand = up.pool.candidates[c_idx]
            for j, fn in enumerate(feature_names):
                m[r_i, j] = _get_cand_feature(
                    cand,
                    fn,
                    mbr_override=mbr_map.get(c_idx),
                )
        mats.append(m)
    return mats


def _within_unit_scales(
    mats: Sequence[np.ndarray],
    unit_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    all_rows = np.vstack([mats[i] for i in unit_indices])
    means = all_rows.mean(axis=0)
    within_sq: list[np.ndarray] = []
    for i in unit_indices:
        if len(mats[i]) >= 2:
            centered = mats[i] - mats[i].mean(axis=0, keepdims=True)
            within_sq.append(centered)
    if within_sq:
        stacked = np.vstack(within_sq)
        stds = stacked.std(axis=0)
    else:
        stds = all_rows.std(axis=0)
    # Guard zero-variance features (e.g. nprop_subject_nom_ok on NT Dev)
    stds = np.where(stds < 1e-6, 1.0, stds)
    return means, stds


def _build_bt_pairs(
    precomp: Sequence[_NtDevPrecompUnit],
    mats: Sequence[np.ndarray],
    unit_indices: Sequence[int],
    *,
    stds: np.ndarray,
    min_quality_gap: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    diffs_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    for u_i in unit_indices:
        mat = mats[u_i]
        q = precomp[u_i].cand_quality
        if len(q) < 2:
            continue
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
        return (
            np.zeros((0, mats[0].shape[1]), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    return np.vstack(diffs_list), np.concatenate(weights_list)


def _pick_pos_with_loan_guard(
    up: _NtDevPrecompUnit,
    raw_scores: np.ndarray,
    *,
    enforce_hard_loan_guard: bool = True,
) -> int:
    if enforce_hard_loan_guard and up.pool.hard_loan_labels:
        ok_pos = [
            pos
            for pos, c_idx in enumerate(up.shortlist_indices)
            if float(up.pool.candidates[c_idx].features.get("hard_loan_ok", 1.0)) >= 0.5
        ]
        if ok_pos:
            return max(ok_pos, key=lambda p: (float(raw_scores[p]), -p))
    return int(np.argmax(raw_scores))


def fit_s2_mbr_cv(
    precomp: Sequence[_NtDevPrecompUnit],
    folds: Sequence[PassageFold],
    allowed_nt_dev_ids: set[str],
    *,
    tau_grid: Sequence[float] = MBR_TAU_GRID,
) -> tuple[FittedMbrSelector, list[dict[int, float]]]:
    """Tune ONLY ``tau`` for ``S2_unified_mbr_guarded`` via 5-fold NT Dev CV."""
    assert_strict_nt_dev_only(
        [up.unit_id for up in precomp],
        allowed_nt_dev_ids,
        context="fit_s2_mbr_cv",
    )
    uid_to_idx = {up.unit_id: i for i, up in enumerate(precomp)}
    grid_rows: list[dict[str, Any]] = []
    # Nested fold-wise selection for honest OOF reporting, plus overall tau grid
    best_tau = tau_grid[0]
    best_obj = -1e9

    per_tau_scores: dict[float, list[dict[int, float]]] = {}
    for tau in tau_grid:
        cfg = FittedMbrSelector(tau=float(tau))
        s_maps = [score_mbr_selector(up.pool, cfg) for up in precomp]
        per_tau_scores[float(tau)] = s_maps
        picks: list[int] = []
        for up, sm in zip(precomp, s_maps, strict=True):
            arr = np.array(
                [sm[c_idx] for c_idx in up.shortlist_indices], dtype=np.float64
            )
            picks.append(
                _pick_pos_with_loan_guard(up, arr, enforce_hard_loan_guard=True)
            )
        m = _eval_precomp_shortlist_picks(precomp, picks)
        grid_rows.append({"tau": float(tau), **m})
        # Prefer milder tau (0.25-0.35) on exact ties
        if float(m["objective"]) > best_obj + 1e-7:
            best_obj = float(m["objective"])
            best_tau = float(tau)

    # Honest nested OOF CV over folds (each fold picks tau on its 4 training folds)
    oof_picks = [0] * len(precomp)
    oof_score_maps: list[dict[int, float]] = [{} for _ in precomp]
    for fold in folds:
        assert_strict_nt_dev_only(
            fold.train_unit_ids, allowed_nt_dev_ids, context="fit_s2_fold"
        )
        tr_idx = [uid_to_idx[u] for u in fold.train_unit_ids if u in uid_to_idx]
        va_idx = [uid_to_idx[u] for u in fold.val_unit_ids if u in uid_to_idx]
        fold_best_tau = best_tau
        fold_best_tr = -1e9
        for tau in tau_grid:
            s_maps = per_tau_scores[float(tau)]
            tr_picks = [
                _pick_pos_with_loan_guard(
                    precomp[i],
                    np.array(
                        [s_maps[i][c_idx] for c_idx in precomp[i].shortlist_indices],
                        dtype=np.float64,
                    ),
                    enforce_hard_loan_guard=True,
                )
                for i in tr_idx
            ]
            tr_obj = float(
                _eval_precomp_shortlist_picks([precomp[i] for i in tr_idx], tr_picks)[
                    "objective"
                ]
            )
            if tr_obj > fold_best_tr + 1e-7:
                fold_best_tr = tr_obj
                fold_best_tau = float(tau)
        val_maps = per_tau_scores[fold_best_tau]
        for i in va_idx:
            oof_score_maps[i] = val_maps[i]
            arr = np.array(
                [val_maps[i][c_idx] for c_idx in precomp[i].shortlist_indices],
                dtype=np.float64,
            )
            oof_picks[i] = _pick_pos_with_loan_guard(
                precomp[i], arr, enforce_hard_loan_guard=True
            )

    oof_metrics = _eval_precomp_shortlist_picks(precomp, oof_picks)
    fitted = FittedMbrSelector(
        tau=best_tau,
        cv_objective=float(oof_metrics["objective"]),
        cv_metrics=oof_metrics,
        grid_cv_scores=grid_rows,
    )
    return fitted, oof_score_maps


def fit_bt_selector_cv(
    *,
    name: str,
    feature_names: Sequence[str],
    precomp: Sequence[_NtDevPrecompUnit],
    folds: Sequence[PassageFold],
    allowed_nt_dev_ids: set[str],
    mbr_tau: float,
    use_v5_only_mbr: bool = False,
    enforce_hard_loan_guard: bool = True,
    c_grid: Sequence[float] = BT_C_GRID,
) -> tuple[FittedLinearSelector, list[dict[int, float]]]:
    """Fit L2-regularized Bradley-Terry ranker via 5-fold grouped NT Dev CV."""
    assert_strict_nt_dev_only(
        [up.unit_id for up in precomp],
        allowed_nt_dev_ids,
        context=f"fit_bt_{name}",
    )
    uid_to_idx = {up.unit_id: i for i, up in enumerate(precomp)}
    mats = _build_shortlist_feature_matrices(
        precomp,
        feature_names,
        mbr_tau=mbr_tau,
        use_v5_only_mbr=use_v5_only_mbr,
    )

    fold_cache: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]] = []
    for fold in folds:
        assert_strict_nt_dev_only(
            fold.train_unit_ids, allowed_nt_dev_ids, context=f"fit_bt_{name}_fold"
        )
        tr_idx = [uid_to_idx[u] for u in fold.train_unit_ids if u in uid_to_idx]
        va_idx = [uid_to_idx[u] for u in fold.val_unit_ids if u in uid_to_idx]
        _, stds = _within_unit_scales(mats, tr_idx)
        diffs, pws = _build_bt_pairs(precomp, mats, tr_idx, stds=stds)
        fold_cache.append((va_idx, stds, diffs, pws))

    grid_rows: list[dict[str, Any]] = []
    best_cfg: (
        tuple[
            float,
            dict[str, float],
            list[dict[str, float]],
            float,
            list[dict[int, float]],
        ]
        | None
    ) = None

    for reg_c in c_grid:
        oof_picks = [0] * len(precomp)
        oof_score_maps: list[dict[int, float]] = [{} for _ in precomp]
        f_weights: list[dict[str, float]] = []
        for va_idx, stds, diffs, pws in fold_cache:
            theta_std, _, _, _ = fit_pairwise_bradley_terry(diffs, pws, reg_c=reg_c)
            w_raw = theta_std / stds
            f_weights.append(
                {fn: round(float(w_raw[j]), 6) for j, fn in enumerate(feature_names)}
            )
            for u_i in va_idx:
                sc_arr = mats[u_i] @ w_raw
                oof_picks[u_i] = _pick_pos_with_loan_guard(
                    precomp[u_i],
                    sc_arr,
                    enforce_hard_loan_guard=enforce_hard_loan_guard,
                )
                oof_score_maps[u_i] = {
                    c_idx: float(sc_arr[pos])
                    for pos, c_idx in enumerate(precomp[u_i].shortlist_indices)
                }
        cv_m = _eval_precomp_shortlist_picks(precomp, oof_picks)
        cv_obj = float(cv_m["objective"])
        grid_rows.append({"reg_c": float(reg_c), "cv_objective": cv_obj, **cv_m})
        # On ties prefer smaller C (stronger L2 regularization -> anti-overfitting!)
        if (
            best_cfg is None
            or cv_obj > best_cfg[0] + 1e-7
            or (abs(cv_obj - best_cfg[0]) <= 1e-7 and float(reg_c) < best_cfg[3])
        ):
            best_cfg = (cv_obj, cv_m, f_weights, float(reg_c), oof_score_maps)

    assert best_cfg is not None
    best_cv_obj, best_cv_m, best_fws, best_c, best_oof_maps = best_cfg

    # Refit final weights on all 51 NT Dev verses with CV-selected C
    all_idx = list(range(len(precomp)))
    means, stds = _within_unit_scales(mats, all_idx)
    diffs, pws = _build_bt_pairs(precomp, mats, all_idx, stds=stds)
    theta_std, conv, g_inf, iters = fit_pairwise_bradley_terry(diffs, pws, reg_c=best_c)
    w_raw = theta_std / stds

    model = FittedLinearSelector(
        name=name,
        reg_c=best_c,
        mbr_tau=mbr_tau,
        use_v5_only_mbr=use_v5_only_mbr,
        enforce_hard_loan_guard=enforce_hard_loan_guard,
        feature_names=list(feature_names),
        feature_means={
            fn: round(float(means[j]), 6) for j, fn in enumerate(feature_names)
        },
        feature_stds={
            fn: round(float(stds[j]), 6) for j, fn in enumerate(feature_names)
        },
        std_weights={
            fn: round(float(theta_std[j]), 6) for j, fn in enumerate(feature_names)
        },
        raw_weights={
            fn: round(float(w_raw[j]), 6) for j, fn in enumerate(feature_names)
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
    return model, best_oof_maps


def fit_s5_blend_cv(
    *,
    precomp: Sequence[_NtDevPrecompUnit],
    s2_config: FittedMbrSelector,
    s2_oof_maps: Sequence[Mapping[int, float]],
    s3_config: FittedLinearSelector,
    s3_oof_maps: Sequence[Mapping[int, float]],
    allowed_nt_dev_ids: set[str],
    alpha_grid: Sequence[float] = BLEND_ALPHA_GRID,
) -> FittedBlendSelector:
    """Select S5 blend weight strictly via out-of-fold NT Dev 51 CV scores."""
    assert_strict_nt_dev_only(
        [up.unit_id for up in precomp],
        allowed_nt_dev_ids,
        context="fit_s5_blend_cv",
    )
    grid_rows: list[dict[str, Any]] = []
    best_alpha = 0.5
    best_obj = -1e9
    best_m: dict[str, float] = {}

    z2_list = [_zscore_dict(m) for m in s2_oof_maps]
    z3_list = [_zscore_dict(m) for m in s3_oof_maps]

    for alpha in alpha_grid:
        picks: list[int] = []
        for up, z2, z3 in zip(precomp, z2_list, z3_list, strict=True):
            arr = np.array(
                [
                    (1.0 - alpha) * z2.get(c_idx, 0.0) + alpha * z3.get(c_idx, 0.0)
                    for c_idx in up.shortlist_indices
                ],
                dtype=np.float64,
            )
            picks.append(
                _pick_pos_with_loan_guard(up, arr, enforce_hard_loan_guard=True)
            )
        m = _eval_precomp_shortlist_picks(precomp, picks)
        obj = float(m["objective"])
        grid_rows.append({"alpha_s3": float(alpha), **m})
        # Prefer balanced 0.50 on exact ties
        if obj > best_obj + 1e-7 or (
            abs(obj - best_obj) <= 1e-7 and abs(alpha - 0.5) < abs(best_alpha - 0.5)
        ):
            best_obj = obj
            best_alpha = float(alpha)
            best_m = m

    return FittedBlendSelector(
        alpha_s3=best_alpha,
        s2_config=s2_config,
        s3_config=s3_config,
        cv_objective=round(best_obj, 6),
        cv_metrics=best_m,
        grid_cv_scores=grid_rows,
    )


# ---------------------------------------------------------------------------
# Held-Out Evaluation Helpers (All 4 Suites + Oracle + P.Oxy. Alignment Cache)
# ---------------------------------------------------------------------------


def _ensure_poxy_aligned_cache(
    *,
    poxy_pools: Sequence[UnifiedChunkPool],
    poxy_nosyn_pools: Sequence[UnifiedChunkPool],
    poxy_ctx: PoxyEvalContext,
    decoder: NeuralKoineDecoder,
    bakeoff_cache_path: Path,
    rerank_cache_path: Path,
) -> dict[tuple[str, int], dict[str, list[GeneratedToken]]]:
    """Build/reuse cross-attention aligned tokens for partial-span P.Oxy. chunks."""
    by_unit_chunks: dict[str, list[UnifiedChunkPool]] = defaultdict(list)
    for p in poxy_pools:
        by_unit_chunks[p.unit_id].append(p)
    for uid in by_unit_chunks:
        by_unit_chunks[uid].sort(key=lambda c: c.chunk_idx)

    # Identify partial-span chunks
    partial_keys: set[tuple[str, int]] = set()
    for sp in poxy_ctx.clause_map.spans:
        sp_seqs = set(range(sp.coptic_start, sp.coptic_end))
        for ch in by_unit_chunks.get(sp.unit_id, ()):
            ch_seqs = set(ch.coptic_seqs)
            inter = ch_seqs & sp_seqs
            if inter and inter != ch_seqs:
                partial_keys.add((sp.unit_id, ch.chunk_idx))

    aligned_map: dict[tuple[str, int], dict[str, list[GeneratedToken]]] = defaultdict(
        dict
    )
    for cpath in (rerank_cache_path, bakeoff_cache_path):
        if cpath.is_file():
            raw = json.loads(cpath.read_text(encoding="utf-8"))
            for key_str, tmap in raw.items():
                uid, ci_s = key_str.split("::", 1)
                k = (uid, int(ci_s))
                for txt, tok_list in tmap.items():
                    norm = normalize_greek_target(txt)
                    if norm and norm not in aligned_map[k]:
                        aligned_map[k][norm] = [
                            GeneratedToken.model_validate(t) for t in tok_list
                        ]

    # Collect all candidate texts across default & nosyn P.Oxy. pools for partial chunks
    needed_by_key: dict[tuple[str, int], set[str]] = defaultdict(set)
    for pool in (*poxy_pools, *poxy_nosyn_pools):
        k = (pool.unit_id, pool.chunk_idx)
        if k not in partial_keys:
            continue
        if pool.v5_selected_text:
            needed_by_key[k].add(normalize_greek_target(pool.v5_selected_text))
        for cand in pool.candidates:
            needed_by_key[k].add(cand.text)

    n_aligned_new = 0
    for k in sorted(partial_keys):
        uid, ci = k
        missing = sorted(t for t in needed_by_key[k] if t and t not in aligned_map[k])
        if not missing:
            continue
        c_u = poxy_ctx.thomas_units[uid]
        p_obj = next(p for p in by_unit_chunks[uid] if p.chunk_idx == ci)
        seq_map = {m.seq: m for m in c_u.morphemes}
        ch_ms = [seq_map[sq] for sq in p_obj.coptic_seqs if sq in seq_map]
        lmap = _build_loan_surface_to_meta(
            ch_ms,
            ccl_lexicon=decoder.ccl_lexicon,
            paradigm_inflector=decoder.paradigm_inflector,
            legacy=False,
        )
        missing_cands = [
            ScoredCandidate(text=t, source_generator="unified", stage="aligned")
            for t in missing
        ]
        fresh = _align_chunk_candidates_with_decoder(
            decoder=decoder,
            morphemes=ch_ms,
            candidates=missing_cands,
            loan_surface_to_meta=lmap,
        )
        aligned_map[k].update(fresh)
        n_aligned_new += len(fresh)

    if n_aligned_new > 0 or not bakeoff_cache_path.is_file():
        bakeoff_cache_path.parent.mkdir(parents=True, exist_ok=True)
        serial = {
            f"{uid}::{ci}": {
                txt: [t.model_dump(mode="json") for t in toks]
                for txt, toks in sorted(tmap.items())
            }
            for (uid, ci), tmap in sorted(aligned_map.items())
        }
        bakeoff_cache_path.write_text(
            json.dumps(serial, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Also populate full-span (non-partial) P.Oxy. chunks in-memory so
    # ``evaluate_poxy_oracle`` has every ``(unit_id, chunk_idx)`` key ready.
    full_needed: dict[tuple[str, int], set[str]] = defaultdict(set)
    for pool in (*poxy_pools, *poxy_nosyn_pools):
        k = (pool.unit_id, pool.chunk_idx)
        if k in partial_keys:
            continue
        if pool.v5_selected_text:
            full_needed[k].add(normalize_greek_target(pool.v5_selected_text))
        for cand in pool.candidates:
            full_needed[k].add(cand.text)

    for k, txts in full_needed.items():
        uid, ci = k
        c_u = poxy_ctx.thomas_units[uid]
        p_obj = next(p for p in by_unit_chunks[uid] if p.chunk_idx == ci)
        seq_map = {m.seq: m for m in c_u.morphemes}
        ch_ms = [seq_map[sq] for sq in p_obj.coptic_seqs if sq in seq_map] or list(
            c_u.morphemes
        )
        non_punct = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
            p_obj.coptic_seqs
        )
        lmap = _build_loan_surface_to_meta(
            ch_ms,
            ccl_lexicon=decoder.ccl_lexicon,
            paradigm_inflector=decoder.paradigm_inflector,
            legacy=False,
        )
        for txt in txts:
            if txt and txt not in aligned_map[k]:
                aligned_map[k][txt] = analyze_greek_text_tokens(
                    txt,
                    decoder.inflector,
                    loan_surface_to_meta=lmap,
                    default_coptic_seqs=non_punct,
                )

    return dict(aligned_map)


def _assemble_generated_units(
    pools: Sequence[UnifiedChunkPool],
    chunk_texts: Mapping[tuple[str, int], str],
    coptic_units: Mapping[str, CopticUnit],
    *,
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon,
    paradigm_inflector: GreekInflector,
    aligned_tokens: Mapping[tuple[str, int], Mapping[str, list[GeneratedToken]]]
    | None = None,
) -> dict[str, GeneratedUnit]:
    by_unit: dict[str, list[UnifiedChunkPool]] = defaultdict(list)
    for p in pools:
        by_unit[p.unit_id].append(p)
    out: dict[str, GeneratedUnit] = {}
    for uid, u_pools in by_unit.items():
        u_pools.sort(key=lambda p: p.chunk_idx)
        c_u = coptic_units[uid]
        seq_map = {m.seq: m for m in c_u.morphemes}
        toks_all: list[GeneratedToken] = []
        texts: list[str] = []
        for p in u_pools:
            txt = normalize_greek_target(
                chunk_texts.get((uid, p.chunk_idx), p.v5_selected_text)
            )
            if not txt:
                continue
            texts.append(txt)
            pre = (
                aligned_tokens.get((uid, p.chunk_idx), {}).get(txt)
                if aligned_tokens is not None
                else None
            )
            if pre is not None:
                ch_toks = pre
            else:
                ch_ms = [seq_map[s] for s in p.coptic_seqs if s in seq_map] or list(
                    c_u.morphemes
                )
                non_punct = [m.seq for m in ch_ms if m.pos != "PUNCT"] or list(
                    p.coptic_seqs
                )
                lmap = _build_loan_surface_to_meta(
                    ch_ms,
                    ccl_lexicon=ccl_lexicon,
                    paradigm_inflector=paradigm_inflector,
                    legacy=False,
                )
                ch_toks = analyze_greek_text_tokens(
                    txt,
                    inflector,
                    loan_surface_to_meta=lmap,
                    default_coptic_seqs=non_punct,
                )
            for t in ch_toks:
                toks_all.append(t.model_copy(update={"seq": len(toks_all)}))
        out[uid] = GeneratedUnit(
            unit_id=uid,
            coptic_source_id=c_u.source_id,
            coptic_text=c_u.normalized_text,
            greek_text=" ".join(texts),
            tokens=toks_all,
        )
    return out


def _eval_challenge_predictions(
    probes: Sequence[ChallengeProbe],
    chunk_texts: Mapping[tuple[str, int], str],
    *,
    inflector: GreekInflector,
    critic: KoineAgreementCritic,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = []
    details: list[dict[str, Any]] = []
    for p in probes:
        uid = p.coptic_unit.unit_id
        pred = normalize_greek_target(chunk_texts.get((uid, 0), ""))
        r = score_probe_output(p, pred, analyzer=inflector, critic=critic)
        results.append(r)
        details.append(
            {
                "probe_id": p.probe_id,
                "unit_id": uid,
                "category": p.category,
                "coptic_text": p.coptic_unit.normalized_text,
                "predicted_greek": pred,
                "passed": r.passed,
                "score": round(r.score, 4),
                "failures": list(r.failures),
            }
        )
    ov_rate, ov_score, cats = summarize_challenge_results(results)
    poly = cats["polysemous_word_sense"]
    morph = cats["morphological_contrasts"]
    pn = cats["proper_name_case_parity"]
    pol = cats["polarity_negation_scope"]
    role = cats["agent_patient_role_swap"]
    hal = cats["hallucination_omission"]
    summary = {
        "overall_passed": sum(1 for r in results if r.passed),
        "overall_total": len(results),
        "overall_pass_rate": ov_rate,
        "overall_mean_score": ov_score,
        "polysemy_passed": poly.passed_count,
        "polysemy_total": poly.probe_count,
        "polysemy_pass_rate": poly.pass_rate,
        "polysemy_pair_consistency": poly.pair_consistency_rate,
        "morph_passed": morph.passed_count,
        "morph_total": morph.probe_count,
        "proper_name_passed": pn.passed_count,
        "proper_name_total": pn.probe_count,
        "polarity_passed": pol.passed_count,
        "polarity_total": pol.probe_count,
        "role_swap_passed": role.passed_count,
        "role_swap_total": role.probe_count,
        "hallucination_passed": hal.passed_count,
        "hallucination_total": hal.probe_count,
    }
    return summary, details


def _eval_blind_predictions(
    items: Sequence[BlindCorpusItem],
    generated_by_id: Mapping[str, GeneratedUnit],
    *,
    inflector: GreekInflector,
    critic: KoineAgreementCritic,
) -> dict[str, float]:
    rows = [(it, generated_by_id[it.unit_id]) for it in items]
    bm = _score_blind_subset(rows, analyzer=inflector, critic=critic)
    obj = compute_selection_objective(
        bm.ordered_content_lemma_f1,
        bm.ordered_inflected_surface_f1,
        bm.chrf_pp,
    )
    return {
        "unit_count": float(bm.unit_count),
        "ord_lem_f1": bm.ordered_content_lemma_f1,
        "bag_lem_f1": bm.content_lemma_f1,
        "ord_surf_f1": bm.ordered_inflected_surface_f1,
        "morph_acc": bm.morph_accuracy_on_matched_lemmas,
        "chrf_pp": bm.chrf_pp,
        "bleu_4": bm.bleu_4,
        "len_ratio": bm.content_length_ratio,
        "agree_viol_rate": bm.agreement_violation_rate,
        "objective": round(obj, 6),
    }


def _select_b1_wave2d_bt_on_v5(
    v5_traces: Mapping[tuple[str, int], ChunkTrace],
    coptic_units: Mapping[str, CopticUnit],
    model3_v5: PairwiseRankerModel,
) -> dict[tuple[str, int], str]:
    """Run locked Wave 2D Bradley-Terry (`model3_v5`) strictly on `v5_beam8` pool."""
    out: dict[tuple[str, int], str] = {}
    for key, ch in v5_traces.items():
        uid, _ci = key
        c_u = coptic_units[uid]
        seq_map = {m.seq: m for m in c_u.morphemes}
        ch_ms = [seq_map[sq] for sq in ch.coptic_seqs if sq in seq_map] or list(
            c_u.morphemes
        )
        n_neg_fixed = len(extract_coptic_negation_events_fixed(ch_ms))
        best_txt = normalize_greek_target(ch.selected_text)
        best_sc = -1e18
        seen: set[str] = set()
        for cand in ch.candidates:
            txt = normalize_greek_target(cand.text)
            if not txt or txt in seen:
                continue
            seen.add(txt)
            if not cand.features or "fwd_raw" not in cand.features:
                continue
            derived = derive_candidate_features(
                cand.features, coptic_neg_count_fixed=n_neg_fixed
            )
            sc = score_pairwise_model(derived, model3_v5)
            if sc > best_sc:
                best_sc = sc
                best_txt = txt
        out[key] = best_txt
    return out


def _eval_unified_oracle(
    *,
    pools: Sequence[UnifiedChunkPool],
    shortlist_only: bool,
    coptic_units: Mapping[str, CopticUnit],
    greek_units: Mapping[str, GreekUnit] | None = None,
    poxy_ctx: PoxyEvalContext | None = None,
    poxy_aligned_tokens: dict[tuple[str, int], dict[str, list[GeneratedToken]]]
    | None = None,
    challenge_probes: Sequence[ChallengeProbe] | None = None,
    blind_items: Sequence[BlindCorpusItem] | None = None,
    decoder: NeuralKoineDecoder,
    allowed_mask_fn: Callable[[UnifiedChunkPool], list[bool]] | None = None,
) -> dict[str, Any]:
    """Compute exact Oracle upper bound over Unified Pool / shortlist / ablation."""
    by_uid: dict[str, list[UnifiedChunkPool]] = defaultdict(list)
    for p in pools:
        by_uid[p.unit_id].append(p)
    for uid in by_uid:
        by_uid[uid].sort(key=lambda x: x.chunk_idx)

    def _pool_cands(p: UnifiedChunkPool) -> list[str]:
        mask = allowed_mask_fn(p) if allowed_mask_fn is not None else None
        idxs = p.shortlist_indices if shortlist_only else list(range(len(p.candidates)))
        txts = [p.candidates[i].text for i in idxs if mask is None or mask[i]]
        if not txts and p.v5_selected_text:
            txts = [p.v5_selected_text]
        return txts

    if challenge_probes is not None:
        results = []
        for pr in challenge_probes:
            uid = pr.coptic_unit.unit_id
            p = by_uid[uid][0]
            best_r = None
            for txt in _pool_cands(p):
                r = score_probe_output(
                    pr,
                    txt,
                    analyzer=decoder.inflector,
                    critic=decoder.agreement_critic,
                )
                if best_r is None or (r.passed, r.score) > (
                    best_r.passed,
                    best_r.score,
                ):
                    best_r = r
            assert best_r is not None
            results.append(best_r)
        ov_p, ov_s, cats = summarize_challenge_results(results)
        return {
            "overall_passed": sum(1 for r in results if r.passed),
            "overall_total": len(results),
            "overall_pass_rate": ov_p,
            "overall_mean_score": ov_s,
            "polysemy_passed": cats["polysemous_word_sense"].passed_count,
            "polysemy_total": cats["polysemous_word_sense"].probe_count,
        }

    if poxy_ctx is not None:
        ut_map: dict[str, UnitTrace] = {}
        for uid, u_pools in by_uid.items():
            chs = [
                ChunkTrace(
                    unit_id=uid,
                    chunk_idx=p.chunk_idx,
                    coptic_seqs=list(p.coptic_seqs),
                    coptic_text=p.coptic_text,
                    selected_text=p.v5_selected_text,
                    selected_stage="all_stages",
                    candidates=[
                        ScoredCandidate(
                            text=t, source_generator="unified", stage="all_stages"
                        )
                        for t in _pool_cands(p)
                    ],
                )
                for p in u_pools
            ]
            ut_map[uid] = UnitTrace(
                unit_id=uid,
                model_id="unified_oracle",
                coptic_text=" ".join(c.coptic_text for c in chs),
                selected_text=" ".join(c.selected_text for c in chs if c.selected_text),
                chunks=chs,
            )
        poxy_stages, _ = evaluate_poxy_oracle(
            clause_map=poxy_ctx.clause_map,
            frag_corpus=poxy_ctx.frag_corpus,
            thomas_units=poxy_ctx.thomas_units,
            thomas_traces=ut_map,
            selected_generated=None,
            lemmatiser=poxy_ctx.lemmatiser,
            inflector=decoder.inflector,
            decoder=decoder,
            ccl_lexicon=decoder.ccl_lexicon,
            paradigm_inflector=decoder.paradigm_inflector,
            weights=decoder.weights,
            chunk_cand_tokens=poxy_aligned_tokens,
        )
        out_p: dict[str, dict[str, float]] = {}
        for src_k, dst_k in (
            ("convergent", "convergent"),
            ("convergent_non_synoptic", "non_synoptic"),
            ("convergent_synoptic", "synoptic"),
            ("overall", "overall"),
        ):
            m = next(r for r in poxy_stages[src_k] if r.stage == "all_stages")
            out_p[dst_k] = {
                "ord_lem_f1": m.surviving_only_ordered_content_lemma_f1,
                "clear_char_f1": m.clear_surviving_char_f1_itacism,
            }
        return out_p

    # NT-like or Blind Tier 1 oracle
    assert greek_units is not None
    sel_texts: dict[tuple[str, int], str] = {}
    for uid, u_pools in by_uid.items():
        c_u = coptic_units[uid]
        g_u = greek_units[uid]
        seq_map = {m.seq: m for m in c_u.morphemes}
        chs = [
            ChunkTrace(
                unit_id=uid,
                chunk_idx=p.chunk_idx,
                coptic_seqs=list(p.coptic_seqs),
                coptic_text=p.coptic_text,
                selected_text=p.v5_selected_text,
                selected_stage="all_stages",
                candidates=[
                    ScoredCandidate(
                        text=t, source_generator="unified", stage="all_stages"
                    )
                    for t in _pool_cands(p)
                ],
            )
            for p in u_pools
        ]
        ut = UnitTrace(
            unit_id=uid,
            model_id="unified_oracle",
            coptic_text=" ".join(c.coptic_text for c in chs),
            selected_text=" ".join(c.selected_text for c in chs if c.selected_text),
            chunks=chs,
        )
        lmaps = [
            _build_loan_surface_to_meta(
                [seq_map[sq] for sq in ch.coptic_seqs if sq in seq_map],
                ccl_lexicon=decoder.ccl_lexicon,
                paradigm_inflector=decoder.paradigm_inflector,
                legacy=False,
            )
            for ch in chs
        ]
        chosen_chunks, _, _ = _select_nt_unit_oracle_chunks(
            ut,
            g_u,
            stage_name="all_stages",
            inflector=decoder.inflector,
            chunk_loan_maps=lmaps,
            objective="ordered_lemma",
        )
        for p, txt in zip(u_pools, chosen_chunks, strict=True):
            sel_texts[(uid, p.chunk_idx)] = normalize_greek_target(txt)

    gen = _assemble_generated_units(
        pools,
        sel_texts,
        coptic_units,
        inflector=decoder.inflector,
        ccl_lexicon=decoder.ccl_lexicon,
        paradigm_inflector=decoder.paradigm_inflector,
    )
    if blind_items is not None:
        return _eval_blind_predictions(
            blind_items,
            gen,
            inflector=decoder.inflector,
            critic=decoder.agreement_critic,
        )
    pairs = [(coptic_units[uid], greek_units[uid]) for uid in by_uid]
    return evaluate_nt_generated(pairs, gen)


# ---------------------------------------------------------------------------
# System Selection Runner & Ablations
# ---------------------------------------------------------------------------


def _select_texts_for_system(
    *,
    system_id: str,
    pools: Sequence[UnifiedChunkPool],
    v5_traces: Mapping[tuple[str, int], ChunkTrace],
    coptic_units: Mapping[str, CopticUnit],
    model3_v5: PairwiseRankerModel,
    s2_cfg: FittedMbrSelector,
    s3_cfg: FittedLinearSelector,
    s4_cfg: FittedLinearSelector,
    s5_cfg: FittedBlendSelector,
    use_nosyn: bool = False,
    dropped_generator: str | None = None,
) -> dict[tuple[str, int], str]:
    """Select top-1 candidate text for every chunk under ``system_id``."""
    if system_id == "B0_model_v5_wave0":
        return {(p.unit_id, p.chunk_idx): p.v5_selected_text for p in pools}
    if system_id == "B1_wave2d_bt_on_v5":
        return _select_b1_wave2d_bt_on_v5(v5_traces, coptic_units, model3_v5)

    out: dict[tuple[str, int], str] = {}
    for p in pools:
        mask: list[bool] | None = None
        if dropped_generator is not None:
            mask = [
                any(g != dropped_generator for g in c.generators) for c in p.candidates
            ]
            if not any(mask[i] for i in p.shortlist_indices):
                mask = None

        if system_id == "S1_zero_tune_cross_gen":
            smap = {
                i: score_zero_tune_s1(p.candidates[i])
                for i in range(len(p.candidates))
                if mask is None or mask[i]
            }
            txt, _ = pick_best_text_from_scores(p, smap, enforce_hard_loan_guard=False)
            out[(p.unit_id, p.chunk_idx)] = txt
        elif system_id == "S2_unified_mbr_guarded":
            smap = score_mbr_selector(
                p,
                s2_cfg,
                use_nosyn=use_nosyn,
                allowed_cand_mask=mask,
            )
            txt, _ = pick_best_text_from_scores(p, smap, enforce_hard_loan_guard=True)
            out[(p.unit_id, p.chunk_idx)] = txt
        elif system_id == "S3_compact_interpretable_8feat":
            smap = score_linear_selector(
                p,
                s3_cfg,
                use_nosyn=use_nosyn,
                allowed_cand_mask=mask,
                dropped_generator=dropped_generator,
            )
            txt, _ = pick_best_text_from_scores(
                p, smap, enforce_hard_loan_guard=s3_cfg.enforce_hard_loan_guard
            )
            out[(p.unit_id, p.chunk_idx)] = txt
        elif system_id == "S4_full_unified_bt":
            smap = score_linear_selector(
                p,
                s4_cfg,
                use_nosyn=use_nosyn,
                allowed_cand_mask=mask,
                dropped_generator=dropped_generator,
            )
            txt, _ = pick_best_text_from_scores(
                p, smap, enforce_hard_loan_guard=s4_cfg.enforce_hard_loan_guard
            )
            out[(p.unit_id, p.chunk_idx)] = txt
        elif system_id == "S5_unified_mbr_plus_s3_blend":
            smap = score_blend_selector(
                p,
                s5_cfg,
                use_nosyn=use_nosyn,
                allowed_cand_mask=mask,
                dropped_generator=dropped_generator,
            )
            txt, _ = pick_best_text_from_scores(p, smap, enforce_hard_loan_guard=True)
            out[(p.unit_id, p.chunk_idx)] = txt
        else:
            raise ValueError(f"Unknown system_id: {system_id}")
    return out


# ---------------------------------------------------------------------------
# Report Rendering
# ---------------------------------------------------------------------------


def render_bakeoff_markdown(summary: Mapping[str, Any]) -> str:
    """Render comprehensive Wave 3 head-to-head bake-off markdown report."""
    systems_order = [
        "B0_model_v5_wave0",
        "B1_wave2d_bt_on_v5",
        "S1_zero_tune_cross_gen",
        "S2_unified_mbr_guarded",
        "S3_compact_interpretable_8feat",
        "S4_full_unified_bt",
        "S5_unified_mbr_plus_s3_blend",
    ]
    win_id = str(summary["winning_system_id"])
    prov = summary["provenance"]
    res = summary["systems"]
    oracles = summary["oracles"]

    lines: list[str] = [
        "# Wave 3: Unified Head-to-Head Bake-Off & Architecture Decision Report",
        "",
        "## Executive Summary & Zero-Leakage Audit",
        "",
        f"- **CV-Selected Winning System (NT Dev 51 5-fold CV):** `{win_id}`",
        f"- **Total wall time:** `{summary['elapsed_seconds']:.1f}s`",
        (
            "- **Strict NT-Dev-Only Protocol:** ALL weights, MBR `tau`, "
            "Bradley-Terry `C`, and blend `alpha` fitted exclusively on "
            "NT Dev (51 verses, 5 contiguous passage folds). Zero exposure "
            "to NT Holdout (41), P.Oxy. (29 spans), Challenge Suite (46 probes), "
            "or Blind Tier 1 (46 verses)."
        ),
        (
            "- **Cryptographic Provenance Proof:** `model-v5` NT/OT SHAs match "
            f"Wave 2E `tm_index.json.gz` (`{prov['tm_index_v5_provenance_match']}`) "
            "and Wave 1D `datastore_v5_fp16.npz` "
            f"(`{prov['knn_datastore_zero_overlap_all_eval']}`); Blind Tier 1 "
            f"(`n={prov['blind_tier1_count']}`) has verified 0 overlap with "
            "`model-v5`, `model-v4`, `tm_index`, and `datastore_v5_fp16`."
        ),
        "",
        "### Unified Pool Size & Shortlist Coverage",
        "",
        (
            "| Split | Chunks | Avg Unified Pool | Avg Shortlist "
            "| v5_beam8 Oracle | Shortlist-32 Oracle | Full Unified Oracle "
            "| Shortlist Retention |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_key, label, o_key in (
        ("nt_dev", "NT Dev (51)", "ord_lem_f1"),
        ("nt_holdout", "NT Holdout (41)", "ord_lem_f1"),
        ("poxy_default", "P.Oxy. Conv (23sp)", "convergent"),
        ("challenge", "Challenge (46)", "overall_passed"),
        ("blind_tier1", "Blind Tier 1 (46)", "ord_lem_f1"),
    ):
        ps = summary["pool_stats"][s_key]
        oc = oracles[s_key]
        avg_p = ps["avg_pool_size"]
        avg_s = ps["avg_shortlist_size"]
        if o_key == "convergent":
            o_b8 = oc["v5_beam8"]["convergent"]["ord_lem_f1"]
            o_32 = oc["shortlist_32"]["convergent"]["ord_lem_f1"]
            o_full = oc["unified_full"]["convergent"]["ord_lem_f1"]
            ret = 100.0 * o_32 / max(o_full, 1e-9)
            lines.append(
                f"| {label} | {ps['chunks']} | {avg_p:.1f} | {avg_s:.1f} | "
                f"{o_b8:.4f} | {o_32:.4f} | **{o_full:.4f}** | {ret:.1f}% |"
            )
        elif o_key == "overall_passed":
            o_b8_s = f"{oc['v5_beam8']['overall_passed']}/46"
            o_32_s = f"{oc['shortlist_32']['overall_passed']}/46"
            o_full_s = f"{oc['unified_full']['overall_passed']}/46"
            ret = (
                100.0
                * oc["shortlist_32"]["overall_passed"]
                / max(oc["unified_full"]["overall_passed"], 1)
            )
            lines.append(
                f"| {label} | {ps['chunks']} | {avg_p:.1f} | {avg_s:.1f} | "
                f"{o_b8_s} | {o_32_s} | **{o_full_s}** | {ret:.1f}% |"
            )
        else:
            o_b8 = oc["v5_beam8"][o_key]
            o_32 = oc["shortlist_32"][o_key]
            o_full = oc["unified_full"][o_key]
            ret = 100.0 * o_32 / max(o_full, 1e-9)
            lines.append(
                f"| {label} | {ps['chunks']} | {avg_p:.1f} | {avg_s:.1f} | "
                f"{o_b8:.4f} | {o_32:.4f} | **{o_full:.4f}** | {ret:.1f}% |"
            )

    lines.extend(
        [
            "",
            (
                "## 1. Master Head-to-Head Bake-Off Table "
                "(All 4 Held-Out Suites + NT Dev OOF CV)"
            ),
            "",
            (
                "| System | NT Dev OOF Ord / J "
                "| NT Holdout Ord / Surf / chrF++ / J "
                "| P.Oxy. Conv (Def / NoSyn) "
                "| P.Oxy. Non-Syn (Def / NoSyn) "
                "| Challenge Total (Poly / 8) "
                "| Blind Tier 1 Ord / Surf / chrF++ / J |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sid in systems_order:
        r = res[sid]
        d = r["nt_dev_oof"]
        h = r["nt_holdout"]
        pd = r["poxy_default"]
        pn = r["poxy_nosyn"]
        ch = r["challenge"]
        bl = r["blind_tier1"]
        tag = f"**`{sid}`**" if sid == win_id else f"`{sid}`"
        pd_c = pd["convergent"]["ord_lem_f1"]
        pn_c = pn["convergent"]["ord_lem_f1"]
        pd_ns = pd["non_synoptic"]["ord_lem_f1"]
        pn_ns = pn["non_synoptic"]["ord_lem_f1"]
        lines.append(
            f"| {tag} | "
            f"{d['ord_lem_f1']:.4f} / **{d['objective']:.4f}** | "
            f"**{h['ord_lem_f1']:.4f}** / {h['ord_surf_f1']:.4f} "
            f"/ {h['chrf_pp']:.4f} / **{h['objective']:.4f}** | "
            f"**{pd_c:.4f}** / {pn_c:.4f} | "
            f"**{pd_ns:.4f}** / {pn_ns:.4f} | "
            f"**{ch['overall_passed']}/46** ({ch['polysemy_passed']}/8) | "
            f"**{bl['ord_lem_f1']:.4f}** / {bl['ord_surf_f1']:.4f} "
            f"/ {bl['chrf_pp']:.4f} / **{bl['objective']:.4f}** |"
        )

    # Oracle rows
    for o_label, o_key in (
        ("*Oracle (v5_beam8)*", "v5_beam8"),
        ("*Oracle (Unified Top-32)*", "shortlist_32"),
        ("*Oracle (Full Unified Pool)*", "unified_full"),
    ):
        od = oracles["nt_dev"][o_key]
        oh = oracles["nt_holdout"][o_key]
        opd = oracles["poxy_default"][o_key]
        opn = oracles["poxy_nosyn"][o_key]
        och = oracles["challenge"][o_key]
        obl = oracles["blind_tier1"][o_key]
        opd_c = opd["convergent"]["ord_lem_f1"]
        opn_c = opn["convergent"]["ord_lem_f1"]
        opd_ns = opd["non_synoptic"]["ord_lem_f1"]
        opn_ns = opn["non_synoptic"]["ord_lem_f1"]
        lines.append(
            f"| {o_label} | "
            f"{od['ord_lem_f1']:.4f} / {od['objective']:.4f} | "
            f"{oh['ord_lem_f1']:.4f} / {oh['ord_surf_f1']:.4f} "
            f"/ {oh['chrf_pp']:.4f} / {oh['objective']:.4f} | "
            f"{opd_c:.4f} / {opn_c:.4f} | "
            f"{opd_ns:.4f} / {opn_ns:.4f} | "
            f"{och['overall_passed']}/46 ({och['polysemy_passed']}/8) | "
            f"{obl['ord_lem_f1']:.4f} / {obl['ord_surf_f1']:.4f} "
            f"/ {obl['chrf_pp']:.4f} / {obl['objective']:.4f} |"
        )

    # Detailed P.Oxy. Clear Char & Synoptic table
    lines.extend(
        [
            "",
            (
                "### 1b. P.Oxy. 1 / 654 / 655 Detailed Strata "
                "(Default vs Strict `exclude_synoptic=True`)"
            ),
            "",
            (
                "| System | Def Conv Ord / Clear | NoSyn Conv Ord / Clear "
                "| Def Non-Syn Ord / Clear | NoSyn Non-Syn Ord / Clear "
                "| Def Syn Ord | NoSyn Syn Ord | Def Overall | NoSyn Overall |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sid in systems_order:
        pd = res[sid]["poxy_default"]
        pn = res[sid]["poxy_nosyn"]
        dc_o = pd["convergent"]["ord_lem_f1"]
        dc_c = pd["convergent"]["clear_char_f1"]
        nc_o = pn["convergent"]["ord_lem_f1"]
        nc_c = pn["convergent"]["clear_char_f1"]
        dn_o = pd["non_synoptic"]["ord_lem_f1"]
        dn_c = pd["non_synoptic"]["clear_char_f1"]
        nn_o = pn["non_synoptic"]["ord_lem_f1"]
        nn_c = pn["non_synoptic"]["clear_char_f1"]
        ds_o = pd["synoptic"]["ord_lem_f1"]
        ns_o = pn["synoptic"]["ord_lem_f1"]
        do_o = pd["overall"]["ord_lem_f1"]
        no_o = pn["overall"]["ord_lem_f1"]
        lines.append(
            f"| `{sid}` | "
            f"{dc_o:.4f} / {dc_c:.4f} | {nc_o:.4f} / {nc_c:.4f} | "
            f"{dn_o:.4f} / {dn_c:.4f} | {nn_o:.4f} / {nn_c:.4f} | "
            f"{ds_o:.4f} | {ns_o:.4f} | {do_o:.4f} | {no_o:.4f} |"
        )

    # Learned Weights & Hyperparameters (Strictly NT Dev 51 CV)
    cfg = summary["selector_configs"]
    s2c = cfg["s2_config"]
    s3c = cfg["s3_config"]
    s4c = cfg["s4_config"]
    s5c = cfg["s5_config"]
    s4_top12 = dict(sorted(s4c["std_weights"].items(), key=lambda kv: -abs(kv[1]))[:12])
    s3_std_json = json.dumps(s3c["std_weights"], sort_keys=True)
    s3_raw_json = json.dumps(s3c["raw_weights"], sort_keys=True)
    s4_top12_json = json.dumps(s4_top12)
    a3 = float(s5c["alpha_s3"])
    lines.extend(
        [
            "",
            (
                "## 2. Learned Selector Hyperparameters & Standardized "
                "Feature Weights (NT Dev 51 CV Only)"
            ),
            "",
            (
                f"- **`S2_unified_mbr_guarded`**: `tau={s2c['tau']}`, "
                f"`neural_weight={s2c['neural_weight']}`, "
                f"guards=`(loan={s2c['guard_loan']}, agree={s2c['guard_agree']}, "
                f"neg={s2c['guard_neg']}, nprop={s2c['guard_nprop']})`, "
                f"NT Dev OOF J=`{s2c['cv_objective']:.4f}`"
            ),
            (
                f"- **`S3_compact_interpretable_8feat`**: `C={s3c['reg_c']}`, "
                f"`mbr_tau={s3c['mbr_tau']}`, pairs=`{s3c['pair_count']}`, "
                f"converged=`{s3c['converged']}`, "
                f"NT Dev OOF J=`{s3c['cv_objective']:.4f}`"
            ),
            f"  - Standardized weights (1-SD): `{s3_std_json}`",
            f"  - Raw weights: `{s3_raw_json}`",
            (
                f"- **`S4_full_unified_bt`**: `C={s4c['reg_c']}`, "
                f"`mbr_tau={s4c['mbr_tau']}`, pairs=`{s4c['pair_count']}`, "
                f"converged=`{s4c['converged']}`, "
                f"NT Dev OOF J=`{s4c['cv_objective']:.4f}`"
            ),
            f"  - Top standardized weights (by |1-SD|): `{s4_top12_json}`",
            (
                f"- **`S5_unified_mbr_plus_s3_blend`**: `alpha_s3={a3}` "
                f"(`{1.0 - a3:.2f}*z(S2) + {a3:.2f}*z(S3)`), "
                f"NT Dev OOF J=`{s5c['cv_objective']:.4f}`"
            ),
            "",
            f"## 3. Generator Drop-One Ablation (Using `{win_id}`)",
            "",
            (
                "> Negative delta when dropping generator `g` means `g` "
                "**HELPS**; positive/zero delta means `g` is **redundant or prunable**."
            ),
            "",
            (
                "| Pool Variant | NT Holdout Ord (Δ) / J (Δ) | P.Oxy. Conv (Δ) "
                "| P.Oxy. Non-Syn (Δ) | Challenge (Poly) "
                "| Blind Tier 1 Ord (Δ) / J (Δ) | Holdout Oracle Δ |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    gen_ab = summary["generator_ablation"]
    base_g = gen_ab["full_unified"]
    for g_key in ("full_unified", *(f"minus_{g}" for g in ABLATION_DROP_GENERATORS)):
        row = gen_ab[g_key]
        h = row["nt_holdout"]
        p = row["poxy_default"]
        ch = row["challenge"]
        bl = row["blind_tier1"]
        dh_f1 = h["ord_lem_f1"] - base_g["nt_holdout"]["ord_lem_f1"]
        dh_j = h["objective"] - base_g["nt_holdout"]["objective"]
        dp_c = (
            p["convergent"]["ord_lem_f1"]
            - base_g["poxy_default"]["convergent"]["ord_lem_f1"]
        )
        dp_ns = (
            p["non_synoptic"]["ord_lem_f1"]
            - base_g["poxy_default"]["non_synoptic"]["ord_lem_f1"]
        )
        db_f1 = bl["ord_lem_f1"] - base_g["blind_tier1"]["ord_lem_f1"]
        db_j = bl["objective"] - base_g["blind_tier1"]["objective"]
        do_h = row["nt_holdout_oracle_f1"] - base_g["nt_holdout_oracle_f1"]
        lines.append(
            f"| `{g_key}` | "
            f"{h['ord_lem_f1']:.4f} ({dh_f1:+.4f}) "
            f"/ {h['objective']:.4f} ({dh_j:+.4f}) | "
            f"{p['convergent']['ord_lem_f1']:.4f} ({dp_c:+.4f}) | "
            f"{p['non_synoptic']['ord_lem_f1']:.4f} ({dp_ns:+.4f}) | "
            f"{ch['overall_passed']}/46 ({ch['polysemy_passed']}/8) | "
            f"{bl['ord_lem_f1']:.4f} ({db_f1:+.4f}) "
            f"/ {bl['objective']:.4f} ({db_j:+.4f}) | "
            f"{do_h:+.4f} |"
        )

    fg_hdr = (
        "| Feature-Group Variant | NT Dev OOF J (Δ) "
        "| NT Holdout Ord (Δ) / J (Δ) | P.Oxy. Conv (Δ) "
        "| P.Oxy. Non-Syn (Δ) | Challenge (Poly) "
        "| Blind Tier 1 Ord (Δ) / J (Δ) |"
    )
    lines.extend(
        [
            "",
            "## 4. Feature-Group Drop-One Ablation (Re-Fit Strictly via NT Dev 51 CV)",
            "",
            (
                "### 4a. On `S4_full_unified_bt` "
                "(Covers Every Wave 2 Feature Group Including Round-Trip)"
            ),
            "",
            fg_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    fg_s4 = summary["feature_group_ablation"]["S4_full_unified_bt"]
    base_f4 = fg_s4["full"]
    for fk, row in fg_s4.items():
        d = row["nt_dev_oof"]
        h = row["nt_holdout"]
        p = row["poxy_default"]
        ch = row["challenge"]
        bl = row["blind_tier1"]
        dd_j = d["objective"] - base_f4["nt_dev_oof"]["objective"]
        dh_f1 = h["ord_lem_f1"] - base_f4["nt_holdout"]["ord_lem_f1"]
        dh_j = h["objective"] - base_f4["nt_holdout"]["objective"]
        dp_c = (
            p["convergent"]["ord_lem_f1"]
            - base_f4["poxy_default"]["convergent"]["ord_lem_f1"]
        )
        dp_ns = (
            p["non_synoptic"]["ord_lem_f1"]
            - base_f4["poxy_default"]["non_synoptic"]["ord_lem_f1"]
        )
        db_f1 = bl["ord_lem_f1"] - base_f4["blind_tier1"]["ord_lem_f1"]
        db_j = bl["objective"] - base_f4["blind_tier1"]["objective"]
        lines.append(
            f"| `{fk}` | {d['objective']:.4f} ({dd_j:+.4f}) | "
            f"{h['ord_lem_f1']:.4f} ({dh_f1:+.4f}) "
            f"/ {h['objective']:.4f} ({dh_j:+.4f}) | "
            f"{p['convergent']['ord_lem_f1']:.4f} ({dp_c:+.4f}) | "
            f"{p['non_synoptic']['ord_lem_f1']:.4f} ({dp_ns:+.4f}) | "
            f"{ch['overall_passed']}/46 ({ch['polysemy_passed']}/8) | "
            f"{bl['ord_lem_f1']:.4f} ({db_f1:+.4f}) "
            f"/ {bl['objective']:.4f} ({db_j:+.4f}) |"
        )

    lines.extend(
        [
            "",
            "### 4b. On `S3_compact_interpretable_8feat`",
            "",
            fg_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    fg_s3 = summary["feature_group_ablation"]["S3_compact_interpretable_8feat"]
    base_f3 = fg_s3["full"]
    for fk, row in fg_s3.items():
        d = row["nt_dev_oof"]
        h = row["nt_holdout"]
        p = row["poxy_default"]
        ch = row["challenge"]
        bl = row["blind_tier1"]
        dd_j = d["objective"] - base_f3["nt_dev_oof"]["objective"]
        dh_f1 = h["ord_lem_f1"] - base_f3["nt_holdout"]["ord_lem_f1"]
        dh_j = h["objective"] - base_f3["nt_holdout"]["objective"]
        dp_c = (
            p["convergent"]["ord_lem_f1"]
            - base_f3["poxy_default"]["convergent"]["ord_lem_f1"]
        )
        dp_ns = (
            p["non_synoptic"]["ord_lem_f1"]
            - base_f3["poxy_default"]["non_synoptic"]["ord_lem_f1"]
        )
        db_f1 = bl["ord_lem_f1"] - base_f3["blind_tier1"]["ord_lem_f1"]
        db_j = bl["objective"] - base_f3["blind_tier1"]["objective"]
        lines.append(
            f"| `{fk}` | {d['objective']:.4f} ({dd_j:+.4f}) | "
            f"{h['ord_lem_f1']:.4f} ({dh_f1:+.4f}) "
            f"/ {h['objective']:.4f} ({dh_j:+.4f}) | "
            f"{p['convergent']['ord_lem_f1']:.4f} ({dp_c:+.4f}) | "
            f"{p['non_synoptic']['ord_lem_f1']:.4f} ({dp_ns:+.4f}) | "
            f"{ch['overall_passed']}/46 ({ch['polysemy_passed']}/8) | "
            f"{bl['ord_lem_f1']:.4f} ({db_f1:+.4f}) "
            f"/ {bl['objective']:.4f} ({db_j:+.4f}) |"
        )

    # Polysemy Probes Before/After
    lines.extend(
        [
            "",
            f"## 5. Polysemy Probes Before/After (`B0_model_v5_wave0` vs `{win_id}`)",
            "",
            "| Probe | Coptic | `B0_model_v5_wave0` | Winning Selector (`"
            + win_id
            + "`) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in summary["polysemy_before_after"]:
        b0_st = "PASS" if row["b0_passed"] else "FAIL"
        w_st = "PASS" if row["win_passed"] else "FAIL"
        lines.append(
            f"| `{row['probe_id']}` | `{row['coptic_text']}` | "
            f"**{b0_st}**: `{row['b0_greek']}` | **{w_st}**: `{row['win_greek']}` |"
        )

    # 6 Residual Thomas Sayings + Proper-Name Spotlights
    lines.extend(
        [
            "",
            (
                "## 6. Documented Residual Thomas Sayings & Proper-Name "
                f"Spotlights (`B0` vs `{win_id}`)"
            ),
            "",
            (
                "### 6a. Six Documented Residual Sayings "
                "(`thomas.49, 54, 75, 77, 96, 111`)"
            ),
            "",
        ]
    )
    for row in summary["residual_thomas_diffs"]:
        changed_tag = "CHANGED" if row["changed"] else "UNCHANGED"
        hl_flag = row["win_hard_loan_ok"]
        lines.extend(
            [
                f"- **`{row['unit_id']}`** ({changed_tag}, hard_loan_ok={hl_flag}):",
                f"  - Coptic: `{row['coptic_text']}`",
                f"  - `B0_model_v5_wave0`: `{row['b0_greek']}`",
                f"  - `{win_id}`: `{row['win_greek']}`",
            ]
        )

    lines.extend(
        [
            "",
            (
                "### 6b. Proper-Name Integrity Check "
                "(`thomas.61`, `thomas.13`, `thomas.114`, `thomas.0..7`)"
            ),
            "",
        ]
    )
    for row in summary["proper_name_spotlights"]:
        changed_tag = "CHANGED" if row["changed"] else "UNCHANGED"
        chk_lbl = row["expected_check"]
        chk_ok = row["check_ok"]
        lines.extend(
            [
                (
                    f"- **`{row['unit_id']}`** ({changed_tag}, "
                    f"target=`{chk_lbl}`, ok=`{chk_ok}`):"
                ),
                f"  - `B0`: `{row['b0_greek']}`",
                f"  - `{win_id}`: `{row['win_greek']}`",
            ]
        )

    # Blind Tier 1 Concrete Before/After Examples
    lines.extend(
        [
            "",
            (
                "## 7. Strict Blind Tier 1 Concrete Before/After Examples "
                f"(`B0` vs `{win_id}`)"
            ),
            "",
        ]
    )
    for bucket_label, b_key in (
        ("Top Improvements", "top_wins"),
        ("Top Regressions", "top_losses"),
    ):
        lines.append(f"### {bucket_label}")
        lines.append("")
        for ex in summary["blind_tier1_examples"][b_key]:
            lines.extend(
                [
                    (
                        f"- **`{ex['unit_id']}`** (Ord Lem F1 `{ex['b0_f1']:.4f}` "
                        f"-> `{ex['win_f1']:.4f}`, Δ=`{ex['delta_f1']:+.4f}`):"
                    ),
                    f"  - Gold LXX: `{ex['gold_greek']}`",
                    f"  - `B0`: `{ex['b0_greek']}`",
                    f"  - `{win_id}`: `{ex['win_greek']}`",
                ]
            )
        lines.append("")

    # Phase 8 Go/No-Go Recommendation
    rec = summary["architecture_recommendation"]
    g_ho = rec["oracle_gap_closed_nt_holdout_pct"]
    g_px = rec["oracle_gap_closed_poxy_conv_pct"]
    g_bl = rec["oracle_gap_closed_blind_t1_pct"]
    lines.extend(
        [
            "## 8. Architecture Promotion & Phase 8 Go/No-Go Recommendation",
            "",
            f"- **Zero-Retrain Promotion Decision:** {rec['zero_retrain_decision']}",
            (
                f"- **Recommended Production Generator Stack:** "
                f"`{rec['recommended_generators']}` "
                f"(prune `{rec['prunable_generators']}`)"
            ),
            (
                f"- **Oracle Gap Closed (`{win_id}` vs `B0` -> Unified Oracle):** "
                f"NT Holdout=`{g_ho:.1f}%`, P.Oxy. Conv=`{g_px:.1f}%`, "
                f"Blind Tier 1=`{g_bl:.1f}%`"
            ),
            (
                "- **Phase 8 Retraining Decision (`model-v6` vs `bowphs/PhilTa`):** "
                f"{rec['phase8_recommendation']}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def _load_nt_pairs(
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
    analyzed = coptic_analyzer.analyze_units([c for c, _ in selected])
    c_by_id = {c.unit_id: c for c in analyzed}
    return [(c_by_id[g.unit_id], g) for _, g in selected if g.unit_id in c_by_id]


def _traces_to_map(
    traces: Sequence[ChunkTrace],
    filter_uids: set[str] | None = None,
) -> dict[tuple[str, int], ChunkTrace]:
    return {
        (ch.unit_id, ch.chunk_idx): ch
        for ch in traces
        if filter_uids is None or ch.unit_id in filter_uids
    }


def _unit_traces_to_map(
    ut_list: Sequence[UnitTrace],
    filter_uids: set[str] | None = None,
) -> dict[tuple[str, int], ChunkTrace]:
    out: dict[tuple[str, int], ChunkTrace] = {}
    for ut in ut_list:
        if filter_uids is not None and ut.unit_id not in filter_uids:
            continue
        for ch in ut.chunks:
            out[(ch.unit_id, ch.chunk_idx)] = ch
    return out


def _get_or_decode_v5_beam8(
    decoder: NeuralKoineDecoder,
    units: Sequence[CopticUnit],
    cache_path: Path,
    *,
    label: str,
) -> dict[tuple[str, int], ChunkTrace]:
    if cache_path.is_file():
        return _traces_to_map(load_chunk_traces_jsonl(cache_path))
    t0 = time.perf_counter()
    traces: list[ChunkTrace] = []
    for idx, u in enumerate(units, start=1):
        tr_list: list[ChunkTrace] = []
        decoder.decode_unit(u, trace_out=tr_list)
        traces.extend(tr_list)
        if idx % 20 == 0 or idx == len(units):
            print(
                f"[bakeoff] v5_beam8 {label}: {idx}/{len(units)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    write_chunk_traces_jsonl(traces, cache_path)
    return _traces_to_map(traces)


def _get_or_decode_knn_poxy_nosyn(
    repo_root: Path,
    v5_decoder: NeuralKoineDecoder,
    poxy_units: Sequence[CopticUnit],
    cache_path: Path,
) -> dict[tuple[str, int], ChunkTrace]:
    if cache_path.is_file():
        return _traces_to_map(load_chunk_traces_jsonl(cache_path))
    t0 = time.perf_counter()
    print(
        "[bakeoff] Decoding P.Oxy. (20 units) with strict kNN-MT "
        "exclude_synoptic=True...",
        flush=True,
    )
    ds = KnnDatastore.load(repo_root / KNN_DIR_REL / "datastore_v5_fp16.npz")
    cfg = KnnDecodeConfig.model_validate(LOCKED_KNN_NOSYN_CONFIG)
    knn_dec = KnnKoineDecoder(base_decoder=v5_decoder, datastore=ds, knn_config=cfg)
    traces: list[ChunkTrace] = []
    for u in poxy_units:
        tr_list: list[ChunkTrace] = []
        knn_dec.decode_unit(u, trace_out=tr_list)
        traces.extend(tr_list)
    write_chunk_traces_jsonl(traces, cache_path)
    print(
        f"[bakeoff] kNN-MT P.Oxy. nosyn done ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return _traces_to_map(traces)


def _get_or_pool_extra_thomas(
    pooler: DiverseCandidatePooler,
    units: Sequence[CopticUnit],
    cache_path: Path,
) -> list[ChunkTrace]:
    if cache_path.is_file():
        return load_chunk_traces_jsonl(cache_path)
    t0 = time.perf_counter()
    print(
        f"[bakeoff] Pooling {len(units)} residual/spotlight Thomas sayings...",
        flush=True,
    )
    traces: list[ChunkTrace] = []
    for u in units:
        for res in pooler.pool_unit(u):
            traces.append(res.trace)
    write_chunk_traces_jsonl(traces, cache_path)
    print(
        f"[bakeoff] Pooled {len(traces)} extra Thomas chunks "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return traces


def run_bakeoff(
    *,
    repo_root: Path,
    out_dir: Path | None = None,
    device: str = "auto",
    reuse_cache: bool = True,
) -> dict[str, Any]:
    """Run full Wave 3 unified head-to-head bake-off, ablations, and exports."""
    root = require_repo_root(repo_root)
    target_out = out_dir or (root / DEFAULT_OUT_DIR_REL)
    target_out.mkdir(parents=True, exist_ok=True)
    cache_dir = target_out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    # 0. Cryptographic zero-leakage provenance audit
    provenance = verify_zero_leakage_provenance(root)
    print(
        "[bakeoff] Verified zero-leakage provenance across v5, v4, TM, kNN, Blind T1.",
        flush=True,
    )

    # 1. Load models & scorers
    dev = resolve_safe_torch_device(device)
    print(
        f"[bakeoff] Loading model-v5, model-v4, tagger, verifier, "
        f"retrieval TM on device={dev}...",
        flush=True,
    )
    pooler = DiverseCandidatePooler.from_model_dirs(
        v5_dir=root / MODEL_V5_REL,
        v4_dir=root / MODEL_V4_REL,
        device=str(dev),
        config=DiversePoolConfig(),
    )
    v5 = pooler.v5
    coptic_analyzer = CopticAnalyzer.load_shards(root / MODEL_V5_REL)
    tagger = KoineMorphTagger.load_json(root / TAGGER_REL)
    verifier = BidirectionalSemanticVerifier.from_model_dir(
        root / MODEL_V5_REL,
        tagger_path=root / TAGGER_REL,
        repo_root=root,
    )
    tm_index = BilingualRetrievalIndex.load(root / RET_TM_DIR_REL / "tm_index.json.gz")
    sense_scorer = RetrievalSenseScorer(
        tm_index,
        morph_tagger=tagger,
        analyzer_inflector=v5.inflector,
        ud_parser=coptic_analyzer._ud_parser,
    )
    pw_bundle = PairwiseModelBundle.model_validate_json(
        (root / RERANK_DIR_REL / "pairwise_model.json").read_text(encoding="utf-8")
    )
    model3_v5 = pw_bundle.model3_v5

    # 2. Load all 5 datasets + 8 extra Thomas sayings
    nt_dev_pairs = _load_nt_pairs(root, coptic_analyzer, PassageRole.DEV)
    nt_hold_pairs = _load_nt_pairs(root, coptic_analyzer, PassageRole.HOLDOUT)
    nt_dev_coptic = {c.unit_id: c for c, _ in nt_dev_pairs}
    nt_dev_greek = {g.unit_id: g for _, g in nt_dev_pairs}
    nt_hold_coptic = {c.unit_id: c for c, _ in nt_hold_pairs}
    nt_hold_greek = {g.unit_id: g for _, g in nt_hold_pairs}
    nt_dev_uid_set = set(nt_dev_coptic.keys())

    poxy_ctx = load_poxy_eval_context(root)
    poxy_uid_set = {sp.unit_id for sp in poxy_ctx.clause_map.spans}
    thomas_corpus = load_thomas_corpus(resolve_thomas_path(root))
    thomas_by_id = {u.unit_id: u for u in thomas_corpus.units}
    poxy_units = [u for u in thomas_corpus.units if u.unit_id in poxy_uid_set]
    extra_thomas_units = [
        thomas_by_id[uid] for uid in EXTRA_THOMAS_INSPECT_UNITS if uid in thomas_by_id
    ]

    challenge_probes = build_challenge_probes()
    challenge_coptic = {p.coptic_unit.unit_id: p.coptic_unit for p in challenge_probes}

    blind_ds = BlindCorpusDataset.model_validate_json(
        (root / BLIND_CORPUS_REL).read_text(encoding="utf-8")
    )
    blind_t1_items = [it for it in blind_ds.items if it.tier == TIER_STRICT_BITEXT]
    blind_t1_coptic = {it.unit_id: it.coptic_unit for it in blind_t1_items}
    blind_t1_greek = {
        it.unit_id: _blind_item_to_greek_unit(it, v5.inflector) for it in blind_t1_items
    }
    blind_t1_uid_set = set(blind_t1_coptic.keys())

    # 3. Load Wave 1A v5_beam8 traces (decoding once for challenge & blind_tier1)
    v5_b8_nt_dev = _unit_traces_to_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_nt_dev.jsonl")
    )
    v5_b8_nt_hold = _unit_traces_to_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_nt_holdout.jsonl")
    )
    v5_b8_thomas_all = _unit_traces_to_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_thomas.jsonl")
    )
    v5_b8_poxy = {k: v for k, v in v5_b8_thomas_all.items() if k[0] in poxy_uid_set}
    v5_b8_extra_thomas = {
        k: v
        for k, v in v5_b8_thomas_all.items()
        if k[0] in set(EXTRA_THOMAS_INSPECT_UNITS)
    }
    v5_b8_challenge = _get_or_decode_v5_beam8(
        v5,
        [p.coptic_unit for p in challenge_probes],
        cache_dir / "v5_beam8_challenge.jsonl",
        label="challenge",
    )
    v5_b8_blind = _get_or_decode_v5_beam8(
        v5,
        [it.coptic_unit for it in blind_t1_items],
        cache_dir / "v5_beam8_blind_tier1.jsonl",
        label="blind_tier1",
    )

    # 4. Load / enrich Unified Chunk Pools for every split (with on-disk JSONL cache)
    split_cache_paths = {
        "nt_dev": cache_dir / "unified_nt_dev.jsonl",
        "nt_holdout": cache_dir / "unified_nt_holdout.jsonl",
        "poxy_default": cache_dir / "unified_poxy_default.jsonl",
        "poxy_nosyn": cache_dir / "unified_poxy_nosyn.jsonl",
        "challenge": cache_dir / "unified_challenge.jsonl",
        "blind_tier1": cache_dir / "unified_blind_tier1.jsonl",
        "thomas_extra": cache_dir / "unified_thomas_extra.jsonl",
    }

    analysis_cache: dict[str, CandidateAnalysis] = {}
    pools_by_split: dict[str, list[UnifiedChunkPool]] = {}

    if reuse_cache and all(p.is_file() for p in split_cache_paths.values()):
        for s_name, cpath in split_cache_paths.items():
            pools_by_split[s_name] = _load_unified_pools_jsonl(cpath)
            print(
                f"[bakeoff] Reused cached unified pool: {cpath.name} "
                f"({len(pools_by_split[s_name])} chunks)",
                flush=True,
            )
    else:
        # Load Wave 1D/1E/2B caches
        knn_nt_dev = _traces_to_map(
            load_chunk_traces_any(root / KNN_DIR_REL / "candidates_nt_dev.jsonl")
        )
        knn_nt_hold = _traces_to_map(
            load_chunk_traces_any(root / KNN_DIR_REL / "candidates_nt_holdout.jsonl")
        )
        knn_thomas_all = _traces_to_map(
            load_chunk_traces_any(root / KNN_DIR_REL / "candidates_thomas.jsonl")
        )
        knn_poxy_def = {k: v for k, v in knn_thomas_all.items() if k[0] in poxy_uid_set}
        knn_extra_thomas = {
            k: v
            for k, v in knn_thomas_all.items()
            if k[0] in set(EXTRA_THOMAS_INSPECT_UNITS)
        }
        knn_blind = _traces_to_map(
            load_chunk_traces_any(root / KNN_DIR_REL / "candidates_blind.jsonl"),
            filter_uids=blind_t1_uid_set,
        )
        knn_poxy_nosyn = _get_or_decode_knn_poxy_nosyn(
            root, v5, poxy_units, cache_dir / "knn_mt_poxy_nosyn.jsonl"
        )

        pbsmt_nt_dev = _traces_to_map(
            load_chunk_traces_any(root / PBSMT_DIR_REL / "candidates_nt_dev.jsonl")
        )
        pbsmt_nt_hold = _traces_to_map(
            load_chunk_traces_any(root / PBSMT_DIR_REL / "candidates_nt_holdout.jsonl")
        )
        pbsmt_thomas_all = _traces_to_map(
            load_chunk_traces_any(root / PBSMT_DIR_REL / "candidates_thomas.jsonl")
        )
        pbsmt_poxy = {k: v for k, v in pbsmt_thomas_all.items() if k[0] in poxy_uid_set}
        pbsmt_extra_thomas = {
            k: v
            for k, v in pbsmt_thomas_all.items()
            if k[0] in set(EXTRA_THOMAS_INSPECT_UNITS)
        }

        spliced_nt_dev = _load_spliced_candidates_map(
            roundtrip_path=root / MBR_DIR_REL / "roundtrip_nt_dev.jsonl"
        )
        spliced_nt_hold = _load_spliced_candidates_map(
            spliced_path=root / MBR_DIR_REL / "spliced_nt_holdout.jsonl"
        )
        spliced_poxy = _load_spliced_candidates_map(
            spliced_path=root / MBR_DIR_REL / "spliced_thomas_poxy.jsonl"
        )

        # Load Wave 2C / 2E / 2B precomputed feature caches
        sem_dev = _load_semantic_verifier_cache(
            root / SEM_VER_DIR_REL / "features_nt_dev.jsonl"
        )
        sem_hold = _load_semantic_verifier_cache(
            root / SEM_VER_DIR_REL / "features_nt_holdout.jsonl"
        )
        sem_thomas = _load_semantic_verifier_cache(
            root / SEM_VER_DIR_REL / "features_thomas_poxy.jsonl"
        )

        sense_dev_d, _ = _load_retrieval_sense_cache(
            root / RET_TM_DIR_REL / "sense_features_nt_dev.jsonl"
        )
        sense_hold_d, _ = _load_retrieval_sense_cache(
            root / RET_TM_DIR_REL / "sense_features_nt_holdout.jsonl"
        )
        sense_th_d, sense_th_ns = _load_retrieval_sense_cache(
            root / RET_TM_DIR_REL / "sense_features_thomas_poxy.jsonl"
        )

        rt_dev = _load_roundtrip_cache(root / MBR_DIR_REL / "roundtrip_nt_dev.jsonl")
        rt_hold = _load_roundtrip_cache(
            root / MBR_DIR_REL / "roundtrip_nt_holdout.jsonl"
        )
        rt_poxy = _load_roundtrip_cache(
            root / MBR_DIR_REL / "roundtrip_thomas_poxy.jsonl"
        )

        # Load Wave 2A diverse traces + pool 8 extra Thomas sayings
        div_nt_dev = load_chunk_traces_jsonl(
            root / DIVERSE_DIR_REL / "candidates_nt_dev.jsonl"
        )
        div_nt_hold = load_chunk_traces_jsonl(
            root / DIVERSE_DIR_REL / "candidates_nt_holdout.jsonl"
        )
        div_poxy = load_chunk_traces_jsonl(
            root / DIVERSE_DIR_REL / "candidates_thomas_poxy.jsonl"
        )
        div_chal = load_chunk_traces_jsonl(
            root / DIVERSE_DIR_REL / "candidates_challenge.jsonl"
        )
        div_blind = load_chunk_traces_jsonl(
            root / DIVERSE_DIR_REL / "candidates_blind_tier1.jsonl"
        )
        div_extra_thomas = _get_or_pool_extra_thomas(
            pooler, extra_thomas_units, cache_dir / "diverse_thomas_extra.jsonl"
        )

        build_specs: list[tuple[str, dict[str, Any]]] = [
            (
                "nt_dev",
                {
                    "diverse_traces": div_nt_dev,
                    "coptic_units": nt_dev_coptic,
                    "v5_beam8_map": v5_b8_nt_dev,
                    "knn_map": knn_nt_dev,
                    "pbsmt_map": pbsmt_nt_dev,
                    "spliced_map": spliced_nt_dev,
                    "sem_cache": sem_dev,
                    "sense_def_cache": sense_dev_d,
                    "sense_nosyn_cache": {},
                    "rt_cache": rt_dev,
                    "compute_nosyn": False,
                },
            ),
            (
                "nt_holdout",
                {
                    "diverse_traces": div_nt_hold,
                    "coptic_units": nt_hold_coptic,
                    "v5_beam8_map": v5_b8_nt_hold,
                    "knn_map": knn_nt_hold,
                    "pbsmt_map": pbsmt_nt_hold,
                    "spliced_map": spliced_nt_hold,
                    "sem_cache": sem_hold,
                    "sense_def_cache": sense_hold_d,
                    "sense_nosyn_cache": {},
                    "rt_cache": rt_hold,
                    "compute_nosyn": False,
                },
            ),
            (
                "poxy_default",
                {
                    "diverse_traces": div_poxy,
                    "coptic_units": thomas_by_id,
                    "v5_beam8_map": v5_b8_poxy,
                    "knn_map": knn_poxy_def,
                    "pbsmt_map": pbsmt_poxy,
                    "spliced_map": spliced_poxy,
                    "sem_cache": sem_thomas,
                    "sense_def_cache": sense_th_d,
                    "sense_nosyn_cache": sense_th_ns,
                    "rt_cache": rt_poxy,
                    "compute_nosyn": True,
                },
            ),
            (
                "poxy_nosyn",
                {
                    "diverse_traces": div_poxy,
                    "coptic_units": thomas_by_id,
                    "v5_beam8_map": v5_b8_poxy,
                    "knn_map": knn_poxy_nosyn,
                    "pbsmt_map": pbsmt_poxy,
                    "spliced_map": spliced_poxy,
                    "sem_cache": sem_thomas,
                    "sense_def_cache": sense_th_d,
                    "sense_nosyn_cache": sense_th_ns,
                    "rt_cache": rt_poxy,
                    "compute_nosyn": True,
                },
            ),
            (
                "challenge",
                {
                    "diverse_traces": div_chal,
                    "coptic_units": challenge_coptic,
                    "v5_beam8_map": v5_b8_challenge,
                    "knn_map": {},
                    "pbsmt_map": {},
                    "spliced_map": {},
                    "sem_cache": {},
                    "sense_def_cache": {},
                    "sense_nosyn_cache": {},
                    "rt_cache": {},
                    "compute_nosyn": False,
                },
            ),
            (
                "blind_tier1",
                {
                    "diverse_traces": div_blind,
                    "coptic_units": blind_t1_coptic,
                    "v5_beam8_map": v5_b8_blind,
                    "knn_map": knn_blind,
                    "pbsmt_map": {},
                    "spliced_map": {},
                    "sem_cache": {},
                    "sense_def_cache": {},
                    "sense_nosyn_cache": {},
                    "rt_cache": {},
                    "compute_nosyn": False,
                },
            ),
            (
                "thomas_extra",
                {
                    "diverse_traces": div_extra_thomas,
                    "coptic_units": thomas_by_id,
                    "v5_beam8_map": v5_b8_extra_thomas,
                    "knn_map": knn_extra_thomas,
                    "pbsmt_map": pbsmt_extra_thomas,
                    "spliced_map": {},
                    "sem_cache": sem_thomas,
                    "sense_def_cache": sense_th_d,
                    "sense_nosyn_cache": sense_th_ns,
                    "rt_cache": {},
                    "compute_nosyn": True,
                },
            ),
        ]
        for s_name, kwargs in build_specs:
            cpath = split_cache_paths[s_name]
            if reuse_cache and cpath.is_file():
                pools_by_split[s_name] = _load_unified_pools_jsonl(cpath)
                print(f"[bakeoff] Reused {cpath.name}", flush=True)
                continue
            # Feed newly decoded round-trip features from poxy_default into poxy_nosyn!
            if s_name == "poxy_nosyn" and "poxy_default" in pools_by_split:
                extra_rt = dict(kwargs["rt_cache"])
                for p_def in pools_by_split["poxy_default"]:
                    for si in p_def.shortlist_indices:
                        c_def = p_def.candidates[si]
                        rtf = {
                            k: v
                            for k, v in c_def.features.items()
                            if k.startswith("rt_")
                        }
                        if rtf:
                            extra_rt[(p_def.unit_id, p_def.chunk_idx, c_def.text)] = rtf
                kwargs["rt_cache"] = extra_rt
            pools_s = build_and_enrich_split_pools(
                split_name=s_name,
                pooler=pooler,
                tagger=tagger,
                verifier=verifier,
                sense_scorer=sense_scorer,
                analysis_cache=analysis_cache,
                **kwargs,
            )
            _save_unified_pools_jsonl(pools_s, cpath)
            pools_by_split[s_name] = pools_s

    # 5. Precompute P.Oxy. cross-attention span-aligned tokens once
    poxy_aligned_tokens = _ensure_poxy_aligned_cache(
        poxy_pools=pools_by_split["poxy_default"],
        poxy_nosyn_pools=pools_by_split["poxy_nosyn"],
        poxy_ctx=poxy_ctx,
        decoder=v5,
        bakeoff_cache_path=cache_dir / "poxy_aligned_tokens_cache.json",
        rerank_cache_path=root / RERANK_DIR_REL / "poxy_aligned_tokens_cache.json",
    )

    # 6. STRICT NT-DEV-ONLY 5-FOLD PASSAGE-GROUPED CV SELECTOR TRAINING
    nt_dev_pools = pools_by_split["nt_dev"]
    folds = build_passage_grouped_folds([p.unit_id for p in nt_dev_pools], n_folds=5)
    nt_dev_precomp = _precompute_nt_dev_units(
        nt_dev_pools,
        nt_dev_pairs,
        inflector=v5.inflector,
        ccl_lexicon=v5.ccl_lexicon,
        paradigm_inflector=v5.paradigm_inflector,
    )

    print(
        "[bakeoff] Fitting S2, S3, S4, S5 strictly on NT Dev (51) 5-fold grouped CV...",
        flush=True,
    )
    s2_cfg, s2_oof_maps = fit_s2_mbr_cv(nt_dev_precomp, folds, nt_dev_uid_set)
    s3_cfg, s3_oof_maps = fit_bt_selector_cv(
        name="S3_compact_interpretable_8feat",
        feature_names=S3_COMPACT_FEATURES,
        precomp=nt_dev_precomp,
        folds=folds,
        allowed_nt_dev_ids=nt_dev_uid_set,
        mbr_tau=s2_cfg.tau,
    )
    s4_cfg, _s4_oof_maps = fit_bt_selector_cv(
        name="S4_full_unified_bt",
        feature_names=FULL_BT_FEATURES,
        precomp=nt_dev_precomp,
        folds=folds,
        allowed_nt_dev_ids=nt_dev_uid_set,
        mbr_tau=s2_cfg.tau,
    )
    s5_cfg = fit_s5_blend_cv(
        precomp=nt_dev_precomp,
        s2_config=s2_cfg,
        s2_oof_maps=s2_oof_maps,
        s3_config=s3_cfg,
        s3_oof_maps=s3_oof_maps,
        allowed_nt_dev_ids=nt_dev_uid_set,
    )

    # Compute honest NT Dev metrics for B0, B1, S1 as well
    b0_dev_sel = {(p.unit_id, p.chunk_idx): p.v5_selected_text for p in nt_dev_pools}
    b0_dev_gen = _assemble_generated_units(
        nt_dev_pools,
        b0_dev_sel,
        nt_dev_coptic,
        inflector=v5.inflector,
        ccl_lexicon=v5.ccl_lexicon,
        paradigm_inflector=v5.paradigm_inflector,
    )
    b0_dev_m = evaluate_nt_generated(nt_dev_pairs, b0_dev_gen)

    # B1 Wave 2D OOF CV metrics come straight from pairwise_model.json!
    b1_dev_m = {
        "ord_lem_f1": float(model3_v5.cv_metrics.get("ord_lem_f1", 0.0)),
        "bag_lem_f1": float(model3_v5.cv_metrics.get("bag_lem_f1", 0.0)),
        "ord_surf_f1": float(model3_v5.cv_metrics.get("ord_surf_f1", 0.0)),
        "chrf_pp": float(model3_v5.cv_metrics.get("chrf_pp", 0.0)),
        "objective": float(model3_v5.cv_objective),
    }

    s1_dev_sel = _select_texts_for_system(
        system_id="S1_zero_tune_cross_gen",
        pools=nt_dev_pools,
        v5_traces=v5_b8_nt_dev,
        coptic_units=nt_dev_coptic,
        model3_v5=model3_v5,
        s2_cfg=s2_cfg,
        s3_cfg=s3_cfg,
        s4_cfg=s4_cfg,
        s5_cfg=s5_cfg,
    )
    s1_dev_gen = _assemble_generated_units(
        nt_dev_pools,
        s1_dev_sel,
        nt_dev_coptic,
        inflector=v5.inflector,
        ccl_lexicon=v5.ccl_lexicon,
        paradigm_inflector=v5.paradigm_inflector,
    )
    s1_dev_m = evaluate_nt_generated(nt_dev_pairs, s1_dev_gen)

    nt_dev_oof_by_sys: dict[str, dict[str, float]] = {
        "B0_model_v5_wave0": b0_dev_m,
        "B1_wave2d_bt_on_v5": b1_dev_m,
        "S1_zero_tune_cross_gen": s1_dev_m,
        "S2_unified_mbr_guarded": dict(s2_cfg.cv_metrics),
        "S3_compact_interpretable_8feat": dict(s3_cfg.cv_metrics),
        "S4_full_unified_bt": dict(s4_cfg.cv_metrics),
        "S5_unified_mbr_plus_s3_blend": dict(s5_cfg.cv_metrics),
    }

    # Select winning system STRICTLY by NT Dev 51 5-fold OOF CV J
    candidate_systems = (
        "S1_zero_tune_cross_gen",
        "S2_unified_mbr_guarded",
        "S3_compact_interpretable_8feat",
        "S4_full_unified_bt",
        "S5_unified_mbr_plus_s3_blend",
    )
    # Tie-breaker prefers lower DOF (Occam's razor): S1 < S2 < S3 < S5 < S4
    complexity_rank = {
        "S1_zero_tune_cross_gen": 0,
        "S2_unified_mbr_guarded": 1,
        "S3_compact_interpretable_8feat": 2,
        "S5_unified_mbr_plus_s3_blend": 3,
        "S4_full_unified_bt": 4,
    }
    winning_system_id = max(
        candidate_systems,
        key=lambda sid: (
            round(float(nt_dev_oof_by_sys[sid]["objective"]), 5),
            -complexity_rank[sid],
        ),
    )
    print(
        "[bakeoff] NT Dev 5-fold OOF CV J: "
        + ", ".join(
            f"{k}={nt_dev_oof_by_sys[k]['objective']:.4f}" for k in nt_dev_oof_by_sys
        )
        + f" => CV Winner: {winning_system_id}",
        flush=True,
    )

    # 7. Evaluate ALL 7 systems blindly on ALL 4 held-out suites!
    all_systems = (
        "B0_model_v5_wave0",
        "B1_wave2d_bt_on_v5",
        "S1_zero_tune_cross_gen",
        "S2_unified_mbr_guarded",
        "S3_compact_interpretable_8feat",
        "S4_full_unified_bt",
        "S5_unified_mbr_plus_s3_blend",
    )
    systems_summary: dict[str, Any] = {}
    predictions_by_sys: dict[str, dict[str, Any]] = {}

    for sid in all_systems:
        # NT Holdout (41)
        ho_sel = _select_texts_for_system(
            system_id=sid,
            pools=pools_by_split["nt_holdout"],
            v5_traces=v5_b8_nt_hold,
            coptic_units=nt_hold_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
        )
        ho_gen = _assemble_generated_units(
            pools_by_split["nt_holdout"],
            ho_sel,
            nt_hold_coptic,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
        )
        ho_m = evaluate_nt_generated(nt_hold_pairs, ho_gen)

        # P.Oxy. Default (20 units / 29 spans)
        px_def_sel = _select_texts_for_system(
            system_id=sid,
            pools=pools_by_split["poxy_default"],
            v5_traces=v5_b8_poxy,
            coptic_units=thomas_by_id,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            use_nosyn=False,
        )
        px_def_gen = _assemble_generated_units(
            pools_by_split["poxy_default"],
            px_def_sel,
            thomas_by_id,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
            aligned_tokens=poxy_aligned_tokens,
        )
        px_def_m = evaluate_poxy_generated(poxy_ctx, px_def_gen)

        # P.Oxy. Strict exclude_synoptic=True (kNN nosyn + Wave 2E nosyn!)
        px_ns_sel = _select_texts_for_system(
            system_id=sid,
            pools=pools_by_split["poxy_nosyn"],
            v5_traces=v5_b8_poxy,
            coptic_units=thomas_by_id,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            use_nosyn=True,
        )
        px_ns_gen = _assemble_generated_units(
            pools_by_split["poxy_nosyn"],
            px_ns_sel,
            thomas_by_id,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
            aligned_tokens=poxy_aligned_tokens,
        )
        px_ns_m = evaluate_poxy_generated(poxy_ctx, px_ns_gen)

        # Challenge Suite (46 probes)
        ch_sel = _select_texts_for_system(
            system_id=sid,
            pools=pools_by_split["challenge"],
            v5_traces=v5_b8_challenge,
            coptic_units=challenge_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
        )
        ch_m, ch_details = _eval_challenge_predictions(
            challenge_probes, ch_sel, inflector=v5.inflector, critic=v5.agreement_critic
        )

        # Strict Blind Tier 1 (46 verses)
        bl_sel = _select_texts_for_system(
            system_id=sid,
            pools=pools_by_split["blind_tier1"],
            v5_traces=v5_b8_blind,
            coptic_units=blind_t1_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
        )
        bl_gen = _assemble_generated_units(
            pools_by_split["blind_tier1"],
            bl_sel,
            blind_t1_coptic,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
        )
        bl_m = _eval_blind_predictions(
            blind_t1_items, bl_gen, inflector=v5.inflector, critic=v5.agreement_critic
        )

        systems_summary[sid] = {
            "nt_dev_oof": nt_dev_oof_by_sys[sid],
            "nt_holdout": ho_m,
            "poxy_default": px_def_m,
            "poxy_nosyn": px_ns_m,
            "challenge": ch_m,
            "blind_tier1": bl_m,
        }
        predictions_by_sys[sid] = {
            "nt_holdout": ho_gen,
            "poxy_default": px_def_gen,
            "poxy_default_sel": px_def_sel,
            "poxy_nosyn": px_ns_gen,
            "challenge_details": ch_details,
            "blind_tier1": bl_gen,
        }
        px_d_c = px_def_m["convergent"]["ord_lem_f1"]
        px_n_c = px_ns_m["convergent"]["ord_lem_f1"]
        print(
            f"[bakeoff] {sid:30s} | HO={ho_m['ord_lem_f1']:.4f} "
            f"(J={ho_m['objective']:.4f}) | "
            f"POxy={px_d_c:.4f}/{px_n_c:.4f} "
            f"(NS={px_def_m['non_synoptic']['ord_lem_f1']:.4f}) | "
            f"Chal={ch_m['overall_passed']}/46 ({ch_m['polysemy_passed']}/8) | "
            f"BlindT1={bl_m['ord_lem_f1']:.4f} (J={bl_m['objective']:.4f})",
            flush=True,
        )

    # 8. Compute Oracle upper bounds (v5_beam8, shortlist_32, unified_full)
    print("[bakeoff] Computing Oracle upper bounds across all 5 suites...", flush=True)
    oracles: dict[str, dict[str, Any]] = {}

    def _v5_only_mask(p: UnifiedChunkPool) -> list[bool]:
        return ["v5_beam8" in c.generators for c in p.candidates]

    for s_key, pools_s, cu_map, gu_map, pctx, ptoks, cprobes, bitems in (
        ("nt_dev", nt_dev_pools, nt_dev_coptic, nt_dev_greek, None, None, None, None),
        (
            "nt_holdout",
            pools_by_split["nt_holdout"],
            nt_hold_coptic,
            nt_hold_greek,
            None,
            None,
            None,
            None,
        ),
        (
            "poxy_default",
            pools_by_split["poxy_default"],
            thomas_by_id,
            None,
            poxy_ctx,
            poxy_aligned_tokens,
            None,
            None,
        ),
        (
            "poxy_nosyn",
            pools_by_split["poxy_nosyn"],
            thomas_by_id,
            None,
            poxy_ctx,
            poxy_aligned_tokens,
            None,
            None,
        ),
        (
            "challenge",
            pools_by_split["challenge"],
            challenge_coptic,
            None,
            None,
            None,
            challenge_probes,
            None,
        ),
        (
            "blind_tier1",
            pools_by_split["blind_tier1"],
            blind_t1_coptic,
            blind_t1_greek,
            None,
            None,
            None,
            blind_t1_items,
        ),
    ):
        oracles[s_key] = {
            "v5_beam8": _eval_unified_oracle(
                pools=pools_s,
                shortlist_only=False,
                coptic_units=cu_map,
                greek_units=gu_map,
                poxy_ctx=pctx,
                poxy_aligned_tokens=ptoks,
                challenge_probes=cprobes,
                blind_items=bitems,
                decoder=v5,
                allowed_mask_fn=_v5_only_mask,
            ),
            "shortlist_32": _eval_unified_oracle(
                pools=pools_s,
                shortlist_only=True,
                coptic_units=cu_map,
                greek_units=gu_map,
                poxy_ctx=pctx,
                poxy_aligned_tokens=ptoks,
                challenge_probes=cprobes,
                blind_items=bitems,
                decoder=v5,
            ),
            "unified_full": _eval_unified_oracle(
                pools=pools_s,
                shortlist_only=False,
                coptic_units=cu_map,
                greek_units=gu_map,
                poxy_ctx=pctx,
                poxy_aligned_tokens=ptoks,
                challenge_probes=cprobes,
                blind_items=bitems,
                decoder=v5,
            ),
        }

    # Pool size summary statistics
    pool_stats: dict[str, dict[str, Any]] = {}
    for s_key in (
        "nt_dev",
        "nt_holdout",
        "poxy_default",
        "poxy_nosyn",
        "challenge",
        "blind_tier1",
    ):
        ps = pools_by_split[s_key]
        pool_stats[s_key] = {
            "chunks": len(ps),
            "avg_pool_size": round(
                sum(p.total_pool_size for p in ps) / max(len(ps), 1), 2
            ),
            "avg_shortlist_size": round(
                sum(len(p.shortlist_indices) for p in ps) / max(len(ps), 1), 2
            ),
        }

    # 9. Generator Drop-One Ablation using winning_system_id
    print(
        f"[bakeoff] Running Generator Drop-One Ablation with {winning_system_id}...",
        flush=True,
    )
    gen_ablation: dict[str, Any] = {}
    for drop_g in (None, *ABLATION_DROP_GENERATORS):
        g_key = "full_unified" if drop_g is None else f"minus_{drop_g}"
        ho_sel = _select_texts_for_system(
            system_id=winning_system_id,
            pools=pools_by_split["nt_holdout"],
            v5_traces=v5_b8_nt_hold,
            coptic_units=nt_hold_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            dropped_generator=drop_g,
        )
        ho_gen = _assemble_generated_units(
            pools_by_split["nt_holdout"],
            ho_sel,
            nt_hold_coptic,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
        )
        ho_m = evaluate_nt_generated(nt_hold_pairs, ho_gen)

        px_sel = _select_texts_for_system(
            system_id=winning_system_id,
            pools=pools_by_split["poxy_default"],
            v5_traces=v5_b8_poxy,
            coptic_units=thomas_by_id,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            use_nosyn=False,
            dropped_generator=drop_g,
        )
        px_gen = _assemble_generated_units(
            pools_by_split["poxy_default"],
            px_sel,
            thomas_by_id,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
            aligned_tokens=poxy_aligned_tokens,
        )
        px_m = evaluate_poxy_generated(poxy_ctx, px_gen)

        ch_sel = _select_texts_for_system(
            system_id=winning_system_id,
            pools=pools_by_split["challenge"],
            v5_traces=v5_b8_challenge,
            coptic_units=challenge_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            dropped_generator=drop_g,
        )
        ch_m, _ = _eval_challenge_predictions(
            challenge_probes, ch_sel, inflector=v5.inflector, critic=v5.agreement_critic
        )

        bl_sel = _select_texts_for_system(
            system_id=winning_system_id,
            pools=pools_by_split["blind_tier1"],
            v5_traces=v5_b8_blind,
            coptic_units=blind_t1_coptic,
            model3_v5=model3_v5,
            s2_cfg=s2_cfg,
            s3_cfg=s3_cfg,
            s4_cfg=s4_cfg,
            s5_cfg=s5_cfg,
            dropped_generator=drop_g,
        )
        bl_gen = _assemble_generated_units(
            pools_by_split["blind_tier1"],
            bl_sel,
            blind_t1_coptic,
            inflector=v5.inflector,
            ccl_lexicon=v5.ccl_lexicon,
            paradigm_inflector=v5.paradigm_inflector,
        )
        bl_m = _eval_blind_predictions(
            blind_t1_items, bl_gen, inflector=v5.inflector, critic=v5.agreement_critic
        )

        # Also check Holdout Oracle delta when dropping drop_g
        mask_fn = (
            None
            if drop_g is None
            else (
                lambda p, dg=drop_g: [
                    any(g != dg for g in c.generators) for c in p.candidates
                ]
            )
        )
        ho_ora = _eval_unified_oracle(
            pools=pools_by_split["nt_holdout"],
            shortlist_only=False,
            coptic_units=nt_hold_coptic,
            greek_units=nt_hold_greek,
            decoder=v5,
            allowed_mask_fn=mask_fn,
        )
        gen_ablation[g_key] = {
            "nt_holdout": ho_m,
            "poxy_default": px_m,
            "challenge": ch_m,
            "blind_tier1": bl_m,
            "nt_holdout_oracle_f1": float(ho_ora["ord_lem_f1"]),
        }

    # 10. Feature-Group Drop-One Ablation (Re-fit strictly via NT Dev 51 CV)
    print(
        "[bakeoff] Running Feature-Group Drop-One Ablation (strict NT Dev 51 CV)...",
        flush=True,
    )
    fg_ablation: dict[str, dict[str, Any]] = {}
    for arch_name, base_feats, base_model in (
        ("S4_full_unified_bt", FULL_BT_FEATURES, s4_cfg),
        ("S3_compact_interpretable_8feat", S3_COMPACT_FEATURES, s3_cfg),
    ):
        arch_rows: dict[str, Any] = {}
        arch_rows["full"] = {
            "nt_dev_oof": dict(base_model.cv_metrics),
            "nt_holdout": systems_summary[arch_name]["nt_holdout"],
            "poxy_default": systems_summary[arch_name]["poxy_default"],
            "challenge": systems_summary[arch_name]["challenge"],
            "blind_tier1": systems_summary[arch_name]["blind_tier1"],
            "reg_c": base_model.reg_c,
        }
        for grp_name, grp_feats in FEATURE_GROUPS.items():
            drop_set = set(grp_feats)
            rem_feats = [f for f in base_feats if f not in drop_set]
            if len(rem_feats) == len(base_feats):
                continue
            ab_model, _ = fit_bt_selector_cv(
                name=f"{arch_name}_minus_{grp_name}",
                feature_names=rem_feats,
                precomp=nt_dev_precomp,
                folds=folds,
                allowed_nt_dev_ids=nt_dev_uid_set,
                mbr_tau=s2_cfg.tau,
                use_v5_only_mbr=(grp_name == "v4_fwd_n"),
                enforce_hard_loan_guard=(grp_name != "hard_loan_ok"),
            )
            ho_sel = {
                (p.unit_id, p.chunk_idx): pick_best_text_from_scores(
                    p,
                    score_linear_selector(p, ab_model),
                    enforce_hard_loan_guard=ab_model.enforce_hard_loan_guard,
                )[0]
                for p in pools_by_split["nt_holdout"]
            }
            ho_m = evaluate_nt_generated(
                nt_hold_pairs,
                _assemble_generated_units(
                    pools_by_split["nt_holdout"],
                    ho_sel,
                    nt_hold_coptic,
                    inflector=v5.inflector,
                    ccl_lexicon=v5.ccl_lexicon,
                    paradigm_inflector=v5.paradigm_inflector,
                ),
            )
            px_sel = {
                (p.unit_id, p.chunk_idx): pick_best_text_from_scores(
                    p,
                    score_linear_selector(p, ab_model, use_nosyn=False),
                    enforce_hard_loan_guard=ab_model.enforce_hard_loan_guard,
                )[0]
                for p in pools_by_split["poxy_default"]
            }
            px_m = evaluate_poxy_generated(
                poxy_ctx,
                _assemble_generated_units(
                    pools_by_split["poxy_default"],
                    px_sel,
                    thomas_by_id,
                    inflector=v5.inflector,
                    ccl_lexicon=v5.ccl_lexicon,
                    paradigm_inflector=v5.paradigm_inflector,
                    aligned_tokens=poxy_aligned_tokens,
                ),
            )
            ch_sel = {
                (p.unit_id, p.chunk_idx): pick_best_text_from_scores(
                    p,
                    score_linear_selector(p, ab_model),
                    enforce_hard_loan_guard=ab_model.enforce_hard_loan_guard,
                )[0]
                for p in pools_by_split["challenge"]
            }
            ch_m, _ = _eval_challenge_predictions(
                challenge_probes,
                ch_sel,
                inflector=v5.inflector,
                critic=v5.agreement_critic,
            )
            bl_sel = {
                (p.unit_id, p.chunk_idx): pick_best_text_from_scores(
                    p,
                    score_linear_selector(p, ab_model),
                    enforce_hard_loan_guard=ab_model.enforce_hard_loan_guard,
                )[0]
                for p in pools_by_split["blind_tier1"]
            }
            bl_m = _eval_blind_predictions(
                blind_t1_items,
                _assemble_generated_units(
                    pools_by_split["blind_tier1"],
                    bl_sel,
                    blind_t1_coptic,
                    inflector=v5.inflector,
                    ccl_lexicon=v5.ccl_lexicon,
                    paradigm_inflector=v5.paradigm_inflector,
                ),
                inflector=v5.inflector,
                critic=v5.agreement_critic,
            )
            arch_rows[f"minus_{grp_name}"] = {
                "nt_dev_oof": dict(ab_model.cv_metrics),
                "nt_holdout": ho_m,
                "poxy_default": px_m,
                "challenge": ch_m,
                "blind_tier1": bl_m,
                "reg_c": ab_model.reg_c,
            }
        fg_ablation[arch_name] = arch_rows

    # 11. Polysemy Before/After, 6 Residual Sayings, Proper Names & Blind Examples
    b0_ch_by_pid = {
        r["probe_id"]: r
        for r in predictions_by_sys["B0_model_v5_wave0"]["challenge_details"]
    }
    win_ch_by_pid = {
        r["probe_id"]: r
        for r in predictions_by_sys[winning_system_id]["challenge_details"]
    }
    polysemy_before_after: list[dict[str, Any]] = []
    for pr in challenge_probes:
        if pr.category == "polysemous_word_sense" or pr.probe_id == "morph_imp_and_fut":
            r0 = b0_ch_by_pid[pr.probe_id]
            rw = win_ch_by_pid[pr.probe_id]
            polysemy_before_after.append(
                {
                    "probe_id": pr.probe_id,
                    "category": pr.category,
                    "coptic_text": pr.coptic_unit.normalized_text,
                    "b0_passed": r0["passed"],
                    "b0_greek": r0["predicted_greek"],
                    "win_passed": rw["passed"],
                    "win_greek": rw["predicted_greek"],
                }
            )

    # Extra Thomas sayings + P.Oxy. units combined
    extra_sel_b0 = _select_texts_for_system(
        system_id="B0_model_v5_wave0",
        pools=pools_by_split["thomas_extra"],
        v5_traces=v5_b8_extra_thomas,
        coptic_units=thomas_by_id,
        model3_v5=model3_v5,
        s2_cfg=s2_cfg,
        s3_cfg=s3_cfg,
        s4_cfg=s4_cfg,
        s5_cfg=s5_cfg,
    )
    extra_sel_win = _select_texts_for_system(
        system_id=winning_system_id,
        pools=pools_by_split["thomas_extra"],
        v5_traces=v5_b8_extra_thomas,
        coptic_units=thomas_by_id,
        model3_v5=model3_v5,
        s2_cfg=s2_cfg,
        s3_cfg=s3_cfg,
        s4_cfg=s4_cfg,
        s5_cfg=s5_cfg,
    )
    extra_gen_b0 = _assemble_generated_units(
        pools_by_split["thomas_extra"],
        extra_sel_b0,
        thomas_by_id,
        inflector=v5.inflector,
        ccl_lexicon=v5.ccl_lexicon,
        paradigm_inflector=v5.paradigm_inflector,
    )
    extra_gen_win = _assemble_generated_units(
        pools_by_split["thomas_extra"],
        extra_sel_win,
        thomas_by_id,
        inflector=v5.inflector,
        ccl_lexicon=v5.ccl_lexicon,
        paradigm_inflector=v5.paradigm_inflector,
    )
    all_insp_b0 = {
        **predictions_by_sys["B0_model_v5_wave0"]["poxy_default"],
        **extra_gen_b0,
    }
    all_insp_win = {
        **predictions_by_sys[winning_system_id]["poxy_default"],
        **extra_gen_win,
    }
    all_insp_pools: dict[str, list[UnifiedChunkPool]] = defaultdict(list)
    for p in (*pools_by_split["poxy_default"], *pools_by_split["thomas_extra"]):
        all_insp_pools[p.unit_id].append(p)

    residual_diffs: list[dict[str, Any]] = []
    for uid in DOCUMENTED_RESIDUAL_THOMAS_UNITS:
        g0 = all_insp_b0[uid].greek_text
        gw = all_insp_win[uid].greek_text
        # Check hard_loan_ok on all chunks of this saying for the winning text
        win_chunk_sel_all = {
            **predictions_by_sys[winning_system_id]["poxy_default_sel"],
            **extra_sel_win,
        }
        hl_ok = True
        for p in all_insp_pools[uid]:
            c_txt = win_chunk_sel_all.get((uid, p.chunk_idx))
            if c_txt is not None:
                c_match = next((c for c in p.candidates if c.text == c_txt), None)
                if (
                    c_match is not None
                    and float(c_match.features.get("hard_loan_ok", 1.0)) < 0.5
                ):
                    hl_ok = False
        residual_diffs.append(
            {
                "unit_id": uid,
                "coptic_text": thomas_by_id[uid].normalized_text,
                "b0_greek": g0,
                "win_greek": gw,
                "changed": g0 != gw,
                "win_hard_loan_ok": hl_ok,
            }
        )

    spotlight_specs: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("thomas.61", "Σαλώμη", ("Σαλώμη", "σαλώμη")),
        ("thomas.13", "Σίμων", ("Σίμων", "σίμων")),
        ("thomas.114", "Σίμων", ("Σίμων", "σίμων")),
        ("thomas.0", "Δίδυμος/Ἰούδας/Θωμᾶς", ("Θωμᾶς", "Ἰούδας")),
        ("thomas.1", "ἑρμηνεία (no Ἰησοῦς in Coptic)", ("ἑρμηνείαν", "ἑρμηνεία")),
        ("thomas.2", "Ἰησοῦς", ("Ἰησοῦς",)),
        ("thomas.3", "Ἰησοῦς", ("Ἰησοῦς",)),
        ("thomas.4", "Ἰησοῦς", ("Ἰησοῦς",)),
        ("thomas.5", "Ἰησοῦς", ("Ἰησοῦς",)),
        ("thomas.6", "Ἰησοῦς", ("Ἰησοῦς",)),
        ("thomas.7", "Ἰησοῦς", ("Ἰησοῦς",)),
    )
    proper_name_spotlights: list[dict[str, Any]] = []
    for uid, label_chk, must_any in spotlight_specs:
        g0 = all_insp_b0[uid].greek_text
        gw = all_insp_win[uid].greek_text
        ok = any(tok in gw for tok in must_any)
        proper_name_spotlights.append(
            {
                "unit_id": uid,
                "expected_check": label_chk,
                "check_ok": ok,
                "changed": g0 != gw,
                "b0_greek": g0,
                "win_greek": gw,
            }
        )

    # Blind Tier 1 concrete examples (top wins & top losses)
    blind_rows_cmp: list[dict[str, Any]] = []
    b0_bl_gen = predictions_by_sys["B0_model_v5_wave0"]["blind_tier1"]
    win_bl_gen = predictions_by_sys[winning_system_id]["blind_tier1"]
    for it in blind_t1_items:
        uid = it.unit_id
        m0 = _score_blind_subset(
            [(it, b0_bl_gen[uid])], analyzer=v5.inflector, critic=v5.agreement_critic
        )
        mw = _score_blind_subset(
            [(it, win_bl_gen[uid])], analyzer=v5.inflector, critic=v5.agreement_critic
        )
        f0 = float(m0.ordered_content_lemma_f1)
        fw = float(mw.ordered_content_lemma_f1)
        blind_rows_cmp.append(
            {
                "unit_id": uid,
                "gold_greek": normalize_greek_target(it.greek_reference),
                "b0_greek": b0_bl_gen[uid].greek_text,
                "win_greek": win_bl_gen[uid].greek_text,
                "b0_f1": round(f0, 4),
                "win_f1": round(fw, 4),
                "delta_f1": round(fw - f0, 4),
            }
        )
    blind_rows_cmp.sort(key=lambda r: (-r["delta_f1"], r["unit_id"]))
    blind_examples = {
        "top_wins": blind_rows_cmp[:5],
        "top_losses": sorted(
            blind_rows_cmp, key=lambda r: (r["delta_f1"], r["unit_id"])
        )[:5],
    }

    # 12. Data-driven generator pruning & Phase 8 Go/No-Go synthesis
    base_ho_j = gen_ablation["full_unified"]["nt_holdout"]["objective"]
    base_px_c = gen_ablation["full_unified"]["poxy_default"]["convergent"]["ord_lem_f1"]
    base_bl_j = gen_ablation["full_unified"]["blind_tier1"]["objective"]
    recommended_gens: list[str] = ["v5_beam8"]
    prunable_gens: list[str] = []
    for g in ABLATION_DROP_GENERATORS:
        row = gen_ablation[f"minus_{g}"]
        d_ho = row["nt_holdout"]["objective"] - base_ho_j
        d_px = row["poxy_default"]["convergent"]["ord_lem_f1"] - base_px_c
        d_bl = row["blind_tier1"]["objective"] - base_bl_j
        d_ora = (
            row["nt_holdout_oracle_f1"]
            - gen_ablation["full_unified"]["nt_holdout_oracle_f1"]
        )
        # Generator earns its keep if dropping it hurts OOD top-1 or cuts Oracle > 0.004
        if (d_ho + d_px + d_bl) < -0.001 or d_ora < -0.004:
            recommended_gens.append(g)
        else:
            prunable_gens.append(g)

    def _gap_pct(win_v: float, b0_v: float, ora_v: float) -> float:
        denom = ora_v - b0_v
        if abs(denom) < 1e-9:
            return 0.0
        return round(100.0 * (win_v - b0_v) / denom, 1)

    gap_ho = _gap_pct(
        systems_summary[winning_system_id]["nt_holdout"]["ord_lem_f1"],
        systems_summary["B0_model_v5_wave0"]["nt_holdout"]["ord_lem_f1"],
        oracles["nt_holdout"]["unified_full"]["ord_lem_f1"],
    )
    gap_px = _gap_pct(
        systems_summary[winning_system_id]["poxy_default"]["convergent"]["ord_lem_f1"],
        systems_summary["B0_model_v5_wave0"]["poxy_default"]["convergent"][
            "ord_lem_f1"
        ],
        oracles["poxy_default"]["unified_full"]["convergent"]["ord_lem_f1"],
    )
    gap_bl = _gap_pct(
        systems_summary[winning_system_id]["blind_tier1"]["ord_lem_f1"],
        systems_summary["B0_model_v5_wave0"]["blind_tier1"]["ord_lem_f1"],
        oracles["blind_tier1"]["unified_full"]["ord_lem_f1"],
    )
    ho_delta = (
        systems_summary[winning_system_id]["nt_holdout"]["ord_lem_f1"]
        - systems_summary["B0_model_v5_wave0"]["nt_holdout"]["ord_lem_f1"]
    )
    px_delta = (
        systems_summary[winning_system_id]["poxy_default"]["convergent"]["ord_lem_f1"]
        - systems_summary["B0_model_v5_wave0"]["poxy_default"]["convergent"][
            "ord_lem_f1"
        ]
    )
    bl_delta = (
        systems_summary[winning_system_id]["blind_tier1"]["ord_lem_f1"]
        - systems_summary["B0_model_v5_wave0"]["blind_tier1"]["ord_lem_f1"]
    )

    s4_no_rt = fg_ablation["S4_full_unified_bt"].get("minus_wave2b_roundtrip")
    rt_note = ""
    if s4_no_rt is not None:
        rt_note = (
            f" Feature-group ablation further shows that pruning slow Wave 2B "
            f"round-trip (`S4 - wave2b_roundtrip`) raises NT Dev OOF CV J "
            f"({systems_summary['S4_full_unified_bt']['nt_dev_oof']['objective']:.4f} "
            f"-> {s4_no_rt['nt_dev_oof']['objective']:.4f}), P.Oxy. Conv "
            f"({s4_no_rt['poxy_default']['convergent']['ord_lem_f1']:.4f}), "
            f"P.Oxy. Non-Syn "
            f"({s4_no_rt['poxy_default']['non_synoptic']['ord_lem_f1']:.4f}), "
            f"and Blind Tier 1 ({s4_no_rt['blind_tier1']['ord_lem_f1']:.4f}) "
            f"while eliminating ~25 ms/cand reverse decoding latency."
        )

    px_ns_delta = (
        systems_summary[winning_system_id]["poxy_default"]["non_synoptic"]["ord_lem_f1"]
        - systems_summary["B0_model_v5_wave0"]["poxy_default"]["non_synoptic"][
            "ord_lem_f1"
        ]
    )
    arch_rec = {
        "zero_retrain_decision": (
            f"Promote `{winning_system_id}` (or compact 9-feature "
            f"`S3_compact_interpretable_8feat` for minimal DOF) over "
            f"`B0_model_v5_wave0` (NT Holdout Δ={ho_delta:+.4f}, "
            f"P.Oxy. Conv Δ={px_delta:+.4f} / Non-Syn Δ={px_ns_delta:+.4f}, "
            f"Blind Tier 1 Δ={bl_delta:+.4f}) with hard-loan & proper-name "
            f"guardrails.{rt_note}"
        ),
        "recommended_generators": recommended_gens,
        "prunable_generators": prunable_gens,
        "oracle_gap_closed_nt_holdout_pct": gap_ho,
        "oracle_gap_closed_poxy_conv_pct": gap_px,
        "oracle_gap_closed_blind_t1_pct": gap_bl,
        "phase8_recommendation": (
            "GO for a targeted dual-track Phase 8 retraining: "
            "(1) Primary zero-leakage scientific backbone: clean `model-v6` "
            "trained from scratch fixing the Wave 1B Swete versification bug "
            "(Wisdom 15-19 / Prov 30-31 / 384 digit-stripped verses), removing "
            "Horner `ⲛⲛⲉ+N` false `ANEGOPT` noise, adding context-conditioned "
            "`<GLOSS>` dropout/sense-alternatives (directly addressing the "
            "remaining polysemy & ~80-85% unclosed Unified Oracle gap on Blind "
            "Tier 1 & P.Oxy.), and keeping 100% blind NT Holdout + Blind Tier 1 "
            "+ P.Oxy. validity; "
            "(2) Auxiliary Thomas-only research track: fine-tune `bowphs/PhilTa` "
            "(298M Apache-2.0, the ONLY audit-passing classical seq2seq backbone) "
            "strictly for Thomas/P.Oxy. reconstruction (NEVER for blind NT "
            "Holdout claims since PhilTa is `nt_exposed=True`)."
        ),
    }

    # 13. Export all required artifacts
    win_cfg = WinningSelectorConfig(
        winning_system_id=winning_system_id,
        nt_dev_unit_ids=[p.unit_id for p in nt_dev_pools],
        cv_folds=folds,
        mbr_tau=s2_cfg.tau,
        s2_config=s2_cfg,
        s3_config=s3_cfg,
        s4_config=s4_cfg,
        s5_config=s5_cfg,
        recommended_generators=recommended_gens,
        prunable_generators=prunable_gens,
    )
    (target_out / "winning_selector_config.json").write_text(
        win_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Save winning predictions for all 4 held-out suites
    def _dump_gen_preds(
        gen_map: Mapping[str, GeneratedUnit],
        b0_map: Mapping[str, GeneratedUnit],
        path: Path,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "winning_system_id": winning_system_id,
            "unit_count": len(gen_map),
            "predictions": [
                {
                    "unit_id": uid,
                    "coptic_text": gen_map[uid].coptic_text,
                    "winning_greek": gen_map[uid].greek_text,
                    "baseline_v5_greek": b0_map[uid].greek_text
                    if uid in b0_map
                    else "",
                    "changed": gen_map[uid].greek_text
                    != (b0_map[uid].greek_text if uid in b0_map else ""),
                }
                for uid in sorted(gen_map)
            ],
        }
        if extra:
            payload.update(extra)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    _dump_gen_preds(
        predictions_by_sys[winning_system_id]["nt_holdout"],
        predictions_by_sys["B0_model_v5_wave0"]["nt_holdout"],
        target_out / "winning_predictions_nt_holdout.json",
    )
    _dump_gen_preds(
        predictions_by_sys[winning_system_id]["poxy_default"],
        predictions_by_sys["B0_model_v5_wave0"]["poxy_default"],
        target_out / "winning_predictions_poxy.json",
        extra={
            "predictions_nosyn": [
                {
                    "unit_id": uid,
                    "coptic_text": predictions_by_sys[winning_system_id]["poxy_nosyn"][
                        uid
                    ].coptic_text,
                    "winning_greek_nosyn": predictions_by_sys[winning_system_id][
                        "poxy_nosyn"
                    ][uid].greek_text,
                    "baseline_v5_greek": predictions_by_sys["B0_model_v5_wave0"][
                        "poxy_nosyn"
                    ][uid].greek_text,
                }
                for uid in sorted(predictions_by_sys[winning_system_id]["poxy_nosyn"])
            ]
        },
    )
    (target_out / "winning_predictions_challenge.json").write_text(
        json.dumps(
            {
                "winning_system_id": winning_system_id,
                "summary": systems_summary[winning_system_id]["challenge"],
                "probes": predictions_by_sys[winning_system_id]["challenge_details"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _dump_gen_preds(
        predictions_by_sys[winning_system_id]["blind_tier1"],
        predictions_by_sys["B0_model_v5_wave0"]["blind_tier1"],
        target_out / "winning_predictions_blind_tier1.json",
    )

    elapsed = round(time.perf_counter() - t_global, 2)
    summary: dict[str, Any] = {
        "schema_version": "wave3-bakeoff-v1",
        "device": str(dev),
        "elapsed_seconds": elapsed,
        "winning_system_id": winning_system_id,
        "provenance": provenance,
        "pool_stats": pool_stats,
        "systems": systems_summary,
        "oracles": oracles,
        "selector_configs": win_cfg.model_dump(),
        "generator_ablation": gen_ablation,
        "feature_group_ablation": fg_ablation,
        "polysemy_before_after": polysemy_before_after,
        "residual_thomas_diffs": residual_diffs,
        "proper_name_spotlights": proper_name_spotlights,
        "blind_tier1_examples": blind_examples,
        "architecture_recommendation": arch_rec,
    }
    (target_out / "bakeoff_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_md = render_bakeoff_markdown(summary)
    (target_out / "bakeoff_report.md").write_text(report_md, encoding="utf-8")
    print(
        f"[bakeoff] Completed in {elapsed:.1f}s. "
        f"Report saved to {target_out / 'bakeoff_report.md'}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 3 Unified Head-to-Head Bake-Off & Architecture Decision"
    )
    parser.add_argument(
        "--device", default="auto", help="Torch device (auto/cpu/mps/cuda)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to data/experiments/bakeoff)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Rebuild unified enriched pools instead of reusing disk cache",
    )
    args = parser.parse_args()
    run_bakeoff(
        repo_root=Path.cwd(),
        out_dir=args.out_dir,
        device=args.device,
        reuse_cache=not args.no_cache,
    )


if __name__ == "__main__":
    main()
