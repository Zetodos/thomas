# SPDX-License-Identifier: Apache-2.0
"""Quality-Aware Hybrid Minimum Bayes Risk (MBR) selector for Koine Greek pools.

Implements:
- Koine-specific candidate-vs-candidate utility ``u(h, y)`` combining:
  1. Ordered content-lemma LCS F1 (via ``KoineMorphTagger`` or ``GreekInflector``),
  2. Sentence-level chrF++ (char n=1..6 + word n=1..2, beta=2),
  3. Morphological tag overlap LCS F1 (POS + Case/Num or Mood/Tense/Pers/Num).
- Posterior weighting ``q(y)`` over single- or multi-generator candidate pools:
  - ``neural``: ``q(y) ∝ exp(fwd_n(y) / tau)``
  - ``noisy_channel``: ``q(y) ∝ exp((fwd_n(y) + beta_lm * lm_n(y)) / tau)``
  - ``multi_gen``: generator-balanced consensus mixture across distinct generators
    (e.g. ``v5`` + ``knn_mt`` + ``pbsmt`` + ``spliced``), uniform or softmax-weighted
    within each generator so cross-architecture consensus amplifies true translations.
- Hybrid MBR scoring:
  ``score(h) = E_{y~q}[u(h, y)] + gamma_fwd * fwd_n(h) + gamma_lm * lm_n(h)
               - gamma_pen * hard_penalties(h) + gamma_rt * rt_f1(h) ...``
  plus per-candidate ``mbr_utility`` export for downstream Wave 3 rerankers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.mbr_utility import (
    CONTENT_POS,
    CandidateAnalysis,
    _directed_chrf_pp,
    _extract_char_ngrams,
    _extract_word_ngrams,
    _lcs_len,
    _morph_tag_signature,
    _normalize_polytonic_surface,
    _strip_greek_diacritics,
    analyze_greek_candidate,
    koine_mbr_utility,
    koine_mbr_utility_breakdown,
    morph_tag_lcs_f1,
    ordered_content_lemma_lcs_f1,
    sentence_chrf_pp,
)
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate

PosteriorMode = Literal["neural", "noisy_channel", "multi_gen"]


def canonical_generator_family(source_generator: str) -> str:
    """Map raw ``ScoredCandidate.source_generator`` labels to canonical families."""
    raw = source_generator.strip().lower()
    if not raw or raw.startswith("v5") or raw in {"neural", "beam", "pass1", "pass2"}:
        return "v5"
    if "splice" in raw:
        return "spliced"
    if "knn" in raw:
        return "knn_mt"
    if "pbsmt" in raw or "smt" in raw:
        return "pbsmt"
    return raw


__all__ = [
    "CONTENT_POS",
    "CandidateAnalysis",
    "PosteriorMode",
    "_directed_chrf_pp",
    "_extract_char_ngrams",
    "_extract_word_ngrams",
    "_lcs_len",
    "_morph_tag_signature",
    "_normalize_polytonic_surface",
    "_strip_greek_diacritics",
    "analyze_greek_candidate",
    "canonical_generator_family",
    "koine_mbr_utility",
    "koine_mbr_utility_breakdown",
    "morph_tag_lcs_f1",
    "ordered_content_lemma_lcs_f1",
    "sentence_chrf_pp",
]


def compute_utility_matrices(
    analyses: Sequence[CandidateAnalysis],
    *,
    chrf_beta: float = 2.0,
    symmetric_chrf: bool = True,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Precompute ``(lem_lcs, chrf_pp, morph_f1)`` pairwise ``N x N`` matrices."""
    n = len(analyses)
    lem_mat = [[1.0] * n for _ in range(n)]
    chrf_mat = [[1.0] * n for _ in range(n)]
    morph_mat = [[1.0] * n for _ in range(n)]

    for i in range(n):
        ai = analyses[i]
        for j in range(i + 1, n):
            aj = analyses[j]
            lem_v = ordered_content_lemma_lcs_f1(ai, aj)
            lem_mat[i][j] = lem_v
            lem_mat[j][i] = lem_v

            morph_v = morph_tag_lcs_f1(ai, aj)
            morph_mat[i][j] = morph_v
            morph_mat[j][i] = morph_v

            if symmetric_chrf or abs(chrf_beta - 1.0) < 1e-9:
                chrf_v = sentence_chrf_pp(
                    ai, aj, beta=chrf_beta, symmetric=symmetric_chrf
                )
                chrf_mat[i][j] = chrf_v
                chrf_mat[j][i] = chrf_v
            else:
                chrf_mat[i][j] = _directed_chrf_pp(ai, aj, beta=chrf_beta)
                chrf_mat[j][i] = _directed_chrf_pp(aj, ai, beta=chrf_beta)

    return lem_mat, chrf_mat, morph_mat


class MbrConfig(BaseModel):
    """Configuration for Quality-Aware Hybrid MBR candidate selection."""

    w_lem_lcs: float = 0.45
    w_chrf: float = 0.40
    w_morph_f1: float = 0.15
    chrf_beta: float = 2.0
    symmetric_chrf: bool = True

    posterior_mode: PosteriorMode = "multi_gen"
    tau: float = 0.25
    beta_lm: float = 0.08
    alpha_qual: float = 0.0
    multi_gen_uniform: bool = False
    generator_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "v5": 1.0,
            "knn_mt": 0.65,
            "pbsmt": 0.35,
            "spliced": 0.20,
        }
    )

    # Hybrid linear terms added to E_{y~q}[u(h, y)]
    gamma_fwd: float = 0.0
    gamma_lm: float = 0.05
    gamma_pen: float = 0.15
    gamma_loan: float = 0.0
    gamma_bip: float = 0.0
    gamma_rt: float = 0.0
    gamma_rt_neg: float = 0.0

    # Penalty components included in hard_penalties(h)
    include_agree_in_pen: bool = True
    include_under_in_pen: bool = True
    include_neg_in_pen: bool = True
    include_bare_copy_in_pen: bool = True

    # Optional support-only restriction for PBSMT (keeps PBSMT in q(y) consensus)
    exclude_pbsmt_from_hypotheses: bool = False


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


def _candidate_fwd_n(feats: Mapping[str, float], total_score: float | None) -> float:
    if "fwd_n" in feats:
        return float(feats["fwd_n"])
    if "pbsmt_norm" in feats:
        return float(feats["pbsmt_norm"])
    if total_score is not None:
        return float(total_score)
    return -1.0


def _candidate_lm_n(feats: Mapping[str, float]) -> float:
    if "lm_n" in feats:
        return float(feats["lm_n"])
    if "neural_lm" in feats:
        return float(feats["neural_lm"])
    return -4.5


def compute_hard_penalty(
    feats: Mapping[str, float],
    *,
    include_agree: bool = True,
    include_under: bool = True,
    include_neg: bool = True,
    include_bare_copy: bool = True,
) -> float:
    """Compute non-negative structural/fluency penalty for candidate ``h``.

    Handles both ``model-v5``/``kNN-MT`` feature schemas (where ``bare_copy_pen``
    already sums ``adj_rep_pen + phrase_rep_pen + neg_pen + unaccented_copy_pen
    + single_glyph_pen + adj_same_lem_pen + homograph_pen + unk_pen``) and
    ``PBSMT`` feature schemas (where ``neg_pen`` and ``under_len_pen`` are separate).
    """
    pen = 0.0
    if include_agree:
        pen += max(0.0, float(feats.get("agree_pen", 0.0)))
    if include_under:
        under = feats.get("under_pen", feats.get("under_len_pen", 0.0))
        pen += max(0.0, float(under))

    if "bare_copy_pen" in feats:
        # Decompose bare_copy_pen so neg_pen is never double-counted
        neg_val = max(0.0, float(feats.get("neg_pen", 0.0)))
        non_neg_bare = max(0.0, float(feats["bare_copy_pen"]) - neg_val)
        if include_bare_copy:
            pen += non_neg_bare
        if include_neg:
            pen += neg_val
    else:
        if include_bare_copy:
            for k in (
                "adj_rep_pen",
                "phrase_rep_pen",
                "unaccented_copy_pen",
                "single_glyph_pen",
                "adj_same_lem_pen",
                "homograph_pen",
                "unk_pen",
            ):
                pen += max(0.0, float(feats.get(k, 0.0)))
        if include_neg:
            pen += max(0.0, float(feats.get("neg_pen", 0.0)))
    return pen


@dataclass
class _MergedCandidate:
    """Deduplicated candidate pooling metadata across distinct generators."""

    text: str
    norm_text: str
    primary_generator: str
    generators: list[str]
    per_gen_raw_score: dict[str, float]
    features: dict[str, float]
    total_score: float | None
    token_ids: list[int] | None


def _merge_candidates(candidates: Sequence[ScoredCandidate]) -> list[_MergedCandidate]:
    """Deduplicate by normalized Greek text while preserving multi-generator support."""
    by_norm: dict[str, _MergedCandidate] = {}
    order: list[str] = []

    for cand in candidates:
        norm = normalize_greek_target(cand.text)
        if not norm:
            continue
        gen = canonical_generator_family(cand.source_generator)
        fwd_s = _candidate_fwd_n(cand.features, cand.total_score)
        lm_s = _candidate_lm_n(cand.features)
        # Store per-generator intrinsic quality score for multi_gen posterior
        gen_score = (
            float(cand.features["pbsmt_norm"])
            if gen == "pbsmt"
            and "pbsmt_norm" in cand.features
            and "fwd_n" not in cand.features
            else fwd_s
        )
        if norm not in by_norm:
            order.append(norm)
            feats_copy = {str(k): float(v) for k, v in cand.features.items()}
            if "lm_n" not in feats_copy and "neural_lm" in feats_copy:
                feats_copy["lm_n"] = float(feats_copy["neural_lm"])
            if "rev_n" not in feats_copy and "neural_rev" in feats_copy:
                feats_copy["rev_n"] = float(feats_copy["neural_rev"])
            if "bip_bonus" not in feats_copy and "bipartite_cov" in feats_copy:
                feats_copy["bip_bonus"] = float(feats_copy["bipartite_cov"])
            if "loan_bonus" not in feats_copy and "loan_cov" in feats_copy:
                feats_copy["loan_bonus"] = float(feats_copy["loan_cov"])
            if "under_pen" not in feats_copy and "under_len_pen" in feats_copy:
                feats_copy["under_pen"] = float(feats_copy["under_len_pen"])
            by_norm[norm] = _MergedCandidate(
                text=cand.text,
                norm_text=norm,
                primary_generator=gen,
                generators=[gen],
                per_gen_raw_score={gen: gen_score},
                features=feats_copy,
                total_score=cand.total_score,
                token_ids=list(cand.token_ids) if cand.token_ids is not None else None,
            )
        else:
            rec = by_norm[norm]
            if gen not in rec.generators:
                rec.generators.append(gen)
            prev_g = rec.per_gen_raw_score.get(gen)
            if prev_g is None or gen_score > prev_g:
                rec.per_gen_raw_score[gen] = gen_score
            # Prefer v5/knn_mt rich feature dictionaries when merging with pbsmt
            if "fwd_n" not in rec.features and "fwd_n" in cand.features:
                for k, v in cand.features.items():
                    rec.features[str(k)] = float(v)
                rec.primary_generator = gen
                if cand.total_score is not None:
                    rec.total_score = cand.total_score
                if cand.token_ids is not None:
                    rec.token_ids = list(cand.token_ids)
            else:
                # Backfill any missing features (e.g. rt_* or pbsmt_* features)
                for k, v in cand.features.items():
                    if k not in rec.features:
                        rec.features[str(k)] = float(v)
                if "lm_n" not in rec.features:
                    rec.features["lm_n"] = lm_s
    return [by_norm[norm] for norm in order]


def compute_posterior_weights(
    merged: Sequence[_MergedCandidate],
    config: MbrConfig,
) -> list[float]:
    """Compute normalized posterior distribution ``q(y)`` over ``merged`` pool."""
    n = len(merged)
    if n == 0:
        return []

    if config.posterior_mode == "neural":
        logits = [_candidate_fwd_n(c.features, c.total_score) for c in merged]
        return _softmax(logits, config.tau)

    if config.posterior_mode == "noisy_channel":
        logits = [
            _candidate_fwd_n(c.features, c.total_score)
            + config.beta_lm * _candidate_lm_n(c.features)
            for c in merged
        ]
        return _softmax(logits, config.tau)

    # Multi-generator consensus posterior:
    # q(y) = sum_{g: y in Y_g} w_g_norm * q_g(y)
    by_gen: dict[str, list[int]] = defaultdict(list)
    for idx, cand in enumerate(merged):
        for g in cand.generators:
            by_gen[g].append(idx)

    active_gens = [g for g in by_gen if config.generator_weights.get(g, 0.25) > 0.0]
    if not active_gens:
        return [1.0 / n] * n

    total_gw = sum(config.generator_weights.get(g, 0.25) for g in active_gens)
    q = [0.0] * n

    for g in active_gens:
        idxs = by_gen[g]
        gw = config.generator_weights.get(g, 0.25) / total_gw
        if config.multi_gen_uniform:
            per_w = gw / len(idxs)
            for idx in idxs:
                q[idx] += per_w
        else:
            g_scores: list[float] = []
            for idx in idxs:
                c = merged[idx]
                base = c.per_gen_raw_score.get(
                    g, _candidate_fwd_n(c.features, c.total_score)
                )
                lm_v = _candidate_lm_n(c.features)
                qual_v = 0.0
                if config.alpha_qual > 0.0:
                    loan_v = float(c.features.get("loan_bonus", 0.0))
                    bip_v = float(c.features.get("bip_bonus", 0.0))
                    pen_v = compute_hard_penalty(
                        c.features,
                        include_agree=config.include_agree_in_pen,
                        include_under=config.include_under_in_pen,
                        include_neg=config.include_neg_in_pen,
                        include_bare_copy=config.include_bare_copy_in_pen,
                    )
                    qual_v = config.alpha_qual * (loan_v + bip_v - pen_v)
                g_scores.append(base + config.beta_lm * lm_v + qual_v)
            probs = _softmax(g_scores, config.tau)
            for idx, p in zip(idxs, probs, strict=True):
                q[idx] += gw * p

    q_sum = sum(q)
    if q_sum <= 0.0:
        return [1.0 / n] * n
    return [v / q_sum for v in q]


@dataclass
class MbrCandidateScore:
    """Scored candidate returned by ``QualityAwareMbrSelector``."""

    text: str
    norm_text: str
    source_generator: str
    generators: tuple[str, ...]
    posterior_q: float
    mbr_utility: float
    mbr_lem_lcs: float
    mbr_chrf: float
    mbr_morph_f1: float
    hybrid_score: float
    hard_penalty: float
    eligible: bool = True
    token_ids: list[int] | None = None
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class MbrSelectionResult:
    """Complete MBR selection result for one Coptic chunk."""

    selected: MbrCandidateScore | None
    ranked: list[MbrCandidateScore]
    pool_size: int
    generators_present: tuple[str, ...]


class QualityAwareMbrSelector:
    """Quality-Aware Hybrid Minimum Bayes Risk selector with utility caching."""

    def __init__(
        self,
        *,
        tagger: KoineMorphTagger | None = None,
        inflector: GreekInflector | None = None,
        config: MbrConfig | None = None,
    ) -> None:
        self.tagger = tagger
        self.inflector = inflector
        self.config = config or MbrConfig()
        self._analysis_cache: dict[str, CandidateAnalysis] = {}

    def analyze(self, text: str) -> CandidateAnalysis:
        """Analyze and cache linguistic/n-gram structure of ``text``."""
        norm = normalize_greek_target(text)
        cached = self._analysis_cache.get(norm)
        if cached is not None:
            return cached
        an = analyze_greek_candidate(text, tagger=self.tagger, inflector=self.inflector)
        self._analysis_cache[norm] = an
        return an

    def precompute_chunk(
        self,
        candidates: Sequence[ScoredCandidate],
        *,
        chrf_beta: float = 2.0,
        symmetric_chrf: bool = True,
    ) -> tuple[
        list[_MergedCandidate],
        list[list[float]],
        list[list[float]],
        list[list[float]],
    ]:
        """Deduplicate ``candidates`` and precompute pairwise utility matrices once."""
        merged = _merge_candidates(candidates)
        analyses = [self.analyze(c.norm_text) for c in merged]
        lem_mat, chrf_mat, morph_mat = compute_utility_matrices(
            analyses, chrf_beta=chrf_beta, symmetric_chrf=symmetric_chrf
        )
        return merged, lem_mat, chrf_mat, morph_mat

    def score_precomputed(
        self,
        merged: Sequence[_MergedCandidate],
        lem_mat: Sequence[Sequence[float]],
        chrf_mat: Sequence[Sequence[float]],
        morph_mat: Sequence[Sequence[float]],
        *,
        config: MbrConfig | None = None,
    ) -> MbrSelectionResult:
        """Score a precomputed chunk pool with arbitrary ``MbrConfig`` (fast)."""
        cfg = config or self.config
        n = len(merged)
        if n == 0:
            return MbrSelectionResult(
                selected=None, ranked=[], pool_size=0, generators_present=()
            )

        q = compute_posterior_weights(merged, cfg)
        denom = cfg.w_lem_lcs + cfg.w_chrf + cfg.w_morph_f1
        wl = cfg.w_lem_lcs / denom if denom > 0.0 else 0.0
        wc = cfg.w_chrf / denom if denom > 0.0 else 0.0
        wm = cfg.w_morph_f1 / denom if denom > 0.0 else 0.0

        has_non_pbsmt = any(any(g != "pbsmt" for g in c.generators) for c in merged)
        gens_present = tuple(sorted({g for c in merged for g in c.generators}))

        scored: list[MbrCandidateScore] = []
        for i, cand in enumerate(merged):
            e_lem = 0.0
            e_chrf = 0.0
            e_morph = 0.0
            row_l = lem_mat[i]
            row_c = chrf_mat[i]
            row_m = morph_mat[i]
            for j in range(n):
                qj = q[j]
                if qj > 0.0:
                    e_lem += qj * row_l[j]
                    e_chrf += qj * row_c[j]
                    e_morph += qj * row_m[j]
            mbr_u = wl * e_lem + wc * e_chrf + wm * e_morph

            hard_pen = compute_hard_penalty(
                cand.features,
                include_agree=cfg.include_agree_in_pen,
                include_under=cfg.include_under_in_pen,
                include_neg=cfg.include_neg_in_pen,
                include_bare_copy=cfg.include_bare_copy_in_pen,
            )
            fwd_n = _candidate_fwd_n(cand.features, cand.total_score)
            lm_n = _candidate_lm_n(cand.features)
            loan_b = float(cand.features.get("loan_bonus", 0.0))
            bip_b = float(cand.features.get("bip_bonus", 0.0))
            rt_f1 = float(cand.features.get("rt_coptic_content_f1", 0.0))
            rt_neg = float(cand.features.get("rt_neg_diff", 0.0))

            hybrid = (
                mbr_u
                + cfg.gamma_fwd * fwd_n
                + cfg.gamma_lm * lm_n
                - cfg.gamma_pen * hard_pen
                + cfg.gamma_loan * loan_b
                + cfg.gamma_bip * bip_b
                + cfg.gamma_rt * rt_f1
                - cfg.gamma_rt_neg * rt_neg
            )

            eligible = True
            if (
                cfg.exclude_pbsmt_from_hypotheses
                and has_non_pbsmt
                and all(g == "pbsmt" for g in cand.generators)
            ):
                eligible = False

            export_feats = dict(cand.features)
            export_feats["mbr_utility"] = round(mbr_u, 6)
            export_feats["mbr_lem_lcs"] = round(e_lem, 6)
            export_feats["mbr_chrf"] = round(e_chrf, 6)
            export_feats["mbr_morph_f1"] = round(e_morph, 6)
            export_feats["mbr_posterior_q"] = round(q[i], 6)
            export_feats["mbr_hybrid_score"] = round(hybrid, 6)
            export_feats["mbr_hard_penalty"] = round(hard_pen, 6)
            export_feats["mbr_gen_count"] = float(len(cand.generators))

            scored.append(
                MbrCandidateScore(
                    text=cand.text,
                    norm_text=cand.norm_text,
                    source_generator=cand.primary_generator,
                    generators=tuple(cand.generators),
                    posterior_q=q[i],
                    mbr_utility=mbr_u,
                    mbr_lem_lcs=e_lem,
                    mbr_chrf=e_chrf,
                    mbr_morph_f1=e_morph,
                    hybrid_score=hybrid,
                    hard_penalty=hard_pen,
                    eligible=eligible,
                    token_ids=cand.token_ids,
                    features=export_feats,
                )
            )

        scored.sort(
            key=lambda item: (
                1 if item.eligible else 0,
                item.hybrid_score,
                item.mbr_utility,
                item.posterior_q,
            ),
            reverse=True,
        )
        return MbrSelectionResult(
            selected=scored[0] if scored else None,
            ranked=scored,
            pool_size=n,
            generators_present=gens_present,
        )

    def select(
        self,
        candidates: Sequence[ScoredCandidate],
        *,
        config: MbrConfig | None = None,
    ) -> MbrSelectionResult:
        """Run full Quality-Aware Hybrid MBR selection over ``candidates``."""
        cfg = config or self.config
        merged, lem_mat, chrf_mat, morph_mat = self.precompute_chunk(
            candidates,
            chrf_beta=cfg.chrf_beta,
            symmetric_chrf=cfg.symmetric_chrf,
        )
        return self.score_precomputed(merged, lem_mat, chrf_mat, morph_mat, config=cfg)
