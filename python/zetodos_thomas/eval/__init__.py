# SPDX-License-Identifier: Apache-2.0
"""Evaluation benchmarks for NT holdouts and lacuna-aware P.Oxy. fragments."""

from zetodos_thomas.eval.benchmark import (
    FRAGMENT_CLAUSE_MAP_REL,
    CopticAnalyzerProtocol,
    DecoderProtocol,
    EvalReport,
    FragStratumMetrics,
    NtHoldoutMetrics,
    SpanEvalSummary,
    compute_bleu_4,
    compute_chrf_pp,
    evaluate_decoder,
    evaluate_nt_holdouts,
    koine_itacism_fold,
    score_fragment_span_lacuna_aware,
    strip_greek_diacritics,
)

__all__ = [
    "FRAGMENT_CLAUSE_MAP_REL",
    "CopticAnalyzerProtocol",
    "DecoderProtocol",
    "EvalReport",
    "FragStratumMetrics",
    "NtHoldoutMetrics",
    "SpanEvalSummary",
    "compute_bleu_4",
    "compute_chrf_pp",
    "evaluate_decoder",
    "evaluate_nt_holdouts",
    "koine_itacism_fold",
    "score_fragment_span_lacuna_aware",
    "strip_greek_diacritics",
]
