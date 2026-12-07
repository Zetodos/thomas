# SPDX-License-Identifier: Apache-2.0
"""Sealed BidirectionalSemanticVerifier-backed back-translation filter.

Lives in ``neural/bt_filter.py`` (rather than ``neural/corpus.py`` or
``neural/trainer.py``) to preserve a clean acyclic import graph:
``semantic_verifier`` imports from ``neural.corpus`` and ``neural.constrained_beam``,
while ``neural.trainer`` accepts a callback via dependency injection.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from zetodos_thomas.morphology.semantic_verifier import (
    BidirectionalSemanticVerifier,
    SemanticVerificationReport,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme

SemanticBTFilterFn = Callable[[Sequence[CopticMorpheme], str], tuple[bool, str, float]]


class BTSemanticFilterConfig(BaseModel):
    """Sealed faithfulness thresholds for semantic back-translation filtering."""

    reject_role_swap: bool = True
    max_neg_error_rate: float = 0.0
    min_src_lex_recall: float = 0.55
    min_tgt_lex_precision: float = 0.55
    min_bidir_lex_f1: float = 0.60
    max_dropped_clause_rate: float = 0.0
    max_content_len_ratio_err: float = 0.30
    max_repetition_error_rate: float = 0.0
    min_composite_semantic_score: float = 0.40


@dataclass
class BTFilterStats:
    """Aggregate acceptance and rejection telemetry for semantic BT filtering."""

    total: int = 0
    accepted: int = 0
    rejected: int = 0
    reason_counts: dict[str, int] = field(default_factory=dict)
    accepted_score_sum: float = 0.0

    def record(self, *, accepted: bool, reason: str, score: float) -> None:
        """Record one BT verification outcome."""
        self.total += 1
        self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1
        if accepted:
            self.accepted += 1
            self.accepted_score_sum += float(score)
        else:
            self.rejected += 1

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.total if self.total > 0 else 0.0

    @property
    def mean_accepted_score(self) -> float:
        return self.accepted_score_sum / self.accepted if self.accepted > 0 else 0.0


def evaluate_semantic_bt_report(
    report: SemanticVerificationReport,
    config: BTSemanticFilterConfig,
) -> tuple[bool, str, float]:
    """Evaluate a ``SemanticVerificationReport`` against BT acceptance gates.

    Returns ``(accepted, reason, composite_semantic_score)``.
    """
    score = float(report.composite_semantic_score)
    eps = 1e-9
    if config.reject_role_swap and report.role_swap_violation > 0.0:
        return False, "semantic_role_swap", score
    if report.neg_error_rate > config.max_neg_error_rate + eps:
        return False, "semantic_neg_drift", score
    if report.repetition_error_rate > config.max_repetition_error_rate + eps:
        return False, "semantic_repetition", score
    if report.dropped_clause_rate > config.max_dropped_clause_rate + eps:
        return False, "semantic_dropped_clause", score
    if report.content_len_ratio_err > config.max_content_len_ratio_err + eps:
        return False, "semantic_len_ratio", score
    if report.src_lex_recall < config.min_src_lex_recall - eps:
        return False, "semantic_low_recall", score
    if report.tgt_lex_precision < config.min_tgt_lex_precision - eps:
        return False, "semantic_low_precision", score
    if report.bidir_lex_f1 < config.min_bidir_lex_f1 - eps:
        return False, "semantic_low_f1", score
    if score < config.min_composite_semantic_score - eps:
        return False, "semantic_low_composite", score
    return True, "ok", score


def make_semantic_bt_filter(
    verifier: BidirectionalSemanticVerifier,
    config: BTSemanticFilterConfig | None = None,
    *,
    stats: BTFilterStats | None = None,
) -> SemanticBTFilterFn:
    """Create a sealed BT filter backed by ``BidirectionalSemanticVerifier``."""
    cfg = config or BTSemanticFilterConfig()

    def _filter(
        morphemes: Sequence[CopticMorpheme],
        greek_text: str,
    ) -> tuple[bool, str, float]:
        report = verifier.verify(morphemes, greek_text)
        accepted, reason, score = evaluate_semantic_bt_report(report, cfg)
        if stats is not None:
            stats.record(accepted=accepted, reason=reason, score=score)
        return accepted, reason, score

    return _filter
