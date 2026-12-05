# SPDX-License-Identifier: Apache-2.0
"""Wave 2E: Offline multi-granularity retrieval TM and contextual word-sense scorer."""

from __future__ import annotations

from zetodos_thomas.experiments.retrieval_tm.index import (
    BilingualRetrievalIndex,
    DepPosTarget,
    DepTripleTarget,
    MorphPatternTarget,
    PhraseTarget,
    RetrievalIndexMetadata,
    SenseEntry,
    coptic_retrieval_tokens,
    extract_coptic_ud_arcs,
    norm_greek_lemma,
)
from zetodos_thomas.experiments.retrieval_tm.sense_scorer import (
    PolysemySenseProposal,
    RetrievalSenseScore,
    RetrievalSenseScorer,
)

__all__ = [
    "BilingualRetrievalIndex",
    "DepPosTarget",
    "DepTripleTarget",
    "MorphPatternTarget",
    "PhraseTarget",
    "PolysemySenseProposal",
    "RetrievalIndexMetadata",
    "RetrievalSenseScore",
    "RetrievalSenseScorer",
    "SenseEntry",
    "coptic_retrieval_tokens",
    "extract_coptic_ud_arcs",
    "norm_greek_lemma",
]
