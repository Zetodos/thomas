# SPDX-License-Identifier: Apache-2.0
"""Re-export sealed runtime RetrievalSenseScorer for Wave 2E/3 experiments."""

from __future__ import annotations

from zetodos_thomas.lexicon.bilingual_tm import (
    PolysemySenseProposal,
    RankedSense,
    RetrievalSenseScore,
    RetrievalSenseScorer,
    SenseDiagnostic,
)

__all__ = [
    "PolysemySenseProposal",
    "RankedSense",
    "RetrievalSenseScore",
    "RetrievalSenseScorer",
    "SenseDiagnostic",
]
