# SPDX-License-Identifier: Apache-2.0
"""Factored Phrase-Based SMT (PBSMT) prototype for Coptic -> Koine Greek."""

from __future__ import annotations

from zetodos_thomas.experiments.pbsmt.decoder import (
    CpuNeuralRescorer,
    FactoredPbsmtDecoder,
    PbsmtHypothesis,
    PbsmtTokenInfo,
    PbsmtWeights,
    RescoreWeights,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.experiments.pbsmt.phrase_extractor import (
    CopticFactoredToken,
    ExtractedPhraseOccurrence,
    FactoredPhraseEntry,
    FactoredPhraseTable,
    MorphTemplateEntry,
    PhraseEntry,
    coptic_source_tokens,
    extract_consistent_phrases,
)

__all__ = [
    "CopticFactoredToken",
    "CpuNeuralRescorer",
    "ExtractedPhraseOccurrence",
    "FactoredPbsmtDecoder",
    "FactoredPhraseEntry",
    "FactoredPhraseTable",
    "MorphTemplateEntry",
    "PbsmtHypothesis",
    "PbsmtTokenInfo",
    "PbsmtWeights",
    "PhraseEntry",
    "RescoreWeights",
    "coptic_source_tokens",
    "extract_consistent_phrases",
    "write_chunk_traces_jsonl",
]
