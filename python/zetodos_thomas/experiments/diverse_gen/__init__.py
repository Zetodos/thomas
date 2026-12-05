# SPDX-License-Identifier: Apache-2.0
"""Wave 2A: Diverse zero-retrain candidate generation and cross-generation pooling."""

from __future__ import annotations

from zetodos_thomas.experiments.diverse_gen.pooler import (
    ALL_POOL_GENERATORS,
    AmbiguousMorphemeSpec,
    ChunkPoolResult,
    DiverseCandidatePooler,
    DiversePoolConfig,
    RawHypothesis,
    build_counterfactual_gloss_source,
    detect_ambiguous_morphemes,
    epsilon_sample_ensemble,
    kv_constrained_beam_search,
    kv_unconstrained_beam_search,
    load_chunk_traces_jsonl,
    resolve_safe_torch_device,
    write_chunk_traces_jsonl,
)

__all__ = [
    "ALL_POOL_GENERATORS",
    "AmbiguousMorphemeSpec",
    "ChunkPoolResult",
    "DiverseCandidatePooler",
    "DiversePoolConfig",
    "RawHypothesis",
    "build_counterfactual_gloss_source",
    "detect_ambiguous_morphemes",
    "epsilon_sample_ensemble",
    "kv_constrained_beam_search",
    "kv_unconstrained_beam_search",
    "load_chunk_traces_jsonl",
    "resolve_safe_torch_device",
    "write_chunk_traces_jsonl",
]
