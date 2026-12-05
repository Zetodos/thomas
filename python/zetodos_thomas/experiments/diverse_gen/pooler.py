# SPDX-License-Identifier: Apache-2.0
"""Re-export sealed DiverseCandidatePooler from zetodos_thomas.neural.diverse_pooler."""

from __future__ import annotations

from zetodos_thomas.neural.diverse_pooler import (
    ALL_POOL_GENERATORS,
    AmbiguousMorphemeSpec,
    ChunkPoolResult,
    DiverseCandidatePooler,
    DiversePoolConfig,
    EncodedCache,
    RawHypothesis,
    _build_banned_token_ids,
    _combine_ensemble_log_probs,
    _precompute_encoder_cache,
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
    "EncodedCache",
    "RawHypothesis",
    "_build_banned_token_ids",
    "_combine_ensemble_log_probs",
    "_precompute_encoder_cache",
    "build_counterfactual_gloss_source",
    "detect_ambiguous_morphemes",
    "epsilon_sample_ensemble",
    "kv_constrained_beam_search",
    "kv_unconstrained_beam_search",
    "load_chunk_traces_jsonl",
    "resolve_safe_torch_device",
    "write_chunk_traces_jsonl",
]
