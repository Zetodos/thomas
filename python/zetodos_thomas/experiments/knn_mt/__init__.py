# SPDX-License-Identifier: Apache-2.0
"""Adaptive Domain-Weighted kNN-MT prototype over frozen model-v5."""

from __future__ import annotations

from zetodos_thomas.experiments.knn_mt.datastore import (
    DOMAIN_NT,
    DOMAIN_OT,
    DatastoreMetadata,
    DatastoreSourceExample,
    KnnDatastore,
    KnnSearchResult,
    build_v5_datastore,
    extract_datastore_from_examples,
    hash_unit_ids,
    load_blind_corpus_exclusions,
    resolve_safe_torch_device,
    validate_datastore_example,
)
from zetodos_thomas.experiments.knn_mt.decoder import (
    KnnDecodeConfig,
    KnnKoineDecoder,
    KnnStepStats,
    compute_adaptive_lambda,
    interpolate_knn_log_probs,
    knn_constrained_ensemble_beam_search,
    knn_ensemble_beam_search,
    load_chunk_traces_jsonl,
    write_chunk_traces_jsonl,
)

__all__ = [
    "DOMAIN_NT",
    "DOMAIN_OT",
    "DatastoreMetadata",
    "DatastoreSourceExample",
    "KnnDatastore",
    "KnnDecodeConfig",
    "KnnKoineDecoder",
    "KnnSearchResult",
    "KnnStepStats",
    "build_v5_datastore",
    "compute_adaptive_lambda",
    "extract_datastore_from_examples",
    "hash_unit_ids",
    "interpolate_knn_log_probs",
    "knn_constrained_ensemble_beam_search",
    "knn_ensemble_beam_search",
    "load_blind_corpus_exclusions",
    "load_chunk_traces_jsonl",
    "resolve_safe_torch_device",
    "validate_datastore_example",
    "write_chunk_traces_jsonl",
]
