# SPDX-License-Identifier: Apache-2.0
"""Audited external offline classical models provenance registry & fluency scorers."""

from __future__ import annotations

from zetodos_thomas.experiments.external_models.audit import (
    PROVENANCE_REGISTRY,
    AuditSummaryRow,
    AuditVerdict,
    ExposureStatus,
    LeakageProfile,
    ModelAuditRecord,
    ModelTask,
    ProvenancePolicyError,
    assert_model_permitted,
    export_provenance_audit,
    inspect_local_hf_environment,
    render_provenance_markdown,
    resolve_model_record,
)
from zetodos_thomas.experiments.external_models.greek_fluency import (
    ChunkFluencySummary,
    FluencyScore,
    GreekFluencyScorer,
    HFSeq2SeqPseudoPPLScorer,
    LocalKoineLMScorer,
    benchmark_chunk_traces_jsonl,
    load_chunk_traces_jsonl,
    score_chunk_traces,
    write_chunk_traces_jsonl,
)

__all__ = [
    "PROVENANCE_REGISTRY",
    "AuditSummaryRow",
    "AuditVerdict",
    "ChunkFluencySummary",
    "ExposureStatus",
    "FluencyScore",
    "GreekFluencyScorer",
    "HFSeq2SeqPseudoPPLScorer",
    "LeakageProfile",
    "LocalKoineLMScorer",
    "ModelAuditRecord",
    "ModelTask",
    "ProvenancePolicyError",
    "assert_model_permitted",
    "benchmark_chunk_traces_jsonl",
    "export_provenance_audit",
    "inspect_local_hf_environment",
    "load_chunk_traces_jsonl",
    "render_provenance_markdown",
    "resolve_model_record",
    "score_chunk_traces",
    "write_chunk_traces_jsonl",
]
