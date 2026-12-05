# SPDX-License-Identifier: Apache-2.0
"""Shared candidate pool and diagnostic trace schema across experimental tracks."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoredCandidate(BaseModel):
    """One candidate Greek translation with generator provenance and score breakdown."""

    text: str
    token_ids: list[int] | None = None
    source_generator: str = "v5_beam"
    stage: str = "pass1"
    rejected_reason: str | None = None
    features: dict[str, float] = Field(default_factory=dict)
    total_score: float | None = None


class ChunkTrace(BaseModel):
    """Complete pre-selection candidate pool for one Coptic chunk."""

    unit_id: str
    chunk_idx: int
    coptic_seqs: list[int] = Field(default_factory=list)
    coptic_text: str = ""
    selected_text: str = ""
    selected_stage: str = "pass1"
    stage_winners: dict[str, str] = Field(default_factory=dict)
    hard_loan_labels: list[str] = Field(default_factory=list)
    candidates: list[ScoredCandidate] = Field(default_factory=list)


class UnitTrace(BaseModel):
    """Unit-level candidate trace combining all chunks for one CopticUnit."""

    unit_id: str
    model_id: str = "model-v5"
    coptic_text: str = ""
    selected_text: str = ""
    chunks: list[ChunkTrace] = Field(default_factory=list)
