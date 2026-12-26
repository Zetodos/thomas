# SPDX-License-Identifier: Apache-2.0
"""Tests for the Phase 1 Thomas 7/17/30/77 evidence pilot (JAK-34)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from zetodos_thomas.ingest.evidence_pilot import (
    EvidencePilotValidationError,
    load_evidence_pilot,
    validate_evidence_pilot_or_raise,
)
from zetodos_thomas.ingest.manifests import validate_manifests_dir
from zetodos_thomas.schemas.evidence import PILOT_LOGIA, PilotEvidenceSet
from zetodos_thomas.schemas.fragment import EvidenceType

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
THOMAS_PATH = REPO_ROOT / "data" / "sources" / "thomas" / "dilley-thomas-v6.2.0.json"
FRAGMENTS_PATH = (
    REPO_ROOT / "data" / "sources" / "fragments" / "greek-thomas-fragments.json"
)
EVIDENCE_PATH = REPO_ROOT / "data" / "evidence" / "pilot" / "thomas-7-17-30-77.json"
EVIDENCE_JSONL = REPO_ROOT / "data" / "evidence" / "pilot" / "thomas-7-17-30-77.jsonl"


def test_pilot_package_schema_and_cross_refs() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    assert package.id == "thomas-pilot-evidence-7-17-30-77-v1"
    assert package.greek_nt_spine_source_id == "morphgnt-sblgnt"
    assert tuple(s.logion for s in package.sayings) == PILOT_LOGIA
    manifests = validate_manifests_dir(MANIFESTS_DIR)
    validate_evidence_pilot_or_raise(
        package,
        manifests=manifests,
        thomas_corpus_path=THOMAS_PATH,
        fragments_corpus_path=FRAGMENTS_PATH,
    )


def test_thomas_17_n_parallel_policy() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    saying = next(s for s in package.sayings if s.logion == 17)
    n = next(e for e in saying.evidence if e.evidence_type is EvidenceType.N)
    assert n.status.value == "attested"
    assert "1 Cor" in n.citation or "1 Corinthians" in n.citation
    blob = f"{n.restrictions} {n.notes}".lower()
    assert "not proof" in blob or "not a thomas quotation" in blob
    assert n.agreement is not None
    assert n.agreement.value == "verbal"


def test_thomas_30_77_divergent_witness_not_merged() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    div = [
        w for w in package.witness_alignments if w.kind.value == "divergent-sequence"
    ]
    assert div
    assert {"thomas.30", "thomas.77"} <= set(div[0].coptic_unit_ids)
    assert div[0].greek_transcription_id == "poxy-1-dclp"
    notes_l = div[0].notes.lower()
    assert "silent merge" in notes_l or "silently merge" in notes_l


def test_attested_and_missing_lists_present() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    for saying in package.sayings:
        assert saying.attested
        assert saying.missing
        types = {e.evidence_type for e in saying.evidence}
        assert types >= {
            EvidenceType.G,
            EvidenceType.L,
            EvidenceType.N,
            EvidenceType.P,
        }


def test_jsonl_matches_json_sayings() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    lines = [
        json.loads(line)
        for line in EVIDENCE_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == len(package.sayings)
    expected = [json.loads(s.model_dump_json()) for s in package.sayings]
    assert lines == expected


def test_g_transcription_links_are_partial_coverage() -> None:
    package = load_evidence_pilot(EVIDENCE_PATH)
    linked = [
        e
        for s in package.sayings
        for e in s.evidence
        if e.evidence_type is EvidenceType.G and e.transcription_id is not None
    ]
    assert linked
    for record in linked:
        assert record.status.value == "partial-coverage"
        blob = f"{record.restrictions} {record.notes}".lower()
        assert "partial coverage" in blob or "partial-coverage" in blob
        assert "word-level" in blob or "word level" in blob


def test_rejects_wrong_greek_nt_spine() -> None:
    data = load_evidence_pilot(EVIDENCE_PATH).model_dump(mode="json")
    data["greek_nt_spine_source_id"] = "westcott-hort"
    with pytest.raises(ValidationError, match="greek_nt_spine_source_id"):
        PilotEvidenceSet.model_validate(data)


def _coverage_alignment(data: dict[str, Any]) -> dict[str, Any]:
    return next(w for w in data["witness_alignments"] if w["kind"] == "coverage")


def _unknown_evidence_transcription(data: dict[str, Any]) -> None:
    data["sayings"][0]["evidence"][0]["transcription_id"] = "missing-tx"


def _unknown_witness_transcription(data: dict[str, Any]) -> None:
    _coverage_alignment(data)["greek_transcription_id"] = "missing-tx"


def _mismatched_witness_source(data: dict[str, Any]) -> None:
    # Keep a real transcription id but point greek_source_id at a different DCLP.
    coverage = _coverage_alignment(data)
    assert coverage["greek_transcription_id"] == "poxy-654-dclp"
    coverage["greek_source_id"] = "dclp-poxy-1"


def _missing_coptic_unit(data: dict[str, Any]) -> None:
    _coverage_alignment(data)["coptic_unit_ids"] = ["thomas.999"]


def _attested_whole_transcription(data: dict[str, Any]) -> None:
    record = next(
        e
        for s in data["sayings"]
        for e in s["evidence"]
        if e["evidence_type"] == "G" and e.get("transcription_id") is not None
    )
    record["status"] = "attested"


@pytest.mark.parametrize(
    ("corrupt", "match"),
    [
        (_unknown_evidence_transcription, "missing-tx"),
        (_unknown_witness_transcription, "greek_transcription_id"),
        (_mismatched_witness_source, "greek_source_id"),
        (_missing_coptic_unit, "coptic_unit_id"),
        (_attested_whole_transcription, "partial-coverage"),
    ],
)
def test_cross_ref_validation_rejects(
    corrupt: Callable[[dict[str, Any]], None], match: str
) -> None:
    data = load_evidence_pilot(EVIDENCE_PATH).model_dump(mode="json")
    corrupt(data)
    with pytest.raises(EvidencePilotValidationError, match=match):
        validate_evidence_pilot_or_raise(
            PilotEvidenceSet.model_validate(data),
            manifests=validate_manifests_dir(MANIFESTS_DIR),
            thomas_corpus_path=THOMAS_PATH,
            fragments_corpus_path=FRAGMENTS_PATH,
        )
