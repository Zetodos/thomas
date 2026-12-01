# SPDX-License-Identifier: Apache-2.0
"""Cross-reference contract: the partial catalog, and the gates around it."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from zetodos_thomas.ingest.holdouts import (
    HoldoutValidationError,
    assert_clean_training_unit,
)
from zetodos_thomas.ingest.paths import (
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.schemas.attestation import (
    CatalogState,
    ClauseScope,
    CrossReference,
    GreekEvidenceRole,
    Reception,
    SayingFile,
    VerificationStatus,
    audit_catalog,
    export_tables,
    join_evidence,
    known_span_ids,
    reader_record,
    witness_rows,
)

REPO = Path(__file__).resolve().parents[1]
PRODUCTION = REPO / "docs" / "attestations"
CATALOG = REPO / "tests" / "fixtures" / "attestations"
HOOK = REPO / "scripts" / "check_attestation_sayings.py"


def _copy_catalog(tmp_path: Path, name: str = "attestations") -> Path:
    dest = tmp_path / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(CATALOG, dest)
    return dest


def _run_hook(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK), str(root)],
        check=False,
        capture_output=True,
        text=True,
    )


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _present_saying_numbers(root: Path) -> list[int]:
    """Saying numbers named by ``thomas-NNN.json`` in this catalog."""
    numbers: list[int] = []
    for path in sorted((root / "sayings").glob("thomas-*.json")):
        numbers.append(int(path.name.removeprefix("thomas-").removesuffix(".json")))
    return numbers


def test_repo_catalog_audits_and_hook_passes() -> None:
    catalog = audit_catalog(CATALOG)
    assert catalog.manifest.state.value == "partial"
    assert 99 not in catalog.sayings
    assert sorted(catalog.sayings) == [4, 17, 36, 37, 82, 91, 113]
    production = audit_catalog(PRODUCTION)
    assert production.manifest.state.value in {"partial", "complete"}
    expected = _present_saying_numbers(PRODUCTION)
    assert sorted(production.sayings) == expected
    if 98 in production.sayings:
        assert production.sayings[98].cross_references == []
    for number, saying in production.sayings.items():
        if number < 91 or number > 114:
            continue
        assert saying.investigation.status.value == "complete"
        for row in saying.cross_references:
            for link in row.links:
                assert link.resolution.value == "unit"
                assert link.editorial_validation.value == "unvalidated"
                assert link.coptic_span_ids == []
                assert link.witness_span_ids == []
                assert link.excerpt == ""
    if 91 in production.sayings:
        weather = next(
            (
                row
                for row in production.sayings[91].cross_references
                if row.xref_id == "xref.thomas-91-matthew-16-2"
            ),
            None,
        )
        if weather is not None:
            assert weather.greek_evidence_role.value == "N"
            assert [
                (item.edition_id, item.status.value) for item in weather.variants
            ] == [
                ("morphgnt-sblgnt", "bracketed"),
                ("vaticanus-b", "absent"),
            ]
    if 93 in production.sayings:
        didache = next(
            (
                row
                for row in production.sayings[93].cross_references
                if row.xref_id == "xref.thomas-93-didache-9-5"
            ),
            None,
        )
        if didache is not None:
            assert didache.relationship.value == "shared_saying"
            assert didache.overlap.value == "partial"
    if 113 in production.sayings:
        macarius = next(
            (
                row
                for row in production.sayings[113].cross_references
                if row.xref_id == "xref.thomas-113-macarius-35"
            ),
            None,
        )
        if macarius is not None:
            assert macarius.verification is VerificationStatus.SECONDARY_ONLY
            assert macarius.greek_evidence_role.value == "none"
            assert macarius.links[0].alignment.value == "mismatch"
    tables = export_tables(production)
    assert len(tables["sayings"]) == len(expected)
    result = _run_hook(PRODUCTION)
    assert result.returncode == 0, result.stderr


def test_relationship_fields_stay_independent() -> None:
    saying = audit_catalog(CATALOG).sayings[4]
    row = saying.cross_references[0]
    assert row.relationship.value == "quotation"
    assert row.overlap.value == "partial"
    assert row.verbal_agreement.value == "unknown"
    assert row.confidence.value == "disputed"
    assert row.attribution.value == "explicit_thomas"
    assert row.reception is Reception.NONE
    assert row.dependence_basis == ""
    with pytest.raises(ValidationError, match="cited basis"):
        CrossReference.model_validate_json(
            json.dumps(
                row.model_dump(mode="json")
                | {"reception": "dependence", "dependence_basis": ""}
            )
        )


def test_lost_work_and_carrier_are_one_witness() -> None:
    catalog = audit_catalog(CATALOG)
    rows = [row for row in witness_rows(catalog) if row["saying"] == 37]
    assert len(rows) == 1
    assert rows[0]["work_id"] == "gospel-of-the-egyptians"
    assert rows[0]["carrier_work_id"] == "clement-stromateis"
    by_work = catalog.references_to_work("gospel-of-the-egyptians")
    by_carrier = catalog.references_to_work("clement-stromateis")
    assert [row.xref_id for row in by_work] == [row.xref_id for row in by_carrier]
    assert len(by_work) == 1


def test_greek_role_follows_language_edition_and_category() -> None:
    catalog = audit_catalog(CATALOG)
    origen = catalog.sayings[82].cross_references[0]
    assert origen.greek_evidence_role is GreekEvidenceRole.NONE
    assert catalog.editions[origen.edition_id or ""].language.value == "latin"
    corinthians = catalog.sayings[17].cross_references[0]
    assert corinthians.overlap.value == "partial"
    assert corinthians.verbal_agreement.value == "close"
    assert corinthians.agreement_basis.value == "lexical"
    assert corinthians.reception is Reception.NONE
    assert corinthians.greek_evidence_role is GreekEvidenceRole.N
    edition = catalog.editions[corinthians.edition_id or ""]
    assert edition.language.value == "greek"
    assert edition.text_form.value == "surviving"
    restored = catalog.sayings[36].cross_references[2]
    assert restored.discovery_source.startswith("The Oxyrhynchus Papyri 87")
    assert {link.preservation.value for link in restored.links} == {
        "restoration",
        "surviving_letters",
    }
    assert catalog.editions[restored.edition_id or ""].text_form.value == "mixed"
    assert restored.greek_evidence_role is GreekEvidenceRole.NONE


def test_clause_scopes_and_edition_variant() -> None:
    saying = audit_catalog(CATALOG).sayings[36]
    scopes = {row.xref_id: row.links[0].clause_scope for row in saying.cross_references}
    assert scopes["xref.thomas-36-matt-6-25"] is ClauseScope.COPTIC_PRESENT
    assert scopes["xref.thomas-36-matt-6-26"] is ClauseScope.GREEK_THOMAS_ONLY
    assert len(audit_catalog(CATALOG).sayings[17].cross_references[0].links) == 2
    variants = audit_catalog(CATALOG).sayings[91].cross_references[0].variants
    assert {item.status.value for item in variants} == {"bracketed", "absent"}
    assert any(item.edition_id == "vaticanus-b" for item in variants)


def test_verification_statuses_are_explicit() -> None:
    catalog = audit_catalog(CATALOG)
    checked = catalog.sayings[17].cross_references[0]
    assert checked.verification is VerificationStatus.PRIMARY_VERIFIED
    assert checked.edition_id == "morphgnt-sblgnt"
    assert "aaed91e57c8e" in checked.provenance
    secondary = catalog.sayings[113].cross_references[0]
    assert secondary.verification is VerificationStatus.SECONDARY_ONLY
    edition = catalog.editions[secondary.edition_id or ""]
    assert edition.bibliographic_locator
    assert secondary.greek_evidence_role is GreekEvidenceRole.NONE


def test_duplicate_xref_id_across_files_is_rejected(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    path = root / "sayings" / "thomas-017.json"
    payload = _load(path)
    payload["cross_references"][0]["xref_id"] = "xref.thomas-4-hippolytus-5-7-20"
    _dump(path, payload)
    with pytest.raises(ValueError, match="duplicate xref_id"):
        audit_catalog(root)


def test_ids_survive_reorder_and_dedup_ignores_display(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    path = root / "sayings" / "thomas-036.json"
    payload = _load(path)
    refs = payload["cross_references"]
    assert isinstance(refs, list)
    original_ids = [row["xref_id"] for row in refs]
    payload["cross_references"] = list(reversed(refs))
    _dump(path, payload)
    catalog = audit_catalog(root)
    assert [row.xref_id for row in catalog.sayings[36].cross_references] == list(
        reversed(original_ids)
    )
    duplicate = json.loads(json.dumps(refs[0]))
    duplicate["xref_id"] = "xref.thomas-36-matt-6-25-again"
    duplicate["display_rank"] = 9
    duplicate["display_citation"] = "A different display string"
    duplicate["links"][0]["link_id"] = "link.matt-6-25-again"
    payload["cross_references"] = [refs[0], duplicate]
    _dump(path, payload)
    with pytest.raises(ValueError, match="display text is not the identity"):
        audit_catalog(root)


def test_partial_catalog_does_not_weaken_the_complete_gate(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    manifest_path = root / "catalog.json"
    manifest = _load(manifest_path)
    manifest["state"] = "complete"
    _dump(manifest_path, manifest)
    with pytest.raises(ValueError, match=r"thomas\.0 through thomas\.114"):
        audit_catalog(root)

    fresh = tmp_path / "complete"
    (fresh / "works").mkdir(parents=True)
    (fresh / "editions").mkdir()
    template = {
        "schema_version": "2",
        "unit_id": "thomas.0",
        "saying": 0,
        "kind": "prologue",
        "title": "",
        "summary": "Schema shape for a finished search that accepted nothing.",
        "dewey_miller_section": None,
        "internal_doublets": [],
        "investigation": {
            "status": "complete",
            "corpora": ["declared-corpus"],
            "discovery_source": "schema shape test",
            "notes": "No accepted reference in the declared corpus.",
        },
        "research_notes": [],
        "cross_references": [],
    }
    for number in range(115):
        item = json.loads(json.dumps(template))
        item["saying"] = number
        item["unit_id"] = f"thomas.{number}"
        item["kind"] = "prologue" if number == 0 else "logion"
        _dump(fresh / "sayings" / f"thomas-{number:03d}.json", item)
    _dump(
        fresh / "catalog.json",
        {"schema_version": "2", "state": "complete", "notes": "complete gate fixture"},
    )
    assert audit_catalog(fresh).manifest.state is CatalogState.COMPLETE
    unfinished = _load(fresh / "sayings" / "thomas-050.json")
    unfinished["investigation"]["status"] = "in_progress"
    _dump(fresh / "sayings" / "thomas-050.json", unfinished)
    with pytest.raises(ValueError, match="completed investigation"):
        audit_catalog(fresh)
    unfinished["investigation"]["status"] = "complete"
    _dump(fresh / "sayings" / "thomas-050.json", unfinished)
    manifest = _load(fresh / "catalog.json")
    manifest["sayings_present"] = [0]
    _dump(fresh / "catalog.json", manifest)
    with pytest.raises(ValueError, match="sayings_present"):
        audit_catalog(fresh)


def test_malformed_files_fail(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    saying_path = root / "sayings" / "thomas-004.json"
    payload = _load(saying_path)
    payload["saying"] = "4"
    _dump(saying_path, payload)
    with pytest.raises(ValueError, match="saying"):
        audit_catalog(root)

    broken = root / "sayings" / "thomas-004.json"
    broken.write_text(
        '{"schema_version": "2", "schema_version": "2"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit_catalog(root)

    wide = root / "sayings" / "thomas-\uff10\uff10\uff14.json"
    wide.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ASCII digits"):
        audit_catalog(root)


def test_non_greek_and_restoration_cannot_take_n_or_p(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    path = root / "sayings" / "thomas-082.json"
    payload = _load(path)
    row = payload["cross_references"][0]
    row["verification"] = "primary_verified"
    row["provenance"] = "Sources Chretiennes 238"
    row["greek_evidence_role"] = "N"
    _dump(path, payload)
    with pytest.raises(ValueError, match="requires Greek"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "restoration")
    path = root / "sayings" / "thomas-036.json"
    payload = _load(path)
    row = payload["cross_references"][2]
    row["verification"] = "primary_verified"
    row["provenance"] = "Oxyrhynchus Papyri 87"
    row["greek_evidence_role"] = "P"
    for link in row["links"]:
        link["preservation"] = "restoration"
    _dump(path, payload)
    with pytest.raises(ValueError, match="surviving_letters"):
        audit_catalog(root)


def test_approved_evidence_needs_real_spans_on_both_sides(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    evidence = {
        "schema_version": "2",
        "evidence_id": "thomas-17-1cor-2-9",
        "xref_id": "xref.thomas-17-1cor-2-9",
        "link_ids": ["link.1cor-2-9-triad"],
        "role": "N",
        "wording_support": "coptic_present",
        "rationale": "Bibliographic unit only.",
    }
    _dump(root / "evidence" / "thomas-17-1cor-2-9.json", evidence)
    with pytest.raises(ValueError, match="not span-resolved"):
        audit_catalog(root)

    saying_path = root / "sayings" / "thomas-017.json"
    payload = _load(saying_path)
    link = payload["cross_references"][0]["links"][0]
    link["resolution"] = "span"
    link["editorial_validation"] = "validated"
    link["coptic_span_ids"] = ["v1:dilley-thomas/thomas.17/s/made-up"]
    link["witness_span_ids"] = ["v1:morphgnt-sblgnt/1corinthians.2.9/s/triad"]
    _dump(saying_path, payload)
    with pytest.raises(ValueError, match="not minted"):
        audit_catalog(root)

    link["alignment"] = "addition"
    link["coptic_span_ids"] = ["v1:dilley-thomas/thomas.7/s/makarios"]
    link["witness_span_ids"] = ["v1:ntvmr-vaticanus-b/john.1.1/s/whole"]
    _dump(saying_path, payload)
    with pytest.raises(ValueError, match="not positive wording support"):
        audit_catalog(root)


def test_real_fixture_spans_can_be_approved(tmp_path: Path) -> None:
    """Uses spans minted in tests/fixtures/alignment. Not a historical claim."""
    root = tmp_path / "spans"
    (root / "works").mkdir(parents=True)
    (root / "editions").mkdir()
    (root / "memberships").mkdir()
    (root / "sayings").mkdir()
    (root / "evidence").mkdir()
    _dump(
        root / "catalog.json",
        {"schema_version": "2", "state": "partial", "notes": "span mechanism only"},
    )
    _dump(
        root / "works" / "john.json",
        {
            "schema_version": "2",
            "work_id": "john",
            "title": "Gospel of John",
            "author": None,
            "category": "new_testament",
            "date_earliest": 90,
            "date_latest": 110,
            "date_label": "first century",
            "notes": "",
        },
    )
    _dump(
        root / "editions" / "vaticanus-fixture.json",
        {
            "schema_version": "2",
            "edition_id": "vaticanus-fixture",
            "title": "Alignment fixture for Vaticanus B",
            "work_ids": [],
            "source_id": "ntvmr-vaticanus-b",
            "version": "v1",
            "language": "greek",
            "text_form": "surviving",
            "license": "custom:not-redistributed",
            "bibliographic_locator": "",
            "url": "",
            "notes": "tests/fixtures/alignment/horner-vaticanus-gold-sample-v1.json",
        },
    )
    _dump(
        root / "memberships" / "vaticanus-fixture--john.json",
        {
            "schema_version": "2",
            "edition_id": "vaticanus-fixture",
            "work_id": "john",
        },
    )
    _dump(
        root / "sayings" / "thomas-007.json",
        {
            "schema_version": "2",
            "unit_id": "thomas.7",
            "saying": 7,
            "kind": "logion",
            "title": "Span mechanism",
            "summary": "Not a claim that John 1:1 parallels this saying.",
            "dewey_miller_section": None,
            "internal_doublets": [],
            "investigation": {
                "status": "in_progress",
                "corpora": ["alignment-fixture"],
                "discovery_source": "tests/fixtures/alignment",
                "notes": "Checks minted span ids only.",
            },
            "research_notes": [],
            "cross_references": [
                {
                    "xref_id": "xref.thomas-7-span-mechanism",
                    "display_rank": 0,
                    "work_id": "john",
                    "carrier_work_id": None,
                    "edition_id": "vaticanus-fixture",
                    "locators": [
                        {
                            "normalized_key": "1.1",
                            "display": "John 1:1",
                            "divisions": [
                                {"name": "chapter", "value": "1"},
                                {"name": "verse", "value": "1"},
                            ],
                            "source_id": "ntvmr-vaticanus-b",
                            "unit_id": "john.1.1",
                            "span_ids": [],
                        }
                    ],
                    "display_citation": "John 1:1",
                    "verification": "primary_verified",
                    "provenance": "tests/fixtures/alignment/"
                    "horner-vaticanus-gold-sample-v1.json",
                    "relationship": "shared_saying",
                    "overlap": "partial",
                    "verbal_agreement": "unknown",
                    "agreement_basis": "unknown",
                    "confidence": "disputed",
                    "confidence_reason": (
                        "Mechanism fixture. Not a historical parallel."
                    ),
                    "attribution": "unattributed",
                    "reception": "none",
                    "dependence_basis": "",
                    "reader_tier": "secondary",
                    "reader_display": False,
                    "greek_evidence_role": "N",
                    "links": [
                        {
                            "link_id": "link.thomas-7-real-spans",
                            "resolution": "span",
                            "clause_scope": "coptic_present",
                            "alignment": "match",
                            "preservation": "surviving_letters",
                            "verbal_agreement": "unknown",
                            "agreement_basis": "unknown",
                            "wording_difference": (
                                "Both span ids are already minted "
                                "in alignment fixtures."
                            ),
                            "coptic_span_ids": ["v1:dilley-thomas/thomas.7/s/makarios"],
                            "witness_span_ids": [
                                "v1:ntvmr-vaticanus-b/john.1.1/s/whole"
                            ],
                            "coptic_unit_id": "thomas.7",
                            "witness_unit_id": "john.1.1",
                            "editorial_validation": "validated",
                            "excerpt": "",
                            "excerpt_license": "",
                        }
                    ],
                    "discovery_source": "tests/fixtures/alignment",
                    "discovery_locator": "thomas-7-unit-stub.json",
                    "passage_distinction": "",
                    "variants": [],
                    "notes": "Not a historical claim.",
                }
            ],
        },
    )
    _dump(
        root / "evidence" / "thomas-7-span-mechanism.json",
        {
            "schema_version": "2",
            "evidence_id": "thomas-7-span-mechanism",
            "xref_id": "xref.thomas-7-span-mechanism",
            "link_ids": ["link.thomas-7-real-spans"],
            "role": "N",
            "wording_support": "coptic_present",
            "rationale": "Both span ids exist in alignment fixtures.",
        },
    )
    with pytest.raises(ValueError, match="not a pinned manifest"):
        audit_catalog(root)
    catalog = audit_catalog(root, span_index=known_span_ids(REPO))
    joined = join_evidence(catalog)
    assert joined[0]["coptic_span_ids"] == "v1:dilley-thomas/thomas.7/s/makarios"
    assert "v1:ntvmr-vaticanus-b/john.1.1/s/whole" in str(joined[0]["witness_span_ids"])
    tables = export_tables(catalog)
    record = reader_record(tables, "xref.thomas-7-span-mechanism")
    assert record["reference"]["provenance"].startswith("tests/fixtures/alignment")
    assert record["links"][0]["wording_difference"]
    assert record["links"][0]["coptic_span_ids"]
    fixture = export_tables(audit_catalog(CATALOG))
    ninety_one = reader_record(fixture, "xref.thomas-91-matt-16-2")
    assert "Vaticanus" in str(ninety_one["variants"][1]["note"]) or any(
        "absent" == row["status"] for row in ninety_one["variants"]
    )
    assert ninety_one["reference"]["provenance"]
    assert ninety_one["links"][0]["wording_difference"]


_COPTIC_SPAN = "v1:dilley-thomas/thomas.7/s/makarios"
_JOHN_1_SPAN = "v1:ntvmr-vaticanus-b/john.1.1/s/whole"
_JOHN_2_SPAN = "v1:ntvmr-vaticanus-b/john.1.2/s/whole"
_TRUSTED_JOHN_SPANS = {_COPTIC_SPAN, _JOHN_1_SPAN, _JOHN_2_SPAN}


def _write_john_span_catalog(
    root: Path,
    *,
    normalized_key: str,
    verse_from: str,
    verse_to: str | None,
    locator_unit: str | None,
    witness_unit: str,
    witness_span: str,
) -> None:
    divisions = [
        {"name": "chapter", "value": "1"},
        {"name": "verse_from", "value": verse_from},
    ]
    if verse_to is not None:
        divisions.append({"name": "verse_to", "value": verse_to})
    (root / "works").mkdir(parents=True)
    (root / "editions").mkdir()
    (root / "memberships").mkdir()
    (root / "sayings").mkdir()
    (root / "evidence").mkdir()
    _dump(
        root / "catalog.json",
        {"schema_version": "2", "state": "partial", "notes": "span mechanism only"},
    )
    _dump(
        root / "works" / "john.json",
        {
            "schema_version": "2",
            "work_id": "john",
            "title": "Gospel of John",
            "author": None,
            "category": "new_testament",
            "date_earliest": 90,
            "date_latest": 110,
            "date_label": "first century",
            "notes": "",
        },
    )
    _dump(
        root / "editions" / "vaticanus-fixture.json",
        {
            "schema_version": "2",
            "edition_id": "vaticanus-fixture",
            "title": "Alignment fixture for Vaticanus B",
            "work_ids": [],
            "source_id": "ntvmr-vaticanus-b",
            "version": "v1",
            "language": "greek",
            "text_form": "surviving",
            "license": "custom:not-redistributed",
            "bibliographic_locator": "",
            "url": "",
            "notes": "tests/fixtures/alignment/horner-vaticanus-gold-sample-v1.json",
        },
    )
    _dump(
        root / "memberships" / "vaticanus-fixture--john.json",
        {
            "schema_version": "2",
            "edition_id": "vaticanus-fixture",
            "work_id": "john",
        },
    )
    _dump(
        root / "sayings" / "thomas-007.json",
        {
            "schema_version": "2",
            "unit_id": "thomas.7",
            "saying": 7,
            "kind": "logion",
            "title": "Span mechanism",
            "summary": "Not a claim that John parallels this saying.",
            "dewey_miller_section": None,
            "internal_doublets": [],
            "investigation": {
                "status": "in_progress",
                "corpora": ["alignment-fixture"],
                "discovery_source": "tests/fixtures/alignment",
                "notes": "Checks minted span ids only.",
            },
            "research_notes": [],
            "cross_references": [
                {
                    "xref_id": "xref.thomas-7-span-mechanism",
                    "display_rank": 0,
                    "work_id": "john",
                    "carrier_work_id": None,
                    "edition_id": "vaticanus-fixture",
                    "locators": [
                        {
                            "normalized_key": normalized_key,
                            "display": "John",
                            "divisions": divisions,
                            "source_id": "ntvmr-vaticanus-b",
                            "unit_id": locator_unit,
                            "span_ids": [],
                        }
                    ],
                    "display_citation": "John",
                    "verification": "primary_verified",
                    "provenance": "tests/fixtures/alignment/"
                    "horner-vaticanus-gold-sample-v1.json",
                    "relationship": "shared_saying",
                    "overlap": "partial",
                    "verbal_agreement": "unknown",
                    "agreement_basis": "unknown",
                    "confidence": "disputed",
                    "confidence_reason": (
                        "Mechanism fixture. Not a historical parallel."
                    ),
                    "attribution": "unattributed",
                    "reception": "none",
                    "dependence_basis": "",
                    "reader_tier": "secondary",
                    "reader_display": False,
                    "greek_evidence_role": "N",
                    "links": [
                        {
                            "link_id": "link.thomas-7-real-spans",
                            "resolution": "span",
                            "clause_scope": "coptic_present",
                            "alignment": "match",
                            "preservation": "surviving_letters",
                            "verbal_agreement": "unknown",
                            "agreement_basis": "unknown",
                            "wording_difference": "Both span ids are already minted.",
                            "coptic_span_ids": [_COPTIC_SPAN],
                            "witness_span_ids": [witness_span],
                            "coptic_unit_id": "thomas.7",
                            "witness_unit_id": witness_unit,
                            "editorial_validation": "validated",
                            "excerpt": "",
                            "excerpt_license": "",
                        }
                    ],
                    "discovery_source": "tests/fixtures/alignment",
                    "discovery_locator": "thomas-7-unit-stub.json",
                    "passage_distinction": "",
                    "variants": [],
                    "notes": "Not a historical claim.",
                }
            ],
        },
    )
    _dump(
        root / "evidence" / "thomas-7-span-mechanism.json",
        {
            "schema_version": "2",
            "evidence_id": "thomas-7-span-mechanism",
            "xref_id": "xref.thomas-7-span-mechanism",
            "link_ids": ["link.thomas-7-real-spans"],
            "role": "N",
            "wording_support": "coptic_present",
            "rationale": "Both span ids are injected as trusted.",
        },
    )


def test_witness_unit_must_agree_with_the_locator(tmp_path: Path) -> None:
    """A trusted span in John 1:2 cannot approve a John 1:1 locator."""
    root = tmp_path / "mismatch"
    _write_john_span_catalog(
        root,
        normalized_key="1.1",
        verse_from="1",
        verse_to=None,
        locator_unit="john.1.1",
        witness_unit="john.1.2",
        witness_span=_JOHN_2_SPAN,
    )
    with pytest.raises(ValueError, match="does not match the locator unit"):
        audit_catalog(root, span_index=_TRUSTED_JOHN_SPANS)

    root = tmp_path / "match"
    _write_john_span_catalog(
        root,
        normalized_key="1.1",
        verse_from="1",
        verse_to=None,
        locator_unit="john.1.1",
        witness_unit="john.1.1",
        witness_span=_JOHN_1_SPAN,
    )
    audit_catalog(root, span_index=_TRUSTED_JOHN_SPANS)

    root = tmp_path / "range"
    _write_john_span_catalog(
        root,
        normalized_key="1.1-2",
        verse_from="1",
        verse_to="2",
        locator_unit=None,
        witness_unit="john.1.2",
        witness_span=_JOHN_2_SPAN,
    )
    audit_catalog(root, span_index=_TRUSTED_JOHN_SPANS)

    root = tmp_path / "outside"
    _write_john_span_catalog(
        root,
        normalized_key="1.1",
        verse_from="1",
        verse_to=None,
        locator_unit=None,
        witness_unit="john.1.2",
        witness_span=_JOHN_2_SPAN,
    )
    with pytest.raises(ValueError, match="approval deferred"):
        audit_catalog(root, span_index=_TRUSTED_JOHN_SPANS)


def test_short_licensed_excerpt_is_allowed_and_not_training_input(
    tmp_path: Path,
) -> None:
    root = _copy_catalog(tmp_path)
    path = root / "sayings" / "thomas-017.json"
    payload = _load(path)
    link = payload["cross_references"][0]["links"][0]
    link["excerpt"] = "\u03b1"
    link["excerpt_license"] = "CC-BY-SA-3.0"
    _dump(path, payload)
    assert (
        audit_catalog(root).sayings[17].cross_references[0].links[0].excerpt == "\u03b1"
    )

    catalog_dir = CATALOG.resolve()
    training_paths = [
        resolve_nt_split_path(REPO),
        resolve_thomas_path(REPO),
        resolve_fragments_corpus_path(REPO),
        REPO / "data" / "downloads",
        REPO / "data" / "training",
        REPO / "data" / "mappings",
    ]
    for training_path in training_paths:
        resolved = training_path.resolve()
        assert catalog_dir != resolved
        assert catalog_dir not in resolved.parents
        assert resolved != catalog_dir and catalog_dir not in resolved.parents
    with pytest.raises(HoldoutValidationError):
        assert_clean_training_unit("thomas.17")
    with pytest.raises(ValidationError, match="excerpt_license"):
        SayingFile.model_validate_json(json.dumps(_without_license(payload)))


def _without_license(payload: dict[str, Any]) -> dict[str, Any]:
    cloned = json.loads(json.dumps(payload))
    cloned["cross_references"][0]["links"][0]["excerpt_license"] = ""
    return cloned


def test_hook_fails_a_bad_catalog(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    manifest = _load(root / "catalog.json")
    manifest["state"] = "complete"
    _dump(root / "catalog.json", manifest)
    result = _run_hook(root)
    assert result.returncode == 1
    assert "thomas.0" in result.stderr


def test_sequence_number_is_not_an_id() -> None:
    row = audit_catalog(CATALOG).sayings[17].cross_references[0]
    dumped = row.model_dump()
    dumped["xref_id"] = "xref.0"
    with pytest.raises(ValidationError, match="sequence number"):
        CrossReference.model_validate(dumped)


def test_text_form_and_manifest_language_guard_n_and_p(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    edition = _load(root / "editions" / "origen-jeremiah-sc238.json")
    edition["language"] = "greek"
    _dump(root / "editions" / "origen-jeremiah-sc238.json", edition)
    path = root / "sayings" / "thomas-082.json"
    payload = _load(path)
    row = payload["cross_references"][0]
    row["verification"] = "primary_verified"
    row["provenance"] = "Sources Chretiennes 238"
    row["greek_evidence_role"] = "N"
    row["links"][0]["preservation"] = "not_applicable"
    _dump(path, payload)
    with pytest.raises(ValueError, match="translation"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "restored")
    edition = _load(root / "editions" / "poxy-5575-op87.json")
    edition["text_form"] = "restoration"
    edition["language"] = "greek"
    _dump(root / "editions" / "poxy-5575-op87.json", edition)
    path = root / "sayings" / "thomas-036.json"
    payload = _load(path)
    row = payload["cross_references"][2]
    row["verification"] = "primary_verified"
    row["provenance"] = "Oxyrhynchus Papyri 87"
    row["greek_evidence_role"] = "P"
    for link in row["links"]:
        link["preservation"] = "surviving_letters"
    _dump(path, payload)
    with pytest.raises(ValueError, match="restoration-only"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "mixed")
    path = root / "sayings" / "thomas-036.json"
    payload = _load(path)
    row = payload["cross_references"][2]
    row["verification"] = "primary_verified"
    row["provenance"] = "Oxyrhynchus Papyri 87"
    row["greek_evidence_role"] = "P"
    for link in row["links"]:
        link["preservation"] = "not_applicable"
    _dump(path, payload)
    with pytest.raises(ValueError, match="surviving_letters"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "language")
    edition = _load(root / "editions" / "morphgnt-sblgnt.json")
    edition["language"] = "latin"
    _dump(root / "editions" / "morphgnt-sblgnt.json", edition)
    with pytest.raises(ValueError, match="manifest language"):
        audit_catalog(root)


def test_locator_identity_membership_and_version_pin(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    path = root / "sayings" / "thomas-017.json"
    payload = _load(path)
    locator = payload["cross_references"][0]["locators"][0]
    locator["normalized_key"] = "11.22"
    locator["divisions"] = [
        {"name": "chapter", "value": "1"},
        {"name": "verse", "value": "2"},
    ]
    _dump(path, payload)
    with pytest.raises(ValueError, match="does not match"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "range")
    path = root / "sayings" / "thomas-036.json"
    payload = _load(path)
    locator = payload["cross_references"][1]["locators"][0]
    for division in locator["divisions"]:
        if division["name"] == "verse_from":
            division["value"] = "20"
    _dump(path, payload)
    with pytest.raises(ValueError, match="verse_from"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "same-xref")
    path = root / "sayings" / "thomas-017.json"
    payload = _load(path)
    extra = json.loads(json.dumps(payload["cross_references"][0]["locators"][0]))
    extra["normalized_key"] = "2.8-10"
    extra["unit_id"] = None
    extra["divisions"] = [
        {"name": "chapter", "value": "2"},
        {"name": "verse_from", "value": "8"},
        {"name": "verse_to", "value": "10"},
    ]
    payload["cross_references"][0]["locators"].append(extra)
    _dump(path, payload)
    audit_catalog(root)

    root = _copy_catalog(tmp_path, "orphan")
    _dump(
        root / "memberships" / "missing-edition--matthew.json",
        {
            "schema_version": "2",
            "edition_id": "missing-edition",
            "work_id": "matthew",
        },
    )
    with pytest.raises(ValueError, match="does not exist"):
        audit_catalog(root)

    root = _copy_catalog(tmp_path, "version")
    edition = _load(root / "editions" / "morphgnt-sblgnt.json")
    edition["version"] = "a"
    _dump(root / "editions" / "morphgnt-sblgnt.json", edition)
    with pytest.raises(ValueError, match="is not the manifest version"):
        audit_catalog(root)


def test_readme_states_the_filename_and_the_gate() -> None:
    readme = (PRODUCTION / "README.md").read_text(encoding="utf-8")
    assert "thomas-NNN.json" in readme
    assert "thomas-000.json" in readme
    assert "thomas-114.json" in readme
    assert "primary_verified" in readme
    assert "greek_thomas_only" in readme
