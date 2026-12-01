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
    InvestigationStatus,
    Reception,
    SayingFile,
    VerificationStatus,
    audit_catalog,
    export_tables,
    join_evidence,
    witness_rows,
)

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "docs" / "attestations"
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


def test_repo_catalog_audits_and_hook_passes() -> None:
    catalog = audit_catalog(CATALOG)
    assert catalog.manifest.state.value == "partial"
    assert sorted(catalog.sayings) == [4, 17, 36, 37, 82, 91, 99, 113]
    assert catalog.sayings[99].investigation.status is InvestigationStatus.COMPLETE
    assert catalog.sayings[99].cross_references == []
    result = _run_hook(CATALOG)
    assert result.returncode == 0, result.stderr


def test_relationship_fields_stay_independent() -> None:
    saying = audit_catalog(CATALOG).sayings[4]
    row = saying.cross_references[0]
    assert row.relationship.value == "quotation"
    assert row.overlap.value == "partial"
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
    assert corinthians.greek_evidence_role is GreekEvidenceRole.N
    edition = catalog.editions[corinthians.edition_id or ""]
    assert edition.language.value == "greek"
    assert edition.text_form.value == "surviving"
    restored = catalog.sayings[36].cross_references[2]
    assert restored.links[0].preservation.value == "restoration"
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
    (fresh / "sayings").mkdir(parents=True)
    (fresh / "works").mkdir()
    (fresh / "editions").mkdir()
    empty = json.loads(
        (CATALOG / "sayings" / "thomas-099.json").read_text(encoding="utf-8")
    )
    for number in range(115):
        item = json.loads(json.dumps(empty))
        item["saying"] = number
        item["unit_id"] = f"thomas.{number}"
        item["kind"] = "prologue" if number == 0 else "logion"
        item["title"] = ""
        item["dewey_miller_section"] = None
        item["internal_doublets"] = []
        item["cross_references"] = []
        _dump(fresh / "sayings" / f"thomas-{number:03d}.json", item)
    _dump(
        fresh / "catalog.json",
        {
            "schema_version": "2",
            "state": "complete",
            "sayings_present": list(range(115)),
            "notes": "complete gate fixture",
        },
    )
    assert audit_catalog(fresh).manifest.state is CatalogState.COMPLETE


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
    _dump(path, payload)
    with pytest.raises(ValueError, match="surviving Greek"):
        audit_catalog(root)


def test_approved_evidence_requires_a_validated_coptic_span(tmp_path: Path) -> None:
    root = _copy_catalog(tmp_path)
    evidence = {
        "schema_version": "2",
        "evidence_id": "thomas-17-1cor-2-9",
        "xref_id": "xref.thomas-17-1cor-2-9",
        "link_ids": ["link.1cor-2-9-triad"],
        "role": "N",
        "wording_support": "coptic_present",
        "rationale": "Unit pointer only; spans are not minted.",
    }
    _dump(root / "evidence" / "thomas-17-1cor-2-9.json", evidence)
    with pytest.raises(ValueError, match="not span-resolved"):
        audit_catalog(root)

    saying_path = root / "sayings" / "thomas-017.json"
    payload = _load(saying_path)
    link = payload["cross_references"][0]["links"][0]
    link["resolution"] = "span"
    link["editorial_validation"] = "validated"
    link["witness_span_ids"] = ["v1:morphgnt-sblgnt/1corinthians.2.9/s/triad"]
    _dump(saying_path, payload)
    catalog = audit_catalog(root)
    joined = join_evidence(catalog)
    assert joined[0]["work_id"] == "1corinthians"
    assert joined[0]["language"] == "greek"
    assert joined[0]["role"] == "N"
    tables = export_tables(catalog)
    assert tables["evidence"][0]["xref_id"] == "xref.thomas-17-1cor-2-9"
    for row in tables["cross_references"]:
        for value in row.values():
            assert value is None or isinstance(value, (str, int))
            assert not isinstance(value, bool)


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


def test_readme_states_the_filename_and_the_gate() -> None:
    readme = (CATALOG / "README.md").read_text(encoding="utf-8")
    assert "thomas-NNN.json" in readme
    assert "thomas-000.json" in readme
    assert "thomas-114.json" in readme
    assert "primary_verified" in readme
    assert "greek_thomas_only" in readme
