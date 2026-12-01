# SPDX-License-Identifier: Apache-2.0
"""Attestation saying files: valid files pass, malformed files fail."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from zetodos_thomas.schemas.attestation import (
    ATTESTATION_SQLITE_COLUMNS,
    DOUBLET_SQLITE_COLUMNS,
    SAYING_SQLITE_COLUMNS,
    SayingAttestations,
    load_saying_file,
    saying_filename,
    sqlite_rows,
)

REPO = Path(__file__).resolve().parents[1]
VALID = REPO / "tests/fixtures/attestations/valid/thomas-007.json"
INVALID = REPO / "tests/fixtures/attestations/invalid/thomas-007.json"
HOOK = REPO / "scripts/check_attestation_sayings.py"
SAYINGS_DIR = REPO / "docs/attestations/sayings"


def _run_hook(*paths: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK), *(str(path) for path in paths)],
        check=False,
        capture_output=True,
        text=True,
    )


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _attested(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "thomas.7.0",
        "sequence": 0,
        "witness": "Example Witness",
        "reference": "1:1",
        "closeness": "thematic",
        "uncertain": False,
        "evidence_class": "P",
        "checked": "unchecked",
        "scope": "",
        "how_it_relates": "English note of how the passage relates.",
    }
    row.update(overrides)
    doc: dict[str, object] = {
        "schema_version": "1",
        "unit_id": "thomas.7",
        "saying": 7,
        "kind": "logion",
        "title": "",
        "summary": "",
        "dewey_miller_section": None,
        "coverage": "attested",
        "internal_doublets": [],
        "notes": "",
        "attestations": [row],
    }
    return doc


def test_hook_passes_valid_file() -> None:
    loaded = load_saying_file(VALID)
    assert loaded.saying == 7
    assert loaded.unit_id == "thomas.7"
    assert saying_filename(loaded.saying) == VALID.name
    result = _run_hook(VALID)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_hook_fails_invalid_file() -> None:
    result = _run_hook(INVALID)
    assert result.returncode == 1
    assert "closeness" in result.stderr
    batch = _run_hook(VALID, INVALID)
    assert batch.returncode == 1
    assert INVALID.name in batch.stderr


def test_hook_without_files_succeeds() -> None:
    result = _run_hook()
    assert result.returncode == 0


def test_hook_rejects_ancient_scripts_and_bad_names(tmp_path: Path) -> None:
    greek = _attested(how_it_relates="A note with alpha \u03b1 in it.")
    greek_path = _write(tmp_path / "thomas-007.json", greek)
    greek_result = _run_hook(greek_path)
    assert greek_result.returncode == 1
    assert "Greek or Coptic" in greek_result.stderr

    coptic = _attested(witness="Example \u2c81 Witness")
    coptic_path = _write(tmp_path / "thomas-007.json", coptic)
    coptic_result = _run_hook(coptic_path)
    assert coptic_result.returncode == 1
    assert "Greek or Coptic" in coptic_result.stderr

    # Compatibility forms sit outside the Greek block but NFKC to Greek letters.
    for value in (
        "A note with subscript beta \u1d66 in it.",
        "A note with mathematical alpha \U0001d6c2 in it.",
    ):
        payload = _attested(how_it_relates=value)
        path = _write(tmp_path / "thomas-007.json", payload)
        result = _run_hook(path)
        assert result.returncode == 1
        assert "Greek or Coptic" in result.stderr

    bad_name = _write(tmp_path / "saying-007.json", _attested())
    bad_name_result = _run_hook(bad_name)
    assert bad_name_result.returncode == 1
    assert "thomas-NNN.json" in bad_name_result.stderr

    mismatch = _attested()
    mismatch_path = _write(tmp_path / "thomas-008.json", mismatch)
    mismatch_result = _run_hook(mismatch_path)
    assert mismatch_result.returncode == 1
    assert "does not match" in mismatch_result.stderr

    broken = tmp_path / "thomas-001.json"
    broken.write_text("{", encoding="utf-8")
    broken_result = _run_hook(broken)
    assert broken_result.returncode == 1
    assert "malformed JSON" in broken_result.stderr


def test_hook_passes_prologue_with_no_external_connection(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1",
        "unit_id": "thomas.0",
        "saying": 0,
        "kind": "prologue",
        "coverage": "none",
        "attestations": [],
    }
    path = _write(tmp_path / "thomas-000.json", payload)
    result = _run_hook(path)
    assert result.returncode == 0, result.stderr
    loaded = load_saying_file(path)
    assert loaded.coverage.value == "none"
    assert loaded.attestations == []


def test_model_rejects_malformed_saying_documents() -> None:
    unknown = _attested()
    unknown["gloss"] = "not a field"
    with pytest.raises(ValidationError):
        SayingAttestations.model_validate(unknown)

    empty = _attested()
    empty["attestations"] = []
    with pytest.raises(ValidationError, match="at least one attestation"):
        SayingAttestations.model_validate(empty)

    none_with_rows = _attested()
    none_with_rows["coverage"] = "none"
    with pytest.raises(ValidationError, match="empty attestations"):
        SayingAttestations.model_validate(none_with_rows)

    greek_class = _attested(evidence_class="G")
    with pytest.raises(ValidationError):
        SayingAttestations.model_validate(greek_class)

    self_doublet = _attested()
    self_doublet["internal_doublets"] = ["thomas.7"]
    with pytest.raises(ValidationError, match="must not include this saying"):
        SayingAttestations.model_validate(self_doublet)

    duplicate = _attested()
    second = _attested()["attestations"]
    assert isinstance(second, list)
    first = dict(second[0])
    again = dict(first)
    again["id"] = "thomas.7.1"
    again["sequence"] = 1
    again["reference"] = " 1:1 "
    duplicate["attestations"] = [first, again]
    with pytest.raises(ValidationError, match="duplicate witness and reference"):
        SayingAttestations.model_validate(duplicate)

    uncertain = _attested(closeness="uncertain", uncertain=False)
    with pytest.raises(ValidationError, match="uncertain=true"):
        SayingAttestations.model_validate(uncertain)

    gap = _attested()
    gap_rows = gap["attestations"]
    assert isinstance(gap_rows, list)
    gap_rows[0]["sequence"] = 1
    gap_rows[0]["id"] = "thomas.7.1"
    with pytest.raises(ValidationError, match="sequence"):
        SayingAttestations.model_validate(gap)


def test_dewey_section_accepts_catalog_numbers() -> None:
    payload = _attested()
    payload["dewey_miller_section"] = "424, 425"
    assert SayingAttestations.model_validate(payload).dewey_miller_section == "424, 425"
    payload["dewey_miller_section"] = "424\u2013425"
    assert (
        SayingAttestations.model_validate(payload).dewey_miller_section
        == "424\u2013425"
    )
    payload["dewey_miller_section"] = "section 413"
    with pytest.raises(ValidationError, match="dewey_miller_section"):
        SayingAttestations.model_validate(payload)


def test_non_greek_compatibility_text_is_stored_unchanged() -> None:
    original = "A ligature \ufb01 stays."
    doc = SayingAttestations.model_validate(_attested(how_it_relates=original))
    assert doc.attestations[0].how_it_relates == original


def test_hook_rejects_fullwidth_filename_digits(tmp_path: Path) -> None:
    path = _write(tmp_path / "thomas-\uff10\uff10\uff17.json", _attested())
    result = _run_hook(path)
    assert result.returncode == 1
    assert "thomas-NNN.json" in result.stderr


def test_hook_rejects_saying_above_114(tmp_path: Path) -> None:
    payload = _attested()
    payload["unit_id"] = "thomas.115"
    payload["saying"] = 115
    path = _write(tmp_path / "thomas-115.json", payload)
    result = _run_hook(path)
    assert result.returncode == 1
    assert "outside 000..114" in result.stderr


def test_combined_uncertain_mark_is_valid() -> None:
    doc = SayingAttestations.model_validate(
        _attested(closeness="close", uncertain=True, evidence_class="N")
    )
    assert doc.attestations[0].closeness.value == "close"
    assert doc.attestations[0].uncertain is True
    assert doc.attestations[0].evidence_class is not None
    assert doc.attestations[0].evidence_class.value == "N"


def test_sqlite_rows_are_flat_search_columns() -> None:
    doc = load_saying_file(VALID)
    tables = sqlite_rows(doc)
    assert list(tables["saying"]) == list(SAYING_SQLITE_COLUMNS)
    assert list(tables["attestations"][0]) == list(ATTESTATION_SQLITE_COLUMNS)
    assert list(tables["doublets"][0]) == list(DOUBLET_SQLITE_COLUMNS)
    assert tables["saying"]["filename"] == "thomas-007.json"
    assert tables["saying"]["search_text"]
    assert tables["attestations"][0]["uncertain"] == 0
    assert tables["attestations"][0]["search_text"]
    assert tables["doublets"] == [
        {"unit_id": "thomas.7", "doublet_unit_id": "thomas.14"}
    ]
    for row in (tables["saying"], *tables["attestations"], *tables["doublets"]):
        for value in row.values():
            assert value is None or isinstance(value, (str, int))
            assert not isinstance(value, bool)


def test_sayings_directory_json_validates_and_readme_names_the_file() -> None:
    readme = (SAYINGS_DIR / "README.md").read_text(encoding="utf-8")
    assert "thomas-NNN.json" in readme
    assert "thomas-000.json" in readme
    assert "thomas-114.json" in readme
    for path in sorted(SAYINGS_DIR.glob("*.json")):
        load_saying_file(path)


def test_precommit_hook_is_registered() -> None:
    config = (REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "id: attestation-sayings" in config
    assert "scripts/check_attestation_sayings.py" in config
    assert "docs/attestations/sayings/" in config
