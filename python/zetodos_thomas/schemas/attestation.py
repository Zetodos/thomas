# SPDX-License-Identifier: Apache-2.0
"""One JSON file per Gospel of Thomas saying for external attestations.

The open markdown catalogs agree on the fields of an entry even though they
do not agree on wording: a witness, a passage reference, a closeness mark,
and an English paraphrase of how the passage relates. Saying-level notes
add the unit id, an optional title and summary, a Dewey/Miller section, and
whether the saying has outside connections or none.

These files are scholarly notes for SQLite ingest and search. They are not
training data, glosses, or Coptic-Greek pairs. Greek and Coptic letters are
rejected. Thomas manuscripts are not external witnesses, so ``evidence_class``
is only ``N`` (New Testament or Septuagint) or ``P`` (other early literature).

Canonical path: ``docs/attestations/sayings/thomas-NNN.json``
(``thomas-000.json`` is the prologue, ``thomas-114.json`` is the last logion).
"""

from __future__ import annotations

import json
import re
import unicodedata
from enum import StrEnum
from pathlib import Path
from typing import Self, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

ATTESTATION_SCHEMA_VERSION = "1"
SAYING_COUNT = 114
SAYINGS_DIR = "docs/attestations/sayings"

# Greek, Greek Extended, and Coptic. English notes must not carry either script.
ANCIENT_SCRIPT_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF\u2C80-\u2CFF]")
UNIT_ID_RE = re.compile(r"^thomas\.(0|[1-9][0-9]?|10[0-9]|11[0-4])$")
# ASCII digits only. ``\d`` also matches other Nd digits, which would accept
# a second filename for the same saying while sqlite_rows reports the ASCII name.
SAYING_FILENAME_RE = re.compile(r"^thomas-(?P<num>[0-9]{3})\.json$")
DEWEY_SECTION_RE = re.compile(
    r"^[0-9]+[a-z]?(?:\s*[,;–\-]\s*[0-9]+[a-z]?)*$",
)

SAYING_SQLITE_COLUMNS: tuple[str, ...] = (
    "filename",
    "schema_version",
    "unit_id",
    "saying",
    "kind",
    "title",
    "summary",
    "dewey_miller_section",
    "coverage",
    "notes",
    "search_text",
)
ATTESTATION_SQLITE_COLUMNS: tuple[str, ...] = (
    "id",
    "unit_id",
    "saying",
    "sequence",
    "witness",
    "reference",
    "closeness",
    "uncertain",
    "evidence_class",
    "checked",
    "scope",
    "how_it_relates",
    "search_text",
)
DOUBLET_SQLITE_COLUMNS: tuple[str, ...] = ("unit_id", "doublet_unit_id")


class Closeness(StrEnum):
    """Shared closeness scale across the attestation catalogs.

    Catalog wording maps onto these values:

    - ``quotation``: Quotation
    - ``close``: Clear, Clear parallel, Close shared saying, close
    - ``partial``: Partial, Partial verbal, partial
    - ``thematic``: Thematic
    - ``distant``: Distant
    - ``reception``: Probable reception
    - ``uncertain``: Uncertain, when that is the only mark

    A finer label such as "uncertain thematic" uses the other closeness and
    sets ``uncertain`` true. The paraphrase stays in ``how_it_relates``.
    """

    QUOTATION = "quotation"
    CLOSE = "close"
    PARTIAL = "partial"
    THEMATIC = "thematic"
    DISTANT = "distant"
    RECEPTION = "reception"
    UNCERTAIN = "uncertain"


class AttestationEvidenceClass(StrEnum):
    """PLAN.md evidence class for an outside witness.

    ``G`` is a Thomas manuscript and is not an external attestation.
    """

    N = "N"
    P = "P"


class CheckStatus(StrEnum):
    """Whether the passage was read in a pinned edition."""

    CHECKED = "checked"
    NOT_RECHECKED = "not_rechecked"
    UNCHECKED = "unchecked"


class Coverage(StrEnum):
    """Whether this saying has any external attestation."""

    ATTESTED = "attested"
    NONE = "none"


class SayingKind(StrEnum):
    """Prologue (``thomas.0``) or a numbered logion."""

    PROLOGUE = "prologue"
    LOGION = "logion"


class AttestationSqliteRows(TypedDict):
    """Scalar tables: one saying row, attestation rows, doublet rows."""

    saying: dict[str, str | int | None]
    attestations: list[dict[str, str | int | None]]
    doublets: list[dict[str, str]]


def saying_filename(saying: int) -> str:
    """Return ``thomas-NNN.json`` for saying ``0`` through ``114``."""
    if not 0 <= saying <= SAYING_COUNT:
        msg = f"saying must be 0..{SAYING_COUNT}"
        raise ValueError(msg)
    return f"thomas-{saying:03d}.json"


def _reject_ancient_script(value: str, label: str) -> None:
    """Reject Greek and Coptic letters, including compatibility forms.

    Subscript beta and mathematical bold alpha are outside the Greek block
    but NFKC-normalize to ordinary Greek letters. The stored text is not
    rewritten.
    """
    normalized = unicodedata.normalize("NFKC", value)
    if ANCIENT_SCRIPT_RE.search(value) or ANCIENT_SCRIPT_RE.search(normalized):
        msg = f"{label} must be English and must not contain Greek or Coptic letters"
        raise ValueError(msg)


def _search_text(*parts: str | None) -> str:
    chunks: list[str] = []
    for part in parts:
        if part is None:
            continue
        text = " ".join(part.split())
        if text:
            chunks.append(text)
    return " ".join(chunks)


class Attestation(BaseModel):
    """One outside witness for one part of a saying.

    One object is one witness and one reference, so a row maps to one SQLite
    record and one search document.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(description="Stable id `{unit_id}.{sequence}`, e.g. thomas.7.0")
    sequence: int = Field(ge=0, description="0-based order within the saying file")
    witness: str = Field(
        min_length=1,
        max_length=400,
        description="Work or author, in English",
    )
    reference: str = Field(
        min_length=1,
        max_length=500,
        description="Passage citation, without a checked/not-rechecked mark",
    )
    closeness: Closeness
    uncertain: bool = Field(
        default=False,
        description=(
            "True when the link is uncertain, including when another closeness "
            "also applies"
        ),
    )
    evidence_class: AttestationEvidenceClass | None = None
    checked: CheckStatus = CheckStatus.UNCHECKED
    scope: str = Field(
        default="",
        max_length=200,
        description="Optional clause of the saying this row is about",
    )
    how_it_relates: str = Field(
        min_length=1,
        max_length=4000,
        description=(
            "English paraphrase of the relationship. Not a quotation of the witness."
        ),
    )

    @field_validator("witness", "reference", "scope", "how_it_relates", "id")
    @classmethod
    def _english_only(cls, value: str, info: ValidationInfo) -> str:
        label = info.field_name or "field"
        _reject_ancient_script(value, label)
        return value

    @model_validator(mode="after")
    def _id_matches_sequence(self) -> Self:
        head, sep, tail = self.id.rpartition(".")
        if (
            sep != "."
            or tail != str(self.sequence)
            or UNIT_ID_RE.fullmatch(head) is None
        ):
            msg = "id must be {unit_id}.{sequence} (for example thomas.7.0)"
            raise ValueError(msg)
        if self.closeness is Closeness.UNCERTAIN and not self.uncertain:
            msg = "closeness 'uncertain' requires uncertain=true"
            raise ValueError(msg)
        return self


class SayingAttestations(BaseModel):
    """External attestations for a single Thomas saying.

    ``coverage`` ``none`` is an empty ``attestations`` list: the saying was
    checked and has no outside connection. ``attested`` requires one or more
    rows. Do not use an empty list as a placeholder for work that is not done.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: str = Field(description="Attestation file schema version")
    unit_id: str = Field(pattern=UNIT_ID_RE.pattern)
    saying: int = Field(ge=0, le=SAYING_COUNT)
    kind: SayingKind
    title: str = Field(default="", max_length=200)
    summary: str = Field(default="", max_length=2000)
    dewey_miller_section: str | None = Field(
        default=None,
        max_length=80,
        description="Dewey and Miller section number or numbers, such as 413",
    )
    coverage: Coverage
    internal_doublets: list[str] = Field(
        default_factory=list,
        description="Other Thomas unit ids named so they are not counted as witnesses",
    )
    notes: str = Field(default="", max_length=4000)
    attestations: list[Attestation]

    @field_validator("schema_version")
    @classmethod
    def _schema_version(cls, value: str) -> str:
        if value != ATTESTATION_SCHEMA_VERSION:
            msg = (
                f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}, got {value!r}"
            )
            raise ValueError(msg)
        return value

    @field_validator("title", "summary", "notes")
    @classmethod
    def _english_only(cls, value: str, info: ValidationInfo) -> str:
        label = info.field_name or "field"
        _reject_ancient_script(value, label)
        return value

    @field_validator("dewey_miller_section")
    @classmethod
    def _dewey_section(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _reject_ancient_script(value, "dewey_miller_section")
        if DEWEY_SECTION_RE.fullmatch(value) is None:
            msg = (
                "dewey_miller_section must be section numbers such as "
                "'413' or '424, 425'"
            )
            raise ValueError(msg)
        return value

    @field_validator("internal_doublets")
    @classmethod
    def _doublet_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        for unit_id in value:
            _reject_ancient_script(unit_id, "internal_doublets")
            if UNIT_ID_RE.fullmatch(unit_id) is None:
                msg = f"internal doublet {unit_id!r} must be a thomas.N unit id"
                raise ValueError(msg)
            if unit_id in seen:
                msg = f"duplicate internal doublet {unit_id}"
                raise ValueError(msg)
            seen.add(unit_id)
        return value

    @model_validator(mode="after")
    def _saying_integrity(self) -> Self:
        expected_unit = f"thomas.{self.saying}"
        if self.unit_id != expected_unit:
            msg = f"unit_id {self.unit_id!r} must be {expected_unit!r}"
            raise ValueError(msg)
        if self.saying == 0 and self.kind is not SayingKind.PROLOGUE:
            msg = "saying 0 must use kind 'prologue'"
            raise ValueError(msg)
        if self.saying != 0 and self.kind is not SayingKind.LOGION:
            msg = "sayings 1..114 must use kind 'logion'"
            raise ValueError(msg)
        if self.coverage is Coverage.NONE and self.attestations:
            msg = "coverage 'none' requires an empty attestations list"
            raise ValueError(msg)
        if self.coverage is Coverage.ATTESTED and not self.attestations:
            msg = "coverage 'attested' requires at least one attestation"
            raise ValueError(msg)
        if self.unit_id in self.internal_doublets:
            msg = "internal_doublets must not include this saying"
            raise ValueError(msg)
        seen_passages: set[tuple[str, str]] = set()
        for index, row in enumerate(self.attestations):
            if row.sequence != index:
                msg = (
                    "attestation sequence must be 0..n-1 in list order "
                    f"(index {index} has sequence {row.sequence})"
                )
                raise ValueError(msg)
            expected_id = f"{self.unit_id}.{index}"
            if row.id != expected_id:
                msg = f"attestation id {row.id!r} must be {expected_id!r}"
                raise ValueError(msg)
            passage = (
                row.witness.casefold(),
                " ".join(row.reference.split()).casefold(),
            )
            if passage in seen_passages:
                msg = f"duplicate witness and reference: {row.witness} {row.reference}"
                raise ValueError(msg)
            seen_passages.add(passage)
        return self


def load_saying_file(path: Path) -> SayingAttestations:
    """Validate one saying file. The filename must be ``thomas-NNN.json``."""
    match = SAYING_FILENAME_RE.fullmatch(path.name)
    if match is None:
        msg = (
            f"{path.name}: filename must be thomas-NNN.json "
            "with NNN from 000 (prologue) through 114"
        )
        raise ValueError(msg)
    number = int(match.group("num"))
    if number > SAYING_COUNT:
        msg = f"{path.name}: saying number {number} is outside 000..114"
        raise ValueError(msg)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        msg = f"{path.name}: file must be UTF-8 ({exc})"
        raise ValueError(msg) from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        msg = f"{path.name}: malformed JSON ({exc})"
        raise ValueError(msg) from exc
    doc = SayingAttestations.model_validate(payload)
    if doc.saying != number:
        msg = (
            f"{path.name}: filename saying {number} "
            f"does not match saying field {doc.saying}"
        )
        raise ValueError(msg)
    return doc


def sqlite_rows(doc: SayingAttestations) -> AttestationSqliteRows:
    """Flatten one saying file into scalar columns for SQLite and FTS.

    ``search_text`` is derived. It is not a field of the JSON file.
    ``uncertain`` is ``0`` or ``1``.
    """
    saying_row: dict[str, str | int | None] = {
        "filename": saying_filename(doc.saying),
        "schema_version": doc.schema_version,
        "unit_id": doc.unit_id,
        "saying": doc.saying,
        "kind": doc.kind.value,
        "title": doc.title,
        "summary": doc.summary,
        "dewey_miller_section": doc.dewey_miller_section,
        "coverage": doc.coverage.value,
        "notes": doc.notes,
        "search_text": _search_text(
            doc.title,
            doc.summary,
            doc.dewey_miller_section,
            doc.notes,
        ),
    }
    attestation_rows: list[dict[str, str | int | None]] = []
    for row in doc.attestations:
        attestation_rows.append(
            {
                "id": row.id,
                "unit_id": doc.unit_id,
                "saying": doc.saying,
                "sequence": row.sequence,
                "witness": row.witness,
                "reference": row.reference,
                "closeness": row.closeness.value,
                "uncertain": int(row.uncertain),
                "evidence_class": (
                    None if row.evidence_class is None else row.evidence_class.value
                ),
                "checked": row.checked.value,
                "scope": row.scope,
                "how_it_relates": row.how_it_relates,
                "search_text": _search_text(
                    row.witness,
                    row.reference,
                    row.scope,
                    row.closeness.value,
                    row.how_it_relates,
                ),
            }
        )
    doublet_rows = [
        {"unit_id": doc.unit_id, "doublet_unit_id": other}
        for other in doc.internal_doublets
    ]
    return {
        "saying": saying_row,
        "attestations": attestation_rows,
        "doublets": doublet_rows,
    }
