# SPDX-License-Identifier: Apache-2.0
"""Cross-reference contract for external Thomas attestations.

Research rows and approved Greek evidence are separate records joined by id.
A row is not evidence because it was found, and a completed search with no
rows is not a claim that nothing outside the declared corpora exists.

N and P keep the PLAN.md section 3.2 sense: Greek NT/LXX parallels, and Greek
attestations in other early literature. Language, edition, and work category
are stored separately. Original-language wording stays a source pointer or a
short licensed excerpt. These files live under ``docs/attestations/`` and are
not inputs to training or to the deterministic decoder.

Filenames
- ``docs/attestations/catalog.json``
- ``docs/attestations/works/{work_id}.json``
- ``docs/attestations/editions/{edition_id}.json``
- ``docs/attestations/sayings/thomas-NNN.json`` (ASCII digits, 000-114)
- ``docs/attestations/evidence/{evidence_id}.json``
- ``docs/attestations/testimonia/{testimonia_id}.json``
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from zetodos_thomas.schemas.ids import parse_span_id

ATTESTATION_SCHEMA_VERSION = "2"
SAYING_COUNT = 114
SAYINGS_DIR = "docs/attestations/sayings"

THOMAS_MANUSCRIPT_SOURCE_IDS: frozenset[str] = frozenset(
    {"dilley-thomas", "dclp-poxy-1", "dclp-poxy-654", "dclp-poxy-655"}
)
_GREEK_P_CATEGORIES = frozenset(
    {"apostolic", "patristic", "nag_hammadi", "other_early"}
)
_N_CATEGORIES = frozenset({"new_testament", "septuagint"})
_SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_STRICT = ConfigDict(extra="forbid", strict=True)


class WorkCategory(StrEnum):
    NEW_TESTAMENT = "new_testament"
    SEPTUAGINT = "septuagint"
    APOSTOLIC = "apostolic"
    NAG_HAMMADI = "nag_hammadi"
    PATRISTIC = "patristic"
    OTHER_EARLY = "other_early"
    MEDIEVAL = "medieval"
    MODERN_SCHOLARSHIP = "modern_scholarship"
    LOST = "lost"
    UNKNOWN = "unknown"


class ExtantLanguage(StrEnum):
    GREEK = "greek"
    COPTIC = "coptic"
    LATIN = "latin"
    SYRIAC = "syriac"
    MIDDLE_IRANIAN = "middle_iranian"
    ENGLISH = "english"
    OTHER = "other"


class TextForm(StrEnum):
    """Surviving text, a translation, or an editorial restoration."""

    SURVIVING = "surviving"
    TRANSLATION = "translation"
    RESTORATION = "restoration"


class InvestigationStatus(StrEnum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETE = "complete"


class RelationshipKind(StrEnum):
    QUOTATION = "quotation"
    SHARED_SAYING = "shared_saying"
    NARRATIVE_PARALLEL = "narrative_parallel"
    ALLUSION = "allusion"
    CONCEPTUAL_PARALLEL = "conceptual_parallel"


class Overlap(StrEnum):
    WHOLE = "whole"
    PARTIAL = "partial"
    NONE = "none"


class Attribution(StrEnum):
    EXPLICIT_THOMAS = "explicit_thomas"
    JESUS_SAYING_UNNAMED_WORK = "jesus_saying_unnamed_work"
    OTHER = "other"
    UNATTRIBUTED = "unattributed"


class Reception(StrEnum):
    NONE = "none"
    LATER_RECEPTION = "later_reception"
    DEPENDENCE = "dependence"


class Confidence(StrEnum):
    SECURE = "secure"
    PROBABLE = "probable"
    POSSIBLE = "possible"
    DISPUTED = "disputed"


class ReaderTier(StrEnum):
    """Shared inclusion rubric. Not a count and not a Greek-evidence class."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    EXCLUDED_NOTE = "excluded_note"


class VerificationStatus(StrEnum):
    PRIMARY_VERIFIED = "primary_verified"
    SECONDARY_ONLY = "secondary_only"
    NOT_LOCATED = "not_located"


class GreekEvidenceRole(StrEnum):
    NONE = "none"
    N = "N"
    P = "P"


class ClauseScope(StrEnum):
    COPTIC_PRESENT = "coptic_present"
    GREEK_THOMAS_ONLY = "greek_thomas_only"


class Resolution(StrEnum):
    UNRESOLVED = "unresolved"
    UNIT = "unit"
    SPAN = "span"


class AlignmentKind(StrEnum):
    MATCH = "match"
    MISMATCH = "mismatch"
    OMISSION = "omission"
    ADDITION = "addition"


class Preservation(StrEnum):
    SURVIVING_LETTERS = "surviving_letters"
    RESTORATION = "restoration"
    NOT_APPLICABLE = "not_applicable"


class EditorialValidation(StrEnum):
    UNVALIDATED = "unvalidated"
    VALIDATED = "validated"


class VariantStatus(StrEnum):
    PRESENT = "present"
    ABSENT = "absent"
    BRACKETED = "bracketed"
    RESTORED = "restored"


class CatalogState(StrEnum):
    PARTIAL = "partial"
    COMPLETE = "complete"


class SayingKind(StrEnum):
    PROLOGUE = "prologue"
    LOGION = "logion"


def saying_filename(saying: int) -> str:
    """Return ``thomas-NNN.json`` using ASCII digits."""
    if not isinstance(saying, int) or isinstance(saying, bool):
        msg = "saying must be an int"
        raise TypeError(msg)
    if not 0 <= saying <= SAYING_COUNT:
        msg = f"saying must be 0..{SAYING_COUNT}"
        raise ValueError(msg)
    return f"thomas-{saying:03d}.json"


def _slug(value: str, *, label: str) -> str:
    body = value.split(".", 1)[1] if "." in value else ""
    prefix, _, _rest = value.partition(".")
    if not body or prefix != label or body.isdigit() or not re.fullmatch(_SLUG, body):
        msg = f"{label} id must be {label}.<slug> and must not be a sequence number"
        raise ValueError(msg)
    return value


def _span_ids_ok(span_ids: list[str], *, label: str) -> None:
    for span_id in span_ids:
        try:
            parse_span_id(span_id)
        except ValueError as exc:
            msg = f"{label} span id {span_id!r} is not an id-scheme span ({exc})"
            raise ValueError(msg) from exc


class Division(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, max_length=40)
    value: str = Field(min_length=1, max_length=40)


class PassageLocator(BaseModel):
    """Structured passage identity. ``display`` is not the identity."""

    model_config = _STRICT

    normalized_key: str = Field(min_length=1, max_length=80)
    display: str = Field(min_length=1, max_length=200)
    divisions: list[Division] = Field(min_length=1)
    source_id: str | None = None
    unit_id: str | None = None
    span_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _spans(self) -> Self:
        _span_ids_ok(self.span_ids, label="locator")
        if self.source_id in THOMAS_MANUSCRIPT_SOURCE_IDS:
            msg = f"locator source {self.source_id} is a Thomas manuscript"
            raise ValueError(msg)
        return self


class ClauseLink(BaseModel):
    """One clause alignment. Several links may share one passage."""

    model_config = _STRICT

    link_id: str
    resolution: Resolution
    clause_scope: ClauseScope
    alignment: AlignmentKind
    preservation: Preservation
    wording_difference: str = Field(min_length=1, max_length=500)
    coptic_span_ids: list[str] = Field(default_factory=list)
    witness_span_ids: list[str] = Field(default_factory=list)
    coptic_unit_id: str | None = None
    witness_unit_id: str | None = None
    editorial_validation: EditorialValidation = EditorialValidation.UNVALIDATED
    excerpt: str = ""
    excerpt_license: str = ""

    @model_validator(mode="after")
    def _shape(self) -> Self:
        _slug(self.link_id, label="link")
        _span_ids_ok(self.coptic_span_ids, label="coptic")
        _span_ids_ok(self.witness_span_ids, label="witness")
        spans = self.coptic_span_ids + self.witness_span_ids
        if self.resolution is Resolution.SPAN and not spans:
            msg = "span resolution requires an id-scheme span id"
            raise ValueError(msg)
        if self.resolution is not Resolution.SPAN and spans:
            msg = "span ids are only allowed when resolution is span"
            raise ValueError(msg)
        if self.resolution is Resolution.UNIT and not (
            self.coptic_unit_id or self.witness_unit_id
        ):
            msg = "unit resolution requires a unit id"
            raise ValueError(msg)
        if self.resolution is Resolution.UNRESOLVED and (
            self.editorial_validation is EditorialValidation.VALIDATED
        ):
            msg = "an unresolved link is not verified Greek evidence"
            raise ValueError(msg)
        if self.excerpt and not self.excerpt_license:
            msg = "a short excerpt requires excerpt_license"
            raise ValueError(msg)
        if len(self.excerpt) > 400:
            msg = "excerpt must stay a short licensed quotation"
            raise ValueError(msg)
        return self


class TextualVariant(BaseModel):
    model_config = _STRICT

    variant_id: str
    edition_id: str
    normalized_key: str = Field(min_length=1)
    status: VariantStatus
    note: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _id(self) -> Self:
        _slug(self.variant_id, label="var")
        return self


class CrossReference(BaseModel):
    """One witness passage. A lost work and its carrier are this one row."""

    model_config = _STRICT

    xref_id: str
    display_rank: int = Field(ge=0)
    work_id: str
    carrier_work_id: str | None = None
    edition_id: str | None = None
    locators: list[PassageLocator] = Field(min_length=1)
    display_citation: str = Field(min_length=1, max_length=300)
    verification: VerificationStatus
    provenance: str = ""
    relationship: RelationshipKind
    overlap: Overlap
    confidence: Confidence
    confidence_reason: str = Field(min_length=1, max_length=500)
    attribution: Attribution
    reception: Reception = Reception.NONE
    dependence_basis: str = ""
    reader_tier: ReaderTier
    reader_display: bool
    greek_evidence_role: GreekEvidenceRole = GreekEvidenceRole.NONE
    links: list[ClauseLink] = Field(min_length=1)
    discovery_source: str = Field(min_length=1, max_length=200)
    discovery_locator: str = ""
    variants: list[TextualVariant] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _independent_fields(self) -> Self:
        _slug(self.xref_id, label="xref")
        if self.reception is Reception.DEPENDENCE and not self.dependence_basis:
            msg = "dependence requires a cited basis and is not inferred from overlap"
            raise ValueError(msg)
        if self.reception is not Reception.DEPENDENCE and self.dependence_basis:
            msg = "dependence_basis is only used when reception is dependence"
            raise ValueError(msg)
        if self.reader_tier is ReaderTier.EXCLUDED_NOTE and self.reader_display:
            msg = "excluded notes are kept without default display"
            raise ValueError(msg)
        if self.reader_display and self.reader_tier is ReaderTier.EXCLUDED_NOTE:
            msg = "reader_display requires tier primary or secondary"
            raise ValueError(msg)
        if self.reader_tier is ReaderTier.PRIMARY and not (
            self.relationship
            in {
                RelationshipKind.QUOTATION,
                RelationshipKind.SHARED_SAYING,
                RelationshipKind.NARRATIVE_PARALLEL,
            }
            or self.attribution is Attribution.EXPLICIT_THOMAS
        ):
            msg = (
                "primary tier is a shared saying, close parallel, "
                "or explicit attribution"
            )
            raise ValueError(msg)
        if (
            self.verification is not VerificationStatus.PRIMARY_VERIFIED
            and self.greek_evidence_role is not GreekEvidenceRole.NONE
        ):
            msg = "N and P require primary verification"
            raise ValueError(msg)
        if self.verification is VerificationStatus.NOT_LOCATED and (
            self.edition_id is not None or self.provenance
        ):
            msg = "not_located rows must not invent an edition or provenance"
            raise ValueError(msg)
        if self.verification is VerificationStatus.PRIMARY_VERIFIED and (
            self.edition_id is None or not self.provenance
        ):
            msg = "primary_verified rows require an edition and provenance"
            raise ValueError(msg)
        if (
            self.verification is VerificationStatus.SECONDARY_ONLY
            and self.edition_id is None
        ):
            msg = "secondary_only rows require an edition with a bibliographic locator"
            raise ValueError(msg)
        link_ids = [link.link_id for link in self.links]
        if len(link_ids) != len(set(link_ids)):
            msg = "link ids must be unique inside the reference"
            raise ValueError(msg)
        variant_ids = [item.variant_id for item in self.variants]
        if len(variant_ids) != len(set(variant_ids)):
            msg = "variant ids must be unique"
            raise ValueError(msg)
        return self

    def passage_key(self) -> tuple[str, str, tuple[str, ...]]:
        """Dedup identity: work, carrier, and normalized locators."""
        keys = tuple(sorted(locator.normalized_key for locator in self.locators))
        return (self.work_id, self.carrier_work_id or "", keys)


class ResearchNote(BaseModel):
    """A candidate kept off the reference list. Not a witness."""

    model_config = _STRICT

    note_id: str
    summary: str = Field(min_length=1, max_length=500)
    reason_excluded: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _id(self) -> Self:
        _slug(self.note_id, label="note")
        return self


class Investigation(BaseModel):
    model_config = _STRICT

    status: InvestigationStatus
    corpora: list[str] = Field(default_factory=list)
    discovery_source: str = Field(min_length=1, max_length=200)
    notes: str = ""


class SayingFile(BaseModel):
    model_config = _STRICT

    schema_version: str
    unit_id: str
    saying: int = Field(ge=0, le=SAYING_COUNT)
    kind: SayingKind
    title: str = ""
    summary: str = ""
    dewey_miller_section: str | None = None
    internal_doublets: list[str] = Field(default_factory=list)
    investigation: Investigation
    research_notes: list[ResearchNote] = Field(default_factory=list)
    cross_references: list[CrossReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def _saying(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if self.unit_id != f"thomas.{self.saying}":
            msg = f"unit_id must be thomas.{self.saying}"
            raise ValueError(msg)
        if self.saying == 0 and self.kind is not SayingKind.PROLOGUE:
            msg = "saying 0 uses kind prologue"
            raise ValueError(msg)
        if self.saying != 0 and self.kind is not SayingKind.LOGION:
            msg = "sayings 1..114 use kind logion"
            raise ValueError(msg)
        if self.dewey_miller_section is not None and not re.fullmatch(
            r"[0-9]+[a-z]?(?:\s*[,;.-]\s*[0-9]+[a-z]?)*",
            self.dewey_miller_section,
        ):
            msg = "dewey_miller_section must be section numbers"
            raise ValueError(msg)
        if self.unit_id in self.internal_doublets:
            msg = "internal_doublets must not include this saying"
            raise ValueError(msg)
        for unit_id in self.internal_doublets:
            if not re.fullmatch(
                r"thomas\.(0|[1-9][0-9]?|10[0-9]|11[0-4])",
                unit_id,
            ):
                msg = f"internal doublet {unit_id!r} is not a thomas unit id"
                raise ValueError(msg)
        if (
            self.investigation.status is InvestigationStatus.NOT_STARTED
            and self.cross_references
        ):
            msg = "not_started investigation cannot contain references"
            raise ValueError(msg)
        xref_ids = [row.xref_id for row in self.cross_references]
        if len(xref_ids) != len(set(xref_ids)):
            msg = "xref ids must be unique; they are not display ranks"
            raise ValueError(msg)
        ranks = [row.display_rank for row in self.cross_references]
        if len(ranks) != len(set(ranks)):
            msg = "display_rank values must be unique"
            raise ValueError(msg)
        seen: set[tuple[str, str, tuple[str, ...]]] = set()
        for row in self.cross_references:
            key = row.passage_key()
            if key in seen:
                msg = (
                    "duplicate work and passage "
                    f"{row.work_id} {key[2]!r}; display text is not the identity"
                )
                raise ValueError(msg)
            seen.add(key)
            for link in row.links:
                if (
                    link.clause_scope is ClauseScope.COPTIC_PRESENT
                    and link.coptic_unit_id not in {None, self.unit_id}
                ):
                    msg = "coptic_present links use this saying's unit id"
                    raise ValueError(msg)
        return self


class Work(BaseModel):
    model_config = _STRICT

    schema_version: str
    work_id: str
    title: str = Field(min_length=1)
    author: str | None = None
    category: WorkCategory
    date_earliest: int | None = None
    date_latest: int | None = None
    date_label: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _years(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if not re.fullmatch(_SLUG, self.work_id):
            msg = "work_id must be a lowercase slug"
            raise ValueError(msg)
        if (
            self.date_earliest is not None
            and self.date_latest is not None
            and self.date_earliest > self.date_latest
        ):
            msg = "date_earliest must not be after date_latest"
            raise ValueError(msg)
        return self


class Edition(BaseModel):
    model_config = _STRICT

    schema_version: str
    edition_id: str
    title: str = Field(min_length=1)
    work_ids: list[str] = Field(min_length=1)
    source_id: str | None = None
    version: str = ""
    language: ExtantLanguage
    text_form: TextForm
    license: str = Field(min_length=1)
    bibliographic_locator: str = ""
    url: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _id(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if not re.fullmatch(_SLUG, self.edition_id):
            msg = "edition_id must be a lowercase slug"
            raise ValueError(msg)
        if self.source_id in THOMAS_MANUSCRIPT_SOURCE_IDS:
            msg = f"edition source {self.source_id} is a Thomas manuscript"
            raise ValueError(msg)
        return self


class ApprovedEvidence(BaseModel):
    """Approved critical-Greek link. Unresolved rows cannot use this type."""

    model_config = _STRICT

    schema_version: str
    evidence_id: str
    xref_id: str
    link_ids: list[str] = Field(min_length=1)
    role: GreekEvidenceRole
    wording_support: ClauseScope
    rationale: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _role(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if not re.fullmatch(_SLUG, self.evidence_id):
            msg = "evidence_id must be a lowercase slug"
            raise ValueError(msg)
        if self.role is GreekEvidenceRole.NONE:
            msg = "approved evidence uses role N or P"
            raise ValueError(msg)
        if self.wording_support is not ClauseScope.COPTIC_PRESENT:
            msg = "Greek-Thomas-only clauses cannot authorize Coptic additions"
            raise ValueError(msg)
        return self


class Testimonium(BaseModel):
    """A named mention of the book, not of one saying."""

    model_config = _STRICT

    schema_version: str
    testimonia_id: str
    work_id: str
    edition_id: str
    display_citation: str = Field(min_length=1)
    normalized_key: str = Field(min_length=1)
    discovery_source: str = Field(min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def _id(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if not re.fullmatch(_SLUG, self.testimonia_id):
            msg = "testimonia_id must be a lowercase slug"
            raise ValueError(msg)
        return self


class CatalogManifest(BaseModel):
    model_config = _STRICT

    schema_version: str
    state: CatalogState
    sayings_present: list[int]
    notes: str = ""

    @model_validator(mode="after")
    def _state(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        if len(self.sayings_present) != len(set(self.sayings_present)):
            msg = "sayings_present contains a duplicate"
            raise ValueError(msg)
        for saying in self.sayings_present:
            if not 0 <= saying <= SAYING_COUNT:
                msg = f"saying {saying} is outside 0..114"
                raise ValueError(msg)
        return self


def load_json_object(path: Path) -> dict[str, object]:
    """Load one JSON object and reject duplicate keys at every level."""

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in items:
            if key in out:
                msg = f"{path}: duplicate JSON key {key!r}"
                raise ValueError(msg)
            out[key] = value
        return out

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        msg = f"{path}: file must be UTF-8"
        raise ValueError(msg) from exc
    try:
        data = json.loads(text, object_pairs_hook=pairs)
    except json.JSONDecodeError as exc:
        msg = f"{path}: malformed JSON ({exc})"
        raise ValueError(msg) from exc
    if not isinstance(data, dict):
        msg = f"{path}: JSON value must be an object"
        raise ValueError(msg)
    return data


def _validate(path: Path, model: type[BaseModel]) -> BaseModel:
    load_json_object(path)
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        msg = f"{path}: {exc}"
        raise ValueError(msg) from exc


@dataclass
class AttestationCatalog:
    root: Path
    manifest: CatalogManifest
    works: dict[str, Work] = field(default_factory=dict)
    editions: dict[str, Edition] = field(default_factory=dict)
    sayings: dict[int, SayingFile] = field(default_factory=dict)
    evidence: dict[str, ApprovedEvidence] = field(default_factory=dict)
    testimonia: dict[str, Testimonium] = field(default_factory=dict)

    def xref(self, xref_id: str) -> tuple[SayingFile, CrossReference] | None:
        for saying in self.sayings.values():
            for row in saying.cross_references:
                if row.xref_id == xref_id:
                    return saying, row
        return None

    def references_to_work(self, work_id: str) -> list[CrossReference]:
        """Reverse lookup. A carrier hit is the same row, not a second witness."""
        found: list[CrossReference] = []
        for saying in self.sayings.values():
            for row in saying.cross_references:
                if work_id in {row.work_id, row.carrier_work_id}:
                    found.append(row)
        return found


def _dir_models(
    root: Path,
    folder: str,
    model: type[BaseModel],
    id_attr: str,
    errors: list[str],
) -> dict[str, BaseModel]:
    directory = root / folder
    found: dict[str, BaseModel] = {}
    if not directory.is_dir():
        return found
    for path in sorted(directory.glob("*.json")):
        try:
            item = _validate(path, model)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        item_id = str(getattr(item, id_attr))
        if path.stem != item_id:
            errors.append(f"{path.name}: filename must be {item_id}.json")
        if item_id in found:
            errors.append(f"duplicate {id_attr} {item_id}")
        found[item_id] = item
    return found


def _qualifies(role: GreekEvidenceRole, edition: Edition, extant: Work) -> str | None:
    if role is GreekEvidenceRole.NONE:
        return None
    if edition.language is not ExtantLanguage.GREEK:
        return f"role {role.value} requires Greek, not {edition.language.value}"
    if edition.text_form is not TextForm.SURVIVING:
        return (
            f"role {role.value} requires surviving Greek, not {edition.text_form.value}"
        )
    if role is GreekEvidenceRole.N and extant.category.value not in _N_CATEGORIES:
        return (
            "N requires a New Testament or Septuagint work, "
            f"not {extant.category.value}"
        )
    if role is GreekEvidenceRole.P and extant.category.value not in _GREEK_P_CATEGORIES:
        return f"P requires other early Greek literature, not {extant.category.value}"
    return None


def audit_catalog(root: Path) -> AttestationCatalog:
    """Validate one catalog directory, including cross-file ids."""
    root = root.resolve()
    errors: list[str] = []
    manifest_path = root / "catalog.json"
    if not manifest_path.is_file():
        msg = f"{root}: missing catalog.json"
        raise ValueError(msg)
    try:
        manifest = _validate(manifest_path, CatalogManifest)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    assert isinstance(manifest, CatalogManifest)

    works = _dir_models(root, "works", Work, "work_id", errors)
    editions = _dir_models(root, "editions", Edition, "edition_id", errors)
    evidence = _dir_models(root, "evidence", ApprovedEvidence, "evidence_id", errors)
    testimonia = _dir_models(root, "testimonia", Testimonium, "testimonia_id", errors)

    sayings: dict[int, SayingFile] = {}
    sayings_dir = root / "sayings"
    filename_re = re.compile(r"^thomas-(?P<num>[0-9]{3})\.json$")
    if sayings_dir.is_dir():
        for path in sorted(sayings_dir.glob("*.json")):
            match = filename_re.fullmatch(path.name)
            if match is None:
                errors.append(
                    f"{path.name}: filename must be thomas-NNN.json with ASCII digits"
                )
                continue
            number = int(match.group("num"))
            if number > SAYING_COUNT:
                errors.append(f"{path.name}: saying number is outside 000..114")
                continue
            try:
                saying = _validate(path, SayingFile)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            assert isinstance(saying, SayingFile)
            if saying.saying != number:
                errors.append(
                    f"{path.name}: filename {number} "
                    f"does not match saying {saying.saying}"
                )
            if number in sayings:
                errors.append(f"duplicate saying file for {number}")
            sayings[number] = saying

    present = set(sayings)
    listed = set(manifest.sayings_present)
    if manifest.state is CatalogState.COMPLETE:
        expected = set(range(SAYING_COUNT + 1))
        if present != expected:
            missing = sorted(expected - present)
            errors.append(
                "complete catalog requires thomas.0 through thomas.114; "
                f"missing {missing[:8]}"
            )
    elif present != listed:
        errors.append(
            "partial catalog sayings_present must match the saying files exactly "
            f"(files {sorted(present)}, listed {sorted(listed)})"
        )

    for edition in editions.values():
        assert isinstance(edition, Edition)
        for work_id in edition.work_ids:
            if work_id not in works:
                errors.append(
                    f"edition {edition.edition_id} transmits unknown {work_id}"
                )

    for item in testimonia.values():
        assert isinstance(item, Testimonium)
        if item.work_id not in works:
            errors.append(f"testimonium {item.testimonia_id} work is unknown")
        if item.edition_id not in editions:
            errors.append(f"testimonium {item.testimonia_id} edition is unknown")

    for saying in sayings.values():
        for row in saying.cross_references:
            if row.work_id not in works:
                errors.append(f"{row.xref_id}: unknown work {row.work_id}")
                continue
            if row.carrier_work_id is not None and row.carrier_work_id not in works:
                errors.append(f"{row.xref_id}: unknown carrier {row.carrier_work_id}")
                continue
            if row.edition_id is None:
                continue
            edition = editions.get(row.edition_id)
            if edition is None:
                errors.append(f"{row.xref_id}: unknown edition {row.edition_id}")
                continue
            assert isinstance(edition, Edition)
            extant_id = row.carrier_work_id or row.work_id
            if extant_id not in edition.work_ids:
                errors.append(
                    f"{row.xref_id}: edition {edition.edition_id} "
                    f"does not transmit {extant_id}"
                )
            if (
                row.verification is VerificationStatus.SECONDARY_ONLY
                and not edition.bibliographic_locator
            ):
                errors.append(
                    f"{row.xref_id}: secondary_only edition needs "
                    "a bibliographic locator"
                )
            extant = works[extant_id]
            assert isinstance(extant, Work)
            problem = _qualifies(row.greek_evidence_role, edition, extant)
            if problem is not None:
                errors.append(f"{row.xref_id}: {problem}")
            for variant in row.variants:
                variant_edition = editions.get(variant.edition_id)
                if variant_edition is None:
                    errors.append(f"{variant.variant_id}: unknown edition")

    for item in evidence.values():
        assert isinstance(item, ApprovedEvidence)
        located = None
        for saying in sayings.values():
            for row in saying.cross_references:
                if row.xref_id == item.xref_id:
                    located = row
        if located is None:
            errors.append(f"evidence {item.evidence_id} xref {item.xref_id} is missing")
            continue
        if located.greek_evidence_role is not item.role:
            errors.append(
                f"evidence {item.evidence_id} role does not match its reference"
            )
        if located.verification is not VerificationStatus.PRIMARY_VERIFIED:
            errors.append(
                f"evidence {item.evidence_id} requires a primary_verified reference"
            )
        by_id = {link.link_id: link for link in located.links}
        for link_id in item.link_ids:
            link = by_id.get(link_id)
            if link is None:
                errors.append(f"evidence {item.evidence_id} missing link {link_id}")
                continue
            if link.resolution is not Resolution.SPAN:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} is not span-resolved"
                )
            if link.clause_scope is not ClauseScope.COPTIC_PRESENT:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} is not Coptic-present"
                )
            if link.editorial_validation is not EditorialValidation.VALIDATED:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} is unvalidated"
                )
            if link.preservation is Preservation.RESTORATION:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} is a restoration"
                )

    if errors:
        raise ValueError("\n".join(errors))
    return AttestationCatalog(
        root=root,
        manifest=manifest,
        works={key: value for key, value in works.items() if isinstance(value, Work)},
        editions={
            key: value for key, value in editions.items() if isinstance(value, Edition)
        },
        sayings=sayings,
        evidence={
            key: value
            for key, value in evidence.items()
            if isinstance(value, ApprovedEvidence)
        },
        testimonia={
            key: value
            for key, value in testimonia.items()
            if isinstance(value, Testimonium)
        },
    )


def _cell(value: object) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, StrEnum):
        return value.value
    return str(value)


def witness_rows(catalog: AttestationCatalog) -> list[dict[str, str | int | None]]:
    """One row per reference. A carrier is a column, not a second witness."""
    rows: list[dict[str, str | int | None]] = []
    for saying in catalog.sayings.values():
        for row in saying.cross_references:
            rows.append(
                {
                    "xref_id": row.xref_id,
                    "saying": saying.saying,
                    "work_id": row.work_id,
                    "carrier_work_id": row.carrier_work_id,
                    "edition_id": row.edition_id,
                    "verification": row.verification.value,
                    "greek_evidence_role": row.greek_evidence_role.value,
                    "relationship": row.relationship.value,
                    "overlap": row.overlap.value,
                    "confidence": row.confidence.value,
                    "attribution": row.attribution.value,
                    "reception": row.reception.value,
                }
            )
    return rows


def export_tables(
    catalog: AttestationCatalog,
) -> dict[str, list[dict[str, str | int | None]]]:
    """Scalar tables for SQLite. ``search_text`` is derived and not stored in JSON."""
    works: list[dict[str, str | int | None]] = []
    for work in catalog.works.values():
        works.append(
            {
                "work_id": work.work_id,
                "title": work.title,
                "author": work.author,
                "category": work.category.value,
                "date_earliest": work.date_earliest,
                "date_latest": work.date_latest,
                "date_label": work.date_label,
            }
        )
    editions: list[dict[str, str | int | None]] = []
    for edition in catalog.editions.values():
        editions.append(
            {
                "edition_id": edition.edition_id,
                "title": edition.title,
                "language": edition.language.value,
                "text_form": edition.text_form.value,
                "version": edition.version,
                "source_id": edition.source_id,
                "license": edition.license,
                "bibliographic_locator": edition.bibliographic_locator,
                "work_ids": " ".join(edition.work_ids),
            }
        )
    sayings: list[dict[str, str | int | None]] = []
    references: list[dict[str, str | int | None]] = []
    locators: list[dict[str, str | int | None]] = []
    links: list[dict[str, str | int | None]] = []
    variants: list[dict[str, str | int | None]] = []
    for saying in catalog.sayings.values():
        sayings.append(
            {
                "unit_id": saying.unit_id,
                "saying": saying.saying,
                "kind": saying.kind.value,
                "investigation": saying.investigation.status.value,
                "reference_count": len(saying.cross_references),
                "search_text": " ".join(
                    part
                    for part in (
                        saying.title,
                        saying.summary,
                        saying.investigation.notes,
                    )
                    if part
                ),
            }
        )
        for row in saying.cross_references:
            references.append(
                {
                    "xref_id": row.xref_id,
                    "saying": saying.saying,
                    "display_rank": row.display_rank,
                    "work_id": row.work_id,
                    "carrier_work_id": row.carrier_work_id,
                    "edition_id": row.edition_id,
                    "display_citation": row.display_citation,
                    "verification": row.verification.value,
                    "relationship": row.relationship.value,
                    "overlap": row.overlap.value,
                    "confidence": row.confidence.value,
                    "attribution": row.attribution.value,
                    "reception": row.reception.value,
                    "reader_tier": row.reader_tier.value,
                    "reader_display": int(row.reader_display),
                    "greek_evidence_role": row.greek_evidence_role.value,
                    "search_text": " ".join(
                        (
                            row.display_citation,
                            row.confidence_reason,
                            row.discovery_source,
                        )
                    ),
                }
            )
            for locator in row.locators:
                locators.append(
                    {
                        "xref_id": row.xref_id,
                        "normalized_key": locator.normalized_key,
                        "display": locator.display,
                        "source_id": locator.source_id,
                        "unit_id": locator.unit_id,
                        "span_ids": " ".join(locator.span_ids),
                    }
                )
            for link in row.links:
                links.append(
                    {
                        "link_id": link.link_id,
                        "xref_id": row.xref_id,
                        "resolution": link.resolution.value,
                        "clause_scope": link.clause_scope.value,
                        "alignment": link.alignment.value,
                        "preservation": link.preservation.value,
                        "editorial_validation": link.editorial_validation.value,
                    }
                )
            for variant in row.variants:
                variants.append(
                    {
                        "variant_id": variant.variant_id,
                        "xref_id": row.xref_id,
                        "edition_id": variant.edition_id,
                        "normalized_key": variant.normalized_key,
                        "status": variant.status.value,
                    }
                )
    evidence_rows: list[dict[str, str | int | None]] = []
    for item in catalog.evidence.values():
        evidence_rows.append(
            {
                "evidence_id": item.evidence_id,
                "xref_id": item.xref_id,
                "role": item.role.value,
                "wording_support": item.wording_support.value,
                "link_ids": " ".join(item.link_ids),
            }
        )
    return {
        "works": works,
        "editions": editions,
        "sayings": sayings,
        "cross_references": references,
        "locators": locators,
        "links": links,
        "variants": variants,
        "evidence": evidence_rows,
    }


def join_evidence(
    catalog: AttestationCatalog,
) -> list[dict[str, str | int | None]]:
    """Join approved evidence to its reference, edition, and work."""
    by_xref = {
        row.xref_id: (saying, row)
        for saying in catalog.sayings.values()
        for row in saying.cross_references
    }
    joined: list[dict[str, str | int | None]] = []
    for item in catalog.evidence.values():
        saying, row = by_xref[item.xref_id]
        edition = catalog.editions[row.edition_id or ""]
        work = catalog.works[row.work_id]
        joined.append(
            {
                "evidence_id": item.evidence_id,
                "xref_id": row.xref_id,
                "saying": saying.saying,
                "work_id": work.work_id,
                "work_category": work.category.value,
                "edition_id": edition.edition_id,
                "language": edition.language.value,
                "text_form": edition.text_form.value,
                "role": _cell(item.role),
            }
        )
    return joined
