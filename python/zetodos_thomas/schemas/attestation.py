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
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from zetodos_thomas.schemas.ids import ID_SCHEME_VERSION, parse_span_id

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
    """Surviving text, a translation, a restoration, or a mix of those."""

    SURVIVING = "surviving"
    TRANSLATION = "translation"
    RESTORATION = "restoration"
    MIXED = "mixed"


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
    """How much of the saying the reference covers. Not verbal closeness."""

    WHOLE = "whole"
    PARTIAL = "partial"
    NONE = "none"


class VerbalAgreement(StrEnum):
    """How closely the wording matches. Independent of overlap."""

    EXACT = "exact"
    CLOSE = "close"
    LIMITED = "limited"
    NONE = "none"
    UNKNOWN = "unknown"


class AgreementBasis(StrEnum):
    """PLAN.md section 3.2: lexical agreement is not semantic similarity."""

    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    UNKNOWN = "unknown"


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
    verbal_agreement: VerbalAgreement = VerbalAgreement.UNKNOWN
    agreement_basis: AgreementBasis = AgreementBasis.UNKNOWN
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
    verbal_agreement: VerbalAgreement = VerbalAgreement.UNKNOWN
    agreement_basis: AgreementBasis = AgreementBasis.UNKNOWN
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
    passage_distinction: str = ""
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
            and not self.discovery_locator
        ):
            msg = (
                "secondary_only rows need an edition or a precise "
                "discovery_locator when the edition is unknown"
            )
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
    work_ids: list[str] = Field(default_factory=list)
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


class EditionWork(BaseModel):
    """One edition-to-work membership. One file, so saying PRs do not share a list."""

    model_config = _STRICT

    schema_version: str
    edition_id: str
    work_id: str

    @model_validator(mode="after")
    def _version(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        return self


class CatalogManifest(BaseModel):
    model_config = _STRICT

    schema_version: str
    state: CatalogState
    sayings_present: list[int] | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _state(self) -> Self:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            msg = f"schema_version must be {ATTESTATION_SCHEMA_VERSION!r}"
            raise ValueError(msg)
        listed = self.sayings_present or []
        if len(listed) != len(set(listed)):
            msg = "sayings_present contains a duplicate"
            raise ValueError(msg)
        for saying in listed:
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
    memberships: dict[str, set[str]] = field(default_factory=dict)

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


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return here.parents[3]


def known_span_ids(repo_root: Path | None = None) -> set[str]:
    """Span ids minted in alignment fixtures. Tests inject this set explicitly.

    The published catalog does not call this. Fixture text must not authorize
    production evidence.
    """
    root = repo_root or _repo_root()
    found: set[str] = set()
    folder = root / "tests" / "fixtures" / "alignment"
    if not folder.is_dir():
        return found
    pattern = re.compile(r"v\d+:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/s/[A-Za-z0-9._-]+")
    for path in folder.glob("*.json"):
        found.update(pattern.findall(path.read_text(encoding="utf-8")))
    return found


def _verse_range(key: str) -> tuple[str, int, int] | None:
    match = re.fullmatch(r"(\d+)\.(\d+)[a-z]?(?:-(\d+)[a-z]?)?", key)
    if match is None:
        return None
    start = int(re.sub(r"[a-z]+$", "", match.group(2)))
    end = int(re.sub(r"[a-z]+$", "", match.group(3) or match.group(2)))
    return (match.group(1), min(start, end), max(start, end))


_BIBLICAL_KEY = re.compile(r"^(\d+)\.(\d+[a-z]?)(?:-(\d+[a-z]?))?$")
_UNIT_VERSE = re.compile(r"^(.+)\.(\d+)\.(\d+)[a-z]?$")
_MANIFEST_LANGUAGE = {
    "grc": ExtantLanguage.GREEK,
    "cop": ExtantLanguage.COPTIC,
    "lat": ExtantLanguage.LATIN,
    "syr": ExtantLanguage.SYRIAC,
    "en": ExtantLanguage.ENGLISH,
}


def _version_matches(
    edition_version: str, manifest_version: str, manifest_blob: str
) -> bool:
    """Exact manifest version, or a full pinned commit, not a one-character slice."""
    if edition_version == manifest_version:
        return True
    if not re.fullmatch(r"[0-9a-f]{12,40}", edition_version):
        return False
    blob = f"{manifest_version}\n{manifest_blob}"
    tokens = re.findall(r"[0-9a-f]{12,40}", blob)
    return any(
        token == edition_version or token.startswith(edition_version)
        for token in tokens
        if len(token) >= len(edition_version)
    )


def _locator_key_problem(locator: PassageLocator) -> str | None:
    key = locator.normalized_key
    if key != key.lower() or any(character.isspace() for character in key):
        return "normalized_key must be lowercase and must not contain spaces"
    divisions = {item.name: item.value.lower() for item in locator.divisions}
    biblical = _BIBLICAL_KEY.fullmatch(key)
    has_chapter = "chapter" in divisions
    has_verse = bool({"verse", "verse_from", "verse_to"}.intersection(divisions))
    if biblical is None and not (has_chapter and has_verse):
        return None
    if biblical is None:
        return "verse locator key must be chapter.verse or chapter.start-end"
    chapter, start, end = biblical.group(1), biblical.group(2), biblical.group(3)
    if "chapter" in divisions and divisions["chapter"] != chapter:
        return "normalized_key chapter does not match the chapter division"
    if "verse" in divisions and divisions["verse"] != start:
        return "normalized_key verse does not match the verse division"
    if "verse_from" in divisions and divisions["verse_from"] != start:
        return "normalized_key does not match verse_from"
    if "verse_to" in divisions and divisions["verse_to"] != (end or start):
        return "normalized_key does not match verse_to"
    if end is None and "verse_to" in divisions and divisions["verse_to"] != start:
        return "normalized_key does not match verse_to"
    if locator.unit_id:
        unit = re.fullmatch(r".+\.(\d+)\.(\d+[a-z]?)", locator.unit_id)
        if unit is not None and (unit.group(1) != chapter or unit.group(2) != start):
            return "unit_id does not match normalized_key"
    return None


def _ranges_overlap(left: tuple[str, int, int], right: tuple[str, int, int]) -> bool:
    if left[0] != right[0]:
        return False
    return left[1] <= right[2] and right[1] <= left[2]


def _qualifies(
    role: GreekEvidenceRole,
    edition: Edition,
    extant: Work,
    links: list[ClauseLink],
) -> str | None:
    if role is GreekEvidenceRole.NONE:
        return None
    if edition.language is not ExtantLanguage.GREEK:
        return f"role {role.value} requires Greek, not {edition.language.value}"
    if edition.text_form is TextForm.TRANSLATION:
        return f"role {role.value} cannot be assigned to a translation"
    if edition.text_form is TextForm.RESTORATION:
        return f"role {role.value} cannot be assigned to a restoration-only edition"
    if edition.text_form is TextForm.MIXED and not any(
        link.preservation is Preservation.SURVIVING_LETTERS for link in links
    ):
        return f"role {role.value} on a mixed edition requires a surviving_letters link"
    if role is GreekEvidenceRole.N and extant.category.value not in _N_CATEGORIES:
        return (
            "N requires a New Testament or Septuagint work, "
            f"not {extant.category.value}"
        )
    if role is GreekEvidenceRole.P and extant.category.value not in _GREEK_P_CATEGORIES:
        return f"P requires other early Greek literature, not {extant.category.value}"
    return None


def _unit_in_cited_passage(
    unit_id: str, locators: list[PassageLocator], work_id: str
) -> bool:
    """True when ``unit_id`` is a verse of ``work_id`` inside a unit-less locator."""
    parsed_unit = _UNIT_VERSE.fullmatch(unit_id)
    if parsed_unit is None or parsed_unit.group(1) != work_id:
        return False
    chapter = parsed_unit.group(2)
    verse = int(parsed_unit.group(3))
    for locator in locators:
        if locator.unit_id:
            continue
        parsed = _verse_range(locator.normalized_key)
        if parsed is None:
            continue
        loc_chapter, start, end = parsed
        if loc_chapter == chapter and start <= verse <= end:
            return True
    return False


def _reject_unreal_spans(
    errors: list[str],
    *,
    evidence_id: str,
    link: ClauseLink,
    saying: SayingFile,
    edition: Edition | None,
    locators: list[PassageLocator],
    spans: set[str],
    work_id: str,
) -> None:
    """Approved links must cite minted spans on the locator's passage.

    Locator units stay separate from ``witness_unit_id``. A declared unit or
    span unit may not stand in for a different locator unit. A range locator
    with no unit accepts a unit only when that unit is inside the cited work
    and passage. Otherwise approval stays deferred.
    """
    locator_units = {locator.unit_id for locator in locators if locator.unit_id}

    def placement(unit_id: str) -> str | None:
        if locator_units:
            if unit_id in locator_units:
                return None
            return "does not match the locator unit"
        if _unit_in_cited_passage(unit_id, locators, work_id):
            return None
        return "is not within the cited passage; approval deferred"

    if link.witness_unit_id:
        problem = placement(link.witness_unit_id)
        if problem is not None:
            errors.append(
                f"evidence {evidence_id}: link {link.link_id} "
                f"witness_unit_id {link.witness_unit_id} {problem}"
            )
    for span_id in link.coptic_span_ids:
        try:
            parsed = parse_span_id(span_id)
        except ValueError as exc:
            errors.append(f"evidence {evidence_id}: {exc}")
            continue
        if parsed.scheme_version != ID_SCHEME_VERSION:
            errors.append(f"evidence {evidence_id}: span {span_id} is not scheme v1")
        if parsed.source_id != "dilley-thomas" or parsed.unit_id != saying.unit_id:
            errors.append(
                f"evidence {evidence_id}: Coptic span {span_id} "
                f"must be dilley-thomas/{saying.unit_id}"
            )
        if span_id not in spans:
            errors.append(
                f"evidence {evidence_id}: Coptic span {span_id} is not minted"
            )
    for span_id in link.witness_span_ids:
        try:
            parsed = parse_span_id(span_id)
        except ValueError as exc:
            errors.append(f"evidence {evidence_id}: {exc}")
            continue
        if parsed.scheme_version != ID_SCHEME_VERSION:
            errors.append(f"evidence {evidence_id}: span {span_id} is not scheme v1")
        if edition is None or parsed.source_id != edition.source_id:
            errors.append(
                f"evidence {evidence_id}: witness span {span_id} "
                "does not match the edition source"
            )
        if parsed.source_id in THOMAS_MANUSCRIPT_SOURCE_IDS:
            errors.append(
                f"evidence {evidence_id}: witness span {span_id} is a Thomas manuscript"
            )
        if link.witness_unit_id and parsed.unit_id != link.witness_unit_id:
            errors.append(
                f"evidence {evidence_id}: witness span {span_id} "
                f"does not match witness_unit_id {link.witness_unit_id}"
            )
        problem = placement(parsed.unit_id)
        if problem is not None:
            errors.append(f"evidence {evidence_id}: witness span {span_id} {problem}")
        if span_id not in spans:
            errors.append(
                f"evidence {evidence_id}: witness span {span_id} is not minted"
            )


def audit_catalog(
    root: Path,
    *,
    span_index: set[str] | None = None,
) -> AttestationCatalog:
    """Validate one catalog directory, including cross-file ids.

    ``span_index`` is the trusted set of minted span ids. The default is empty:
    test fixtures are not consulted, so approved evidence waits until a caller
    injects real production spans. Unit-level candidates do not need the index.
    """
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
    memberships: dict[str, set[str]] = {}
    membership_dir = root / "memberships"
    if membership_dir.is_dir():
        for path in sorted(membership_dir.glob("*.json")):
            try:
                item = _validate(path, EditionWork)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            assert isinstance(item, EditionWork)
            expected_name = f"{item.edition_id}--{item.work_id}.json"
            if path.name != expected_name:
                errors.append(f"{path.name}: filename must be {expected_name}")
            if item.edition_id not in editions:
                errors.append(
                    f"{path.name}: membership edition {item.edition_id} does not exist"
                )
            if item.work_id not in works:
                errors.append(
                    f"{path.name}: membership work {item.work_id} does not exist"
                )
            memberships.setdefault(item.edition_id, set()).add(item.work_id)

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
    if (
        manifest.sayings_present is not None
        and set(manifest.sayings_present) != present
    ):
        errors.append(
            "sayings_present does not match the saying files "
            f"(files {sorted(present)}, listed {sorted(manifest.sayings_present)})"
        )
    if manifest.state is CatalogState.COMPLETE:
        expected = set(range(SAYING_COUNT + 1))
        if present != expected:
            missing = sorted(expected - present)
            errors.append(
                "complete catalog requires thomas.0 through thomas.114; "
                f"missing {missing[:8]}"
            )
        for saying in sayings.values():
            if saying.investigation.status is not InvestigationStatus.COMPLETE:
                errors.append(
                    f"{saying.unit_id}: complete catalog requires "
                    "a completed investigation"
                )
            if (
                not saying.investigation.corpora
                or not saying.investigation.discovery_source
            ):
                errors.append(
                    f"{saying.unit_id}: completed investigation needs "
                    "corpora and a source"
                )

    def transmits(edition_id: str) -> set[str]:
        edition = editions.get(edition_id)
        listed_ids = set(edition.work_ids) if isinstance(edition, Edition) else set()
        return listed_ids | memberships.get(edition_id, set())

    repo = _repo_root()
    spans = set() if span_index is None else set(span_index)
    trusted_sources: set[str] = set()
    for span_id in spans:
        try:
            trusted_sources.add(parse_span_id(span_id).source_id)
        except ValueError:
            continue
    from zetodos_thomas.ingest.manifests import load_all_manifests

    manifests = {
        item.id: item for item in load_all_manifests(repo / "data" / "manifests")
    }
    seen_xrefs: dict[str, int] = {}
    seen_links: dict[str, str] = {}
    seen_variants: dict[str, str] = {}

    for edition in editions.values():
        assert isinstance(edition, Edition)
        for work_id in transmits(edition.edition_id):
            if work_id not in works:
                errors.append(
                    f"edition {edition.edition_id} transmits unknown {work_id}"
                )
        if edition.source_id is None:
            continue
        source = manifests.get(edition.source_id)
        if source is None:
            if edition.source_id not in trusted_sources:
                errors.append(
                    f"edition {edition.edition_id}: source {edition.source_id} "
                    "is not a pinned manifest"
                )
        elif not _version_matches(
            edition.version,
            source.version,
            f"{source.version}\n{source.notes}\n{source.text_source or ''}",
        ):
            errors.append(
                f"edition {edition.edition_id}: version {edition.version!r} "
                f"is not the manifest version {source.version!r}"
            )
        else:
            expected = _MANIFEST_LANGUAGE.get((source.language or "").lower())
            if expected is not None and edition.language is not expected:
                errors.append(
                    f"edition {edition.edition_id}: language {edition.language.value} "
                    f"does not match manifest language {source.language}"
                )

    for item in testimonia.values():
        assert isinstance(item, Testimonium)
        if item.work_id not in works:
            errors.append(f"testimonium {item.testimonia_id} work is unknown")
        if item.edition_id not in editions:
            errors.append(f"testimonium {item.testimonia_id} edition is unknown")

    xref_home: dict[str, SayingFile] = {}
    for saying in sayings.values():
        covered: list[tuple[CrossReference, tuple[str, int, int]]] = []
        for row in saying.cross_references:
            previous = seen_xrefs.get(row.xref_id)
            if previous is not None:
                errors.append(
                    f"duplicate xref_id {row.xref_id} in thomas.{previous} "
                    f"and {saying.unit_id}"
                )
            seen_xrefs[row.xref_id] = saying.saying
            xref_home[row.xref_id] = saying
            for link in row.links:
                other = seen_links.get(link.link_id)
                if other is not None:
                    errors.append(
                        f"duplicate link_id {link.link_id} on {other} and {row.xref_id}"
                    )
                seen_links[link.link_id] = row.xref_id
            for variant in row.variants:
                other = seen_variants.get(variant.variant_id)
                if other is not None:
                    errors.append(
                        f"duplicate variant_id {variant.variant_id} "
                        f"on {other} and {row.xref_id}"
                    )
                seen_variants[variant.variant_id] = row.xref_id
            for locator in row.locators:
                key_problem = _locator_key_problem(locator)
                if key_problem is not None:
                    errors.append(f"{row.xref_id}: {key_problem}")
                parsed_range = _verse_range(locator.normalized_key)
                if parsed_range is not None:
                    covered.append((row, parsed_range))
            if row.work_id not in works:
                errors.append(f"{row.xref_id}: unknown work {row.work_id}")
                continue
            if row.carrier_work_id is not None and row.carrier_work_id not in works:
                errors.append(f"{row.xref_id}: unknown carrier {row.carrier_work_id}")
                continue
            if row.edition_id is None:
                if (
                    row.verification is VerificationStatus.SECONDARY_ONLY
                    and not row.discovery_locator
                ):
                    errors.append(
                        f"{row.xref_id}: unknown edition needs discovery_locator"
                    )
                continue
            edition = editions.get(row.edition_id)
            if edition is None:
                errors.append(f"{row.xref_id}: unknown edition {row.edition_id}")
                continue
            assert isinstance(edition, Edition)
            extant_id = row.carrier_work_id or row.work_id
            if extant_id not in transmits(edition.edition_id):
                errors.append(
                    f"{row.xref_id}: edition {edition.edition_id} "
                    f"does not transmit {extant_id}"
                )
            if row.verification is VerificationStatus.SECONDARY_ONLY and not (
                edition.bibliographic_locator or row.discovery_locator
            ):
                errors.append(
                    f"{row.xref_id}: secondary_only needs a bibliographic locator"
                )
            if row.verification is VerificationStatus.PRIMARY_VERIFIED and not (
                edition.source_id or edition.bibliographic_locator
            ):
                errors.append(
                    f"{row.xref_id}: primary_verified needs a pinned source "
                    "or a bibliographic locator"
                )
            for locator in row.locators:
                if locator.source_id and locator.source_id != edition.source_id:
                    errors.append(
                        f"{row.xref_id}: locator source {locator.source_id} "
                        f"does not match edition {edition.source_id}"
                    )
            extant = works[extant_id]
            assert isinstance(extant, Work)
            problem = _qualifies(row.greek_evidence_role, edition, extant, row.links)
            if problem is not None:
                errors.append(f"{row.xref_id}: {problem}")
            for variant in row.variants:
                variant_edition = editions.get(variant.edition_id)
                if variant_edition is None:
                    errors.append(f"{variant.variant_id}: unknown edition")
                    continue
                if row.work_id not in transmits(variant.edition_id):
                    errors.append(
                        f"{variant.variant_id}: edition does not transmit {row.work_id}"
                    )
        for index, (row, span) in enumerate(covered):
            if row.passage_distinction:
                continue
            for other, other_span in covered[index + 1 :]:
                if other.passage_distinction:
                    continue
                if row.xref_id == other.xref_id:
                    continue
                if (
                    row.work_id != other.work_id
                    or row.carrier_work_id != other.carrier_work_id
                ):
                    continue
                if _ranges_overlap(span, other_span):
                    errors.append(
                        f"{saying.unit_id}: overlapping passages {row.xref_id} "
                        f"and {other.xref_id} need passage_distinction"
                    )

    for item in evidence.values():
        assert isinstance(item, ApprovedEvidence)
        home = xref_home.get(item.xref_id)
        located = None
        if home is not None:
            for row in home.cross_references:
                if row.xref_id == item.xref_id:
                    located = row
        if home is None or located is None:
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
        edition = editions.get(located.edition_id or "")
        by_id = {link.link_id: link for link in located.links}
        for link_id in item.link_ids:
            link = by_id.get(link_id)
            if link is None:
                errors.append(f"evidence {item.evidence_id} missing link {link_id}")
                continue
            if link.alignment in {AlignmentKind.ADDITION, AlignmentKind.OMISSION}:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} "
                    "addition or omission is not positive wording support"
                )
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
            if (
                isinstance(edition, Edition)
                and edition.text_form is TextForm.MIXED
                and link.preservation is not Preservation.SURVIVING_LETTERS
            ):
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} "
                    "is not preserved Greek in a mixed edition"
                )
            if not link.coptic_span_ids or not link.witness_span_ids:
                errors.append(
                    f"evidence {item.evidence_id} link {link_id} "
                    "needs both a Coptic span and a witness span"
                )
            _reject_unreal_spans(
                errors,
                evidence_id=item.evidence_id,
                link=link,
                saying=home,
                edition=edition if isinstance(edition, Edition) else None,
                locators=located.locators,
                spans=spans,
                work_id=located.carrier_work_id or located.work_id,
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
        memberships=memberships,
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
                "url": edition.url,
                "work_ids": " ".join(
                    sorted(
                        set(edition.work_ids)
                        | catalog.memberships.get(edition.edition_id, set())
                    )
                ),
            }
        )
    sayings: list[dict[str, str | int | None]] = []
    references: list[dict[str, str | int | None]] = []
    locators: list[dict[str, str | int | None]] = []
    divisions: list[dict[str, str | int | None]] = []
    links: list[dict[str, str | int | None]] = []
    variants: list[dict[str, str | int | None]] = []
    doublets: list[dict[str, str | int | None]] = []
    for saying in catalog.sayings.values():
        sayings.append(
            {
                "unit_id": saying.unit_id,
                "saying": saying.saying,
                "kind": saying.kind.value,
                "title": saying.title,
                "summary": saying.summary,
                "investigation": saying.investigation.status.value,
                "investigation_notes": saying.investigation.notes,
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
        for doublet in saying.internal_doublets:
            doublets.append({"unit_id": saying.unit_id, "doublet_unit_id": doublet})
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
                    "provenance": row.provenance,
                    "relationship": row.relationship.value,
                    "overlap": row.overlap.value,
                    "verbal_agreement": row.verbal_agreement.value,
                    "agreement_basis": row.agreement_basis.value,
                    "confidence": row.confidence.value,
                    "confidence_reason": row.confidence_reason,
                    "dependence_basis": row.dependence_basis,
                    "discovery_source": row.discovery_source,
                    "discovery_locator": row.discovery_locator,
                    "notes": row.notes,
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
                for division in locator.divisions:
                    divisions.append(
                        {
                            "xref_id": row.xref_id,
                            "normalized_key": locator.normalized_key,
                            "name": division.name,
                            "value": division.value,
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
                        "verbal_agreement": link.verbal_agreement.value,
                        "agreement_basis": link.agreement_basis.value,
                        "wording_difference": link.wording_difference,
                        "coptic_unit_id": link.coptic_unit_id,
                        "witness_unit_id": link.witness_unit_id,
                        "coptic_span_ids": " ".join(link.coptic_span_ids),
                        "witness_span_ids": " ".join(link.witness_span_ids),
                        "excerpt": link.excerpt,
                        "excerpt_license": link.excerpt_license,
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
                        "note": variant.note,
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
                "rationale": item.rationale,
            }
        )
    testimonia_rows: list[dict[str, str | int | None]] = [
        {
            "testimonia_id": item.testimonia_id,
            "work_id": item.work_id,
            "edition_id": item.edition_id,
            "display_citation": item.display_citation,
            "normalized_key": item.normalized_key,
            "discovery_source": item.discovery_source,
            "notes": item.notes,
        }
        for item in catalog.testimonia.values()
    ]
    membership_rows: list[dict[str, str | int | None]] = [
        {"edition_id": edition_id, "work_id": work_id}
        for edition_id, work_ids in catalog.memberships.items()
        for work_id in sorted(work_ids)
    ]
    return {
        "works": works,
        "editions": editions,
        "memberships": membership_rows,
        "sayings": sayings,
        "doublets": doublets,
        "cross_references": references,
        "locators": locators,
        "divisions": divisions,
        "links": links,
        "variants": variants,
        "evidence": evidence_rows,
        "testimonia": testimonia_rows,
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
        approved = [link for link in row.links if link.link_id in item.link_ids]
        for link in approved:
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
                    "link_id": link.link_id,
                    "clause_scope": link.clause_scope.value,
                    "coptic_span_ids": " ".join(link.coptic_span_ids),
                    "witness_span_ids": " ".join(link.witness_span_ids),
                    "wording_difference": link.wording_difference,
                    "provenance": row.provenance,
                }
            )
    return joined


def reader_record(
    tables: dict[str, list[dict[str, str | int | None]]],
    xref_id: str,
) -> dict[str, Any]:
    """Rebuild one reader-facing reference from exported tables alone."""
    reference = next(
        row for row in tables["cross_references"] if row["xref_id"] == xref_id
    )
    return {
        "reference": reference,
        "locators": [row for row in tables["locators"] if row["xref_id"] == xref_id],
        "divisions": [row for row in tables["divisions"] if row["xref_id"] == xref_id],
        "links": [row for row in tables["links"] if row["xref_id"] == xref_id],
        "variants": [row for row in tables["variants"] if row["xref_id"] == xref_id],
    }
