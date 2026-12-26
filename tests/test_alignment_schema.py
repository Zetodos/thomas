# SPDX-License-Identifier: Apache-2.0
"""Offline tests for token/span/parallel IDs and AlignmentDocument validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from zetodos_thomas.schemas.alignment import (
    AgreementDegree,
    AlignmentDocument,
    Parallel,
    ParallelRelation,
    Span,
    SpanKind,
    ThomasCorpus,
    Token,
)
from zetodos_thomas.schemas.ids import (
    ID_SCHEME_VERSION,
    parallel_id,
    parse_token_id,
    scheme_version_of,
    span_id,
    token_id,
)
from zetodos_thomas.schemas.source import TextUnit, UnitKind

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "alignment"
JOHN_PHRASE = FIXTURES / "horner-vaticanus-john1.1-phrase.json"
THOMAS_STUB = FIXTURES / "thomas-7-unit-stub.json"


def whitespace_tokens(unit: TextUnit) -> list[Token]:
    """Local schema test helper splitting normalized/original words."""
    parts = unit.normalized_text.split()
    return [
        Token(
            id=token_id(unit.source_id, unit.unit_id, idx),
            source_id=unit.source_id,
            unit_id=unit.unit_id,
            sequence=idx,
            surface=tok,
            normalized=tok,
        )
        for idx, tok in enumerate(parts)
    ]


def test_id_helpers_embed_scheme_version() -> None:
    tid = token_id("morphgnt-sblgnt", "john.1.1", 0)
    sid = span_id("copsahhorner", "john.1.1", "whole")
    pid = parallel_id("john.1.1-logos")
    assert tid.startswith(f"v{ID_SCHEME_VERSION}:")
    assert scheme_version_of(tid) == ID_SCHEME_VERSION
    assert scheme_version_of(sid) == ID_SCHEME_VERSION
    assert scheme_version_of(pid) == ID_SCHEME_VERSION
    parsed = parse_token_id(tid)
    assert parsed.sequence == 0
    assert parsed.source_id == "morphgnt-sblgnt"
    with pytest.raises(ValueError):
        span_id("copsahhorner", "john.1.1", "has space")


def test_thomas_prologue_unit_allowed() -> None:
    unit = TextUnit(
        source_id="dilley-thomas",
        unit_id="thomas.0",
        book="thomas",
        chapter=0,
        verse=0,
        original_text="",
        normalized_text="",
        kind=UnitKind.PROLOGUE,
        sequence=0,
    )
    corpus = ThomasCorpus(
        id="thomas-prologue-smoke",
        title="prologue smoke",
        source_id="dilley-thomas",
        units=[unit],
    )
    assert corpus.units[0].chapter == 0
    assert corpus.units[0].kind is UnitKind.PROLOGUE


def test_horner_vaticanus_phrase_fixture() -> None:
    doc = AlignmentDocument.model_validate_json(JOHN_PHRASE.read_text(encoding="utf-8"))
    assert doc.id_scheme_version == ID_SCHEME_VERSION
    assert doc.tokens
    logos = next(s for s in doc.spans if s.id.endswith("/s/logos-all"))
    assert logos.kind is SpanKind.DISCONTINUOUS
    assert len(logos.token_ids) >= 2
    phrase = next(p for p in doc.parallels if p.relation is ParallelRelation.PHRASE)
    assert len(phrase.left_span_ids) == 1
    assert len(phrase.right_span_ids) == 1
    empty = next(
        p for p in doc.parallels if p.agreement is AgreementDegree.SHARED_ABSENCE
    )
    assert empty.left_span_ids and empty.right_span_ids


def test_thomas_unit_stub_fixture() -> None:
    doc = AlignmentDocument.model_validate_json(THOMAS_STUB.read_text(encoding="utf-8"))
    assert {u.kind for u in doc.text_units} == {UnitKind.LOGION}
    assert any(u.unit_id == "thomas.7" for u in doc.text_units)
    assert any(p.relation is ParallelRelation.LOANWORD for p in doc.parallels)
    rights = [sid for p in doc.parallels for sid in p.right_span_ids]
    assert len(rights) >= 2
    assert len(set(rights)) < len(rights)


def _unit(text: str, *, unit_id: str = "john.1.1") -> TextUnit:
    book, chapter, verse = unit_id.split(".")
    return TextUnit(
        source_id="ntvmr-vaticanus-b",
        unit_id=unit_id,
        book=book,
        chapter=int(chapter),
        verse=int(verse),
        original_text=text,
        normalized_text=text,
    )


def _span(
    unit: TextUnit,
    local: str,
    token_ids: list[str],
    *,
    kind: SpanKind = SpanKind.CONTIGUOUS,
    exclusive_group: str | None = None,
) -> Span:
    return Span(
        id=span_id(unit.source_id, unit.unit_id, local),
        source_id=unit.source_id,
        unit_id=unit.unit_id,
        kind=kind,
        token_ids=token_ids,
        exclusive_group=exclusive_group,
    )


@pytest.mark.parametrize(
    ("kind", "groups", "match"),
    [
        (SpanKind.CONTIGUOUS, [[0, 99]], "dangling token"),
        (SpanKind.CONTIGUOUS, [[2, 0, 1]], "out of order"),
        (SpanKind.DISCONTINUOUS, [[2, 0]], "out of order"),
        (SpanKind.CONTIGUOUS, [[0, 2]], "non-contiguous"),
        (SpanKind.CONTIGUOUS, [[0, 1], [1, 2]], "illegal overlap"),
    ],
)
def test_rejects_malformed_spans(
    kind: SpanKind, groups: list[list[int]], match: str
) -> None:
    unit = _unit("α β γ")
    spans = [
        _span(
            unit,
            f"s{n}",
            [token_id(unit.source_id, unit.unit_id, i) for i in group],
            kind=kind,
            exclusive_group="cover" if len(groups) > 1 else None,
        )
        for n, group in enumerate(groups)
    ]
    with pytest.raises(ValidationError, match=match):
        AlignmentDocument(
            id="bad",
            title="bad",
            text_units=[unit],
            tokens=whitespace_tokens(unit),
            spans=spans,
        )


@pytest.mark.parametrize(
    ("bad_id", "sequence", "match"),
    [
        ("v0:ntvmr-vaticanus-b/john.1.1/t/0", 0, "scheme"),
        (token_id("ntvmr-vaticanus-b", "john.1.1", 0), 1, "sequence"),
    ],
)
def test_rejects_mismatched_token_id_scheme_or_sequence(
    bad_id: str, sequence: int, match: str
) -> None:
    unit = _unit("εν")
    token = whitespace_tokens(unit)[0].model_copy(
        update={"id": bad_id, "sequence": sequence}
    )
    with pytest.raises(ValidationError, match=match):
        AlignmentDocument(
            id="bad", title="bad", text_units=[unit], tokens=[token.model_dump()]
        )


def test_allows_discontinuous_and_empty() -> None:
    unit = _unit("α β γ")
    empty_unit = _unit("", unit_id="john.8.1")
    tokens = whitespace_tokens(unit)
    disc = _span(
        unit, "disc", [tokens[0].id, tokens[2].id], kind=SpanKind.DISCONTINUOUS
    )
    empty = _span(empty_unit, "empty", [], kind=SpanKind.EMPTY)
    doc = AlignmentDocument(
        id="ok",
        title="ok",
        text_units=[unit, empty_unit],
        tokens=tokens,
        spans=[disc, empty],
        parallels=[
            Parallel(
                id=parallel_id("multi"),
                left_span_ids=[disc.id, empty.id],
                right_span_ids=[disc.id],
                relation=ParallelRelation.PHRASE,
                agreement=AgreementDegree.UNCERTAIN,
                provenance="unit test",
            )
        ],
    )
    assert len(doc.parallels[0].left_span_ids) == 2


def test_rejects_wrong_scheme_version() -> None:
    with pytest.raises(ValidationError, match="id_scheme_version"):
        AlignmentDocument(
            id="old", title="old", id_scheme_version="0", text_units=[_unit("")]
        )


def test_rejects_dangling_parallel_span() -> None:
    unit = _unit("α")
    tokens = whitespace_tokens(unit)
    span = _span(unit, "a", [tokens[0].id])
    with pytest.raises(ValidationError, match="dangling left span"):
        AlignmentDocument(
            id="p",
            title="p",
            text_units=[unit],
            tokens=tokens,
            spans=[span],
            parallels=[
                Parallel(
                    id=parallel_id("missing"),
                    left_span_ids=[span_id(unit.source_id, unit.unit_id, "missing")],
                    right_span_ids=[span.id],
                    relation=ParallelRelation.LEXICAL,
                )
            ],
        )


@pytest.mark.parametrize(
    ("offsets", "match"),
    [
        ({"char_start": 0}, "both be set"),
        ({"char_start": 2, "char_end": 1}, "char_end must be >= char_start"),
    ],
)
def test_token_rejects_inconsistent_char_offsets(
    offsets: dict[str, int], match: str
) -> None:
    token = whitespace_tokens(_unit("εν"))[0]
    with pytest.raises(ValidationError, match=match):
        Token.model_validate(token.model_dump() | offsets)
