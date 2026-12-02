# Stable unit / token / span IDs (JAK-32)

Span-first linking for Coptic Thomas, Greek fragments, and Greek–Sahidic pairs
must not rely on string matching. This document defines the **v1** ID grammar
and the retokenization migration rule.

**Greek NT spine:** MorphGNT SBLGNT (`morphgnt-sblgnt`). Vaticanus is not a manifest and is not downloaded by `thomas setup`.
**Sahidic NT baseline:** CopSahHorner (`copsahhorner`).
**NT split:** `data/training/splits/nt-split-v1.json`.
**Phrase rows:** `AlignmentDocument` + `Parallel` in `zetodos_thomas.schemas.alignment`.
**Thomas import:** `data/sources/thomas/dilley-thomas-v6.2.0.json` is a `CopticCorpus` (`zetodos_thomas.schemas.linguistic`) with morphemes, not an `AlignmentDocument`.

## Scheme version

| Constant | Value | Meaning |
| --- | --- | --- |
| `ID_SCHEME_VERSION` | `1` | Minting grammar in `zetodos_thomas.schemas.ids` |

There is no `SEGMENTED_ID_SCHEME_VERSION` and no `align/segment_coptic.py`. Do not mint `v2:` ids from this document.

Every AlignmentDocument token, span, and parallel id is prefixed with
`v1:`. `AlignmentDocument.id_scheme_version` must equal `ID_SCHEME_VERSION`
or validation fails (forces an explicit migration). Coptic morpheme ids use
the same `token_id()` helper.

Validation also parses each token/span/parallel id and rejects:

- wrong scheme (`v0:` inside a v1 document),
- source/unit encoded in the id that disagrees with model fields,
- token ids whose encoded sequence ≠ `Token.sequence`.

## ID grammar (v1)

| Kind | Pattern | Example |
| --- | --- | --- |
| Token | `v1:{source_id}/{unit_id}/t/{sequence}` | `v1:morphgnt-sblgnt/john.1.1/t/4` |
| Span | `v1:{source_id}/{unit_id}/s/{local}` | `v1:copsahhorner/john.1.1/s/pshaje` |
| Parallel | `v1:parallel/{local}` | `v1:parallel/john.1.1-logos` |

- `{sequence}` is the **0-based** order within the unit’s token layer.
- `{local}` is a short slug (no spaces, no `/`).
- `TextUnit.unit_id` remains the unit handle (`john.1.1`, `thomas.0`, `thomas.7`, …).
- Presentation changes (CSS, Unicode compatibility glyphs, HTML) **must not**
  change these ids.

## Thomas prologue and logia

| Unit | `unit_id` | `chapter` | `kind` |
| --- | --- | --- | --- |
| Prologue | `thomas.0` | `0` | `prologue` |
| Logion N (1–114) | `thomas.N` | `N` | `logion` |

`TextUnit.chapter` allows `0` specifically so the SCRIPTORIUM prologue chapter
label can be preserved without inventing a fake chapter 1. NT verse units keep
`chapter >= 1` in practice via their OSIS-style ids. Later token ids must use
`v1:dilley-thomas/thomas.0/t/0` (etc.); do not mint `thomas.N.stub0`.

## Shared Token / Span

Canonical alignment models: `zetodos_thomas.schemas.alignment.Token` and `.Span`
(field name `id`, plus `source_id`, span `kind`, etc.).

Do **not** add a second Token/Span with `token_id` / `span_id` fields in
`schemas.source`, and do **not** mint `thomas.N.stub0`-style ids.

The committed Dilley file is not that graph. It is a `CopticCorpus` of
`thomas.0`…`thomas.114` (prologue `kind=prologue`, logia `kind=logion`) with
6,516 `CopticMorpheme` rows. `zetodos_thomas.align.tokenize` is not in the
tree. There is no `whitespace_tokens` helper.

## Empty and discontinuous spans

- **Empty** (`SpanKind.EMPTY`): `token_ids == []`, for a span with no tokens.
  The John 8:1–11 omission fixture
  (`data/evidence/omissions/john-8-pa-omission-fixture-v3.json`) is not that
  shape: Sahidic is empty and the MorphGNT Greek is present.
- **Discontinuous** (`SpanKind.DISCONTINUOUS`): ordered `token_ids` whose
  sequences contain gaps (Coptic↔Greek word-order divergence).
- **Contiguous** (`SpanKind.CONTIGUOUS`): sequences form a dense range.

`token_ids` must be **strictly increasing** by token sequence (rejects
`[t/2, t/0, t/1]` and reversed discontinuous spans).

Many-to-many mappings are expressed by listing multiple span ids on each side
of a `Parallel`, or by multiple `Parallel` rows sharing spans.

## Illegal overlaps

Spans that set the same `exclusive_group` **and** the same
`(source_id, unit_id)` must not share any token ids. Validation rejects such
overlaps. Spans outside an exclusive group may overlap freely (needed for
overlapping phrase hypotheses before JAK-28 adjudication).

Dangling token/span ids, cross-unit token membership, duplicate ids, and
kind/shape mismatches are also rejected by `AlignmentDocument` /
`ThomasCorpus` validation.

## Retokenization migration rule (v1)

**Bump the scheme version and rewrite.**

When token boundaries change:

1. Increment `ID_SCHEME_VERSION` in `python/zetodos_thomas/schemas/ids.py`.
2. Remint all token / span / parallel ids under the new prefix.
3. Rewrite every `AlignmentDocument` / `ThomasCorpus` JSON (and any dependents)
   so `id_scheme_version` matches.
4. Do **not** attempt fuzzy salvage of old `v1:` ids onto new tokens.

In-place migration tables are out of scope for v1; a future scheme may add an
optional mapping file if editorial cost justifies it.

## Fixtures

| Path | Role |
| --- | --- |
| `data/training/splits/nt-split-v1.json` | Horner × MorphGNT train/dev/holdout |
| `data/sources/thomas/dilley-thomas-v6.2.0.json` | Token-complete Dilley `CopticCorpus` (6,516 morphemes) |
| `tests/fixtures/alignment/horner-vaticanus-gold-sample-v1.json` | Older Horner × Vaticanus fixture; not the NT spine |
| `tests/fixtures/alignment/horner-vaticanus-john1.1-phrase.json` | Phrase stub using `ntvmr-vaticanus-b`; not a manifest |
| `tests/fixtures/alignment/thomas-7-unit-stub.json` | Phrase-alignment stub using `dilley-thomas` |
| `data/evidence/pilot/thomas-7-17-30-77.json` | Phase 1 evidence pilot (Greek NT id `morphgnt-sblgnt`) |

`data/sources/pilot/` and `data/sources/alignment/` are not in the repository.

Offline tests load these fixtures without network access.
