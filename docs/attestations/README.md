# Attestation catalog

The catalog is JSON: `catalog.json`, plus `works/`, `editions/`, `sayings/`,
and `memberships/`. It is not the markdown notes
`sayings-001-030.md` and `sayings-031-060.md`. Those files are research
notes. They are not a second catalog, and they are not read by
`scripts/check_attestation_sayings.py`.

Published saying files are unit-level candidates. No span is minted and no
phrase is approved as Greek evidence. There are no `evidence/` or
`testimonia/` files in this tree. A partial catalog is valid, and so is a
completed one.

The files are research notes and, separately, approved Greek evidence. They
are not training data and they are not read by the deterministic decoder.
Nothing in this tree belongs under `data/`.

Contract examples used by the tests live in `tests/fixtures/attestations`.
They are not part of this tree, and `export_tables` on this directory does not
emit them. Do not mark a saying complete here until that saying has actually
been investigated.

Extent (`overlap`) is how much of the saying is covered. Verbal agreement
(`exact`, `close`, `limited`, `none`, `unknown`) and `agreement_basis`
(`lexical` or `semantic`) are separate, on the reference and on each link.
Neither one sets `reception` or the reader tier.

An edition that mixes surviving letters and restorations uses `text_form`
`mixed`. Each link records its own `preservation`. Restored links cannot be
approved as Coptic wording, and a role of N or P cannot rest only on them.
Add `memberships/{edition_id}--{work_id}.json` when an edition covers another
work. Do not append that work to a shared `work_ids` list.

`sayings_present` is optional. Omit it and the files on disk are the list.
If it is present it must match those files. The gate is unchanged: it is met
only when `thomas-000.json` through `thomas-114.json` exist (115 files) and
every `investigation.status` is `complete`, with declared corpora and a
discovery source. `catalog.json` holds the current state. This README does
not. Do not lower the gate.

## Filenames

| Record | File |
| --- | --- |
| Catalog gate | `catalog.json` |
| Work | `works/{work_id}.json` |
| Edition | `editions/{edition_id}.json` |
| Saying | `sayings/thomas-NNN.json` |
| Approved evidence | `evidence/{evidence_id}.json` |
| Edition membership | `memberships/{edition_id}--{work_id}.json` |
| Book-level mention | `testimonia/{testimonia_id}.json` |

`NNN` is the saying number in ASCII digits, from `thomas-000.json` (prologue,
`thomas.0`) through `thomas-114.json`. The gate above is 115 files plus every
investigation `complete`. Read `catalog.json` for the state that is set now.
A shorter file list does not relax the gate.
There is no per-saying quota.

Schema version `"2"`. Models live in `zetodos_thomas.schemas.attestation`.
`scripts/check_attestation_sayings.py` audits the tree, including foreign keys.
The pre-commit hook `attestation-sayings` runs that audit.

## Shared registry

Add a work or edition file instead of pasting a free-text witness into a
saying. Do not rename an id another saying already uses.

A work has `work_id`, `title`, `author`, `category`, and `date_earliest` /
`date_latest` / `date_label`. An edition has `edition_id`, the `work_ids` it
transmits, `source_id` when a pinned manifest exists, `version`, `language`,
`text_form` (`surviving`, `translation`, or `restoration`), `license`, and a
`bibliographic_locator` when the text is not in the repo.

A lost work quoted inside another book is one reference: `work_id` is the lost
work, `carrier_work_id` is the extant book, and the edition is the carrier's
edition. That is one witness, not two.

Thomas manuscripts (`dilley-thomas`, `dclp-poxy-1`, `dclp-poxy-654`,
`dclp-poxy-655`) are not external witnesses. The Coptic saying remains the
controlling text via `unit_id`.

## Reference fields

These are independent. Overlap does not imply dependence, and a quotation is
not a confidence score.

| Field | Values |
| --- | --- |
| `relationship` | `quotation`, `shared_saying`, `narrative_parallel`, `allusion`, `conceptual_parallel` |
| `overlap` | `whole`, `partial`, `none` |
| `confidence` | `secure`, `probable`, `possible`, `disputed` |
| `confidence_reason` | why that confidence was assigned |
| `attribution` | `explicit_thomas`, `jesus_saying_unnamed_work`, `other`, `unattributed` |
| `reception` | `none`, `later_reception`, `dependence` |
| `dependence_basis` | required when `reception` is `dependence`; a cited basis |

`xref_id` and `link_id` are persistent slugs. `display_rank` is only order.
Dedup uses work, carrier, and `normalized_key`, not the display citation.

`verification` is `primary_verified`, `secondary_only`, or `not_located`.
Primary rows require an edition and provenance (the pinned version or hash).
Secondary rows require the edition's bibliographic locator and are not N or P.
`not_located` must not invent an edition or provenance.

`textual_variants` record edition differences, including a verse absent from
one manuscript and bracketed in another. `preservation` is `surviving_letters`,
`restoration`, or `not_applicable`.

## Greek evidence

`greek_evidence_role` is `N`, `P`, or `none`. N and P are assigned only when
the reference is primary-verified and the edition's language is Greek, and
that language matches the pinned manifest when the edition names one.

- `surviving`: the edition is ancient Greek text, including the Septuagint.
- `mixed`: only a link marked `surviving_letters` may carry N or P.
  `not_applicable` does not count as preserved text.
- `translation` and `restoration`: the edition cannot receive N or P.
- N: the extant work is New Testament or Septuagint.
- P: the extant work is other early Greek literature.

Approved evidence is a separate file. It may cite only a span-resolved,
editorially validated, Coptic-present link whose Coptic and witness spans are
in the trusted span index passed to the audit. The link's witness unit and the
witness span's unit must be a locator unit when one is present. A range
locator with no unit accepts a declared unit only when that unit is a verse of
the cited work inside the passage; otherwise approval stays deferred. The
published catalog does not load `tests/fixtures/alignment`, so approval waits
until real spans are ingested. Unit-level candidates remain valid without
those spans. A `greek_thomas_only` link cannot authorize wording added to the
Coptic.

## Investigation and inclusion

`investigation.status` is `not_started`, `in_progress`, or `complete`. A
finished investigation means the declared search is done: the corpora and
discovery source named on that saying were checked, and the file records what
that search accepted. It does not mean every external witness was verified.
Secondary-only references and unresolved leads can remain. It is not the same
fact as whether references exist. A finished saying may have an empty
`cross_references` list: nothing was accepted in the declared corpora, which
is not a claim about every other book.

Reader tier, for the shared rubric:

- `primary`: a distinctive shared saying or parable, a close verbal parallel,
  or an explicit attribution.
- `secondary`: a meaningful partial parallel, a disputed candidate with a
  traceable source, or a later reception.
- `excluded_note`: generic topic, shared names, or an unrelated scene. Use
  `research_notes` or set `reader_display` to false. Do not drop the note if
  it is still useful.

`discovery_source` and `discovery_locator` stay on every reference. Negative
results stay on the investigation notes or in `research_notes`.

## Wording

Prefer `source_id`, `unit_id`, and id-scheme `span_ids` (`vN:.../s/...` from
`zetodos_thomas.schemas.ids`). Do not mint a second token system. A short
original-language excerpt is allowed only with `excerpt_license`. Do not paste
a passage, and do not invent Coptic or Greek.

## SQLite

`export_tables` returns scalar tables: `works`, `editions`, `sayings`,
`cross_references`, `locators`, `links`, `variants`, `evidence`.
`witness_rows` emits one row per reference. `join_evidence` joins an approved
row to its reference, edition, and work. `search_text` is derived.

## Parallel migration

Each saying file is independent. Registry files are shared: add a work or
edition, do not retitle an existing id. Update `sayings_present` to the files
on disk. Write the catalog state only in `catalog.json`, and only when the
gate is met: 115 saying files, `thomas-000.json` through `thomas-114.json`,
and every investigation `complete`. Do not satisfy the gate by lowering it.
