# Attestation saying files

One JSON file per Gospel of Thomas saying. These files are the ingest form
for SQLite and for search. They are English notes. They are not a training
corpus, a gloss list, or Coptic–Greek pairs, and they do not belong under
`data/`.

The markdown catalogs are not this format. Do not add those catalogs here
until each saying is one file that passes the schema.

## Filename

| Saying | File | `unit_id` | `kind` |
| --- | --- | --- | --- |
| Prologue | `thomas-000.json` | `thomas.0` | `prologue` |
| Logion N (1–114) | `thomas-NNN.json` | `thomas.N` | `logion` |

`NNN` is the saying number zero-padded to three ASCII digits (`0`–`9`), from
`thomas-000.json` through `thomas-114.json`. The number in the filename is
the `saying` field. Fullwidth digits are not a second filename for the same saying.
`unit_id` is not padded (`thomas.7`, not `thomas.007`).

Schema: `SayingAttestations` in `zetodos_thomas.schemas.attestation`.
A file with an extra field, a bad enum, Greek or Coptic letters, or a
filename that does not match its `saying` is rejected by
`scripts/check_attestation_sayings.py`. The pre-commit hook
`attestation-sayings` runs that check on every `*.json` file in this folder.

## Saying fields

| Field | Required | Role |
| --- | --- | --- |
| `schema_version` | yes | `"1"` |
| `unit_id` | yes | `thomas.0` … `thomas.114` |
| `saying` | yes | `0` … `114` |
| `kind` | yes | `prologue` or `logion` |
| `title` | no | Short English label. Empty string if none |
| `summary` | no | English description of the saying. Empty string if none |
| `dewey_miller_section` | no | Section numbers such as `"413"` or `"424, 425"`, or `null` |
| `coverage` | yes | `attested` or `none` |
| `internal_doublets` | no | Other `thomas.N` ids. Not external witnesses |
| `notes` | no | Saying-level English note |
| `attestations` | yes | One object per witness. Empty only when `coverage` is `none` |

`coverage` `none` means the saying was checked and has no outside connection.
It is not a placeholder for a file that has not been filled in.

## Attestation fields

One object is one witness and one passage, in list order. `sequence` is
`0 .. n-1`. `id` is `{unit_id}.{sequence}` (`thomas.7.0`).

| Field | Required | Role |
| --- | --- | --- |
| `id` | yes | `{unit_id}.{sequence}` |
| `sequence` | yes | `0`-based order |
| `witness` | yes | Work or author, in English |
| `reference` | yes | Passage. Do not put a checked mark in this string |
| `closeness` | yes | See the scale below |
| `uncertain` | no | Default `false`. `true` when the link is uncertain |
| `evidence_class` | no | `N`, `P`, or `null` |
| `checked` | no | `checked`, `not_rechecked`, or `unchecked` (default) |
| `scope` | no | Clause of the saying this row is about. Empty string if the whole saying |
| `how_it_relates` | yes | English paraphrase of the relationship |

`closeness` is the union of the marks the catalogs define:

| `closeness` | Catalog wording |
| --- | --- |
| `quotation` | Quotation |
| `close` | Clear, Clear parallel, Close shared saying, close |
| `partial` | Partial, Partial verbal, partial |
| `thematic` | Thematic |
| `distant` | Distant |
| `reception` | Probable reception |
| `uncertain` | Uncertain, when that is the only mark |

Set `uncertain` to `true` together with another `closeness` when a catalog
combines them (for example "uncertain thematic"). `closeness` `uncertain`
requires `uncertain` `true`. Put any finer wording in `how_it_relates`.

`evidence_class` `N` is a New Testament or Septuagint passage. `P` is other
early literature. Thomas itself, including the Coptic codex and the
Oxyrhynchus copies, is not an external witness and has no class here.

`checked` records whether the passage was read in a pinned edition
(`checked`), taken from scholarship without that reading (`not_rechecked`),
or not marked (`unchecked`).

Greek and Coptic letters are rejected in every string. Transliteration in
Latin letters is allowed. Do not paste a witness's wording.

## SQLite and search

`sqlite_rows` in `zetodos_thomas.schemas.attestation` flattens one file into
scalar columns:

- saying: `filename`, `schema_version`, `unit_id`, `saying`, `kind`, `title`,
  `summary`, `dewey_miller_section`, `coverage`, `notes`, `search_text`
- attestation: `id`, `unit_id`, `saying`, `sequence`, `witness`, `reference`,
  `closeness`, `uncertain` (`0` or `1`), `evidence_class`, `checked`, `scope`,
  `how_it_relates`, `search_text`
- doublet: `unit_id`, `doublet_unit_id`

`search_text` is derived for full-text indexing. It is not stored in the
JSON file.

## Example shape

This object is a schema example, not a catalog entry.

```json
{
  "schema_version": "1",
  "unit_id": "thomas.7",
  "saying": 7,
  "kind": "logion",
  "title": "",
  "summary": "",
  "dewey_miller_section": null,
  "coverage": "attested",
  "internal_doublets": [],
  "notes": "",
  "attestations": [
    {
      "id": "thomas.7.0",
      "sequence": 0,
      "witness": "Example Witness",
      "reference": "1:1",
      "closeness": "thematic",
      "uncertain": false,
      "evidence_class": "P",
      "checked": "unchecked",
      "scope": "",
      "how_it_relates": "English note of how the passage relates. No ancient wording."
    }
  ]
}
```
