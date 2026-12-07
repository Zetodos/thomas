# Source-license policy and manifest schema

**Status:** Current license policy. Corpora listed below are the manifests in `data/manifests/`. JAK-30 (Dilley ingest) merged in pull request `#9`; it is not an open pull request.
**Related:** [PLAN.md](../PLAN.md) §4 · [licensing-provenance-audit.md](licensing-provenance-audit.md) · Linear JAK-12 / JAK-22 / JAK-23

Caveat: not legal advice. Re-check licenses and pin versions before bundling.

## Dual code / data policy

| Content | License |
| --- | --- |
| Project-owned software (`python/`, `tests/`, `scripts/`) | **Apache-2.0** (root [`LICENSE`](../LICENSE)). There is no `web/` tree. |
| Imported texts, dictionaries, corpora | **Per-source** terms in manifests — never assumed Apache/CC |
| Mapping models / derived parallel DBs | ShareAlike **only when** the published artifact is a legal adaptation of BY-SA material (JAK-16); otherwise project/data terms as recorded |
| Critical Greek / rough English (project-authored) | **CC BY 4.0** (JAK-17) |

Do **not** put the whole repository under a single Creative Commons or Apache license. README and manifests must state boundaries explicitly.

## Setup modes

Every source manifest must declare exactly one availability mode:

| Mode | Meaning |
| --- | --- |
| `bundled` | Safe to ship in git (with attribution / required notices) |
| `setup-download` | Fetch during explicit setup from a known URL; not committed |
| `manual-import` | User supplies files; repo documents expected paths/checksums only |

**Invariant:** the reproducible working dataset must be present locally *before* an offline run. No hidden data fetching during build or reconstruction. Making a restricted corpus downloadable during setup does **not** by itself authorize redistribution.

## Allowlist (pilot / clean stack)

Adopted redistributable core (JAK-15 Done). Pin versions at ingest. Sahidica is **not** required.

| Family | Typical mode | Notes |
| --- | --- | --- |
| **Dilley Thomas (Coptic SCRIPTORIUM)** | `setup-download` (+ committed import) | **Primary Coptic Thomas target** (JAK-30, merged `#9`). **CC BY 4.0**; attribute Dilley / SCRIPTORIUM. Manifest: [`data/manifests/dilley-thomas.json`](../data/manifests/dilley-thomas.json). Import: [`data/sources/thomas/dilley-thomas-v6.2.0.json`](../data/sources/thomas/dilley-thomas-v6.2.0.json) — token-complete `CopticCorpus`, `thomas.0`–`thomas.114`, 6,516 morphemes. It is not an alignment token/span graph. |
| P.Oxy. fragments (verify each transcription) | `bundled` (small) | **JAK-31 imported:** DCLP TEI for P.Oxy. **1 / 654 / 655** — each verified **CC BY 3.0** (do not assume PD). Manifests `dclp-poxy-*`. Evidence type **G**, `corpus_role=evaluation-witness`. Prefer DCLP or PD Grenfell/Hunt / Evelyn-White **1920** (see audit §2). **Do not** label P.Oxy. 5575 as a Thomas manuscript. |
| **Horner Sahidic NT** (`CopSahHorner`) | `setup-download` | **Default Sahidic NT** (PD module; JAK-14 Done; ingest merged as `#7` / JAK-24). Manifest: [`data/manifests/copsahhorner.json`](../data/manifests/copsahhorner.json). No bundled pilot excerpt and no `horner-vaticanus-alignment-notes.md`. Split: [`data/training/splits/nt-split-v1.json`](../data/training/splits/nt-split-v1.json). |
| **MorphGNT SBLGNT** (`morphgnt-sblgnt`) | `setup-download` | **Default Greek NT spine.** SBLGNT text CC BY 4.0; MorphGNT lemmas and parses CC BY-SA 3.0. Manifest: [`data/manifests/morphgnt-sblgnt.json`](../data/manifests/morphgnt-sblgnt.json). Fetched by `thomas setup` at the pinned git SHA. |
| **NTVMR Vaticanus GA 03 B\*** | not in this checkout | JAK-25 selected it. There is no `ntvmr-vaticanus-b.json`, and `thomas setup` does not download it. Do not ship Vaticanus images. Test fixtures under `tests/fixtures/alignment/` still use the id `ntvmr-vaticanus-b`; they are not the spine. |
| Westcott–Hort 1881 (Robinson) | not default | Documented unused fallback only; **not** in default manifests/CLI |
| **SCRIPTORIUM Sahidic OT** (`scriptorium-sahidic-ot`) | `setup-download` | CC BY-SA 4.0. Manifest: [`data/manifests/scriptorium-sahidic-ot.json`](../data/manifests/scriptorium-sahidic-ot.json). Not committed as a text import. |
| **Swete LXX** (First1KGreek / nathans/lxx-swete) | `setup-download` | CC BY-SA 4.0 (JAK-18); not Rahlfs-Hanhart; Rahlfs 1935 not preferred |
| **CCL / DDGLC TEI** (`ccl-ddglc-tei`) | `setup-download` | CC BY-SA 4.0 (JAK-19). The full TEI is not committed. There is no `data/sources/mappings/verified-loanwords-ccl-ddglc-v1.json`. Derived loanword indexes are `data/mappings/model-v*/ccl-loanwords.json`. Do not wait on DIOSKOROS; no scrape. |
| **Strong's Greek** (`strongs-greek`) | `setup-download` | **CC0 1.0**. Ulrik Sandborg-Petersen / MorphGNT `strongs-dictionary-xml`. Lexical bridge used by `model-v3`–`model-v5` and the `model-v5` `retrieval-tm` sidecar. Manifest: [`data/manifests/strongs-greek.json`](../data/manifests/strongs-greek.json). |
| **Apostolic Fathers** (`apostolic-fathers`) | `setup-download` | **CC BY-SA 4.0**. James Tauber and Seumas Macdonald, Open Apostolic Fathers. Koine prose used by `model-v3`–`model-v5` weights and the `model-v5` `retrieval-tm` sidecar. Manifest: [`data/manifests/apostolic-fathers.json`](../data/manifests/apostolic-fathers.json). |
| **First1K Koine prose** (`first1k-koine-prose`) | `setup-download` | **CC BY-SA 4.0**. Open Greek and Latin First1KGreek selection (Epictetus and Philo of Alexandria). Koine prose inside `model-v3`/`model-v4` weights and the `model-v5` `retrieval-tm` sidecar (`model-v5` seq2seq weights themselves use `patristic_af_only=true`). Manifest: [`data/manifests/first1k-koine-prose.json`](../data/manifests/first1k-koine-prose.json). |
| **SCRIPTORIUM Apophthegmata** (`scriptorium-apophthegmata`) | `setup-download` | **CC BY 4.0**. Coptic SCRIPTORIUM Apophthegmata Patrum v6.2.0 (Sahidic). Used by `model-v3`–`model-v5`. Manifest: [`data/manifests/scriptorium-apophthegmata.json`](../data/manifests/scriptorium-apophthegmata.json). |
| WEB English passages | not shipped | Public-domain research note only. No WEB manifest and no bundled passages. |

### Attribution — Dilley / SCRIPTORIUM Coptic Thomas (CC BY 4.0)

Required credit for the Coptic Thomas import: **Paul C. Dilley** (edition and primary annotations); **Coptic SCRIPTORIUM**; annotation/metadata contributions by Caroline T. Schroeder, Lydia Bremer-McCollum, and Amir Zeldes; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pin release **v6.2.0**, URL, and checksum in [`data/manifests/dilley-thomas.json`](../data/manifests/dilley-thomas.json). Original (manuscript-oriented) and normalized analysis layers are separate recoverable representations of one edition — not competing Coptic texts. Do **not** substitute Layton/Attridge or Bethge continuous critical Greek. Facsimile images are not part of this grant.

### Attribution — MorphGNT / SBLGNT (default Greek NT)

Required credit for the Greek NT spine: **SBL Greek New Testament** (Michael W. Holmes, Society of Biblical Literature / Logos, CC BY 4.0) and **MorphGNT** morphology and lemmas (J. K. Tauber and contributors, CC BY-SA 3.0). Manifest: [`data/manifests/morphgnt-sblgnt.json`](../data/manifests/morphgnt-sblgnt.json). Derived mapping models that adapt the morph layer carry ShareAlike.

Vaticanus transcriptions are not in this checkout. If one is ever imported, credit INTF/NTVMR and do not ship manuscript images. Westcott–Hort is not a manifest.

### SBLGNT / Westcott–Hort

The default Greek NT is the MorphGNT edition of SBLGNT, not Vaticanus B\* and not Westcott–Hort. Do not mix another Greek edition into empty MorphGNT verses.

### Attribution — model-v3 through model-v5 setup corpora

- **Strong's Greek** (`strongs-greek`): Ulrik Sandborg-Petersen; MorphGNT project (`morphgnt/strongs-dictionary-xml`). [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- **Apostolic Fathers** (`apostolic-fathers`): James Tauber and Seumas Macdonald (eds.), Open Apostolic Fathers. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This text is already inside the published `model-v3`–`model-v5` weights and the `model-v5` `retrieval-tm` sidecar.
- **First1K Koine prose** (`first1k-koine-prose`): Open Greek and Latin Project (First1KGreek), University of Leipzig / Tufts University; pinned Epictetus and Philo of Alexandria files. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This text is already inside the published `model-v3`/`model-v4` weights and the `model-v5` `retrieval-tm` sidecar.
- **SCRIPTORIUM Apophthegmata** (`scriptorium-apophthegmata`): Coptic SCRIPTORIUM (Caroline T. Schroeder, Amir Zeldes, Elizabeth Davidson, Christine Luckritz Marquis, Elizabeth Platte, Nicholas Wagner, et al.), v6.2.0. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## ShareAlike policy (JAK-16 Done)

- Apply ShareAlike **only** when published outputs are legally **adaptations** of BY-SA material.
- Do **not** blanket-SA the whole project, all learned statistics, or independent critical texts.
- Keep separable: raw source imports, adapted tables/DBs, independent critical Greek/English, and Apache-2.0 code.
- Manifest each published artifact with license and derivation notes.
- Published `model-v3` weights under `data/mappings/model-v3/` (Git LFS) already incorporate the **CC BY-SA 4.0** Apostolic Fathers and First1K Koine prose corpora named above, together with the other CC BY-SA sources in this allowlist, and are licensed **CC BY-SA 4.0**. Strong's Greek is CC0 1.0. SCRIPTORIUM Apophthegmata is CC BY 4.0. `model-v4` provenance records the same Swete and patristic back-translation sources, so those CC BY-SA texts are inside `data/mappings/model-v4/` as well.

Published `model-v5` weights under `data/mappings/model-v5/` (Git LFS) incorporate CCL/DDGLC, Sahidic OT, Swete LXX, MorphGNT SBLGNT, and the Apostolic Fathers (`patristic_af_only=true`), and are licensed **CC BY-SA 4.0**; SCRIPTORIUM Apophthegmata (CC BY 4.0) is also inside those weights. The `< 600 KiB` sharded S4 inference sidecars committed under `data/mappings/model-v5/` (`morph-tagger-*.json.gz` adapting MorphGNT SBLGNT `train` [CC BY-SA 3.0], and `retrieval-tm-*.json.gz` adapting clean MorphGNT/Horner NT, Sahidic OT, Swete LXX, CCL/DDGLC, Strong's Greek, Apostolic Fathers, and First1K Koine prose) are likewise licensed **CC BY-SA 4.0**; `s4-selector.json`, `s4-runtime-manifest.json`, and `s4-promotion-provenance.json` store the NT-Dev-51 selector weights, hash-verified bundle manifest (`model-v5-s4-v1`), and promotion provenance. The frozen Thomas generation `data/generated/thomas-generated-v5.json` is derived output of that model, not a new source text.

## Gated: Wells Sahidica / NTAEG / Bohairica

| Source | Policy |
| --- | --- |
| Sahidica (J. Warren Wells) | **Do not bundle.** Custom license; Thomas training/parallel use is not clearly within the “free electronic editions of the New Testament” grant. |
| NTAEG | **Do not bundle.** Companion Greek; rights not assumed from Sahidica. |
| Bohairica | **Do not bundle.** Copyright / electronic permission unclear. Mode: gated **`manual-import` only** after rights confirmation — **not** `setup-download`. |

Optional user-supplied import may be documented later without distributing files or claiming permission. Default offline operation must not require these texts (JAK-14 Done).

## Never ship

Hard exclusions — do not commit, vendor, or redistribute:

| Edition / work | Reason |
| --- | --- |
| **NA28 / UBS GNT** | © Deutsche Bibelgesellschaft; redistribution requires written permission |
| **Rahlfs-Hanhart LXX 2006** | © DBG |
| **Layton / Attridge** continuous critical Thomas Greek | Brill / NHS copyrighted critical text |
| **Crum, A Coptic Dictionary** OCR dumps | OUP / not safely redistributable wholesale |
| Other **Brill / DBG** full texts used only as scholarly references | Copyrighted; cite, do not ship |
| **Wells Sahidica, NTAEG, Bohairica** | Gated custom/unclear rights — excluded from default artifacts |
| **Vatican / NTVMR images** of Vat. gr. 1209 | Image rights restricted; CC BY 4.0 covers the **transcription**, not images |
| **Contaminated / NC / GPL external checkpoints** (e.g. `UBC-NLP/CopticMT`, `Ancient-Greek-BERT`, `mT5`/`ByT5`/`Glot500`) | Trained on Dilley Thomas, P.Oxy., Wells Sahidica, `UD_Coptic`, PROIEL NC-SA, GPL-3.0, or web crawls (enforced by `experiments/external_models/audit.py`) |

Reference-only citation and short fair-use quotation policy may apply in scholarly notes; that is not permission to package continuous text.

**Note:** Evelyn-White’s 1920 *The Sayings of Jesus from Oxyrhynchus* is **US public domain** and is **not** in this never-ship list. Later copyrighted editorial work (e.g. Attridge/Layton) remains excluded.

## Manifest schema

Machine-readable manifests live under [`data/manifests/`](../data/manifests/) as **JSON** (one file per source). Typed model: `zetodos_thomas.schemas.source.SourceManifest`. Validate offline with `uv run thomas sources validate`.

Setup downloads stay under gitignored `data/downloads/`. Committed imports are [`data/sources/thomas/dilley-thomas-v6.2.0.json`](../data/sources/thomas/dilley-thomas-v6.2.0.json) and [`data/sources/fragments/`](../data/sources/fragments/). There is no `data/sources/pilot/horner-vaticanus-nt-pilot.json`. The NT split is [`data/training/splits/nt-split-v1.json`](../data/training/splits/nt-split-v1.json). See [`greek-thomas-fragments.md`](greek-thomas-fragments.md).

### Required / expected fields

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Stable canonical source ID (e.g. `copsahhorner`, `morphgnt-sblgnt`) |
| `title` | string | Human-readable title / edition name |
| `version` | string | Edition or module version / date pin |
| `url` | string | Provenance / download URL |
| `spdx_or_custom` | string | SPDX id (e.g. `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`) or `custom:` + short label |
| `attribution` | string | Required credit / copyright notice text |
| `mode` | enum | `bundled` \| `setup-download` \| `manual-import` |
| `checksum` | string | Content hash of the ingested artifact (algorithm prefixed, e.g. `sha256:…`) |
| `notes` | string | Restrictions, dialect, known issues, open questions |

### Optional fields (recommended)

| Field | Type | Description |
| --- | --- | --- |
| `editor` | string | Editor / publisher |
| `language` | string | ISO or project language tag |
| `dialect` | string | e.g. Sahidic, Bohairic |
| `license_url` | string | Primary license page |
| `local_path` | string | Expected path after setup |
| `redistributable` | boolean | Explicit project judgment |
| `gate` | string | If gated: reason / Linear issue |

### Live example

See [`data/manifests/copsahhorner.json`](../data/manifests/copsahhorner.json), [`data/manifests/morphgnt-sblgnt.json`](../data/manifests/morphgnt-sblgnt.json), [`data/manifests/dilley-thomas.json`](../data/manifests/dilley-thomas.json), and [`data/manifests/dclp-poxy-1.json`](../data/manifests/dclp-poxy-1.json). The directory listing is [`data/manifests/README.md`](../data/manifests/README.md).

## Decision status

| Issue | Topic | Status | Adopted policy |
| --- | --- | --- | --- |
| JAK-13 | Code license | **Done** | Apache-2.0 for project-owned software only |
| JAK-14 | Sahidic NT / Wells | **Done** | Horner/`CopSahHorner` default; do not bundle Sahidica/NTAEG/Bohairica without explicit rights. Ingest merged as `#7` (JAK-24). |
| JAK-15 | Pilot corpus | **Done** (Greek spine later replaced) | Redistributable stack. JAK-25 chose Vaticanus; this checkout's Greek NT is **MorphGNT SBLGNT**. Westcott–Hort is not a manifest. |
| JAK-16 | ShareAlike outputs | **Done** | SA only on legal adaptations of BY-SA material; no blanket SA |
| JAK-17 | Critical Greek/English | **Done** | Project-authored critical Greek + rough English: **CC BY 4.0** |
| JAK-18 | LXX edition | **Done** | Default Swete via First1KGreek / nathans/lxx-swete (CC BY-SA 4.0) |
| JAK-19 | Lexicon / loanwords | **Done** | Default CCL TEI incl. DDGLC (CC BY-SA 4.0); not DIOSKOROS scrape |
| JAK-30 | Dilley Coptic Thomas ingest | **Done** (merged `#9`) | SCRIPTORIUM Dilley v6.2.0 CC BY 4.0; committed `CopticCorpus`, 115 units, 6,516 morphemes |
