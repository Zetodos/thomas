# Thomas

Offline, deterministic, auditable **Koine Greek reconstruction (`Generated Greek`, Category C)** and witness-separated evidence benchmark for the *Gospel of Thomas*.

**Repository:** <https://github.com/Zetodos/thomas>
**Architecture:** The default track is the deterministic two-stage bilingual Coptic→Koine clause-transfer and beam-search pipeline (`model-v1`), offline after setup. Published beside it: from-scratch neural `model-v2`, Greekified + Patristic neural `model-v3`, faithfulness-first coverage + constrained-beam neural `model-v4`, and the 6-layer ensemble `model-v5`. Decode, rerank, transfer, and the inflector are one implementation. The tracks differ by trained weights and config. `thomas reconstruct run` and `thomas eval run` default to `model-v1`.

## Objective

Reconstruct grammatically coherent Koine Greek for all 115 units (`thomas.0`–`thomas.114`) of the Sahidic Coptic *Gospel of Thomas* while enforcing strict provenance boundaries:

1. **Attested Greek Fragments (Category G)** — P.Oxy. 1 / 654 / 655 DCLP EpiDoc TEI witnesses preserving surviving letters, unclear ink, lacunae, abbreviations, and editorial restorations as separate layers (`evaluation-witness` only — never leaked into training or decoding).
2. **Generated Greek (Category C)** — deterministic, offline reconstructions from Coptic. The default track is `model-v1`. Its morpheme tags (`L` loanword, `N` NT bitext, `P` OT/LXX bitext, `C` grammatical transfer) say where a generated token came from. Those letters are not the evidence codes in [PLAN.md](PLAN.md) §3.2, and they are not `greek_evidence_role` in the attestation catalog. There, `N` is a New Testament or Septuagint parallel and `P` is other early Greek. `model-v2`, `model-v3`, `model-v4`, and `model-v5` are optional neural tracks (`--model v2`, `--model v3`, `--model v4`, `--model v5`).
3. **Critical Greek** — Separately authored scholarly edition (not automated output).

The pipeline does **not** claim to recover a lost archetype with certainty; convergent and redactionally divergent P.Oxy. clauses are reported separately in [`docs/benchmark-report.md`](docs/benchmark-report.md).

## Corpora & Licensing

Project-owned Python code under `python/` and tests under `tests/` are licensed under Apache 2.0 (see [`LICENSE`](LICENSE)). Third-party corpora keep their upstream terms recorded under [`data/manifests/`](data/manifests/):

| Role | Source | License |
| --- | --- | --- |
| **Coptic Thomas (target)** | **Dilley / Coptic SCRIPTORIUM** (`dilley-thomas-v6.2.0.json`, 115 units / 6,516 morphemes) | CC BY 4.0 |
| **Sahidic NT** | **Horner** via CrossWire `CopSahHorner` | Public Domain |
| **Greek NT spine** | **MorphGNT / SBLGNT** (`morphgnt-sblgnt`, 27 books, gold lemmas + 8-slot parses) | CC BY 4.0 / CC BY-SA 3.0 |
| **Sahidic OT + Coptic morphology** | **Coptic SCRIPTORIUM Sahidic OT** (`sahidic.ot_TT.zip`) | CC BY-SA 4.0 |
| **LXX secondary bitext** | **Swete LXX** (`lxx-swete`) | Public Domain / MIT |
| **Loanwords & compounds** | **Comprehensive Coptic Lexicon v1.2 / DDGLC** | CC BY-SA 4.0 |
| **Strong's Greek** | **morphgnt/strongs-dictionary-xml** (`strongs-greek`) | CC0 1.0 |
| **Apostolic Fathers** | **Open Apostolic Fathers** (`apostolic-fathers`; CC BY-SA text already inside `model-v3` weights) | CC BY-SA 4.0 |
| **First1K Koine prose** | **First1KGreek** Epictetus and Philo (`first1k-koine-prose`; CC BY-SA text already inside `model-v3` weights) | CC BY-SA 4.0 |
| **Apophthegmata Patrum** | **Coptic SCRIPTORIUM** (`scriptorium-apophthegmata`) | CC BY 4.0 |
| **Greek Thomas fragments** | **DCLP P.Oxy. 1 / 654 / 655** (`dclp-poxy-*.json` TEI and derived `greek-thomas-fragments.json`, `evaluation-witness`) | CC BY 3.0 |

The DCLP transcriptions (`data/manifests/dclp-poxy-1.json`, `dclp-poxy-654.json`, `dclp-poxy-655.json`) are CC BY 3.0. The derived layered corpus `data/sources/fragments/greek-thomas-fragments.json` is built from those TEI files and stays under the same CC BY 3.0 terms. It does not carry a separate license. CC BY 4.0 / CC BY-SA 3.0 on the row above is the MorphGNT / SBLGNT spine, not these fragments.

Gated corpora (Wells **Sahidica**, **NTAEG**, **Bohairica**, `UD_Coptic`) are **never** fetched, read, or bundled. Ordinary tracked and generated files stay strictly `< 1024 KiB` (`--maxkb=1024`). Neural weights for `model-v2`, `model-v3`, `model-v4`, and `model-v5` (`data/mappings/model-v[2345]/` `*.safetensors` and `*.model`) are Git LFS and sit outside that cap (`.gitattributes`, `.pre-commit-config.yaml`). Published `model-v5` weights are an adaptation of CC BY-SA sources (CCL/DDGLC, Sahidic OT, Swete LXX, MorphGNT SBLGNT, and Apostolic Fathers) and are shared under **CC BY-SA 4.0**. SCRIPTORIUM Apophthegmata (CC BY 4.0) is also inside those weights. Code stays Apache-2.0.

## Pipeline Overview

1. **Bidirectional Morphology (`python/zetodos_thomas/morphology/`):**
   - `CopticAnalyzer`: Finite-state + lexicon + trigram POS Viterbi bound-group segmenter & lemmatizer trained strictly on `sahidic.ot_TT.zip` + `CCL v1.2` (zero Thomas).
   - `GreekInflector`: Empirical MorphGNT paradigms + pure-Python regular Koine declensions/conjugations + MIT `greek-accentuation` + Koine phonological sandhi.
2. **Loanwords, Idioms & Alignment (`lexicon/`, `align/`):**
   - `CclLexicon`: Full DDGLC Greek loanword & light-verb compound (`ⲣ-`/`ϯ-`/`ϫⲓ-`) index (`363/363` Dilley `<lang="Greek">` coverage).
   - `LexicalTranslationModel`: Seeded bidirectional `eflomal` (3× NT domain weight over OT/Swete, excluding holdout, dev & Synoptic 5-grams) with count-smoothed bidirectional association and Sahidic vocalic fallback.
   - `IdiomAndValencyTable`: Multiword Sahidic phrasal patterns and MorphGNT verb/preposition case frames.
3. **Clause Transfer, LM & Beam Search (`reconstruct/`):**
   - Clause chunker + Coptic→Koine morphosyntactic transfer grammar (VBD speech formulas, `ⲛϭⲓ` postposed subjects, `οὐ μή` + subjunctive, attributive/articular participles, conditionals, modal infinitives, copular agreement).
   - Smoothed 3-gram Koine LM (`train` split + Swete LXX) + deterministic log-linear beam search (`beam_size=8`, weights tuned strictly on 51-verse NT `dev`).

`model-v2`, `model-v3`, and `model-v4` are separate neural decoders. `model-v3` and `model-v4` can condition on a leak-free `model-v1` draft. Their weights are the Git LFS files named above. The commands below still build and run `model-v1`.

## Verified Benchmark Results (`model-v1`)

These committed figures are the historical `model-v1` report. Reproduce the eval report from `c28c656` (#30) and the generated text from `564bcef` (#25). See [`docs/benchmark-report.md`](docs/benchmark-report.md) and [`data/generated/eval-report-v1.json`](data/generated/eval-report-v1.json):

- **41 Intact NT Gospel Holdouts:** Coverage `1.0000`, ordered content lemma F1 `0.5880` (`P=0.5796`, `R=0.5966`), ordered surface F1 `0.3475`, morph accuracy `0.5887`, chrF++ `0.2897`, BLEU-4 `0.0418`. Unordered content lemma F1 is `0.6554`.
- **Span-aligned, lacuna-aware P.Oxy. 1 / 654 / 655 (29 spans / 20 units):**
  - **Convergent clauses (23 spans / 19 units / 232 unrestored words):** surviving-only ordered lemma F1 **`0.4175`** (`R=0.6750`), surviving char F1 (exact / itacism) **`0.7036` / `0.7185`**, clear-ink char F1 **`0.7250`**, aligned loanword retention **`0.9091` (11)**.
  - **Overall (262 unrestored words):** surviving-only ordered lemma F1 `0.3963` (`R=0.6466`), surviving char F1 (itacism) `0.6867`.

## Published neural tracks

`model-v1` stays the default. Decode uses one inference implementation. Each track keeps its own trained weights and config. Four neural tracks are published and tracked. Committed scores and generated text for `model-v1` through `model-v4` are historical results of the publishing commit: v1 and v2 generated text at `564bcef` (#25), the v1–v3 eval reports and v3 generated text at `c28c656` (#30), and v4 scores and generated text at `515c559` (#41). Check out the commit named for a file to reproduce it.

- **`model-v2`** — from-scratch neural Coptic→Koine. Weights under `data/mappings/model-v2/` are Git LFS. Report: [`docs/benchmark-report-v2.md`](docs/benchmark-report-v2.md). Those committed scores and outputs are historical (`564bcef` for the generated text, `c28c656` for the eval report).
- **`model-v3`** — from-scratch Greekified + Patristic neural model. Training uses the full canonical NT train split (7,782 verses), Sahidic OT / Swete, Strong's Greek (CC0), SCRIPTORIUM Apophthegmata (CC BY 4.0), and the CC BY-SA 4.0 Apostolic Fathers and First1K Koine prose corpora. Those two CC BY-SA texts are already inside the weights under `data/mappings/model-v3/` (Git LFS). On the 41-verse NT holdout the committed historical report at `c28c656` (#30) records ordered content lemma F1 `0.6334` and chrF++ `0.4747`. Report: [`docs/benchmark-report-v3.md`](docs/benchmark-report-v3.md).
- **`model-v4`** — faithfulness-first 3-seed neural ensemble trained with morpheme-level cross-attention coverage + guided alignment supervision, VSTAT-separated eflomal lexicon + Sahidic orthographic/dialectal gloss-hint fallbacks (exact `lemma|POS` and cross-POS/NPROP-hygienic fallbacks with `VSTAT` → `|V` precedence), canonicalized prenominal prepositions, multi-verse 36–72 morpheme windows, faithful-length-filtered Swete/Patristic back-translation (`filter_faithful=True`, token ratio `0.42–1.30`, alongside NT holdout/dev 5-gram exclusion on patristic Greek), banked lexically-constrained beam search (word-boundary-verified hard-loan integrity with full subjunctive/future/contract-deponent verb paradigms, live dead-prefix/UNK, homograph, cross-POS trap, and local phrase-loop beam penalties, plus nominal `COP` → present `εἰμί`, object-resumptive `CREL` → accusative `ὅς`, and exclamatory `PTC` → `οὐαί`; `243/243` per-instance inflected-paradigm and strict MorphGNT exact-lemma loanword retention across all 115 sayings), clause-locked Pass-2 coverage & total-inversion polarity repair + monotone targeted polarity repair (`propose_polarity_repairs`, with synonym-mass verb/VBD recovery, polysemous secondary-sense retention, directional-adverb match-stealing guard, and polyptoton-safe repeat guards), and Koine morphological agreement rescoring + safe 1-edit repair (`KoineAgreementCritic` + neural `koine-lm` + empirical 3rd-declension/neuter-`-ος`/`-εύων` participle inflector). The published v4 report's critic counts are critic hits on that engine, not a claim of zero actual agreement errors. Weights under `data/mappings/model-v4/` are Git LFS. On the 41-verse NT holdout the committed historical report at `515c559` (#41) records ordered content lemma F1 **`0.6496`** (`Bag=0.7202`), ordered surface F1 **`0.5353`**, morph accuracy **`0.7508`**, chrF++ **`0.4766`**, BLEU-4 **`0.2428`**, and P.Oxy. convergent surviving-only ordered lemma F1 **`0.4603`** (`R=0.7250`, editorial ordered **`0.5824`**, bag **`0.6095`**, clear-ink char F1 **`0.7373`**, non-synoptic surviving-only ordered lemma F1 **`0.5954`** / clear-ink char F1 **`0.7712`**). Report: [`docs/benchmark-report-v4.md`](docs/benchmark-report-v4.md). Weight digests are not decoded-output parity.
- **`model-v5`** — 5-seed, 6-layer ensemble with explicit morph cues, compound decomposition, and pure-Coptic reverse back-translation. It uses the same inference implementation as the other tracks, with its own weights and config. The published run was fresh (`--no-reuse-aux --no-reuse-seeds`). Reproduce it with `uv run thomas model build-v5 --seeds 5 --epochs 26 --ft-epochs 6 --pretrain-epochs 6 --cov-loss-weight 0.50 --align-loss-weight 0.30 --use-patristic-bt --use-apop-denoise --no-use-v1-draft --bt-beam-size 3 --neg-imp-oversample 0.50 --explicit-morph-cues --decompose-compounds --max-len 384 --vocab-size 8000 --d-model 384 --layers 6 --lm-layers 6 --include-synoptic-thomas --no-reuse-aux --no-reuse-seeds`. Frozen weights stay under `data/mappings/model-v5/` (Git LFS, CC BY-SA 4.0). Current Thomas text is `data/generated/thomas-generated-v5.json` from #50 (`f740a41`). The #49 outputs remain in git history at `5a757ba`. On the 41-verse NT holdout the current report records ordered content lemma F1 **`0.6560`**, ordered surface F1 **`0.5663`**, morph accuracy **`0.7743`**, chrF++ **`0.4976`**, BLEU-4 **`0.2863`**. Those figures are an exposed comparison, not an untouched final test. Critic hits are separate from actual errors; residual examples are in the report. Report: [`docs/benchmark-report-v5.md`](docs/benchmark-report-v5.md). Deferred root-cause notes: [`docs/model-v5-follow-up.md`](docs/model-v5-follow-up.md).

## CLI Workflow

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+:

```bash
uv sync --locked

# One-time setup (downloads corpora/lexicons to data/downloads/ and builds local eflomal)
uv run thomas setup

# Build & validate normalized sources and zero-leakage NT splits
uv run thomas sources build
uv run thomas sources validate

# Train/freeze offline model-v1 (<1024 KiB shards under data/mappings/model-v1/)
uv run thomas model build

# Reconstruct Thomas (100% offline, deterministic)
uv run thomas reconstruct run --all
uv run thomas reconstruct run --saying thomas.2

# Run offline holdout & lacuna-aware P.Oxy. evaluation suite
uv run thomas eval run
```

`thomas reconstruct run`, `thomas reconstruct inspect`, and `thomas eval run` default to `--model v1`. `--model v2`, `--model v3`, `--model v4`, and `--model v5` select the neural tracks (`thomas reconstruct inspect --saying thomas.7 --model v4` displays per-morpheme alignments). `thomas model build-v2`, `thomas model build-v3`, `thomas model build-v4`, and `thomas model build-v5` train them. The committed neural weights remain Git LFS. `thomas model build-v5 --reuse-aux` and `--reuse-seeds` are disabled for this release and exit before writing any file.

Quality & zero-leakage checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
uv run python scripts/check_spdx_headers.py python/zetodos_thomas/*.py
```
