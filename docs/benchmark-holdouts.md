# Benchmark Holdouts and Zero-Leakage Policy

**Active split (`v1`):** Whole-chapter/passage NT partition over **Horner CopSahHorner × MorphGNT SBLGNT** (`nt-split-v1.json`: `7,782` `train` verses, `51` `dev` verses, `41` `holdout` verses), plus P.Oxy. 1 / 654 / 655 DCLP witness exclusions (`EVALUATION_WITNESS`).

- **Greek NT spine:** `morphgnt-sblgnt` (all 27 NT books, polytonic Koine, gold lemmas + 8-slot morphology).
- **Sahidic NT:** `copsahhorner`.
- **Omission fixtures:** [`data/evidence/omissions/john-8-pa-omission-fixture-v3.json`](../data/evidence/omissions/john-8-pa-omission-fixture-v3.json) (John 8:1–11 Pericope Adulterae excluded from training/scoring).
- **Gated corpora:** Wells `Sahidica`, `NTAEG`, `Bohairica`, and `UD_Coptic` are never downloaded or used.

## Canonical Evaluation & Split Artifacts

| Path | Role |
| --- | --- |
| [`data/training/splits/nt-split-v1.json`](../data/training/splits/nt-split-v1.json) | Authoritative whole-passage NT `train` / `dev` / `holdout` + evaluation-witness exclusions (`N=7874`: `train=7782`, `dev=51`, `holdout=41`) |
| [`data/training/splits/blind-eval-v6-v1.json`](../data/training/splits/blind-eval-v6-v1.json) | Pre-registered end-to-end zero-exposure blind evaluation split for `model-v6`+ (structural IDs, chapter/Swete ranges, manifest pins, and SHA-256 digests only — zero raw CC-BY-SA text): Tier A Sahidic OT × Swete LXX (`506` OT units / `533` Swete refs / `482` clean aligned verses across 5 whole books + 4 chapter blocks covering narrative, prophetic, liturgical, and wisdom genres) + Tier B Apophthegmata Patrum (`99` Greek-parallel-annotated `.tt` docs / `551` units) |
| [`data/evidence/fragment-clause-map.json`](../data/evidence/fragment-clause-map.json) | Evaluation-only span alignments (`FragmentClauseMap`) mapping Dilley Coptic morphemes to DCLP P.Oxy. 1/654/655 `FragmentWord` ranges (29 spans across 20 overlapping units; convergent vs `divergent_witness: true`) |
| [`data/evidence/divergences/greek-thomas-fragment-divergences-v1.json`](../data/evidence/divergences/greek-thomas-fragment-divergences-v1.json) | Documented structural/redactional divergences in P.Oxy. vs NHC II |
| [`data/evidence/omissions/john-8-pa-omission-fixture-v3.json`](../data/evidence/omissions/john-8-pa-omission-fixture-v3.json) | John 8:1–11 empty-Coptic omission fixture catalog |
| [`data/generated/eval-report-v1.json`](../data/generated/eval-report-v1.json) – `eval-report-v5.json` | Machine-readable NT holdout + lacuna-aware P.Oxy. evaluation reports across model tracks `v1`–`v5` |
| [`docs/benchmark-report.md`](benchmark-report.md) – [`benchmark-report-v5.md`](benchmark-report-v5.md) | Human-readable benchmark tables and side-by-side P.Oxy. comparisons across model tracks `v1`–`v5` |
| `zetodos_thomas.eval.oracle` / `eval.challenge_suite` / `eval.semantic_verifier` | Evaluation-only development diagnostics: candidate oracle & 5-bucket error attribution, 46-probe minimal-pair challenge suite, 46-verse parallel-row-excluded (potentially monolingually exposed) OT × LXX diagnostic (`Tier 1`, `n=46`), and 21-pair adversarial semantic-verifier audit (local outputs stay under gitignored `data/experiments/**`) |
| [`data/mappings/model-v5/s4-runtime-manifest.json`](../data/mappings/model-v5/s4-runtime-manifest.json) / [`s4-promotion-provenance.json`](../data/mappings/model-v5/s4-promotion-provenance.json) | Complete hash-verified S4 runtime bundle manifest (`model-v5-s4-v1`, 118 artifacts) and reproducible promotion/calibration provenance (`5-fold` contiguous-block CV + `2-fold` whole-passage sensitivity + live diagnostic digests) |

## Exposed Comparisons vs. Development Diagnostics

The 41-verse NT holdout and 20-unit / 29-span P.Oxy. benchmark are **tracked exposed comparisons** across model iterations, not untouched blind tests. Likewise, the 46-probe minimal-pair challenge suite and the 46-verse OT × LXX `Tier 1` set built by `zetodos_thomas.eval.challenge_suite` (Proverbs 30–31 [40 vv], Prayer of Manasses [5 vv], Sirach 3:24 [1 v]) are **development diagnostics, not untouched end-to-end blind tests**:

- `Tier 1` (`n=46`) excludes paired OT training rows seen by `model-v5`, `model-v4`, `eflomal`, and `retrieval-tm`, as well as exact `v5` back-translation Greek strings.
- However, **`44/46` Tier 1 Greek verses overlap `v5_swete_clean_bare`** (the monolingual Swete Greek text seen by `model-v5`'s 6L `koine-lm` and denoising pretraining; only `ot.Proverbs.31.28` and `ot.Proverbs.31.30` do not), `CopticAnalyzer` trains on Sahidic OT, and `model-v4` monolingual/BT and subspan overlaps are not excluded.
- Accordingly, `Tier 1` must be reported as a **46-verse parallel-row-excluded, potentially monolingually exposed OT × LXX diagnostic**, never as a cryptographically unseen end-to-end test.

## Locked End-to-End Zero-Exposure Blind Split (`blind-eval-v6-v1.json`)

For `model-v6` and later tracks, [`data/training/splits/blind-eval-v6-v1.json`](../data/training/splits/blind-eval-v6-v1.json) locks a pre-registered **zero-Coptic and zero-Greek exposure** holdout enforced across every training component (`CopticAnalyzer`, `CopticDependencyParser`, `GreekInflector`, `LexicalTranslationModel`, `BilingualTokenizer`, `KoineCausalLM`, span-denoising, reverse BT, seq2seq, `KoineMorphTagger`, `BilingualRetrievalIndex`, `IdiomAndValencyTable`, `KoineNgramLM`, `KoineAccentRestorer`, `knn_mt`, and `pbsmt`):

- **Tier A — Paired Sahidic OT × Swete LXX (`506` OT units / `533` raw Swete refs / `482` clean aligned pairs across all 4 genres, ~2.5% of OT):**
  - Whole books: `Ruth` (narrative), `Jonah` & `Habakkuk` (prophetic), `Song_of_Solomon` & `Prayer_of_Manasses` (liturgical; excludes `28.Odae.txt` as a whole file from monolingual Swete pools so Ode 4 [Hab 3], Ode 6 [Jonah 2], and Ode 8 [Manasses] cannot leak).
  - Contiguous chapter blocks: `Proverbs 30–31` (mapped to transposed Swete `29.Proverbia.txt` ch. 24 & 29), `Wisdom 7–9`, `Sirach 24`, and `Baruch 4–5`.
- **Tier B — Non-Biblical Monastic Reservation (`99` Apophthegmata Patrum `.tt` docs / `551` units):** All SCRIPTORIUM Apophthegmata sayings carrying Greek parallel pointers (`Greek_source` [90], `Greek_edition` [8], `Greek` [1]) are excluded from Coptic denoising and every `model-v6` stage.
- **Bidirectional Subspan Screening:** `resolve_blind_exclusion_policy` verifies all cryptographic counts and SHA-256 digests against local downloads and screens every training corpus with Greek bare 5-grams (`7,301` keys; drops only `0.33%` of NT train and `0.30%` of Apostolic Fathers), unified Coptic bound-group 5-grams (`7,684` keys), Coptic morpheme 8-grams, and Coptic content-lemma 5-grams.
- **Self-Contained `model-v6` Requirement:** `thomas model build-v6` requires a valid locked blind split, trains all auxiliary artifacts freshly inside `model-v6/` (forbidding `v1`/`v4`/`v5` aux reuse), and can be audited post-build via `verify_model_v6_zero_exposure`.

## Strict Zero-Leakage Enforcements

Enforced automatically in code and CI (`tests/test_leakage_boundaries.py`, `tests/test_holdouts.py`, `tests/test_s4_promotion.py`):

1. **Fragment Blindness:** Sealed runtime packages `morphology`, `lexicon`, `align`, `reconstruct`, and `neural` may never import `eval` or `fragments`, and may never reference `greek-thomas-fragments`, `fragment-clause-map`, `dclp/`, or any gated corpus literal (`sahidica`, `ntaeg`, `bohairica`, `ud_coptic`, `coptic_scriptorium_mark`).
2. **NT Split & Synoptic Controls:** All 41 `holdout` verses and 51 `dev` verses are excluded from all training, alignment, tagger, retrieval-TM, and LM artifacts (`assert_clean_training_unit`). `model-v1` additionally scrubs `train` verses sharing a Greek 5-gram with `holdout`/`dev` Synoptic passages; neural `model-v3`–`model-v5` train on the canonical 7,782-verse NT `train` split with an opt-in `exclude_synoptic_thomas=True` ablation (`63` Synoptic Thomas parallels) and exact runtime masking inside `BilingualRetrievalIndex` (`retrieval-tm-*.json.gz`).
3. **Morphology & Tagger Holdouts:** `CopticAnalyzer` trains strictly on `sahidic.ot_TT.zip` + `CCL v1.2` (zero Thomas, holding out `Ruth` and `Jonah`). `KoineMorphTagger` (`morph-tagger-*.json.gz`) trains strictly on MorphGNT SBLGNT `train` (`7,782` verses) with 5-fold jackknifing.
4. **Decoder & S4 Selector Tuning:** `tune_weights_on_dev` (`model-v1`) and `S4CandidateSelector` (`data/mappings/model-v5/s4-selector.json`, 26-feature L2-regularized Pairwise Bradley-Terry fit via 5-fold contiguous-block CV splitting NT Dev's 2 passages `luke.6` [30 vv] and `john.3` [21 vv], paired with 2-fold whole-passage held-out sensitivity recorded in `s4-promotion-provenance.json`) tune exclusively on the 51-verse NT `dev` partition — with zero access to NT holdout, P.Oxy., Thomas, or the OT × LXX diagnostic.
5. **Lacuna Honesty:** Purely editorial `[lacuna]` restorations (`surviving_text == ""`) contribute zero gold lemma or character counts in `eval/benchmark.py`; truncated words (`is_truncated=True`) score only surviving letters.

Validation commands:

```bash
uv run thomas sources validate
uv run thomas eval run --model v5
uv run pytest tests/test_leakage_boundaries.py tests/test_holdouts.py tests/test_blind_eval_v6.py tests/test_eval_lacuna.py tests/test_s4_promotion.py
```
