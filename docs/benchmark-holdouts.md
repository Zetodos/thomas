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
| [`data/evidence/fragment-clause-map.json`](../data/evidence/fragment-clause-map.json) | Evaluation-only span alignments (`FragmentClauseMap`) mapping Dilley Coptic morphemes to DCLP P.Oxy. 1/654/655 `FragmentWord` ranges (29 spans across 20 overlapping units; convergent vs `divergent_witness: true`) |
| [`data/evidence/divergences/greek-thomas-fragment-divergences-v1.json`](../data/evidence/divergences/greek-thomas-fragment-divergences-v1.json) | Documented structural/redactional divergences in P.Oxy. vs NHC II |
| [`data/evidence/omissions/john-8-pa-omission-fixture-v3.json`](../data/evidence/omissions/john-8-pa-omission-fixture-v3.json) | John 8:1–11 empty-Coptic omission fixture catalog |
| [`data/generated/eval-report-v1.json`](../data/generated/eval-report-v1.json) – `eval-report-v5.json` | Machine-readable NT holdout + lacuna-aware P.Oxy. evaluation reports across model tracks `v1`–`v5` |
| [`docs/benchmark-report.md`](benchmark-report.md) – [`benchmark-report-v5.md`](benchmark-report-v5.md) | Human-readable benchmark tables and side-by-side P.Oxy. comparisons across model tracks `v1`–`v5` |
| `zetodos_thomas.eval.oracle` / `eval.challenge_suite` / `eval.semantic_verifier` | Evaluation-only diagnostic suites: candidate oracle and 5-bucket error attribution, 46-probe development challenge suite, Tier 1 46-verse parallel-row-excluded OT × LXX diagnostic (Swete monolingual overlap excluded only for Tier 2), and 21-pair adversarial semantic-verifier audit (local outputs stay under gitignored `data/experiments/**`) |

## Exposed Comparisons vs. Blind Evaluation

The 41-verse NT holdout and 20-unit / 29-span P.Oxy. benchmark are **tracked exposed comparisons** across model iterations. `zetodos_thomas.eval.challenge_suite` also builds a Tier 1 set of 46 Sahidic OT × Swete LXX verses (Proverbs 30–31, Prayer of Manasses, and Sirach 3:24). Tier 1 excludes parallel rows whose ids or full normalized Greek strings sit in the v5/v4 OT train rows, the eflomal pairs, the NT split, or the v5 back-translation cache. Swete monolingual overlap is an exclusion only for Tier 2. Tier 1 remains a potentially monolingually exposed diagnostic. The 46-probe challenge suite is a development diagnostic.

## Strict Zero-Leakage Enforcements

Enforced automatically in code and CI (`tests/test_leakage_boundaries.py`, `tests/test_holdouts.py`, `tests/test_s4_promotion.py`):

1. **Fragment Blindness:** Sealed runtime packages `morphology`, `lexicon`, `align`, `reconstruct`, and `neural` may never import `eval` or `fragments`, and may never reference `greek-thomas-fragments`, `fragment-clause-map`, `dclp/`, or any gated corpus literal (`sahidica`, `ntaeg`, `bohairica`, `ud_coptic`, `coptic_scriptorium_mark`).
2. **NT Split & Synoptic Controls:** All 41 `holdout` verses and 51 `dev` verses are excluded from all training, alignment, tagger, retrieval-TM, and LM artifacts (`assert_clean_training_unit`). `model-v1` additionally scrubs `train` verses sharing a Greek 5-gram with `holdout`/`dev` Synoptic passages; neural `model-v3`–`model-v5` train on the canonical 7,782-verse NT `train` split with an opt-in `exclude_synoptic_thomas=True` ablation (`63` Synoptic Thomas parallels) and exact runtime masking inside `BilingualRetrievalIndex` (`retrieval-tm-*.json.gz`).
3. **Morphology & Tagger Holdouts:** `CopticAnalyzer` trains strictly on `sahidic.ot_TT.zip` + `CCL v1.2` (zero Thomas, holding out `Ruth` and `Jonah`). `KoineMorphTagger` (`morph-tagger-*.json.gz`) trains strictly on MorphGNT SBLGNT `train` (`7,782` verses) with 5-fold jackknifing.
4. **Decoder & S4 Selector Tuning:** `tune_weights_on_dev` (`model-v1`) and `S4CandidateSelector` (`data/mappings/model-v5/s4-selector.json`, 26-feature L2-regularized Pairwise Bradley-Terry fit via 5-fold contiguous-block CV) tune exclusively on the 51-verse NT `dev` partition. The five folds split John 3 and Luke 6 into contiguous blocks; they are not five independent passages. The fit does not read NT holdout, P.Oxy., Thomas, or the blind corpus.
5. **Lacuna Honesty:** Purely editorial `[lacuna]` restorations (`surviving_text == ""`) contribute zero gold lemma or character counts in `eval/benchmark.py`; truncated words (`is_truncated=True`) score only surviving letters.

Validation commands:

```bash
uv run thomas sources validate
uv run thomas eval run --model v5
uv run pytest tests/test_leakage_boundaries.py tests/test_holdouts.py tests/test_eval_lacuna.py tests/test_s4_promotion.py
```
