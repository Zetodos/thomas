# Benchmark Evaluation Report (`model-v5`)

Exposed development comparison of the published `model-v5` weights under the unified inference engine and promoted zero-retrain **S4** offline selector (`model-v5-s4-v1`, superseding `#51`). The scores below are this live strict decode. They are **not** an untouched final test.

## What downstream should read

This decode is the current `model-v5` engine (`--s4-mode strict`, verified complete against `data/mappings/model-v5/s4-runtime-manifest.json`), not a side experiment. These are the files to consume:

- `data/generated/thomas-generated-v5.json` (`726,984` bytes, `4,088` tokens)
- `data/generated/eval-report-v5.json`
- `docs/benchmark-report-v5.md`
- `data/mappings/model-v5/s4-runtime-manifest.json` (`model-v5-s4-v1`, 118 hash-verified artifacts across `model-v5`, sharded `morph-tagger`/`retrieval-tm`, `model-v1` aux, and `model-v4` aux)
- `data/mappings/model-v5/s4-promotion-provenance.json` (reproduction commands, input/output SHA-256 digests, 5-block CV & 2-passage sensitivity, live Challenge & Tier 1 diagnostics)

The `#49` outputs remain in git history at `5a757ba` and the `#50` outputs remain at `f740a41`. They are not a second live copy.

Reproduce from the repo root after `uv run thomas setup` and `git lfs pull`:

```bash
uv run python -m zetodos_thomas.experiments.bakeoff.promote_s4 --device cpu --rebuild-dev-pool
uv run thomas reconstruct run --model v5 --s4-mode strict --all --out data/generated/thomas-generated-v5.json
uv run thomas eval run --model v5 --s4-mode strict --report-out data/generated/eval-report-v5.json --doc-out docs/benchmark-report-v5.md
```

The committed markdown keeps the disclosure below. The eval command's generated draft uses a shorter boilerplate header; preserve this disclosure when updating the committed report.

## Exclusion policy and what was already inspected

Training rows exclude the 41 NT holdout verses and the 51 NT dev verses. Dev verses are not gradient-training rows. They are used for validation and checkpoint selection (reverse dev pairs, Koine LM dev text, forward and fine-tune dev pairs, and the choice between the joint and fine-tuned checkpoints), for tuning `model-v5` base rerank weights, and for fitting the 26-feature Pairwise Bradley-Terry S4 selector (`s4-selector.json`, `reg_c=0.003`, strictly on NT `dev`'s 51 verses across `luke.6` [30 vv] and `john.3` [21 vv]: 5-fold contiguous-block CV `J=0.628982`, verified by 2-fold whole-passage held-out sensitivity `J=0.629944`). Gospel of Thomas and P.Oxy. rows are not training rows. The evaluator does not load CCL XML. There is no curated Thomas idiom list and no CCL manual fallback in the frozen lexicon.

That row exclusion is **not** blind evaluation. The v5 analyzer, lexicon, gloss, decoder, and S4 promotion choices were made after inspecting NT dev, NT holdout, P.Oxy., all 115 Thomas outputs, the 46-probe challenge suite, and the 46-verse OT × LXX Tier 1 diagnostic. Full canonical NT train (`7,782` verses) still contains Thomas parallels (`excluded_synoptic_thomas_count` for this run is `0`; `retrieval-tm` supports exact runtime masking via `exclude_synoptic_thomas=True`). The patristic filter drops Greek sentences that share an excluded-NT 5-gram; it does not prove that every auxiliary corpus is free of overlap. Back-translation filtering is a heuristic, not a guarantee that every synthetic sentence is faithful.

No later model may treat this NT holdout, these P.Oxy. spans, these Thomas outputs, the 46-probe challenge suite, or the 46-verse OT × LXX diagnostic as an untouched blind test. A genuinely untouched end-to-end evaluation set does not exist yet. Do not read the tables below as a locked generalization claim.

## Comparison vs. `#49` (`5a757ba`) and `#50` (`f740a41`)

All metrics below compare the actual committed `data/generated/eval-report-v5.json` artifacts at `5a757ba` (`#49`), `f740a41` (`#50`), and the live strict `model-v5-s4-v1` unified-engine bundle on this branch:

| Benchmark / Metric | `#49` (`5a757ba`) | `#50` (`f740a41`) | Promoted S4 (`model-v5-s4-v1`) | Delta vs `#50` |
| --- | ---: | ---: | ---: | ---: |
| **NT Holdout (41, exposed) — Ord Content Lemma F1** | 0.6585 | 0.6560 | **0.6733** | +0.0173 |
| NT Holdout — Bag Content Lemma F1 | 0.7248 | 0.7201 | **0.7354** | +0.0153 |
| NT Holdout — Ord Inflected Surface F1 | 0.5663 | 0.5663 | **0.5702** | +0.0039 |
| NT Holdout — Morph Accuracy (matched lemmas) | 0.7750 | 0.7743 | **0.7741** | -0.0002 |
| NT Holdout — chrF++ | 0.5002 | 0.4976 | **0.5055** | +0.0079 |
| NT Holdout — BLEU-4 | 0.2844 | 0.2863 | **0.2907** | +0.0044 |
| **P.Oxy. Convergent (23sp, exposed) — Surv.-Only Ord Lem F1** | 0.4677 | 0.4706 | **0.4783** | +0.0077 |
| P.Oxy. Convergent — Editorial Ord Lem F1 | 0.6041 | 0.6059 | **0.6097** | +0.0038 |
| P.Oxy. Convergent — Clear Ink Char F1 (Itacism) | 0.7361 | 0.7352 | **0.7340** | -0.0012 |
| **P.Oxy. Non-Synoptic (7sp, exposed) — Surv.-Only Ord Lem F1** | 0.5512 | 0.5581 | **0.5760** | +0.0179 |
| **P.Oxy. Overall (29sp, exposed) — Surv.-Only Ord Lem F1** | 0.4407 | 0.4471 | **0.4499** | +0.0028 |
| P.Oxy. Aligned Loanword Retention (unrestored, n=11) | 0.9091 (10/11) | 0.9091 (10/11) | **0.9091 (10/11)** | +0.0000 |

Aligned loanword retention is 10 of 11 unrestored P.Oxy. witness matches (6 of 6 non-synoptic, 4 of 5 synoptic). It is not a score over the 115 Thomas sayings.

## Additional Development Diagnostics & Residual Errors

- **46-Probe Challenge Suite (development diagnostic, NOT blind):** Live strict `model-v5-s4-v1` passes **`43/46` (`93.48%`, pair pass `95.34%`)** — `8/8` role swaps, `6/6` hallucination/omission, `8/8` morph contrasts, `8/8` polarity, `7/8` proper-name case, `6/8` polysemy. **3 residual failures:** `pn_james_mary_parity` (`καί Ἰάκωβον εἶδεν Μαρίαν`), `sense_he_fall_pit` (`καί εὗρεν εἰς βόθυνον`), and `sense_poh_reach` (`καί ἐσχίσθη εἰς τήν πόλιν`).
- **46-Verse OT × LXX Tier 1 Diagnostic (parallel-row-excluded, potentially monolingually exposed):** `40` Proverbs + `5` Prayer of Manasses + `1` Sirach (`46` verses excluded from `v5`/`v4`/`eflomal` paired OT rows and `v5` BT exact Greek strings; **`44/46` Greek strings overlap `v5_swete_clean_bare`** used by `v5` 6L `koine-lm` and denoising pretraining, `CopticAnalyzer` sees Sahidic OT, and `v4` monolingual/BT and subspan overlaps are not excluded). Live strict `model-v5-s4-v1` scores **`0.4333`** Ord Content Lemma F1 (`Bag=0.4758`, `Surf=0.2972`, `Morph=0.6720`, `chrF++=0.2914`, `BLEU-4=0.0820`; Liturgical `n=5`: `0.6316`, Wisdom `n=41`: `0.4146`; predictions SHA-256 `1176cdb5...` in `s4-promotion-provenance.json`).
- **Thomas 115 Proper-Name Regression Fix & Known Residual Errors:** Fixing the `#50` proper-name constraint bug restored `Ἰησοῦς=99`, `Ἰησοῦ=4`, `Ἰησοῦν=2` (total `105`, vs `#50`'s `30`/`89`/`16` = `135`; `Σίμων=2`, `Σαλώμη=1`). Aggregate name counts verify that regression fix only and do **not** prove full source parity. Substantial semantic and grammatical errors remain in the committed 115-saying output and will require a future `model-v6` retrain, including:
  - `thomas.0`: drops `ⲉⲧ ⲟⲛϩ` ("the living [Jesus]") and outputs dative `αὐτοῖς` instead of accusative `αὐτά` (`... ἅ εἶπεν Ἰησοῦς καί ἔγραψεν αὐτοῖς Δίδυμος Ἰούδας Θωμᾶς`).
  - `thomas.7`: wrong relative-pronoun case/role assignment (`... μακάριος ὁ λέων ὅς φάγεται ἄνθρωπος ... ὁ ἄνθρωπος ὅς φάγεται ...`).
  - `thomas.96`: static-gloss homograph error on `ⲛⲟⲉⲓⲕ` (`μοιχούς μεγάλους` "great adulterers" instead of `ἄρτους μεγάλους` "large loaves", and `φρέατος` instead of `ἀλεύρου`).
  - `thomas.111`: mistranslates `ⲙⲟⲩ` ("death") as `πρόσωπον` (`οὐ ὄψεται πρόσωπον`), plus `περιποιήσονται` for `ϭⲱⲗ`.

Runtime inference bundle: `model-v5-s4-v1` (`mode=strict`, `active=True`, `verified_complete=True`, `degraded=False`, `generators=['v5_beam8', 'v4_beam', 'v5_sense_branch', 'v5_per_seed', 'v5_eps_sample']`, manifest SHA-256 `cfe01ab464be9504a29834564074ca67e8ee12c209af612a5f5e3cd9539a504d`).

## 1. Intact NT Gospel Holdout Split (`41 verses`)

### 1a. Primary Order-Preserving & Surface Metrics

| Metric | Score | Notes |
| --- | ---: | --- |
| Verse Count | 41 | Excluded from train, LM & dev |
| Non-Empty Greek Coverage | 1.0000 | Zero-null guarantee |
| **Ordered Content Lemma F1 (sequence LCS)** | **0.6733** | Primary order-preserving lemma metric (`{N-, V-, A-, D-}`) |
| Ordered Content Lemma Precision (LCS) | 0.6843 | Penalizes extra/duplicate lemmas |
| Ordered Content Lemma Recall (LCS) | 0.6626 | Order-preserving gold coverage |
| **Ordered Inflected Surface F1 (sequence LCS)** | **0.5702** | Order- & accent-preserving surface forms |
| Morph Accuracy (matched lemmas) | 0.7741 | Case/Num or Mood/Pers/Num |
| **chrF++ (beta=2)** | **0.5055** | Char 1-6 + word 1-2 |
| BLEU-4 (smoothed) | 0.2907 | Corpus normalized surface |
| Content Length Ratio (pred/gold) | 0.9682 | Target ≈ 1.00 (flags under-/over-translation) |
| Under-Translated Verses (<75% gold content) | 2 / 41 | Completeness gate (target: 0) |

### 1b. Secondary Order-Blind Multiset Diagnostics

| Metric | Score | Notes |
| --- | ---: | --- |
| Content Lemma F1 (unordered multiset) | 0.7354 | P=0.7475, R=0.7237 |
| All-Token Lemma F1 (unordered multiset) | 0.7478 | Articles, prepositions, particles |
| Inflected Surface F1 (unordered multiset) | 0.6124 | Accent-preserving unordered bag |

## 2. Span-Aligned, Lacuna-Aware P.Oxy. 1 / 654 / 655 (`20 units`)

### 2a. Primary — Strictly Unrestored Surviving-Only Ink (Zero `[...]` Restorations)

| Stratum | Spans | Units | Unrest. Words | **Surv.-Only Ordered Lemma F1 (LCS)** | Surv.-Only Ordered P / R | Clear Ink Char F1 (Itacism, n) | Unclear Ink Char F1 (Itacism, n) | All Surv. Char F1 (Exact / Itacism) | Aligned Loanword Retention *(unrestored, CCL-assisted decode)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 19 | 232 | **0.4783** | 0.3548 / 0.7333 | 0.7340 (292) | 0.6905 (20) | 0.7227 / 0.7315 | 0.9091 (11) |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 6 | 97 | 0.5760 | 0.5000 / 0.6792 | 0.7465 (103) | 0.5882 (3) | 0.7352 / 0.7441 | 1.0000 (6) |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 13 | 135 | 0.4280 | 0.2955 / 0.7761 | 0.7271 (189) | 0.7164 (17) | 0.7159 / 0.7247 | 0.8000 (5) |
| Divergent / Redactional | 6 | 5 | 30 | 0.1951 | 0.1429 / 0.3077 | 0.3729 (40) | 0.2927 (16) | 0.3231 / 0.3412 | n/a (0) |
| **Overall** | 29 | 20 | 262 | **0.4499** | 0.3333 / 0.6917 | 0.7046 (332) | 0.5600 (36) | 0.6852 / 0.6953 | 0.9091 (11) |

> **Methodology notes:** Unrestored words exclude all `[...]` restorations and truncated words (`is_truncated=False`, `restored_text == ""`); surviving-only precision is a conservative lower bound because predicted words falling into papyrus lacunae cannot match intact ink. Clear (`has_unclear=False`) and Unclear (`has_unclear=True`) ink strata score only surviving papyrus letters (`w.surviving_text`) via monotone character LCS. Aligned Loanword Retention matches Dilley `lang="Greek"` content morphemes directly against intact unrestored P.Oxy. words via script-stem fold (zero CCL XML in evaluator) and requires the exact gold lemma on the predicted token aligned to `m.seq` (`m.seq in t.coptic_seqs`); decoders themselves use manifest-verified CCL/DDGLC XML at decode time.

### 2b. Secondary Diagnostic — Editorial-Assisted Surviving Spans & Unordered Multisets

| Stratum | Spans | Surv. Words | Surv.-Only Multiset F1 / R | Editorial Ordered Lemma F1 (LCS) | Editorial Multiset P / R / F1 | Top-3 Editorial Recall | 3g Recall (Itacism) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 312 | 0.4891 / 0.7500 | 0.6097 | 0.5524 / 0.7405 / 0.6328 | 0.7838 | 0.6102 |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 106 | 0.5760 / 0.6792 | 0.6165 | 0.5694 / 0.6721 / 0.6165 | 0.7541 | 0.6080 |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 206 | 0.4444 / 0.8060 | 0.6067 | 0.5455 / 0.7742 / 0.6400 | 0.7984 | 0.6114 |
| Divergent / Redactional | 6 | 56 | 0.2439 / 0.3846 | 0.1852 | 0.1786 / 0.1923 / 0.1852 | 0.2308 | 0.2712 |
| **Overall** | 29 | 368 | 0.4645 / 0.7143 | 0.5626 | 0.5145 / 0.6730 / 0.5832 | 0.7156 | 0.5773 |

## 3. Side-by-Side Comparison on Key P.Oxy. Convergent Spans (Surviving Ink Only)

| Span | Coptic (Dilley) | Attested Surviving Ink (Unrestored) | Generated Category C Koine | Itacism Char F1 |
| --- | --- | --- | --- | ---: |
| `thomas.0.poxy654.a` | ⲛⲁⲓ ⲛⲉ ⲛ ϣⲁϫⲉ ⲉⲧ ϩⲏⲡ ⲉⲛⲧ ⲁ ⲓⲏⲥⲟⲩⲥ ⲉⲧ ⲟⲛϩ ϫⲟⲟ ⲩ ⲁⲩⲱ ⲁ ϥ ⲥϩⲁⲓ ⲥⲟⲩ ⲛϭⲓ ⲇⲓⲇⲩⲙⲟⲥ ⲓⲟⲩⲇⲁⲥ ⲑⲱⲙⲁⲥ | οὗτοι οἱ οἱ λόγοι οἱ λησεν Ἰης ὁ ζῶν κ καὶ Θωμᾶ | ταῦτα τά ῥήματα τά κρυπτά ἅ εἶπεν Ἰησοῦς καί ἔγραψεν αὐτοῖς Δίδυμος Ἰούδας Θωμᾶς | 0.481 |
| `thomas.1.poxy654.a` | ⲁⲩⲱ ⲡⲉϫⲁ ϥ ϫⲉ ⲡ ⲉⲧ ⲛⲁ ϩⲉ ⲉ ⲧ ϩⲉⲣⲙⲏⲛⲉⲓⲁ ⲛ ⲛⲉⲓ ϣⲁϫⲉ ϥ ⲛⲁ ϫⲓϯⲡⲉ ⲁⲛ ⲙ ⲡ ⲙⲟⲩ · | καὶ εἶπεν αν τῶν λόγων τούτ οὐ μὴ γεύσηται | καί εἶπεν ὅς εὕρῃ τήν ἑρμηνείαν τῶν λόγων τούτων οὐ μή γεύσηται θανάτου | 0.967 |
| `thomas.2.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣⲧⲣⲉ ϥ ⲗⲟ ⲛϭⲓ ⲡ ⲉⲧ ϣⲓⲛⲉ ⲉ ϥ ϣⲓⲛⲉ ϣⲁⲛⲧⲉ ϥ ϭⲓⲛⲉ ⲁⲩⲱ ϩⲟⲧⲁⲛ ⲉϥϣⲁⲛ ϭⲓⲛⲉ | μὴ παυσάσθω ὁ ζη εὕρη καὶ ὅταν εὕρῃ | εἶπεν δέ ὁ Ἰησοῦς μή παυσάτω ὁ ζητῶν ἕως οὗ εὕρῃ καί ὅταν εὑρίσκῃ | 0.893 |
| `thomas.3.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ⲛϭⲓ ⲛ ⲉⲧ ⲥⲱⲕ ϩⲏⲧ ⲧⲏⲩⲧⲛ ϫⲉ ⲉⲓⲥ ϩⲏⲏⲧⲉ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ϩⲛ ⲧ ⲡⲉ ⲉⲓⲉ ⲛ ϩⲁⲗⲏⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ ⲛⲧⲉ ⲧ ⲡⲉ | λέγει Ἰ οἱ ἕλκοντες ἡμᾶς ἡ βασιλεία ἐν οὐρα τὰ πετεινὰ τοῦ οὐρ | καί εἶπεν αὐτοῖς ὁ Ἰησοῦς ἐάν εἴπωσιν ὑμῖν οἱ ἕλκοντες ὅτι ἡ βασιλεία ἐν οὐρανῷ ἐστίν καί τά πετεινά προάγει ὑμᾶς καί οὐρανός | 0.841 |
| `thomas.3.poxy654.b` | ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ϫⲉ ⲥ ϩⲛ ⲧ ⲑⲁⲗⲁⲥⲥⲁ ⲉⲓⲉ ⲛ ⲧⲃⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ | τι ὑπὸ τὴν γήν ἐστ οἱ ἰχθύες τῆς θαλά τες ὑμᾶς | ὁ ἐάν εἴπωσιν ὑμῖν ἐν τῇ θαλάσσῃ καί τά ἰχθύα προάγει ὑμᾶς | 0.567 |
| `thomas.3.poxy654.c` | ⲁⲗⲗⲁ ⲧ ⲙⲛⲧⲣⲣⲟ ⲥ ⲙ ⲡⲉⲧⲛ ϩⲟⲩⲛ ⲁⲩⲱ ⲥ ⲙ ⲡⲉⲧⲛ ⲃⲟⲗ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲧⲟⲧⲉ ⲥⲉ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲛⲉ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ⲉⲓⲙⲉ ϫⲉ ⲛⲧⲱⲧⲛ ⲡⲉ ⲛ ϣⲏⲣⲉ ⲛ ⲡ ⲉⲓⲱⲧ ⲉⲧ ⲟⲛϩ ⲉϣⲱⲡⲉ ⲇⲉ ⲧⲉⲧⲛ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲁⲛ ⲉⲓⲉ ⲧⲉⲧⲛ ϣⲟⲟⲡ ϩⲛ ⲟⲩ ⲙⲛⲧϩⲏⲕⲉ ⲁⲩⲱ ⲛⲧⲱⲧⲛ ⲡⲉ ⲧ ⲙⲛⲧϩⲏⲕⲉ | καὶ ἡ βασ ἐντὸς ὑμῶν γνῷ ταύτην εὑρή ἑαυτοὺς γνώσεσθαι ἐστε ὑμεῖς τοῦ πατρὸς τοῦ ζ γνώσθε ἑαυτοὺς ἐν καὶ ὑμεῖς ἐστε ἡ πτ | ἀλλά ἡ βασιλεία τοῦ ἔσω ὑμῶν καί ὅταν εἰδῆτε τότε γνώσεσθε καί γνώσεσθε ὅτι ὑμεῖς ἐστέ υἱοί τοῦ πατρός τοῦ ζῶντος ἐάν δέ μή εἰδῆτε ἐν πτωχείᾳ ἐστέ καί ὑμεῖς ἐστέ ἡ πτωχεία | 0.737 |
| `thomas.4.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϥ ⲛⲁ ϫⲛⲁⲩ ⲁⲛ ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲛ ϩⲗⲗⲟ ϩⲛ ⲛⲉϥ ϩⲟⲟⲩ ⲉ ϫⲛⲉ ⲟⲩ ⲕⲟⲩⲓ ⲛ ϣⲏⲣⲉ ϣⲏⲙ ⲉ ϥ ϩⲛ ⲥⲁϣϥ̅ ⲛ ϩⲟⲟⲩ ⲉⲧⲃⲉ ⲡ ⲧⲟⲡⲟⲥ ⲙ ⲡ ⲱⲛϩ ⲁⲩⲱ ϥ ⲛⲁ ⲱⲛϩ ϫⲉ ⲟⲩⲛ ϩⲁϩ ⲛ ϣⲟⲣⲡ ⲛⲁ ⲣϩⲁⲉ ⲁⲩⲱ ⲛ ⲥⲉ ϣⲱⲡⲉ ⲟⲩⲁ ⲟⲩⲱⲧ | οὐκ ἀποκνήσει ἄνθ ρῶν ἐπερωτῆσε πα ρῶν περὶ τοῦ τόπου τ σετε ὃτι πολλοὶ ἔσονται οἱ ἔσχατοι πρῶτοι καὶ σιν | καί εἶπεν ὁ Ἰησοῦς οὐ δύνῃ ἄνθρωπος πρεσβύτης ἐν ταῖς ἡμέραις αὐτοῦ ἐπερωτῆσαι ὀλίγον ἐπί ἑπτά ἡμέρας διά τόν τόπον τῆς ζωῆς καί ζήσεται ὅτι πολλοί ἔσονται πρῶτοι ἔσχατοι καί ἔσονται εἷς | 0.711 |
| `thomas.5.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲥⲟⲩⲱⲛ ⲡ ⲉⲧ ⲙ ⲡ ⲙⲧⲟ ⲙ ⲡⲉⲕ ϩⲟ ⲉⲃⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ϩⲏⲡ ⲉⲣⲟ ⲕ ϥ ⲛⲁ ϭⲱⲗⲡ ⲉⲃⲟⲗ ⲛⲁ ⲕ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰης γ θεν τῆς ὄψεώς σου καὶ ἀπό σου ἀποκαλυφήσετ τιν κρυπτὸν ὃ οὐ φαν | καί εἶπεν ὁ Ἰησοῦς ἔγνωκεν σε ἐνώπιον τοῦ προσώπου σου καί ὁ κρυπτός σου ἀποκαλυφθήσεται σοι οὐδέν γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.706 |
| `thomas.6.poxy654.a` | ⲁ ⲩ ϫⲛⲟⲩ ϥ ⲛϭⲓ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ⲡⲉϫⲁ ⲩ ⲛⲁ ϥ ϫⲉ ⲕ ⲟⲩⲱϣ ⲉ ⲧⲣ ⲛ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲁⲩⲱ ⲁϣ ⲧⲉ ⲧ ϩⲉ ⲉ ⲛ ⲛⲁ ϣⲗⲏⲗ ⲉ ⲛ ⲛⲁ ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ ⲁⲩⲱ ⲉ ⲛ ⲛⲁ ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ ⲉ ⲟⲩ ⲛ ϭⲓⲛⲟⲩⲱⲙ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙⲡⲣ ϫⲓϭⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ⲉⲧⲙ ⲙⲟⲥⲧⲉ ⲙⲙⲟ ϥ ⲙⲡⲣ ⲁⲁ ϥ ϫⲉ ⲥⲉ ϭⲟⲗⲡ ⲧⲏⲣ ⲟⲩ ⲉⲃⲟⲗ ⲙ ⲡⲉ ⲙⲧⲟ ⲉⲃⲟⲗ ⲛ ⲧ ⲡⲉ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ · ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | ετάζουσιν αὐτὸν οἱ γ πῶς νηστεύ εθα καὶ πῶς ὶ τί παρατηρή ν λέγει Ἰης εῖται μὴ ποιεῖ ῆς ἀληθίας ἀν ν ἀοκεκ | καί ἐπηρώτησαν αὐτόν οἱ μαθηταί αὐτοῦ καί εἶπαν αὐτῷ θέλεις νηστεῦσαι καί πῶς προσεύξωμαι καί δοθῆναι ἐλεημοσύνην καί παρατηροῦμεν τά βρώματα καί εἶπεν ὁ Ἰησοῦς μή ψεύδεσθε καί ὁ μισῶν αὐτόν μή ποιήσητε ὅτι πάντες ἀποκαλυφθῆναι ἐνώπιον τοῦ οὐρανοῦ οὐ γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.592 |
| `thomas.7.poxy654.a` | ⲟⲩ ⲙⲁⲕⲁⲣⲓⲟⲥ ⲡⲉ ⲡ ⲙⲟⲩⲓ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲣⲱⲙⲉ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲛⲧⲉ ⲡ ⲙⲟⲩⲓ ϣⲱⲡⲉ ⲛ ⲣⲱⲙⲉ ⲁⲩⲱ ϥ ⲃⲏⲧ · ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲙⲟⲩⲓ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲡ ⲙⲟⲩⲓ ⲛⲁ ϣⲱⲡⲉ ⲣ ⲣⲱⲙⲉ | άρι ἐστιν ων ἔστ | μακάριος ὁ λέων ὅς φάγεται ἄνθρωπος καί ἔσται ὁ λέων ἄνθρωπος καί ἀνάθεμα ὁ ἄνθρωπος ὅς φάγεται καί ὁ λέων ἔσται τοῖς ἀνθρώποις | 0.667 |
| `thomas.26.poxy1.a` | ⲧⲟⲧⲉ ⲕ ⲛⲁ ⲛⲁⲩ ⲉⲃⲟⲗ ⲉ ⲛⲟⲩϫⲉ ⲙ ⲡ ϫⲏ ⲉⲃⲟⲗ ϩⲙ ⲡ ⲃⲁⲗ ⲙ ⲡⲉⲕ ⲥⲟⲛ | καὶ τότε διαβλέψεις ἐκβαλεῖν τὸ κάρφος τὸ ἐν τῷ ὀφθαλμῷ τοῦ ἀδελφοῦ σου | σου τότε ὄψῃ ἐκβαλεῖν τό κάρφος ἐκ τοῦ ὀφθαλμοῦ τοῦ ἀδελφοῦ σου | 0.846 |
| `thomas.27.poxy1.a` | ⲉⲧⲉⲧⲛϣⲁⲛ ⲧⲙ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲉ ⲡ ⲕⲟⲥⲙⲟⲥ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ⲉ ⲧⲉⲧⲛ ⲧⲙ ⲉⲓⲣⲉ ⲙ ⲡ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛⲧⲉⲧⲛ ⲛⲁ ⲛⲁⲩ ⲁⲛ ⲉ ⲡ ⲉⲓⲱⲧ | ἐὰν μὴ νηστεύσηται τὸν κόσμον οὐ μὴ εὕρηται τὴν βασιλείαν τοῦ θῦ καὶ ἐὰν μὴ σαββατίσητε τὸ σάββατον οὐκ ὄψεσθε το πρα | ἐάν μή νηστεύητε εἰς τόν κόσμον οὐ εὑρήσετε τήν βασιλείαν τοῦ σαββάτου μή ποιεῖν τό σάββατον οὐ ὄψεσθε τόν πατέρα | 0.873 |
| `thomas.28.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲁ ⲓ ⲱϩⲉ ⲉ ⲣⲁⲧ ϩⲛ ⲧ ⲙⲏⲧⲉ ⲙ ⲡ ⲕⲟⲥⲙⲟⲥ ⲁⲩⲱ ⲁ ⲓ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲩ ϩⲛ ⲥⲁⲣⲝ ⲁ ⲓ ϩⲉ ⲉⲣⲟ ⲟⲩ ⲧⲏⲣ ⲟⲩ ⲉ ⲩ ⲧⲁϩⲉ ⲙ ⲡⲓ ϩⲉ ⲉⲣⲉ ⲗⲁⲁⲩ ⲛϩⲏⲧ ⲟⲩ ⲉ ϥ ⲟⲃⲉ ⲁⲩⲱ ⲁ ⲧⲁ ⲯⲩⲭⲏ ϯⲧⲕⲁⲥ ⲉϫⲛ ⲛ ϣⲏⲣⲉ ⲛ ⲛ ⲣⲱⲙⲉ ϫⲉ ϩⲉⲛ ⲃⲗⲗⲉⲉⲩ ⲉ ⲛⲉ ϩⲙ ⲡⲉⲩ ϩⲏⲧ ⲁⲩⲱ ⲥⲉ ⲛⲁⲩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰς ἔτην ἐν μέσῳ τοῦ κόσμου καὶ ἐν σαρκὶ ὤφθην αὐτοῖς καὶ εὗρον πάντας μεθύοντας καὶ οὐδένα εὗρον δειψῶτα ἐν αὐτοῖς καὶ πονεῖ ἡ ψυχή μου ἐπὶ τοῖς υἱοῖς τῶν ἀνων ὅτι τυφλοί εἰσιν τῇ καρδίᾳ αὐτῶ | καί εἶπεν ὁ Ἰησοῦς στῆθι ἐν μέσῳ τοῦ κόσμου καί ἐγνώρισα αὐτοῖς ἐν σαρκί καί εὗρον πάντας μεθύοντας ἐν αὐτοῖς μηδέν διψῶντα καί ἡ ψυχή μου ἐπί τούς υἱούς τῶν ἀνθρώπων ὅτι τυφλοί εἰσίν ἐν τῇ καρδίᾳ αὐτῶν καί οὐ βλέπουσιν | 0.821 |
| `thomas.77.poxy1.a` | ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲉⲣⲟ ⲓ ⲙⲙⲁⲩ | ἔγειον τὸν λίθο κἀκεῖ εὑρήσεις με | ἀρῶ τόν λίθον καί εὑρήσετε με ἐκεῖ | 0.615 |
| `thomas.77.poxy1.b` | ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ | σχίσον τὸ ξύλον κἀγὼ ἐκεῖ εἰμι | ἐμέ ἐσχίσθη τό ξύλον ἐγώ ἐκεῖ | 0.744 |
| `thomas.31.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲛ ⲡⲣⲟⲫⲏⲧⲏⲥ ϣⲏⲡ · ϩⲙ ⲡⲉϥ ϯⲙⲉ ⲙⲉⲣⲉ ⲥⲟⲓⲛ ⲣⲑⲉⲣⲁⲡⲉⲩⲉ ⲛ ⲛ ⲉⲧ ⲥⲟⲟⲩⲛ ⲙⲙⲟ ϥ | λέγει Ἰς οὐκ ἔστιν δεκτὸς προφήτης ἐν τῇ πρίδι αὐτῦ οὐδὲ ἰατρὸς ποιεῖ θεραπείας εἰς τοὺς γεινώσκοντας αὐτό | εἶπεν δέ Ἰησοῦς καί προφήτης δεκτός ἐν τῇ πατρίδι αὐτοῦ ἰατρός θεραπεύει τούς γνωστούς αὐτοῦ | 0.667 |
| `thomas.32.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲟⲩ ⲡⲟⲗⲓⲥ ⲉ ⲩ ⲕⲱⲧ ⲙⲙⲟ ⲥ ϩⲓϫⲛ ⲟⲩ ⲧⲟⲟⲩ ⲉ ϥ ϫⲟⲥⲉ ⲉ ⲥ ⲧⲁϫⲣⲏⲩ ⲙⲛ ϭⲟⲙ ⲛ ⲥ ϩⲉ ⲟⲩⲇⲉ ⲥ ⲛⲁ ϣ ϩⲱⲡ ⲟⲛ | λέγει Ἰς πόλις οἰκοδομημένη ἐπ’ ἄκρον ρους ὑψηλοῦς καὶ ἐστηριγμένη οὔτε πεεῖν δύναται οὔτε κρυῆναι | καί εἶπεν ὁ Ἰησοῦς πόλις οἰκοδομουμένη ἐπί ὄρος ὑψηλόν καί ἰσχύει καί οὐ δύναται κρυβῆναι ἔτι | 0.656 |
| `thomas.33.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲡ ⲉⲧ ⲕ ⲛⲁ ⲥⲱⲧⲙ ⲉⲣⲟ ϥ ϩⲙ ⲡⲉⲕ ⲙⲁⲁϫⲉ ϩⲙ ⲡ ⲕⲉ ⲙⲁⲁϫⲉ | λέγει Ἰς ἀκούεις ς ὸ ίον σου | εἶπεν δέ ὁ Ἰησοῦς ὅς ἀκούσῃ αὐτοῦ ἐν τῷ ὠτίῳ τῷ ὠτίῳ | 0.529 |
| `thomas.36.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣ ϥⲓⲣⲟⲟⲩϣ ϫⲓⲛ ϩⲧⲟⲟⲩⲉ ϣⲁ ⲣⲟⲩϩⲉ ⲁⲩⲱ ϫⲓⲛ ϩⲓⲣⲟⲩϩⲉ ϣⲁ ϩⲧⲟⲟⲩⲉ | πρωὶ ε ἀ ἑσπ ωὶ | καί εἶπεν ὁ Ἰησοῦς μή μεριμνᾶτε ἀπό πρωί ἕως ἑσπέρας καί ἀπό ἑσπέρας ἕως πρωί | 0.909 |
| `thomas.36.poxy655.c` | ϫⲉ ⲟⲩ ⲡ ⲉⲧ ⲉⲧⲛ ⲛⲁ ⲧⲁⲁ ϥ ϩⲓⲱⲧ ⲧⲏⲩⲧⲛ | τῇ στ ί νδύ | τί ἐνδύσησθε | 0.615 |
| `thomas.37.poxy655.a` | ⲡⲉϫⲉ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ϫⲉ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲕ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲛ ⲁⲩⲱ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲛ ⲛⲁ ⲛⲁⲩ ⲉⲣⲟ ⲕ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲕⲉⲕ ⲧⲏⲩⲧⲛ ⲁϩⲏⲩ ⲙⲡⲉ ⲧⲛ ϣⲓⲡⲉ | λέγουσιν αὐτῷ οἱ μαθηταὶ αὐτοῦ πότε ὑμεῖν ἐμφανὴς ἔσει καὶ πότε σε ὀψόμεθα λέγει ὅταν ἐκδύσησθε μ αἰσχυνθῆτε | εἶπεν δέ πρός τούς μαθητάς αὐτοῦ ἡμέρας ὀφθήσεται ἡμῖν καί ποίᾳ ἡμέρᾳ ᾗ ὄψῃ σε λέγει Ἰησοῦς ὅταν ἐκδύσητε καί οὐ ἐπαισχύνεσθε | 0.623 |
| `thomas.38.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲁϩ ⲛ ⲥⲟⲡ · ⲁ ⲧⲉⲧⲛ ⲣⲉⲡⲓⲑⲩⲙⲉⲓ ⲉ ⲥⲱⲧⲙ ⲁ ⲛⲉⲓ ϣⲁϫⲉ ⲛⲁⲓ · ⲉⲧ ϯ ϫⲱ ⲙⲙⲟ ⲟⲩ ⲛⲏ ⲧⲛ ⲁⲩⲱ ⲙⲛⲧⲏ ⲧⲛ ⲕⲉ ⲟⲩⲁ ⲉ ⲥⲟⲧⲙ ⲟⲩ ⲛⲧⲟⲟⲧ ϥ ⲟⲩⲛ ϩⲉⲛ ϩⲟⲟⲩ ⲛⲁ ϣⲱⲡⲉ ⲛⲧⲉ ⲧⲛ ϣⲓⲛⲉ ⲛⲥⲱ ⲓ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉⲣⲟ ⲓ | λέ ο τ γ κ ν κ ἡ σ | εἶπεν δέ ὁ Ἰησοῦς πολλάκις ἐπεθύμησα ἀκοῦσαι ταῦτα τά ῥήματα ἅ λέγω ὑμῖν καί οὐ ἔχετε ἀπό αὐτοῦ ἀκούειν αὐτός ἔσται ἡμέρας καί ζητήσετε με οὐ εὑρήσετε | 0.625 |
| `thomas.39.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙ ⲫⲁⲣⲓⲥⲁⲓⲟⲥ ⲙⲛ ⲛ ⲅⲣⲁⲙⲙⲁⲧⲉⲩⲥ ⲁ ⲩ ϫⲓ ⲛ ϣⲁϣⲧ · ⲛ ⲧ ⲅⲛⲱⲥⲓⲥ ⲁ ⲩ ϩⲟⲡ ⲟⲩ ⲟⲩⲧⲉ ⲙⲡ ⲟⲩ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲁⲩⲱ ⲛ ⲉⲧ ⲟⲩⲱϣ ⲉ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲙⲡ ⲟⲩ ⲕⲁⲁ ⲩ ⲛⲧⲱⲧⲛ ⲇⲉ ϣⲱⲡⲉ ⲙ ⲫⲣⲟⲛⲓⲙⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϩⲟϥ ⲁⲩⲱ ⲛ ⲁⲕⲉⲣⲁⲓⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϭⲣⲟⲙⲡⲉ | ἔλ τῆς κρυψ εἰσῆ εἰσερ καν δὲ γεί μοι ὡ κέραι | εἶπεν δέ ὁ Ἰησοῦς πρός τούς Φαρισαίους καί γραμματεῖς ἔλαβον τάς κλεῖδας τῆς γνώσεως καί ἐκρύβη ἀπό αὐτῶν οὐδέ εἰσῆλθον καί οἱ θέλοντες εἰσελθεῖν οὐ ἀφῆκαν ὑμεῖς δέ φρόνιμοι γίνεσθε ὡς οἱ ὄφεις καί ἀκέραιοι ὡς τρυγόνες | 0.814 |
