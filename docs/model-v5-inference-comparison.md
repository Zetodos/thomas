# model-v5 inference comparison

Candidate decode of the published `model-v5` weights after the inference changes on this branch. Baseline outputs are the files committed in #49 (`5a757ba`), not a second training run and not a new model version.

The 41 NT holdout verses, the P.Oxy. spans, and the 115 Thomas sayings were already inspected for model-v5. These numbers are an exposed comparison. They are not a blind test. Coverage weights were not retuned. `data/mappings/model-v5/rerank-weights.json` is unchanged.

Artifacts:

- `data/generated/thomas-generated-v5-inference.json` (115 sayings)
- `data/generated/eval-report-v5-inference.json`
- `docs/benchmark-report-v5-inference.md`

Frozen baselines left in place: `data/generated/thomas-generated-v5.json`, `data/generated/eval-report-v5.json`, `docs/benchmark-report-v5.md`.

## Stratum deltas

Positive delta means the candidate is higher than the #49 file.

| Stratum | Metric | #49 | Candidate | Delta |
| --- | --- | ---: | ---: | ---: |
| NT holdout (41) | Ordered content lemma F1 | 0.6585 | 0.6560 | -0.0025 |
| NT holdout | Ordered lemma precision | 0.6617 | 0.6617 | 0.0000 |
| NT holdout | Ordered lemma recall | 0.6553 | 0.6504 | -0.0049 |
| NT holdout | Ordered surface F1 | 0.5663 | 0.5663 | 0.0000 |
| NT holdout | chrF++ | 0.5002 | 0.4976 | -0.0026 |
| NT holdout | BLEU-4 | 0.2844 | 0.2863 | +0.0019 |
| NT holdout | Morph accuracy | 0.7750 | 0.7743 | -0.0007 |
| NT holdout | Content length ratio | 0.9902 | 0.9829 | -0.0073 |
| NT holdout | Under-translated verses | 2 | 2 | 0 |
| P.Oxy. overall | Surviving-only ordered lemma F1 | 0.4407 | 0.4526 | +0.0119 |
| P.Oxy. overall | Editorial ordered lemma F1 | 0.5580 | 0.5644 | +0.0064 |
| P.Oxy. overall | Loanword retention | 0.9091 | 0.9091 | 0.0000 |
| P.Oxy. convergent | Surviving-only ordered lemma F1 | 0.4677 | 0.4811 | +0.0134 |
| P.Oxy. non-synoptic | Surviving-only ordered lemma F1 | 0.5512 | 0.5714 | +0.0202 |
| P.Oxy. non-synoptic | Loanword retention | 1.0000 | 1.0000 | 0.0000 |
| P.Oxy. synoptic | Surviving-only ordered lemma F1 | 0.4245 | 0.4344 | +0.0099 |
| P.Oxy. synoptic | Loanword retention | 0.8000 | 0.8000 | 0.0000 |
| P.Oxy. divergent | Surviving-only ordered lemma F1 | 0.1951 | 0.1951 | 0.0000 |

NT ordered surface F1 is unchanged. Lemma recall, chrF++, and length ratio move down slightly. BLEU-4 moves up slightly. Under-translation stays at 2/41. P.Oxy. surviving-ink lemma F1 rises on the convergent strata, including the non-synoptic stratum. Loanword retention does not change. The divergent stratum does not change.

The published eval JSON does not store per-verse NT strings, so holdout verses named in the audit (`mark.4.19`, `matthew.10.30`, `matthew.13.4`) are visible here only inside the aggregate.

## Thomas sayings

59 of 115 saying strings differ. A rough count of negation-shaped tokens across all sayings stays 166 to 166. `thomas.39` gains one such token and `thomas.84` loses one.

Audit sayings, candidate versus the #49 string:

| Saying | Change |
| --- | --- |
| `thomas.0` | Drops forced `ἐστίν` (`ἅ ἐστίν κρυπτά` to `τά κρυπτά`) and `αὐτοῖς` to `αὐτά`. P.Oxy. char F1 stays 0.481. |
| `thomas.2` | Repeats `εὕρῃ`. Convergent char F1 0.857 to 0.943. Divergent span 0.649 to 0.595. |
| `thomas.14` | Replaces `τίθημι πρός ὑμᾶς` with `ὅ παρατιθέμενος ὑμῖν`. |
| `thomas.49` | `μακαρία ἐστίν μοναχός` to `μακάριος ἐστίν μοναχός`. |
| `thomas.54` | Unchanged. |
| `thomas.57` | `νυκτός` to `τήν νύκτα`; still has `μή πορευθῆτε`. |
| `thomas.61` | Still emits lowercase `σαλωμών`, not `Σαλώμη`. |
| `thomas.65` | Unchanged. |
| `thomas.68` | `ὑμεῖς μακαρία` to `ὑμεῖς μακάριαι` (plural, feminine kept). |
| `thomas.75` | Unchanged. |
| `thomas.87` | Drops one `ἐστίν` and changes `σιτικόν` to `κρεμάμενον`. |
| `thomas.106` | Unchanged. |
| `thomas.109` | Rewrites the field clause; still has `μή ἀποθάνῃ`. |
| `thomas.111` | Unchanged. |
| `thomas.113` | Unchanged. |

## P.Oxy. span regressions and gains

Surviving-ink character F1, only spans whose prediction changed:

| Span | #49 | Candidate | Note |
| --- | ---: | ---: | --- |
| `thomas.2.poxy654.a` | 0.857 | 0.943 | Gain. Adds `αὐτόν εὕρῃ`. |
| `thomas.3.poxy654.c` | 0.725 | 0.737 | Small gain. |
| `thomas.39.poxy655.a` | 0.746 | 0.814 | Gain. `οὐδέ εἰσῆλθον` replaces `οὔτε εἰσελθόντες`. |
| `thomas.77.poxy1.b` | 0.500 | 0.585 | Gain. |
| `thomas.0.poxy654.a` | 0.481 | 0.481 | Text changes, score does not. |
| `thomas.6.poxy654.a` | 0.592 | 0.592 | Negation wording unchanged at this precision. |
| `thomas.2.poxy654.b` | 0.649 | 0.595 | Regression on a divergent span. Drops `ἐπισκιάσῃ`. |
| `thomas.4.poxy654.a` | 0.776 | 0.730 | Regression. `οὐ ὀκνήσει` becomes `οὐ ὀμόσῃ`. |
| `thomas.7.poxy654.a` | 0.846 | 0.667 | Regression. Drops `ἐστίν` after `μακάριος`. |
| `thomas.77.poxy1.a` | 0.634 | 0.585 | Regression. `φέρω` becomes `ἄρατε`. |

Hard-loan retention on unrestored ink is unchanged (0.9091 overall, 1.0000 non-synoptic, 0.8000 synoptic).
