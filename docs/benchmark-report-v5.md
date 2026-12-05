# Benchmark Evaluation Report (`model-v5`)

Exposed development comparison of the published `model-v5` weights after the S4 inference promotion. The scores below are this decode. They are not an untouched final test.

## What downstream should read

This decode is the current `model-v5` engine. These are the files to consume:

- `data/generated/thomas-generated-v5.json`
- `data/generated/eval-report-v5.json`
- `docs/benchmark-report-v5.md`
- `data/mappings/model-v5/s4-promotion-provenance.json`

The #49 outputs remain in git history at `5a757ba`. The #50 outputs remain at `f740a41`.

## Exclusion policy and what was already inspected

Training rows exclude the 41 NT holdout verses and the 51 NT dev verses. Dev verses are not gradient-training rows. They are used for validation, checkpoint selection, and selector fitting. Gospel of Thomas and P.Oxy. rows are not training rows. The evaluator does not load CCL XML. There is no curated Thomas idiom list and no CCL manual fallback in the frozen lexicon.

That row exclusion is not blind evaluation. The v5 analyzer, lexicon, gloss, decoder, and S4 selector were chosen after reading NT dev, NT holdout, P.Oxy., and all 115 Thomas outputs. Full canonical NT train (7,782 verses) still contains Thomas parallels. The patristic filter drops Greek sentences that share an excluded-NT 5-gram. It does not prove that every auxiliary corpus is free of overlap.

No later model may treat this holdout, these P.Oxy. spans, or these Thomas outputs as unseen. A genuinely untouched evaluation set for later model selection does not exist yet.

Tier 1 in the challenge-suite corpus is a separate 46-verse parallel-row-excluded diagnostic. Swete monolingual overlap is excluded only for Tier 2. Tier 1 can still be monolingually exposed. The recorded Tier 1 ordered lemma F1 is 0.4525. The 43/46 challenge score is a development diagnostic. It does not prove semantic correctness. The three failing probe ids are not available. They are not in this branch: `git log --all --full-history -- data/experiments` is empty, and the promotion commits only record the 43/46 aggregate. They are not on this machine either. `data/experiments/` is absent (it is gitignored and was never populated here). The bake-off files that would name them — `data/experiments/bakeoff/winning_predictions_challenge.json`, `bakeoff_summary.json`, and `bakeoff_report.md` — are not present. Searches of `/tmp`, `/tmp/cursor`, `/opt/cursor`, `/home/ubuntu/.cursor`, and the project store found no challenge pass/fail dump. `data/generated/eval-report-v5.json` has NT and P.Oxy. scores only. The ids are not guessed.

Jesus-form counts (`Ἰησοῦς` 99 / `Ἰησοῦ` 4 / `Ἰησοῦν` 2) are a name-form audit of the committed generation. They are not full source parity.

### #50 baseline at `f740a41`

The #50 column below is the committed `eval-report-v5.json` at `f740a41`, not a mixed Wave 0 rerun.

| Metric | #50 `f740a41` | S4 (this decode) |
| --- | ---: | ---: |
| NT ordered surface F1 | 0.5663 | 0.5762 |
| NT morph accuracy | 0.7743 | 0.7787 |
| NT chrF++ | 0.4976 | 0.5094 |
| NT BLEU-4 | 0.2863 | 0.2963 |
| NT ordered content lemma F1 | 0.6560 | 0.6741 |
| P.Oxy. convergent surviving-only ordered lemma F1 | 0.4706 | 0.4811 |

### Residual diagnostics

These committed outputs are left as residuals. This promotion does not treat them as fixed:

- `thomas.0`: case disagreement on `ὁ ζῶντος` in the incipit.
- `thomas.7`: role assignment of the lion and the man.
- `thomas.96`: adultery / loaves.
- `thomas.111`: face / death.

## 1. Intact NT Gospel Holdout Split (`41 verses`)

### 1a. Primary Order-Preserving & Surface Metrics

| Metric | Score | Notes |
| --- | ---: | --- |
| Verse Count | 41 | Excluded from train, LM & dev |
| Non-Empty Greek Coverage | 1.0000 | Zero-null guarantee |
| **Ordered Content Lemma F1 (sequence LCS)** | **0.6741** | Primary order-preserving lemma metric (`{N-, V-, A-, D-}`) |
| Ordered Content Lemma Precision (LCS) | 0.6861 | Penalizes extra/duplicate lemmas |
| Ordered Content Lemma Recall (LCS) | 0.6626 | Order-preserving gold coverage |
| **Ordered Inflected Surface F1 (sequence LCS)** | **0.5762** | Order- & accent-preserving surface forms |
| Morph Accuracy (matched lemmas) | 0.7787 | Case/Num or Mood/Pers/Num |
| **chrF++ (beta=2)** | **0.5094** | Char 1-6 + word 1-2 |
| BLEU-4 (smoothed) | 0.2963 | Corpus normalized surface |
| Content Length Ratio (pred/gold) | 0.9658 | Target ≈ 1.00 (flags under-/over-translation) |
| Under-Translated Verses (<75% gold content) | 2 / 41 | Completeness gate (target: 0) |

### 1b. Secondary Order-Blind Multiset Diagnostics

| Metric | Score | Notes |
| --- | ---: | --- |
| Content Lemma F1 (unordered multiset) | 0.7413 | P=0.7544, R=0.7286 |
| All-Token Lemma F1 (unordered multiset) | 0.7559 | Articles, prepositions, particles |
| Inflected Surface F1 (unordered multiset) | 0.6208 | Accent-preserving unordered bag |

## 2. Span-Aligned, Lacuna-Aware P.Oxy. 1 / 654 / 655 (`20 units`)

### 2a. Primary — Strictly Unrestored Surviving-Only Ink (Zero `[...]` Restorations)

| Stratum | Spans | Units | Unrest. Words | **Surv.-Only Ordered Lemma F1 (LCS)** | Surv.-Only Ordered P / R | Clear Ink Char F1 (Itacism, n) | Unclear Ink Char F1 (Itacism, n) | All Surv. Char F1 (Exact / Itacism) | Aligned Loanword Retention *(unrestored, CCL-assisted decode)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 19 | 232 | **0.4811** | 0.3560 / 0.7417 | 0.7317 (292) | 0.6905 (20) | 0.7196 / 0.7293 | 0.9091 (11) |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 6 | 97 | 0.5873 | 0.5068 / 0.6981 | 0.7434 (103) | 0.5882 (3) | 0.7360 / 0.7411 | 1.0000 (6) |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 13 | 135 | 0.4262 | 0.2938 / 0.7761 | 0.7252 (189) | 0.7164 (17) | 0.7107 / 0.7228 | 0.8000 (5) |
| Divergent / Redactional | 6 | 5 | 30 | 0.1951 | 0.1429 / 0.3077 | 0.3729 (40) | 0.2927 (16) | 0.3231 / 0.3491 | n/a (0) |
| **Overall** | 29 | 20 | 262 | **0.4526** | 0.3345 / 0.6992 | 0.7028 (332) | 0.5600 (36) | 0.6829 / 0.6942 | 0.9091 (11) |

> **Methodology notes:** Unrestored words exclude all `[...]` restorations and truncated words (`is_truncated=False`, `restored_text == ""`); surviving-only precision is a conservative lower bound because predicted words falling into papyrus lacunae cannot match intact ink. Clear (`has_unclear=False`) and Unclear (`has_unclear=True`) ink strata score only surviving papyrus letters (`w.surviving_text`) via monotone character LCS. Aligned Loanword Retention matches Dilley `lang="Greek"` content morphemes directly against intact unrestored P.Oxy. words via script-stem fold (zero CCL XML in evaluator) and requires the exact gold lemma on the predicted token aligned to `m.seq` (`m.seq in t.coptic_seqs`); decoders themselves use manifest-verified CCL/DDGLC XML at decode time.

### 2b. Secondary Diagnostic — Editorial-Assisted Surviving Spans & Unordered Multisets

| Stratum | Spans | Surv. Words | Surv.-Only Multiset F1 / R | Editorial Ordered Lemma F1 (LCS) | Editorial Multiset P / R / F1 | Top-3 Editorial Recall | 3g Recall (Itacism) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 312 | 0.4919 / 0.7583 | 0.6161 | 0.5600 / 0.7568 / 0.6437 | 0.7892 | 0.6157 |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 106 | 0.5873 / 0.6981 | 0.6418 | 0.5890 / 0.7049 / 0.6418 | 0.7541 | 0.6231 |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 206 | 0.4426 / 0.8060 | 0.6047 | 0.5480 / 0.7823 / 0.6445 | 0.8065 | 0.6114 |
| Divergent / Redactional | 6 | 56 | 0.2439 / 0.3846 | 0.1852 | 0.1786 / 0.1923 / 0.1852 | 0.2308 | 0.2712 |
| **Overall** | 29 | 368 | 0.4672 / 0.7218 | 0.5685 | 0.5216 / 0.6872 / 0.5930 | 0.7204 | 0.5822 |

## 3. Side-by-Side Comparison on Key P.Oxy. Convergent Spans (Surviving Ink Only)

| Span | Coptic (Dilley) | Attested Surviving Ink (Unrestored) | Generated Category C Koine | Itacism Char F1 |
| --- | --- | --- | --- | ---: |
| `thomas.0.poxy654.a` | ⲛⲁⲓ ⲛⲉ ⲛ ϣⲁϫⲉ ⲉⲧ ϩⲏⲡ ⲉⲛⲧ ⲁ ⲓⲏⲥⲟⲩⲥ ⲉⲧ ⲟⲛϩ ϫⲟⲟ ⲩ ⲁⲩⲱ ⲁ ϥ ⲥϩⲁⲓ ⲥⲟⲩ ⲛϭⲓ ⲇⲓⲇⲩⲙⲟⲥ ⲓⲟⲩⲇⲁⲥ ⲑⲱⲙⲁⲥ | οὗτοι οἱ οἱ λόγοι οἱ λησεν Ἰης ὁ ζῶν κ καὶ Θωμᾶ | ταῦτα τά ῥήματα τά κρυπτά ἅ ἐλάλησεν Ἰησοῦς ὁ ζῶντος καί ἔγραψεν αὐτά Δίδυμος Ἰούδας Θωμᾶς | 0.500 |
| `thomas.1.poxy654.a` | ⲁⲩⲱ ⲡⲉϫⲁ ϥ ϫⲉ ⲡ ⲉⲧ ⲛⲁ ϩⲉ ⲉ ⲧ ϩⲉⲣⲙⲏⲛⲉⲓⲁ ⲛ ⲛⲉⲓ ϣⲁϫⲉ ϥ ⲛⲁ ϫⲓϯⲡⲉ ⲁⲛ ⲙ ⲡ ⲙⲟⲩ · | καὶ εἶπεν αν τῶν λόγων τούτ οὐ μὴ γεύσηται | καί εἶπεν ὅς εὕρῃ τήν ἑρμηνείαν τῶν λόγων τούτων οὐ μή γεύσηται θανάτου | 0.967 |
| `thomas.2.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣⲧⲣⲉ ϥ ⲗⲟ ⲛϭⲓ ⲡ ⲉⲧ ϣⲓⲛⲉ ⲉ ϥ ϣⲓⲛⲉ ϣⲁⲛⲧⲉ ϥ ϭⲓⲛⲉ ⲁⲩⲱ ϩⲟⲧⲁⲛ ⲉϥϣⲁⲛ ϭⲓⲛⲉ | μὴ παυσάσθω ὁ ζη εὕρη καὶ ὅταν εὕρῃ | εἶπεν δέ ὁ Ἰησοῦς μή παυσάτω ὁ ζητῶν ἕως οὗ εὕρῃ καί ὅταν εὑρίσκῃ | 0.893 |
| `thomas.3.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ⲛϭⲓ ⲛ ⲉⲧ ⲥⲱⲕ ϩⲏⲧ ⲧⲏⲩⲧⲛ ϫⲉ ⲉⲓⲥ ϩⲏⲏⲧⲉ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ϩⲛ ⲧ ⲡⲉ ⲉⲓⲉ ⲛ ϩⲁⲗⲏⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ ⲛⲧⲉ ⲧ ⲡⲉ | λέγει Ἰ οἱ ἕλκοντες ἡμᾶς ἡ βασιλεία ἐν οὐρα τὰ πετεινὰ τοῦ οὐρ | καί εἶπεν αὐτοῖς ὁ Ἰησοῦς ἐάν εἴπωσιν ὑμῖν οἱ ἕλκοντες ὅτι ἡ βασιλεία ἐν τῷ οὐρανῷ προάγει ὑμᾶς τά πετεινά τοῦ οὐρανοῦ | 0.897 |
| `thomas.3.poxy654.b` | ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ϫⲉ ⲥ ϩⲛ ⲧ ⲑⲁⲗⲁⲥⲥⲁ ⲉⲓⲉ ⲛ ⲧⲃⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ | τι ὑπὸ τὴν γήν ἐστ οἱ ἰχθύες τῆς θαλά τες ὑμᾶς | ἐάν εἴπωσιν ὑμῖν ἐν τῇ θαλάσσῃ ἄρα τά ἰχθύα πρῶτον ἔσται ὑμῖν ἀλλά | 0.500 |
| `thomas.3.poxy654.c` | ⲁⲗⲗⲁ ⲧ ⲙⲛⲧⲣⲣⲟ ⲥ ⲙ ⲡⲉⲧⲛ ϩⲟⲩⲛ ⲁⲩⲱ ⲥ ⲙ ⲡⲉⲧⲛ ⲃⲟⲗ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲧⲟⲧⲉ ⲥⲉ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲛⲉ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ⲉⲓⲙⲉ ϫⲉ ⲛⲧⲱⲧⲛ ⲡⲉ ⲛ ϣⲏⲣⲉ ⲛ ⲡ ⲉⲓⲱⲧ ⲉⲧ ⲟⲛϩ ⲉϣⲱⲡⲉ ⲇⲉ ⲧⲉⲧⲛ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲁⲛ ⲉⲓⲉ ⲧⲉⲧⲛ ϣⲟⲟⲡ ϩⲛ ⲟⲩ ⲙⲛⲧϩⲏⲕⲉ ⲁⲩⲱ ⲛⲧⲱⲧⲛ ⲡⲉ ⲧ ⲙⲛⲧϩⲏⲕⲉ | καὶ ἡ βασ ἐντὸς ὑμῶν γνῷ ταύτην εὑρή ἑαυτοὺς γνώσεσθαι ἐστε ὑμεῖς τοῦ πατρὸς τοῦ ζ γνώσθε ἑαυτοὺς ἐν καὶ ὑμεῖς ἐστε ἡ πτ | ἡ βασιλεία τοῦ θεοῦ ὑμῶν καί ἔξω ὅταν εἰδῆτε τότε γνώσεσθε καί γνώσεσθε ὅτι ὑμεῖς ἐστέ υἱοί τοῦ πατρός τοῦ ζῶντος ἐάν δέ μή εἰδῆτε ἐν πτωχείᾳ ἐστέ καί ὑμεῖς ἐστέ ἡ πτωχεία | 0.736 |
| `thomas.4.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϥ ⲛⲁ ϫⲛⲁⲩ ⲁⲛ ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲛ ϩⲗⲗⲟ ϩⲛ ⲛⲉϥ ϩⲟⲟⲩ ⲉ ϫⲛⲉ ⲟⲩ ⲕⲟⲩⲓ ⲛ ϣⲏⲣⲉ ϣⲏⲙ ⲉ ϥ ϩⲛ ⲥⲁϣϥ̅ ⲛ ϩⲟⲟⲩ ⲉⲧⲃⲉ ⲡ ⲧⲟⲡⲟⲥ ⲙ ⲡ ⲱⲛϩ ⲁⲩⲱ ϥ ⲛⲁ ⲱⲛϩ ϫⲉ ⲟⲩⲛ ϩⲁϩ ⲛ ϣⲟⲣⲡ ⲛⲁ ⲣϩⲁⲉ ⲁⲩⲱ ⲛ ⲥⲉ ϣⲱⲡⲉ ⲟⲩⲁ ⲟⲩⲱⲧ | οὐκ ἀποκνήσει ἄνθ ρῶν ἐπερωτῆσε πα ρῶν περὶ τοῦ τόπου τ σετε ὃτι πολλοὶ ἔσονται οἱ ἔσχατοι πρῶτοι καὶ σιν | καί εἶπεν ὁ Ἰησοῦς οὐ δύνῃ ἄνθρωπος πρεσβύτης ἐν ταῖς ἡμέραις αὐτοῦ ἐπερωτῆσαι ὀλίγον ἐπί ἑπτά ἡμέρας διά τόν τόπον τῆς ζωῆς καί ζήσεται ὅτι πολλοί ἔσονται πρῶτοι ἔσχατοι καί ἔσονται εἷς | 0.711 |
| `thomas.5.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲥⲟⲩⲱⲛ ⲡ ⲉⲧ ⲙ ⲡ ⲙⲧⲟ ⲙ ⲡⲉⲕ ϩⲟ ⲉⲃⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ϩⲏⲡ ⲉⲣⲟ ⲕ ϥ ⲛⲁ ϭⲱⲗⲡ ⲉⲃⲟⲗ ⲛⲁ ⲕ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰης γ θεν τῆς ὄψεώς σου καὶ ἀπό σου ἀποκαλυφήσετ τιν κρυπτὸν ὃ οὐ φαν | καί εἶπεν ὁ Ἰησοῦς ἔγνωκεν σε ἐνώπιον τοῦ προσώπου σου καί ὁ κρυπτός σου ἀποκαλυφθήσεται σοι οὐδέν γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.706 |
| `thomas.6.poxy654.a` | ⲁ ⲩ ϫⲛⲟⲩ ϥ ⲛϭⲓ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ⲡⲉϫⲁ ⲩ ⲛⲁ ϥ ϫⲉ ⲕ ⲟⲩⲱϣ ⲉ ⲧⲣ ⲛ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲁⲩⲱ ⲁϣ ⲧⲉ ⲧ ϩⲉ ⲉ ⲛ ⲛⲁ ϣⲗⲏⲗ ⲉ ⲛ ⲛⲁ ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ ⲁⲩⲱ ⲉ ⲛ ⲛⲁ ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ ⲉ ⲟⲩ ⲛ ϭⲓⲛⲟⲩⲱⲙ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙⲡⲣ ϫⲓϭⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ⲉⲧⲙ ⲙⲟⲥⲧⲉ ⲙⲙⲟ ϥ ⲙⲡⲣ ⲁⲁ ϥ ϫⲉ ⲥⲉ ϭⲟⲗⲡ ⲧⲏⲣ ⲟⲩ ⲉⲃⲟⲗ ⲙ ⲡⲉ ⲙⲧⲟ ⲉⲃⲟⲗ ⲛ ⲧ ⲡⲉ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ · ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | ετάζουσιν αὐτὸν οἱ γ πῶς νηστεύ εθα καὶ πῶς ὶ τί παρατηρή ν λέγει Ἰης εῖται μὴ ποιεῖ ῆς ἀληθίας ἀν ν ἀοκεκ | καί ἐπηρώτησαν αὐτόν οἱ μαθηταί αὐτοῦ καί εἶπαν αὐτῷ θέλεις νηστεῦσαι καί πῶς προσεύξωμαι καί δοθῆναι ἐλεημοσύνην καί παρατηροῦμεν τά βρώματα καί εἶπεν ὁ Ἰησοῦς μή ψεύδεσθε καί ὁ μισῶν αὐτόν μή ποιήσητε ὅτι πάντες ἀποκαλυφθῆναι ἐνώπιον τοῦ οὐρανοῦ οὐ γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.592 |
| `thomas.7.poxy654.a` | ⲟⲩ ⲙⲁⲕⲁⲣⲓⲟⲥ ⲡⲉ ⲡ ⲙⲟⲩⲓ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲣⲱⲙⲉ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲛⲧⲉ ⲡ ⲙⲟⲩⲓ ϣⲱⲡⲉ ⲛ ⲣⲱⲙⲉ ⲁⲩⲱ ϥ ⲃⲏⲧ · ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲙⲟⲩⲓ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲡ ⲙⲟⲩⲓ ⲛⲁ ϣⲱⲡⲉ ⲣ ⲣⲱⲙⲉ | άρι ἐστιν ων ἔστ | μακάριος ὁ λέων ὅς φάγεται ἄνθρωπος καί ἔσται ὁ λέων ἄνθρωπος καί ἀνάθεμα ὁ ἄνθρωπος ὅς φάγεται καί ὁ λέων ἔσται τοῖς ἀνθρώποις | 0.667 |
| `thomas.26.poxy1.a` | ⲧⲟⲧⲉ ⲕ ⲛⲁ ⲛⲁⲩ ⲉⲃⲟⲗ ⲉ ⲛⲟⲩϫⲉ ⲙ ⲡ ϫⲏ ⲉⲃⲟⲗ ϩⲙ ⲡ ⲃⲁⲗ ⲙ ⲡⲉⲕ ⲥⲟⲛ | καὶ τότε διαβλέψεις ἐκβαλεῖν τὸ κάρφος τὸ ἐν τῷ ὀφθαλμῷ τοῦ ἀδελφοῦ σου | σου τότε ὄψῃ ἐκβαλεῖν τό κάρφος ἐκ τοῦ ὀφθαλμοῦ τοῦ ἀδελφοῦ σου | 0.846 |
| `thomas.27.poxy1.a` | ⲉⲧⲉⲧⲛϣⲁⲛ ⲧⲙ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲉ ⲡ ⲕⲟⲥⲙⲟⲥ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ⲉ ⲧⲉⲧⲛ ⲧⲙ ⲉⲓⲣⲉ ⲙ ⲡ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛⲧⲉⲧⲛ ⲛⲁ ⲛⲁⲩ ⲁⲛ ⲉ ⲡ ⲉⲓⲱⲧ | ἐὰν μὴ νηστεύσηται τὸν κόσμον οὐ μὴ εὕρηται τὴν βασιλείαν τοῦ θῦ καὶ ἐὰν μὴ σαββατίσητε τὸ σάββατον οὐκ ὄψεσθε το πρα | ἐάν μή νηστεύητε εἰς τόν κόσμον οὐ εὑρήσετε τήν βασιλείαν τοῦ σαββάτου μή ποιεῖν τό σάββατον οὐ ὄψεσθε τόν πατέρα | 0.873 |
| `thomas.28.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲁ ⲓ ⲱϩⲉ ⲉ ⲣⲁⲧ ϩⲛ ⲧ ⲙⲏⲧⲉ ⲙ ⲡ ⲕⲟⲥⲙⲟⲥ ⲁⲩⲱ ⲁ ⲓ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲩ ϩⲛ ⲥⲁⲣⲝ ⲁ ⲓ ϩⲉ ⲉⲣⲟ ⲟⲩ ⲧⲏⲣ ⲟⲩ ⲉ ⲩ ⲧⲁϩⲉ ⲙ ⲡⲓ ϩⲉ ⲉⲣⲉ ⲗⲁⲁⲩ ⲛϩⲏⲧ ⲟⲩ ⲉ ϥ ⲟⲃⲉ ⲁⲩⲱ ⲁ ⲧⲁ ⲯⲩⲭⲏ ϯⲧⲕⲁⲥ ⲉϫⲛ ⲛ ϣⲏⲣⲉ ⲛ ⲛ ⲣⲱⲙⲉ ϫⲉ ϩⲉⲛ ⲃⲗⲗⲉⲉⲩ ⲉ ⲛⲉ ϩⲙ ⲡⲉⲩ ϩⲏⲧ ⲁⲩⲱ ⲥⲉ ⲛⲁⲩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰς ἔτην ἐν μέσῳ τοῦ κόσμου καὶ ἐν σαρκὶ ὤφθην αὐτοῖς καὶ εὗρον πάντας μεθύοντας καὶ οὐδένα εὗρον δειψῶτα ἐν αὐτοῖς καὶ πονεῖ ἡ ψυχή μου ἐπὶ τοῖς υἱοῖς τῶν ἀνων ὅτι τυφλοί εἰσιν τῇ καρδίᾳ αὐτῶ | καί εἶπεν ὁ Ἰησοῦς στῆθι ἐν μέσῳ τοῦ κόσμου καί ἐγνώρισα αὐτοῖς ἐν σαρκί καί εὗρον πάντας μεθύοντας ἐν αὐτοῖς μηδέν διψῶντας καί ἡ ψυχή μου ἐπί τούς υἱούς τῶν ἀνθρώπων ὅτι τυφλοί εἰσίν ἐν τῇ καρδίᾳ αὐτῶν καί οὐ βλέπουσιν | 0.818 |
| `thomas.77.poxy1.a` | ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲉⲣⲟ ⲓ ⲙⲙⲁⲩ | ἔγειον τὸν λίθο κἀκεῖ εὑρήσεις με | ἀρῶ τόν λίθον καί εὑρήσετε με ἐκεῖ | 0.615 |
| `thomas.77.poxy1.b` | ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ | σχίσον τὸ ξύλον κἀγὼ ἐκεῖ εἰμι | ἐμέ ἐσχίσθη τό ξύλον ἐγώ ἐκεῖ | 0.744 |
| `thomas.31.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲛ ⲡⲣⲟⲫⲏⲧⲏⲥ ϣⲏⲡ · ϩⲙ ⲡⲉϥ ϯⲙⲉ ⲙⲉⲣⲉ ⲥⲟⲓⲛ ⲣⲑⲉⲣⲁⲡⲉⲩⲉ ⲛ ⲛ ⲉⲧ ⲥⲟⲟⲩⲛ ⲙⲙⲟ ϥ | λέγει Ἰς οὐκ ἔστιν δεκτὸς προφήτης ἐν τῇ πρίδι αὐτῦ οὐδὲ ἰατρὸς ποιεῖ θεραπείας εἰς τοὺς γεινώσκοντας αὐτό | εἶπεν δέ ὁ Ἰησοῦς καί ὁ προφήτης δεκτός ἐν τῇ πατρίδι αὐτοῦ ἰατρός θεραπεύει τούς γνωστούς αὐτοῦ | 0.646 |
| `thomas.32.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲟⲩ ⲡⲟⲗⲓⲥ ⲉ ⲩ ⲕⲱⲧ ⲙⲙⲟ ⲥ ϩⲓϫⲛ ⲟⲩ ⲧⲟⲟⲩ ⲉ ϥ ϫⲟⲥⲉ ⲉ ⲥ ⲧⲁϫⲣⲏⲩ ⲙⲛ ϭⲟⲙ ⲛ ⲥ ϩⲉ ⲟⲩⲇⲉ ⲥ ⲛⲁ ϣ ϩⲱⲡ ⲟⲛ | λέγει Ἰς πόλις οἰκοδομημένη ἐπ’ ἄκρον ρους ὑψηλοῦς καὶ ἐστηριγμένη οὔτε πεεῖν δύναται οὔτε κρυῆναι | καί εἶπεν ὁ Ἰησοῦς πόλις οἰκοδομουμένη ἐπί ὄρος ὑψηλόν καί ἰσχύει καί οὐ δύναται κρυβῆναι ἔτι | 0.656 |
| `thomas.33.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲡ ⲉⲧ ⲕ ⲛⲁ ⲥⲱⲧⲙ ⲉⲣⲟ ϥ ϩⲙ ⲡⲉⲕ ⲙⲁⲁϫⲉ ϩⲙ ⲡ ⲕⲉ ⲙⲁⲁϫⲉ | λέγει Ἰς ἀκούεις ς ὸ ίον σου | εἶπεν δέ ὁ Ἰησοῦς ὅς ἀκούσῃ αὐτοῦ ἐν τῷ ὠτίῳ τῷ ὠτίῳ | 0.529 |
| `thomas.36.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣ ϥⲓⲣⲟⲟⲩϣ ϫⲓⲛ ϩⲧⲟⲟⲩⲉ ϣⲁ ⲣⲟⲩϩⲉ ⲁⲩⲱ ϫⲓⲛ ϩⲓⲣⲟⲩϩⲉ ϣⲁ ϩⲧⲟⲟⲩⲉ | πρωὶ ε ἀ ἑσπ ωὶ | καί εἶπεν ὁ Ἰησοῦς μή μεριμνᾶτε ἀπό πρωί ἕως ἑσπέρας καί ἀπό ἑσπέρας ἕως πρωί | 0.909 |
| `thomas.36.poxy655.c` | ϫⲉ ⲟⲩ ⲡ ⲉⲧ ⲉⲧⲛ ⲛⲁ ⲧⲁⲁ ϥ ϩⲓⲱⲧ ⲧⲏⲩⲧⲛ | τῇ στ ί νδύ | τί ἐνδύσησθε | 0.615 |
| `thomas.37.poxy655.a` | ⲡⲉϫⲉ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ϫⲉ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲕ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲛ ⲁⲩⲱ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲛ ⲛⲁ ⲛⲁⲩ ⲉⲣⲟ ⲕ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲕⲉⲕ ⲧⲏⲩⲧⲛ ⲁϩⲏⲩ ⲙⲡⲉ ⲧⲛ ϣⲓⲡⲉ | λέγουσιν αὐτῷ οἱ μαθηταὶ αὐτοῦ πότε ὑμεῖν ἐμφανὴς ἔσει καὶ πότε σε ὀψόμεθα λέγει ὅταν ἐκδύσησθε μ αἰσχυνθῆτε | εἶπεν δέ πρός τούς μαθητάς αὐτοῦ ἡμέρας ὀφθήσεται ἡμῖν καί ποίᾳ ἡμέρᾳ ᾗ ὄψῃ σε λέγει Ἰησοῦς ὅταν ἐκδύσητε καί οὐ ἐπαισχύνεσθε | 0.623 |
| `thomas.38.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲁϩ ⲛ ⲥⲟⲡ · ⲁ ⲧⲉⲧⲛ ⲣⲉⲡⲓⲑⲩⲙⲉⲓ ⲉ ⲥⲱⲧⲙ ⲁ ⲛⲉⲓ ϣⲁϫⲉ ⲛⲁⲓ · ⲉⲧ ϯ ϫⲱ ⲙⲙⲟ ⲟⲩ ⲛⲏ ⲧⲛ ⲁⲩⲱ ⲙⲛⲧⲏ ⲧⲛ ⲕⲉ ⲟⲩⲁ ⲉ ⲥⲟⲧⲙ ⲟⲩ ⲛⲧⲟⲟⲧ ϥ ⲟⲩⲛ ϩⲉⲛ ϩⲟⲟⲩ ⲛⲁ ϣⲱⲡⲉ ⲛⲧⲉ ⲧⲛ ϣⲓⲛⲉ ⲛⲥⲱ ⲓ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉⲣⲟ ⲓ | λέ ο τ γ κ ν κ ἡ σ | εἶπεν δέ ὁ Ἰησοῦς πολλάκις ἐπεθύμησα ἀκοῦσαι ταῦτα τά ῥήματα ἅ ἐγώ λέγω ὑμῖν καί οὐ ἔχετε ἀπό αὐτοῦ ἀκούειν αὐτός ἔσται ἡμέραι καί ζητήσετε με οὐ εὑρήσετε | 0.625 |
| `thomas.39.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙ ⲫⲁⲣⲓⲥⲁⲓⲟⲥ ⲙⲛ ⲛ ⲅⲣⲁⲙⲙⲁⲧⲉⲩⲥ ⲁ ⲩ ϫⲓ ⲛ ϣⲁϣⲧ · ⲛ ⲧ ⲅⲛⲱⲥⲓⲥ ⲁ ⲩ ϩⲟⲡ ⲟⲩ ⲟⲩⲧⲉ ⲙⲡ ⲟⲩ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲁⲩⲱ ⲛ ⲉⲧ ⲟⲩⲱϣ ⲉ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲙⲡ ⲟⲩ ⲕⲁⲁ ⲩ ⲛⲧⲱⲧⲛ ⲇⲉ ϣⲱⲡⲉ ⲙ ⲫⲣⲟⲛⲓⲙⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϩⲟϥ ⲁⲩⲱ ⲛ ⲁⲕⲉⲣⲁⲓⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϭⲣⲟⲙⲡⲉ | ἔλ τῆς κρυψ εἰσῆ εἰσερ καν δὲ γεί μοι ὡ κέραι | εἶπεν δέ ὁ Ἰησοῦς πρός τούς Φαρισαίους καί γραμματεῖς ἔλαβον τάς κλεῖδας τῆς γνώσεως καί ἐκρύβη ἀπό αὐτῶν οὐδέ εἰσῆλθον καί οἱ θέλοντες εἰσελθεῖν οὐ ἀφῆκαν ὑμεῖς δέ φρόνιμοι γίνεσθε ὡς οἱ ὄφεις καί ἀκέραιοι ὡς τρυγόνες | 0.814 |
