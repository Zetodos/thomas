# Candidate benchmark (`model-v5` inference follow-up)

This file is not a replacement for [`docs/benchmark-report-v5.md`](benchmark-report-v5.md). It is a new decode of the published `model-v5` weights after the inference changes on this branch, compared with the outputs committed in #49 (`5a757ba`). The NT holdout, P.Oxy. spans, and Thomas sayings were already inspected. They are exposed comparisons, not a blind test. Deltas are in [`docs/model-v5-inference-comparison.md`](model-v5-inference-comparison.md).

# Benchmark Evaluation Report (`model-v5`)

Offline, zero-leakage evaluation across 41 NT holdout verses and span-aligned P.Oxy. 1/654/655 papyri (full canonical NT TRAIN (7,782 verses) included; zero Gospel of Thomas or P.Oxy. material in training; zero curated Thomas idioms, zero CCL manual fallbacks, zero P.Oxy. eval stem cribs, and zero CCL XML loaded by the evaluator).

## 1. Intact NT Gospel Holdout Split (`41 verses`)

### 1a. Primary Order-Preserving & Surface Metrics

| Metric | Score | Notes |
| --- | ---: | --- |
| Verse Count | 41 | Excluded from train, LM & dev |
| Non-Empty Greek Coverage | 1.0000 | Zero-null guarantee |
| **Ordered Content Lemma F1 (sequence LCS)** | **0.6560** | Primary order-preserving lemma metric (`{N-, V-, A-, D-}`) |
| Ordered Content Lemma Precision (LCS) | 0.6617 | Penalizes extra/duplicate lemmas |
| Ordered Content Lemma Recall (LCS) | 0.6504 | Order-preserving gold coverage |
| **Ordered Inflected Surface F1 (sequence LCS)** | **0.5663** | Order- & accent-preserving surface forms |
| Morph Accuracy (matched lemmas) | 0.7743 | Case/Num or Mood/Pers/Num |
| **chrF++ (beta=2)** | **0.4976** | Char 1-6 + word 1-2 |
| BLEU-4 (smoothed) | 0.2863 | Corpus normalized surface |
| Content Length Ratio (pred/gold) | 0.9829 | Target ≈ 1.00 (flags under-/over-translation) |
| Under-Translated Verses (<75% gold content) | 2 / 41 | Completeness gate (target: 0) |

### 1b. Secondary Order-Blind Multiset Diagnostics

| Metric | Score | Notes |
| --- | ---: | --- |
| Content Lemma F1 (unordered multiset) | 0.7201 | P=0.7264, R=0.7139 |
| All-Token Lemma F1 (unordered multiset) | 0.7489 | Articles, prepositions, particles |
| Inflected Surface F1 (unordered multiset) | 0.6070 | Accent-preserving unordered bag |

## 2. Span-Aligned, Lacuna-Aware P.Oxy. 1 / 654 / 655 (`20 units`)

### 2a. Primary — Strictly Unrestored Surviving-Only Ink (Zero `[...]` Restorations)

| Stratum | Spans | Units | Unrest. Words | **Surv.-Only Ordered Lemma F1 (LCS)** | Surv.-Only Ordered P / R | Clear Ink Char F1 (Itacism, n) | Unclear Ink Char F1 (Itacism, n) | All Surv. Char F1 (Exact / Itacism) | Aligned Loanword Retention *(unrestored, CCL-assisted decode)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 19 | 232 | **0.4811** | 0.3560 / 0.7417 | 0.7357 (292) | 0.6905 (20) | 0.7218 / 0.7331 | 0.9091 (11) |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 6 | 97 | 0.5714 | 0.4932 / 0.6792 | 0.7458 (103) | 0.5882 (3) | 0.7330 / 0.7435 | 1.0000 (6) |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 13 | 135 | 0.4344 | 0.2994 / 0.7910 | 0.7301 (189) | 0.7164 (17) | 0.7156 / 0.7275 | 0.8000 (5) |
| Divergent / Redactional | 6 | 5 | 30 | 0.1951 | 0.1429 / 0.3077 | 0.3729 (40) | 0.2927 (16) | 0.3319 / 0.3412 | n/a (0) |
| **Overall** | 29 | 20 | 262 | **0.4526** | 0.3345 / 0.6992 | 0.7063 (332) | 0.5600 (36) | 0.6856 / 0.6970 | 0.9091 (11) |

> **Methodology notes:** Unrestored words exclude all `[...]` restorations and truncated words (`is_truncated=False`, `restored_text == ""`); surviving-only precision is a conservative lower bound because predicted words falling into papyrus lacunae cannot match intact ink. Clear (`has_unclear=False`) and Unclear (`has_unclear=True`) ink strata score only surviving papyrus letters (`w.surviving_text`) via monotone character LCS. Aligned Loanword Retention matches Dilley `lang="Greek"` content morphemes directly against intact unrestored P.Oxy. words via script-stem fold (zero CCL XML in evaluator) and requires the exact gold lemma on the predicted token aligned to `m.seq` (`m.seq in t.coptic_seqs`); decoders themselves use manifest-verified CCL/DDGLC XML at decode time.

### 2b. Secondary Diagnostic — Editorial-Assisted Surviving Spans & Unordered Multisets

| Stratum | Spans | Surv. Words | Surv.-Only Multiset F1 / R | Editorial Ordered Lemma F1 (LCS) | Editorial Multiset P / R / F1 | Top-3 Editorial Recall | 3g Recall (Itacism) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 312 | 0.4919 / 0.7583 | 0.6115 | 0.5520 / 0.7459 / 0.6345 | 0.7784 | 0.6047 |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 106 | 0.5714 / 0.6792 | 0.6119 | 0.5616 / 0.6721 / 0.6119 | 0.7213 | 0.5879 |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 206 | 0.4508 / 0.8209 | 0.6113 | 0.5480 / 0.7823 / 0.6445 | 0.8065 | 0.6143 |
| Divergent / Redactional | 6 | 56 | 0.2439 / 0.3846 | 0.1852 | 0.1786 / 0.1923 / 0.1852 | 0.2308 | 0.2712 |
| **Overall** | 29 | 368 | 0.4672 / 0.7218 | 0.5644 | 0.5144 / 0.6777 / 0.5849 | 0.7109 | 0.5724 |

## 3. Side-by-Side Comparison on Key P.Oxy. Convergent Spans (Surviving Ink Only)

| Span | Coptic (Dilley) | Attested Surviving Ink (Unrestored) | Generated Category C Koine | Itacism Char F1 |
| --- | --- | --- | --- | ---: |
| `thomas.0.poxy654.a` | ⲛⲁⲓ ⲛⲉ ⲛ ϣⲁϫⲉ ⲉⲧ ϩⲏⲡ ⲉⲛⲧ ⲁ ⲓⲏⲥⲟⲩⲥ ⲉⲧ ⲟⲛϩ ϫⲟⲟ ⲩ ⲁⲩⲱ ⲁ ϥ ⲥϩⲁⲓ ⲥⲟⲩ ⲛϭⲓ ⲇⲓⲇⲩⲙⲟⲥ ⲓⲟⲩⲇⲁⲥ ⲑⲱⲙⲁⲥ | οὗτοι οἱ οἱ λόγοι οἱ λησεν Ἰης ὁ ζῶν κ καὶ Θωμᾶ | ταῦτα τά ῥήματα τά κρυπτά ἅ εἶπεν Ἰησοῦς καί ἔγραψεν αὐτά Δίδυμος Ἰούδας Θωμᾶς | 0.481 |
| `thomas.1.poxy654.a` | ⲁⲩⲱ ⲡⲉϫⲁ ϥ ϫⲉ ⲡ ⲉⲧ ⲛⲁ ϩⲉ ⲉ ⲧ ϩⲉⲣⲙⲏⲛⲉⲓⲁ ⲛ ⲛⲉⲓ ϣⲁϫⲉ ϥ ⲛⲁ ϫⲓϯⲡⲉ ⲁⲛ ⲙ ⲡ ⲙⲟⲩ · | καὶ εἶπεν αν τῶν λόγων τούτ οὐ μὴ γεύσηται | καί εἶπεν ὅς εὑρήσει τήν ἑρμηνείαν τῶν λόγων τούτων οὐ μή γεύσηται θανάτου | 0.967 |
| `thomas.2.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣⲧⲣⲉ ϥ ⲗⲟ ⲛϭⲓ ⲡ ⲉⲧ ϣⲓⲛⲉ ⲉ ϥ ϣⲓⲛⲉ ϣⲁⲛⲧⲉ ϥ ϭⲓⲛⲉ ⲁⲩⲱ ϩⲟⲧⲁⲛ ⲉϥϣⲁⲛ ϭⲓⲛⲉ | μὴ παυσάσθω ὁ ζη εὕρη καὶ ὅταν εὕρῃ | ὁ δέ Ἰησοῦς μή παυσάτω ὁ ζητῶν αὐτόν ἕως εὕρῃ καί ὅταν αὐτόν εὕρῃ | 0.943 |
| `thomas.3.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ⲛϭⲓ ⲛ ⲉⲧ ⲥⲱⲕ ϩⲏⲧ ⲧⲏⲩⲧⲛ ϫⲉ ⲉⲓⲥ ϩⲏⲏⲧⲉ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ϩⲛ ⲧ ⲡⲉ ⲉⲓⲉ ⲛ ϩⲁⲗⲏⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ ⲛⲧⲉ ⲧ ⲡⲉ | λέγει Ἰ οἱ ἕλκοντες ἡμᾶς ἡ βασιλεία ἐν οὐρα τὰ πετεινὰ τοῦ οὐρ | καί εἶπεν αὐτοῖς ὁ Ἰησοῦς ἐάν εἴπωσιν ὑμῖν οἱ ἕλκοντες ὅτι ἡ βασιλεία ἐν οὐρανῷ ἐστίν καί τά πετεινά προάγει ὑμᾶς καί οὐρανός | 0.841 |
| `thomas.3.poxy654.b` | ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ϫⲉ ⲥ ϩⲛ ⲧ ⲑⲁⲗⲁⲥⲥⲁ ⲉⲓⲉ ⲛ ⲧⲃⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ | τι ὑπὸ τὴν γήν ἐστ οἱ ἰχθύες τῆς θαλά τες ὑμᾶς | ὁ ἐάν εἴπωσιν ὑμῖν ἐν τῇ θαλάσσῃ καί οἱ ἰχθύες προάγουσιν ὑμᾶς | 0.571 |
| `thomas.3.poxy654.c` | ⲁⲗⲗⲁ ⲧ ⲙⲛⲧⲣⲣⲟ ⲥ ⲙ ⲡⲉⲧⲛ ϩⲟⲩⲛ ⲁⲩⲱ ⲥ ⲙ ⲡⲉⲧⲛ ⲃⲟⲗ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲧⲟⲧⲉ ⲥⲉ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲛⲉ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ⲉⲓⲙⲉ ϫⲉ ⲛⲧⲱⲧⲛ ⲡⲉ ⲛ ϣⲏⲣⲉ ⲛ ⲡ ⲉⲓⲱⲧ ⲉⲧ ⲟⲛϩ ⲉϣⲱⲡⲉ ⲇⲉ ⲧⲉⲧⲛ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲁⲛ ⲉⲓⲉ ⲧⲉⲧⲛ ϣⲟⲟⲡ ϩⲛ ⲟⲩ ⲙⲛⲧϩⲏⲕⲉ ⲁⲩⲱ ⲛⲧⲱⲧⲛ ⲡⲉ ⲧ ⲙⲛⲧϩⲏⲕⲉ | καὶ ἡ βασ ἐντὸς ὑμῶν γνῷ ταύτην εὑρή ἑαυτοὺς γνώσεσθαι ἐστε ὑμεῖς τοῦ πατρὸς τοῦ ζ γνώσθε ἑαυτοὺς ἐν καὶ ὑμεῖς ἐστε ἡ πτ | ἀλλά ἡ βασιλεία τοῦ ἔσω ὑμῶν καί ὅταν εἰδῆτε τότε γνώσεσθε καί γνώσεσθε ὅτι ὑμεῖς ἐστέ οἱ υἱοί τοῦ πατρός τοῦ ζῶντος ἐάν δέ μή εἰδῆτε ἐν πτωχείᾳ καί ὑμεῖς ἐστέ ἡ πτωχεία | 0.737 |
| `thomas.4.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϥ ⲛⲁ ϫⲛⲁⲩ ⲁⲛ ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲛ ϩⲗⲗⲟ ϩⲛ ⲛⲉϥ ϩⲟⲟⲩ ⲉ ϫⲛⲉ ⲟⲩ ⲕⲟⲩⲓ ⲛ ϣⲏⲣⲉ ϣⲏⲙ ⲉ ϥ ϩⲛ ⲥⲁϣϥ̅ ⲛ ϩⲟⲟⲩ ⲉⲧⲃⲉ ⲡ ⲧⲟⲡⲟⲥ ⲙ ⲡ ⲱⲛϩ ⲁⲩⲱ ϥ ⲛⲁ ⲱⲛϩ ϫⲉ ⲟⲩⲛ ϩⲁϩ ⲛ ϣⲟⲣⲡ ⲛⲁ ⲣϩⲁⲉ ⲁⲩⲱ ⲛ ⲥⲉ ϣⲱⲡⲉ ⲟⲩⲁ ⲟⲩⲱⲧ | οὐκ ἀποκνήσει ἄνθ ρῶν ἐπερωτῆσε πα ρῶν περὶ τοῦ τόπου τ σετε ὃτι πολλοὶ ἔσονται οἱ ἔσχατοι πρῶτοι καὶ σιν | καί εἶπεν ὁ Ἰησοῦς οὐ ὀμόσῃ ὁ ἄνθρωπος ὁ πρεσβύτερος ἐν ταῖς ἡμέραις αὐτοῦ ἐπερωτῆσαι ὀλίγον ἐπί ἑπτά ἡμέρας διά τόν τόπον τῆς ζωῆς καί ζήσεται ὅτι πολλοί ἔσονται πρῶτοι ἔσχατοι καί ἔσονται εἷς | 0.730 |
| `thomas.5.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲥⲟⲩⲱⲛ ⲡ ⲉⲧ ⲙ ⲡ ⲙⲧⲟ ⲙ ⲡⲉⲕ ϩⲟ ⲉⲃⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ϩⲏⲡ ⲉⲣⲟ ⲕ ϥ ⲛⲁ ϭⲱⲗⲡ ⲉⲃⲟⲗ ⲛⲁ ⲕ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰης γ θεν τῆς ὄψεώς σου καὶ ἀπό σου ἀποκαλυφήσετ τιν κρυπτὸν ὃ οὐ φαν | καί εἶπεν ὁ Ἰησοῦς ἔγνωκεν σε ἐνώπιον τοῦ προσώπου σου καί ὁ κρυπτός σου ἀποκαλυφθήσεται σοι οὐδέν γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.706 |
| `thomas.6.poxy654.a` | ⲁ ⲩ ϫⲛⲟⲩ ϥ ⲛϭⲓ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ⲡⲉϫⲁ ⲩ ⲛⲁ ϥ ϫⲉ ⲕ ⲟⲩⲱϣ ⲉ ⲧⲣ ⲛ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲁⲩⲱ ⲁϣ ⲧⲉ ⲧ ϩⲉ ⲉ ⲛ ⲛⲁ ϣⲗⲏⲗ ⲉ ⲛ ⲛⲁ ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ ⲁⲩⲱ ⲉ ⲛ ⲛⲁ ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ ⲉ ⲟⲩ ⲛ ϭⲓⲛⲟⲩⲱⲙ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙⲡⲣ ϫⲓϭⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ⲉⲧⲙ ⲙⲟⲥⲧⲉ ⲙⲙⲟ ϥ ⲙⲡⲣ ⲁⲁ ϥ ϫⲉ ⲥⲉ ϭⲟⲗⲡ ⲧⲏⲣ ⲟⲩ ⲉⲃⲟⲗ ⲙ ⲡⲉ ⲙⲧⲟ ⲉⲃⲟⲗ ⲛ ⲧ ⲡⲉ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ · ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | ετάζουσιν αὐτὸν οἱ γ πῶς νηστεύ εθα καὶ πῶς ὶ τί παρατηρή ν λέγει Ἰης εῖται μὴ ποιεῖ ῆς ἀληθίας ἀν ν ἀοκεκ | καί ἐπηρώτησαν αὐτόν οἱ μαθηταί αὐτοῦ καί εἶπαν αὐτῷ θέλεις νηστεῦσαι καί πῶς προσεύξωμαι καί δοθῆναι ἐλεημοσύνην καί παρατηροῦμεν τά βρώματα καί εἶπεν ὁ Ἰησοῦς μή ψεύδεσθε καί ὁ μισῶν αὐτόν μή ποιήσητε ὅτι πάντες ἀποκαλυφθῆναι ἐνώπιον τοῦ οὐρανοῦ οὐ γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.592 |
| `thomas.7.poxy654.a` | ⲟⲩ ⲙⲁⲕⲁⲣⲓⲟⲥ ⲡⲉ ⲡ ⲙⲟⲩⲓ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲣⲱⲙⲉ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲛⲧⲉ ⲡ ⲙⲟⲩⲓ ϣⲱⲡⲉ ⲛ ⲣⲱⲙⲉ ⲁⲩⲱ ϥ ⲃⲏⲧ · ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲙⲟⲩⲓ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲡ ⲙⲟⲩⲓ ⲛⲁ ϣⲱⲡⲉ ⲣ ⲣⲱⲙⲉ | άρι ἐστιν ων ἔστ | μακάριος ὁ λέων ὅς φάγεται ἄνθρωπος καί ἔσται ὁ λέων ἄνθρωπος καί ἀνάθεμα ὁ ἄνθρωπος ὅς φάγεται καί ὁ λέων ἔσται τοῖς ἀνθρώποις | 0.667 |
| `thomas.26.poxy1.a` | ⲧⲟⲧⲉ ⲕ ⲛⲁ ⲛⲁⲩ ⲉⲃⲟⲗ ⲉ ⲛⲟⲩϫⲉ ⲙ ⲡ ϫⲏ ⲉⲃⲟⲗ ϩⲙ ⲡ ⲃⲁⲗ ⲙ ⲡⲉⲕ ⲥⲟⲛ | καὶ τότε διαβλέψεις ἐκβαλεῖν τὸ κάρφος τὸ ἐν τῷ ὀφθαλμῷ τοῦ ἀδελφοῦ σου | σου τότε ὄψῃ ἐκβαλεῖν τό κάρφος ἐκ τοῦ ὀφθαλμοῦ τοῦ ἀδελφοῦ σου | 0.846 |
| `thomas.27.poxy1.a` | ⲉⲧⲉⲧⲛϣⲁⲛ ⲧⲙ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲉ ⲡ ⲕⲟⲥⲙⲟⲥ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ⲉ ⲧⲉⲧⲛ ⲧⲙ ⲉⲓⲣⲉ ⲙ ⲡ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛⲧⲉⲧⲛ ⲛⲁ ⲛⲁⲩ ⲁⲛ ⲉ ⲡ ⲉⲓⲱⲧ | ἐὰν μὴ νηστεύσηται τὸν κόσμον οὐ μὴ εὕρηται τὴν βασιλείαν τοῦ θῦ καὶ ἐὰν μὴ σαββατίσητε τὸ σάββατον οὐκ ὄψεσθε το πρα | ἐάν μή νηστεύητε εἰς τόν κόσμον οὐ εὑρήσετε τήν βασιλείαν τοῦ σαββάτου μή ποιεῖν τό σάββατον οὐ ὄψεσθε τόν πατέρα | 0.873 |
| `thomas.28.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲁ ⲓ ⲱϩⲉ ⲉ ⲣⲁⲧ ϩⲛ ⲧ ⲙⲏⲧⲉ ⲙ ⲡ ⲕⲟⲥⲙⲟⲥ ⲁⲩⲱ ⲁ ⲓ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲩ ϩⲛ ⲥⲁⲣⲝ ⲁ ⲓ ϩⲉ ⲉⲣⲟ ⲟⲩ ⲧⲏⲣ ⲟⲩ ⲉ ⲩ ⲧⲁϩⲉ ⲙ ⲡⲓ ϩⲉ ⲉⲣⲉ ⲗⲁⲁⲩ ⲛϩⲏⲧ ⲟⲩ ⲉ ϥ ⲟⲃⲉ ⲁⲩⲱ ⲁ ⲧⲁ ⲯⲩⲭⲏ ϯⲧⲕⲁⲥ ⲉϫⲛ ⲛ ϣⲏⲣⲉ ⲛ ⲛ ⲣⲱⲙⲉ ϫⲉ ϩⲉⲛ ⲃⲗⲗⲉⲉⲩ ⲉ ⲛⲉ ϩⲙ ⲡⲉⲩ ϩⲏⲧ ⲁⲩⲱ ⲥⲉ ⲛⲁⲩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰς ἔτην ἐν μέσῳ τοῦ κόσμου καὶ ἐν σαρκὶ ὤφθην αὐτοῖς καὶ εὗρον πάντας μεθύοντας καὶ οὐδένα εὗρον δειψῶτα ἐν αὐτοῖς καὶ πονεῖ ἡ ψυχή μου ἐπὶ τοῖς υἱοῖς τῶν ἀνων ὅτι τυφλοί εἰσιν τῇ καρδίᾳ αὐτῶ | καί εἶπεν ὁ Ἰησοῦς στῆθι ἐν μέσῳ τοῦ κόσμου καί ἐγνώρισα αὐτοῖς ἐν σαρκί καί εὗρον πάντα μεθύοντα καί οὐδεμίαν ἐν αὐτοῖς διψῶντα καί συμπάσχει ἡ ψυχή μου ἐπί τούς υἱούς τῶν ἀνθρώπων ὅτι τυφλοί εἰσίν ἐν τῇ καρδίᾳ αὐτῶν καί οὐ βλέπουσιν | 0.848 |
| `thomas.77.poxy1.a` | ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲉⲣⲟ ⲓ ⲙⲙⲁⲩ | ἔγειον τὸν λίθο κἀκεῖ εὑρήσεις με | τόν λίθον ἄρατε καί εὑρήσετε με ἐκεῖ | 0.585 |
| `thomas.77.poxy1.b` | ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ | σχίσον τὸ ξύλον κἀγὼ ἐκεῖ εἰμι | ἐμέ ἔφθασεν ξύλον ἐγώ ἐκεῖ | 0.585 |
| `thomas.31.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲛ ⲡⲣⲟⲫⲏⲧⲏⲥ ϣⲏⲡ · ϩⲙ ⲡⲉϥ ϯⲙⲉ ⲙⲉⲣⲉ ⲥⲟⲓⲛ ⲣⲑⲉⲣⲁⲡⲉⲩⲉ ⲛ ⲛ ⲉⲧ ⲥⲟⲟⲩⲛ ⲙⲙⲟ ϥ | λέγει Ἰς οὐκ ἔστιν δεκτὸς προφήτης ἐν τῇ πρίδι αὐτῦ οὐδὲ ἰατρὸς ποιεῖ θεραπείας εἰς τοὺς γεινώσκοντας αὐτό | εἶπεν δέ ὁ Ἰησοῦς καί ὁ προφήτης οὐ δεκτός ἐν τῇ πατρίδι αὐτοῦ οὐ ἰατροῦ θεραπεύει τούς γνωστούς αὐτοῦ | 0.661 |
| `thomas.32.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲟⲩ ⲡⲟⲗⲓⲥ ⲉ ⲩ ⲕⲱⲧ ⲙⲙⲟ ⲥ ϩⲓϫⲛ ⲟⲩ ⲧⲟⲟⲩ ⲉ ϥ ϫⲟⲥⲉ ⲉ ⲥ ⲧⲁϫⲣⲏⲩ ⲙⲛ ϭⲟⲙ ⲛ ⲥ ϩⲉ ⲟⲩⲇⲉ ⲥ ⲛⲁ ϣ ϩⲱⲡ ⲟⲛ | λέγει Ἰς πόλις οἰκοδομημένη ἐπ’ ἄκρον ρους ὑψηλοῦς καὶ ἐστηριγμένη οὔτε πεεῖν δύναται οὔτε κρυῆναι | καί εἶπεν ὁ Ἰησοῦς πόλις οἰκοδομουμένη ἐπί ὄρος ὑψηλόν καί ἰσχύει καί οὐ δύναται κρυβῆναι οὐδέ πάλιν | 0.656 |
| `thomas.33.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲡ ⲉⲧ ⲕ ⲛⲁ ⲥⲱⲧⲙ ⲉⲣⲟ ϥ ϩⲙ ⲡⲉⲕ ⲙⲁⲁϫⲉ ϩⲙ ⲡ ⲕⲉ ⲙⲁⲁϫⲉ | λέγει Ἰς ἀκούεις ς ὸ ίον σου | εἶπεν δέ ὁ Ἰησοῦς ὅς ἀκούσῃ αὐτοῦ ἐν τῷ ὠτίῳ τῷ ὠτίῳ | 0.529 |
| `thomas.36.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣ ϥⲓⲣⲟⲟⲩϣ ϫⲓⲛ ϩⲧⲟⲟⲩⲉ ϣⲁ ⲣⲟⲩϩⲉ ⲁⲩⲱ ϫⲓⲛ ϩⲓⲣⲟⲩϩⲉ ϣⲁ ϩⲧⲟⲟⲩⲉ | πρωὶ ε ἀ ἑσπ ωὶ | καί εἶπεν ὁ Ἰησοῦς μή μεριμνᾶτε ἀπό πρωί ἕως ἑσπέρας καί ἀπό ἑσπέρας ἕως πρωί | 0.909 |
| `thomas.36.poxy655.c` | ϫⲉ ⲟⲩ ⲡ ⲉⲧ ⲉⲧⲛ ⲛⲁ ⲧⲁⲁ ϥ ϩⲓⲱⲧ ⲧⲏⲩⲧⲛ | τῇ στ ί νδύ | τί ἐνδύσησθε | 0.615 |
| `thomas.37.poxy655.a` | ⲡⲉϫⲉ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ϫⲉ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲕ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲛ ⲁⲩⲱ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲛ ⲛⲁ ⲛⲁⲩ ⲉⲣⲟ ⲕ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲕⲉⲕ ⲧⲏⲩⲧⲛ ⲁϩⲏⲩ ⲙⲡⲉ ⲧⲛ ϣⲓⲡⲉ | λέγουσιν αὐτῷ οἱ μαθηταὶ αὐτοῦ πότε ὑμεῖν ἐμφανὴς ἔσει καὶ πότε σε ὀψόμεθα λέγει ὅταν ἐκδύσησθε μ αἰσχυνθῆτε | εἶπεν δέ πρός τούς μαθητάς αὐτοῦ ἡμέρας ὀφθήσεται ἡμῖν καί ποίᾳ ἡμέρᾳ ᾗ ὄψῃ σε λέγει Ἰησοῦς ὅταν ἐκδύσητε καί οὐ ἐπαισχύνεσθε | 0.623 |
| `thomas.38.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲁϩ ⲛ ⲥⲟⲡ · ⲁ ⲧⲉⲧⲛ ⲣⲉⲡⲓⲑⲩⲙⲉⲓ ⲉ ⲥⲱⲧⲙ ⲁ ⲛⲉⲓ ϣⲁϫⲉ ⲛⲁⲓ · ⲉⲧ ϯ ϫⲱ ⲙⲙⲟ ⲟⲩ ⲛⲏ ⲧⲛ ⲁⲩⲱ ⲙⲛⲧⲏ ⲧⲛ ⲕⲉ ⲟⲩⲁ ⲉ ⲥⲟⲧⲙ ⲟⲩ ⲛⲧⲟⲟⲧ ϥ ⲟⲩⲛ ϩⲉⲛ ϩⲟⲟⲩ ⲛⲁ ϣⲱⲡⲉ ⲛⲧⲉ ⲧⲛ ϣⲓⲛⲉ ⲛⲥⲱ ⲓ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉⲣⲟ ⲓ | λέ ο τ γ κ ν κ ἡ σ | εἶπεν δέ ὁ Ἰησοῦς πολλάκις ἐπεθύμησα ἀκοῦσαι ταῦτα τά ῥήματα ἅ λέγω ὑμῖν καί οὐ ἔχετε μίαν παρά αὐτοῦ ἀκούειν αὐτός ἔσται ἡμέραι καί ζητήσετε με οὐ εὑρήσετε | 0.625 |
| `thomas.39.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙ ⲫⲁⲣⲓⲥⲁⲓⲟⲥ ⲙⲛ ⲛ ⲅⲣⲁⲙⲙⲁⲧⲉⲩⲥ ⲁ ⲩ ϫⲓ ⲛ ϣⲁϣⲧ · ⲛ ⲧ ⲅⲛⲱⲥⲓⲥ ⲁ ⲩ ϩⲟⲡ ⲟⲩ ⲟⲩⲧⲉ ⲙⲡ ⲟⲩ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲁⲩⲱ ⲛ ⲉⲧ ⲟⲩⲱϣ ⲉ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲙⲡ ⲟⲩ ⲕⲁⲁ ⲩ ⲛⲧⲱⲧⲛ ⲇⲉ ϣⲱⲡⲉ ⲙ ⲫⲣⲟⲛⲓⲙⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϩⲟϥ ⲁⲩⲱ ⲛ ⲁⲕⲉⲣⲁⲓⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϭⲣⲟⲙⲡⲉ | ἔλ τῆς κρυψ εἰσῆ εἰσερ καν δὲ γεί μοι ὡ κέραι | εἶπεν δέ ὁ Ἰησοῦς πρός τούς Φαρισαίους καί γραμματεῖς ἔλαβον τάς κλεῖδας τῆς γνώσεως καί ἐκρύβη ἀπό αὐτῶν οὐδέ εἰσῆλθον καί οἱ θέλοντες εἰσελθεῖν οὐ ἀφῆκαν ὑμεῖς δέ φρόνιμοι γίνεσθε ὡς οἱ ὄφεις καί ἀκέραιοι ὡς τρυγών | 0.814 |
