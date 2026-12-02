# Benchmark Evaluation Report (`model-v5`)

Exposed development comparison of the published `model-v5` run on 41 NT holdout verses and span-aligned P.Oxy. 1/654/655 papyri. The scores below are the committed run. They are not an untouched final test.

## Exclusion policy and what was already inspected

Training rows exclude the 41 NT holdout verses and the 51 NT dev verses. Dev verses are not gradient-training rows. They are used for validation and checkpoint selection (reverse dev pairs, Koine LM dev text, forward and fine-tune dev pairs, and the choice between the joint and fine-tuned checkpoints) and also to tune rerank weights. Gospel of Thomas and P.Oxy. rows are not training rows. The evaluator does not load CCL XML. There is no curated Thomas idiom list and no CCL manual fallback in the frozen lexicon.

That row exclusion is not blind evaluation. The v5 analyzer, lexicon, gloss, and decoder changes were chosen after reading NT dev, NT holdout, P.Oxy., and all 115 Thomas outputs, including pre-audit holdout scores. Full canonical NT train (7,782 verses) still contains Thomas parallels; `excluded_synoptic_thomas_count` for this run is 0. The patristic filter drops Greek sentences that share an excluded-NT 5-gram. It does not prove that every auxiliary corpus is free of overlap. Back-translation filtering (length ratio, polarity, and gloss checks) is a heuristic, not a check that each synthetic sentence is a faithful translation.

No later model may treat this holdout, these P.Oxy. spans, or these Thomas outputs as unseen. A genuinely untouched evaluation set for later model selection does not exist yet. Do not read the tables as a locked generalization claim. The non-synoptic P.Oxy. stratum is lower than `model-v4` and is reported as an exposed comparison, not as a proven gain.

## 1. Intact NT Gospel Holdout Split (`41 verses`)

### 1a. Primary Order-Preserving & Surface Metrics

| Metric | Score | Notes |
| --- | ---: | --- |
| Verse Count | 41 | Excluded from train, LM & dev |
| Non-Empty Greek Coverage | 1.0000 | Zero-null guarantee |
| **Ordered Content Lemma F1 (sequence LCS)** | **0.6585** | Primary order-preserving lemma metric (`{N-, V-, A-, D-}`) |
| Ordered Content Lemma Precision (LCS) | 0.6617 | Penalizes extra/duplicate lemmas |
| Ordered Content Lemma Recall (LCS) | 0.6553 | Order-preserving gold coverage |
| **Ordered Inflected Surface F1 (sequence LCS)** | **0.5663** | Order- & accent-preserving surface forms |
| Morph Accuracy (matched lemmas) | 0.7750 | Case/Num or Mood/Pers/Num |
| **chrF++ (beta=2)** | **0.5002** | Char 1-6 + word 1-2 |
| BLEU-4 (smoothed) | 0.2844 | Corpus normalized surface |
| Content Length Ratio (pred/gold) | 0.9902 | Target ≈ 1.00 (flags under-/over-translation) |
| Under-Translated Verses (<75% gold content) | 2 / 41 | Completeness gate (target: 0) |

### 1b. Secondary Order-Blind Multiset Diagnostics

| Metric | Score | Notes |
| --- | ---: | --- |
| Content Lemma F1 (unordered multiset) | 0.7248 | P=0.7284, R=0.7213 |
| All-Token Lemma F1 (unordered multiset) | 0.7482 | Articles, prepositions, particles |
| Inflected Surface F1 (unordered multiset) | 0.6081 | Accent-preserving unordered bag |

## 2. Span-Aligned, Lacuna-Aware P.Oxy. 1 / 654 / 655 (`20 units`)

### 2a. Primary — Strictly Unrestored Surviving-Only Ink (Zero `[...]` Restorations)

| Stratum | Spans | Units | Unrest. Words | **Surv.-Only Ordered Lemma F1 (LCS)** | Surv.-Only Ordered P / R | Clear Ink Char F1 (Itacism, n) | Unclear Ink Char F1 (Itacism, n) | All Surv. Char F1 (Exact / Itacism) | Aligned Loanword Retention *(unrestored, CCL-assisted decode)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 19 | 232 | **0.4677** | 0.3452 / 0.7250 | 0.7361 (292) | 0.6905 (20) | 0.7205 / 0.7335 | 0.9091 (11) |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 6 | 97 | 0.5512 | 0.4730 / 0.6604 | 0.7532 (103) | 0.5882 (3) | 0.7291 / 0.7507 | 1.0000 (6) |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 13 | 135 | 0.4245 | 0.2921 / 0.7761 | 0.7267 (189) | 0.7164 (17) | 0.7158 / 0.7243 | 0.8000 (5) |
| Divergent / Redactional | 6 | 5 | 30 | 0.1951 | 0.1429 / 0.3077 | 0.3842 (40) | 0.2927 (16) | 0.3406 / 0.3507 | n/a (0) |
| **Overall** | 29 | 20 | 262 | **0.4407** | 0.3250 / 0.6842 | 0.7075 (332) | 0.5600 (36) | 0.6851 / 0.6980 | 0.9091 (11) |

> **Methodology notes:** Unrestored words exclude all `[...]` restorations and truncated words (`is_truncated=False`, `restored_text == ""`); surviving-only precision is a conservative lower bound because predicted words falling into papyrus lacunae cannot match intact ink. Clear (`has_unclear=False`) and Unclear (`has_unclear=True`) ink strata score only surviving papyrus letters (`w.surviving_text`) via monotone character LCS. Aligned Loanword Retention matches Dilley `lang="Greek"` content morphemes directly against intact unrestored P.Oxy. words via script-stem fold (zero CCL XML in evaluator) and requires the exact gold lemma on the predicted token aligned to `m.seq` (`m.seq in t.coptic_seqs`); decoders themselves use manifest-verified CCL/DDGLC XML at decode time.

### 2b. Secondary Diagnostic — Editorial-Assisted Surviving Spans & Unordered Multisets

| Stratum | Spans | Surv. Words | Surv.-Only Multiset F1 / R | Editorial Ordered Lemma F1 (LCS) | Editorial Multiset P / R / F1 | Top-3 Editorial Recall | 3g Recall (Itacism) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Convergent Clauses** | 23 | 312 | 0.4731 / 0.7333 | 0.6041 | 0.5397 / 0.7351 / 0.6224 | 0.7622 | 0.6029 |
| Convergent — Non-Synoptic / Unique Thomas | 7 | 106 | 0.5512 / 0.6604 | 0.5926 | 0.5405 / 0.6557 / 0.5926 | 0.6885 | 0.5980 |
| Convergent — Synoptic-Parallel (canonical NT train incl.) | 16 | 206 | 0.4327 / 0.7910 | 0.6093 | 0.5393 / 0.7742 / 0.6358 | 0.7984 | 0.6057 |
| Divergent / Redactional | 6 | 56 | 0.2439 / 0.3846 | 0.1852 | 0.1786 / 0.1923 / 0.1852 | 0.2308 | 0.2712 |
| **Overall** | 29 | 368 | 0.4504 / 0.6992 | 0.5580 | 0.5036 / 0.6682 / 0.5743 | 0.6967 | 0.5707 |

## 3. Side-by-Side Comparison on Key P.Oxy. Convergent Spans (Surviving Ink Only)

| Span | Coptic (Dilley) | Attested Surviving Ink (Unrestored) | Generated Category C Koine | Itacism Char F1 |
| --- | --- | --- | --- | ---: |
| `thomas.0.poxy654.a` | ⲛⲁⲓ ⲛⲉ ⲛ ϣⲁϫⲉ ⲉⲧ ϩⲏⲡ ⲉⲛⲧ ⲁ ⲓⲏⲥⲟⲩⲥ ⲉⲧ ⲟⲛϩ ϫⲟⲟ ⲩ ⲁⲩⲱ ⲁ ϥ ⲥϩⲁⲓ ⲥⲟⲩ ⲛϭⲓ ⲇⲓⲇⲩⲙⲟⲥ ⲓⲟⲩⲇⲁⲥ ⲑⲱⲙⲁⲥ | οὗτοι οἱ οἱ λόγοι οἱ λησεν Ἰης ὁ ζῶν κ καὶ Θωμᾶ | ταῦτα τά ῥήματα ἅ ἐστίν κρυπτά ἅ εἶπεν Ἰησοῦς καί ἔγραψεν αὐτοῖς Δίδυμος Ἰούδας Θωμᾶς | 0.481 |
| `thomas.1.poxy654.a` | ⲁⲩⲱ ⲡⲉϫⲁ ϥ ϫⲉ ⲡ ⲉⲧ ⲛⲁ ϩⲉ ⲉ ⲧ ϩⲉⲣⲙⲏⲛⲉⲓⲁ ⲛ ⲛⲉⲓ ϣⲁϫⲉ ϥ ⲛⲁ ϫⲓϯⲡⲉ ⲁⲛ ⲙ ⲡ ⲙⲟⲩ · | καὶ εἶπεν αν τῶν λόγων τούτ οὐ μὴ γεύσηται | καί εἶπεν ὅς εὑρήσει τήν ἑρμηνείαν τῶν λόγων τούτων οὐ μή γεύσηται θανάτου | 0.967 |
| `thomas.2.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣⲧⲣⲉ ϥ ⲗⲟ ⲛϭⲓ ⲡ ⲉⲧ ϣⲓⲛⲉ ⲉ ϥ ϣⲓⲛⲉ ϣⲁⲛⲧⲉ ϥ ϭⲓⲛⲉ ⲁⲩⲱ ϩⲟⲧⲁⲛ ⲉϥϣⲁⲛ ϭⲓⲛⲉ | μὴ παυσάσθω ὁ ζη εὕρη καὶ ὅταν εὕρῃ | ὁ δέ Ἰησοῦς μή παυσάτω ὁ ζητῶν αὐτόν ἕως εὕρῃ καί ὅταν | 0.857 |
| `thomas.3.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ⲛϭⲓ ⲛ ⲉⲧ ⲥⲱⲕ ϩⲏⲧ ⲧⲏⲩⲧⲛ ϫⲉ ⲉⲓⲥ ϩⲏⲏⲧⲉ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ϩⲛ ⲧ ⲡⲉ ⲉⲓⲉ ⲛ ϩⲁⲗⲏⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ ⲛⲧⲉ ⲧ ⲡⲉ | λέγει Ἰ οἱ ἕλκοντες ἡμᾶς ἡ βασιλεία ἐν οὐρα τὰ πετεινὰ τοῦ οὐρ | καί εἶπεν αὐτοῖς ὁ Ἰησοῦς ἐάν εἴπωσιν ὑμῖν οἱ ἕλκοντες ὅτι ἡ βασιλεία ἐν οὐρανῷ ἐστίν καί τά πετεινά προάγει ὑμᾶς καί οὐρανός | 0.841 |
| `thomas.3.poxy654.b` | ⲉⲩϣⲁⲛ ϫⲟⲟ ⲥ ⲛⲏ ⲧⲛ ϫⲉ ⲥ ϩⲛ ⲧ ⲑⲁⲗⲁⲥⲥⲁ ⲉⲓⲉ ⲛ ⲧⲃⲧ ⲛⲁ ⲣϣⲟⲣⲡ ⲉⲣⲱ ⲧⲛ | τι ὑπὸ τὴν γήν ἐστ οἱ ἰχθύες τῆς θαλά τες ὑμᾶς | ὁ ἐάν εἴπωσιν ὑμῖν ἐν τῇ θαλάσσῃ καί οἱ ἰχθύες προάγουσιν ὑμᾶς | 0.571 |
| `thomas.3.poxy654.c` | ⲁⲗⲗⲁ ⲧ ⲙⲛⲧⲣⲣⲟ ⲥ ⲙ ⲡⲉⲧⲛ ϩⲟⲩⲛ ⲁⲩⲱ ⲥ ⲙ ⲡⲉⲧⲛ ⲃⲟⲗ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲧⲟⲧⲉ ⲥⲉ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲛⲉ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ⲉⲓⲙⲉ ϫⲉ ⲛⲧⲱⲧⲛ ⲡⲉ ⲛ ϣⲏⲣⲉ ⲛ ⲡ ⲉⲓⲱⲧ ⲉⲧ ⲟⲛϩ ⲉϣⲱⲡⲉ ⲇⲉ ⲧⲉⲧⲛ ⲛⲁ ⲥⲟⲩⲱⲛ ⲧⲏⲩⲧⲛ ⲁⲛ ⲉⲓⲉ ⲧⲉⲧⲛ ϣⲟⲟⲡ ϩⲛ ⲟⲩ ⲙⲛⲧϩⲏⲕⲉ ⲁⲩⲱ ⲛⲧⲱⲧⲛ ⲡⲉ ⲧ ⲙⲛⲧϩⲏⲕⲉ | καὶ ἡ βασ ἐντὸς ὑμῶν γνῷ ταύτην εὑρή ἑαυτοὺς γνώσεσθαι ἐστε ὑμεῖς τοῦ πατρὸς τοῦ ζ γνώσθε ἑαυτοὺς ἐν καὶ ὑμεῖς ἐστε ἡ πτ | ἀλλά ἡ βασιλεία ὑμῶν καί ἔξω ὅταν εἰδῆτε τότε γνώσεσθε καί γνώσεσθε ὅτι ὑμεῖς ἐστέ οἱ υἱοί τοῦ πατρός τοῦ ζῶντος ἐάν δέ μή εἰδῆτε ἐν πτωχείᾳ καί ὑμεῖς ἐστέ ἡ πτωχεία | 0.725 |
| `thomas.4.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϥ ⲛⲁ ϫⲛⲁⲩ ⲁⲛ ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲛ ϩⲗⲗⲟ ϩⲛ ⲛⲉϥ ϩⲟⲟⲩ ⲉ ϫⲛⲉ ⲟⲩ ⲕⲟⲩⲓ ⲛ ϣⲏⲣⲉ ϣⲏⲙ ⲉ ϥ ϩⲛ ⲥⲁϣϥ̅ ⲛ ϩⲟⲟⲩ ⲉⲧⲃⲉ ⲡ ⲧⲟⲡⲟⲥ ⲙ ⲡ ⲱⲛϩ ⲁⲩⲱ ϥ ⲛⲁ ⲱⲛϩ ϫⲉ ⲟⲩⲛ ϩⲁϩ ⲛ ϣⲟⲣⲡ ⲛⲁ ⲣϩⲁⲉ ⲁⲩⲱ ⲛ ⲥⲉ ϣⲱⲡⲉ ⲟⲩⲁ ⲟⲩⲱⲧ | οὐκ ἀποκνήσει ἄνθ ρῶν ἐπερωτῆσε πα ρῶν περὶ τοῦ τόπου τ σετε ὃτι πολλοὶ ἔσονται οἱ ἔσχατοι πρῶτοι καὶ σιν | καί εἶπεν ὁ Ἰησοῦς οὐ ὀκνήσει ὁ ἄνθρωπος ὁ πρεσβύτερος ἐν ταῖς ἡμέραις αὐτοῦ ἐπερωτῆσαι παιδίον υἱόν ἐν ἑπτά ἡμέραις διά τόν τόπον τῆς ζωῆς καί ζήσεται ὅτι πολλοί ἔσονται πρῶτοι καί εἷς ἔσται εἷς | 0.775 |
| `thomas.5.poxy654.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲥⲟⲩⲱⲛ ⲡ ⲉⲧ ⲙ ⲡ ⲙⲧⲟ ⲙ ⲡⲉⲕ ϩⲟ ⲉⲃⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ϩⲏⲡ ⲉⲣⲟ ⲕ ϥ ⲛⲁ ϭⲱⲗⲡ ⲉⲃⲟⲗ ⲛⲁ ⲕ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰης γ θεν τῆς ὄψεώς σου καὶ ἀπό σου ἀποκαλυφήσετ τιν κρυπτὸν ὃ οὐ φαν | καί εἶπεν ὁ Ἰησοῦς ἔγνωκεν σε ἐνώπιον τοῦ προσώπου σου καί ὁ κρυπτός σου ἀποκαλυφθήσεται σοι οὐδέν γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.706 |
| `thomas.6.poxy654.a` | ⲁ ⲩ ϫⲛⲟⲩ ϥ ⲛϭⲓ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ⲡⲉϫⲁ ⲩ ⲛⲁ ϥ ϫⲉ ⲕ ⲟⲩⲱϣ ⲉ ⲧⲣ ⲛ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲁⲩⲱ ⲁϣ ⲧⲉ ⲧ ϩⲉ ⲉ ⲛ ⲛⲁ ϣⲗⲏⲗ ⲉ ⲛ ⲛⲁ ϯⲉⲗⲉⲏⲙⲟⲥⲩⲛⲏ ⲁⲩⲱ ⲉ ⲛ ⲛⲁ ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ ⲉ ⲟⲩ ⲛ ϭⲓⲛⲟⲩⲱⲙ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙⲡⲣ ϫⲓϭⲟⲗ ⲁⲩⲱ ⲡ ⲉⲧ ⲉⲧⲙ ⲙⲟⲥⲧⲉ ⲙⲙⲟ ϥ ⲙⲡⲣ ⲁⲁ ϥ ϫⲉ ⲥⲉ ϭⲟⲗⲡ ⲧⲏⲣ ⲟⲩ ⲉⲃⲟⲗ ⲙ ⲡⲉ ⲙⲧⲟ ⲉⲃⲟⲗ ⲛ ⲧ ⲡⲉ ⲙⲛ ⲗⲁⲁⲩ ⲅⲁⲣ ⲉ ϥ ϩⲏⲡ · ⲉ ϥ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲁⲛ | ετάζουσιν αὐτὸν οἱ γ πῶς νηστεύ εθα καὶ πῶς ὶ τί παρατηρή ν λέγει Ἰης εῖται μὴ ποιεῖ ῆς ἀληθίας ἀν ν ἀοκεκ | καί ἐπηρώτησαν αὐτόν οἱ μαθηταί αὐτοῦ καί εἶπαν αὐτῷ θέλεις νηστεῦσαι καί πῶς προσεύξωμαι καί δοθῆναι ἐλεημοσύνην καί παρατηροῦμεν τά βρώματα καί εἶπεν ὁ Ἰησοῦς μή ψεύδεσθε καί ὁ μισῶν αὐτόν μή ποιήσητε ὅτι πάντες ἀποκαλυφθῆναι ἐνώπιον τοῦ οὐρανοῦ ἐστίν οὐ γάρ ἐστίν κρυπτόν ὅ οὐ φανερόν γενήσεται | 0.592 |
| `thomas.7.poxy654.a` | ⲟⲩ ⲙⲁⲕⲁⲣⲓⲟⲥ ⲡⲉ ⲡ ⲙⲟⲩⲓ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲣⲱⲙⲉ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲛⲧⲉ ⲡ ⲙⲟⲩⲓ ϣⲱⲡⲉ ⲛ ⲣⲱⲙⲉ ⲁⲩⲱ ϥ ⲃⲏⲧ · ⲛϭⲓ ⲡ ⲣⲱⲙⲉ ⲡⲁⲓ ⲉⲧⲉ ⲡ ⲙⲟⲩⲓ ⲛⲁ ⲟⲩⲟⲙ ϥ ⲁⲩⲱ ⲡ ⲙⲟⲩⲓ ⲛⲁ ϣⲱⲡⲉ ⲣ ⲣⲱⲙⲉ | άρι ἐστιν ων ἔστ | μακάριος ἐστίν ὁ λέων ὅν ἐσθίει ἄνθρωπος καί ὁ λέων ἔσται καί ἀνάθεμα ὁ ἄνθρωπος ὅν ἐσθίει ὁ λέων καί ὁ λέων ἔσται τοῖς ἀνθρώποις | 0.846 |
| `thomas.26.poxy1.a` | ⲧⲟⲧⲉ ⲕ ⲛⲁ ⲛⲁⲩ ⲉⲃⲟⲗ ⲉ ⲛⲟⲩϫⲉ ⲙ ⲡ ϫⲏ ⲉⲃⲟⲗ ϩⲙ ⲡ ⲃⲁⲗ ⲙ ⲡⲉⲕ ⲥⲟⲛ | καὶ τότε διαβλέψεις ἐκβαλεῖν τὸ κάρφος τὸ ἐν τῷ ὀφθαλμῷ τοῦ ἀδελφοῦ σου | σου τότε ὄψῃ ἐκβαλεῖν τό κάρφος ἐκ τοῦ ὀφθαλμοῦ τοῦ ἀδελφοῦ σου | 0.846 |
| `thomas.27.poxy1.a` | ⲉⲧⲉⲧⲛϣⲁⲛ ⲧⲙ ⲣⲛⲏⲥⲧⲉⲩⲉ ⲉ ⲡ ⲕⲟⲥⲙⲟⲥ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉ ⲧ ⲙⲛⲧⲣⲣⲟ ⲉ ⲧⲉⲧⲛ ⲧⲙ ⲉⲓⲣⲉ ⲙ ⲡ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛ ⲥⲁⲃⲃⲁⲧⲟⲛ ⲛⲧⲉⲧⲛ ⲛⲁ ⲛⲁⲩ ⲁⲛ ⲉ ⲡ ⲉⲓⲱⲧ | ἐὰν μὴ νηστεύσηται τὸν κόσμον οὐ μὴ εὕρηται τὴν βασιλείαν τοῦ θῦ καὶ ἐὰν μὴ σαββατίσητε τὸ σάββατον οὐκ ὄψεσθε το πρα | ἐάν μή νηστεύητε εἰς τόν κόσμον οὐ εὑρήσετε τήν βασιλείαν τοῦ σαββάτου μή ποιεῖν τό σάββατον οὐ ὄψεσθε τόν πατέρα | 0.873 |
| `thomas.28.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲁ ⲓ ⲱϩⲉ ⲉ ⲣⲁⲧ ϩⲛ ⲧ ⲙⲏⲧⲉ ⲙ ⲡ ⲕⲟⲥⲙⲟⲥ ⲁⲩⲱ ⲁ ⲓ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲩ ϩⲛ ⲥⲁⲣⲝ ⲁ ⲓ ϩⲉ ⲉⲣⲟ ⲟⲩ ⲧⲏⲣ ⲟⲩ ⲉ ⲩ ⲧⲁϩⲉ ⲙ ⲡⲓ ϩⲉ ⲉⲣⲉ ⲗⲁⲁⲩ ⲛϩⲏⲧ ⲟⲩ ⲉ ϥ ⲟⲃⲉ ⲁⲩⲱ ⲁ ⲧⲁ ⲯⲩⲭⲏ ϯⲧⲕⲁⲥ ⲉϫⲛ ⲛ ϣⲏⲣⲉ ⲛ ⲛ ⲣⲱⲙⲉ ϫⲉ ϩⲉⲛ ⲃⲗⲗⲉⲉⲩ ⲉ ⲛⲉ ϩⲙ ⲡⲉⲩ ϩⲏⲧ ⲁⲩⲱ ⲥⲉ ⲛⲁⲩ ⲉⲃⲟⲗ ⲁⲛ | λέγει Ἰς ἔτην ἐν μέσῳ τοῦ κόσμου καὶ ἐν σαρκὶ ὤφθην αὐτοῖς καὶ εὗρον πάντας μεθύοντας καὶ οὐδένα εὗρον δειψῶτα ἐν αὐτοῖς καὶ πονεῖ ἡ ψυχή μου ἐπὶ τοῖς υἱοῖς τῶν ἀνων ὅτι τυφλοί εἰσιν τῇ καρδίᾳ αὐτῶ | καί εἶπεν ὁ Ἰησοῦς στῆθι ἐν μέσῳ τοῦ κόσμου καί ἐγνώρισα αὐτοῖς ἐν σαρκί καί εὗρον πάντα μεθύοντα καί οὐδεμίαν ἐν αὐτοῖς διψῶντα καί συμπάσχει ἡ ψυχή μου ἐπί τούς υἱούς τῶν ἀνθρώπων ὅτι τυφλοί εἰσίν ἐν τῇ καρδίᾳ αὐτῶν καί οὐ βλέπουσιν | 0.848 |
| `thomas.77.poxy1.a` | ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ ⲁⲩⲱ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲉⲣⲟ ⲓ ⲙⲙⲁⲩ | ἔγειον τὸν λίθο κἀκεῖ εὑρήσεις με | Ἰησοῦς φέρω τόν λίθον καί εὑρήσετε με ἐκεῖ | 0.634 |
| `thomas.77.poxy1.b` | ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ | σχίσον τὸ ξύλον κἀγὼ ἐκεῖ εἰμι | ἐμέ ὁ ξύλον ἐγώ | 0.500 |
| `thomas.31.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲛ ⲡⲣⲟⲫⲏⲧⲏⲥ ϣⲏⲡ · ϩⲙ ⲡⲉϥ ϯⲙⲉ ⲙⲉⲣⲉ ⲥⲟⲓⲛ ⲣⲑⲉⲣⲁⲡⲉⲩⲉ ⲛ ⲛ ⲉⲧ ⲥⲟⲟⲩⲛ ⲙⲙⲟ ϥ | λέγει Ἰς οὐκ ἔστιν δεκτὸς προφήτης ἐν τῇ πρίδι αὐτῦ οὐδὲ ἰατρὸς ποιεῖ θεραπείας εἰς τοὺς γεινώσκοντας αὐτό | εἶπεν δέ ὁ Ἰησοῦς καί ὁ προφήτης οὐ δεκτός ἐν τῇ πατρίδι αὐτοῦ οὐ ἰατροῦ θεραπεύει τούς γνωστούς αὐτοῦ | 0.661 |
| `thomas.32.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲟⲩ ⲡⲟⲗⲓⲥ ⲉ ⲩ ⲕⲱⲧ ⲙⲙⲟ ⲥ ϩⲓϫⲛ ⲟⲩ ⲧⲟⲟⲩ ⲉ ϥ ϫⲟⲥⲉ ⲉ ⲥ ⲧⲁϫⲣⲏⲩ ⲙⲛ ϭⲟⲙ ⲛ ⲥ ϩⲉ ⲟⲩⲇⲉ ⲥ ⲛⲁ ϣ ϩⲱⲡ ⲟⲛ | λέγει Ἰς πόλις οἰκοδομημένη ἐπ’ ἄκρον ρους ὑψηλοῦς καὶ ἐστηριγμένη οὔτε πεεῖν δύναται οὔτε κρυῆναι | καί εἶπεν ὁ Ἰησοῦς πόλις οἰκοδομουμένη ἐπί ὄρος ὑψηλόν καί ἰσχύει καί οὐ δύναται κρυβῆναι οὐδέ πάλιν | 0.656 |
| `thomas.33.poxy1.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲡ ⲉⲧ ⲕ ⲛⲁ ⲥⲱⲧⲙ ⲉⲣⲟ ϥ ϩⲙ ⲡⲉⲕ ⲙⲁⲁϫⲉ ϩⲙ ⲡ ⲕⲉ ⲙⲁⲁϫⲉ | λέγει Ἰς ἀκούεις ς ὸ ίον σου | εἶπεν δέ ὁ Ἰησοῦς ὅς ἀκούσῃ αὐτοῦ ἐν τῷ ὠτίῳ τῷ ὠτίῳ | 0.529 |
| `thomas.36.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲡⲣ ϥⲓⲣⲟⲟⲩϣ ϫⲓⲛ ϩⲧⲟⲟⲩⲉ ϣⲁ ⲣⲟⲩϩⲉ ⲁⲩⲱ ϫⲓⲛ ϩⲓⲣⲟⲩϩⲉ ϣⲁ ϩⲧⲟⲟⲩⲉ | πρωὶ ε ἀ ἑσπ ωὶ | καί εἶπεν ὁ Ἰησοῦς μή μεριμνᾶτε ἀπό πρωί ἕως ἑσπέρας καί ἀπό ἑσπέρας ἕως πρωί | 0.909 |
| `thomas.36.poxy655.c` | ϫⲉ ⲟⲩ ⲡ ⲉⲧ ⲉⲧⲛ ⲛⲁ ⲧⲁⲁ ϥ ϩⲓⲱⲧ ⲧⲏⲩⲧⲛ | τῇ στ ί νδύ | τί ἐνδύσησθε | 0.615 |
| `thomas.37.poxy655.a` | ⲡⲉϫⲉ ⲛⲉϥ ⲙⲁⲑⲏⲧⲏⲥ ϫⲉ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲕ ⲛⲁ ⲟⲩⲱⲛϩ ⲉⲃⲟⲗ ⲛⲁ ⲛ ⲁⲩⲱ ⲁϣ ⲛ ϩⲟⲟⲩ ⲉ ⲛ ⲛⲁ ⲛⲁⲩ ⲉⲣⲟ ⲕ ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲟⲧⲁⲛ ⲉⲧⲉⲧⲛϣⲁⲛ ⲕⲉⲕ ⲧⲏⲩⲧⲛ ⲁϩⲏⲩ ⲙⲡⲉ ⲧⲛ ϣⲓⲡⲉ | λέγουσιν αὐτῷ οἱ μαθηταὶ αὐτοῦ πότε ὑμεῖν ἐμφανὴς ἔσει καὶ πότε σε ὀψόμεθα λέγει ὅταν ἐκδύσησθε μ αἰσχυνθῆτε | εἶπεν δέ πρός τούς μαθητάς αὐτοῦ ἡμέρας ὀφθήσεται ἡμῖν καί ποίᾳ ἡμέρᾳ ᾗ ὄψῃ σε λέγει Ἰησοῦς ὅταν ἐκδύσητε καί οὐ ἐπαισχύνεσθε | 0.623 |
| `thomas.38.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ϩⲁϩ ⲛ ⲥⲟⲡ · ⲁ ⲧⲉⲧⲛ ⲣⲉⲡⲓⲑⲩⲙⲉⲓ ⲉ ⲥⲱⲧⲙ ⲁ ⲛⲉⲓ ϣⲁϫⲉ ⲛⲁⲓ · ⲉⲧ ϯ ϫⲱ ⲙⲙⲟ ⲟⲩ ⲛⲏ ⲧⲛ ⲁⲩⲱ ⲙⲛⲧⲏ ⲧⲛ ⲕⲉ ⲟⲩⲁ ⲉ ⲥⲟⲧⲙ ⲟⲩ ⲛⲧⲟⲟⲧ ϥ ⲟⲩⲛ ϩⲉⲛ ϩⲟⲟⲩ ⲛⲁ ϣⲱⲡⲉ ⲛⲧⲉ ⲧⲛ ϣⲓⲛⲉ ⲛⲥⲱ ⲓ ⲧⲉⲧⲛ ⲛⲁ ϩⲉ ⲁⲛ ⲉⲣⲟ ⲓ | λέ ο τ γ κ ν κ ἡ σ | εἶπεν δέ ὁ Ἰησοῦς πολλάκις ἐπεθύμησα ἀκοῦσαι ταῦτα τά ῥήματα ἅ λέγω ὑμῖν καί οὐ ἔχετε μίαν παρά αὐτοῦ ἀκούειν αὐτός ἔσται ἡμέραι καί ζητήσετε με οὐ εὑρήσετε | 0.625 |
| `thomas.39.poxy655.a` | ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ϫⲉ ⲙ ⲫⲁⲣⲓⲥⲁⲓⲟⲥ ⲙⲛ ⲛ ⲅⲣⲁⲙⲙⲁⲧⲉⲩⲥ ⲁ ⲩ ϫⲓ ⲛ ϣⲁϣⲧ · ⲛ ⲧ ⲅⲛⲱⲥⲓⲥ ⲁ ⲩ ϩⲟⲡ ⲟⲩ ⲟⲩⲧⲉ ⲙⲡ ⲟⲩ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲁⲩⲱ ⲛ ⲉⲧ ⲟⲩⲱϣ ⲉ ⲃⲱⲕ ⲉϩⲟⲩⲛ ⲙⲡ ⲟⲩ ⲕⲁⲁ ⲩ ⲛⲧⲱⲧⲛ ⲇⲉ ϣⲱⲡⲉ ⲙ ⲫⲣⲟⲛⲓⲙⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϩⲟϥ ⲁⲩⲱ ⲛ ⲁⲕⲉⲣⲁⲓⲟⲥ ⲛ ⲧ ϩⲉ ⲛ ⲛ ϭⲣⲟⲙⲡⲉ | ἔλ τῆς κρυψ εἰσῆ εἰσερ καν δὲ γεί μοι ὡ κέραι | εἶπεν δέ ὁ Ἰησοῦς πρός τούς Φαρισαίους καί γραμματεῖς λαβόντες τάς κλεῖδας τῆς γνώσεως ἔκρυψαν αὐτούς οὔτε εἰσελθόντες καί οἱ θέλοντες εἰσελθεῖν οὐ ἀφῆκαν ὑμεῖς δέ φρόνιμοι γίνεσθε ὡς οἱ ὄφεις καί ἀκέραιοι ὡς τρυγών | 0.746 |

## 4. Critic hits are not actual errors

`KoineAgreementCritic` counts only the patterns it implements. A run with no critic hit is not a run with no agreement error, and a critic hit is not by itself a meaning error. This report does not claim zero agreement errors.

These lines are in the frozen `data/generated/thomas-generated-v5.json` and are real residual failures. They were not edited for this note.

| Saying | Frozen output (excerpt) | What is wrong |
| --- | --- | --- |
| `thomas.49` | μακαρία ἐστίν μοναχός καί ἐκλεκτοί | Feminine singular predicate with a masculine singular noun and a masculine plural |
| `thomas.54` | μακαρία ἐστίν τοῖς πτωχοῖς | Feminine singular predicate with a dative plural subject |
| `thomas.75` | ἀλλά μοναχός οὐ μόνον | Spurious negation. The Coptic saying has no negation |
| `thomas.77` | ἔφθασεν ὁ Ἰησοῦς ξύλον ἐγώ φέρω τόν λίθον | The split command (σχίστε / split the wood) is dropped |
| `thomas.96` | ἐποίησεν αὐτόν μοιχούς μεγάλους | Adulterers instead of loaves |
| `thomas.111` | οὐ ὄψεται πρόσωπον | Face instead of death (οὐκ ὄψεται θάνατον) |

Back-translation checks that dropped or kept Swete and patristic sentences are heuristic filters. They do not certify that a kept synthetic sentence means what the Greek says.

A versioned follow-up, not applied on this branch, is [`docs/model-v5-follow-up.md`](model-v5-follow-up.md). It is not a license to add Thomas-specific decoder rules or to tune on this exposed holdout.

## 5. Shared engine and frozen outputs

`model-v1` remains the default track. The engine generation is the `inference_generation` field in `seq2seq-config.json` when present, otherwise `training-provenance.json`. The directory name is not a version. Published `model-v5` declares `v5` in provenance; configs that omit the field stay `legacy`. v5 changes to the shared inflector, agreement critic, clause split (including long-clause and orphan-tail boundaries), loan-hint guards, and gloss fallback are gated on that field. A SHA-256 of `forward-*.safetensors` does not mean decoded text is unchanged. This note does not claim bit-identical legacy decoding, because the frozen Thomas files were not regenerated.

On the reviewed one-character penalty, a single glyph outside {ὁ, ἡ, ἤ, ἥ, ἅ, ὅ, ὦ, ᾖ, ᾗ, ᾧ} adds 1.5 to the constrained-beam rerank penalty when `inference_generation` is `v5`, and 0.0 when it is `legacy`.

Committed output files were not rewritten. Their SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `data/generated/thomas-generated-v1.json` | `93099a97a92fa958c8d7268bda2e29521e428d6231b36095814c2558ea971738` |
| `data/generated/thomas-generated-v2.json` | `eacc4795508b43958d48fa68a287f61ecdb551775731eaaa5e15089b41cafa45` |
| `data/generated/thomas-generated-v3.json` | `6c358d57d8d18a7613a616bb69c29d0ef1f8f39592e333bc31e665e9646eb54c` |
| `data/generated/thomas-generated-v4.json` | `d34e6a94809f6666c3a0e5d65f13da7627f31f29b12d55e887201a96886530d1` |
| `data/generated/thomas-generated-v5.json` | `be7fb5997b19341e2d5741d6ffd2e6d3a709a5bc00f05c15c72eda645013815d` |
| `data/generated/eval-report-v5.json` | `cfa1d3beb7e4e841a958c08bee278546227f6c29db2a0dfe47e040c3f3c5c0bf` |
