# model-v5 follow-up

Status: section A is implemented on the v5 inference engine only. Legacy tracks (model-v1 through model-v4) keep the previous behavior. Section B is still deferred and needs a new training run.

This note records the 2026-12-02 root-cause audit. Do not turn these items into Thomas-specific decoder rules, and do not tune rerank weights on the exposed NT holdout or on Thomas to land them. Section B changes training inputs and needs a new run. Section A is general only where a later change can be shown without fitting the sayings named below.

Published model-v5 weights, the tokenizer, and `rerank-weights.json` are unchanged. The current Thomas and eval files are this decoder. The #49 copies remain in git history at `5a757ba`. The coverage-weight sweep was not run.

## A. Decode, rerank, agreement, inflector

Implemented for v5 decode, rerank, agreement, and the inflector. The sayings below are the audit observations, not fitting targets.

1. Optional Pass-1 constraints (`εἰμί` / `ὅς`) should not drop a higher-scoring hypothesis that already satisfies every hard loan. Relax `min_keep_bk` by the soft-constraint count, still filtered by `satisfies_hard_loans`. Seen on `thomas.87`, `thomas.0`, and `thomas.54`.
2. Do not count accented relative `οὗ` as a negation. Penalize extra Greek negations as well as missing ones. Count `ⲙⲏⲡⲱⲥ` as a Coptic negation event. Seen on `thomas.75`, `thomas.65`, `thomas.109`, `thomas.57`, and holdout `mark.4.19`.
3. Anchor Pass-2 `est_tgt` to Pass-1 BPE length. Allow gloss-corroborated `VSTAT` repairs down to `p >= 0.25`. `ϩⲁⲧⲛ` ("beside/near") does not hard-exclude `εὑρίσκω`; only pit/downward lemmas (`ϩⲓⲉⲓⲧ`, `ⲉⲥⲏⲧ`) do. A coverage-weight sweep belongs on NT dev only, and only if it stays a cheap rescore. Seen on `thomas.113`, `thomas.2`, `thomas.106`, `thomas.111`, `thomas.87`, and holdout `matthew.10.30` / `matthew.13.4`.
4. Three predicate-adjective gaps in `KoineAgreementCritic`: anarthrous `μακαρία ἐστίν μοναχός` (`thomas.49`), dative plural `μακαρία ἐστίν τοῖς πτωχοῖς` (`thomas.54`), and `ὑμεῖς μακαρία` (`thomas.68`).
5. A `|NPROP` gloss is a hard Pass-1 loan only when it transliterates that Coptic form, and then only in the singular. A capitalized gloss that does not transliterate stays soft. Add productive parses for `-ῶσιν` (`thomas.68`) and `-αίνω` → `-ανθήσεται` (`thomas.14`).

## B. Next retrain only

1. `CopticAnalyzer` tagging of `ⲛⲛⲉ` (`PREP+ART` vs `ANEGOPT`) and coordinated numerals.
2. Canonicalize the three unattested CCL `-εύω` etyma that have an attested Koine `-έω` sibling.
3. Light-verb compound cutoff for 3-character roots (`ⲣ-` / `ϯ-`).
4. Homograph guard on `native_gloss_hints` (`ⲛⲟⲉⲓⲕ`).
5. Short multi-sense verb calibration and an explicit plural-article cue.
6. Unpunctuated clause-boundary splitting and CCL inflectional sub-form lookup (`thomas.77`, `thomas.93`, `thomas.101`).
