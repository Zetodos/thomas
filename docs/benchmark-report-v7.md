# Benchmark Evaluation Report (`model-v7`: Clean Unified-Script PhilTa + GreTa T5-Koine)

Complete offline evaluation of **`model-v7`**, a clean foundational rebuild of the pretrained T5 v1.1 Coptic→Koine engine that **removes every inference-time special case and synthetic shortcut** from `model-v6` — **zero `<extra_id_7>` loanword hints, zero POS sentinels, zero RAG, zero synthetic back-translation, zero MBR heuristic, and zero verifier/agreement reranker weights (`w_mbr=0, w_ver=0, w_agree=0`)** — replacing them with unified Greek+Demotic script representation, decoder-protected L2-SP fine-tuning, general Coptic `ρ-/ϯ-` light-verb decompounding, true token-level ensemble beam search, and a pure 2-term Bayesian symmetric noisy channel (`log P(grc|cop) + 0.40 log P(cop|grc)`).

## Artifacts to Consume

- [`data/generated/thomas-generated-v7.json`](../data/generated/thomas-generated-v7.json) (`820,101` bytes, `4,092` Greek tokens across all `115` sayings `thomas.0..thomas.114`)
- [`data/generated/eval-report-v7.json`](../data/generated/eval-report-v7.json) (official `EvalReport` JSON covering NT Holdout 41 and full lacuna-aware P.Oxy. 1/654/655 spans)
- [`data/generated/eval-report-v7-extended.json`](../data/generated/eval-report-v7-extended.json) (NT Dev 51, NT Holdout 41, Challenge Suite 46, Locked Blind OT 120, P.Oxy. summary, sample sayings, and pure Bayesian weights)
- Sealed runtime & training package: [`python/zetodos_thomas/neural/t5_koine/`](../python/zetodos_thomas/neural/t5_koine/)
- Unsealed official benchmark & export harness: [`python/zetodos_thomas/eval/t5_benchmark.py`](../python/zetodos_thomas/eval/t5_benchmark.py)
- Pinned open-license manifests:
  - [`data/manifests/bowphs-philta.json`](../data/manifests/bowphs-philta.json) (`bowphs/PhilTa`, Apache-2.0, `8572ff520a1a7316fa99ee0c9cb80a30e451c55d`)
  - [`data/manifests/bowphs-greta.json`](../data/manifests/bowphs-greta.json) (`bowphs/GreTa`, Apache-2.0, `8fe5b7aa66ddda9fe7a7b8a397f0edd1ac5b5041`)
  - [`data/manifests/scriptorium-sahidic-lit.json`](../data/manifests/scriptorium-sahidic-lit.json) (238 open CC-BY / CC-BY-SA non-biblical Sahidic `.tt` files, strictly excluding Thomas & NC/ND)

> [!NOTE]
> The 6 trained bf16 `model-v7` checkpoints (`3× PhilTa 298M`: `philta_v7d_s42`, `philta_v7d_s137`, `philta_v7b_clean`; `3× GreTa 247.5M`: `greta_v7d_s42`, `greta_v7d_s137`, `greta_v7b_clean`) are kept out of Git LFS and reside locally under `data/local/model-v7/` (or `data/experiments/{philta,greta}_v7{d_s42,d_s137,b_clean}/best/`). All training, evaluation, and inference runs 100% offline in pure PyTorch + `safetensors` + `sentencepiece` (zero external LLM API calls).

## Honest Exposure & Leakage Disclosure

- **100% Thomas-Blind (`thomas_blind=True`):** Strictly zero Coptic or Greek *Gospel of Thomas* (Dilley) and zero DCLP P.Oxy. 1/654/655 fragments appear in fine-tuning, tokenizer extension, lexical alignment, or decoding. (Upstream `bowphs/PhilTa` and `bowphs/GreTa` pretraining contains zero Coptic and zero DCLP papyri; the minor Patrologia Graeca indirect patristic quotation caveat still applies to upstream Greek pretraining.)
- **Zero Gated / Non-Commercial Corpora:** Strictly excludes `GATED_DEFAULT_SOURCE_IDS` and any `CC-BY-NC` / `ND` / unknown-license literary files, enforced at ingest and by AST boundary tests (`tests/test_leakage_boundaries.py`).
- **Zero Synthetic Back-Translation or Distillation:** Unlike `model-v6`, `model-v7` trains exclusively on authentic human-authored bitext and open Greek prose (synthetic BT candidates were manually audited and discarded after surfacing dropped negations and pronoun distortions).
- **Greek-Side Base Pretraining Disclosure (`nt_exposed=True`, `swete_lxx=EXPOSED`):** Coptic-side fine-tuning strictly excludes NT Dev (`51`), NT Holdout (`41`), carved-out `ot_dev` (`150` verses), and all `blind-eval-v6-v1.json` OT books/chapters/Swete refs/Apophthegmata docs/5-grams. Upstream `PhilTa`/`GreTa` weights were pretrained on Ancient Greek corpora (Perseus / First1KGreek / Patrologia Graeca) containing Greek NT and LXX text. Therefore:
  - **P.Oxy. 1/654/655** and **Challenge Suite 46** are **100% Thomas-blind**,
  - **Locked Blind OT (120)** has **zero Coptic-side exposure** (Greek-side pretrained),
  - **NT Holdout (41)** is **Coptic-excluded / Greek-side pretrained** (and development-exposed across v1–v7 iterations).

## What Changed From `model-v6` to `model-v7` (Removing Band-Aids, Fixing Root Causes)

1. **Unified Greek + Demotic Script Tokenization (`tokenizer.py`):**
   - `model-v6` kept Coptic in separate Unicode codepoints (`U+2C80–U+2CFF`), forcing Greek loanwords in Coptic into separate subwords and requiring `<extra_id_7>` lookup hacks.
   - `model-v7` maps the 24 shared Greek letters in Coptic onto their Greek codepoints (`greekify_coptic`) while keeping only the 7 Demotic letters (`ϣϥϧϩϫϭϯ`) plus frequent native Coptic morphemes outside the 72,523-word base Greek vocabulary (`+2,173` pieces on PhilTa, `+2,206` on GreTa), warm-started with exact `1.000×` base L2-norm matching. Greek loanwords now flow directly through pretrained Ancient Greek representations with **zero `<extra_id_7>` special casing**.
2. **Decoder-Protected 2-Stage L2-SP Training & Anti-Overfitting (`train.py`):**
   - Replaced `model-v6`'s unconstrained high-LR fine-tuning (which caused catastrophic Greek decoder drift) with scale-invariant AdamW (`wd=0.0`), active per-parameter RMS grad clipping (`1.0`), scale-invariant L2-SP proximal anchoring (`anchor_strength=0.03`), `dropout=0.12`, exact `lerp_` differential stepping on base vs. new embeddings, and a 2-stage schedule (`Stage 1: 2 ep, dec=0.10, base_emb=0.05`; `Stage 2: 6 ep, dec=0.40, base_emb=0.25`).
   - Added stratified carved-out `ot_dev` (`150` verses, disjoint from `ot_train` and locked `blind-eval-v6-v1.json`) for multi-domain early stopping (`0.50 NT_DEV + 0.50 OT_DEV`), plus `21,054` blind-screened non-NT Koine unaccented→polytonic pairs (`TASK_UNACC_TO_GRC`, 50% with deterministic rough-breathing `→ ϩ`).
   - All 6 clean models converged without overfitting (`PhilTa v7d s42=0.6582 / s137=0.6547`, `PhilTa v7b=0.6579`; `GreTa v7d s42=0.6534 / s137=0.6498`, `GreTa v7b=0.6489`).
3. **General Coptic `ρ-/ϯ-` Light-Verb Morphological Decompounding (`corpus_builder.py`):**
   - Splits Sahidic light-verb prefixes (`ρ-`/`ϯ-`) off attested Greek verbal/nominal stems using general morphology (`25/25` = 100% precision on Thomas, `0/120` false positives on Blind OT, zero native Coptic words like `ραστε`/`ϯτων`/`ρϩοτε` touched), trained on the `v7d` seed pairs alongside unmodified `v7b` models.
4. **True Token-Level Ensemble Beam Search & Clean Inference (`model.py`, `decoder.py`):**
   - Fixed premature beam-search termination (proper optimal bound via `bound_len`), added `PhilTaT5Model.ensemble_beam_search()` averaging log-probs at every decoding step across same-vocab seed pairs (`PhilTa v7d s42+s137`, `GreTa v7d s42+s137`) with exact pre-softmax `repetition_penalty=1.05` and `no_repeat_ngram_size=5` parity.
   - Rewrote `split_glued_greek_words()` around Greek orthographic boundaries (fixing `v6` bugs that split valid inflected forms like `ζώσης`, `βαλεῖτε`, `κατακρινεῖτε`).
   - Added content-only monotonic sealed IBM lexical anchoring (`LexicalTranslationModel`, strictly NT+OT train-only) + bounded cross-attention interpolation for token-to-Coptic span alignment.
   - Simplified reranking from `v6`'s 5-term heuristic (`w_fwd=1.0, w_rev=0.90, w_mbr=0.30, w_ver=0.50`) to pure 2-term Bayes noisy channel: **`log P(grc|cop) + 0.40 log P(cop|grc)`** (`w_mbr=0, w_ver=0, w_agree=0`).

## Headline Benchmark Comparison (`model-v5` → `model-v6` → `model-v7`)

| Benchmark / Metric | `model-v5-s4-v1` | `model-v6` (4m + `<extra_id_7>` + RAG + BT + `w_ver=0.5`) | **`model-v7` (6m Clean Unified Noisy-Channel, zero hacks)** | Delta (`v7` vs `v6`) |
| --- | ---: | ---: | ---: | ---: |
| **NT Holdout (41) — Ord Content Lemma F1** | 0.6733 | 0.7239 | **0.7538** | **+0.0299** |
| NT Holdout (41) — Bag Content Lemma F1 | 0.7354 | 0.7711 | **0.7915** | **+0.0204** |
| NT Holdout (41) — Ord Inflected Surface F1 | 0.5702 | 0.6352 | **0.6554** | **+0.0202** |
| NT Holdout (41) — Morph Accuracy (matched lemmas) | 0.7741 | 0.8477 | **0.8502** | **+0.0025** |
| NT Holdout (41) — chrF++ | 0.5055 | 0.5762 | **0.5988** | **+0.0226** |
| **NT Holdout (41) — BLEU-4** | 0.2907 | 0.3856 | **0.4165** | **+0.0309** |
| **NT Dev (51) — Ord Lem / Morph / BLEU-4** | — | `0.7442` / `0.8377` / `0.4241` | **`0.7493` / `0.8635` / `0.4482`** | **+0.0051 / +0.0258 / +0.0241** |
| **Locked Blind OT (120, zero Coptic exposure) — Ord Lem F1** | *(v5 trained on OT)* | 0.5548 | **0.5845** | **+0.0297** |
| Locked Blind OT (120) — Ord Surface F1 | — | 0.4682 | **0.5040** | **+0.0358** |
| **Locked Blind OT (120) — chrF++ / BLEU-4** | — | `0.4346` / `0.1788` | **`0.4656` / `0.2135`** | **+0.0310 / +0.0347** |
| **P.Oxy. Non-Synoptic (7sp, zero-synoptic) — Content Lem F1** | 0.6165 | 0.6119 | **0.6815** | **+0.0696** |
| **P.Oxy. Non-Synoptic (7sp) — Ordered Lem F1** | 0.6165 | 0.5970 | **0.6519** | **+0.0549** |
| **P.Oxy. Non-Synoptic (7sp) — Surv.-Only Ord Lem F1** | 0.5760 | 0.5556 | **0.5984** | **+0.0428** |
| **P.Oxy. Non-Synoptic (7sp) — Clear Char F1 / 3-gram Recall** | `0.7465` / — | `0.7379` / `0.5930` | **`0.7879` / `0.6935`** | **+0.0500 / +0.1005** |
| **P.Oxy. Convergent (23sp) — Clear Char F1 / 3-gram Recall** | `0.7340` / `0.6102` | `0.7468` / `0.6266` | **`0.7541` / `0.6339`** | **+0.0073 / +0.0073** |
| P.Oxy. Convergent (23sp) — Content Lem F1 / Surv.-Only Ord F1 | `0.6328` / `0.4783` | `0.5977` / `0.4757` | **`0.6051`** / `0.4620` | `+0.0074` / `-0.0137` |
| P.Oxy. Divergent (6sp) — Surv.-Only Ord Lem F1 / Clear Char | `0.1538` / — | `0.2174` / `0.4186` | **`0.2326` / `0.4343`** | **+0.0152 / +0.0157** |
| **All 115 Thomas Sayings — Loanword Retention (lemma match)** | 99.6% *(forced)* | 89.4% *(with `<extra_id_7>`)* | **92.9% (236/254, zero hacks)** | **+3.5 pts** |
| **All 115 Thomas Sayings — Mean Morph Agreement Penalty** | 0.2217 (`95/115`) | 0.1674 (`99/115`) | **0.0978 (`104/115` zero-err)** | **-41.6% errors** |
| All 115 Thomas Sayings — Role Swap / Neg / Rep Sayings | `1 / 17 / 5` | `0 / 16 / 3` | **`0 / 13 / 3`** | **lowest `neg_err`** |
| **Challenge Suite (46, Thomas-blind)** | 43/46 (93.5%) | 45/46 *(with `w_ver=0.5`)* | **44/46 (95.7%, `w_ver=0`)** | `-1` *(zero verifier)* |

### Clean `v7` Ablation Progression (Zero Special-Casing)

| Clean `v7` Configuration | NT Holdout (41) Ord Lem / BLEU | Locked Blind OT (120) Ord Lem / chrF++ / BLEU | P.Oxy. Non-Synoptic (7sp) Content / Surv Ord / Clear Char | P.Oxy. Conv (23sp) Clear Char / 3-gram | All-115 Loanwords | All-115 Agreement (`zero/115`) |
| --- | --- | --- | --- | --- | ---: | ---: |
| `v7b 2m` (`PhilTa+GreTa`, no LV split, `r070_mbr`) | **`0.7623`** / `0.4089` | `0.5819` / `0.4554` / `0.2062` | `0.6718` / `0.5854` / `0.7718` | `0.7366` / `0.6248` | 91.7% | **`0.0804` (`106`)** |
| `v7d 2m` (seed 42, +LV split, `r040_mbr`) | `0.7481` / **`0.4308`** | `0.5631` / `0.4600` / `0.2065` | `0.6716` / `0.5714` / `0.7490` | `0.7345` / `0.6266` | **93.3%** | `0.1239` (`102`) |
| `v7d 4m` (`2×P+2×G` token-ens, `r040_mbr`) | `0.7437` / `0.4146` | **`0.5862`** / `0.4654` / `0.2122` | `0.6667` / `0.5806` / `0.7755` | `0.7525` / `0.6302` | 92.5% | `0.1413` (`101`) |
| **`v7bd 6m` (`model-v7`, `nc_r040_no_mbr`)** | `0.7538` / `0.4165` | `0.5845` / **`0.4656`** / **`0.2135`** | **`0.6815` / `0.5984` / `0.7879`** | **`0.7541` / `0.6339`** | `92.9%` | `0.0978` (`104`) |

## Notable Qualitative Improvements (`model-v6` → `model-v7`)

- **`thomas.0` (Prologue):** Recovers `ὁ Δίδυμος Ἰούδας Θωμᾶς` (`v6` dropped `Δίδυμος`) alongside P.Oxy. 654 `οὗτοι οἱ λόγοι ... οὕς ἐλάλησεν Ἰησοῦς ὁ ζῶν`.
- **`thomas.2` (Seek and Find):** `1.000` surviving character F1 on `thomas.2.poxy654.a` (`μή παυσάσθω ὁ ζητῶν ἕως εὕρῃ καί ὅταν εὕρῃ`, eliminating `v6`'s duplicate `ὁ ζητῶν καί ζητῶν`).
- **`thomas.30` (Three Gods):** Recovers `ὅπου εἰσίν τρεῖς θεοί ἐκεῖ εἰσιν θεοί ὅπου δέ δύο ἤ εἷς ἐγώ εἰμι μετ’ αὐτοῦ` (`v6` misread `τρεῖς` as `δύο`).
- **`thomas.36` (Do Not Worry):** Matches P.Oxy. 655 word-for-word (`μή μεριμνήσητε ἀπό πρωί ἕως ἑσπέρας καί ἀπό ἑσπέρας ἕως πρωί τί ἐνδύσεσθε`, `char=0.909`).
- **`thomas.77` (Split the Wood, Lift the Stone):** Eliminates `v6`'s Psalm 22:17 hallucination (`ὤρυξαν χεῖράς μου καί πόδας μου`) and recovers `ἐγώ εἰμι τό φῶς τό ἐπάνω πάντων ... ἐγώ σχίσω ξύλα ἐγώ τίθημι τόν λίθον καί εὑρήσετέ με ἐκεῖ`.
- **`thomas.98` (Assassin Parable):** Recovers `ἀνθρώπῳ θέλοντι ἀποκτεῖναι ἄνθρωπον πλούσιον ... τήν ῥομφαίαν ἐν τῇ οἰκίᾳ αὐτοῦ ... τόν τοῖχον ἵνα γνῷ ὅτι ἰσχύει ἡ χείρ αὐτοῦ` (vs. earlier hallucinations about "wanting to die" and "sowing grain").
- **`thomas.102` (Dog in the Manger):** Recovers `οὐαί αὐτοῖς οἱ Φαρισαῖοι ... κύνα ἐπί φάτνης ὄνων`.

### Honest Residual Limitations Remaining in `model-v7`

- **Rare non-NT/OT Coptic nouns & idioms** remain parallel-data-limited: `thomas.26` (`ⲥⲟⲉⲓ` "beam" → repeats `κάρφος` rather than `δοκός`), `thomas.96` (`ⲑⲁⲃ` "leaven" → `σείρ` and `ϣⲱⲧⲉ` "dough" → `φρέατι` "well"), and `thomas.31` (omits leading `οὐκ ἔστιν` before `προφήτης δεκτός`).
- **Synoptic prior attraction** on a few sayings (`thomas.93` `κοπρίαν` pulled toward `κάμινον τοῦ πυρός` via Matthew 7:6 / 13:42 prior; `thomas.17` duplicates `οὖς/ὦτα οὐκ ἤκουσεν` in place of `χεῖρ οὐκ ἥψατο`).
- **Remaining `18/254` missed loanwords** (zero `<extra_id_7>`): mostly rare/non-NT stems (`ⲣⲡⲁⲣⲁⲅⲉ`, `ⲣϩⲩⲃⲣⲓⲍⲉ`, `ⲙⲉⲅⲓⲥⲧⲁⲛⲟⲥ`, `ⲫⲟⲣⲧⲓⲟⲛ`, `ⲣⲭⲣⲱ`) or natural Koine synonyms (`κακός` → `πονηρός`, `ἀναχωρέω` → `ἀπῆλθεν`).

## Reproduction Commands

```bash
# 1. Train PhilTa v7d (seeds 42 & 137) and GreTa v7d (seeds 42 & 137)
for SEED in 42 137; do
  .venv/bin/python -m zetodos_thomas.neural.t5_koine.train \
    --clean-v7 --device mps --out-dir data/experiments/philta_v7d_s${SEED} \
    --stage1-epochs 2 --stage2-epochs 6 --base-rel-lr 1.0e-3 \
    --dropout 0.12 --anchor-strength 0.03 --max-tokens 3072 \
    --max-batch 24 --grad-accum 2 --seed ${SEED}

  .venv/bin/python -m zetodos_thomas.neural.t5_koine.train \
    --clean-v7 --skip-english --device mps \
    --base-model-dir data/downloads/greta \
    --out-dir data/experiments/greta_v7d_s${SEED} \
    --stage1-epochs 2 --stage2-epochs 6 --base-rel-lr 1.0e-3 \
    --dropout 0.12 --anchor-strength 0.03 --max-tokens 3072 \
    --max-batch 24 --grad-accum 2 --seed ${SEED}
done

# 2. Evaluate & export official model-v7 artifacts (pure 2-term Bayes noisy channel)
.venv/bin/python -m zetodos_thomas.eval.t5_benchmark \
  --model-track v7 --device mps \
  --eval-report-out data/generated/eval-report-v7.json \
  --extended-out data/generated/eval-report-v7-extended.json \
  --generate-thomas-out data/generated/thomas-generated-v7.json

# 3. Offline CLI reconstruction once local checkpoints are present
.venv/bin/thomas reconstruct run --model v7 --saying thomas.77
.venv/bin/thomas reconstruct inspect --model v7 --saying thomas.77
```
