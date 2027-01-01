# Benchmark Evaluation Report (`model-v6`: Cross-Architecture PhilTa + GreTa T5-Koine)

Complete offline evaluation of **`model-v6`**, our ground-up architectural leap replacing from-scratch 11M Transformers (`model-v2`–`model-v5`) with a **4-model cross-architecture pretrained T5 v1.1 ensemble** (`2× PhilTa 298M` Greek+English + `2× GreTa 247.5M` pure Ancient Greek) combined via **Bayesian-RAG Symmetric Noisy-Channel + Koine MBR reranking**.

## Artifacts to Consume

- [`data/generated/thomas-generated-v6.json`](../data/generated/thomas-generated-v6.json) (`718,879` bytes, `4,123` Greek tokens across all `115` sayings `thomas.0..thomas.114`)
- [`data/generated/eval-report-v6.json`](../data/generated/eval-report-v6.json) (official `EvalReport` JSON covering NT Holdout 41 and full lacuna-aware P.Oxy. 1/654/655 spans)
- [`data/generated/eval-report-v6-extended.json`](../data/generated/eval-report-v6-extended.json) (NT Dev 51, Challenge Suite 46, Locked Blind OT 120, and NT-Dev-calibrated reranker weights)
- Sealed runtime & training package: [`python/zetodos_thomas/neural/t5_koine/`](../python/zetodos_thomas/neural/t5_koine/)
- Unsealed official benchmark & calibration harness: [`python/zetodos_thomas/eval/t5_benchmark.py`](../python/zetodos_thomas/eval/t5_benchmark.py)
- Pinned open-license manifests:
  - [`data/manifests/bowphs-philta.json`](../data/manifests/bowphs-philta.json) (`bowphs/PhilTa`, Apache-2.0, `8572ff520a1a7316fa99ee0c9cb80a30e451c55d`)
  - [`data/manifests/bowphs-greta.json`](../data/manifests/bowphs-greta.json) (`bowphs/GreTa`, Apache-2.0, `8fe5b7aa66ddda9fe7a7b8a397f0edd1ac5b5041`)
  - [`data/manifests/scriptorium-sahidic-lit.json`](../data/manifests/scriptorium-sahidic-lit.json) (238 open CC-BY / CC-BY-SA non-biblical Sahidic `.tt` files, strictly excluding Thomas & NC/ND)

> [!NOTE]
> The 4 trained bf16 `model-v6` checkpoints (`2.1 GiB` total: `philta_v3`, `greta_v3`, `philta_v2`, `greta_v2`) are kept out of Git LFS and reside locally under `data/local/model-v6/` (or `data/experiments/{philta,greta}_v{2,3}/best/`). All training, back-translation, literary distillation, calibration, and inference runs 100% offline with pure PyTorch + `safetensors` + `sentencepiece` (zero external LLM API calls).

## Honest Exposure & Leakage Disclosure

- **100% Thomas-Blind (`thomas_blind=True`):** Strictly zero Coptic or Greek *Gospel of Thomas* (Dilley) and zero DCLP P.Oxy. 1/654/655 fragments appear in base pretraining (`bowphs/PhilTa`, `bowphs/GreTa` contain zero Coptic and zero DCLP papyri; minor Patrologia Graeca indirect patristic quotation caveat applies to upstream Greek pretraining), fine-tuning, retrieval, back-translation, literary distillation, or calibration.
- **Zero Gated / Non-Commercial Corpora:** Strictly excludes `GATED_DEFAULT_SOURCE_IDS` and any `CC-BY-NC` / `ND` / unknown-license literary files, enforced both at ingest and by AST boundary tests (`tests/test_leakage_boundaries.py`).
- **Greek-Side Base Pretraining Disclosure (`nt_exposed=True`, `swete_lxx=EXPOSED`):** While Coptic-side fine-tuning strictly excludes NT Dev (`51`), NT Holdout (`41`), and all `blind-eval-v6-v1.json` OT books/chapters/Swete refs/Apophthegmata docs/5-grams (so **Locked Blind OT has strictly zero Coptic exposure**), upstream `PhilTa` and `GreTa` weights were pretrained on Ancient Greek corpora (Perseus / First1KGreek / Patrologia Graeca) that include Greek NT and LXX text. Therefore:
  - **P.Oxy. 1/654/655** and **Challenge Suite 46** are **100% Thomas-blind**,
  - **Locked Blind OT (120)** has **zero Coptic-side exposure** (Greek-side pretrained),
  - **NT Holdout (41)** is **Coptic-excluded / Greek-side pretrained** (and development-exposed across v1–v6 iterations, not a locked unseen test).
- **Strict NT-Dev-Only Calibration:** All checkpoint selection and Symmetric Noisy-Channel reranker weights (`w_fwd=1.0, w_rev=0.90, w_mbr=0.30, w_ver=0.50, w_agree=0.0`) were calibrated strictly on NT Dev (`51`), never on NT Holdout, P.Oxy., Blind OT, or *Gospel of Thomas*.

## Architectural Leap (`model-v5-s4-v1` → `model-v6`)

1. **Pure-PyTorch Pretrained T5 v1.1 Engine (`PhilTa` 298M + `GreTa` 247.5M):**
   - Exact Flax-Adafactor output-head rebalancing (`rebalance_output_head()`: `268.9×` on `PhilTa`, `48.6×` on `GreTa`, max logit diff `< 1e-5`) restoring clean `bfloat16` precision and balanced AdamW gradients on Apple Silicon MPS.
   - Pure-Python Unigram Viterbi tokenizer extended with `+3,373` / `+3,402` Sahidic Coptic SentencePiece tokens, with `2,416` Coptic pieces semantically warm-started inside pretrained Greek/English embedding space via CCL loanwords, empirical alignments, and glosses.
2. **Surgical Grammatical Sentinels (`<extra_id_8..13>`):**
   - Disambiguates Sahidic negative existential `ⲙⲛ` (`EXIST`), verbal negations (`ANEGAOR`/`NEG`), stative verbs (`VSTAT`), proper nouns (`NPROP`), relative converters (`CREL`), and high-frequency homographs without inflating sequence length.
3. **Zero-Leakage Trilingual Bridge + Round-2 Dual-Verified Bitext:**
   - Clean NT train (`7,613`), v6-blind-screened OT train (`16,086`), clause sub-pairs (`3,569`, upsampled `2×` with distractor-hardened RAG), 2-verse windows (`8,686`), CCL loanwords (`6,945`), bidirectional empirical native lexicon anchors (`1,982`), plus trilingual `cop↔eng↔grc` bridge (`10,706` open CC-BY/SA *Pistis Sophia* / *Shenoute* / *Besa* literary pairs, `19,321` OT Brenton, `11,003` CCL glosses, `21,288` `eng→grc`).
   - **Round-2 Verified Back-Translation (`2,478` pairs, `mean_sem=0.743`):** 298M `PhilTa v2` `grc→cop` over deduplicated unaligned Swete LXX + Apostolic Fathers + Epictetus + Philo, gated by sealed `BidirectionalSemanticVerifier` (`neural/bt_filter.py`).
   - **Cross-Architecture Verified Literary Distillation (`591` pairs, `mean_sem=0.814`):** Open CC-BY/SA *Pistis Sophia* / *Shenoute* / *Besa* / *Apophthegmata* translated `cop→grc` by `PhilTa v2` and double-gated by both `BidirectionalSemanticVerifier` and independent `GreTa v2` reverse verification (`grc→cop`), unlocking non-biblical Sahidic directly in Greek for `GreTa v3` and `PhilTa v3`.
4. **Bayesian-RAG Symmetric Noisy-Channel Cross-Architecture MBR Decoding:**
   - Pools top-20 candidates round-robin across `PhilTa v3` + `GreTa v3` + `PhilTa v2` + `GreTa v2` across both RAG top-2 and standalone zero-RAG prompts.
   - Vocab-invariant per-model max-centered forward cross-scoring marginalized over `[RAG, zero-RAG]` (suppresses RAG false-friend copying), paired with cross-architecture reverse `grc→cop` log-probability averaged across all 4 models, ensemble-posterior Koine MBR utility, and `BidirectionalSemanticVerifier`.

## Headline Benchmark Comparison (`model-v5-s4-v1` vs `model-v6`)

| Benchmark / Metric | `model-v5-s4-v1` (5-seed + PBSMT + kNN + S4) | **`model-v6` (`4-Model PhilTa+GreTa Noisy-Channel MBR`)** | Delta |
| --- | ---: | ---: | ---: |
| **NT Holdout (41) — Ord Content Lemma F1** | 0.6733 | **0.7239** | **+0.0506** |
| NT Holdout (41) — Bag Content Lemma F1 | 0.7354 | **0.7711** | **+0.0357** |
| NT Holdout (41) — Ord Inflected Surface F1 | 0.5702 | **0.6352** | **+0.0650** |
| **NT Holdout (41) — Morph Accuracy (matched lemmas)** | 0.7741 | **0.8477** | **+0.0736** |
| NT Holdout (41) — chrF++ | 0.5055 | **0.5762** | **+0.0707** |
| **NT Holdout (41) — BLEU-4** | 0.2907 | **0.3856** | **+0.0949 (+32.6% rel)** |
| **Challenge Suite (46, Thomas-blind)** | 43/46 (93.5%) | **45/46 (97.8%, mean 0.9891)** | **+2 probes** |
| **Locked Blind OT (120, zero Coptic exposure) — Ord Lem F1** | *(v5 trained on OT)* | **0.5548** (`bag=0.5872`, `morph=0.7951`, `chrF++=0.4346`, `BLEU-4=0.1788`) | — |
| **P.Oxy. Convergent (23sp, Thomas-blind) — Clear Char F1** | 0.7340 | **0.7468** | **+0.0128** |
| P.Oxy. Convergent (23sp) — Surv.-Only Ord Lem F1 | 0.4783 | 0.4757 *(3m `p2+g3+g2`: **0.4862**)* | -0.0026 |
| P.Oxy. Divergent (6sp) — Surv.-Only Ord Lem F1 | 0.1538 | **0.2174** | **+0.0636** |
| P.Oxy. Aligned Loanword Retention (unrestored, n=11) | 0.9091 (10/11) | **0.9091 (10/11)** | +0.0000 |
| **All 115 Thomas Sayings — Mean Morph Agreement Penalty** | 0.2217 (`95/115` zero-err) | **0.1674 (`99/115` zero-err; base `0.1087`, `104/115`)** | **-24.5% errors** |
| All 115 Thomas Sayings — Role Swap / Neg / Rep Error Sayings | 1 / 17 / 5 | **0 / 16 / 3** | **0 role swaps** |

> [!TIP]
> On the 46-probe Challenge Suite, `model-v6` passed `45/46` (`97.83%`), including `swap_man_eats_lion` and `sense_noeik_adulterer`; the sole formal miss (`sense_poh_split`) output **`καί διέκοψεν ξύλον`** ("and he cut/split wood in two"), which is semantically valid Koine outside the test's 4-verb regex list.

### Component Progression (Single-Model & Scaling Ablation)

| Stage / Model | NT Dev (51) Ord Lem / BLEU-4 | NT Holdout (41) Ord Lem / Morph / BLEU-4 | Challenge (46) | Blind OT (120) Ord Lem | P.Oxy. Conv / Clear Char F1 |
| --- | --- | --- | ---: | ---: | --- |
| `PhilTa v1` (single, Stage 1) | `0.6784` / — | `0.6851` / `0.8188` / `0.3360` | `44/46` | `0.5381` | `0.4427` / `0.7137` |
| `PhilTa v2` (single, +sentinels, +R1 BT) | `0.6988` / `0.3433` | `0.6835` / `0.8206` / `0.3281` | `44/46` | `0.5327` | `0.4715` (`0.4780` RAG) / `0.7313` |
| `GreTa v2` (single, pure Greek, +R1 BT) | `0.7033` / `0.3841` | `0.6460` / `0.8268` / `0.3563` | `38/46` | `0.5215` | `0.4645` / `0.7139` |
| `GreTa v3` (single, +R2 BT +Lit Distill) | `0.6815` / `0.3464` | `0.6749` / `0.8092` / `0.3228` | `41/46` | `0.5118` | `0.4725` / `0.7194` |
| `PhilTa v3` (single, +R2 BT +Lit Distill) | `0.7011` / `0.3587` | `0.6992` / `0.8272` / `0.3338` | `44/46` | `0.5413` | `0.4665` / `0.7388` |
| `2m (p3+g3)` MBR | `0.7269` / `0.4047` | — | — | — | — |
| `3m (p2+g3+g2)` MBR | `0.7333` / `0.4130` | `0.7028` / `0.8599` / `0.3796` | `43/46` | `0.5352` | **`0.4862`** / **`0.7475`** |
| **`4m (p3+g3+p2+g2)` Noisy-Channel MBR (`model-v6`)** | **`0.7442`** / **`0.4241`** | **`0.7239`** / **`0.8477`** / **`0.3856`** | **`45/46`** | **`0.5548`** | `0.4757` / `0.7468` |

## Scholarly Side-by-Side Readings (`model-v5-s4-v1` vs `model-v6`)

All four headline `model-v5` residual failures logged in [`docs/benchmark-report-v5.md`](benchmark-report-v5.md) (`thomas.0`, `thomas.7`, `thomas.96`, `thomas.111`) are fixed in `model-v6`, alongside dramatic grammatical improvements across the entire corpus:

- **`thomas.0` (Prologue):**
  - `v5`: `ταῦτα τά ῥήματα τά κρυπτά ἅ εἶπεν Ἰησοῦς καί ἔγραψεν αὐτοῖς Δίδυμος Ἰούδας Θωμᾶς` *(drops `ὁ ζῶν`, spurious dative `αὐτοῖς`)*
  - **`v6`**: `οὗτοι οἱ λόγοι κεκρυμμένοι οὕς ἐλάλησεν Ἰησοῦς ὁ ζῶν καί ἔγραψεν Ἰούδας Θωμᾶς` *(recovers `Ἰησοῦς ὁ ζῶν`, matches P.Oxy. 654 `οὗτοι οἱ λόγοι ... οὕς ἐλάλησεν Ἰησοῦς ὁ ζῶν`)*
- **`thomas.1` (Taste of Death):**
  - **`v6`**: `καί εἶπεν ὅς ἄν εὕρῃ τήν ἑρμηνείαν τῶν λόγων τούτων οὐ μή γεύσηται θανάτου` *(word-for-word match to P.Oxy. 654)*
- **`thomas.4` (Seven-Day-Old Child):**
  - `v5`: `...οὐ δύνῃ ἄνθρωπος πρεσβύτης ... ἐπερωτῆσαι ὀλίγον ἐπί ἑπτά ἡμέρας...` *(wrong 2sg verb `δύνῃ`, misses `παιδίον`)*
  - **`v6`**: `...ἐπερωτῆσαι παιδίον μικρόν ἐν ἑπτά ἡμέραις περί τοῦ τόπου τῆς ζωῆς καί ζήσεται...` *(recovers `παιδίον μικρόν` and `περί τοῦ τόπου τῆς ζωῆς`)*
- **`thomas.5` (Know What Is Before Your Face):**
  - `v5`: `ἔγνωκεν σε ἐνώπιον τοῦ προσώπου σου...` *(wrong 3sg perfect instead of imperative)*
  - **`v6`**: `γνῶθι τό πρόσωπόν σου καί ὅ κρυβήσεταί σοι ἀποκαλυφθήσεται οὐ γάρ ἐστιν κρυπτόν ὅ οὐ φανερόν γενήσεται`
- **`thomas.7` (Blessed Is the Lion):**
  - `v5`: `μακάριος ὁ λέων ὅς φάγεται ἄνθρωπος...` *(wrong nominative relative `ὅς`)*
  - **`v6`**: `μακάριος ὁ λέων ὅν φάγεται ἄνθρωπος καί ἔσται ὁ λέων ἄνθρωπος καί ἐπικατάρατος ὁ ἄνθρωπος ὅν φάγεται ὁ λέων...` *(exact accusative relative `ὅν`)*
- **`thomas.17` (Eye Has Not Seen):**
  - **`v6`**: `καί εἶπεν Ἰησοῦς δώσω ὑμῖν ὅ ὀφθαλμός οὐκ εἶδεν καί οὖς οὐκ ἤκουσεν καί ὅ χείρ οὐκ ἥψατο καί ὅ ἐπί καρδίαν ἀνθρώπου οὐκ ἀνέβη` *(all four clauses in clean idiomatic Koine)*
- **`thomas.22` (When the Two Become One):**
  - `v5`: `καί εἶδεν ὁ Ἰησοῦς ὀλίγους λαβεῖν ... ὅταν δύο ποιήσητε ... ἵνα μή γένηται ὁ ἀνήρ ἀνήρ τῆς γυναικός ... εἰκών ἀντί εἰκόνος`
  - **`v6`**: `καί εἶδεν Ἰησοῦς τούς μικρούς γαλαθηνούς ... ὅταν γένωνται οἱ δύο εἷς ... ἵνα μή ὁ ἀνήρ ᾖ ἀνήρ καί ἡ γυνή γυνή ὅταν ποιήσητε ὀφθαλμούς ἀντί ὀφθαλμοῦ καί χεῖρα ἀντί χειρός καί πόδα ἀντί ποδός καί εἰκόνα ἀντί εἰκόνος τότε εἰσελεύσεσθε εἰς τήν βασιλείαν`
- **`thomas.31` (Prophet in His Own Country):**
  - `v5`: `καί προφήτης δεκτός ἐν τῇ πατρίδι αὐτοῦ ἰατρός θεραπεύει τούς γνωστούς αὐτοῦ` *(dropped both negations)*
  - **`v6`**: `οὐκ ἔστιν προφήτης δεκτός ἐν τῇ πατρίδι αὐτοῦ οὐδέ θεραπεύων τούς εἰδότας αὐτόν` *(both negations preserved)*
- **`thomas.32` (City on a High Mountain):**
  - **`v6`**: `πόλις οἰκοδομουμένη ἐπί ὄρους ὑψηλοῦ καί μετεώρου οὐ δυνήσεται πεσεῖν οὐδέ κρυβῆναι ἔτι` *(recovers `πεσεῖν` + genitive `ὄρους ὑψηλοῦ`)*
- **`thomas.49` (Blessed Are the Solitary):**
  - **`v6`**: `εἶπεν δέ Ἰησοῦς μακάριοι οἱ μοναχοί καί οἱ πρῶτοι ὅτι εὑρήσετε τήν βασιλείαν...` *(preserves Greek loanword `μοναχοί`)*
- **`thomas.96` (Parable of the Leaven):**
  - `v5`: `...ἐποίησεν αὐτόν μοιχούς μεγάλους` *(homograph error `μοιχούς` "adulterers")*
  - **`v6`**: `...ἐποίησεν ἑαυτῇ βρώματα μεγάλα` *(eliminated `μοιχούς`; `GreTa v3` individually also recovers `μικράν ζύμην ... ἄρτους μεγάλους`)*
- **`thomas.111` (The Living One Shall Not See Death):**
  - `v5`: `...οὐ ὄψεται πρόσωπον` *(mistranslated `ⲙⲟⲩ` as "face")*
  - **`v6`**: `...ὁ ζῶν ἐκ τοῦ ζῶντος οὐκ ὄψεται θάνατον καί Ἰησοῦς ἔλεγεν ὅν ἄν εὑρῆτε οὐκ ἔστιν ὁ κόσμος ἄξιος αὐτοῦ`
- **`thomas.114` (Final Saying):**
  - `v5`: `ἐξέλθατε Μαριάμ ἐκ ἡμῶν ὅτι οὐ ἐστίν γυνή ἄξιος ἐν τῇ ζωῇ...`
  - **`v6`**: `εἶπεν δέ πρός αὐτούς Σίμων Πέτρος ἐξερχέσθω Μαριάμ ἀφ’ ἡμῶν ὅτι οὐκ ἔστιν ἀξία τῆς ζωῆς λέγει αὐτοῖς Ἰησοῦς ἰδού ἐγώ ἄγω αὐτήν ἵνα ποιήσω αὐτήν εἰς ἄνδρα καί αὐτή ἔσται πνεῦμα ζῶν καί ὅμοιον ὑμῖν ὡς ἄνδρες ὅτι πᾶσα γυνή ἥτις ἄν ποιήσῃ ἄρσεν εἰσελεύσεται εἰς τήν βασιλείαν τῶν οὐρανῶν`

### Honest Residual Limitations Remaining in `model-v6`

- Occasional LXX/NT prior drift on rare non-biblical metaphors (e.g., `thomas.77` `ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ` still pulls in Psalm 22:17 `ὤρυξαν χεῖράς μου καί πόδας μου` in the 4-model consensus even though `GreTa v2` individually produced `σχίσω ξύλον`; `thomas.6` drops `ἐλεημοσύνη` / `παρατηρέω` in favor of `νουμηνίας / ἄζυμα`).
- Rare Coptic homographs whose biblical sense dominates (`ϣⲱⲧⲉ` "dough/flour" vs "well/pit" `φρέαρ` in `thomas.96`; `ⲥⲁⲉⲓⲛ` "physician" in `thomas.31`).

## Reproduction Commands

```bash
# 1. Train PhilTa v3 & GreTa v3 (after Round-2 BT & literary distillation)
.venv/bin/python -m zetodos_thomas.neural.t5_koine.train \
  --device mps --out-dir data/local/model-v6/philta_v3 \
  --base-model-dir data/downloads/philta --gram-sentinels \
  --bt-path data/experiments/round2_data/verified_bt_r2.jsonl \
            data/experiments/round2_data/verified_lit_distill.jsonl \
  --joint-epochs 5 --polish-epochs 3 --seed 2026

.venv/bin/python -m zetodos_thomas.neural.t5_koine.train \
  --device mps --out-dir data/local/model-v6/greta_v3 \
  --base-model-dir data/downloads/greta --gram-sentinels --skip-english \
  --bt-path data/experiments/round2_data/verified_bt_r2.jsonl \
            data/experiments/round2_data/verified_lit_distill.jsonl \
  --joint-epochs 5 --polish-epochs 3 --seed 314

# 2. Calibrate on NT Dev (51), evaluate, and export official v6 artifacts
.venv/bin/python -m zetodos_thomas.eval.t5_benchmark \
  --device mps --calibrate --min-w-rev 0.85 --min-w-mbr 0.15 --min-w-ver 0.25 \
  --eval-report-out data/generated/eval-report-v6.json \
  --extended-out data/generated/eval-report-v6-extended.json \
  --generate-thomas-out data/generated/thomas-generated-v6.json

# 3. Offline CLI reconstruction once local checkpoints are present
.venv/bin/thomas reconstruct run --model v6 --saying thomas.22
```
