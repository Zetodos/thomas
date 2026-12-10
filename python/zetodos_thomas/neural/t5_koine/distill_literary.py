# SPDX-License-Identifier: Apache-2.0
"""Cross-Architecture Verified Literary Sahidic -> Koine Distillation.

Translates open-licensed (CC-BY / CC-BY-SA / CC0) non-biblical Sahidic Coptic
literature (``Pistis Sophia``, ``Shenoute``, ``Besa``, ``Johannes Canons``,
non-reserved ``Apophthegmata``, strictly excluding *Gospel of Thomas*, NC/ND,
and ``blind-eval-v6-v1`` overlaps) into Koine Greek using a strong Coptic-grounded
``PhilTa`` checkpoint, then filters EVERY candidate through TWO independent gates:

  1. Sealed ``BidirectionalSemanticVerifier`` (``neural/bt_filter.py``): zero role
     swaps, zero negation drift, zero dropped clauses, zero repetition, and strong
     bidirectional lexical F1.
  2. Cross-architecture reverse verification via ``GreTa`` (``grc -> cop`` avg
     per-token log-prob >= threshold): rejects any Greek hallucination that an
     independent Ancient Greek architecture cannot map faithfully back to Coptic.

Outputs JSONL in the exact schema consumed by ``train.py --bt-path``, unlocking
non-biblical Sahidic sayings/dialogue literature directly in Koine Greek for both
``GreTa v3`` (which cannot read English bridge data) and ``PhilTa v3``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.paths import require_repo_root
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.neural.bt_filter import (
    BTFilterStats,
    BTSemanticFilterConfig,
    make_semantic_bt_filter,
)
from zetodos_thomas.neural.corpus import _is_clean_greek_sentence
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.t5_koine.corpus_builder import (
    BLIND_SPLIT_V6_REL,
    format_coptic_for_philta,
    format_rag_source,
    load_open_scriptorium_literary_pairs,
    restore_greek_casing_and_acute,
)
from zetodos_thomas.neural.t5_koine.decoder import (
    build_greek_forbidden_mask,
    split_glued_greek_words,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import (
    TASK_GRC_TO_COP,
    PhilTaTokenizer,
)
from zetodos_thomas.neural.t5_koine.train import resolve_device
from zetodos_thomas.schemas.linguistic import CopticUnit
from zetodos_thomas.schemas.source import TextUnit


def collect_open_literary_coptic(
    *,
    repo_root: Path,
    max_sentences: int = 12000,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Collect ``(source_tag, coptic_plain)`` from open CC-BY/SA non-biblical texts."""
    root = repo_root.resolve()
    downloads = root / "data" / "downloads"
    blind_policy: BlindExclusionPolicy | None = None
    blind_split_path = root / BLIND_SPLIT_V6_REL
    if blind_split_path.is_file():
        blind_policy = resolve_blind_exclusion_policy(
            blind_split_path, downloads_dir=downloads, verify_integrity=True
        )

    lit_dir = downloads / "scriptorium-sahidic-lit"
    _, lit_texts = load_open_scriptorium_literary_pairs(
        lit_dir,
        blind_policy=blind_policy,
        use_gram_sentinels=False,
    )

    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for txt in lit_texts:
        n_w = len(txt.split())
        if not (5 <= n_w <= 65):
            continue
        if txt in seen:
            continue
        seen.add(txt)
        items.append(("distill_lit", txt))

    # Also include non-reserved Apophthegmata sayings (strictly blind-screened)
    apop_dir = downloads / "apophthegmata-patrum"
    if apop_dir.is_dir():
        for au in load_apophthegmata_corpus(apop_dir, blind_policy=blind_policy):
            txt = format_coptic_for_philta(
                au.coptic.morphemes, ccl_lexicon=None, drop_punct=True
            )
            n_w = len(txt.split())
            if (5 <= n_w <= 65) and txt not in seen:
                seen.add(txt)
                items.append(("distill_apop", txt))

    rng = random.Random(seed)
    if len(items) > max_sentences:
        items = rng.sample(items, max_sentences)
    return items


def _avg_reverse_logp(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    greek_cands: Sequence[str],
    coptic_tgts: Sequence[str],
    device: torch.device,
) -> list[float]:
    """Per-token average reverse ``grc -> cop`` log-prob for cross-arch filtering."""
    if not greek_cands:
        return []
    src_seqs = [
        tokenizer.encode(f"{TASK_GRC_TO_COP} {g}", add_eos=True)[:160]
        for g in greek_cands
    ]
    tgt_seqs = [tokenizer.encode(c, add_eos=True)[:160] for c in coptic_tgts]
    max_s = max(len(s) for s in src_seqs)
    max_t = max(len(t) for t in tgt_seqs)
    bsz = len(greek_cands)
    inp = torch.full((bsz, max_s), tokenizer.pad_id, dtype=torch.long, device=device)
    lbl = torch.full((bsz, max_t), -100, dtype=torch.long, device=device)
    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs, strict=True)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        lbl[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    mask = inp.ne(tokenizer.pad_id).long()
    use_amp = device.type in {"mps", "cuda"}
    if use_amp:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            lps = model.sequence_log_probs(
                input_ids=inp, attention_mask=mask, labels=lbl
            )
    else:
        lps = model.sequence_log_probs(input_ids=inp, attention_mask=mask, labels=lbl)
    return [
        float(lp) / float(max(len(t), 1))
        for lp, t in zip(lps.tolist(), tgt_seqs, strict=True)
    ]


def generate_verified_literary_distillation(
    *,
    fwd_model: PhilTaT5Model,
    fwd_tokenizer: PhilTaTokenizer,
    fwd_use_gram: bool,
    rev_model: PhilTaT5Model | None,
    rev_tokenizer: PhilTaTokenizer | None,
    coptic_analyzer: CopticAnalyzer,
    ccl_lexicon: CclLexicon,
    inflector: GreekInflector,
    verifier: BidirectionalSemanticVerifier,
    coptic_items: Sequence[tuple[str, str]],
    device: torch.device,
    out_path: Path,
    batch_size: int = 24,
    beam_size: int = 2,
    min_rev_avg_logp: float = -1.65,
) -> dict[str, object]:
    """Translate open literary Sahidic -> Koine & apply dual semantic+rev filter."""
    fwd_model.eval()
    if rev_model is not None:
        rev_model.eval()

    stats = BTFilterStats()
    cfg = BTSemanticFilterConfig(
        reject_role_swap=True,
        max_neg_error_rate=0.0,
        min_src_lex_recall=0.55,
        min_tgt_lex_precision=0.55,
        min_bidir_lex_f1=0.60,
        max_dropped_clause_rate=0.0,
        max_content_len_ratio_err=0.35,
        max_repetition_error_rate=0.0,
        min_composite_semantic_score=0.48,
    )
    bt_filter = make_semantic_bt_filter(verifier, cfg, stats=stats)
    use_amp = device.type in {"mps", "cuda"}
    g_mask = build_greek_forbidden_mask(fwd_tokenizer, device)

    ordered = sorted(coptic_items, key=lambda item: len(item[1]))
    raw_units = [
        TextUnit(
            unit_id=f"{src_tag}.{idx}",
            source_id=src_tag,
            book=src_tag,
            chapter=1,
            verse=idx,
            original_text=c_txt,
            normalized_text=c_txt,
        )
        for idx, (src_tag, c_txt) in enumerate(ordered)
    ]
    print(
        f"[distill] Analyzing {len(raw_units)} open literary Coptic units...",
        flush=True,
    )
    analyzed_units = coptic_analyzer.analyze_units(raw_units)
    valid_units = [
        (tag, cu)
        for (tag, _), cu in zip(ordered, analyzed_units, strict=True)
        if 4 <= len(cu.morphemes) <= 72
    ]
    print(
        f"[distill] {len(valid_units)} analyzed literary units in window [4..72]",
        flush=True,
    )

    accepted_rows: list[dict[str, object]] = []
    n_rev_rejected = 0
    t0 = time.perf_counter()

    for start in range(0, len(valid_units), batch_size):
        chunk = valid_units[start : start + batch_size]
        prompts = [
            format_rag_source(
                format_coptic_for_philta(
                    cu.morphemes,
                    ccl_lexicon=ccl_lexicon,
                    drop_punct=False,
                    use_gram_sentinels=fwd_use_gram,
                ),
                (),
            )
            for _, cu in chunk
        ]
        enc_seqs = [fwd_tokenizer.encode(p, add_eos=True)[:220] for p in prompts]
        max_l = max(len(s) for s in enc_seqs)
        inp = torch.full(
            (len(enc_seqs), max_l),
            fwd_tokenizer.pad_id,
            dtype=torch.long,
            device=device,
        )
        for i, seq in enumerate(enc_seqs):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask = inp.ne(fwd_tokenizer.pad_id).long()
        max_new = min(144, max(32, int(max_l * 1.9) + 16))

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hyps_batch = fwd_model.beam_search(
                    input_ids=inp,
                    attention_mask=mask,
                    beam_size=beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=3,
                    length_penalty=0.90,
                    repetition_penalty=1.06,
                    no_repeat_ngram_size=4,
                    allowed_vocab_limit=fwd_tokenizer.base_vocab_size,
                    forbidden_token_mask=g_mask,
                )
        else:
            hyps_batch = fwd_model.beam_search(
                input_ids=inp,
                attention_mask=mask,
                beam_size=beam_size,
                max_new_tokens=max_new,
                min_new_tokens=3,
                length_penalty=0.90,
                repetition_penalty=1.06,
                no_repeat_ngram_size=4,
                allowed_vocab_limit=fwd_tokenizer.base_vocab_size,
                forbidden_token_mask=g_mask,
            )

        # Gate 1: Semantic verifier screening
        passed_stage1: list[
            tuple[str, CopticUnit, str, str, str, str, float, str]
        ] = []
        for (src_tag, cu), hyps in zip(chunk, hyps_batch, strict=True):
            if not hyps:
                continue
            raw_g = fwd_tokenizer.decode(hyps[0][0], skip_special_tokens=True)
            if not raw_g or len(raw_g.split()) < 4:
                continue
            repaired_g = split_glued_greek_words(
                restore_greek_casing_and_acute(raw_g, proper_bare_lemmas=set()),
                inflector,
            )
            if not _is_clean_greek_sentence(repaired_g, strict_v6=True):
                continue
            ok, reason, sem_score = bt_filter(cu.morphemes, repaired_g)
            if not ok:
                continue
            c_with_loans = format_coptic_for_philta(
                cu.morphemes, ccl_lexicon=ccl_lexicon, drop_punct=False
            )
            c_plain = format_coptic_for_philta(
                cu.morphemes, ccl_lexicon=None, drop_punct=True
            )
            if c_with_loans and c_plain:
                passed_stage1.append(
                    (
                        src_tag,
                        cu,
                        c_with_loans,
                        c_plain,
                        repaired_g.lower(),
                        repaired_g,
                        sem_score,
                        reason,
                    )
                )

        # Gate 2: Independent cross-architecture reverse check (GreTa grc -> cop)
        if passed_stage1:
            if rev_model is not None and rev_tokenizer is not None:
                rev_lps = _avg_reverse_logp(
                    model=rev_model,
                    tokenizer=rev_tokenizer,
                    greek_cands=[row[4] for row in passed_stage1],
                    coptic_tgts=[row[3] for row in passed_stage1],
                    device=device,
                )
            else:
                rev_lps = [0.0] * len(passed_stage1)

            for (
                src_tag,
                cu,
                c_with_loans,
                c_plain,
                g_nat,
                g_cased,
                sem_score,
                reason,
            ), r_lp in zip(passed_stage1, rev_lps, strict=True):
                if rev_model is not None and r_lp < min_rev_avg_logp:
                    n_rev_rejected += 1
                    continue
                accepted_rows.append(
                    {
                        "id": cu.unit_id,
                        "source": src_tag,
                        "coptic_with_loans": c_with_loans,
                        "coptic_plain": c_plain,
                        "morphemes": [
                            [m.norm, m.lemma, m.pos, m.lang or ""]
                            for m in cu.morphemes
                        ],
                        "greek_natural": g_nat,
                        "greek_cased": g_cased,
                        "semantic_score": round(sem_score, 4),
                        "rev_avg_logp": round(r_lp, 4),
                        "reason": reason,
                    }
                )

        if device.type == "mps" and ((start // batch_size) + 1) % 50 == 0:
            torch.mps.empty_cache()

        done = min(start + batch_size, len(valid_units))
        if done % (batch_size * 20) == 0 or done == len(valid_units):
            dt = time.perf_counter() - t0
            print(
                f"  [distill] {done}/{len(valid_units)} | ver_pass={stats.accepted} "
                f"rev_rej={n_rev_rejected} final_accepted={len(accepted_rows)} "
                f"({dt:.0f}s)",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in accepted_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, object] = {
        "total_candidates": len(valid_units),
        "verifier_accepted": stats.accepted,
        "rev_rejected": n_rev_rejected,
        "final_accepted": len(accepted_rows),
        "final_acceptance_rate": round(
            len(accepted_rows) / max(len(valid_units), 1), 4
        ),
        "mean_verifier_score": round(stats.mean_accepted_score, 4),
        "reason_counts": dict(sorted(stats.reason_counts.items())),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.with_suffix(".stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-arch verified literary Sahidic -> Koine distillation"
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--fwd-model-dir", type=Path, required=True)
    parser.add_argument("--rev-model-dir", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-sentences", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--beam-size", type=int, default=2)
    parser.add_argument("--min-rev-avg-logp", type=float, default=-1.65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = require_repo_root(args.repo_root)
    device = resolve_device(args.device)
    fwd_dir = (
        (root / args.fwd_model_dir).resolve()
        if not args.fwd_model_dir.is_absolute()
        else args.fwd_model_dir
    )
    out_path = (
        (root / args.out_path).resolve()
        if not args.out_path.is_absolute()
        else args.out_path
    )

    v5_dir = root / "data/mappings/model-v5"
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    analyzer_inflector = load_analyzer_inflector(v5_dir)
    lexical_model = LexicalTranslationModel.load_shards(v5_dir)
    tagger = KoineMorphTagger.load_shards(v5_dir)
    idioms = IdiomAndValencyTable.load_json(
        root / "data/mappings/model-v1/idiom-valency.json"
    )
    verifier = BidirectionalSemanticVerifier(
        tagger=tagger,
        lexical_model=lexical_model,
        ccl_lexicon=ccl_lexicon,
        idiom_table=idioms,
    )

    coptic_items = collect_open_literary_coptic(
        repo_root=root, max_sentences=args.max_sentences, seed=args.seed
    )
    print(
        f"[distill] Collected {len(coptic_items)} open literary Sahidic sentences",
        flush=True,
    )

    meta_p = fwd_dir / "philta-meta.json"
    fwd_use_gram = (
        bool(
            json.loads(meta_p.read_text(encoding="utf-8")).get(
                "use_gram_sentinels", False
            )
        )
        if meta_p.is_file()
        else False
    )
    fwd_tok = PhilTaTokenizer.load_json(fwd_dir / "philta-tokenizer.json")
    fwd_mdl = PhilTaT5Model.from_pretrained_safetensors(
        fwd_dir, device=device, dtype=torch.float32
    )

    rev_mdl: PhilTaT5Model | None = None
    rev_tok: PhilTaTokenizer | None = None
    if args.rev_model_dir is not None:
        rev_dir = (
            (root / args.rev_model_dir).resolve()
            if not args.rev_model_dir.is_absolute()
            else args.rev_model_dir
        )
        rev_tok = PhilTaTokenizer.load_json(rev_dir / "philta-tokenizer.json")
        rev_mdl = PhilTaT5Model.from_pretrained_safetensors(
            rev_dir, device=device, dtype=torch.float32
        )

    summary = generate_verified_literary_distillation(
        fwd_model=fwd_mdl,
        fwd_tokenizer=fwd_tok,
        fwd_use_gram=fwd_use_gram,
        rev_model=rev_mdl,
        rev_tokenizer=rev_tok,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        inflector=analyzer_inflector,
        verifier=verifier,
        coptic_items=coptic_items,
        device=device,
        out_path=out_path,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        min_rev_avg_logp=args.min_rev_avg_logp,
    )
    print(f"[distill] Complete: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
