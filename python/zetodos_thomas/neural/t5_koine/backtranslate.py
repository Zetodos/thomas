# SPDX-License-Identifier: Apache-2.0
"""298M PhilTa Reverse Back-Translation (`grc -> cop`) with Sealed Semantic Filtering.

Uses a fine-tuned 298M ``PhilTaT5Model`` in reverse mode (``<extra_id_1>``) to
back-translate strictly screened, deduplicated Koine Greek from:
  1. Unaligned Swete LXX verses (excluding ``blind-eval-v6-v1`` & aligned OT),
  2. Apostolic Fathers (1st/2nd c. Christian Koine: Didache, 1-2 Clem, Ignatius, ...),
  3. First1KGreek Epictetus & Philo of Alexandria (wisdom/philosophical Koine).

Every synthetic ``(coptic, greek)`` pair is analyzed with ``CopticAnalyzer`` and
screened by our sealed ``BidirectionalSemanticVerifier`` (``neural/bt_filter.py``)
so ONLY semantically faithful, non-hallucinated, negation/role-preserving pairs
are saved for Stage 2 retraining.

Runnable via::

    .venv/bin/python -m zetodos_thomas.neural.t5_koine.backtranslate \\
        --model-dir data/experiments/philta_v1/best \\
        --out-path data/experiments/philta_v1/verified_bt.jsonl \\
        --device mps
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import load_all_patristic_koine_sentences
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import parse_swete_file
from zetodos_thomas.ingest.paths import require_repo_root, resolve_nt_split_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.neural.bt_filter import (
    BTFilterStats,
    BTSemanticFilterConfig,
    make_semantic_bt_filter,
)
from zetodos_thomas.neural.corpus import (
    _is_clean_greek_sentence,
    normalize_greek_for_model,
    select_patristic_training_sentences,
    strip_greek_to_bare,
    strip_swete_superscripts,
)
from zetodos_thomas.neural.t5_koine.corpus_builder import (
    BLIND_SPLIT_V6_REL,
    format_coptic_for_philta,
)
from zetodos_thomas.neural.t5_koine.model import PhilTaT5Model
from zetodos_thomas.neural.t5_koine.tokenizer import (
    TASK_GRC_TO_COP,
    PhilTaTokenizer,
)
from zetodos_thomas.neural.t5_koine.train import resolve_device
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.source import TextUnit


def collect_screened_monolingual_koine(
    *,
    repo_root: Path,
    aligned_ot_bare: set[str],
    max_swete: int = 8000,
    max_patristics: int = 8000,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Collect ``(source_tag, clean_greek_sentence)`` strictly screened for BT."""
    root = repo_root.resolve()
    downloads = root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(root))

    blind_policy: BlindExclusionPolicy | None = None
    blind_split_path = root / BLIND_SPLIT_V6_REL
    if blind_split_path.is_file():
        blind_policy = resolve_blind_exclusion_policy(
            blind_split_path, downloads_dir=downloads, verify_integrity=True
        )

    # 1. Deduplicated unaligned Swete LXX verses (excluding blind-eval-v6-v1)
    swete_dir = downloads / "lxx-swete"
    sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    swete_pool: list[str] = []
    seen_bare: set[str] = set(aligned_ot_bare)
    for p in sorted(sw_data.glob("*.txt")):
        if blind_policy is not None and blind_policy.is_excluded_swete_file(p.name):
            continue
        parsed = parse_swete_file(
            p, swete_filename=p.name, v6_hygiene=True, blind_policy=blind_policy
        )
        for (ch, vs), words in parsed.items():
            raw_joined = strip_swete_superscripts(" ".join(words))
            g_txt = normalize_greek_for_model(raw_joined, unaccented=False)
            n_w = len(g_txt.split())
            if not (6 <= n_w <= 34) or not _is_clean_greek_sentence(
                g_txt, strict_v6=True
            ):
                continue
            if blind_policy is not None and blind_policy.should_exclude_greek_text(
                g_txt, swete_ref=(p.name, ch, vs)
            ):
                continue
            b_k = strip_greek_to_bare(g_txt)
            if not b_k or b_k in seen_bare:
                continue
            seen_bare.add(b_k)
            swete_pool.append(g_txt)

    # 2. Patristic Koine (Apostolic Fathers + Epictetus + Philo), NT 5-gram screened
    morphgnt_all = load_morphgnt_nt(downloads / "morphgnt-sblgnt")
    blocked_ids = {
        uid
        for p in split.passages
        if p.role in {PassageRole.HOLDOUT, PassageRole.DEV}
        for uid in p.unit_ids
    }
    blocked_verses = [
        normalize_greek_for_model(
            " ".join(t.surface for t in u.tokens), unaccented=False
        )
        for uid, u in sorted(morphgnt_all.items())
        if uid in blocked_ids
    ]
    raw_pat = load_all_patristic_koine_sentences(
        downloads, apostolic_fathers_only=False
    )
    pat_selected = select_patristic_training_sentences(
        raw_pat,
        blocked_nt_verses=blocked_verses,
        seen_greek=set(),
        unaccented=False,
        blind_policy=blind_policy,
        strict_v6=True,
    )
    pat_pool: list[str] = []
    for g_txt in pat_selected:
        n_w = len(g_txt.split())
        if not (6 <= n_w <= 34) or not _is_clean_greek_sentence(g_txt, strict_v6=True):
            continue
        b_k = strip_greek_to_bare(g_txt)
        if not b_k or b_k in seen_bare:
            continue
        seen_bare.add(b_k)
        pat_pool.append(g_txt)

    rng = random.Random(seed)
    if len(swete_pool) > max_swete:
        swete_pool = rng.sample(swete_pool, max_swete)
    if len(pat_pool) > max_patristics:
        pat_pool = rng.sample(pat_pool, max_patristics)

    out: list[tuple[str, str]] = [("bt_swete", g) for g in swete_pool]
    out.extend(("bt_patristic", g) for g in pat_pool)
    return out


_NON_COPTIC_RE = re.compile(r"[A-Za-z0-9\u0370-\u03ff\u1f00-\u1fff]")


def _build_coptic_forbidden_mask(
    tokenizer: PhilTaTokenizer, device: torch.device
) -> torch.Tensor:
    """Forbid Latin/English & Greek tokens during ``grc -> cop`` generation."""
    mask = torch.zeros(tokenizer.vocab_size, dtype=torch.bool)
    special_ids = set(tokenizer.special_tokens.values())
    for i in range(tokenizer.vocab_size):
        if i == tokenizer.eos_id or i == 3:
            continue
        if i in special_ids or i == tokenizer.pad_id or i == tokenizer.unk_id:
            mask[i] = True
            continue
        piece = tokenizer.id_to_piece(i)
        if _NON_COPTIC_RE.search(piece):
            mask[i] = True
    return mask.to(device)


def generate_verified_bt(
    *,
    model: PhilTaT5Model,
    tokenizer: PhilTaTokenizer,
    coptic_analyzer: CopticAnalyzer,
    ccl_lexicon: CclLexicon,
    verifier: BidirectionalSemanticVerifier,
    koine_items: Sequence[tuple[str, str]],
    device: torch.device,
    out_path: Path,
    batch_size: int = 24,
    beam_size: int = 2,
) -> dict[str, object]:
    """Run batched 298M ``grc -> cop`` beam search & sealed semantic verification."""
    model.eval()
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
        min_composite_semantic_score=0.45,
    )
    bt_filter = make_semantic_bt_filter(verifier, cfg, stats=stats)
    use_amp = device.type in {"mps", "cuda"}
    cop_forbid = _build_coptic_forbidden_mask(tokenizer, device)

    # Sort by length for compact batches
    ordered = sorted(koine_items, key=lambda item: len(item[1]))
    accepted_rows: list[dict[str, object]] = []
    t0 = time.perf_counter()

    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        enc_seqs = [
            tokenizer.encode(f"{TASK_GRC_TO_COP} {g.lower()}", add_eos=True)
            for _, g in chunk
        ]
        max_l = max(len(s) for s in enc_seqs)
        inp = torch.full(
            (len(enc_seqs), max_l), tokenizer.pad_id, dtype=torch.long, device=device
        )
        for i, seq in enumerate(enc_seqs):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask = inp.ne(tokenizer.pad_id).long()
        max_new = min(144, max(36, int(max_l * 2.1) + 16))

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hyps_batch = model.beam_search(
                    input_ids=inp,
                    attention_mask=mask,
                    beam_size=beam_size,
                    max_new_tokens=max_new,
                    min_new_tokens=3,
                    length_penalty=0.9,
                    repetition_penalty=1.08,
                    no_repeat_ngram_size=4,
                    forbidden_token_mask=cop_forbid,
                )
        else:
            hyps_batch = model.beam_search(
                input_ids=inp,
                attention_mask=mask,
                beam_size=beam_size,
                max_new_tokens=max_new,
                min_new_tokens=3,
                length_penalty=0.9,
                repetition_penalty=1.08,
                no_repeat_ngram_size=4,
                forbidden_token_mask=cop_forbid,
            )

        raw_units: list[tuple[int, str, str, TextUnit]] = []
        for idx, ((src_tag, g_txt), hyps) in enumerate(
            zip(chunk, hyps_batch, strict=True)
        ):
            if not hyps:
                continue
            cop_raw = tokenizer.decode(hyps[0][0], skip_special_tokens=True)
            if not cop_raw or len(cop_raw.split()) < 3:
                continue
            raw_units.append(
                (
                    start + idx,
                    src_tag,
                    g_txt,
                    TextUnit(
                        unit_id=f"{src_tag}.{start + idx}",
                        source_id=src_tag,
                        book=src_tag,
                        chapter=1,
                        verse=start + idx,
                        original_text=cop_raw,
                        normalized_text=cop_raw,
                    ),
                )
            )
        if not raw_units:
            continue

        analyzed = coptic_analyzer.analyze_units([u for _, _, _, u in raw_units])
        for (row_i, src_tag, g_txt, _raw_u), cu in zip(
            raw_units, analyzed, strict=True
        ):
            if len(cu.morphemes) < 3 or len(cu.morphemes) > 85:
                continue
            ok, reason, sem_score = bt_filter(cu.morphemes, g_txt)
            if not ok:
                continue
            c_with_loans = format_coptic_for_philta(
                cu.morphemes, ccl_lexicon=ccl_lexicon, drop_punct=False
            )
            c_plain = format_coptic_for_philta(
                cu.morphemes, ccl_lexicon=None, drop_punct=False
            )
            if not c_with_loans:
                continue
            accepted_rows.append(
                {
                    "id": f"{src_tag}.{row_i}",
                    "source": src_tag,
                    "coptic_with_loans": c_with_loans,
                    "coptic_plain": c_plain,
                    "morphemes": [
                        [m.norm, m.lemma, m.pos, m.lang or ""] for m in cu.morphemes
                    ],
                    "greek_natural": g_txt.lower(),
                    "greek_cased": g_txt,
                    "semantic_score": round(sem_score, 4),
                    "reason": reason,
                }
            )

        if device.type == "mps" and ((start // batch_size) + 1) % 50 == 0:
            torch.mps.empty_cache()

        done = min(start + batch_size, len(ordered))
        if done % (batch_size * 20) == 0 or done == len(ordered):
            dt = time.perf_counter() - t0
            print(
                f"  [bt] {done}/{len(ordered)} processed | "
                f"accepted={stats.accepted} ({stats.acceptance_rate:.1%}) "
                f"mean_sem={stats.mean_accepted_score:.3f} ({dt:.0f}s)",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in accepted_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, object] = {
        "total_candidates": len(ordered),
        "total_verified": stats.total,
        "accepted": stats.accepted,
        "rejected": stats.rejected,
        "acceptance_rate": round(stats.acceptance_rate, 4),
        "mean_accepted_score": round(stats.mean_accepted_score, 4),
        "reason_counts": dict(sorted(stats.reason_counts.items())),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.with_suffix(".stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 298M PhilTa verifier-filtered back-translation"
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-swete", type=int, default=6000)
    parser.add_argument("--max-patristics", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--beam-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = require_repo_root(args.repo_root)
    device = resolve_device(args.device)
    model_dir = (
        (root / args.model_dir).resolve()
        if not args.model_dir.is_absolute()
        else args.model_dir
    )
    out_path = (
        (root / args.out_path).resolve()
        if not args.out_path.is_absolute()
        else args.out_path
    )

    v5_dir = root / "data/mappings/model-v5"
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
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

    # Deduplicate against aligned OT Greek targets
    from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs

    downloads = root / "data" / "downloads"
    ot_pairs = load_ot_swete_pairs(
        tt_zip=downloads / "sahidic-ot/sahidic.ot_TT.zip",
        swete_dir=downloads / "lxx-swete",
        recover_versification=True,
        v6_hygiene=True,
    )
    aligned_ot_bare = {
        strip_greek_to_bare(" ".join(t.surface for t in gu.tokens))
        for _, gu in ot_pairs
    }

    koine_items = collect_screened_monolingual_koine(
        repo_root=root,
        aligned_ot_bare=aligned_ot_bare,
        max_swete=args.max_swete,
        max_patristics=args.max_patristics,
        seed=args.seed,
    )
    print(
        f"[bt] Collected {len(koine_items)} screened Koine sentences (device={device})",
        flush=True,
    )

    tok = PhilTaTokenizer.load_json(model_dir / "philta-tokenizer.json")
    model = PhilTaT5Model.from_pretrained_safetensors(
        model_dir, device=device, dtype=torch.float32
    )
    summary = generate_verified_bt(
        model=model,
        tokenizer=tok,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        verifier=verifier,
        koine_items=koine_items,
        device=device,
        out_path=out_path,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
    )
    print(f"[bt] Complete: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
