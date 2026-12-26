# SPDX-License-Identifier: Apache-2.0
"""Authentic non-biblical Koine -> clean v2 Sahidic back-translation generator.

Translates allowlisted non-biblical Koine Greek (Apostolic Fathers + First1K
Epictetus & Philo + unaligned Swete LXX train verses, strictly excluding
``NT41``, ``NT Dev 51``, ``Locked Blind OT 120``, and P.Oxy. 5-grams) into
clean morph-tagged v2 Sahidic using our reverse ``<GRC2COP>`` model.

Filters aggressively on:
- Zero-leakage ``BlindExclusionPolicy`` 5-gram screen
- Coptic/Greek length ratio bounds
- Script purity (no stray Latin/ASCII/digits)
- Non-degenerate repetition check
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from zetodos_thomas.greek.text import (
    format_greek_natural_text,
    is_clean_greek_sentence,
)
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.koine_patristics import (
    load_apostolic_fathers_sentences,
    load_first1k_koine_sentences,
)
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs, parse_swete_file
from zetodos_thomas.mt.model import PhilTaT5Model
from zetodos_thomas.mt.tokenizer import TASK_GRC2COP, V2UnigramTokenizer

_LATIN_DIGIT_RE = re.compile(r"[A-Za-z0-9]")


def collect_nonbiblical_koine_pool(
    *,
    repo_root: Path,
    blind_policy: BlindExclusionPolicy,
    max_unaligned_swete: int = 15000,
) -> list[tuple[str, str]]:
    """Collect clean non-NT Koine sentences for reverse back-translation."""
    dl = repo_root / "data" / "downloads"
    pool: list[tuple[str, str]] = []
    seen_grc: set[str] = set()

    def _try_add(uid: str, raw: str) -> bool:
        txt = format_greek_natural_text(raw)
        n_w = len(txt.split())
        if not txt or n_w < 5 or n_w > 40:
            return False
        if txt in seen_grc:
            return False
        if not is_clean_greek_sentence(txt, strict_v6=True):
            return False
        if blind_policy.has_blocked_greek_overlap(txt):
            return False
        seen_grc.add(txt)
        pool.append((uid, txt))
        return True

    # 1. Apostolic Fathers (Didache, Clement, Ignatius, Polycarp, Barnabas, Hermas)
    for uid, sent in load_apostolic_fathers_sentences(dl / "apostolic-fathers"):
        _try_add(uid, sent)

    # 2. First1K Koine prose (Epictetus, Philo of Alexandria)
    for uid, sent in load_first1k_koine_sentences(dl / "first1k-koine-prose"):
        _try_add(uid, sent)

    # 3. Unaligned Swete LXX train verses (excluding aligned OT + Blind OT 120!)
    aligned_pairs = load_ot_swete_pairs(
        tt_zip=dl / "sahidic-ot" / "sahidic.ot_TT.zip",
        swete_dir=dl / "lxx-swete",
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=blind_policy,
    )
    aligned_grc = {
        format_greek_natural_text(gu.normalized_text) for _, gu in aligned_pairs
    }
    sw_dir = dl / "lxx-swete" / "data"
    added_sw = 0
    if sw_dir.is_dir():
        for txt_path in sorted(sw_dir.glob("*.txt")):
            if added_sw >= max_unaligned_swete:
                break
            parsed = parse_swete_file(
                txt_path, v6_hygiene=True, blind_policy=blind_policy
            )
            for (ch, vs), words in sorted(parsed.items()):
                if added_sw >= max_unaligned_swete:
                    break
                raw_s = " ".join(words)
                if format_greek_natural_text(raw_s) in aligned_grc:
                    continue
                if _try_add(f"bt.sw.{txt_path.stem}.{ch}.{vs}", raw_s):
                    added_sw += 1

    return pool


def _is_valid_bt_coptic(cop_v2: str, grc: str) -> bool:
    """Reject degenerate, looping, or non-Coptic back-translations."""
    if not cop_v2 or _LATIN_DIGIT_RE.search(
        re.sub(r"<(?:V|VS|NUM|NEG|EX)>", "", cop_v2)
    ):
        return False
    c_toks = [t for t in cop_v2.split() if not t.startswith("<")]
    g_toks = grc.split()
    if len(c_toks) < 4 or len(g_toks) < 4:
        return False
    ratio = len(c_toks) / max(len(g_toks), 1)
    if ratio < 0.7 or ratio > 3.2:
        return False
    # Reject degenerate 3-gram loops
    if len(c_toks) >= 9:
        trigrams = [tuple(c_toks[i : i + 3]) for i in range(len(c_toks) - 2)]
        if len(set(trigrams)) < 0.65 * len(trigrams):
            return False
    return True


@torch.inference_mode()
def generate_patristic_backtranslations(
    *,
    rev_model: PhilTaT5Model,
    tokenizer: V2UnigramTokenizer,
    koine_pool: list[tuple[str, str]],
    out_jsonl: Path,
    device: str = "cpu",
    batch_size: int = 32,
    beam_size: int = 2,
) -> int:
    """Run reverse ``<GRC2COP>`` decoding over ``koine_pool`` and save JSONL."""
    dev = torch.device(device)
    rev_model.to(dev).eval()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    use_bf16 = dev.type == "cuda"
    kept = 0

    # Sort by source length for minimal padding during batched beam search
    ordered_pool = sorted(koine_pool, key=lambda pair: len(pair[1]))

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for start in range(0, len(ordered_pool), batch_size):
            chunk = ordered_pool[start : start + batch_size]
            encoded = [
                tokenizer.encode(f"{TASK_GRC2COP} {grc}", add_eos=True, max_length=160)
                for _, grc in chunk
            ]
            max_s = max(len(x) for x in encoded)
            src = torch.full(
                (len(chunk), max_s), tokenizer.pad_id, dtype=torch.long, device=dev
            )
            mask = torch.zeros((len(chunk), max_s), dtype=torch.long, device=dev)
            for b, ids in enumerate(encoded):
                src[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                mask[b, : len(ids)] = 1

            if use_bf16:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    beams = rev_model.beam_search(
                        input_ids=src,
                        attention_mask=mask,
                        beam_size=beam_size,
                        max_new_tokens=160,
                        length_penalty=0.8,
                        no_repeat_ngram_size=3,
                    )
            else:
                beams = rev_model.beam_search(
                    input_ids=src,
                    attention_mask=mask,
                    beam_size=beam_size,
                    max_new_tokens=160,
                    length_penalty=0.8,
                    no_repeat_ngram_size=3,
                )
            for (uid, grc), cands in zip(chunk, beams, strict=True):
                if not cands:
                    continue
                best_ids, _sc = cands[0]
                cop_v2 = tokenizer.decode(best_ids, skip_special_tokens=False)
                # Strip </s> and <pad>, keeping v2 POS tags (<V>/<VS>/<NUM>/<NEG>/<EX>)
                cop_v2 = " ".join(
                    t
                    for t in cop_v2.replace("</s>", "").replace("<pad>", "").split()
                    if t != TASK_GRC2COP
                )
                if _is_valid_bt_coptic(cop_v2, grc):
                    fh.write(
                        json.dumps(
                            {"uid": uid, "cop_v2": cop_v2, "grc": grc},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    kept += 1
            done = start + len(chunk)
            if done % (batch_size * 40) == 0 or done == len(ordered_pool):
                print(
                    f"[bt] {done}/{len(ordered_pool)} decoded, kept={kept}",
                    flush=True,
                )
    return kept
