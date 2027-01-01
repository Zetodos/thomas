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
import random
import re
import unicodedata
from pathlib import Path

import torch

from zetodos_thomas.greek.text import (
    format_greek_natural_text,
    has_greek_ocr_defect,
    is_clean_greek_sentence,
    strip_greek_to_bare,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import (
    load_apostolic_fathers_sentences,
    load_first1k_koine_sentences,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs, parse_swete_file
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.mt.model import PhilTaT5Model
from zetodos_thomas.mt.tokenizer import TASK_COP2GRC, TASK_GRC2COP, V2UnigramTokenizer

_LATIN_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
_DEMOTIC_RE = re.compile(r"[ϣϥϩϫϭϯ]")
_COPTIC_MARKERS: frozenset[str] = frozenset(
    {
        "π",
        "τ",
        "ν",
        "μ",
        "ε",
        "α",
        "ϥ",
        "ⲥ",
        "υ",
        "ϩν",
        "ϩμ",
        "ϫε",
        "αυω",
        "να",
        "πε",
        "τε",
        "νε",
        "μν",
        "εβολ",
        "νϭι",
        "ετ",
        "ντ",
        "πεϥ",
        "τεϥ",
        "νεϥ",
        "νευ",
        "πεν",
        "ου",
        "ϩεν",
        "αν",
        "μπρ",
        "εϥ",
        "εσ",
        "ευ",
    }
)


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

    # Screen out any 5-gram overlap with NT Holdout 41 / NT Dev 51 / excluded NT
    blocked_nt_5grams: set[tuple[str, ...]] = set()
    split_path = resolve_nt_split_path(repo_root)
    if split_path.is_file() and (dl / "morphgnt-sblgnt").is_dir():
        split = load_nt_split(split_path)
        nt_train_ids = clean_nt_train_ids(split)
        for uid, gu in load_morphgnt_nt(dl / "morphgnt-sblgnt").items():
            if uid in nt_train_ids:
                continue
            words = [
                strip_greek_to_bare(t.normalized or t.surface)
                for t in gu.tokens
                if strip_greek_to_bare(t.normalized or t.surface)
            ]
            for i in range(len(words) - 4):
                blocked_nt_5grams.add(tuple(words[i : i + 5]))

    def _has_nt_overlap(txt: str) -> bool:
        if not blocked_nt_5grams:
            return False
        words = [strip_greek_to_bare(w) for w in txt.split() if strip_greek_to_bare(w)]
        return any(
            tuple(words[i : i + 5]) in blocked_nt_5grams for i in range(len(words) - 4)
        )

    def _try_add(uid: str, raw: str) -> bool:
        txt = format_greek_natural_text(raw)
        n_w = len(txt.split())
        if not txt or n_w < 5 or n_w > 40:
            return False
        if txt in seen_grc:
            return False
        if not is_clean_greek_sentence(txt, strict_v6=True):
            return False
        if uid.startswith("bt.sw.") and has_greek_ocr_defect(txt):
            return False
        if blind_policy.has_blocked_greek_overlap(txt) or _has_nt_overlap(txt):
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
    sw_candidates: list[tuple[str, str]] = []
    if sw_dir.is_dir():
        for txt_path in sorted(sw_dir.glob("*.txt")):
            parsed = parse_swete_file(
                txt_path, v6_hygiene=True, blind_policy=blind_policy
            )
            for (ch, vs), words in sorted(parsed.items()):
                raw_s = " ".join(words)
                if format_greek_natural_text(raw_s) in aligned_grc:
                    continue
                sw_candidates.append((f"bt.sw.{txt_path.stem}.{ch}.{vs}", raw_s))
    rng_sw = random.Random(42)
    rng_sw.shuffle(sw_candidates)
    added_sw = 0
    for uid_sw, raw_s in sw_candidates:
        if added_sw >= max_unaligned_swete:
            break
        if _try_add(uid_sw, raw_s):
            added_sw += 1

    return pool


def _is_valid_bt_coptic(cop_v2: str, grc: str) -> bool:
    """Reject degenerate, looping, accented-Greek-copy, or non-Coptic BT outputs."""
    if not cop_v2 or _LATIN_DIGIT_RE.search(
        re.sub(r"<(?:V|VS|NUM|NEG|EX)>", "", cop_v2)
    ):
        return False
    # v2 Coptic is strictly unaccented bare Greek+Demotic script; any polytonic
    # combining diacritic means `<GRC2COP>` copied Greek verbatim!
    if any(
        unicodedata.category(ch) == "Mn" for ch in unicodedata.normalize("NFD", cop_v2)
    ):
        return False
    c_toks = [t for t in cop_v2.split() if not t.startswith("<")]
    g_toks = grc.split()
    if len(c_toks) < 4 or len(g_toks) < 4:
        return False
    # Require genuine Coptic grammatical markers or Demotic letters (zero Greek copies)
    coptic_hits = sum(
        1 for t in c_toks if t in _COPTIC_MARKERS or _DEMOTIC_RE.search(t) is not None
    )
    if coptic_hits < 2 or (coptic_hits / len(c_toks)) < 0.20:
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


def _char_4gram_f1(a: str, b: str) -> float:
    """Fast character 4-gram F1 for round-trip Koine BT semantic verification."""
    ca = " ".join(strip_greek_to_bare(w) for w in a.split() if strip_greek_to_bare(w))
    cb = " ".join(strip_greek_to_bare(w) for w in b.split() if strip_greek_to_bare(w))
    if len(ca) < 4 or len(cb) < 4:
        return 1.0 if ca == cb and ca else 0.0
    ga: dict[str, int] = {}
    for i in range(len(ca) - 3):
        g = ca[i : i + 4]
        ga[g] = ga.get(g, 0) + 1
    gb: dict[str, int] = {}
    for i in range(len(cb) - 3):
        g = cb[i : i + 4]
        gb[g] = gb.get(g, 0) + 1
    ov = sum(min(cnt, gb.get(g, 0)) for g, cnt in ga.items())
    tot = sum(ga.values()) + sum(gb.values())
    return (2.0 * ov / tot) if tot else 0.0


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
    fwd_model: PhilTaT5Model | None = None,
    fwd_tokenizer: V2UnigramTokenizer | None = None,
    min_roundtrip_chrf: float = 0.45,
) -> int:
    """Run reverse ``<GRC2COP>`` decoding over ``koine_pool`` with optional RT check."""
    dev = torch.device(device)
    rev_model.to(dev).eval()
    if fwd_model is not None:
        fwd_model.to(dev).eval()
    f_tok = fwd_tokenizer or tokenizer
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    use_bf16 = dev.type == "cuda"
    kept = 0

    # Sort by source length for minimal padding during batched beam search
    ordered_pool = sorted(koine_pool, key=lambda pair: len(pair[1]))

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for start in range(0, len(ordered_pool), batch_size):
            chunk = ordered_pool[start : start + batch_size]
            encoded = [
                tokenizer.encode(
                    f"{TASK_GRC2COP} {grc}",
                    add_eos=True,
                    max_length=160,
                    base_only=True,
                )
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
                        no_repeat_ngram_size=7,
                    )
            else:
                beams = rev_model.beam_search(
                    input_ids=src,
                    attention_mask=mask,
                    beam_size=beam_size,
                    max_new_tokens=160,
                    length_penalty=0.8,
                    no_repeat_ngram_size=7,
                )
            valid_cands: list[tuple[str, str, str]] = []
            for (uid, grc), cands in zip(chunk, beams, strict=True):
                if not cands:
                    continue
                best_ids, _sc = cands[0]
                cop_v2 = tokenizer.decode(best_ids, skip_special_tokens=True)
                cop_v2 = " ".join(
                    t
                    for t in cop_v2.replace("</s>", "").replace("<pad>", "").split()
                    if not t.startswith("<")
                )
                if _is_valid_bt_coptic(cop_v2, grc):
                    valid_cands.append((uid, cop_v2, grc))

            if fwd_model is not None and valid_cands:
                rt_enc = [
                    f_tok.encode(
                        f"{TASK_COP2GRC} {cop_v2}", add_eos=True, max_length=160
                    )
                    for _, cop_v2, _ in valid_cands
                ]
                max_rt = max(len(x) for x in rt_enc)
                rt_src = torch.full(
                    (len(valid_cands), max_rt),
                    f_tok.pad_id,
                    dtype=torch.long,
                    device=dev,
                )
                rt_mask = torch.zeros_like(rt_src)
                for b, ids in enumerate(rt_enc):
                    rt_src[b, : len(ids)] = torch.tensor(
                        ids, dtype=torch.long, device=dev
                    )
                    rt_mask[b, : len(ids)] = 1
                rt_beams = fwd_model.beam_search(
                    input_ids=rt_src,
                    attention_mask=rt_mask,
                    beam_size=1,
                    max_new_tokens=128,
                    no_repeat_ngram_size=7,
                    allowed_vocab_limit=f_tok.base_vocab_size,
                )
                verified: list[tuple[str, str, str, float]] = []
                for (uid, cop_v2, grc), r_cands in zip(
                    valid_cands, rt_beams, strict=True
                ):
                    if not r_cands:
                        continue
                    rt_grc = format_greek_natural_text(
                        f_tok.decode(r_cands[0][0], skip_special_tokens=True)
                    )
                    rt_sc = _char_4gram_f1(rt_grc, grc)
                    if rt_sc >= min_roundtrip_chrf:
                        verified.append((uid, cop_v2, grc, round(rt_sc, 4)))
                for uid, cop_v2, grc, rt_sc in verified:
                    fh.write(
                        json.dumps(
                            {
                                "uid": uid,
                                "cop_v2": cop_v2,
                                "grc": grc,
                                "rt_chrf": rt_sc,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    kept += 1
            else:
                for uid, cop_v2, grc in valid_cands:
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
