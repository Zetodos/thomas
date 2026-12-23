# SPDX-License-Identifier: Apache-2.0
"""Ingest CC-BY-SA SCRIPTORIUM Bohairic NT and OT (.tt zips) aligned to Koine Greek.

All loaders strictly enforce zero-leakage boundaries:
- Bohairic NT excludes all NT holdout/dev passages (retaining ONLY ``allowed_nt_ids``)
  and screens every unit against ``BlindExclusionPolicy``.
- Bohairic OT maps Latinized book names to canonical OT names, enforces
  ``BlindExclusionPolicy`` on every book, chapter, Swete ref, and 5-gram, and
  excludes any ``(book, chapter, verse)`` keys reserved in ``excluded_ot_keys``
  (e.g., ``ot_dev``).
"""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path

from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.ot_swete import (
    BOOK_TO_SWETE_V6,
    MAX_TOKEN_RATIO,
    _choose_swete_text_with_name,
    _make_swete_greek_unit,
    _normalize_book_keys,
    _normalize_swete_keys_with_raw_v6,
    _pair_allowed_by_blind_policy,
    _recover_chapter_pairs_dp,
    audit_ot_swete_alignment,
    parse_ot_chapter_tt,
    parse_swete_file,
)
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit

BOHAIRIC_BOOK_TO_SWETE: dict[str, str | tuple[str, ...]] = {
    **BOOK_TO_SWETE_V6,
    "Malachi": "47.Malachias.txt",
}
BOHAIRIC_NT_SOURCE_ID = "scriptorium-bohairic-nt"
BOHAIRIC_OT_SOURCE_ID = "scriptorium-bohairic-ot"

_TT_NAME_RE = re.compile(r"^(\d+)_(.+)_(\d+)\.tt$")

BOHAIRIC_NT_BOOK_TO_MORPHGNT: dict[str, str] = {
    "Matthew": "matthew",
    "Mark": "mark",
    "Luke": "luke",
    "John": "john",
    "Acts": "acts",
    "Romans": "romans",
    "I_Corinthians": "1corinthians",
    "II_Corinthians": "2corinthians",
    "Galathians": "galatians",
    "Galatians": "galatians",
    "Ephesians": "ephesians",
    "Philippians": "philippians",
    "Colossians": "colossians",
    "I_Thessalonians": "1thessalonians",
    "II_Thessalonians": "2thessalonians",
    "I_Timothy": "1timothy",
    "II_Timothy": "2timothy",
    "Titus": "titus",
    "Philemon": "philemon",
    "Hebrews": "hebrews",
    "James": "james",
    "I_Peter": "1peter",
    "II_Peter": "2peter",
    "I_John": "1john",
    "II_John": "2john",
    "III_John": "3john",
    "Jude": "jude",
    "Revelation": "revelation",
}

BOHAIRIC_OT_BOOK_TO_CANON: dict[str, str] = {
    "Genesis": "Genesis",
    "Exodus": "Exodus",
    "Leviticus": "Leviticus",
    "Numeri": "Numbers",
    "Deuteronomium": "Deuteronomy",
    "Iosue": "Joshua",
    "Iudices": "Judges",
    "Ruth": "Ruth",
    "Regnorum_I": "I_Samuel",
    "Regnorum_II": "II_Samuel",
    "Regnorum_III": "I_Kings",
    "Regnorum_IV": "II_Kings",
    "Esther": "Esther",
    "Iob": "Job",
    "Psalmi": "Psalms",
    "Proverbia": "Proverbs",
    "Canticum": "Song_of_Solomon",
    "Isaias": "Isaiah",
    "Ieremias": "Jeremiah",
    "Lamentationes": "Lamentations",
    "Baruch": "Baruch",
    "Ezechiel": "Ezekiel",
    "Daniel": "Daniel",
    "Osee": "Hosea",
    "Ioel": "Joel",
    "Amos": "Amos",
    "Abdias": "Obadiah",
    "Ionas": "Jonah",
    "Michaeas": "Micah",
    "Nahum": "Nahum",
    "Habacuc": "Habakkuk",
    "Sophonias": "Zephaniah",
    "Aggaeus": "Haggai",
    "Zacharias": "Zechariah",
    "Malachias": "Malachi",
    "Sapientia": "Wisdom",
    "Ecclesiasticus": "Sirach",
    "Tobias": "Tobit",
    "Iudith": "Judith",
}


def load_bohairic_nt_pairs(
    tt_zip: Path,
    morphgnt_by_id: Mapping[str, GreekUnit],
    *,
    allowed_nt_ids: AbstractSet[str],
    blind_policy: BlindExclusionPolicy | None = None,
) -> list[tuple[CopticUnit, GreekUnit]]:
    """Load CC-BY-SA Bohairic NT verses aligned to MorphGNT training verses only.

    Strictly excludes any verse not in ``allowed_nt_ids`` (so NT holdout and NT dev
    verses can never enter training) and screens every pair through ``blind_policy``.
    """
    if not tt_zip.is_file():
        return []
    pairs: list[tuple[CopticUnit, GreekUnit]] = []
    with zipfile.ZipFile(tt_zip) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".tt"):
                continue
            base = name.rsplit("/", 1)[-1]
            m = _TT_NAME_RE.match(base)
            if m is None:
                continue
            raw_book = m.group(2)
            chapter = int(m.group(3))
            slug = BOHAIRIC_NT_BOOK_TO_MORPHGNT.get(raw_book)
            if slug is None:
                continue
            text = zf.read(name).decode("utf-8", errors="replace")
            parsed = parse_ot_chapter_tt(text, book=slug, chapter=chapter)
            for verse, raw_u in sorted(parsed.items()):
                nt_uid = f"{slug}.{chapter}.{verse}"
                if nt_uid not in allowed_nt_ids:
                    continue
                g_unit = morphgnt_by_id.get(nt_uid)
                if g_unit is None or not raw_u.morphemes or not g_unit.tokens:
                    continue
                c_unit = raw_u.model_copy(
                    update={
                        "unit_id": f"boh.nt.{nt_uid}",
                        "source_id": BOHAIRIC_NT_SOURCE_ID,
                        "book": f"boh.nt.{slug}",
                    }
                )
                ratio = max(len(c_unit.morphemes), len(g_unit.tokens)) / min(
                    len(c_unit.morphemes), len(g_unit.tokens)
                )
                if ratio > MAX_TOKEN_RATIO:
                    continue
                if blind_policy is not None:
                    if blind_policy.should_exclude_coptic_unit(c_unit):
                        continue
                    if blind_policy.has_blocked_greek_overlap(
                        g_unit.normalized_text
                    ) or blind_policy.has_blocked_greek_overlap(g_unit.original_text):
                        continue
                pairs.append((c_unit, g_unit))
    return pairs


def load_bohairic_ot_pairs(
    tt_zip: Path,
    swete_dir: Path,
    *,
    blind_policy: BlindExclusionPolicy | None = None,
    excluded_ot_keys: AbstractSet[tuple[str, int, int]] | None = None,
    drop_misaligned_chapters: bool = True,
) -> list[tuple[CopticUnit, GreekUnit]]:
    """Load CC-BY-SA Bohairic OT verses aligned to Swete LXX with zero blind leakage.

    Maps Latinized Bohairic book names to canonical OT names before enforcing
    ``BlindExclusionPolicy`` (so locked books like ``Ionas`` -> ``Jonah`` and
    ``Habacuc`` -> ``Habakkuk`` are unconditionally excluded). Also excludes any
    ``(book, chapter, verse)`` reserved in ``excluded_ot_keys`` (e.g. ``ot_dev``)
    and optionally drops chapters flagged misaligned by ``audit_ot_swete_alignment``.
    """
    if not tt_zip.is_file() or not swete_dir.is_dir():
        return []
    swete_data_dir = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    excluded_keys = excluded_ot_keys or frozenset()

    coptic_by_book: dict[str, dict[tuple[int, int], CopticUnit]] = defaultdict(dict)
    with zipfile.ZipFile(tt_zip) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".tt"):
                continue
            base = name.rsplit("/", 1)[-1]
            m = _TT_NAME_RE.match(base)
            if m is None:
                continue
            canon_book = BOHAIRIC_OT_BOOK_TO_CANON.get(m.group(2))
            if canon_book is None or canon_book not in BOHAIRIC_BOOK_TO_SWETE:
                continue
            chapter = int(m.group(3))
            if blind_policy is not None:
                if blind_policy.is_excluded_ot_book(canon_book):
                    continue
                if blind_policy.is_excluded_ot_chapter(canon_book, chapter):
                    continue
            text = zf.read(name).decode("utf-8", errors="replace")
            parsed = parse_ot_chapter_tt(text, book=canon_book, chapter=chapter)
            for verse, raw_u in parsed.items():
                if (canon_book, chapter, verse) in excluded_keys:
                    continue
                c_unit = raw_u.model_copy(
                    update={
                        "unit_id": f"boh.ot.{canon_book}.{chapter}.{verse}",
                        "source_id": BOHAIRIC_OT_SOURCE_ID,
                        "book": f"boh.ot.{canon_book}",
                    }
                )
                if blind_policy is not None and blind_policy.should_exclude_coptic_unit(
                    c_unit
                ):
                    continue
                coptic_by_book[canon_book][(chapter, verse)] = c_unit

    swete_cache: dict[
        str,
        tuple[dict[tuple[int, int], list[str]], dict[tuple[int, int], tuple[int, int]]],
    ] = {}
    raw_pairs: list[tuple[str, CopticUnit, GreekUnit]] = []

    for book, raw_coptic in sorted(coptic_by_book.items()):
        if blind_policy is not None and blind_policy.is_excluded_ot_book(book):
            continue
        coptic = _normalize_book_keys(book, raw_coptic, v6_hygiene=True)
        spec = BOHAIRIC_BOOK_TO_SWETE[book]
        names = (spec,) if isinstance(spec, str) else spec
        loaded: dict[str, dict[tuple[int, int], list[str]]] = {}
        loaded_raw_keys: dict[str, dict[tuple[int, int], tuple[int, int]]] = {}
        for sname in names:
            if blind_policy is not None and blind_policy.is_excluded_swete_file(sname):
                continue
            if sname not in swete_cache:
                path = swete_data_dir / sname
                if path.is_file():
                    raw_parsed = parse_swete_file(
                        path, v6_hygiene=True, blind_policy=blind_policy
                    )
                    norm_g, raw_map = _normalize_swete_keys_with_raw_v6(
                        sname, raw_parsed
                    )
                    swete_cache[sname] = (norm_g, raw_map)
            if sname in swete_cache:
                loaded[sname], loaded_raw_keys[sname] = swete_cache[sname]

        if len(loaded) > 1:
            chosen_name, greek = _choose_swete_text_with_name(coptic, loaded)
        elif len(loaded) == 1:
            chosen_name, greek = next(iter(loaded.items()))
        else:
            continue
        if not greek or not chosen_name:
            continue
        raw_key_map = loaded_raw_keys[chosen_name]

        matched_c: set[tuple[int, int]] = set()
        matched_g: set[tuple[int, int]] = set()
        for key in sorted(set(coptic) & set(greek)):
            chapter, verse = key
            if (book, chapter, verse) in excluded_keys:
                continue
            c_unit = coptic[key]
            g_words = greek[key]
            if not c_unit.morphemes or not g_words:
                continue
            ratio = max(len(c_unit.morphemes), len(g_words)) / min(
                len(c_unit.morphemes), len(g_words)
            )
            if ratio > MAX_TOKEN_RATIO:
                continue
            g_unit = _make_swete_greek_unit(
                c_unit, chapter, verse, g_words, v6_hygiene=True
            )
            raw_g_key = raw_key_map.get(key, key)
            if not _pair_allowed_by_blind_policy(
                book=book,
                c_unit=c_unit,
                g_unit=g_unit,
                swete_fname=chosen_name,
                raw_g_key=raw_g_key,
                blind_policy=blind_policy,
            ):
                continue
            matched_c.add(key)
            matched_g.add(key)
            raw_pairs.append((book, c_unit, g_unit))

        # Monotone chapter-level DP recovery on remaining unmatched verses
        c_by_ch: dict[int, list[tuple[int, CopticUnit]]] = defaultdict(list)
        g_by_ch: dict[int, list[tuple[int, list[str]]]] = defaultdict(list)
        for (ch, vs), u in sorted(coptic.items()):
            if (ch, vs) not in matched_c and u.morphemes:
                c_by_ch[ch].append((vs, u))
        for (ch, vs), ws in sorted(greek.items()):
            if (ch, vs) not in matched_g and ws:
                g_by_ch[ch].append((vs, ws))
        for ch, c_rem in sorted(c_by_ch.items()):
            g_rem = g_by_ch.get(ch, [])
            if not g_rem:
                continue
            for _cv, cu, gv, gw in _recover_chapter_pairs_dp(c_rem, g_rem):
                if (book, ch, cu.verse) in excluded_keys or (
                    book,
                    ch,
                    gv,
                ) in excluded_keys:
                    continue
                g_unit = _make_swete_greek_unit(cu, ch, gv, gw, v6_hygiene=True)
                raw_g_key = raw_key_map.get((ch, gv), (ch, gv))
                if not _pair_allowed_by_blind_policy(
                    book=book,
                    c_unit=cu,
                    g_unit=g_unit,
                    swete_fname=chosen_name,
                    raw_g_key=raw_g_key,
                    blind_policy=blind_policy,
                ):
                    continue
                raw_pairs.append((book, cu, g_unit))

    if not drop_misaligned_chapters or not raw_pairs:
        return [(cu, gu) for _, cu, gu in raw_pairs]

    # Run chapter-level length-correlation & Greek-loan anchor audit to drop any
    # misaligned Bohairic chapters automatically (e.g. LXX/MT chapter offsets).
    audit_input = [
        (
            cu.model_copy(
                update={
                    "unit_id": f"ot.{book}.{cu.chapter}.{cu.verse}",
                    "book": f"ot.{book}",
                }
            ),
            gu,
        )
        for book, cu, gu in raw_pairs
    ]
    audit = audit_ot_swete_alignment(audit_input)
    bad_chapters = {k for k, rep in audit.items() if rep.flagged_misaligned}
    return [
        (cu, gu) for book, cu, gu in raw_pairs if (book, cu.chapter) not in bad_chapters
    ]


__all__ = [
    "BOHAIRIC_NT_BOOK_TO_MORPHGNT",
    "BOHAIRIC_NT_SOURCE_ID",
    "BOHAIRIC_OT_BOOK_TO_CANON",
    "BOHAIRIC_OT_SOURCE_ID",
    "load_bohairic_nt_pairs",
    "load_bohairic_ot_pairs",
]
