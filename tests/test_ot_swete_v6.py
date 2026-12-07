# SPDX-License-Identifier: Apache-2.0
"""Unit and full-corpus tests for model-v6 Swete LXX x Sahidic OT hygiene."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    coptic_bound_group_ngrams,
    greek_bare_ngrams,
)
from zetodos_thomas.ingest.ot_swete import (
    BOOK_TO_SWETE,
    BOOK_TO_SWETE_V6,
    _make_swete_greek_unit,
    _normalize_book_keys,
    _normalize_swete_keys_v6,
    audit_ot_swete_alignment,
    load_ot_swete_pairs,
    load_sahidic_ot_chapters,
    parse_swete_file,
    swete_raw_chapter_ranges_for_ot_chapters,
    swete_raw_refs_for_ot_chapters,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OT_ZIP = REPO_ROOT / "data" / "downloads" / "sahidic-ot" / "sahidic.ot_TT.zip"
SWETE_DIR = REPO_ROOT / "data" / "downloads" / "lxx-swete"


def _make_tt_chapter(verses: dict[int, list[tuple[str, str, str, str | None]]]) -> str:
    """Build minimal valid SCRIPTORIUM ``.tt`` XML for synthetic unit tests."""
    lines: list[str] = []
    for vs, toks in sorted(verses.items()):
        lines.append(f'<verse_n verse_n="{vs}">')
        for idx, (norm, lemma, pos, lang) in enumerate(toks):
            lang_attr = f' lang="{lang}"' if lang else ""
            lines.append(f'<orig_group orig_group="{norm}">')
            lines.append(
                f'<norm xml:id="t{vs}_{idx}" norm="{norm}" lemma="{lemma}" '
                f'pos="{pos}"{lang_attr}>'
            )
            lines.append(f'<orig orig="{norm}">{norm}</orig>')
            lines.append("</norm>")
            lines.append("</orig_group>")
        lines.append("</verse_n>")
    return "\n".join(lines) + "\n"


def _mk_coptic(
    uid: str,
    chapter: int,
    verse: int,
    norms: list[str],
    *,
    greek_idx: frozenset[int] = frozenset(),
    book: str = "ot.test",
) -> CopticUnit:
    ms = [
        CopticMorpheme(
            seq=i,
            group_seq=i,
            orig=w,
            norm=w,
            lemma=w,
            pos="NPROP" if i in greek_idx else "N",
            lang="Greek" if i in greek_idx else None,
        )
        for i, w in enumerate(norms)
    ]
    return CopticUnit(
        unit_id=uid,
        source_id="scriptorium-sahidic-ot",
        book=book,
        chapter=chapter,
        verse=verse,
        original_text=" ".join(norms),
        normalized_text=" ".join(norms),
        morphemes=ms,
    )


def _mk_greek(uid: str, chapter: int, verse: int, words: list[str]) -> GreekUnit:
    toks = [
        GreekToken(
            id=f"swete-lxx:{uid}:{i}",
            unit_id=uid,
            seq=i,
            surface=w,
            normalized=w,
            lemma=w.lower(),
            morph=GreekMorphFeatures(pos="UNK"),
        )
        for i, w in enumerate(words)
    ]
    return GreekUnit(
        unit_id=uid,
        source_id="swete-lxx",
        book="ot.test",
        chapter=chapter,
        verse=verse,
        original_text=" ".join(words),
        normalized_text=" ".join(words),
        tokens=toks,
    )


# ---------------------------------------------------------------------------
# 1. Swete Cleaning & Proper-Noun Casing Preservation
# ---------------------------------------------------------------------------


def test_parse_swete_v6_cleaning_and_casing() -> None:
    raw = "\n".join(
        [
            # ALLCAPS opening words -> lowercase; proper nouns keep titlecase
            "1.1.1 ΕΝ",
            "1.1.1 ΑΡΧΗ",
            "1.1.1 ἐποίησεν",
            "1.1.1 Ἰσραὴλ",
            "1.1.1 ΚΑΙ",
            "1.1.1 Μωυσῆς",
            # Leading apparatus digits & superscripts
            "15.16.11 ¹¹ζητήσατε",
            "15.16.11 19καί",
            "15.16.11 59",
            "15.16.11 Δαυεὶδ",
            # Inline parenthesized superscript (Wisdom 11:5)
            "33.11.5 δι᾿",
            "33.11.5 (⁶)διὰ",
            "33.11.5 ⁶)τούτων",
            # Chapter-boundary Roman markers (Num 17:1 XVII/ΧVΙΙ, Gen 32:1 XXXIIεἰς)
            "4.17.1 ΧVΙΙ",
            "4.17.2 XVII",
            "1.32.1 XXXIIεἰς",
            "1.32.1 ὁδόν",
            "1.31.55 ἀπῆλθεν",
            "1.31.55 XXXII",
            # Corrupt OCR verses MUST be rejected in full
            "1.2.1 καί",
            "1.2.1 ABBREV",
            "1.2.2 καί",
            "1.2.2 Μrπτον",
            "1.2.3 καί",
            "1.2.3 0δῆδ",
            "1.2.4 καί",
            "1.2.4 19abc",
            "1.2.5 καί",
            "1.2.5 κݲςݲ",
            "1.2.6 εἶ(??)εν",
            "1.2.6 θεός",
        ]
    )

    parsed_v6 = parse_swete_file(raw, v6_hygiene=True)
    assert parsed_v6[(1, 1)] == [
        "εν",
        "αρχη",
        "ἐποίησεν",
        "Ἰσραὴλ",
        "και",
        "Μωυσῆς",
    ]
    assert parsed_v6[(16, 11)] == ["ζητήσατε", "καί", "Δαυεὶδ"]
    assert parsed_v6[(11, 5)] == ["δι᾿", "διὰ", "τούτων"]
    assert (17, 1) not in parsed_v6
    assert (17, 2) not in parsed_v6
    assert parsed_v6[(32, 1)] == ["εἰς", "ὁδόν"]
    assert parsed_v6[(31, 55)] == ["ἀπῆλθεν"]
    for bad_vs in range(1, 7):
        assert (2, bad_vs) not in parsed_v6

    # Legacy mode (v6_hygiene=False) preserves backward-compatible raw parsing
    parsed_legacy = parse_swete_file(raw, v6_hygiene=False)
    assert parsed_legacy[(1, 1)][0] == "ΕΝ"
    assert (17, 1) in parsed_legacy
    assert (2, 1) in parsed_legacy


def test_parse_swete_esther_ch10_canonical_vs_addition_f() -> None:
    raw = "\n".join(
        [
            "19.10.1a Ἔγραψεν",
            "19.10.1a ὁ",
            "19.10.1a βασιλεὺς",
            "19.10.2a καὶ",
            "19.10.2a Μήδων",
            "19.10.3a ὁ",
            "19.10.3a Μαρδοχαῖος",
            "19.10.1 Καὶ",
            "19.10.1 εἶπεν",
            "19.10.2 ἐμνήσθην",
            "19.10.11 Πτολεμαίου",
        ]
    )
    parsed = parse_swete_file(raw, swete_filename="19.Esther.txt", v6_hygiene=True)
    assert parsed[(10, 1)] == ["Ἔγραψεν", "ὁ", "βασιλεὺς"]
    assert parsed[(10, 2)] == ["καὶ", "Μήδων"]
    assert parsed[(10, 3)] == ["ὁ", "Μαρδοχαῖος"]
    assert parsed[(10, 4)] == ["Καὶ", "εἶπεν"]
    assert parsed[(10, 5)] == ["ἐμνήσθην"]
    assert parsed[(10, 14)] == ["Πτολεμαίου"]

    # Legacy mode ignores 10.1a..3a and keeps Add F at 10.1..11
    legacy = parse_swete_file(raw, v6_hygiene=False)
    assert legacy[(10, 1)] == ["Καὶ", "εἶπεν"]
    assert (10, 14) not in legacy


def test_make_swete_greek_unit_preserves_proper_noun_casing_in_v6() -> None:
    cu = _mk_coptic("ot.Genesis.1.1", 1, 1, ["ⲡ", "ⲛⲟⲩⲧⲉ"])
    words = ["ΕΝ", "εἶπεν", "Ἰσραὴλ", "Μωυσῆς", "Δαυείδ,"]

    gu_legacy = _make_swete_greek_unit(cu, 1, 1, words, v6_hygiene=False)
    assert [t.normalized for t in gu_legacy.tokens] == [
        "εν",
        "εἶπεν",
        "ἰσραὴλ",
        "μωυσῆς",
        "δαυείδ,",
    ]
    assert not any(t.normalized[0].isupper() for t in gu_legacy.tokens)

    gu_v6 = _make_swete_greek_unit(cu, 1, 1, words, v6_hygiene=True)
    assert [t.normalized for t in gu_v6.tokens] == [
        "εν",
        "εἶπεν",
        "Ἰσραὴλ",
        "Μωυσῆς",
        "Δαυείδ",
    ]
    assert gu_v6.normalized_text == "εν εἶπεν Ἰσραὴλ Μωυσῆς Δαυείδ"


# ---------------------------------------------------------------------------
# 2. Versification Remapping (All 17+ Books & Epistle of Jeremiah)
# ---------------------------------------------------------------------------


def test_normalize_swete_keys_v6_wisdom_sirach_proverbs_and_boundaries() -> None:
    # 1. Wisdom: ch. 16..20 -> 15..19, 3:4 splice drop, 5:14..23, 6:4..25, 11:6..26
    wis_raw = {
        (3, 3): ["w3_3"],
        (3, 4): ["corrupt_splice"],
        (5, 13): ["w5_13"],
        (5, 14): ["w5_14"],
        (5, 23): ["w5_23"],
        (6, 3): ["w6_3"],
        (6, 4): ["w6_4"],
        (6, 21): ["w6_21"],
        (6, 22): ["w6_22"],
        (6, 25): ["w6_25"],
        (11, 5): ["w11_5"],
        (11, 6): ["w11_6"],
        (11, 26): ["w11_26"],
        (16, 1): ["w15_1"],
        (17, 29): ["w16_29"],
        (18, 9): ["w17_9"],
        (18, 10): ["w17_9b_drop"],
        (18, 11): ["w17_10"],
        (19, 25): ["w18_25"],
        (20, 12): ["w19_12"],
        (20, 13): ["w19_12b_drop"],
        (20, 14): ["w19_13"],
        (20, 22): ["w19_21"],
    }
    wis = _normalize_swete_keys_v6("33.Sapientia_Salomonis.txt", wis_raw)
    assert (3, 4) not in wis
    assert wis[(3, 3)] == ["w3_3"]
    assert wis[(5, 15)] == ["w5_14"]
    assert wis[(5, 24)] == ["w5_23"]
    assert wis[(6, 5)] == ["w6_4"]
    assert wis[(6, 22)] == ["w6_21"]
    assert wis[(6, 24)] == ["w6_22"]
    assert wis[(6, 27)] == ["w6_25"]
    assert wis[(11, 5)] == ["w11_5"]
    assert wis[(11, 7)] == ["w11_6"]
    assert wis[(11, 27)] == ["w11_26"]
    assert wis[(15, 1)] == ["w15_1"]
    assert wis[(16, 29)] == ["w16_29"]
    assert wis[(17, 9)] == ["w17_9"]
    assert wis[(17, 10)] == ["w17_10"]
    assert wis[(18, 25)] == ["w18_25"]
    assert wis[(19, 13)] == ["w19_13"]
    assert wis[(19, 21)] == ["w19_21"]

    # 2. Sirach leaf-swap
    sir_raw = {
        (30, 1): ["s30_1"],
        (33, 25): ["s30_25"],
        (33, 40): ["s30_40"],
        (34, 1): ["s31_1"],
        (35, 26): ["s32_26"],
        (36, 1): ["s33_1"],
        (36, 12): ["s33_12"],
        (31, 1): ["s34_1"],
        (32, 24): ["s35_24"],
        (33, 1): ["s36_1"],
        (33, 15): ["s36_15"],
        (36, 17): ["s36_17"],
    }
    sir = _normalize_swete_keys_v6("34.Ecclesiasticus.txt", sir_raw)
    assert sir[(30, 25)] == ["s30_25"]
    assert sir[(30, 40)] == ["s30_40"]
    assert sir[(31, 1)] == ["s31_1"]
    assert sir[(32, 26)] == ["s32_26"]
    assert sir[(33, 1)] == ["s33_1"]
    assert sir[(34, 1)] == ["s34_1"]
    assert sir[(35, 24)] == ["s35_24"]
    assert sir[(36, 1)] == ["s36_1"]
    assert sir[(36, 17)] == ["s36_17"]

    # 3. Proverbs transposition + chapter shifts
    prov_raw = {
        (3, 19): ["p3_19_drop"],
        (3, 20): ["p3_19"],
        (3, 35): ["p3_34"],
        (16, 2): ["p15_30"],
        (16, 3): ["p15_32"],
        (16, 4): ["p15_33"],
        (16, 5): ["p16_2"],
        (16, 6): ["p16_5"],
        (18, 23): ["p19_3"],
        (19, 1): ["p19_4"],
        (19, 26): ["p19_29"],
        (20, 10): ["p20_20"],
        (20, 13): ["p20_10"],
        (20, 17): ["p20_23"],
        (24, 24): ["p30_1"],
        (24, 37): ["p30_14"],
        (24, 38): ["p24_23"],
        (24, 49): ["p24_34"],
        (24, 50): ["p30_15"],
        (24, 68): ["p30_33"],
        (24, 69): ["p31_1"],
        (24, 77): ["p31_9"],
        (29, 28): ["p31_10"],
        (29, 49): ["p31_31"],
    }
    prov = _normalize_swete_keys_v6("29.Proverbia.txt", prov_raw)
    assert prov[(3, 19)] == ["p3_19"]
    assert prov[(3, 34)] == ["p3_34"]
    assert prov[(15, 30)] == ["p15_30"]
    assert prov[(15, 32)] == ["p15_32"]
    assert prov[(15, 33)] == ["p15_33"]
    assert prov[(16, 2)] == ["p16_2"]
    assert prov[(16, 5)] == ["p16_5"]
    assert prov[(19, 3)] == ["p19_3"]
    assert prov[(19, 4)] == ["p19_4"]
    assert prov[(19, 29)] == ["p19_29"]
    assert prov[(20, 10)] == ["p20_10"]
    assert prov[(20, 20)] == ["p20_20"]
    assert prov[(20, 23)] == ["p20_23"]
    assert prov[(24, 23)] == ["p24_23"]
    assert prov[(24, 34)] == ["p24_34"]
    assert prov[(30, 1)] == ["p30_1"]
    assert prov[(30, 14)] == ["p30_14"]
    assert prov[(30, 15)] == ["p30_15"]
    assert prov[(30, 33)] == ["p30_33"]
    assert prov[(31, 1)] == ["p31_1"]
    assert prov[(31, 9)] == ["p31_9"]
    assert prov[(31, 10)] == ["p31_10"]
    assert prov[(31, 31)] == ["p31_31"]

    # 4. MT/LXX chapter-boundary shifts spot checks across all remaining files
    assert _normalize_swete_keys_v6(
        "01.Genesis.txt", {(31, 55): ["a"], (32, 1): ["b"]}
    ) == {
        (32, 1): ["a"],
        (32, 2): ["b"],
    }
    assert _normalize_swete_keys_v6(
        "02.Exodus.txt", {(8, 1): ["a"], (8, 5): ["b"], (22, 1): ["c"], (22, 2): ["d"]}
    ) == {(7, 26): ["a"], (8, 1): ["b"], (21, 37): ["c"], (22, 1): ["d"]}
    assert _normalize_swete_keys_v6(
        "03.Leviticus.txt",
        {(6, 1): ["a"], (6, 8): ["b"], (6, 31): ["c"], (7, 1): ["d"]},
    ) == {(5, 20): ["a"], (6, 1): ["b"], (7, 1): ["c"], (7, 11): ["d"]}
    assert _normalize_swete_keys_v6(
        "04.Numeri.txt",
        {(13, 1): ["a"], (13, 2): ["b"], (16, 36): ["c"], (17, 2): ["d"]},
    ) == {(12, 16): ["a"], (13, 1): ["b"], (17, 1): ["c"], (17, 17): ["d"]}
    assert _normalize_swete_keys_v6(
        "05.Deuteronomium.txt",
        {
            (12, 32): ["a"],
            (13, 1): ["b"],
            (14, 14): ["c"],
            (22, 30): ["d"],
            (23, 1): ["e"],
            (29, 1): ["f"],
            (29, 2): ["g"],
        },
    ) == {
        (13, 1): ["a"],
        (13, 2): ["b"],
        (14, 15): ["c"],
        (23, 1): ["d"],
        (23, 2): ["e"],
        (28, 69): ["f"],
        (29, 1): ["g"],
    }
    assert _normalize_swete_keys_v6(
        "11.Regnorum_I.txt", {(20, 43): ["a"], (21, 1): ["b"]}
    ) == {(21, 1): ["a"], (21, 2): ["b"]}
    assert _normalize_swete_keys_v6(
        "12.Regnorum_II.txt", {(18, 33): ["a"], (19, 1): ["b"]}
    ) == {(19, 1): ["a"], (19, 2): ["b"]}
    assert _normalize_swete_keys_v6(
        "48.Isaias.txt", {(64, 1): ["a"], (64, 2): ["drop"], (64, 3): ["b"]}
    ) == {(64, 1): ["a"], (64, 2): ["b"]}
    assert _normalize_swete_keys_v6(
        "49.Jeremias.txt",
        {
            (9, 1): ["a"],
            (9, 2): ["b"],
            (29, 8): ["c"],
            (30, 1): ["d"],
            (30, 7): ["e"],
            (32, 1): ["f"],
        },
    ) == {
        (8, 23): ["a"],
        (9, 1): ["b"],
        (30, 1): ["c"],
        (30, 17): ["d"],
        (30, 24): ["e"],
        (32, 15): ["f"],
    }
    assert _normalize_swete_keys_v6(
        "53.Ezechiel.txt", {(20, 45): ["a"], (21, 1): ["b"]}
    ) == {(21, 1): ["a"], (21, 6): ["b"]}
    assert _normalize_swete_keys_v6("36.Osee.txt", {(1, 10): ["a"], (2, 1): ["b"]}) == {
        (2, 1): ["a"],
        (2, 3): ["b"],
    }
    assert _normalize_swete_keys_v6(
        "38.Michaeas.txt", {(5, 1): ["a"], (5, 2): ["b"]}
    ) == {(4, 14): ["a"], (5, 1): ["b"]}
    assert _normalize_swete_keys_v6(
        "46.Zacharias.txt", {(1, 18): ["a"], (2, 1): ["b"]}
    ) == {(2, 1): ["a"], (2, 5): ["b"]}
    assert _normalize_swete_keys_v6(
        "31.Canticum.txt",
        {(5, 17): ["a"], (6, 1): ["b"], (6, 12): ["c"], (7, 1): ["d"]},
    ) == {(6, 1): ["a"], (6, 2): ["b"], (7, 1): ["c"], (7, 2): ["d"]}
    assert _normalize_swete_keys_v6(
        "28.Odae.txt", {(1, 1): ["ignore"], (8, 1): ["pm1"], (8, 15): ["pm15"]}
    ) == {(1, 1): ["pm1"], (1, 15): ["pm15"]}


def test_epistle_of_jeremiah_v6_fixes_superscription_v1_collision() -> None:
    u_sup = _mk_coptic("ot.Epistle_of_Jeremiah.0.1", 0, 1, ["ⲁⲛⲧⲓⲅⲣⲁⲫⲟⲛ"])
    u_v1 = _mk_coptic("ot.Epistle_of_Jeremiah.1.1", 1, 1, ["ⲛⲟⲃⲉ"])
    u_v2 = _mk_coptic("ot.Epistle_of_Jeremiah.1.2", 1, 2, ["ⲃⲁⲃⲩⲗⲱⲛ"])

    # Legacy collision behavior preserved when v6_hygiene=False
    legacy = _normalize_book_keys(
        "Epistle_of_Jeremiah", {(0, 1): u_sup, (1, 1): u_v1, (1, 2): u_v2}
    )
    assert legacy[(0, 1)].unit_id == "ot.Epistle_of_Jeremiah.0.1"
    assert (0, 0) not in legacy

    # v6_hygiene=True cleanly separates superscription (0, 0) and verse 1 (0, 1)
    v6 = _normalize_book_keys(
        "Epistle_of_Jeremiah",
        {(0, 1): u_sup, (1, 1): u_v1, (1, 2): u_v2},
        v6_hygiene=True,
    )
    assert v6[(0, 0)].unit_id == "ot.Epistle_of_Jeremiah.0.1"
    assert v6[(0, 1)].unit_id == "ot.Epistle_of_Jeremiah.1.1"
    assert v6[(0, 2)].unit_id == "ot.Epistle_of_Jeremiah.1.2"


# ---------------------------------------------------------------------------
# 3. BlindExclusionPolicy Enforcement & Raw Swete Ref Holdout Mapping
# ---------------------------------------------------------------------------


def test_blind_exclusion_policy_enforced_across_ot_and_swete(tmp_path: Path) -> None:
    ot_zip = tmp_path / "sahidic.ot_TT.zip"
    swete_dir = tmp_path / "lxx-swete" / "data"
    swete_dir.mkdir(parents=True)

    with zipfile.ZipFile(ot_zip, "w") as zf:
        # Unmapped Ecclesiastes + Prayer of Manasses + colophon Subscriptio
        zf.writestr(
            "21_Ecclesiastes_01.tt",
            _make_tt_chapter({1: [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None)]}),
        )
        zf.writestr(
            "23_Isaiah_0Subscriptio.tt",
            _make_tt_chapter({1: [("ⲧⲉⲗⲟⲥ", "ⲧⲉⲗⲟⲥ", "N", "Greek")]}),
        )
        zf.writestr(
            "83_Prayer_of_Manasses_01.tt",
            _make_tt_chapter(
                {
                    1: [("ⲡ", "ⲡ", "ART", None), ("ϫⲟⲉⲓⲥ", "ϫⲟⲉⲓⲥ", "N", None)],
                    2: [("ⲡ", "ⲡ", "ART", None), ("ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N", None)],
                }
            ),
        )
        # Proverbs 30:1 (transposed from Swete 24:24) + Proverbs 1:1 (normal)
        zf.writestr(
            "20_Proverbs_01.tt",
            _make_tt_chapter(
                {
                    1: [
                        ("ⲛ", "ⲡ", "ART", None),
                        ("ⲡⲁⲣϩⲟⲓⲙⲓⲁ", "ⲡⲁⲣϩⲟⲓⲙⲓⲁ", "N", "Greek"),
                    ],
                    2: [
                        ("ⲁ", "ⲁ", "APST", None),
                        ("ϥ", "ⲛⲧⲟϥ", "PPERS", None),
                        ("ϫⲱ", "ϫⲱ", "V", None),
                        ("ⲙ", "ⲛ", "PREP", None),
                        ("ⲡ", "ⲡ", "ART", None),
                        ("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None),
                    ],
                }
            ),
        )
        zf.writestr(
            "20_Proverbs_30.tt",
            _make_tt_chapter(
                {1: [("ⲛⲁ", "ⲡⲁ", "PPOS", None), ("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None)]}
            ),
        )
        # Wisdom 15:1 (shifted from Swete 16:1) + Ruth 1:1 (excluded whole book)
        zf.writestr(
            "27_Wisdom_15.tt",
            _make_tt_chapter(
                {1: [("ⲛⲧⲟⲕ", "ⲛⲧⲟⲕ", "PPERI", None), ("ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N", None)]}
            ),
        )
        zf.writestr(
            "08_Ruth_01.tt",
            _make_tt_chapter(
                {1: [("ⲁ", "ⲁ", "APST", None), ("ⲥ", "ⲛⲧⲟⲥ", "PPERS", None)]}
            ),
        )

    (swete_dir / "28.Odae.txt").write_text(
        "28.8.1 Κύριε\n28.8.1 παντοκράτωρ\n28.8.2 ὁ\n28.8.2 θεός\n",
        encoding="utf-8",
    )
    (swete_dir / "29.Proverbia.txt").write_text(
        "\n".join(
            [
                "29.1.1 Παροιμίαι",
                "29.1.1 Σαλωμῶντος",
                "29.1.2 ὁ",
                "29.1.2 λόγος",
                "29.1.2 τοῦ",
                "29.1.2 θεοῦ",
                "29.1.2 ζῶν",
                "29.1.2 ἐστίν",
                "29.24.24 Τοὺς",
                "29.24.24 λόγους",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (swete_dir / "33.Sapientia_Salomonis.txt").write_text(
        "33.16.1 Σὺ\n33.16.1 θεός\n",
        encoding="utf-8",
    )
    (swete_dir / "10.Ruth.txt").write_text(
        "10.1.1 Καὶ\n10.1.1 ἐγένετο\n",
        encoding="utf-8",
    )

    # include_unmapped=True loads Ecclesiastes + Prayer_of_Manasses, skips Subscriptio
    all_ot = load_sahidic_ot_chapters(ot_zip, include_unmapped=True)
    assert "Ecclesiastes" in all_ot
    assert "Prayer_of_Manasses" in all_ot
    assert "Isaiah" not in all_ot
    default_ot = load_sahidic_ot_chapters(ot_zip, include_unmapped=False)
    assert "Ecclesiastes" not in default_ot
    assert "Prayer_of_Manasses" not in default_ot

    # Without policy, v6 pairs all 5 mapped books (incl. PrMan, Prov 30:1, Wis 15:1)
    unfiltered = load_ot_swete_pairs(ot_zip, tmp_path / "lxx-swete", v6_hygiene=True)
    unfiltered_ids = {c.unit_id for c, _ in unfiltered}
    assert {
        "ot.Prayer_of_Manasses.1.1",
        "ot.Prayer_of_Manasses.1.2",
        "ot.Proverbs.1.1",
        "ot.Proverbs.1.2",
        "ot.Proverbs.30.1",
        "ot.Wisdom.15.1",
        "ot.Ruth.1.1",
    } == unfiltered_ids

    # Build strict BlindExclusionPolicy testing EVERY exclusion vector:
    # - whole book: Ruth
    # - raw Swete ref BEFORE remapping: 28.Odae.txt (8, 1) -> blocks PrMan 1:1 only
    # - raw Swete ref BEFORE remapping: 29.Proverbia.txt (24, 24) -> blocks Prov 30:1
    # - OT chapter range: Wisdom 15..19 -> blocks Wisdom 15:1
    # - blocked Greek 5-gram: blocks Proverbs 1:2
    policy = BlindExclusionPolicy(
        split_id="test-blind-v6",
        excluded_ot_books=frozenset({"Ruth"}),
        excluded_ot_chapter_ranges=(("Wisdom", 15, 19),),
        excluded_swete_files=frozenset({"10.Ruth.txt"}),
        excluded_swete_chapter_ranges=(
            ("28.Odae.txt", 8, 1, 1),
            ("29.Proverbia.txt", 24, 24, 37),
        ),
        blocked_greek_5grams=frozenset(greek_bare_ngrams("ὁ λόγος τοῦ θεοῦ ζῶν ἐστίν")),
    )

    # parse_swete_file enforces file, raw ref, and Greek 5-gram exclusions
    assert (
        parse_swete_file(
            swete_dir / "10.Ruth.txt", v6_hygiene=True, blind_policy=policy
        )
        == {}
    )
    odae_filtered = parse_swete_file(
        swete_dir / "28.Odae.txt", v6_hygiene=True, blind_policy=policy
    )
    assert (8, 1) not in odae_filtered and (8, 2) in odae_filtered
    prov_filtered = parse_swete_file(
        swete_dir / "29.Proverbia.txt", v6_hygiene=True, blind_policy=policy
    )
    assert (1, 1) in prov_filtered
    assert (1, 2) not in prov_filtered  # blocked by Greek 5-gram
    assert (24, 24) not in prov_filtered  # blocked by raw Swete ref

    # load_ot_swete_pairs retains ONLY Prayer_of_Manasses 1:2 and Proverbs 1:1
    filtered_pairs = load_ot_swete_pairs(
        ot_zip, tmp_path / "lxx-swete", v6_hygiene=True, blind_policy=policy
    )
    assert {c.unit_id for c, _ in filtered_pairs} == {
        "ot.Prayer_of_Manasses.1.2",
        "ot.Proverbs.1.1",
    }

    # Coptic bound-group 5-gram exclusion inside load_sahidic_ot_chapters
    coptic_ng_policy = BlindExclusionPolicy(
        split_id="test-coptic-5gram",
        blocked_coptic_bound_5grams=frozenset(
            coptic_bound_group_ngrams("ⲁ ϥ ϫⲱ ⲙ ⲡ ϣⲁϫⲉ")
        ),
    )
    ot_c_filtered = load_sahidic_ot_chapters(
        ot_zip, include_unmapped=True, blind_policy=coptic_ng_policy
    )
    assert (1, 2) not in ot_c_filtered["Proverbs"]
    assert (1, 1) in ot_c_filtered["Proverbs"]


def test_swete_raw_refs_for_ot_chapters_transpositions_and_multirecension() -> None:
    # Proverbs 30-31 -> exact 64 raw refs in ch. 24 (24..37, 50..77) and ch. 29 (28..49)
    prov_30_31 = swete_raw_refs_for_ot_chapters("Proverbs", 30, 31)
    assert len(prov_30_31) == 64
    assert ("29.Proverbia.txt", 24, 24) in prov_30_31
    assert ("29.Proverbia.txt", 24, 37) in prov_30_31
    assert ("29.Proverbia.txt", 24, 38) not in prov_30_31  # belongs to Prov 24:23!
    assert ("29.Proverbia.txt", 24, 50) in prov_30_31
    assert ("29.Proverbia.txt", 24, 77) in prov_30_31
    assert ("29.Proverbia.txt", 29, 28) in prov_30_31
    assert ("29.Proverbia.txt", 29, 49) in prov_30_31
    assert ("29.Proverbia.txt", 29, 27) not in prov_30_31

    prov_ranges = swete_raw_chapter_ranges_for_ot_chapters("Proverbs", 30, 31)
    assert prov_ranges == [
        ("29.Proverbia.txt", 24, 24, 37),
        ("29.Proverbia.txt", 24, 50, 77),
        ("29.Proverbia.txt", 29, 28, 49),
    ]

    # Wisdom 15-19 -> raw Swete chapters 16-20 (not 15-19!)
    wis_ranges = swete_raw_chapter_ranges_for_ot_chapters("Wisdom", 15, 19)
    assert wis_ranges == [
        ("33.Sapientia_Salomonis.txt", 16, 1, 19),
        ("33.Sapientia_Salomonis.txt", 17, 1, 29),
        ("33.Sapientia_Salomonis.txt", 18, 1, 21),
        ("33.Sapientia_Salomonis.txt", 19, 1, 25),
        ("33.Sapientia_Salomonis.txt", 20, 1, 22),
    ]

    # Prayer of Manasses -> 28.Odae.txt ch. 8 (vv 1-15)
    assert swete_raw_chapter_ranges_for_ot_chapters("Prayer_of_Manasses", 1, 1) == [
        ("28.Odae.txt", 8, 1, 15)
    ]

    # Sirach 31-32 -> raw Swete ch. 34-35 (leaf-swap inverted)
    assert swete_raw_chapter_ranges_for_ot_chapters("Sirach", 31, 32) == [
        ("34.Ecclesiasticus.txt", 34, 1, 31),
        ("34.Ecclesiasticus.txt", 35, 1, 26),
    ]

    # Genesis 32 -> raw (31, 55) + (32, 1..32); Genesis 31 stops at 54
    assert swete_raw_chapter_ranges_for_ot_chapters("Genesis", 32, 32) == [
        ("01.Genesis.txt", 31, 55, 55),
        ("01.Genesis.txt", 32, 1, 32),
    ]
    assert swete_raw_chapter_ranges_for_ot_chapters("Genesis", 31, 31) == [
        ("01.Genesis.txt", 31, 1, 54)
    ]

    # Joel 3-4 -> raw (2, 28..32) + (3, 1..21)
    assert swete_raw_chapter_ranges_for_ot_chapters("Joel", 3, 4) == [
        ("39.Joel.txt", 2, 28, 32),
        ("39.Joel.txt", 3, 1, 21),
    ]

    # Epistle of Jeremiah ch. 1 -> raw (0, 1..72); Ecclesiastes -> []
    assert swete_raw_chapter_ranges_for_ot_chapters("Epistle_of_Jeremiah", 1, 1) == [
        ("52.Epistula_Jeremiae.txt", 0, 1, 72)
    ]
    assert swete_raw_refs_for_ot_chapters("Ecclesiastes", 1, 12) == []

    # Multi-recension Daniel includes BOTH OG and Theodotion files
    dan_files = {f for f, _, _ in swete_raw_refs_for_ot_chapters("Daniel", 1, 1)}
    assert dan_files == {
        "56.Daniel_translatio_Graeca.txt",
        "57.Daniel_Theodotionis_versio.txt",
    }


# ---------------------------------------------------------------------------
# 4. audit_ot_swete_alignment Synthetic Unit Tests
# ---------------------------------------------------------------------------


def test_audit_ot_swete_alignment_distinguishes_aligned_vs_shifted() -> None:
    stems = [
        ("ⲇⲓⲕⲁⲓⲟⲥ", "δίκαιος"),
        ("ⲥⲟⲫⲓⲁ", "σοφία"),
        ("ⲕⲟⲥⲙⲟⲥ", "κόσμος"),
        ("ⲡⲛⲉⲩⲙⲁ", "πνεῦμα"),
        ("ⲑⲣⲟⲛⲟⲥ", "θρόνος"),
        ("ⲕⲣⲓⲥⲓⲥ", "κρίσις"),
        ("ⲉⲗⲡⲓⲥ", "ἐλπίς"),
        ("ⲯⲩⲭⲏ", "ψυχή"),
    ]
    lengths = [4, 14, 6, 18, 5, 16, 7, 20]

    aligned_pairs: list[tuple[CopticUnit, GreekUnit]] = []
    shifted_pairs: list[tuple[CopticUnit, GreekUnit]] = []
    for i, ((c_st, g_st), clen) in enumerate(zip(stems, lengths, strict=True), start=1):
        cu = _mk_coptic(
            f"ot.Wisdom.16.{i}",
            16,
            i,
            [c_st] + ["ⲣⲱⲙⲉ"] * (clen - 1),
            greek_idx=frozenset({0}),
            book="ot.wisdom",
        )
        gu = _mk_greek(
            f"ot.Wisdom.16.{i}",
            16,
            i,
            [g_st] + ["λόγος"] * max(1, clen // 2 - 1),
        )
        aligned_pairs.append((cu, gu))

        # Shift Greek by +1 cyclically to simulate a 1-verse misalignment
        j = i % len(stems)
        g_bad_st = stems[j][1]
        g_bad_len = max(1, lengths[j] // 2 - 1)
        gu_bad = _mk_greek(
            f"ot.Wisdom.16.{i}",
            16,
            i,
            [g_bad_st] + ["λόγος"] * g_bad_len,
        )
        shifted_pairs.append((cu, gu_bad))

    aligned_audit = audit_ot_swete_alignment(aligned_pairs)[("Wisdom", 16)]
    assert aligned_audit.pair_count == 8
    assert aligned_audit.length_correlation is not None
    assert aligned_audit.length_correlation > 0.95
    assert aligned_audit.anchor_match_rate == 1.0
    assert aligned_audit.flagged_misaligned is False

    shifted_audit = audit_ot_swete_alignment(shifted_pairs)[("Wisdom", 16)]
    assert shifted_audit.pair_count == 8
    assert shifted_audit.anchor_match_rate == 0.0
    assert shifted_audit.length_correlation is not None
    assert shifted_audit.length_correlation < 0.0
    assert shifted_audit.flagged_misaligned is True


# ---------------------------------------------------------------------------
# 5. Full-Corpus Local Verification (CI-safe via skipif when downloads absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (OT_ZIP.is_file() and SWETE_DIR.is_dir()),
    reason="Local Sahidic OT / Swete LXX downloads not present in this environment",
)
def test_real_corpus_v6_hygiene_alignment_casing_and_blind_policy() -> None:
    # 1. load_sahidic_ot_chapters(include_unmapped=True) loads all 46 books
    ot_all = load_sahidic_ot_chapters(OT_ZIP, include_unmapped=True)
    assert len(ot_all) == 46
    assert "Ecclesiastes" in ot_all
    assert "Prayer_of_Manasses" in ot_all

    # 2. Legacy v6_hygiene=False stays unchanged (44 books, 0 capitalized norm tokens)
    legacy_pairs = load_ot_swete_pairs(
        OT_ZIP, SWETE_DIR, recover_versification=True, v6_hygiene=False
    )
    legacy_books = {c.unit_id.split(".")[1] for c, _ in legacy_pairs}
    assert len(legacy_books) == len(BOOK_TO_SWETE) == 44
    legacy_cap_count = sum(
        1
        for _, gu in legacy_pairs
        for tok in gu.tokens
        if tok.normalized
        and tok.normalized[0].isupper()
        and not tok.normalized.isupper()
    )
    assert legacy_cap_count == 0
    legacy_audit = audit_ot_swete_alignment(legacy_pairs)
    legacy_flagged = [k for k, v in legacy_audit.items() if v.flagged_misaligned]
    assert len(legacy_flagged) >= 20

    # 3. v6_hygiene=True covers all 45 books, fixes all 34 blocks, keeps proper nouns
    v6_pairs = load_ot_swete_pairs(
        OT_ZIP, SWETE_DIR, recover_versification=True, v6_hygiene=True
    )
    v6_books = {c.unit_id.split(".")[1] for c, _ in v6_pairs}
    assert len(v6_books) == len(BOOK_TO_SWETE_V6) == 45
    assert "Prayer_of_Manasses" in v6_books

    v6_cap_count = sum(
        1
        for _, gu in v6_pairs
        for tok in gu.tokens
        if tok.normalized
        and tok.normalized[0].isupper()
        and not tok.normalized.isupper()
    )
    assert v6_cap_count > 5000

    v6_audit = audit_ot_swete_alignment(v6_pairs)
    v6_flagged = [k for k, v in v6_audit.items() if v.flagged_misaligned]
    assert v6_flagged == [], f"Unexpected misaligned chapters in v6: {v6_flagged}"

    # Verify previously broken chapters jumped to clean alignment / recovered pairs
    for bk, ch in (
        ("Genesis", 32),
        ("Exodus", 8),
        ("Exodus", 22),
        ("Leviticus", 6),
        ("Leviticus", 7),
        ("Numbers", 13),
        ("Numbers", 17),
        ("Deuteronomy", 13),
        ("Deuteronomy", 14),
        ("Deuteronomy", 23),
        ("Deuteronomy", 29),
        ("I_Samuel", 21),
        ("II_Samuel", 19),
        ("Proverbs", 3),
        ("Proverbs", 19),
        ("Proverbs", 20),
        ("Proverbs", 24),
        ("Proverbs", 30),
        ("Proverbs", 31),
        ("Song_of_Solomon", 6),
        ("Song_of_Solomon", 7),
        ("Wisdom", 5),
        ("Wisdom", 6),
        ("Wisdom", 11),
        ("Wisdom", 15),
        ("Wisdom", 16),
        ("Wisdom", 17),
        ("Wisdom", 18),
        ("Wisdom", 19),
        ("Sirach", 30),
        ("Sirach", 31),
        ("Sirach", 32),
        ("Sirach", 33),
        ("Sirach", 34),
        ("Sirach", 35),
        ("Sirach", 36),
        ("Hosea", 2),
        ("Micah", 5),
        ("Zechariah", 2),
        ("Isaiah", 64),
        ("Jeremiah", 9),
        ("Jeremiah", 30),
        ("Jeremiah", 32),
        ("Epistle_of_Jeremiah", 1),
        ("Ezekiel", 21),
        ("Prayer_of_Manasses", 1),
    ):
        row = v6_audit[(bk, ch)]
        assert not row.flagged_misaligned, f"{bk} ch.{ch} still flagged: {row}"
        assert row.pair_count >= 4, f"{bk} ch.{ch} unexpectedly sparse: {row}"
        if row.length_correlation is not None:
            assert row.length_correlation >= 0.35, f"{bk} ch.{ch} low r: {row}"

    # Verify specific hygiene fixes on real corpus
    v6_by_uid = {c.unit_id: g for c, g in v6_pairs}
    assert "ot.Epistle_of_Jeremiah.0.1" in v6_by_uid
    assert "ot.Epistle_of_Jeremiah.1.1" in v6_by_uid
    assert "ot.Wisdom.3.4" not in v6_by_uid
    assert "ot.Numbers.17.16" not in v6_by_uid  # Num 17:1 "ΧVΙΙ" garbage dropped
    assert "ot.Esther.10.1" in v6_by_uid
    assert v6_by_uid["ot.Esther.10.1"].tokens[0].surface == "Ἔγραψεν"
    assert "ot.Prayer_of_Manasses.1.1" in v6_by_uid
    assert "ot.Proverbs.30.1" in v6_by_uid
    assert "ot.Wisdom.15.1" in v6_by_uid

    # 4. End-to-end BlindExclusionPolicy test on transposed holdout blocks
    sw_ranges = tuple(
        swete_raw_chapter_ranges_for_ot_chapters(
            "Proverbs", 30, 31, swete_dir=SWETE_DIR
        )
        + swete_raw_chapter_ranges_for_ot_chapters(
            "Wisdom", 15, 19, swete_dir=SWETE_DIR
        )
        + swete_raw_chapter_ranges_for_ot_chapters(
            "Prayer_of_Manasses", 1, 1, swete_dir=SWETE_DIR
        )
    )
    policy = BlindExclusionPolicy(
        split_id="live-blind-smoke-v6",
        excluded_ot_books=frozenset({"Prayer_of_Manasses"}),
        excluded_ot_chapter_ranges=(("Proverbs", 30, 31), ("Wisdom", 15, 19)),
        excluded_swete_chapter_ranges=sw_ranges,
    )
    filtered = load_ot_swete_pairs(
        OT_ZIP,
        SWETE_DIR,
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=policy,
    )
    for cu, gu in filtered:
        bk = cu.unit_id.split(".")[1]
        assert bk != "Prayer_of_Manasses"
        assert not (bk == "Proverbs" and cu.chapter in {30, 31})
        assert not (bk == "Wisdom" and 15 <= cu.chapter <= 19)
        assert not policy.is_excluded_unit_id(cu.unit_id)
        assert not policy.is_excluded_unit_id(gu.unit_id)
    # Non-held-out chapters of Proverbs & Wisdom remain cleanly populated
    assert any(c.unit_id == "ot.Proverbs.24.23" for c, _ in filtered)
    assert any(c.unit_id == "ot.Wisdom.11.7" for c, _ in filtered)
