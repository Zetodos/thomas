# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Sahidic OT hygiene recovery and zero-leakage Bohairic ingest."""

from __future__ import annotations

import zipfile
from pathlib import Path

from zetodos_thomas.greek.text import (
    format_greek_natural_lower,
)
from zetodos_thomas.greek.text import (
    is_clean_greek_sentence as _is_clean_greek_sentence,
)
from zetodos_thomas.ingest.bohairic_bible import (
    load_bohairic_nt_pairs,
    load_bohairic_ot_pairs,
)
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy, greek_bare_ngrams
from zetodos_thomas.ingest.ot_swete import (
    parse_ot_chapter_tt,
    parse_swete_file,
)
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures, GreekToken, GreekUnit


def _mini_tt(verses: list[tuple[int, list[tuple[str, str, str]]]]) -> str:
    lines = ['<meta corpus="test">']
    for vs, toks in verses:
        lines.append(f'<verse_n verse_n="{vs}">')
        for idx, (norm, lem, pos) in enumerate(toks, 1):
            lines.append(f'<orig_group orig_group="{norm}">')
            lines.append(f'<norm_group norm_group="{norm}">')
            lines.append(f'<orig orig="{norm}">')
            lines.append(
                f'<norm xml:id="u{vs}_{idx}" pos="{pos}" lemma="{lem}" norm="{norm}">'
            )
            lines.append(norm)
            lines.append("</norm></orig></norm_group></orig_group>")
        lines.append("</verse_n>")
    lines.append("</meta>")
    return "\n".join(lines)


def _mk_greek(uid: str, ch: int, vs: int, words: list[str]) -> GreekUnit:
    toks = [
        GreekToken(
            id=f"t:{uid}:{i}",
            unit_id=uid,
            seq=i,
            surface=w,
            normalized=w.lower(),
            lemma=w.lower(),
            morph=GreekMorphFeatures(pos="N"),
        )
        for i, w in enumerate(words)
    ]
    return GreekUnit(
        unit_id=uid,
        source_id="test",
        book=uid.split(".")[0],
        chapter=ch,
        verse=vs,
        original_text=" ".join(words),
        normalized_text=" ".join(w.lower() for w in words),
        tokens=toks,
    )


def test_elision_u02bc_and_swete_ocr_recovery() -> None:
    assert _is_clean_greek_sentence("καὶ ἐπʼ αὐτὸν καθʼ ἡμέραν", strict_v6=True)
    gu = _mk_greek("ot.Psalms.1.1", 1, 1, ["ἐπʼ", "αὐτὸν", "δι᾿", "οὐδʼ"])
    assert format_greek_natural_lower(gu) == "ἐπ’ αὐτὸν δι’ οὐδ’"

    raw_swete = "\n".join(
        [
            "1.1.1 D",
            "1.1.1 ’lσραὴλ",
            "1.1.1 ἐπʼ",
            "1.1.1 τῆ̣",
            "1.1.1 γῇ",
            "29.6.8 πορεύθητι",
            "29.6.8a καὶ",
            "29.6.8b μὴ",
            "29.6.8c ὀκνήσῃς",
        ]
    )
    parsed = parse_swete_file(raw_swete, v6_hygiene=True)
    assert parsed[(1, 1)] == ["Ἰσραὴλ", "ἐπʼ", "τῆ", "γῇ"]
    assert parsed[(6, 8)] == ["πορεύθητι", "καὶ", "μὴ", "ὀκνήσῃς"]


def test_ot_tt_html_unescape_and_ascii_o_repair() -> None:
    tt = _mini_tt([(1, [("ⲗⲁoⲥ", "ⲗⲁoⲥ", "N"), ("ϩⲏⲧ&gt;", "ϩⲏⲧ", "N")])])
    parsed = parse_ot_chapter_tt(tt, book="Psalms", chapter=1)
    assert parsed[1].morphemes[0].norm == "ⲗⲁⲟⲥ"
    assert parsed[1].morphemes[1].norm == "ϩⲏⲧ>"


def test_bohairic_nt_excludes_holdout_and_dev(tmp_path: Path) -> None:
    nt_zip = tmp_path / "bohairic.nt_TT.zip"
    with zipfile.ZipFile(nt_zip, "w") as zf:
        zf.writestr(
            "01_Matthew_05.tt",
            _mini_tt(
                [
                    (1, [("ⲡ", "ⲡ", "ART"), ("ϫⲱⲙ", "ϫⲱⲙ", "N")]),
                    (3, [("ⲛⲓ", "ⲡ", "ART"), ("ϩⲏⲕⲓ", "ϩⲏⲕⲓ", "N")]),
                ]
            ),
        )
    mg = {
        "matthew.5.1": _mk_greek("matthew.5.1", 5, 1, ["βίβλος", "γενέσεως"]),
        "matthew.5.3": _mk_greek("matthew.5.3", 5, 3, ["μακάριοι", "οἱ", "πτωχοί"]),
    }
    pairs = load_bohairic_nt_pairs(
        nt_zip, mg, allowed_nt_ids={"matthew.5.1"}, blind_policy=None
    )
    assert [c.unit_id for c, _ in pairs] == ["boh.nt.matthew.5.1"]


def test_bohairic_ot_excludes_blind_books_and_ot_dev(tmp_path: Path) -> None:
    ot_zip = tmp_path / "bohairic.ot_TT.zip"
    with zipfile.ZipFile(ot_zip, "w") as zf:
        # Locked blind books under Latinized names (Ionas -> Jonah, Habacuc -> Habakkuk)
        zf.writestr(
            "32_Ionas_01.tt",
            _mini_tt([(1, [("ⲁ", "ⲁ", "APST"), ("ⲥⲁϫⲓ", "ⲥⲁϫⲓ", "V")])]),
        )
        zf.writestr(
            "35_Habacuc_01.tt",
            _mini_tt([(1, [("ⲡ", "ⲡ", "ART"), ("ⲛⲟⲩϯ", "ⲛⲟⲩϯ", "N")])]),
        )
        # Non-blind book with 1 dev verse + 1 blocked-5gram verse + 1 clean train verse
        zf.writestr(
            "01_Genesis_01.tt",
            _mini_tt(
                [
                    (
                        1,
                        [
                            ("ϧⲉⲛ", "ϧⲉⲛ", "PREP"),
                            ("ⲟⲩ", "ⲟⲩ", "ART"),
                            ("ⲁⲣⲭⲏ", "ⲁⲣⲭⲏ", "N"),
                        ],
                    ),
                    (2, [("ⲡ", "ⲡ", "ART"), ("ⲕⲁϩⲓ", "ⲕⲁϩⲓ", "N")]),
                    (3, [("ⲡ", "ⲡ", "ART"), ("ⲟⲩⲱⲓⲛⲓ", "ⲟⲩⲱⲓⲛⲓ", "N")]),
                ]
            ),
        )
    swete_data = tmp_path / "lxx-swete" / "data"
    swete_data.mkdir(parents=True)
    (swete_data / "41.Jonas.txt").write_text(
        "41.1.1 καὶ\n41.1.1 ἐγένετο\n", encoding="utf-8"
    )
    (swete_data / "43.Habacuc.txt").write_text(
        "43.1.1 τὸ\n43.1.1 λῆμμα\n", encoding="utf-8"
    )
    (swete_data / "01.Genesis.txt").write_text(
        "\n".join(
            [
                "1.1.1 ἐν",
                "1.1.1 ἀρχῇ",
                "1.1.1 ἐποίησεν",
                "1.1.2 ἡ",
                "1.1.2 γῆ",
                "1.1.3 καὶ",
                "1.1.3 εἶπεν",
                "1.1.3 ὁ",
                "1.1.3 θεὸς",
                "1.1.3 φῶς",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    policy = BlindExclusionPolicy(
        split_id="test-blind",
        excluded_ot_books=frozenset({"Jonah", "Habakkuk"}),
        excluded_swete_files=frozenset({"41.Jonas.txt", "43.Habacuc.txt"}),
        blocked_greek_5grams=frozenset(
            greek_bare_ngrams("καὶ εἶπεν ὁ θεὸς φῶς", order=5)
        ),
    )
    pairs = load_bohairic_ot_pairs(
        ot_zip,
        tmp_path / "lxx-swete",
        blind_policy=policy,
        excluded_ot_keys={("Genesis", 1, 2)},
        drop_misaligned_chapters=False,
    )
    assert [c.unit_id for c, _ in pairs] == ["boh.ot.Genesis.1.1"]
