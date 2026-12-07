# SPDX-License-Identifier: Apache-2.0
"""Tests for model-v6 upstream hygiene & BlindExclusionPolicy enforcement."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

import zetodos_thomas.align.lemma_aligner as lemma_aligner_mod
from zetodos_thomas.align.lemma_aligner import (
    LexicalTranslationModel,
    extract_coptic_right_context,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    clean_nt_train_ids,
    coptic_bound_group_ngrams,
    greek_bare_ngrams,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import (
    MORPHGNT_BOOKS,
    load_morphgnt_nt,
    pair_horner_morphgnt,
)
from zetodos_thomas.ingest.ot_swete import load_sahidic_ot_chapters
from zetodos_thomas.integrations.aligners.types import (
    AlignerName,
    AlignmentLinks,
    BitextSentence,
    DirectionalAlignment,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, _bare_greek_key
from zetodos_thomas.lexicon.gloss_bridge import build_ccl_strongs_bridge
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.coptic_analyzer import (
    CopticAnalyzer,
    _extract_ccl_stems,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.ud_parser import CopticDependencyParser
from zetodos_thomas.neural.accent_restorer import KoineAccentRestorer
from zetodos_thomas.reconstruct.koine_lm import KoineNgramLM
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS_DIR = REPO_ROOT / "data" / "downloads"
OT_ZIP = DOWNLOADS_DIR / "sahidic-ot" / "sahidic.ot_TT.zip"
CCL_XML = DOWNLOADS_DIR / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
STRONGS_XML = DOWNLOADS_DIR / "strongs-greek" / "strongsgreek.xml"
MORPHGNT_DIR = DOWNLOADS_DIR / "morphgnt-sblgnt"
SWORD_DIR = DOWNLOADS_DIR / "sword"
SPLIT_PATH = REPO_ROOT / "data" / "training" / "splits" / "nt-split-v1.json"


# ---------------------------------------------------------------------------
# Synthetic fixture builders (CI-safe, zero download dependency)
# ---------------------------------------------------------------------------


def _make_tt_verse(
    verse_num: int,
    groups: list[list[tuple[str, str, str, int | None, str]]],
) -> str:
    """Build a Scriptorium ``.tt`` verse XML block from group/morpheme tuples.

    Each morpheme tuple is ``(norm, lemma, pos, head_1based_or_None, func)``.
    """
    lines = [f'<verse_n verse_n="{verse_num}">']
    tok_idx = 0
    for grp in groups:
        orig_grp = "".join(m[0] for m in grp)
        lines.append(f'<orig_group orig_group="{orig_grp}">')
        for norm, lemma, pos, head_1, func in grp:
            tok_idx += 1
            head_attr = f' head="#t{verse_num}_{head_1}"' if head_1 is not None else ""
            lines.append(
                f'<norm xml:id="t{verse_num}_{tok_idx}" norm="{norm}" '
                f'lemma="{lemma}" pos="{pos}"{head_attr} func="{func}">'
                f"{norm}</norm>"
            )
        lines.append("</orig_group>")
    lines.append("</verse_n>")
    return "\n".join(lines)


def _write_synthetic_ot_zip(
    path: Path,
    chapters: dict[tuple[int, str, int], list[str]],
) -> Path:
    """Write ``sahidic.ot_TT.zip`` from ``{(idx, Book, ch): [verse_xml, ...]}``."""
    with zipfile.ZipFile(path, "w") as zf:
        for (book_idx, book, ch), verses in chapters.items():
            fname = f"{book_idx:02d}_{book}_{ch}.tt"
            zf.writestr(fname, "\n".join(verses) + "\n")
    return path


def _make_coptic_unit(
    unit_id: str,
    morphs: list[tuple[int, str, str, str]],
    *,
    source_id: str = "copsahhorner",
    orig_text: str | None = None,
) -> CopticUnit:
    ms = [
        CopticMorpheme(
            id=f"{source_id}.{unit_id}.{idx}",
            unit_id=unit_id,
            seq=idx,
            group_seq=gseq,
            orig=norm,
            norm=norm,
            lemma=lemma,
            pos=pos,
        )
        for idx, (gseq, norm, lemma, pos) in enumerate(morphs)
    ]
    if orig_text is None:
        by_g: dict[int, list[str]] = {}
        for gseq, norm, _, _ in morphs:
            by_g.setdefault(gseq, []).append(norm)
        orig_text = " ".join("".join(by_g[k]) for k in sorted(by_g))
    return CopticUnit(
        unit_id=unit_id,
        source_id=source_id,
        book=unit_id.split(".")[0],
        chapter=1,
        verse=1,
        original_text=orig_text,
        normalized_text=" ".join(m.norm for m in ms),
        morphemes=ms,
    )


def _make_greek_unit(
    unit_id: str,
    rows: list[tuple[str, str, str]],
    *,
    source_id: str = "morphgnt-sblgnt",
) -> GreekUnit:
    toks: list[GreekToken] = []
    for idx, (surf, lem, sig) in enumerate(rows):
        pos, _, code = sig.partition(":")
        toks.append(
            GreekToken(
                id=f"{source_id}.{unit_id}.{idx}",
                unit_id=unit_id,
                seq=idx,
                surface=surf,
                normalized=surf,
                lemma=lem,
                morph=GreekMorphFeatures.from_morphgnt(pos, code),
            )
        )
    txt = " ".join(r[0] for r in rows)
    return GreekUnit(
        unit_id=unit_id,
        source_id=source_id,
        book=unit_id.split(".")[0],
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        tokens=toks,
    )


def _write_morphgnt_book(
    morphgnt_dir: Path,
    filename: str,
    book_num: str,
    verses: dict[tuple[int, int], list[tuple[str, str, str, str]]],
) -> Path:
    """Write a MorphGNT book file (and empty sibling books) in ``morphgnt_dir``."""
    morphgnt_dir.mkdir(parents=True, exist_ok=True)
    for _code, (other_fname, _book) in MORPHGNT_BOOKS.items():
        other_p = morphgnt_dir / other_fname
        if not other_p.exists():
            other_p.write_text("", encoding="utf-8")
    lines: list[str] = []
    for (ch, vs), toks in sorted(verses.items()):
        bcv = f"{book_num}{ch:02d}{vs:02d}"
        for pos, code, surf, lem in toks:
            lines.append(f"{bcv} {pos} {code} {surf} {surf} {surf} {lem}")
    out = morphgnt_dir / filename
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _write_mini_nt_split(
    path: Path,
    train_passages: list[tuple[str, int, int, int, list[str]]],
) -> Path:
    payload = {
        "id": "mini-nt-split",
        "title": "Synthetic NT split for unit tests",
        "schema_version": "1",
        "greek_source_id": "morphgnt-sblgnt",
        "sahidic_source_id": "copsahhorner",
        "pilot_corpus_id": "mini-nt-v1",
        "owned_by": "tests",
        "consumed_by": ["morphology", "align", "reconstruct"],
        "passages": [
            *[
                {
                    "book": book,
                    "chapter_from": ch,
                    "verse_from": v_from,
                    "chapter_to": ch,
                    "verse_to": v_to,
                    "unit_ids": uids,
                    "role": "train",
                }
                for book, ch, v_from, v_to, uids in train_passages
            ],
            {
                "book": "john",
                "chapter_from": 3,
                "verse_from": 1,
                "chapter_to": 3,
                "verse_to": 1,
                "unit_ids": ["john.3.1"],
                "role": "dev",
            },
            {
                "book": "matthew",
                "chapter_from": 13,
                "verse_from": 31,
                "chapter_to": 13,
                "verse_to": 31,
                "unit_ids": ["matthew.13.31"],
                "role": "holdout",
            },
        ],
        "evaluation_witness_exclusions": [
            {
                "witness_id": wid,
                "source_id": wid,
                "corpus_role": "evaluation-witness",
                "reason": "test fixture",
            }
            for wid in ("poxy-1-dclp", "poxy-654-dclp", "poxy-655-dclp")
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# §B.1 + §B.3 + §B.6: CopticAnalyzer & CopticDependencyParser (CI-safe)
# ---------------------------------------------------------------------------


def test_coptic_analyzer_clean_ot_noise_v6_disambig_and_shard_persistence(
    tmp_path: Path,
) -> None:
    """Verify §B.1 OT noise cleaning, ANEGOPT/ⲥⲉ disambiguation, & meta persistence."""
    verses_gen: list[str] = []
    v = 1
    # 1. Noisy OT ANEGOPT+PPERS+N (ⲛⲛⲉⲩⲛⲟⲃⲉ) without verb (repeated 5x)
    for _ in range(5):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT", 3, "aux"),
                        ("ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", 3, "nsubj"),
                        ("ⲛⲟⲃⲉ", "ⲛⲟⲃⲉ", "N", None, "root"),
                    ],
                ],
            )
        )
        v += 1
    # 2. Noisy OT ANEGOPT+N without following verb (ϩⲓⲧⲟⲟⲧⲟⲩ ⲛⲛⲉϣⲏⲣⲉ) (repeated 5x)
    for _ in range(5):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ϩⲓⲧⲟⲟⲧ", "ϩⲓⲧⲛ", "PREP", 4, "case"),
                        ("ⲟⲩ", "ⲛⲧⲟⲟⲩ", "PPERO", 1, "obj"),
                    ],
                    [
                        ("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT", 4, "aux"),
                        ("ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N", None, "root"),
                    ],
                ],
            )
        )
        v += 1
    # 3. Genuine ANEGOPT+N before bare verb (ⲛⲛⲉⲣⲱⲙⲉ ϫⲓ ⲛⲧϩⲓⲙⲉ) (repeated 5x)
    for _ in range(5):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT", 3, "aux"),
                        ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", 3, "nsubj"),
                    ],
                    [("ϫⲓ", "ϫⲓ", "V", None, "root")],
                    [
                        ("ⲛ", "ⲛ", "PREP", 5, "case"),
                        ("ⲧ", "ⲡ", "ART", 5, "det"),
                        ("ϩⲓⲙⲉ", "ⲥϩⲓⲙⲉ", "N", 3, "obj"),
                    ],
                ],
            )
        )
        v += 1
    # 4. Standard PREP + ART + N, ADV ⲉⲃⲟⲗ, CONJ ⲁⲩⲱ, PPERS + FUT + V
    for _ in range(6):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲙ", "ⲛ", "PREP", 3, "case"),
                        ("ⲡⲉ", "ⲡ", "ART", 3, "det"),
                        ("ⲙⲧⲟ", "ⲙⲧⲟ", "N", None, "root"),
                    ],
                    [("ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV", 3, "advmod")],
                    [
                        ("ⲛ", "ⲛ", "PREP", 7, "case"),
                        ("ⲛⲉ", "ⲡ", "ART", 7, "det"),
                        ("ⲥⲛⲏⲩ", "ⲥⲟⲛ", "N", 3, "nmod"),
                    ],
                    [
                        ("ϯ", "ⲁⲛⲟⲕ", "PPERS", 10, "nsubj"),
                        ("ⲛⲁ", "ⲛⲁ", "FUT", 10, "aux"),
                        ("ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "V", 3, "parataxis"),
                    ],
                ],
            )
        )
        v += 1
    # 5. Heavily skewed ⲥⲉ: 20x PPERS, 4x PPERO, 3x V, 1x NUM (ranks #4!)
    for _ in range(20):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [("ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERS", 2, "nsubj")],
                    [("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None, "root")],
                ],
            )
        )
        v += 1
    for _ in range(4):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲉⲣⲟ", "ⲉ", "PREP", 2, "case"),
                        ("ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERO", None, "root"),
                    ]
                ],
            )
        )
        v += 1
    for _ in range(3):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲁ", "ⲁ", "APST", 3, "aux"),
                        ("ϥ", "ⲛⲧⲟϥ", "PPERS", 3, "nsubj"),
                        ("ⲥⲉ", "ⲥⲉ", "V", None, "root"),
                    ]
                ],
            )
        )
        v += 1
    verses_gen.append(
        _make_tt_verse(
            v,
            [
                [("ⲥⲉ", "ⲥⲉ", "NUM", 3, "nummod")],
                [("ⲛ", "ⲛ", "PREP", 3, "case"), ("ⲣⲟⲙⲡⲉ", "ⲣⲟⲙⲡⲉ", "N", None, "root")],
            ],
        )
    )
    v += 1
    # 6. Numerals ⲙⲁⲁⲃ / ϣⲉ and PREP ⲉ + NUM + CONJ ⲁⲩⲱ
    for _ in range(5):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲉ", "ⲉ", "PREP", 2, "case"),
                        ("ⲙⲁⲁⲃ", "ⲙⲁⲁⲃ", "NUM", None, "root"),
                    ],
                    [("ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ", 5, "cc")],
                    [("ⲉ", "ⲉ", "PREP", 5, "case"), ("ϣⲉ", "ϣⲉ", "NUM", 2, "conj")],
                ],
            )
        )
        v += 1
    # 7. Circumstantial ⲉ + PPERS ⲥⲉ + V and ⲛ ⲣⲟⲙⲡⲉ
    for _ in range(5):
        verses_gen.append(
            _make_tt_verse(
                v,
                [
                    [
                        ("ⲉ", "ⲉⲣⲉ", "CCIRC", 3, "mark"),
                        ("ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERS", 3, "nsubj"),
                        ("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None, "root"),
                    ],
                    [("ⲛ", "ⲛ", "PREP", 5, "case"), ("ⲣⲟⲙⲡⲉ", "ⲣⲟⲙⲡⲉ", "N", 3, "obl")],
                ],
            )
        )
        v += 1

    ot_zip = _write_synthetic_ot_zip(
        tmp_path / "sahidic.ot_TT.zip",
        {(1, "Genesis", 1): verses_gen},
    )

    # Legacy train (clean_ot_noise=False, v6_disambig=False) keeps noisy memorization
    legacy = CopticAnalyzer.train(ot_zip=ot_zip)
    assert legacy._tables.group_lex["ⲛⲛⲉⲩⲛⲟⲃⲉ"][0][0][0][2] == "ANEGOPT"
    assert legacy._tables.group_lex["ⲛⲛⲉϣⲏⲣⲉ"][0][0][0][2] == "ANEGOPT"
    legacy_dir = tmp_path / "legacy_shards"
    legacy.save_shards(legacy_dir)
    legacy_meta = json.loads(
        (legacy_dir / "coptic-meta.json").read_text(encoding="utf-8")
    )
    assert "v6_disambig" not in legacy_meta
    assert CopticAnalyzer.load_shards(legacy_dir)._v6_disambig is False

    # v6 train (clean_ot_noise=True, v6_disambig=True)
    an = CopticAnalyzer.train(ot_zip=ot_zip, clean_ot_noise=True, v6_disambig=True)

    # §B.1 OT noise cleaning
    assert an._tables.group_lex["ⲛⲛⲉⲩⲛⲟⲃⲉ"][0][0] == (
        ("ⲛ", "ⲛ", "PREP"),
        ("ⲛⲉⲩ", "ⲡⲉⲩ", "PPOS"),
        ("ⲛⲟⲃⲉ", "ⲛⲟⲃⲉ", "N"),
    )
    assert an._tables.group_lex["ⲛⲛⲉϣⲏⲣⲉ"][0][0] == (
        ("ⲛ", "ⲛ", "PREP"),
        ("ⲛⲉ", "ⲡ", "ART"),
        ("ϣⲏⲣⲉ", "ϣⲏⲣⲉ", "N"),
    )

    # §B.1 Disambiguation: ⲛⲛⲉⲣⲱⲙⲉ after ADV ⲉⲃⲟⲗ -> PREP+ART+N; else ANEGOPT+N
    pp_res = an.analyze_groups(["ⲙⲡⲉⲙⲧⲟ", "ⲉⲃⲟⲗ", "ⲛⲛⲉⲣⲱⲙⲉ", "ϯⲛⲁϩⲟⲙⲟⲗⲟⲅⲉⲓ"])
    pp_g2 = [(m.norm, m.lemma, m.pos) for m in pp_res if m.group_seq == 2]
    assert pp_g2 == [("ⲛ", "ⲛ", "PREP"), ("ⲛⲉ", "ⲡ", "ART"), ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N")]

    aneg_res = an.analyze_groups(["ⲛⲛⲉⲣⲱⲙⲉ", "ϫⲓ", "ⲛⲧϩⲓⲙⲉ"])
    aneg_g0 = [(m.norm, m.lemma, m.pos) for m in aneg_res if m.group_seq == 0]
    assert aneg_g0 == [("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"), ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N")]

    # §B.1 Disambiguation: ⲥⲉ as NUM in numeral list & before PREP ⲛ+N vs PPERS
    num_list = an.analyze_groups(["ⲉⲙⲁⲁⲃ", "ⲁⲩⲱ", "ⲉⲥⲉ", "ⲁⲩⲱ", "ⲉϣⲉ"])
    num_g2 = [(m.norm, m.lemma, m.pos) for m in num_list if m.group_seq == 2]
    assert num_g2 == [("ⲉ", "ⲉ", "PREP"), ("ⲥⲉ", "ⲥⲉ", "NUM")]

    num_years = an.analyze_groups(["ⲥⲉ", "ⲛⲣⲟⲙⲡⲉ"])
    assert [(m.norm, m.pos) for m in num_years if m.group_seq == 0] == [("ⲥⲉ", "NUM")]

    ppers_verb = an.analyze_groups(["ⲥⲉ", "ⲃⲱⲕ"])
    assert [(m.norm, m.pos) for m in ppers_verb if m.group_seq == 0] == [
        ("ⲥⲉ", "PPERS")
    ]

    # Shard & JSON persistence of v6_disambig
    v6_dir = tmp_path / "v6_shards"
    an.save_shards(v6_dir)
    v6_meta = json.loads((v6_dir / "coptic-meta.json").read_text(encoding="utf-8"))
    assert v6_meta.get("v6_disambig") is True
    reloaded_shards = CopticAnalyzer.load_shards(v6_dir)
    assert reloaded_shards._v6_disambig is True
    reloaded_pp = reloaded_shards.analyze_groups(
        ["ⲙⲡⲉⲙⲧⲟ", "ⲉⲃⲟⲗ", "ⲛⲛⲉⲣⲱⲙⲉ", "ϯⲛⲁϩⲟⲙⲟⲗⲟⲅⲉⲓ"]
    )
    assert [m.pos for m in reloaded_pp if m.group_seq == 2] == ["PREP", "ART", "N"]

    json_p = tmp_path / "v6.json"
    an.save_json(json_p)
    reloaded_json = CopticAnalyzer.load_json(json_p)
    assert reloaded_json._v6_disambig is True


def test_coptic_analyzer_ti_light_verb_compounds_and_ccl_xml_fixes(
    tmp_path: Path,
) -> None:
    """Verify §B.3 ϯ- 3-char compounds and §B.6 CCL XML sub-form / nested POS fixes."""
    ccl_xml = tmp_path / "mini_ccl.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text><body>
    <entry xml:id="C767" type="hom">
      <form type="lemma">
        <usg type="geo">S</usg>
        <orth>ⲉϣⲱ</orth>
        <gramGrp><pos>Subst.</pos><gen>f.</gen></gramGrp>
      </form>
    </entry>
    <entry xml:id="C100">
      <form type="lemma"><usg type="geo">S</usg><orth>ⲙⲉ</orth></form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲙⲉⲣⲉ-</orth>
        <gramGrp><pos>Vb.</pos><subc>Status nominalis</subc></gramGrp>
      </form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲙⲉⲣⲓⲧ⸗</orth>
        <gramGrp><pos>Vb.</pos><subc>Status pronominalis</subc></gramGrp>
      </form>
      <gramGrp><pos>Vb.</pos></gramGrp>
    </entry>
    <entry xml:id="C200">
      <form type="lemma"><usg type="geo">S</usg><orth>ⲟⲩϩⲟ(ⲟ)ⲣⲉ</orth></form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲥⲁⲓⲣ(ⲉ)</orth>
        <gramGrp><number>pl.</number></gramGrp>
      </form>
      <gramGrp><pos>Subst.</pos></gramGrp>
    </entry>
    <entry xml:id="C300">
      <form type="lemma"><usg type="geo">S</usg><orth>ⲥⲃⲱ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
    </entry>
    <entry xml:id="C301">
      <form type="lemma"><usg type="geo">S</usg><orth>ϩⲏⲩ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
    </entry>
  </body></text>
</TEI>
""",
        encoding="utf-8",
    )

    legacy_stems = _extract_ccl_stems(ccl_xml, v6_ccl_fixes=False)
    assert "ⲉϣⲱ" not in legacy_stems
    assert "ⲙⲉⲣⲉ" not in legacy_stems
    assert "ⲟⲩϩⲟⲟⲣⲉ" not in legacy_stems
    assert "ⲥⲁⲓⲣ" not in legacy_stems

    v6_stems = _extract_ccl_stems(ccl_xml, v6_ccl_fixes=True)
    assert any(lem == "ⲉϣⲱ" and pos == "N" for lem, pos, _ in v6_stems["ⲉϣⲱ"])
    assert any(lem == "ⲙⲉ" and pos == "V" for lem, pos, _ in v6_stems["ⲙⲉⲣⲉ"])
    assert any(lem == "ⲙⲉ" and pos == "V" for lem, pos, _ in v6_stems["ⲙⲉⲣⲓⲧ"])
    assert "ⲟⲩϩⲟⲟⲣⲉ" in v6_stems and "ⲟⲩϩⲟⲣⲉ" in v6_stems
    assert "ⲥⲁⲓⲣ" in v6_stems and "ⲥⲁⲓⲣⲉ" in v6_stems

    # Build analyzer with ⲥⲃⲱ & ϩⲏⲩ attested as N (from CCL) but NOT ϯⲥⲃⲱ / ϯϩⲏⲩ
    verses = [
        _make_tt_verse(
            i,
            [
                [
                    ("ⲁ", "ⲁ", "APST", 3, "aux"),
                    ("ϥ", "ⲛⲧⲟϥ", "PPERS", 3, "nsubj"),
                    ("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None, "root"),
                ]
            ],
        )
        for i in range(1, 6)
    ]
    ot_zip = _write_synthetic_ot_zip(tmp_path / "ot.zip", {(1, "Genesis", 1): verses})
    an_v5 = CopticAnalyzer.train(ot_zip=ot_zip, ccl_xml=ccl_xml, v6_disambig=False)
    an_v6 = CopticAnalyzer.train(ot_zip=ot_zip, ccl_xml=ccl_xml, v6_disambig=True)

    cands_v5_g = {
        seq: sc for seq, sc in an_v5._terminal_candidates("ϯⲥⲃⲱ", "<g>", 0, set())
    }
    cands_v6_sbw = {
        seq: sc for seq, sc in an_v6._terminal_candidates("ϯⲥⲃⲱ", "<g>", 0, set())
    }
    cands_v6_heu = {
        seq: sc for seq, sc in an_v6._terminal_candidates("ϯϩⲏⲩ", "<g>", 0, set())
    }
    # Without v6_disambig, ϯⲥⲃⲱ is NOT scored as a V compound at <g> (only OOV NPROP)
    assert (("ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),) not in cands_v5_g
    assert (("ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),) in cands_v6_sbw
    assert (("ϯϩⲏⲩ", "ϯϩⲏⲩ", "V"),) in cands_v6_heu
    # After PPERS, v6 scores ϯⲥⲃⲱ as a compound V (far above OOV fallback)
    v5_best = max(
        sc
        for seq, sc in an_v5._terminal_candidates("ϯⲥⲃⲱ", "PPERS", 2, set())
        if seq == (("ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),)
    )
    v6_best = max(
        sc
        for seq, sc in an_v6._terminal_candidates("ϯⲥⲃⲱ", "PPERS", 2, set())
        if seq == (("ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),)
    )
    assert v6_best > v5_best + 5.0

    # Full bound-group decode of ⲁϥϯⲥⲃⲱ and ⲁϥϯϩⲏⲩ
    m_sbw = an_v6.analyze_groups(["ⲁϥϯⲥⲃⲱ"])
    m_heu = an_v6.analyze_groups(["ⲁϥϯϩⲏⲩ"])
    assert [(m.norm, m.lemma, m.pos) for m in m_sbw] == [
        ("ⲁ", "ⲁ", "APST"),
        ("ϥ", "ⲛⲧⲟϥ", "PPERS"),
        ("ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),
    ]
    assert [(m.norm, m.lemma, m.pos) for m in m_heu] == [
        ("ⲁ", "ⲁ", "APST"),
        ("ϥ", "ⲛⲧⲟϥ", "PPERS"),
        ("ϯϩⲏⲩ", "ϯϩⲏⲩ", "V"),
    ]


def test_coptic_analyzer_and_ud_parser_honor_exclude_unit_ids_and_blind_policy(
    tmp_path: Path,
) -> None:
    """Verify held-out OT units are excluded from both CopticAnalyzer & UD parser."""
    gen_ch1 = [
        _make_tt_verse(
            1,
            [
                [
                    ("ⲁ", "ⲁ", "APST", 3, "aux"),
                    ("ϥ", "ⲛⲧⲟϥ", "PPERS", 3, "nsubj"),
                    ("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None, "root"),
                ],
            ],
        ),
        _make_tt_verse(
            2,
            [
                [
                    ("ⲡ", "ⲡ", "ART", 2, "det"),
                    ("ϩⲉⲗⲇⲟⲩⲧ", "ϩⲉⲗⲇⲟⲩⲧ", "N", None, "root"),
                ],
            ],
        ),
        _make_tt_verse(
            3,
            [
                [
                    ("ⲁ", "ⲁ", "APST", 3, "aux"),
                    ("ϥ", "ⲛⲧⲟϥ", "PPERS", 3, "nsubj"),
                    ("ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V", None, "root"),
                ],
                [
                    ("ⲉ", "ⲉ", "PREP", 6, "case"),
                    ("ⲡ", "ⲡ", "ART", 6, "det"),
                    ("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", 3, "obl"),
                ],
                [
                    ("ⲛ", "ⲛ", "PREP", 9, "case"),
                    ("ⲧ", "ⲡ", "ART", 9, "det"),
                    ("ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", 6, "nmod"),
                ],
                [
                    ("ϩⲛ", "ϩⲛ", "PREP", 12, "case"),
                    ("ⲧ", "ⲡ", "ART", 12, "det"),
                    ("ⲙⲛⲧⲉⲣⲟ", "ⲙⲛⲧⲉⲣⲟ", "N", 3, "obl"),
                ],
                [
                    ("ⲙ", "ⲛ", "PREP", 15, "case"),
                    ("ⲡ", "ⲡ", "ART", 15, "det"),
                    ("ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N", 12, "nmod"),
                ],
            ],
        ),
    ]
    ruth_ch1 = [
        _make_tt_verse(
            1,
            [
                [
                    ("ⲡ", "ⲡ", "ART", 2, "det"),
                    ("ⲣⲟⲩⲑⲥⲧⲉⲙ", "ⲣⲟⲩⲑⲥⲧⲉⲙ", "N", None, "root"),
                ]
            ],
        )
    ]
    ot_zip = _write_synthetic_ot_zip(
        tmp_path / "ot.zip",
        {
            (1, "Genesis", 1): gen_ch1,
            (8, "Ruth", 1): ruth_ch1,
        },
    )
    ot_by_book = load_sahidic_ot_chapters(ot_zip)
    blocked_coptic_5g = frozenset(
        coptic_bound_group_ngrams(ot_by_book["Genesis"][(1, 3)].original_text)
    )
    assert blocked_coptic_5g

    policy = BlindExclusionPolicy(
        split_id="test-blind",
        excluded_ot_books=frozenset({"Ruth"}),
        blocked_coptic_bound_5grams=blocked_coptic_5g,
    )

    an = CopticAnalyzer.train(
        ot_zip=ot_zip,
        exclude_unit_ids={"ot.Genesis.1.2"},
        blind_policy=policy,
    )
    assert "ⲃⲱⲕ" in an._tables.stem_lex
    assert "ϩⲉⲗⲇⲟⲩⲧ" not in an._tables.stem_lex
    assert "ⲣⲟⲩⲑⲥⲧⲉⲙ" not in an._tables.stem_lex
    assert "ⲙⲛⲧⲉⲣⲟ" not in an._tables.stem_lex

    # Verify UD parser directly excludes those units as well
    ud_only_clean = CopticDependencyParser.train(
        ot_by_book,
        exclude_unit_ids={"ot.Genesis.1.2"},
        blind_policy=policy,
    )
    # Only Genesis 1:1 (APST + PPERS + V) survived, so NO "N" root backoff exists
    assert "V" in ud_only_clean._root_backoff
    assert "N" not in ud_only_clean._root_backoff


# ---------------------------------------------------------------------------
# §B.2: CclLexicon (-εύω verbs & short scribal stubs)
# ---------------------------------------------------------------------------


def test_ccl_lexicon_canonicalize_euo_verbs_and_clean_short_stubs(
    tmp_path: Path,
) -> None:
    """Verify §B.2 -εύω -> -έω verb canonicalization and short scribal stub cleanup."""
    ccl_xml = tmp_path / "ccl_loan.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text><body>
    <entry xml:id="L1">
      <form type="lemma"><orth>ⲇⲓⲡⲛⲉⲓ</orth></form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">δειπνεύω</ref>
        <ref type="greek_lemma::grl_pos">verb</ref>
      </etym>
    </entry>
    <entry xml:id="L2">
      <form type="lemma"><orth>ⲙⲉⲧⲣⲉⲩⲉ</orth></form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">μετρεύω</ref>
        <ref type="greek_lemma::grl_pos">verb</ref>
      </etym>
    </entry>
    <entry xml:id="L3">
      <form type="lemma"><orth>ϩⲩⲙⲛⲉⲩⲉ</orth></form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">ὑμνεύω</ref>
        <ref type="greek_lemma::grl_pos">verb</ref>
      </etym>
    </entry>
    <entry xml:id="L4">
      <form type="lemma"><orth>ⲑⲉⲣⲁⲡⲉⲩⲉ</orth></form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">θεραπεύω</ref>
        <ref type="greek_lemma::grl_pos">verb</ref>
      </etym>
    </entry>
    <entry xml:id="L5">
      <form type="lemma"><orth>ⲕⲟⲥⲙⲟⲥ</orth></form>
      <form><orth>ⲕⲙⲥ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">κόσμος</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
    <entry xml:id="L6">
      <form type="lemma"><orth>ⲁⲣⲭⲏ</orth></form>
      <form><orth>ⲁⲣⲭ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">ἀρχή</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
    <entry xml:id="L7">
      <form type="lemma"><orth>ⲗⲁⲟⲥ</orth></form>
      <form><orth>ⲗⲁⲟ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">λαός</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
    <entry xml:id="L8">
      <form type="lemma"><orth>ⲕⲗⲏⲣⲟⲥ</orth></form>
      <form><orth>ⲕⲗⲏ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">κλῆρος</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
    <entry xml:id="L9">
      <form type="lemma"><orth>ⲭⲣⲱ</orth><gramGrp><pos>Vb.</pos></gramGrp></form>
      <etym><ref type="greek_lemma::grl_lemma">χράω</ref></etym>
    </entry>
    <entry xml:id="L10">
      <form type="lemma"><orth>ⲃⲓⲁ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">βία</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
    <entry xml:id="L11">
      <form type="lemma"><orth>ⲍⲱⲏ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <etym>
        <ref type="greek_lemma::grl_lemma">ζωή</ref>
        <ref type="greek_lemma::grl_pos">noun</ref>
      </etym>
    </entry>
  </body></text>
</TEI>
""",
        encoding="utf-8",
    )
    canon_map = {
        _bare_greek_key(w): w
        for w in ("δειπνέω", "μετρέω", "ὑμνέω", "θεραπεύω", "κόσμος", "ἀρχή", "λαός")
    }

    # Default flags stay backward compatible
    legacy = CclLexicon.from_tei_xml(
        ccl_xml, canonical_greek_lemmas=canon_map, clean_abbrevs=True
    )
    assert legacy.resolve(norm="ⲇⲓⲡⲛⲉⲓ", lemma="ⲇⲓⲡⲛⲉⲓ")[0].greek_lemma == "δειπνεύω"
    assert "ⲕⲙⲥ" in legacy._loanwords
    assert "ⲁⲣⲭ" in legacy._loanwords

    # Post-hoc canonicalize_greek_lemmas(..., canonicalize_euo_verbs=True)
    updated = legacy.canonicalize_greek_lemmas(canon_map, canonicalize_euo_verbs=True)
    assert updated == 3
    assert legacy.resolve(norm="ⲇⲓⲡⲛⲉⲓ", lemma="ⲇⲓⲡⲛⲉⲓ")[0].greek_lemma == "δειπνέω"
    assert legacy.resolve(norm="ⲙⲉⲧⲣⲉⲩⲉ", lemma="ⲙⲉⲧⲣⲉⲩⲉ")[0].greek_lemma == "μετρέω"
    assert legacy.resolve(norm="ϩⲩⲙⲛⲉⲩⲉ", lemma="ϩⲩⲙⲛⲉⲩⲉ")[0].greek_lemma == "ὑμνέω"
    assert (
        legacy.resolve(norm="ⲑⲉⲣⲁⲡⲉⲩⲉ", lemma="ⲑⲉⲣⲁⲡⲉⲩⲉ")[0].greek_lemma == "θεραπεύω"
    )

    # Fresh parse with both v6 flags
    v6_lex = CclLexicon.from_tei_xml(
        ccl_xml,
        canonical_greek_lemmas=canon_map,
        clean_abbrevs=True,
        canonicalize_euo_verbs=True,
        clean_short_stubs=True,
    )
    assert v6_lex.resolve(norm="ⲇⲓⲡⲛⲉⲓ", lemma="ⲇⲓⲡⲛⲉⲓ")[0].greek_lemma == "δειπνέω"
    assert v6_lex.resolve(norm="ⲙⲉⲧⲣⲉⲩⲉ", lemma="ⲙⲉⲧⲣⲉⲩⲉ")[0].greek_lemma == "μετρέω"
    assert v6_lex.resolve(norm="ϩⲩⲙⲛⲉⲩⲉ", lemma="ϩⲩⲙⲛⲉⲩⲉ")[0].greek_lemma == "ὑμνέω"
    assert (
        v6_lex.resolve(norm="ⲑⲉⲣⲁⲡⲉⲩⲉ", lemma="ⲑⲉⲣⲁⲡⲉⲩⲉ")[0].greek_lemma == "θεραπεύω"
    )
    for stub in ("ⲕⲙⲥ", "ⲁⲣⲭ", "ⲗⲁⲟ", "ⲕⲗⲏ"):
        assert stub not in v6_lex._loanwords
    for kept in ("ⲭⲣⲱ", "ⲃⲓⲁ", "ⲍⲱⲏ"):
        assert kept in v6_lex._loanwords
    # Nested <form><gramGrp><pos> recovered for ⲭⲣⲱ
    assert v6_lex.resolve(norm="ⲭⲣⲱ", lemma="ⲭⲣⲱ")[0].greek_pos == "V-"


# ---------------------------------------------------------------------------
# §B.4 / §B.6: GlossBridge homographs, <ref type="Greek">, inflected sub-forms
# ---------------------------------------------------------------------------


def test_gloss_bridge_homographs_greek_refs_and_inflected_subforms(
    tmp_path: Path,
) -> None:
    """Verify homograph_keys, preserve_homographs, <ref type='Greek'>, & inflections."""
    ccl_xml = tmp_path / "ccl_native.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text><body>
    <entry xml:id="C6101">
      <form type="lemma"><usg type="geo">S</usg><orth>ϣⲱⲧⲉ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <sense><cit><quote xml:lang="en">cistern, well</quote></cit></sense>
    </entry>
    <entry xml:id="C6102">
      <form type="lemma"><usg type="geo">S</usg><orth>ϣⲱⲧⲉ</orth></form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <sense><cit><quote xml:lang="en">flour, dough</quote></cit></sense>
    </entry>
    <entry xml:id="C6354">
      <form type="lemma"><usg type="geo">S</usg><orth>ϩⲉ</orth></form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <sense><cit><quote xml:lang="en">fall</quote></cit></sense>
      <sense><cit><quote xml:lang="en">discover, find</quote></cit></sense>
    </entry>
    <entry xml:id="C767">
      <form type="lemma">
        <usg type="geo">S</usg>
        <orth>ⲉϣⲱ</orth>
        <gramGrp><pos>Subst.</pos><gen>f.</gen></gramGrp>
      </form>
      <sense>
        <ref type="Greek">ὗς, χοῖρος</ref>
        <cit><quote xml:lang="en">sow</quote></cit>
      </sense>
    </entry>
    <entry xml:id="C1785">
      <form type="lemma"><usg type="geo">S</usg><orth>ⲙⲉ</orth></form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲙⲉⲣⲉ-</orth>
        <gramGrp><subc>Status nominalis</subc></gramGrp>
      </form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲙⲉⲣⲓⲧ⸗</orth>
        <gramGrp><subc>Status pronominalis</subc></gramGrp>
      </form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲙⲉ</orth>
        <gramGrp><subc>Qualitativ</subc></gramGrp>
      </form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲁⲃ</orth>
        <gramGrp><subc>Status nominalis</subc></gramGrp>
      </form>
      <gramGrp><pos>Vb.</pos></gramGrp>
      <sense><cit><quote xml:lang="en">cherish, adore</quote></cit></sense>
    </entry>
    <entry xml:id="C3685">
      <form type="lemma"><usg type="geo">S</usg><orth>ⲥⲓⲣ</orth></form>
      <form type="inflected">
        <usg type="geo">S</usg>
        <orth>ⲥⲁⲓⲣ(ⲉ)</orth>
        <gramGrp><number>pl.</number></gramGrp>
      </form>
      <gramGrp><pos>Subst.</pos></gramGrp>
      <sense><cit><quote xml:lang="en">butter</quote></cit></sense>
    </entry>
  </body></text>
</TEI>
""",
        encoding="utf-8",
    )
    strongs_xml = tmp_path / "strongs.xml"
    strongs_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<strongsdictionary><entries>
  <entry strongs="G5421">
    <greek unicode="φρέαρ"/>
    <strongs_def>a cistern or well</strongs_def>
  </entry>
  <entry strongs="G0224">
    <greek unicode="ἄλευρον"/>
    <strongs_def>wheat flour and dough</strongs_def>
  </entry>
  <entry strongs="G5300">
    <greek unicode="ὗς"/>
    <strongs_def>a hog or swine</strongs_def>
  </entry>
  <entry strongs="G5519">
    <greek unicode="χοῖρος"/>
    <strongs_def>a young pig</strongs_def>
  </entry>
</entries></strongsdictionary>
""",
        encoding="utf-8",
    )

    # Default mode: homograph_keys ALWAYS computed; 2nd homograph still dropped
    res_legacy = build_ccl_strongs_bridge(ccl_xml=ccl_xml, strongs_xml=strongs_xml)
    assert ("ϣⲱⲧⲉ", "N") in res_legacy.homograph_keys
    assert ("ϩⲉ", "V") in res_legacy.homograph_keys
    assert res_legacy.inflected_to_lemma == {}
    legacy_shote = {
        m.greek_lemma for m in res_legacy.native_pairs if m.coptic_lemma == "ϣⲱⲧⲉ"
    }
    assert legacy_shote == {"φρέαρ"}

    # preserve_homographs=True: keeps 2nd homograph, <ref type="Greek">, and inflections
    res_v6 = build_ccl_strongs_bridge(
        ccl_xml=ccl_xml,
        strongs_xml=strongs_xml,
        preserve_homographs=True,
    )
    assert ("ϣⲱⲧⲉ", "N") in res_v6.homograph_keys
    assert ("ϩⲉ", "V") in res_v6.homograph_keys
    v6_shote = {m.greek_lemma for m in res_v6.native_pairs if m.coptic_lemma == "ϣⲱⲧⲉ"}
    assert v6_shote == {"φρέαρ", "ἄλευρον"}
    v6_esho = {m.greek_lemma for m in res_v6.native_pairs if m.coptic_lemma == "ⲉϣⲱ"}
    assert {"ὗς", "χοῖρος"} <= v6_esho
    assert res_v6.inflected_to_lemma[("ⲙⲉⲣⲉ", "V")] == "ⲙⲉ"
    assert res_v6.inflected_to_lemma[("ⲙⲉⲣⲓⲧ", "V")] == "ⲙⲉ"
    assert res_v6.inflected_to_lemma[("ⲥⲁⲓⲣ", "N")] == "ⲥⲓⲣ"
    assert res_v6.inflected_to_lemma[("ⲥⲁⲓⲣⲉ", "N")] == "ⲥⲓⲣ"
    # Guard against <=2-char stubs and shadowing existing lemmas
    assert ("ⲁⲃ", "V") not in res_v6.inflected_to_lemma
    assert ("ⲙⲉ", "V") not in res_v6.inflected_to_lemma


# ---------------------------------------------------------------------------
# extract_coptic_right_context lookahead_past_ppero
# ---------------------------------------------------------------------------


def test_extract_coptic_right_context_lookahead_past_ppero() -> None:
    """Verify opt-in lookahead past PREP+PPERO and direct PPERO to ADV."""
    u_prep_ppero = _make_coptic_unit(
        "john.1.1",
        [
            (0, "ⲕⲱ", "ⲕⲱ", "V"),
            (1, "ⲙⲙⲟ", "ⲛ", "PREP"),
            (1, "ϥ", "ⲛⲧⲟϥ", "PPERO"),
            (2, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
        ],
    )
    u_direct_ppero = _make_coptic_unit(
        "john.1.2",
        [
            (0, "ⲕⲁⲁ", "ⲕⲱ", "V"),
            (0, "ϥ", "ⲛⲧⲟϥ", "PPERO"),
            (1, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
        ],
    )
    assert extract_coptic_right_context(u_prep_ppero.morphemes, 0) == "prep:ⲛ"
    assert (
        extract_coptic_right_context(
            u_prep_ppero.morphemes, 0, lookahead_past_ppero=True
        )
        == "adv:ⲉⲃⲟⲗ"
    )
    assert extract_coptic_right_context(u_direct_ppero.morphemes, 0) == "pro"
    assert (
        extract_coptic_right_context(
            u_direct_ppero.morphemes, 0, lookahead_past_ppero=True
        )
        == "adv:ⲉⲃⲟⲗ"
    )


# ---------------------------------------------------------------------------
# Negative BlindExclusionPolicy enforcement across ALL 6 auxiliary builders
# ---------------------------------------------------------------------------


def test_blind_policy_enforced_across_all_auxiliary_builders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove all auxiliary trainers drop held-out IDs, Swete refs, & 5-grams."""
    downloads = tmp_path / "downloads"
    mg_dir = downloads / "morphgnt-sblgnt"
    swete_dir = downloads / "lxx-swete" / "data"
    swete_dir.mkdir(parents=True, exist_ok=True)
    ot_dir = downloads / "sahidic-ot"
    ot_dir.mkdir(parents=True, exist_ok=True)

    # Blocked Greek 5-gram shared by john.1.3 and Swete Gen 1:3
    blocked_phrase = "πρώτη δευτέρα τρίτη τετάρτη πέμπτη"
    blocked_5g = frozenset(greek_bare_ngrams(blocked_phrase))
    assert blocked_5g

    # MorphGNT verses:
    # - john.1.1: clean train verse
    # - john.1.2: excluded via policy.excluded_unit_ids
    # - john.1.3: excluded via policy.blocked_greek_5grams
    # - john.8.51: in SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS
    _write_morphgnt_book(
        mg_dir,
        "64-Jn-morphgnt.txt",
        "64",
        {
            (1, 1): [
                ("RA", "----NSM-", "ὁ", "ὁ"),
                ("N-", "----NSM-", "λόγος", "λόγος"),
                ("V-", "3PAI-S--", "λέγει", "λέγω"),
                ("N-", "----ASM-", "ἄρτον", "ἄρτος"),
            ],
            (1, 2): [
                ("N-", "----NSM-", "ἀποκρυφός", "ἀποκρυφός"),
                ("V-", "3PAI-S--", "κρύπτει", "κρύπτω"),
                ("N-", "----GSM-", "θησαυροῦ", "θησαυρός"),
            ],
            (1, 3): [
                ("A-", "----NSF-", "πρώτη", "πρῶτος"),
                ("A-", "----NSF-", "δευτέρα", "δεύτερος"),
                ("A-", "----NSF-", "τρίτη", "τρίτος"),
                ("A-", "----NSF-", "τετάρτη", "τέταρτος"),
                ("A-", "----NSF-", "πέμπτη", "πέμπτος"),
                ("N-", "----NSM-", "διαρροή", "διαρροή"),
            ],
            (8, 51): [
                ("V-", "3AAS-S--", "γεύσηται", "γεύομαι"),
                ("N-", "----GSM-", "θανάτου", "θάνατος"),
                ("N-", "----NSM-", "συνοπτικός", "συνοπτικός"),
            ],
        },
    )
    split_path = _write_mini_nt_split(
        tmp_path / "split.json",
        [
            ("john", 1, 1, 3, ["john.1.1", "john.1.2", "john.1.3"]),
            ("john", 8, 51, 51, ["john.8.51"]),
        ],
    )

    # Swete LXX files:
    # - 01.Genesis.txt:
    #     1.1 clean (includes repeated Swete-only noun σπήλαια / δράγματος >= 3x)
    #     1.2 excluded via excluded_swete_chapter_ranges
    #     1.3 excluded via blocked_greek_5grams
    # - 10.Ruth.txt: excluded via excluded_swete_files
    (swete_dir / "01.Genesis.txt").write_text(
        "\n".join(
            [
                "Gen.1.1 ὁ",
                "Gen.1.1 λόγος",
                "Gen.1.1 δράγματος",
                "Gen.1.1 δράγματος",
                "Gen.1.1 δράγματος",
                "Gen.1.1 λέγει",
                "Gen.1.2 μυστήριον",
                "Gen.1.2 μυστήριον",
                "Gen.1.2 μυστήριον",
                "Gen.1.3 πρώτη",
                "Gen.1.3 δευτέρα",
                "Gen.1.3 τρίτη",
                "Gen.1.3 τετάρτη",
                "Gen.1.3 πέμπτη",
                "Gen.1.3 λήμμα",
                "Gen.1.3 λήμμα",
                "Gen.1.3 λήμμα",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (swete_dir / "10.Ruth.txt").write_text(
        "\n".join(
            [
                "Ruth.1.1 ῥουθικός",
                "Ruth.1.1 ῥουθικός",
                "Ruth.1.1 ῥουθικός",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Sahidic OT zip matching Genesis 1:1-3 & Ruth 1:1
    _write_synthetic_ot_zip(
        ot_dir / "sahidic.ot_TT.zip",
        {
            (1, "Genesis", 1): [
                _make_tt_verse(
                    1,
                    [
                        [
                            ("ⲡ", "ⲡ", "ART", 2, "det"),
                            ("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", 3, "nsubj"),
                        ],
                        [("ϫⲱ", "ϫⲱ", "V", None, "root")],
                    ],
                ),
                _make_tt_verse(
                    2,
                    [
                        [
                            ("ⲡ", "ⲡ", "ART", 2, "det"),
                            ("ⲙⲩⲥⲧⲏⲣⲓⲟⲛ", "ⲙⲩⲥⲧⲏⲣⲓⲟⲛ", "N", None, "root"),
                        ]
                    ],
                ),
                _make_tt_verse(
                    3,
                    [
                        [
                            ("ⲡ", "ⲡ", "ART", 2, "det"),
                            ("ⲗⲏⲙⲙⲁ", "ⲗⲏⲙⲙⲁ", "N", None, "root"),
                        ]
                    ],
                ),
            ],
            (8, "Ruth", 1): [
                _make_tt_verse(
                    1,
                    [
                        [
                            ("ⲡ", "ⲡ", "ART", 2, "det"),
                            ("ⲣⲟⲩⲑ", "ⲣⲟⲩⲑ", "N", None, "root"),
                        ]
                    ],
                ),
            ],
        },
    )

    policy = BlindExclusionPolicy(
        split_id="unit-blind-v6",
        excluded_ot_books=frozenset({"Ruth"}),
        excluded_unit_ids=frozenset({"john.1.2", "ot.Genesis.1.2"}),
        excluded_swete_files=frozenset({"10.Ruth.txt"}),
        excluded_swete_chapter_ranges=(("01.Genesis.txt", 1, 2, 2),),
        blocked_greek_5grams=blocked_5g,
    )

    # 1. GreekInflector.build
    inf = GreekInflector.build(
        morphgnt_dir=mg_dir,
        swete_dir=downloads / "lxx-swete",
        blind_policy=policy,
        include_swete_nouns=True,
    )
    assert "λόγος" in inf._surface_analyses
    assert "δράγματος" in inf._surface_analyses  # clean Swete noun kept!
    assert "ἀποκρυφός" not in inf._surface_analyses  # excluded john.1.2
    assert "διαρροή" not in inf._surface_analyses  # excluded 5-gram john.1.3
    assert "μυστήριον" not in inf._surface_analyses  # excluded Swete ref Gen 1:2
    assert "λήμμα" not in inf._surface_analyses  # excluded Swete 5-gram Gen 1:3
    assert "ῥουθικός" not in inf._surface_analyses  # excluded Swete file Ruth

    # 2. KoineMorphTagger.train_from_morphgnt
    tagger = KoineMorphTagger.train_from_morphgnt(
        morphgnt_dir=mg_dir,
        split_path=split_path,
        exclude_synoptic_thomas=True,
        blind_policy=policy,
        epochs=2,
        jackknife_folds=1,
    )
    assert tagger.metadata["train_unit_count"] == 1  # only john.1.1 survived!
    assert "λόγος" in tagger._inflector._surface_analyses
    assert "ἀποκρυφός" not in tagger._inflector._surface_analyses
    assert "διαρροή" not in tagger._inflector._surface_analyses
    assert "συνοπτικός" not in tagger._inflector._surface_analyses

    # 3. LexicalTranslationModel.build_from_bitext
    clean_c = _make_coptic_unit(
        "john.1.1",
        [(0, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"), (1, "ϫⲱ", "ϫⲱ", "V")],
    )
    clean_g = _make_greek_unit(
        "john.1.1",
        [("λόγος", "λόγος", "N-:----NSM-"), ("λέγει", "λέγω", "V-:3PAI-S--")],
    )
    excl_nt_c = _make_coptic_unit(
        "john.1.2",
        [(0, "ϩⲱⲡ", "ϩⲱⲡ", "V"), (1, "ⲁϩⲟ", "ⲁϩⲟ", "N")],
    )
    excl_nt_g = _make_greek_unit(
        "john.1.2",
        [("κρύπτει", "κρύπτω", "V-:3PAI-S--"), ("θησαυρόν", "θησαυρός", "N-:----ASM-")],
    )
    excl_ot_c = _make_coptic_unit(
        "ot.Ruth.1.1",
        [(0, "ⲣⲟⲩⲑ", "ⲣⲟⲩⲑ", "N")],
        source_id="scriptorium-sahidic-ot",
    )
    excl_ot_g = _make_greek_unit(
        "ot.Ruth.1.1",
        [("ῥουθικός", "ῥουθικός", "N-:----NSM-")],
        source_id="swete-lxx",
    )
    overlap_c = _make_coptic_unit(
        "john.1.9",
        [(0, "ⲇⲓⲁⲣⲣⲟⲏ", "ⲇⲓⲁⲣⲣⲟⲏ", "N")],
    )
    overlap_g = _make_greek_unit(
        "john.1.9",
        [
            ("πρώτη", "πρῶτος", "A-:----NSF-"),
            ("δευτέρα", "δεύτερος", "A-:----NSF-"),
            ("τρίτη", "τρίτος", "A-:----NSF-"),
            ("τετάρτη", "τέταρτος", "A-:----NSF-"),
            ("πέμπτη", "πέμπτος", "A-:----NSF-"),
            ("διαρροή", "διαρροή", "N-:----NSF-"),
        ],
    )
    seen_eflomal_uids: list[str] = []

    def _fake_align_eflomal(
        sentences: list[BitextSentence],
        *,
        config: object | None = None,
        repo_root: Path | None = None,
    ) -> AlignmentLinks:
        _ = (config, repo_root)
        sym: list[DirectionalAlignment] = []
        for s in sentences:
            seen_eflomal_uids.append(s.unit_id)
            n_pairs = min(len(s.source_tokens), len(s.target_tokens))
            sym.append(
                DirectionalAlignment(
                    unit_id=s.unit_id,
                    pairs=tuple((i, i) for i in range(n_pairs)),
                )
            )
        return AlignmentLinks(
            aligner=AlignerName.EFLOMAL,
            sentences=sentences,
            forward=sym,
            reverse=sym,
            symmetrized=sym,
        )

    monkeypatch.setattr(lemma_aligner_mod, "align_eflomal", _fake_align_eflomal)
    align_model = LexicalTranslationModel.build_from_bitext(
        nt_pairs=[
            (clean_c, clean_g),
            (excl_nt_c, excl_nt_g),
            (overlap_c, overlap_g),
        ],
        ot_pairs=[(excl_ot_c, excl_ot_g)],
        inflector=inf,
        blind_policy=policy,
    )
    assert all(uid.startswith("john.1.1#") for uid in seen_eflomal_uids)
    assert "ϣⲁϫⲉ" in align_model._by_lemma
    assert "ϩⲱⲡ" not in align_model._by_lemma
    assert "ⲣⲟⲩⲑ" not in align_model._by_lemma
    assert "ⲇⲓⲁⲣⲣⲟⲏ" not in align_model._by_lemma

    # 4. IdiomAndValencyTable.build_from_bitext
    clean_idiom_c = _make_coptic_unit(
        "john.1.1",
        [(0, "ⲃⲱⲕ", "ⲃⲱⲕ", "V"), (1, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV")],
    )
    clean_idiom_g = _make_greek_unit(
        "john.1.1",
        [("ἐξέρχεται", "ἐξέρχομαι", "V-:3PMI-S--"), ("πόλιν", "πόλις", "N-:----ASF-")],
    )
    excl_idiom_c = _make_coptic_unit(
        "john.1.2",
        [(0, "ⲕⲱ", "ⲕⲱ", "V"), (1, "ⲉϩⲣⲁⲓ", "ⲉϩⲣⲁⲓ", "ADV")],
    )
    excl_idiom_g = _make_greek_unit(
        "john.1.2",
        [("τίθησιν", "τίθημι", "V-:3PAI-S--"), ("οἴκῳ", "οἶκος", "N-:----DSM-")],
    )
    excl_ot_idiom_c = _make_coptic_unit(
        "ot.Ruth.1.1",
        [(0, "ϥⲓ", "ϥⲓ", "V"), (1, "ⲉϩⲟⲩⲛ", "ⲉϩⲟⲩⲛ", "ADV")],
        source_id="scriptorium-sahidic-ot",
    )
    excl_ot_idiom_g = _make_greek_unit(
        "ot.Ruth.1.1",
        [("εἰσφέρει", "εἰσφέρω", "V-:3PAI-S--")],
        source_id="swete-lxx",
    )
    idioms = IdiomAndValencyTable.build_from_bitext(
        nt_pairs=[(clean_idiom_c, clean_idiom_g)] * 5
        + [(excl_idiom_c, excl_idiom_g)] * 5
        + [(overlap_c, overlap_g)] * 5,
        ot_pairs=[(excl_ot_idiom_c, excl_ot_idiom_g)] * 10,
        blind_policy=policy,
        min_count=2.0,
    )
    idiom_pats = {r.pattern_lemmas for r in idioms._idioms}
    assert ("ⲃⲱⲕ", "ⲉⲃⲟⲗ") in idiom_pats
    assert ("ⲕⲱ", "ⲉϩⲣⲁⲓ") not in idiom_pats
    assert ("ϥⲓ", "ⲉϩⲟⲩⲛ") not in idiom_pats
    assert "τίθημι" not in idioms.verb_cases

    # 5. KoineNgramLM.train
    lm = KoineNgramLM.train(
        downloads_dir=downloads,
        split_path=split_path,
        inflector=inf,
        blind_policy=policy,
    )
    assert any(k.startswith("λόγος|") for k in lm._uni)
    assert not any("ἀποκρυφός" in k for k in lm._uni)
    assert not any("διαρροή" in k for k in lm._uni)
    assert not any("μυστήριον" in k for k in lm._uni)
    assert not any("λήμμα" in k for k in lm._uni)
    assert not any("ῥουθικός" in k for k in lm._uni)

    # 6. KoineAccentRestorer.build
    restorer = KoineAccentRestorer.build(
        morphgnt_dir=mg_dir,
        exclude_unit_ids=(),
        blind_policy=policy,
        swete_dir=downloads / "lxx-swete",
        include_patristics=False,
    )
    assert "λογος" in restorer._uni
    assert "δραγματος" in restorer._uni  # clean Swete Gen 1:1
    assert "αποκρυφος" not in restorer._uni  # excluded john.1.2
    assert "διαρροη" not in restorer._uni  # excluded 5-gram john.1.3
    assert "μυστηριον" not in restorer._uni  # excluded Swete ref Gen 1:2
    assert "λημμα" not in restorer._uni  # excluded Swete 5-gram Gen 1:3
    assert "ρουθικος" not in restorer._uni  # excluded Swete file Ruth


# ---------------------------------------------------------------------------
# Local-download-guarded end-to-end verification tests
# ---------------------------------------------------------------------------


def test_real_ccl_euo_verbs_and_short_stubs() -> None:
    """Verify the real 3 -εύω verbs and short-stub cleanup on CCL v1.2 TEI XML."""
    if not (CCL_XML.is_file() and MORPHGNT_DIR.is_dir() and SPLIT_PATH.is_file()):
        pytest.skip("Local CCL/MorphGNT downloads not present")

    split = load_nt_split(SPLIT_PATH)
    train_ids = clean_nt_train_ids(split)
    mg = load_morphgnt_nt(MORPHGNT_DIR)
    canon_lemmas: dict[str, str] = {}
    for uid, gu in sorted(mg.items()):
        if uid not in train_ids:
            continue
        for tok in gu.tokens:
            if tok.lemma:
                bk = _bare_greek_key(tok.lemma)
                if bk and bk not in canon_lemmas:
                    canon_lemmas[bk] = tok.lemma

    lex = CclLexicon.from_tei_xml(
        CCL_XML,
        canonical_greek_lemmas=canon_lemmas,
        clean_abbrevs=True,
        canonicalize_euo_verbs=True,
        clean_short_stubs=True,
    )
    all_greek = {e.greek_lemma for es in lex._loanwords.values() for e in es}
    for old_euo, new_eo in (
        ("δειπνεύω", "δειπνέω"),
        ("μετρεύω", "μετρέω"),
        ("ὑμνεύω", "ὑμνέω"),
    ):
        assert old_euo not in all_greek
        assert new_eo in all_greek

    for stub in ("ⲕⲙⲥ", "ⲁⲣⲭ", "ⲗⲁⲟ", "ⲕⲗⲏ"):
        assert stub not in lex._loanwords
    for kept in ("ⲭⲣⲱ", "ⲃⲓⲁ", "ⲍⲱⲏ"):
        assert kept in lex._loanwords


def test_real_gloss_bridge_homographs_and_c767() -> None:
    """Verify real CCL homograph_keys and C767 ⲉϣⲱ Greek ref harvesting."""
    if not (CCL_XML.is_file() and STRONGS_XML.is_file()):
        pytest.skip("Local CCL/Strong's XML downloads not present")

    res = build_ccl_strongs_bridge(
        ccl_xml=CCL_XML,
        strongs_xml=STRONGS_XML,
        preserve_homographs=True,
    )
    for expected in (
        ("ϣⲱⲧⲉ", "N"),
        ("ⲡⲱϩ", "V"),
        ("ϩⲉ", "V"),
        ("ϣⲁ", "N"),
        ("ⲉϣⲱ", "N"),
        ("ⲥⲓⲣ", "N"),
    ):
        assert expected in res.homograph_keys, f"missing homograph {expected}"

    esho_gr = {m.greek_lemma for m in res.native_pairs if m.coptic_lemma == "ⲉϣⲱ"}
    assert {"ὗς", "χοῖρος"} <= esho_gr


def test_real_coptic_analyzer_v6_fixes_horner_matt1032_and_mark48(
    tmp_path: Path,
) -> None:
    """Verify real v6 CopticAnalyzer fixes Horner matthew.10.32 and mark.4.8."""
    if not (
        OT_ZIP.is_file()
        and CCL_XML.is_file()
        and SWORD_DIR.is_dir()
        and MORPHGNT_DIR.is_dir()
    ):
        pytest.skip("Local OT/CCL/SWORD/MorphGNT downloads not present")

    an = CopticAnalyzer.train(
        ot_zip=OT_ZIP,
        ccl_xml=CCL_XML,
        exclude_books={"Ruth", "Jonah"},
        clean_ot_noise=True,
        v6_disambig=True,
    )

    horner_by_id = {
        g.unit_id: c
        for c, g in pair_horner_morphgnt(
            sword_root=SWORD_DIR, morphgnt_dir=MORPHGNT_DIR
        )
        if g.unit_id in {"matthew.10.32", "mark.4.8"}
    }
    assert "matthew.10.32" in horner_by_id
    assert "mark.4.8" in horner_by_id

    # 1. matthew.10.32: ⲙⲡⲉⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉⲣⲱⲙⲉ -> PREP ⲛ + ART ⲛⲉ + N ⲣⲱⲙⲉ
    m1032 = an.analyze_unit(horner_by_id["matthew.10.32"])
    groups_1032 = horner_by_id["matthew.10.32"].original_text.split()
    rwme_gidx = groups_1032.index("ⲛⲛⲉⲣⲱⲙⲉ")
    rwme_morphs = [
        (m.norm, m.lemma, m.pos) for m in m1032.morphemes if m.group_seq == rwme_gidx
    ]
    assert rwme_morphs == [
        ("ⲛ", "ⲛ", "PREP"),
        ("ⲛⲉ", "ⲡ", "ART"),
        ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    ]

    # 2. mark.4.8: ⲉⲙⲁⲁⲃ ⲁⲩⲱ ⲉⲥⲉ ⲁⲩⲱ ⲉϣⲉ -> ⲉⲥⲉ is PREP ⲉ + NUM ⲥⲉ
    mk48 = an.analyze_unit(horner_by_id["mark.4.8"])
    groups_48 = horner_by_id["mark.4.8"].original_text.split()
    ese_gidx = groups_48.index("ⲉⲥⲉ")
    ese_morphs = [
        (m.norm, m.lemma, m.pos) for m in mk48.morphemes if m.group_seq == ese_gidx
    ]
    assert ese_morphs == [("ⲉ", "ⲉ", "PREP"), ("ⲥⲉ", "ⲥⲉ", "NUM")]

    # 3. Genuine ANEGOPT still works: ⲛⲛⲉⲣⲱⲙⲉ ϫⲓ ⲛⲧϩⲓⲙⲉ -> ANEGOPT + N
    gen_aneg = an.analyze_groups(["ⲛⲛⲉⲣⲱⲙⲉ", "ϫⲓ", "ⲛⲧϩⲓⲙⲉ"])
    assert [(m.norm, m.lemma, m.pos) for m in gen_aneg if m.group_seq == 0] == [
        ("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    ]

    # 4. Shard roundtrip preserves v6_disambig=True
    an.save_shards(tmp_path)
    reloaded = CopticAnalyzer.load_shards(tmp_path)
    assert reloaded._v6_disambig is True
    assert [
        (m.norm, m.pos)
        for m in reloaded.analyze_unit(horner_by_id["mark.4.8"]).morphemes
        if m.group_seq == ese_gidx
    ] == [("ⲉ", "PREP"), ("ⲥⲉ", "NUM")]
