# SPDX-License-Identifier: Apache-2.0
"""Tests for model-v6 neural corpus upgrades, clause splits, and sealed BT filter."""

from __future__ import annotations

import itertools
import random
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest

from zetodos_thomas.align.lemma_aligner import (
    LexicalCandidate,
    LexicalTranslationModel,
)
from zetodos_thomas.ingest.apophthegmata import ApophthegmataUnit
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    greek_bare_ngrams,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.lexicon.gloss_bridge import NativeGlossMatch
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import (
    BidirectionalSemanticVerifier,
    SemanticVerificationReport,
)
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.bt_filter import (
    BTFilterStats,
    BTSemanticFilterConfig,
    evaluate_semantic_bt_report,
    make_semantic_bt_filter,
)
from zetodos_thomas.neural.compat_fingerprint import (
    CompatReuseError,
    V6CompatSettings,
    assert_fingerprint_match,
    v6_compat_fingerprint,
)
from zetodos_thomas.neural.corpus import (
    SPECIAL_USER_SYMBOLS_V3,
    SPECIAL_USER_SYMBOLS_V6,
    ParallelExample,
    _is_clean_greek_sentence,
    build_native_gloss_hints,
    build_parallel_corpus_bundle,
    compute_closed_class_greek_bare,
    compute_cross_pos_homographs,
    compute_script_collision_lemmas,
    resolve_morpheme_loan_hint,
    select_patristic_training_sentences,
    serialize_coptic_morphemes,
    split_coptic_unit_for_neural,
    strip_swete_superscripts,
)
from zetodos_thomas.neural.trainer import (
    make_faithful_forward_pairs_epoch,
    reannotate_and_verify_bt_coptic,
)
from zetodos_thomas.neural.transformer import Seq2SeqConfig
from zetodos_thomas.reconstruct.chunker import _split_clauses, chunk_unit
from zetodos_thomas.schemas.holdout import NtCorpusSplit, PassageRef, PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)
from zetodos_thomas.schemas.source import UnitKind

# ---------------------------------------------------------------------------
# Helpers for compact synthetic linguistic fixtures
# ---------------------------------------------------------------------------


def _m(
    seq: int,
    norm: str,
    lemma: str,
    pos: str,
    *,
    group_seq: int | None = None,
    head_seq: int | None = None,
    dep_rel: str | None = None,
    lang: str | None = None,
) -> CopticMorpheme:
    return CopticMorpheme(
        seq=seq,
        group_seq=seq if group_seq is None else group_seq,
        orig=norm,
        norm=norm,
        lemma=lemma,
        pos=pos,
        head_seq=head_seq,
        dep_rel=dep_rel,
        lang=lang,
    )


def _unit_from_tuples(
    uid: str,
    rows: list[tuple[int, int, str, str, str, int | None, str | None]],
) -> CopticUnit:
    old_to_new = {old_seq: idx for idx, (old_seq, *_rest) in enumerate(rows)}
    morphemes = [
        _m(
            idx,
            norm,
            lemma,
            pos,
            group_seq=gseq,
            head_seq=old_to_new.get(hseq) if hseq is not None else None,
            dep_rel=dep,
        )
        for idx, (_old_seq, gseq, norm, lemma, pos, hseq, dep) in enumerate(rows)
    ]
    return CopticUnit(
        unit_id=uid,
        source_id="test",
        kind=UnitKind.LOGION,
        book="test",
        chapter=1,
        verse=1,
        original_text=" ".join(m.orig for m in morphemes),
        normalized_text=" ".join(m.norm for m in morphemes),
        morphemes=morphemes,
    )


def _greek_unit(
    uid: str,
    words: list[tuple[str, str, str]],
    *,
    chapter: int = 1,
    verse: int = 1,
    source_id: str = "morphgnt",
) -> GreekUnit:
    tokens = [
        GreekToken(
            id=f"{uid}.{i}",
            unit_id=uid,
            seq=i,
            surface=surf,
            normalized=surf,
            lemma=lem,
            morph=GreekMorphFeatures(pos=pos),
        )
        for i, (surf, lem, pos) in enumerate(words)
    ]
    txt = " ".join(w[0] for w in words)
    return GreekUnit(
        unit_id=uid,
        source_id=source_id,
        book=uid.split(".")[0],
        chapter=chapter,
        verse=verse,
        original_text=txt,
        normalized_text=txt,
        tokens=tokens,
    )


def _empty_ccl(*loans: tuple[str, str, str]) -> CclLexicon:
    loanwords: dict[str, list[LoanwordEntry]] = {}
    for c_key, g_lem, g_pos in loans:
        loanwords[c_key] = [
            LoanwordEntry(
                coptic_lemma=c_key,
                greek_lemma=g_lem,
                greek_pos=g_pos,
            )
        ]
    return CclLexicon(loanwords=loanwords, itacism_index={}, greek_genders={})


def _mini_lexical_model(
    by_pos: dict[tuple[str, str], list[LexicalCandidate]],
    by_ctx: dict[tuple[str, str, str], list[LexicalCandidate]] | None = None,
) -> LexicalTranslationModel:
    by_lemma: dict[str, list[LexicalCandidate]] = {}
    for (c_lem, _pos), cands in by_pos.items():
        by_lemma.setdefault(c_lem, []).extend(cands)
    return LexicalTranslationModel(
        by_lemma_pos=dict(by_pos),
        by_lemma=by_lemma,
        by_lemma_ctx=dict(by_ctx) if by_ctx else {},
    )


def _cand(
    g_lem: str,
    g_pos: str,
    p_gc: float,
    cnt_nt: float = 5.0,
    cnt_ot: float = 0.0,
    score: float | None = None,
    provenance: str = "N",
) -> LexicalCandidate:
    return LexicalCandidate(
        greek_lemma=g_lem,
        greek_pos=g_pos,
        score=p_gc if score is None else score,
        prob_g_given_c=p_gc,
        prob_c_given_g=p_gc,
        count_nt=cnt_nt,
        count_ot=cnt_ot,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# 1. §B.6 Unpunctuated clause splitting (chunker.py & split_coptic_unit_for_neural)
# ---------------------------------------------------------------------------


def test_chunker_v6_splits_thomas_77_exact_sequence() -> None:
    """§B.6 splits bipartite `ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ`, `ϥⲓ`, and `CFOC ⲛⲧ` in thomas.77."""
    rows: list[tuple[int, int, str, str, str, int | None, str | None]] = [
        (0, 0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD", None, "root"),
        (1, 0, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", 0, "nsubj"),
        (2, 1, "ϫⲉ", "ϫⲉ", "CONJ", 3, "mark"),
        (3, 1, "ⲁⲛⲟⲕ", "ⲁⲛⲟⲕ", "PPERI", 0, "ccomp"),
        (4, 2, "ⲡⲉ", "ⲡⲉ", "COP", 3, "cop"),
        (5, 3, "ⲡ", "ⲡ", "ART", 6, "det"),
        (6, 3, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N", 3, "nsubj"),
        (13, 7, "ⲁⲛⲟⲕ", "ⲁⲛⲟⲕ", "PPERI", None, "root"),
        (14, 8, "ⲡⲉ", "ⲡⲉ", "COP", 13, "cop"),
        (15, 9, "ⲡ", "ⲡ", "ART", 16, "det"),
        (16, 9, "ⲧⲏⲣϥ", "ⲧⲏⲣϥ", "N", 13, "nsubj"),
        (17, 10, "ⲛⲧ", "ⲉⲣⲉ", "CFOC", 21, "mark"),
        (18, 10, "ⲁ", "ⲁ", "APST", 21, "aux"),
        (19, 10, "ⲡ", "ⲡ", "ART", 20, "det"),
        (20, 10, "ⲧⲏⲣϥ", "ⲧⲏⲣϥ", "N", 21, "nsubj"),
        (21, 11, "ⲉⲓ", "ⲉⲓ", "V", 16, "acl:relcl"),
        (22, 12, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV", 21, "advmod"),
        (33, 18, "ⲡⲱϩ", "ⲡⲱϩ", "V", None, "root"),
        (34, 19, "ⲛ", "ⲛ", "PREP", 36, "case"),
        (35, 19, "ⲟⲩ", "ⲟⲩ", "ART", 36, "det"),
        (36, 19, "ϣⲉ", "ϣⲉ", "N", 33, "obj"),
        (37, 20, "ⲁⲛⲟⲕ", "ⲁⲛⲟⲕ", "PPERI", 33, "dislocated"),
        (38, 21, "ϯ", "ϯ", "PPERS", 39, "nsubj"),
        (39, 21, "ⲙⲙⲁⲩ", "ⲙⲙⲁⲩ", "ADV", 33, "advcl"),
        (40, 22, "ϥⲓ", "ϥⲓ", "V", None, "root"),
        (41, 23, "ⲙ", "ⲛ", "PREP", 43, "case"),
        (42, 23, "ⲡ", "ⲡ", "ART", 43, "det"),
        (43, 23, "ⲱⲛⲉ", "ⲱⲛⲉ", "N", 40, "obj"),
        (44, 24, "ⲉϩⲣⲁⲓ", "ⲉϩⲣⲁⲓ", "ADV", 40, "advmod"),
    ]
    unit = _unit_from_tuples("test.t77", rows)

    legacy = [" ".join(m.norm for m in c.morphemes) for c in chunk_unit(unit)]
    v6 = [
        " ".join(m.norm for m in c.morphemes)
        for c in chunk_unit(unit, enhanced_unpunctuated_splits=True)
    ]

    # Legacy glues `ⲁⲛⲟⲕ` onto `ⲡⲱϩ` AND glues `ϥⲓ` onto `ϯ ⲙⲙⲁⲩ`
    assert any("ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ ⲁⲛⲟⲕ" in cl for cl in legacy)
    assert any("ϯ ⲙⲙⲁⲩ ϥⲓ" in cl for cl in legacy)
    # v6 isolates CFOC clause, `ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ`, `ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ`, AND `ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ`
    assert "ⲛⲧ ⲁ ⲡ ⲧⲏⲣϥ ⲉⲓ ⲉⲃⲟⲗ" in v6
    assert "ⲡⲱϩ ⲛ ⲟⲩ ϣⲉ" in v6
    assert "ⲁⲛⲟⲕ ϯ ⲙⲙⲁⲩ" in v6
    assert "ϥⲓ ⲙ ⲡ ⲱⲛⲉ ⲉϩⲣⲁⲓ" in v6


def test_chunker_v6_splits_thomas_93_exact_sequence() -> None:
    """§B.6 splits `ϫⲉⲕⲁⲁⲥ` and prohibitive `ⲙⲡⲣ` in thomas.93."""
    rows: list[tuple[int, int, str, str, str, int | None, str | None]] = [
        (0, 0, "ϫⲉ", "ϫⲉ", "CONJ", 2, "mark"),
        (1, 0, "ⲙⲡⲣ", "ⲙⲡⲣ", "NEG", 2, "advmod"),
        (2, 0, "ϯ", "ϯ", "V", None, "root"),
        (3, 0, "ⲡⲉⲧⲟⲩⲁⲁⲃ", "ⲡⲉⲧⲟⲩⲁⲁⲃ", "N", 2, "obj"),
        (4, 1, "ⲛ", "ⲛ", "PREP", 6, "case"),
        (5, 1, "ⲛ", "ⲡ", "ART", 6, "det"),
        (6, 1, "ⲟⲩϩⲟⲟⲣ", "ⲟⲩϩⲟⲣ", "N", 3, "nmod"),
        (7, 2, "ϫⲉⲕⲁⲥ", "ϫⲉⲕⲁⲁⲥ", "CONJ", 10, "mark"),
        (8, 3, "ⲛ", "ⲛ", "ANEGOPT", 10, "aux"),
        (9, 3, "ⲟⲩ", "ⲟⲩ", "PPERS", 10, "nsubj"),
        (10, 3, "ⲛⲟϫ", "ⲛⲟⲩϫⲉ", "V", 2, "advcl"),
        (11, 3, "ⲟⲩ", "ⲛⲧⲟⲟⲩ", "PPERO", 10, "obj"),
        (12, 4, "ⲉ", "ⲉ", "PREP", 14, "case"),
        (13, 4, "ⲧ", "ⲡ", "ART", 14, "det"),
        (14, 4, "ⲕⲟⲡⲣⲓⲁ", "ⲕⲟⲡⲣⲓⲁ", "N", 10, "obl"),
        (15, 5, "ⲙⲡⲣ", "ⲙⲡⲣ", "NEG", 16, "advmod"),
        (16, 5, "ⲛⲟⲩϫⲉ", "ⲛⲟⲩϫⲉ", "V", None, "root"),
        (17, 6, "ⲛ", "ⲛ", "PREP", 19, "case"),
        (18, 6, "ⲙ", "ⲡ", "ART", 19, "det"),
        (19, 6, "ⲙⲁⲣⲅⲁⲣⲓⲧⲏⲥ", "ⲙⲁⲣⲅⲁⲣⲓⲧⲏⲥ", "N", 16, "obj"),
        (23, 8, "ϩⲓⲛⲁ", "ϩⲓⲛⲁ", "CONJ", 16, "advmod"),
        (24, 9, "ϫⲉ", "ϫⲉ", "CONJ", 27, "mark"),
        (25, 9, "ⲛ", "ⲛ", "ANEGOPT", 27, "aux"),
        (26, 9, "ⲟⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", 27, "nsubj"),
        (27, 9, "ⲁⲁ", "ⲉⲓⲣⲉ", "V", 16, "advcl"),
        (28, 9, "ϥ", "ⲛⲧⲟϥ", "PPERO", 27, "obj"),
    ]
    unit = _unit_from_tuples("test.t93", rows)

    legacy = [" ".join(m.norm for m in c) for c in _split_clauses(unit.morphemes)]
    v6 = [
        " ".join(m.norm for m in c)
        for c in _split_clauses(unit.morphemes, enhanced_unpunctuated_splits=True)
    ]

    # Legacy does not split on `lemma="ϫⲉⲕⲁⲁⲥ"` or prohibitive `ⲙⲡⲣ`
    assert not any(cl.startswith("ϫⲉⲕⲁⲥ ") for cl in legacy)
    assert not any(cl.startswith("ⲙⲡⲣ ⲛⲟⲩϫⲉ") for cl in legacy)
    # v6 splits cleanly at `ϫⲉⲕⲁⲥ`, prohibitive `ⲙⲡⲣ ⲛⲟⲩϫⲉ`, and `ϩⲓⲛⲁ`
    assert any(cl.startswith("ϫⲉⲕⲁⲥ ⲛ ⲟⲩ ⲛⲟϫ ⲟⲩ") for cl in v6)
    assert any(cl.startswith("ⲙⲡⲣ ⲛⲟⲩϫⲉ ⲛ ⲙ ⲙⲁⲣⲅⲁⲣⲓⲧⲏⲥ") for cl in v6)
    assert any(cl.startswith("ϩⲓⲛⲁ ϫⲉ ⲛ ⲟⲩ ⲁⲁ ϥ") for cl in v6)


def test_chunker_v6_splits_thomas_101_wackernagel_clauses() -> None:
    """§B.6 splits `ⲧⲁ ⲙⲁⲁⲩ ⲅⲁⲣ` and `ⲧⲁ ⲙⲁⲁⲩ ⲇⲉ` in thomas.101."""
    rows: list[tuple[int, int, str, str, str, int | None, str | None]] = [
        (34, 12, "ϥ", "ⲛⲧⲟϥ", "PPERS", 37, "nsubj"),
        (35, 12, "ⲛⲁ", "ⲛⲁ", "FUT", 37, "aux"),
        (36, 12, "ϣ", "ϣ", "V", 37, "aux"),
        (37, 12, "ⲣⲙⲁⲑⲏⲧⲏⲥ", "ⲣⲙⲁⲑⲏⲧⲏⲥ", "V", None, "root"),
        (38, 13, "ⲛⲁ", "ⲛ", "PREP", 39, "case"),
        (39, 13, "ⲓ", "ⲁⲛⲟⲕ", "PPERO", 37, "obl"),
        (40, 14, "ⲁⲛ", "ⲁⲛ", "NEG", 37, "advmod"),
        (41, 15, "ⲧⲁ", "ⲡⲁ", "PPOS", 42, "nmod:poss"),
        (42, 15, "ⲙⲁⲁⲩ", "ⲙⲁⲁⲩ", "N", 46, "dislocated"),
        (43, 16, "ⲅⲁⲣ", "ⲅⲁⲣ", "PTC", 42, "advmod"),
        (44, 17, "ⲛⲧⲁ", "ⲛⲧⲉ_ⲁⲛⲟⲕ", "ACONJ_PPERS", 45, "case"),
        (45, 17, "ⲥ.........", "ⲥ.........", "UNKNOWN", 42, "nmod"),
        (46, 18, "..ⲟⲗ", "..ⲟⲗ", "UNKNOWN", None, "root"),
        (47, 19, "ⲧⲁ", "ⲡⲁ", "PPOS", 48, "nmod:poss"),
        (48, 19, "ⲙⲁⲁⲩ", "ⲙⲁⲁⲩ", "N", 54, "dislocated"),
        (49, 20, "ⲇⲉ", "ⲇⲉ", "PTC", 54, "advmod"),
        (50, 21, "ⲙ", "ⲛ", "PREP", 51, "case"),
        (51, 21, "ⲙⲉ", "ⲙⲉ", "N", 48, "nmod"),
        (52, 22, "ⲁ", "ⲁ", "APST", 54, "aux"),
        (53, 22, "ⲥ", "ⲛⲧⲟⲥ", "PPERS", 54, "nsubj"),
        (54, 22, "ϯ", "ϯ", "V", None, "root"),
    ]
    unit = _unit_from_tuples("test.t101", rows)

    v6 = [
        " ".join(m.norm for m in c)
        for c in _split_clauses(unit.morphemes, enhanced_unpunctuated_splits=True)
    ]
    assert v6[0].endswith("ⲁⲛ")
    assert any(cl.startswith("ⲧⲁ ⲙⲁⲁⲩ ⲅⲁⲣ") for cl in v6)
    assert any(cl.startswith("ⲧⲁ ⲙⲁⲁⲩ ⲇⲉ") for cl in v6)


def test_chunker_v6_splits_thomas_111_and_never_cuts_bound_group() -> None:
    """§B.6 splits `ⲟⲩⲭ ϩⲟⲧⲓ ⲉⲣⲉ` in thomas.111 & respects bound `group_seq`."""
    rows: list[tuple[int, int, str, str, str, int | None, str | None]] = [
        (24, 12, "ϥ", "ⲛⲧⲟϥ", "PPERS", 26, "nsubj"),
        (25, 12, "ⲛⲁ", "ⲛⲁ", "FUT", 26, "aux"),
        (26, 12, "ⲛⲁⲩ", "ⲛⲁⲩ", "V", None, "root"),
        (27, 13, "ⲁⲛ", "ⲁⲛ", "NEG", 26, "advmod"),
        (28, 14, "ⲉ", "ⲉ", "PREP", 29, "mark"),
        (29, 14, "ⲙⲟⲩ", "ⲙⲟⲩ", "N", 26, "xcomp"),
        (30, 15, "ⲟⲩⲭ", "ⲟⲩⲭ", "NEG", 34, "dep"),
        (31, 16, "ϩⲟⲧⲓ", "ϩⲟⲧⲓ", "CONJ", 34, "advmod"),
        (32, 17, "ⲉⲣⲉ", "ⲉⲣⲉ", "CFOC", 34, "mark"),
        (33, 18, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP", 34, "nsubj"),
        (34, 19, "ϫⲱ", "ϫⲱ", "V", None, "root"),
        (35, 20, "ⲙⲙⲟ", "ⲛ", "PREP", 36, "case"),
        (36, 20, "ⲥ", "ⲛⲧⲟⲥ", "PPERO", 34, "expl"),
        (37, 21, "ϫⲉ", "ϫⲉ", "CONJ", 48, "mark"),
        (38, 21, "ⲡ", "ⲡ", "ART", 48, "dislocated"),
        (39, 21, "ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL", 41, "mark"),
        (40, 21, "ⲛⲁ", "ⲛⲁ", "FUT", 41, "aux"),
        (41, 21, "ϩⲉ", "ϩⲉ", "V", 38, "acl:relcl"),
    ]
    unit = _unit_from_tuples("test.t111", rows)

    v6 = [
        " ".join(m.norm for m in c)
        for c in _split_clauses(unit.morphemes, enhanced_unpunctuated_splits=True)
    ]
    assert v6[0] == "ϥ ⲛⲁ ⲛⲁⲩ ⲁⲛ ⲉ ⲙⲟⲩ"
    assert v6[1] == "ⲟⲩⲭ ϩⲟⲧⲓ ⲉⲣⲉ ⲓⲏⲥⲟⲩⲥ ϫⲱ ⲙⲙⲟ ⲥ"
    assert v6[2].startswith("ϫⲉ ⲡ ⲉⲧ ⲛⲁ ϩⲉ")

    # Verify split_coptic_unit_for_neural never splits inside a bound `group_seq`
    chunks = split_coptic_unit_for_neural(
        unit, max_morphemes=10, enhanced_unpunctuated_splits=True
    )
    assert len(chunks) >= 2
    for ch_a, ch_b in itertools.pairwise(chunks):
        assert ch_a[-1].group_seq != ch_b[0].group_seq


# ---------------------------------------------------------------------------
# 2. Semantic Verifier object-resumptive relative-pronoun role check
# ---------------------------------------------------------------------------


def test_semantic_verifier_crel_obj_relative_role_swap() -> None:
    """Verifier flags Nom `ὅς` on obj-resumptive CREL (`thomas.7`) & accepts `ὅν`."""
    morphemes = [
        _m(0, "ⲡ", "ⲡ", "ART", group_seq=0),
        _m(1, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N", group_seq=0),
        _m(2, "ⲡⲁⲓ", "ⲡⲁⲓ", "PDEM", group_seq=1),
        _m(3, "ⲉⲧⲉ", "ⲉⲧⲉⲣⲉ", "CREL", group_seq=2),
        _m(4, "ⲡ", "ⲡ", "ART", group_seq=2),
        _m(5, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", group_seq=2),
        _m(6, "ⲛⲁ", "ⲛⲁ", "FUT", group_seq=3),
        _m(7, "ⲟⲩⲟⲙ", "ⲟⲩⲱⲙ", "V", group_seq=3),
        _m(8, "ϥ", "ⲛⲧⲟϥ", "PPERO", group_seq=3),
    ]

    class _StubTagger:
        inflector = None
        _table: ClassVar[dict[str, tuple[str, GreekMorphFeatures]]] = {
            "ο": ("ὁ", GreekMorphFeatures(pos="RA", case="N", number="S", gender="M")),
            "λεων": (
                "λέων",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
            "ον": (
                "ὅς",
                GreekMorphFeatures(pos="RR", case="A", number="S", gender="M"),
            ),
            "οσ": (
                "ὅς",
                GreekMorphFeatures(pos="RR", case="N", number="S", gender="M"),
            ),
            "ανθρωποσ": (
                "ἄνθρωπος",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
            "φαγεται": (
                "ἐσθίω",
                GreekMorphFeatures(
                    pos="V-", person="3", tense="F", voice="M", mood="I", number="S"
                ),
            ),
            "βρωθησεται": (
                "βιβρώσκω",
                GreekMorphFeatures(
                    pos="V-", person="3", tense="F", voice="M", mood="I", number="S"
                ),
            ),
            "υπο": ("ὑπό", GreekMorphFeatures(pos="P-")),
            "του": (
                "ὁ",
                GreekMorphFeatures(pos="RA", case="G", number="S", gender="M"),
            ),
            "ανθρωπου": (
                "ἄνθρωπος",
                GreekMorphFeatures(pos="N-", case="G", number="S", gender="M"),
            ),
            "το": ("ὁ", GreekMorphFeatures(pos="RA", case="N", number="S", gender="N")),
            "θηριον": (
                "θηρίον",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="N"),
            ),
            "ο_rel_n": (
                "ὅς",
                GreekMorphFeatures(pos="RR", case="N", number="S", gender="N"),
            ),
        }

        def tag_sentence(
            self, words: list[str]
        ) -> list[tuple[str, GreekMorphFeatures]]:
            out: list[tuple[str, GreekMorphFeatures]] = []
            for idx, w in enumerate(words):
                bk = strip_greek_to_bare(w).replace("ς", "σ")
                if (
                    bk == "ο"
                    and idx > 0
                    and strip_greek_to_bare(words[idx - 1]) == "θηριον"
                ):
                    out.append(self._table["ο_rel_n"])
                else:
                    out.append(self._table[bk])
            return out

    lex = _mini_lexical_model(
        {
            ("ⲙⲟⲩⲓ", "N"): [_cand("λέων", "N-", 0.90), _cand("θηρίον", "N-", 0.85)],
            ("ⲣⲱⲙⲉ", "N"): [_cand("ἄνθρωπος", "N-", 0.95)],
            ("ⲟⲩⲱⲙ", "V"): [_cand("ἐσθίω", "V-", 0.90), _cand("βιβρώσκω", "V-", 0.80)],
        }
    )
    verifier = BidirectionalSemanticVerifier(
        tagger=cast("KoineMorphTagger", _StubTagger()),
        lexical_model=lex,
        ccl_lexicon=_empty_ccl(),
    )

    good = verifier.verify(morphemes, "ὁ λέων ὃν ὁ ἄνθρωπος φάγεται")
    bad = verifier.verify(morphemes, "ὁ λέων ὃς ὁ ἄνθρωπος φάγεται")
    passive = verifier.verify(morphemes, "ὁ λέων ὃς βρωθήσεται ὑπὸ τοῦ ἀνθρώπου")
    neuter = verifier.verify(morphemes, "τὸ θηρίον ὃ ὁ ἄνθρωπος φάγεται")

    assert good.role_swap_violation == 0.0
    assert good.role_match_rate == 1.0
    assert bad.role_swap_violation == 1.0
    assert "role_swap:crel_obj_nom" in bad.role_diagnostics
    assert good.composite_semantic_score > bad.composite_semantic_score
    assert passive.role_swap_violation == 0.0
    assert neuter.role_swap_violation == 0.0


# ---------------------------------------------------------------------------
# 3. Corpus serialization, dropout, v6 morph cues, homograph/multi-sense/ctx glosses
# ---------------------------------------------------------------------------


def test_special_user_symbols_v6_extends_v3() -> None:
    assert tuple(SPECIAL_USER_SYMBOLS_V6[: len(SPECIAL_USER_SYMBOLS_V3)]) == (
        SPECIAL_USER_SYMBOLS_V3
    )
    for sym in ("<GLOSS_ALT>", "<ART_PL>", "<CREL_OBJ>", "<CMPD>", "<STEM>", "<PL>"):
        assert sym in SPECIAL_USER_SYMBOLS_V6


def test_gloss_dropout_decoupled_from_loan_dropout_and_punct_dropout() -> None:
    """`gloss_drop_p` decouples from `loan_drop_p`, and `punct_drop_p` drops PUNCT."""
    ccl = _empty_ccl(("ⲕⲟⲥⲙⲟⲥ", "κόσμος", "N-"))
    morphemes = [
        _m(0, "ⲡ", "ⲡ", "ART"),
        _m(1, "ⲕⲟⲥⲙⲟⲥ", "ⲕⲟⲥⲙⲟⲥ", "N"),
        _m(2, "·", "·", "PUNCT"),
        _m(3, "ⲡ", "ⲡ", "ART"),
        _m(4, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N"),
        _m(5, ".", ".", "PUNCT"),
    ]
    hints = {"ⲙⲟⲩⲓ|N": "λέων||θηρίον"}

    # loan_drop_p=0, gloss_drop_p=1 -> keeps <LOAN>, drops <GLOSS> and <GLOSS_ALT>
    s_drop_gloss, _ = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        multi_sense_gloss=True,
        loan_drop_p=0.0,
        gloss_drop_p=1.0,
        rng=random.Random(7),
    )
    assert "<LOAN> κόσμος" in s_drop_gloss
    assert "<GLOSS>" not in s_drop_gloss
    assert "<GLOSS_ALT>" not in s_drop_gloss

    # loan_drop_p=1, gloss_drop_p=0 -> drops <LOAN>, keeps <GLOSS> and <GLOSS_ALT>
    s_drop_loan, _ = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        multi_sense_gloss=True,
        loan_drop_p=1.0,
        gloss_drop_p=0.0,
        rng=random.Random(7),
    )
    assert "<LOAN>" not in s_drop_loan
    assert "<GLOSS> λέων <GLOSS_ALT> θηρίον" in s_drop_loan

    # Deterministic gloss_drop_p=0.5 with fixed seed
    many = [_m(i, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N") for i in range(20)]
    d1, _ = serialize_coptic_morphemes(
        many,
        ccl_lexicon=ccl,
        native_gloss_hints={"ⲙⲟⲩⲓ|N": "λέων"},
        gloss_drop_p=0.5,
        rng=random.Random(42),
    )
    d2, _ = serialize_coptic_morphemes(
        many,
        ccl_lexicon=ccl,
        native_gloss_hints={"ⲙⲟⲩⲓ|N": "λέων"},
        gloss_drop_p=0.5,
        rng=random.Random(42),
    )
    assert d1 == d2
    assert 0 < d1.count("<GLOSS>") < 20

    # punct_drop_p=0.0 keeps all <PUNCT>; punct_drop_p=1.0 drops all <PUNCT>
    p0, _ = serialize_coptic_morphemes(
        morphemes, ccl_lexicon=ccl, punct_drop_p=0.0, rng=random.Random(1)
    )
    p1, _ = serialize_coptic_morphemes(
        morphemes, ccl_lexicon=ccl, punct_drop_p=1.0, rng=random.Random(1)
    )
    assert p0.count("<PUNCT>") == 2
    assert "<PUNCT>" not in p1


def test_explicit_morph_cues_v6_serialization() -> None:
    """Verify v6 <ART_PL>, <POS_PREP>, <POS_PPERO>+<PL>, <CREL_OBJ>, <POS_IMOD>."""
    ccl = _empty_ccl()
    hints = {
        "ⲟⲩⲁⲁ|IMOD": "μόνος",
        "ⲙⲟⲩ|N": "θάνατος",
        "ⲙⲟⲩ|V": "ἀποθνῄσκω",
    }
    morphemes = [
        # Plural articles (assimilated `ⲙ -> ⲛ`, `ϩⲛ -> ϩⲉⲛ`) & `ⲕⲉ` exclusion
        _m(0, "ⲙ", "ⲡ", "ART", group_seq=0),
        _m(1, "ⲡⲏⲩⲉ", "ⲡⲉ", "N", group_seq=0),
        _m(2, "ϩⲛ", "ⲟⲩ", "ART", group_seq=1),
        _m(3, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", group_seq=1),
        _m(4, "ⲕⲉ", "ⲕⲉ", "ART", group_seq=2),
        # PREP `ⲛ`
        _m(5, "ⲛ", "ⲛ", "PREP", group_seq=3),
        # Cross-POS & script-collision lemma `ⲙⲟⲩ` (N vs V)
        _m(6, "ⲙⲟⲩ", "ⲙⲟⲩ", "N", group_seq=3),
        _m(7, "ⲙⲟⲩ", "ⲙⲟⲩ", "V", group_seq=4),
        # PPERO 3pl (`thomas.0` `ⲥϩⲁⲓ ⲥⲟⲩ`)
        _m(8, "ⲥϩⲁⲓ", "ⲥϩⲁⲓ", "V", group_seq=5),
        _m(9, "ⲥⲟⲩ", "ⲛⲧⲟⲟⲩ", "PPERO", group_seq=5),
        # IMOD (`thomas.111` `ⲟⲩⲁⲁ ϥ`)
        _m(10, "ⲟⲩⲁⲁ", "ⲟⲩⲁⲁ", "IMOD", group_seq=6),
        _m(11, "ϥ", "ⲛⲧⲟϥ", "PPERO", group_seq=6),
        # Object-resumptive CREL (`thomas.7`)
        _m(12, "ⲉⲧⲉ", "ⲉⲧⲉⲣⲉ", "CREL", group_seq=7),
        _m(13, "ⲡ", "ⲡ", "ART", group_seq=7),
        _m(14, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", group_seq=7),
        _m(15, "ⲛⲁ", "ⲛⲁ", "FUT", group_seq=8),
        _m(16, "ⲟⲩⲟⲙ", "ⲟⲩⲱⲙ", "V", group_seq=8),
        _m(17, "ϥ", "ⲛⲧⲟϥ", "PPERO", group_seq=8),
    ]

    s, _ = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        greekify=True,
        explicit_morph_cues=True,
        explicit_morph_cues_v6=True,
        cross_pos_homographs=frozenset({"ⲙⲟⲩ", "ϣⲁϫⲉ"}),
        script_collision_lemmas=frozenset({"ⲙⲟⲩ"}),
    )

    assert "ν <ART_PL>" in s  # assimilated `ⲙ` -> `ν <ART_PL>`
    assert "ϩεν <ART_PL>" in s  # assimilated `ϩⲛ` -> `ϩεν <ART_PL>`
    assert "κε <ART_PL>" not in s  # `ⲕⲉ` excluded from <ART_PL>
    assert "ν <POS_PREP>" in s
    assert "μου <POS_N> <GLOSS> θάνατος" in s
    assert "μου <POS_V> <GLOSS> ἀποθνῄσκω" in s
    assert "ϣαϫε <POS_N>" in s
    assert "σου <POS_PPERO> <PL>" in s
    assert "ουαα <POS_IMOD> <GLOSS> μόνος" in s
    assert "ετε <CREL_OBJ>" in s


def test_build_native_gloss_hints_homograph_bridge_ctx_and_script_collision() -> None:
    """Verify bridge-inversion, homograph, multi-sense, @r_ctx, & script-collision."""
    # Reverse-inflated `μοιχός` (score=0.95, p_gc=0.25) vs `ἄρτος` (p_gc=0.65)
    by_pos = {
        ("ⲛⲟⲉⲓⲕ", "N"): [
            _cand("μοιχός", "N-", p_gc=0.25, cnt_nt=4.0, score=0.95),
            _cand("ἄρτος", "N-", p_gc=0.65, cnt_nt=12.0, score=0.50),
        ],
        ("ϣⲱⲧⲉ", "N"): [
            _cand("φρέαρ", "N-", p_gc=0.80, cnt_nt=6.0, score=0.80),
        ],
        ("ⲙⲟⲩ", "N"): [
            _cand("θάνατος", "N-", p_gc=0.92, cnt_nt=180.0, score=0.92),
        ],
        ("ⲙⲟⲩ", "V"): [
            _cand("ἀποθνῄσκω", "V-", p_gc=0.90, cnt_nt=160.0, score=0.90),
        ],
        ("ⲡⲱϩ", "V"): [
            _cand("διαρρήγνυμι", "V-", p_gc=0.55, cnt_nt=8.0, score=0.55),
            _cand("σχίζω", "V-", p_gc=0.25, cnt_nt=4.0, score=0.25),
        ],
        ("ϩⲉ", "V"): [
            _cand("εὑρίσκω", "V-", p_gc=0.70, cnt_nt=15.0, score=0.70),
            _cand("πίπτω", "V-", p_gc=0.22, cnt_nt=5.0, score=0.22),
        ],
    }
    by_ctx = {
        ("ⲡⲱϩ", "V", "prep:ϣⲁ"): [_cand("φθάνω", "V-", p_gc=0.85, cnt_nt=4.0)],
        ("ϩⲉ", "V", "prep:ⲉϫⲛ"): [_cand("πίπτω", "V-", p_gc=0.88, cnt_nt=6.0)],
    }
    lex = _mini_lexical_model(by_pos, by_ctx)
    known = {
        "αρτος": ("ἄρτος", "N-"),
        "μοιχος": ("μοιχός", "N-"),
        "φρεαρ": ("φρέαρ", "N-"),
        "θανατος": ("θάνατος", "N-"),
        "αποθνησκω": ("ἀποθνῄσκω", "V-"),
        "διαρρηγνυμι": ("διαρρήγνυμι", "V-"),
        "σχιζω": ("σχίζω", "V-"),
        "φθανω": ("φθάνω", "V-"),
        "ευρισκω": ("εὑρίσκω", "V-"),
        "πιπτω": ("πίπτω", "V-"),
    }
    # Bridge claims `ⲛⲟⲉⲓⲕ -> μοιχός` (would invert in v5!)
    bridge_pairs = [
        NativeGlossMatch(
            coptic_lemma="ⲛⲟⲉⲓⲕ",
            coptic_pos="N",
            greek_lemma="μοιχός",
            greek_pos="N-",
            score=0.90,
            shared_terms=("adulterer",),
        )
    ]
    # Simulate MorphGNT-TRAIN closed-class tokens producing `μου`
    g_closed = _greek_unit("matthew.1.1", [("μου", "ἐγώ", "RP"), ("ὁ", "ὁ", "RA")])
    closed_grc = compute_closed_class_greek_bare([g_closed], min_count=1)
    assert "μου" in closed_grc
    assert "ⲙⲟⲩ" in compute_script_collision_lemmas(["ⲙⲟⲩ", "ⲣⲱⲙⲉ"], closed_grc)
    assert "ⲙⲟⲩ" in compute_cross_pos_homographs(lex)

    freq = {
        "ⲛⲟⲉⲓⲕ": 16,
        "ϣⲱⲧⲉ": 6,
        "ⲙⲟⲩ": 340,  # >= 120 frequency cutoff; MUST be exempted via script collision!
        "ⲡⲱϩ": 12,
        "ϩⲉ": 20,
    }
    pos_freq = {
        ("ⲛⲟⲉⲓⲕ", "N"): 16,
        ("ϣⲱⲧⲉ", "N"): 6,
        ("ⲙⲟⲩ", "N"): 180,
        ("ⲙⲟⲩ", "V"): 160,
        ("ⲡⲱϩ", "V"): 12,
        ("ϩⲉ", "V"): 20,
    }

    # Mode A: homograph_safe_gloss=True, multi_sense_gloss=False
    safe_hints, _ = build_native_gloss_hints(
        lexical_model=lex,
        coptic_lemma_freq=freq,
        coptic_lemma_pos_freq=pos_freq,
        bridge_native_pairs=bridge_pairs,
        ccl_homograph_keys={("ϣⲱⲧⲉ", "N")},
        known_greek_lemmas=known,
        closed_class_greek_bare=closed_grc,
        strict_typed_gloss=True,
        homograph_safe_gloss=True,
        multi_sense_gloss=False,
    )
    # `ⲛⲟⲉⲓⲕ|N` has competing top-2 (0.25/0.65 >= 0.33), blocked as 1-best!
    assert "ⲛⲟⲉⲓⲕ|N" not in safe_hints
    # `ϣⲱⲧⲉ|N` is in `ccl_homograph_keys`, so blocked as 1-best!
    assert "ϣⲱⲧⲉ|N" not in safe_hints
    # Cross-script collision guard exempts `ⲙⲟⲩ|N` and `ⲙⲟⲩ|V` from `pos_freq < 120`!
    assert safe_hints["ⲙⲟⲩ|N"] == "θάνατος"
    assert safe_hints["ⲙⲟⲩ|V"] == "ἀποθνῄσκω"
    # Contextual hints override default sense!
    assert safe_hints["ⲡⲱϩ|V@prep:ϣⲁ"] == "φθάνω"
    assert safe_hints["ϩⲉ|V@prep:ⲉϫⲛ"] == "πίπτω"

    # Mode B: homograph_safe_gloss=True, multi_sense_gloss=True
    multi_hints, _ = build_native_gloss_hints(
        lexical_model=lex,
        coptic_lemma_freq=freq,
        coptic_lemma_pos_freq=pos_freq,
        bridge_native_pairs=bridge_pairs,
        ccl_homograph_keys={("ϣⲱⲧⲉ", "N")},
        known_greek_lemmas=known,
        closed_class_greek_bare=closed_grc,
        strict_typed_gloss=True,
        homograph_safe_gloss=True,
        multi_sense_gloss=True,
    )
    # `ⲛⲟⲉⲓⲕ|N` ranks `ἄρτος` FIRST (p_gc=0.65), `μοιχός` SECOND (p_gc=0.25)
    assert multi_hints["ⲛⲟⲉⲓⲕ|N"] == "ἄρτος||μοιχός"
    assert multi_hints["ⲡⲱϩ|V"] == "διαρρήγνυμι||σχίζω"
    assert multi_hints["ⲡⲱϩ|V@prep:ϣⲁ"] == "φθάνω"

    # Verify serialize_coptic_morphemes uses @r_ctx on matching PREP, else <GLOSS_ALT>
    ccl = _empty_ccl()
    s_ctx, _ = serialize_coptic_morphemes(
        [_m(0, "ⲡⲱϩ", "ⲡⲱϩ", "V"), _m(1, "ϣⲁⲣⲟ", "ϣⲁ", "PREP")],
        ccl_lexicon=ccl,
        native_gloss_hints=multi_hints,
        multi_sense_gloss=True,
    )
    s_no_ctx, _ = serialize_coptic_morphemes(
        [_m(0, "ⲡⲱϩ", "ⲡⲱϩ", "V"), _m(1, "ⲛ", "ⲛ", "PREP")],
        ccl_lexicon=ccl,
        native_gloss_hints=multi_hints,
        multi_sense_gloss=True,
    )
    assert "<GLOSS> φθάνω" in s_ctx
    assert "<GLOSS> διαρρήγνυμι <GLOSS_ALT> σχίζω" in s_no_ctx


def test_v6_compound_rules_loans_and_native_roots() -> None:
    """§B.5 relaxes 4-char Coptic verb compounds & blocks N<-V gloss leaks."""
    ccl = _empty_ccl(("ⲭⲣⲱ", "χράω", "V-"))
    m_loan = _m(0, "ⲣⲭⲣⲱ", "ⲣⲭⲣⲱ", "V")

    # Legacy requires len(base) > 4, so 4-char `ⲣⲭⲣⲱ` misses; v6 catches it!
    assert resolve_morpheme_loan_hint(m_loan, ccl, v6_compound_rules=False) is None
    assert resolve_morpheme_loan_hint(m_loan, ccl, v6_compound_rules=True) == "χράω"

    # Native 4-char `ⲣ-`/`ϯ-` verb compounds (`ⲣϩⲁⲉ`, `ϯⲥⲃⲱ`) vs `N` compound `ⲣⲉϥⲥⲱⲧⲙ`
    hints = {
        "ϩⲁⲉ|N": "ἔσχατος",
        "ⲥⲃⲱ|N": "διδαχή",
        "ⲥⲱⲧⲙ|V": "ἀκούω",
        "ⲡⲱϩ|V": "διαρρήγνυμι||σχίζω",  # homograph root must NOT be injected!
    }
    ms = [
        _m(0, "ⲣϩⲁⲉ", "ⲣϩⲁⲉ", "V"),
        _m(1, "ϯⲥⲃⲱ", "ϯⲥⲃⲱ", "V"),
        _m(2, "ⲣⲉϥⲥⲱⲧⲙ", "ⲣⲉϥⲥⲱⲧⲙ", "N"),
        _m(3, "ⲣⲡⲱϩ", "ⲣⲡⲱϩ", "V"),
    ]
    s_v6, _ = serialize_coptic_morphemes(
        ms,
        ccl_lexicon=_empty_ccl(),
        native_gloss_hints=hints,
        decompose_compounds=True,
        v6_compound_rules=True,
    )
    assert "ⲣϩⲁⲉ <GLOSS> ἔσχατος" in s_v6
    assert "ϯⲥⲃⲱ <GLOSS> διδαχή" in s_v6
    # NEVER inject raw V gloss `ἀκούω` onto nominal `ⲣⲉϥⲥⲱⲧⲙ` (`N`)!
    assert "ⲣⲉϥⲥⲱⲧⲙ <GLOSS>" not in s_v6
    # NEVER inject multi-sense homograph root onto compound!
    assert "ⲣⲡⲱϩ <GLOSS>" not in s_v6


# ---------------------------------------------------------------------------
# 4. Swete hygiene, BT dedup bug fix, and 5-stage BlindExclusionPolicy
# ---------------------------------------------------------------------------


def test_swete_superscript_cleaning_and_strict_v6_filter() -> None:
    assert strip_swete_superscripts("καὶ¹ εἶπεν² ὁ θεός³") == "καὶ εἶπεν ὁ θεός"
    assert _is_clean_greek_sentence("καὶ εἶπεν ὁ θεὸς πρὸς αὐτόν", strict_v6=True)
    # Superscripts & non-Greek OCR garbage rejected under strict_v6=True
    assert not _is_clean_greek_sentence("καὶ¹ εἶπεν ὁ θεός", strict_v6=True)
    assert not _is_clean_greek_sentence("καὶ • εἶπεν ὁ θεός", strict_v6=True)
    assert not _is_clean_greek_sentence("καὶ | εἶπεν ὁ θεός", strict_v6=True)
    assert not _is_clean_greek_sentence("καὶ / εἶπεν ὁ θεός", strict_v6=True)
    assert not _is_clean_greek_sentence("καὶ \x8d εἶπεν ὁ θεός", strict_v6=True)
    assert not _is_clean_greek_sentence("καὶ é εἶπεν ὁ θεός", strict_v6=True)


def test_select_patristic_respects_blind_policy_and_strict_v6() -> None:
    blocked_sent = "μακάριος ἀνὴρ ὃς οὐκ ἐπορεύθη ἐν βουλῇ ἀσεβῶν"
    policy = BlindExclusionPolicy(
        split_id="blind-test",
        blocked_greek_5grams=frozenset(greek_bare_ngrams(blocked_sent, 5)),
    )
    candidates = [
        ("didache", "ὁ δὲ θεὸς ἀγάπη ἐστὶν καὶ ἐν φωτὶ μένει"),
        ("didache", blocked_sent),
        ("didache", "καὶ¹ εἶπεν ὁ θεὸς πρὸς τοὺς υἱοὺς αὐτοῦ"),
    ]
    selected = select_patristic_training_sentences(
        candidates,
        blocked_nt_verses=[],
        seen_greek=set(),
        blind_policy=policy,
        strict_v6=True,
    )
    assert len(selected) == 1
    assert "ἀγάπη" in selected[0] and "φωτί" in selected[0]


def test_build_parallel_corpus_bundle_v6_swete_dedup_and_5stage_blind_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Swete BT dedup bug fix AND BlindExclusionPolicy across all 5 stages."""
    import zetodos_thomas.neural.corpus as corpus_mod

    # Create minimal directory layout for downloads_dir
    downloads = tmp_path / "downloads"
    (downloads / "morphgnt-sblgnt").mkdir(parents=True)
    (downloads / "sahidic-ot").mkdir(parents=True)
    with zipfile.ZipFile(downloads / "sahidic-ot" / "ot.zip", "w"):
        pass
    swete_data = downloads / "lxx-swete" / "data"
    swete_data.mkdir(parents=True)

    def _swete_lines(book_num: str, rows: list[tuple[int, int, str]]) -> str:
        lines: list[str] = []
        for ch, vs, sent in rows:
            for w in sent.split():
                lines.append(f"{book_num}.{ch}.{vs} {w}")
        return "\n".join(lines) + "\n"

    # 01.Genesis.txt: 1:1 aligned (uppercase `Θεός` vs lowercase `θεός`),
    # 1:2 unaligned clean, 1:3 excluded by blind_policy swete ref, 1:4 OCR garbage `•`
    (swete_data / "01.Genesis.txt").write_text(
        _swete_lines(
            "01",
            [
                (1, 1, "ἐν ἀρχῇ ἐποίησεν ὁ Θεὸς τὸν οὐρανὸν καὶ τὴν γῆν"),
                (1, 2, "ἡ δὲ γῆ ἦν ἀόρατος καὶ ἀκατασκεύαστος καὶ σκότος"),
                (1, 3, "καὶ εἶπεν ὁ θεὸς γενηθήτω φῶς καὶ ἐγένετο φῶς"),
                (1, 4, "καὶ • εἶδεν ὁ θεὸς τὸ φῶς ὅτι καλόν"),
            ],
        ),
        encoding="utf-8",
    )
    # 02.Exodus.txt: same text as aligned Gen 1:1 w/ different casing -> bare dedup!
    (swete_data / "02.Exodus.txt").write_text(
        _swete_lines(
            "02",
            [(1, 1, "Ἐν ἀρχῇ ἐποίησεν ὁ Θεὸς τὸν οὐρανὸν καὶ τὴν γῆν")],
        ),
        encoding="utf-8",
    )
    # 20.Psalms.txt: entirely excluded file under blind_policy
    (swete_data / "20.Psalms.txt").write_text(
        _swete_lines(
            "20",
            [(1, 1, "μακάριος ἀνὴρ ὃς οὐκ ἐπορεύθη ἐν βουλῇ ἀσεβῶν")],
        ),
        encoding="utf-8",
    )
    (downloads / "apophthegmata-patrum").mkdir(parents=True)

    # Synthetic NT split: 3 train verses + 1 dev verse + 1 holdout verse
    split = NtCorpusSplit(
        id="test-split",
        title="Test NT split",
        passages=[
            PassageRef(
                book="matthew",
                chapter_from=1,
                verse_from=1,
                chapter_to=1,
                verse_to=3,
                role=PassageRole.TRAIN,
                unit_ids=["matthew.1.1", "matthew.1.2", "matthew.1.3"],
            ),
            PassageRef(
                book="matthew",
                chapter_from=2,
                verse_from=1,
                chapter_to=2,
                verse_to=1,
                role=PassageRole.DEV,
                unit_ids=["matthew.2.1"],
            ),
            PassageRef(
                book="matthew",
                chapter_from=3,
                verse_from=1,
                chapter_to=3,
                verse_to=1,
                role=PassageRole.HOLDOUT,
                unit_ids=["matthew.3.1"],
            ),
        ],
    )
    split_path = tmp_path / "split.json"
    split_path.write_text("{}", encoding="utf-8")

    g_nt1 = _greek_unit(
        "matthew.1.1",
        [("ὁ", "ὁ", "RA"), ("λόγος", "λόγος", "N-"), ("ἦν", "εἰμί", "V-")],
        verse=1,
    )
    g_nt2 = _greek_unit(
        "matthew.1.2",
        [("ὁ", "ὁ", "RA"), ("θεὸς", "θεός", "N-"), ("εἶπεν", "λέγω", "V-")],
        verse=2,
    )
    g_nt3 = _greek_unit(
        "matthew.1.3",
        [("τὸ", "ὁ", "RA"), ("φῶς", "φῶς", "N-"), ("φαίνει", "φαίνω", "V-")],
        verse=3,
    )
    g_dev = _greek_unit(
        "matthew.2.1",
        [("καὶ", "καί", "C-"), ("ἦλθεν", "ἔρχομαι", "V-"), ("αὐτός", "αὐτός", "RP")],
        chapter=2,
        verse=1,
    )

    c_nt1 = _unit_from_tuples(
        "matthew.1.1",
        [(0, 0, "ⲡ", "ⲡ", "ART", 1, "det"), (1, 0, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None, "root")],
    )
    c_nt2 = _unit_from_tuples(
        "matthew.1.2",
        [
            (0, 0, "ⲡ", "ⲡ", "ART", 1, "det"),
            (1, 0, "ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N", None, "root"),
        ],
    )
    c_dev = _unit_from_tuples(
        "matthew.2.1",
        [
            (0, 0, "ⲁ", "ⲁ", "APST", 2, "aux"),
            (1, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS", 2, "nsubj"),
            (2, 0, "ⲉⲓ", "ⲉⲓ", "V", None, "root"),
        ],
    )

    # OT aligned Gen 1:1 (lowercase `θεὸς` vs Swete `Θεὸς`) + excluded Gen 1:3
    c_ot_keep = _unit_from_tuples(
        "ot.Genesis.1.1",
        [
            (0, 0, "ϩⲛ", "ϩⲛ", "PREP", 2, "case"),
            (1, 1, "ⲧ", "ⲡ", "ART", 2, "det"),
            (2, 1, "ⲁⲣⲭⲏ", "ⲁⲣⲭⲏ", "N", None, "root"),
            (3, 2, "ⲁ", "ⲁ", "APST", 5, "aux"),
            (4, 2, "ⲡ", "ⲡ", "ART", 5, "det"),
            (5, 2, "ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N", None, "nsubj"),
            (6, 3, "ⲧⲁⲙⲓⲟ", "ⲧⲁⲙⲓⲟ", "V", None, "root"),
        ],
    )
    g_ot_keep = _greek_unit(
        "ot.Genesis.1.1",
        [
            ("ἐν", "ἐν", "P-"),
            ("ἀρχῇ", "ἀρχή", "N-"),
            ("ἐποίησεν", "ποιέω", "V-"),
            ("ὁ", "ὁ", "RA"),
            ("θεὸς", "θεός", "N-"),
            ("τὸν", "ὁ", "RA"),
            ("οὐρανὸν", "οὐρανός", "N-"),
            ("καὶ", "καί", "C-"),
            ("τὴν", "ὁ", "RA"),
            ("γῆν", "γῆ", "N-"),
        ],
        chapter=1,
        verse=1,
        source_id="lxx-swete",
    )
    c_ot_excl = _unit_from_tuples(
        "ot.Genesis.1.3",
        [
            (0, 0, "ⲁ", "ⲁ", "APST", 2, "aux"),
            (1, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS", 2, "nsubj"),
            (2, 0, "ϫⲟⲟ", "ϫⲱ", "V", None, "root"),
        ],
    )
    g_ot_excl = _greek_unit(
        "ot.Genesis.1.3",
        [
            ("καὶ", "καί", "C-"),
            ("εἶπεν", "λέγω", "V-"),
            ("ὁ", "ὁ", "RA"),
            ("θεὸς", "θεός", "N-"),
            ("γενηθήτω", "γίνομαι", "V-"),
            ("φῶς", "φῶς", "N-"),
        ],
        chapter=1,
        verse=3,
        source_id="lxx-swete",
    )

    apop_keep = ApophthegmataUnit(
        coptic=CopticUnit(
            unit_id="ap.keep.1.1",
            source_id="apop",
            kind=UnitKind.LOGION,
            book="ap.keep",
            chapter=1,
            verse=1,
            original_text="ⲡ ⲣⲱⲙⲉ",
            normalized_text="ⲡ ⲣⲱⲙⲉ",
            morphemes=[_m(0, "ⲡ", "ⲡ", "ART"), _m(1, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N")],
        ),
        english="the man",
    )
    apop_excl = ApophthegmataUnit(
        coptic=CopticUnit(
            unit_id="ap.secret.1.1",
            source_id="apop",
            kind=UnitKind.LOGION,
            book="ap.secret",
            chapter=1,
            verse=1,
            original_text="ⲡ ⲙⲟⲩⲓ",
            normalized_text="ⲡ ⲙⲟⲩⲓ",
            morphemes=[_m(0, "ⲡ", "ⲡ", "ART"), _m(1, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N")],
        ),
        english="the lion",
    )

    pat_blocked = "μακάριος ἀνὴρ ὃς οὐκ ἐπορεύθη ἐν βουλῇ"
    pat_clean = "ὁ κύριος ἐλέησεν τὸν λαὸν αὐτοῦ πάντοτε"

    policy = BlindExclusionPolicy(
        split_id="blind-v6-test",
        excluded_unit_ids=frozenset({"matthew.1.2", "matthew.1.3"}),
        excluded_swete_files=frozenset({"20.Psalms.txt"}),
        excluded_swete_chapter_ranges=(("01.Genesis.txt", 1, 3, 3),),
        excluded_apop_doc_ids=frozenset({"secret"}),
        blocked_greek_5grams=frozenset(greek_bare_ngrams(pat_blocked, 5)),
    )

    class _DummyAnalyzer:
        def analyze_units(self, units: list[CopticUnit]) -> list[CopticUnit]:
            return list(units)

    monkeypatch.setattr(corpus_mod, "load_nt_split", lambda _p: split)
    monkeypatch.setattr(
        corpus_mod,
        "load_morphgnt_nt",
        lambda _d: {
            "matthew.1.1": g_nt1,
            "matthew.1.2": g_nt2,
            "matthew.1.3": g_nt3,
            "matthew.2.1": g_dev,
        },
    )
    monkeypatch.setattr(
        corpus_mod,
        "pair_horner_morphgnt",
        lambda **_kw: [(c_nt1, g_nt1), (c_nt2, g_nt2), (c_dev, g_dev)],
    )
    monkeypatch.setattr(
        corpus_mod,
        "load_ot_swete_pairs",
        lambda **_kw: [(c_ot_keep, g_ot_keep), (c_ot_excl, g_ot_excl)],
    )
    monkeypatch.setattr(
        corpus_mod,
        "load_all_patristic_koine_sentences",
        lambda _d, **_kw: [("didache", pat_blocked), ("didache", pat_clean)],
    )
    monkeypatch.setattr(
        corpus_mod,
        "load_apophthegmata_corpus",
        lambda _d, **_kw: [apop_keep, apop_excl],
    )

    bundle = build_parallel_corpus_bundle(
        downloads_dir=downloads,
        split_path=split_path,
        coptic_analyzer=cast("CopticAnalyzer", _DummyAnalyzer()),
        ccl_lexicon=_empty_ccl(),
        include_apophthegmata=True,
        include_patristics=True,
        v6_hygiene=True,
        blind_policy=policy,
    )

    # Stage 1: NT train + MorphGNT-only excluded `matthew.1.2` and `matthew.1.3`
    assert [ex.unit_id for ex in bundle.nt_train] == ["matthew.1.1"]
    assert all("φαίνει" not in g for g in bundle.all_clean_greek)
    # Stage 2: OT excluded `ot.Genesis.1.3` via swete ref
    assert [ex.unit_id for ex in bundle.ot_train] == ["ot.Genesis.1.1"]
    # Stage 3: Swete dedup removed aligned 1:1 & Exod 1:1, excluded 1:3 & Psalms,
    # and rejected dirty 1:4 -> ONLY Gen 1:2 remains in swete_unaligned_greek!
    assert len(bundle.swete_unaligned_greek) == 1
    assert "ἀόρατος" in bundle.swete_unaligned_greek[0]
    assert all("μακάριος" not in g for g in bundle.all_clean_greek)
    assert all("γενηθήτω" not in g for g in bundle.all_clean_greek)
    # Stage 4: Patristics excluded blocked 5-gram & kept clean sentence
    assert len(bundle.patristic_greek) == 1
    assert "ἐλέησεν" in bundle.patristic_greek[0]
    # Stage 5: Apophthegmata excluded `ap.secret` & kept `ap.keep`
    assert [u.unit_id for u in bundle.apop_coptic_units] == ["ap.keep.1.1"]
    assert [u.unit_id for u, _ in bundle.apop_eng_pairs] == ["ap.keep.1.1"]

    # Contrast with legacy v6_hygiene=False: aligned verse with casing diff leaked!
    legacy_bundle = build_parallel_corpus_bundle(
        downloads_dir=downloads,
        split_path=split_path,
        coptic_analyzer=cast("CopticAnalyzer", _DummyAnalyzer()),
        ccl_lexicon=_empty_ccl(),
        v6_hygiene=False,
    )
    assert any("ἐποίησεν" in g for g in legacy_bundle.swete_unaligned_greek)


# ---------------------------------------------------------------------------
# 5. Sealed BT Semantic Filter (bt_filter.py) & trainer.py integration
# ---------------------------------------------------------------------------


def _make_report(**overrides: Any) -> SemanticVerificationReport:
    base: dict[str, Any] = {
        "src_lex_recall": 0.90,
        "tgt_lex_precision": 0.90,
        "bidir_lex_f1": 0.90,
        "neg_error_rate": 0.0,
        "role_swap_violation": 0.0,
        "dropped_clause_rate": 0.0,
        "content_len_ratio_err": 0.05,
        "repetition_error_rate": 0.0,
        "composite_semantic_score": 0.85,
    }
    base.update(overrides)
    return SemanticVerificationReport(**base)


def test_bt_semantic_filter_gates_and_stats() -> None:
    cfg = BTSemanticFilterConfig()
    stats = BTFilterStats()

    cases: list[tuple[SemanticVerificationReport, bool, str]] = [
        (_make_report(), True, "ok"),
        (_make_report(role_swap_violation=1.0), False, "semantic_role_swap"),
        (_make_report(neg_error_rate=0.5), False, "semantic_neg_drift"),
        (_make_report(repetition_error_rate=1.0), False, "semantic_repetition"),
        (_make_report(dropped_clause_rate=0.5), False, "semantic_dropped_clause"),
        (_make_report(content_len_ratio_err=0.45), False, "semantic_len_ratio"),
        (_make_report(src_lex_recall=0.40), False, "semantic_low_recall"),
        (_make_report(tgt_lex_precision=0.40), False, "semantic_low_precision"),
        (_make_report(bidir_lex_f1=0.50), False, "semantic_low_f1"),
        (_make_report(composite_semantic_score=0.30), False, "semantic_low_composite"),
    ]

    for report, exp_ok, exp_reason in cases:
        ok, reason, _score = evaluate_semantic_bt_report(report, cfg)
        assert (ok, reason) == (exp_ok, exp_reason)

    # Test callback wrapper + BTFilterStats accounting
    class _StubVerifier:
        def __init__(self, reports: list[SemanticVerificationReport]) -> None:
            self._it = iter(reports)

        def verify(self, _ms: Any, _g: str) -> SemanticVerificationReport:
            return next(self._it)

    stub = _StubVerifier(
        [
            _make_report(composite_semantic_score=0.80),
            _make_report(neg_error_rate=1.0, composite_semantic_score=0.20),
        ]
    )
    fn = make_semantic_bt_filter(
        cast("BidirectionalSemanticVerifier", stub), cfg, stats=stats
    )
    r1 = fn([], "καὶ εἶπεν")
    r2 = fn([], "οὐκ εἶπεν")
    assert r1 == (True, "ok", 0.80)
    assert r2 == (False, "semantic_neg_drift", 0.20)
    assert stats.total == 2
    assert stats.accepted == 1
    assert stats.rejected == 1
    assert stats.acceptance_rate == pytest.approx(0.5)
    assert stats.mean_accepted_score == pytest.approx(0.80)
    assert stats.reason_counts == {"ok": 1, "semantic_neg_drift": 1}


def test_reannotate_and_verify_bt_invokes_semantic_filter_fn() -> None:
    """`reannotate_and_verify_bt_coptic` invokes `semantic_filter_fn` on morphemes."""
    ccl = _empty_ccl()
    inflector = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "ἄνθρωπος": [("ἄνθρωπος", "N-|----NSM-", 1.0)],
            "εἶπεν": [("λέγω", "V-|3AAI----", 1.0)],
            "ὁ": [("ὁ", "RA|----NSM-", 1.0)],
        },
        bare_surface_analyses={
            "ανθρωποσ": [("ἄνθρωπος", "N-|----NSM-", 1.0)],
            "ειπεν": [("λέγω", "V-|3AAI----", 1.0)],
            "ο": [("ὁ", "RA|----NSM-", 1.0)],
        },
        known_lemmas={
            "ανθρωποσ": ("ἄνθρωπος", "N-"),
            "λεγω": ("λέγω", "V-"),
        },
    )
    hints = {"ⲣⲱⲙⲉ|N": "ἄνθρωπος||ἀνήρ", "ϫⲱ|V": "λέγω"}

    seen_calls: list[tuple[list[str], str]] = []

    def _accept_fn(ms: Any, g_txt: str) -> tuple[bool, str, float]:
        seen_calls.append(([m.lemma for m in ms], g_txt))
        return True, "ok", 0.88

    def _reject_fn(_ms: Any, _g_txt: str) -> tuple[bool, str, float]:
        return False, "semantic_role_swap", 0.15

    c_txt = "α π ρωμε ϫω"
    g_txt = "ὁ ἄνθρωπος εἶπεν"

    ann, reason, parsed = reannotate_and_verify_bt_coptic(
        c_txt,
        g_txt,
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inflector,
        multi_sense_gloss=True,
        semantic_filter_fn=_accept_fn,
        return_morphemes=True,
    )
    assert reason == "ok"
    assert ann is not None
    assert parsed is not None and len(parsed) == 4
    assert len(seen_calls) == 1
    assert seen_calls[0][1] == g_txt

    ann_rej, reason_rej = reannotate_and_verify_bt_coptic(
        c_txt,
        g_txt,
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inflector,
        multi_sense_gloss=True,
        semantic_filter_fn=_reject_fn,
    )
    assert ann_rej is None
    assert reason_rej == "semantic_role_swap"


def test_make_faithful_forward_pairs_epoch_serializes_bt_morphemes_with_dropout() -> (
    None
):
    """Epoch builder re-serializes BT morpheme records with epoch dropout."""
    ccl = _empty_ccl()
    ms = (
        _m(0, "ⲡ", "ⲡ", "ART"),
        _m(1, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N"),
        _m(2, "·", "·", "PUNCT"),
    )
    bt_ex = ParallelExample(
        unit_id="bt.0",
        domain_tag="<DOM_BT>",
        coptic_morphemes=ms,
        greek_target="ὁ λέων",
    )
    bt_unit = CopticUnit(
        unit_id="bt.1",
        source_id="bt",
        kind=UnitKind.LOGION,
        book="bt",
        chapter=1,
        verse=1,
        original_text="ⲡ ⲙⲟⲩⲓ ·",
        normalized_text="ⲡ ⲙⲟⲩⲓ ·",
        morphemes=list(ms),
    )

    pairs = make_faithful_forward_pairs_epoch(
        nt_train=[],
        ot_train=[],
        clause_aug=[],
        multiverse_aug=[],
        lex_aug=[],
        bt_pairs=[bt_ex, (bt_unit, "ὁ λέων")],
        ccl_lexicon=ccl,
        native_gloss_hints={"ⲙⲟⲩⲓ|N": "λέων"},
        rng=random.Random(123),
        gloss_drop_p=1.0,
        punct_drop_p=1.0,
    )
    assert len(pairs) == 2
    for p in pairs:
        assert "<DOM_BT>" in p.src_text
        assert "<GLOSS>" not in p.src_text
        assert "<PUNCT>" not in p.src_text


# ---------------------------------------------------------------------------
# 6. Seq2SeqConfig backward compatibility & V6CompatSettings fingerprint
# ---------------------------------------------------------------------------


def test_seq2seq_config_v5_payload_defaults_v6_fields() -> None:
    v5_payload = {
        "vocab_size": 4000,
        "d_model": 256,
        "n_heads": 4,
        "num_encoder_layers": 4,
        "num_decoder_layers": 4,
        "d_ff": 1024,
        "dropout": 0.15,
        "max_len": 256,
        "pad_id": 0,
        "bos_id": 2,
        "eos_id": 3,
    }
    cfg = Seq2SeqConfig.model_validate(v5_payload)
    assert cfg.gloss_dropout_prob == 0.0
    assert cfg.punct_dropout_prob == 0.0
    assert cfg.homograph_safe_gloss is False
    assert cfg.multi_sense_gloss is False
    assert cfg.explicit_morph_cues_v6 is False
    assert cfg.enhanced_unpunctuated_splits is False


def test_v6_compat_fingerprint_detects_blind_split_and_v6_settings_mismatch() -> None:
    base_settings = V6CompatSettings(
        seeds=3,
        epochs=20,
        ft_epochs=8,
        pretrain_epochs=10,
        coverage_loss_weight=0.15,
        align_loss_weight=0.20,
        use_patristic_bt=True,
        use_apop_denoise=True,
        use_v1_draft=False,
        bt_beam_size=2,
        neg_imp_oversample=2.0,
        explicit_morph_cues=True,
        decompose_compounds=True,
        max_len=256,
        vocab_size=6000,
        d_model=256,
        layers=6,
        lm_layers=4,
        exclude_synoptic_thomas=True,
        v6_hygiene=True,
        gloss_dropout_prob=0.25,
        punct_dropout_prob=0.20,
        homograph_safe_gloss=True,
        multi_sense_gloss=True,
        explicit_morph_cues_v6=True,
        enhanced_unpunctuated_splits=True,
        bt_semantic_filter=True,
    )
    common_kwargs = {
        "nt_split_sha256": "a" * 64,
        "blind_split_sha256": "b" * 64,
        "nt_train_unit_ids_sha256": "c" * 64,
        "ot_train_unit_ids_sha256": "d" * 64,
        "excluded_holdout_sha256": "e" * 64,
        "excluded_dev_sha256": "f" * 64,
        "excluded_synoptic_sha256": "0" * 64,
        "ccl_xml_sha256": "1" * 64,
        "tokenizer_sha256": "2" * 64,
        "seq2seq_config_sha256": "3" * 64,
    }
    fp_base = v6_compat_fingerprint(**common_kwargs, settings=base_settings)
    assert len(fp_base) == 64

    # Mismatched blind_split_sha256 changes fingerprint & fails check
    fp_blind = v6_compat_fingerprint(
        **{**common_kwargs, "blind_split_sha256": "9" * 64},
        settings=base_settings,
    )
    assert fp_blind != fp_base
    with pytest.raises(CompatReuseError):
        assert_fingerprint_match(stored=fp_base, current=fp_blind, kind="v6 aux")

    # Mismatched gloss_dropout_prob changes fingerprint & fails check
    alt_gloss = replace(base_settings, gloss_dropout_prob=0.50)
    fp_gloss = v6_compat_fingerprint(**common_kwargs, settings=alt_gloss)
    assert fp_gloss != fp_base
    with pytest.raises(CompatReuseError):
        assert_fingerprint_match(stored=fp_base, current=fp_gloss, kind="v6 aux")

    # Mismatched punct_dropout_prob or bt_semantic_filter also changes fingerprint
    alt_punct = replace(base_settings, punct_dropout_prob=0.0)
    alt_bt = replace(base_settings, bt_semantic_filter=False)
    assert v6_compat_fingerprint(**common_kwargs, settings=alt_punct) != fp_base
    assert v6_compat_fingerprint(**common_kwargs, settings=alt_bt) != fp_base
