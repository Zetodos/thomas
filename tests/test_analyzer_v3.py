# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v3 Sahidic analyzer, quality tiers, beam reranking, and eval gates."""

from __future__ import annotations

import random
from pathlib import Path

from zetodos_thomas.coptic.horner_norm import (
    apply_greek_loan_slot_augmentation,
    apply_horner_noise_to_sentence,
    extract_horner_bound_groups,
)
from zetodos_thomas.coptic.neural_analyzer import (
    SENT_END_TOK,
    SENT_START_TOK,
    CharPosVocab,
    NeuralCopticAnalyzer,
    align_orig_to_morphemes,
    is_known_greek_loan_morpheme,
    normalized_char_edit_distance,
    rerank_beam_candidates,
    train_neural_analyzer,
)
from zetodos_thomas.eval.analyzer_eval import (
    HORNER_NT_DIAGNOSTIC_CASES,
    HornerDiagnosticCase,
    audit_horner_nt_units,
    evaluate_analyzer_detailed,
    evaluate_horner_diagnostic,
)
from zetodos_thomas.ingest.scriptorium_lit import (
    BoundGroupRecord,
    ScriptoriumSentence,
    deduplicate_parallel_sentences,
    parse_tt_bound_group_sentences,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit


def _make_sent(
    doc_id: str,
    groups: list[tuple[str, list[tuple[str, str, str, str | None]]]],
    *,
    corpus: str = "test",
    seg_quality: str = "gold",
    tag_quality: str = "gold",
) -> ScriptoriumSentence:
    recs = tuple(
        BoundGroupRecord(orig_group=og, norm_group=og, morphemes=tuple(ms))
        for og, ms in groups
    )
    return ScriptoriumSentence(
        doc_id=doc_id,
        corpus=corpus,
        source_id="test",
        is_gold_seg=seg_quality in {"gold", "checked"},
        is_gold_tag=tag_quality in {"gold", "checked"},
        seg_quality=seg_quality,
        tag_quality=tag_quality,
        groups=recs,
    )


def test_scriptorium_quality_tiers_and_parallel_dedup() -> None:
    s_auto = _make_sent(
        "lit.work.msA",
        [("ⲙⲛϭⲟⲙ", [("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)])],
        seg_quality="automatic",
        tag_quality="automatic",
    )
    s_checked = _make_sent(
        "lit.work.msB",
        [("ⲙⲛϭⲟⲙ", [("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)])],
        seg_quality="checked",
        tag_quality="checked",
    )
    s_gold = _make_sent(
        "lit.work.msC",
        [("ⲙⲛϭⲟⲙ", [("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)])],
        seg_quality="gold",
        tag_quality="gold",
    )
    s_mixed = _make_sent(
        "lit.work.msD",
        [
            (
                "ⲁϥⲃⲱⲕ",
                [
                    ("ⲁ", "ⲁ", "APST", None),
                    ("ϥ", "ⲛⲧⲟϥ", "PPERS", None),
                    ("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None),
                ],
            )
        ],
        seg_quality="checked",
        tag_quality="automatic",
    )
    assert s_gold.is_strict_gold and s_gold.is_human_verified
    assert s_gold.quality_tier == "gold"
    assert not s_checked.is_strict_gold and s_checked.is_human_verified
    assert s_checked.quality_tier == "checked"
    assert not s_mixed.is_human_verified and s_mixed.quality_tier == "checked_auto"
    assert s_auto.quality_tier == "automatic"

    dedup = deduplicate_parallel_sentences([s_auto, s_checked, s_mixed, s_gold])
    assert len(dedup) == 2
    assert {s.doc_id for s in dedup} == {"lit.work.msC", "lit.work.msD"}

    # parse_tt_bound_group_sentences forwards explicit quality tiers + nested <lang>
    tt = """
<norm_group norm_group="ⲙⲛϭⲟⲙ">
<norm pos="EXIST" lemma="ⲙⲛ" norm="ⲙⲛ">ⲙⲛ</norm>
<norm pos="N" lemma="ϭⲟⲙ" norm="ϭⲟⲙ">ϭⲟⲙ</norm>
</norm_group>
<norm_group norm_group="ⲡⲁⲅⲅⲉⲗⲟⲥ">
<norm pos="ART" lemma="ⲡ" norm="ⲡ">ⲡ</norm>
<norm pos="N" lemma="ⲁⲅⲅⲉⲗⲟⲥ" norm="ⲁⲅⲅⲉⲗⲟⲥ">
<lang lang="Greek">ⲁⲅⲅⲉⲗⲟⲥ</lang>
</norm>
</norm_group>
"""
    parsed = parse_tt_bound_group_sentences(
        tt,
        doc_id="lit.t.1",
        corpus="t",
        source_id="test",
        is_gold_seg=True,
        is_gold_tag=True,
        seg_quality="checked",
        tag_quality="checked",
    )
    assert parsed[0].quality_tier == "checked"
    assert parsed[0].is_human_verified
    assert not parsed[0].is_strict_gold
    assert parsed[0].groups[1].morphemes[1][3] == "Greek"


def test_horner_bound_groups_clean_editorial_delimiters_and_noise() -> None:
    assert extract_horner_bound_groups("ⲁⲩⲱ`ⲉϥⲛⲏⲩ <ⲛⲉ> ⲛⲁⲉⲓ") == [
        "ⲁⲩⲱ",
        "ⲉϥⲛⲏⲩ",
        "ⲛⲉ",
        "ⲛⲁⲉⲓ",
    ]

    # Verify Horner noise produces both single-ⲙ and double-ⲙ EXIST, plus ⲉⲓ->ⲓ
    # and fuses ANEGOPT with following verb frequently.
    rng = random.Random(123)
    saw_single_m = 0
    saw_double_m = 0
    saw_fused_anegopt = 0
    saw_ime = 0
    for _ in range(200):
        ng, _nm = apply_horner_noise_to_sentence(
            ["ⲙⲛϭⲟⲙ", "ⲛⲛⲉⲩ", "ⲉⲓⲙⲉ"],
            [
                (("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)),
                (("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT", None), ("ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", None)),
                (("ⲉⲓⲙⲉ", "ⲉⲓⲙⲉ", "V", None),),
            ],
            rng,
            fuse_prob=0.25,
        )
        if ng[0].startswith("ⲙⲙⲛ"):
            saw_double_m += 1
        elif ng[0].startswith("ⲙⲛ"):
            saw_single_m += 1
        if any(g.startswith("ⲛⲛⲉⲩ") and len(g) > 4 for g in ng):
            saw_fused_anegopt += 1
        if any("ⲓⲙⲉ" in g and "ⲉⲓⲙⲉ" not in g for g in ng):
            saw_ime += 1

    assert saw_single_m > saw_double_m > 10
    assert saw_fused_anegopt >= 40
    assert saw_ime >= 30

    # Verify post-verbal `ⲁⲛ/NEG` NEVER forward-fuses onto the next bound group
    rng2 = random.Random(77)
    for _ in range(100):
        ng2, _ = apply_horner_noise_to_sentence(
            ["ⲁⲛ", "ϩⲁⲗⲁⲧⲉ"],
            [
                (("ⲁⲛ", "ⲁⲛ", "NEG", None),),
                (("ϩⲁⲗⲁⲧⲉ", "ϩⲁⲗⲏⲧ", "N", None),),
            ],
            rng2,
            fuse_prob=0.95,
        )
        assert ng2 == ["ⲁⲛ", "ϩⲁⲗⲁⲧⲉ"]

    # Verify 3-way proclitic fusion produces Horner forms like `ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ`
    rng3 = random.Random(19)
    saw_three_way = False
    for _ in range(100):
        ng3, nm3 = apply_horner_noise_to_sentence(
            ["ⲙⲛⲧ", "ⲟⲩ", "ⲛⲟⲩⲛⲉ"],
            [
                (("ⲙⲛⲧ", "ⲙⲛⲧⲉ", "EXIST", None),),
                (("ⲟⲩ", "ⲛⲧⲟⲟⲩ", "PPERO", None),),
                (("ⲛⲟⲩⲛⲉ", "ⲛⲟⲩⲛⲉ", "N", None),),
            ],
            rng3,
            fuse_prob=0.35,
        )
        if ng3 == ["ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ"] and len(nm3[0]) == 3:
            saw_three_way = True
            break
    assert saw_three_way

    # Verify Greek loan slot augmentation preserves Coptic prefixes, handles
    # lang=None Greek-script NPROPs, and leaves native words untouched
    g_out, m_out = apply_greek_loan_slot_augmentation(
        ["ⲡⲁⲅⲅⲉⲗⲟⲥ", "ϩⲛⲧⲁⲛⲧⲓⲟⲭⲓⲁ", "ⲡⲣⲱⲙⲉ"],
        [
            (("ⲡ", "ⲡ", "ART", None), ("ⲁⲅⲅⲉⲗⲟⲥ", "ⲁⲅⲅⲉⲗⲟⲥ", "N", "Greek")),
            (
                ("ϩⲛ", "ϩⲛ", "PREP", None),
                ("ⲧ", "ⲡ", "ART", None),
                ("ⲁⲛⲧⲓⲟⲭⲓⲁ", "ⲁⲛⲧⲓⲟⲭⲓⲁ", "NPROP", None),
            ),
            (("ⲡ", "ⲡ", "ART", None), ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None)),
        ],
        random.Random(9),
        greek_nouns=["ⲁⲥⲡⲁⲥⲙⲟⲥ"],
        greek_nprops=["ⲉⲫⲉⲥⲟⲥ"],
        sub_prob=1.0,
    )
    assert g_out == ["ⲡⲁⲥⲡⲁⲥⲙⲟⲥ", "ϩⲛⲧⲉⲫⲉⲥⲟⲥ", "ⲡⲣⲱⲙⲉ"]
    assert m_out[0] == (("ⲡ", "ⲡ", "ART", None), ("ⲁⲥⲡⲁⲥⲙⲟⲥ", "ⲁⲥⲡⲁⲥⲙⲟⲥ", "N", "Greek"))
    assert m_out[1][2] == ("ⲉⲫⲉⲥⲟⲥ", "ⲉⲫⲉⲥⲟⲥ", "NPROP", "Greek")
    assert m_out[2][1] == ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", None)


def test_char_pos_vocab_sentence_boundaries_and_legacy_compat() -> None:
    sent = _make_sent(
        "d1",
        [
            ("ⲙⲛϭⲟⲙ", [("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)]),
            ("ⲙⲙⲟϥ", [("ⲙⲙⲟ", "ⲛ", "PREP", None), ("ϥ", "ⲛⲧⲟϥ", "PPERO", None)]),
            ("ⲉⲃⲱⲕ", [("ⲉ", "ⲉ", "PREP", None), ("ⲃⲱⲕ", "ⲃⲱⲕ", "V", None)]),
        ],
    )
    vocab = CharPosVocab.build_from_sentences([sent], min_char_freq=1)
    assert vocab.sent_start_id is not None
    assert vocab.sent_end_id is not None

    # Radius=1: group 0 sees <S> not </S>; group 1 sees both; group 2 sees </S> not <S>
    groups = ["ⲙⲛϭⲟⲙ", "ⲙⲙⲟϥ", "ⲉⲃⲱⲕ", "ⲉⲃⲟⲗ"]
    w0 = vocab.encode_window(groups, 0, ctx_radius=1)
    w1 = vocab.encode_window(groups, 1, ctx_radius=1)
    w2 = vocab.encode_window(groups, 2, ctx_radius=1)
    w3 = vocab.encode_window(groups, 3, ctx_radius=1)
    assert vocab.sent_start_id in w0 and vocab.sent_end_id not in w0
    assert vocab.sent_start_id in w1 and vocab.sent_end_id not in w1
    assert vocab.sent_start_id not in w2 and vocab.sent_end_id in w2
    assert vocab.sent_start_id not in w3 and vocab.sent_end_id in w3

    # Legacy vocab without <S>/</S> still encodes identically without crashing
    legacy_tokens = [t for t in vocab.itos if t not in {SENT_START_TOK, SENT_END_TOK}]
    legacy = CharPosVocab(legacy_tokens)
    assert legacy.sent_start_id is None and legacy.sent_end_id is None
    lw0 = legacy.encode_window(groups, 0, ctx_radius=1)
    assert lw0[0] == legacy.bos_id and lw0[-1] == legacy.eos_id


def test_align_orig_to_morphemes_conserves_every_character() -> None:
    cases = [
        ("ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ", ["ⲙⲛⲧ", "ⲟⲩ", "ⲛⲟⲩⲛⲉ"]),
        ("ⲛⲛⲉⲩⲓⲙⲉ", ["ⲛⲛⲉ", "ⲩ", "ⲉⲓⲙⲉ"]),
        ("ⲛⲙⲡⲕⲉⲥⲉⲉⲡⲉ", ["ⲙⲛ", "ⲡ", "ⲕⲉ", "ⲥⲉⲉⲡⲉ"]),
        ("ⲙⲛⲧⲉⲣⲟ", ["ⲙⲛⲧⲣⲣⲟ"]),
        ("ⲁϥⲃⲱⲕ", ["ⲁ", "ϥ", "ⲃⲱⲕ"]),
    ]
    for raw_g, norms in cases:
        slices = align_orig_to_morphemes(raw_g, norms)
        assert len(slices) == len(norms)
        assert "".join(slices) == raw_g
    assert align_orig_to_morphemes("ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ", ["ⲙⲛⲧ", "ⲟⲩ", "ⲛⲟⲩⲛⲉ"]) == [
        "ⲙⲙⲛⲧ",
        "ⲟⲩ",
        "ⲛⲟⲩⲛⲉ",
    ]
    assert align_orig_to_morphemes("ⲛⲛⲉⲩⲓⲙⲉ", ["ⲛⲛⲉ", "ⲩ", "ⲉⲓⲙⲉ"]) == [
        "ⲛⲛⲉ",
        "ⲩ",
        "ⲓⲙⲉ",
    ]


def test_beam_reranker_protects_char_conservation_and_greek_loanwords() -> None:
    known = frozenset(
        {"ασπασμος", "σκανδαλον", "αψυχον", "ενεργεω", "ευαγγελιζω", "εφεσος"}
    )
    assert is_known_greek_loan_morpheme("ⲁⲥⲡⲁⲥⲙⲟⲥ", known)
    assert is_known_greek_loan_morpheme("ⲉⲛⲉⲣⲅⲉⲓ", known)
    assert is_known_greek_loan_morpheme("ⲉⲩⲁⲅⲅⲉⲗⲓⲍⲉ", known)
    assert not is_known_greek_loan_morpheme("ⲥⲡⲁⲥⲙⲟⲥ", known)
    assert not is_known_greek_loan_morpheme("ϣⲁϫⲉ", known)
    assert normalized_char_edit_distance("ⲛⲛⲉⲩⲓⲙⲉ", "ⲛⲛⲉⲩⲉⲓⲙⲉ") == 0

    # Loanword boundary rerank: intact `ⲡ + ⲁⲥⲡⲁⲥⲙⲟⲥ` beats broken `ⲡⲁ + ⲥⲡⲁⲥⲙⲟⲥ`
    best = rerank_beam_candidates(
        "ⲡⲁⲥⲡⲁⲥⲙⲟⲥ",
        [
            (-1.2, [("ⲡⲁ", "ⲡⲁ", "PPOS"), ("ⲥⲡⲁⲥⲙⲟⲥ", "ⲥⲡⲁⲥⲙⲟⲥ", "N")]),
            (-2.1, [("ⲡ", "ⲡ", "ART"), ("ⲁⲥⲡⲁⲥⲙⲟⲥ", "ⲁⲥⲡⲁⲥⲙⲟⲥ", "N")]),
        ],
        known_greek_bare_words=known,
    )
    assert best == [("ⲡ", "ⲡ", "ART"), ("ⲁⲥⲡⲁⲥⲙⲟⲥ", "ⲁⲥⲡⲁⲥⲙⲟⲥ", "N")]

    # Loanword boundary rerank: `ⲛ + ⲛⲉ + ⲥⲕⲁⲛⲇⲁⲗⲟⲛ` beats `ⲛ + ⲛⲉⲥ + ⲕⲁⲛⲇⲁⲗⲟⲛ`
    best2 = rerank_beam_candidates(
        "ⲛⲛⲉⲥⲕⲁⲛⲇⲁⲗⲟⲛ",
        [
            (
                -1.0,
                [
                    ("ⲛ", "ⲛ", "PREP"),
                    ("ⲛⲉⲥ", "ⲡⲉⲥ", "PPOS"),
                    ("ⲕⲁⲛⲇⲁⲗⲟⲛ", "ⲕⲁⲛⲇⲁⲗⲟⲛ", "N"),
                ],
            ),
            (
                -2.4,
                [
                    ("ⲛ", "ⲛ", "PREP"),
                    ("ⲛⲉ", "ⲡ", "ART"),
                    ("ⲥⲕⲁⲛⲇⲁⲗⲟⲛ", "ⲥⲕⲁⲛⲇⲁⲗⲟⲛ", "N"),
                ],
            ),
        ],
        known_greek_bare_words=known,
    )
    assert best2[2][0] == "ⲥⲕⲁⲛⲇⲁⲗⲟⲛ"

    # Character conservation: faithful parse beats dropped-character hallucination
    best3 = rerank_beam_candidates(
        "ⲉϫⲛⲡⲉⲧⲣⲁ",
        [
            (-1.0, [("ⲉϫⲛ", "ⲉϫⲛ", "PREP"), ("ⲡ", "ⲡ", "ART")]),
            (-1.8, [("ⲉϫⲛ", "ⲉϫⲛ", "PREP"), ("ⲡⲉⲧⲣⲁ", "ⲡⲉⲧⲣⲁ", "N")]),
        ],
    )
    assert best3 == [("ⲉϫⲛ", "ⲉϫⲛ", "PREP"), ("ⲡⲉⲧⲣⲁ", "ⲡⲉⲧⲣⲁ", "N")]

    # Guard: valid 4-char Greek verb `ⲛⲟⲉⲓ` (`νοέω`) after `ⲥⲉ` is NEVER distorted
    # into `ⲥ + ⲉⲛⲟⲉⲓ` (`ἐννοέω`)!
    known_short = known | {"νοεω", "εννοεω", "νους", "ανους"}
    best4 = rerank_beam_candidates(
        "ⲥⲉⲛⲟⲉⲓ",
        [
            (-1.0, [("ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERS"), ("ⲛⲟⲉⲓ", "ⲛⲟⲉⲓ", "V")]),
            (-1.5, [("ⲥ", "ⲛⲧⲟⲥ", "PPERS"), ("ⲉⲛⲟⲉⲓ", "ⲉⲛⲟⲉⲓ", "V")]),
        ],
        known_greek_bare_words=known_short,
    )
    assert best4 == [("ⲥⲉ", "ⲛⲧⲟⲟⲩ", "PPERS"), ("ⲛⲟⲉⲓ", "ⲛⲟⲉⲓ", "V")]

    # Guard: 5-char intact Greek loanword `ⲁⲥⲕⲟⲥ` beats broken `ⲁ + ⲥ + ⲕⲟⲥ`
    best5 = rerank_beam_candidates(
        "ⲉⲁⲥⲕⲟⲥ",
        [
            (
                -1.0,
                [
                    ("ⲉ", "ⲉⲣⲉ", "CCIRC"),
                    ("ⲁ", "ⲁ", "APST"),
                    ("ⲥ", "ⲛⲧⲟⲥ", "PPERS"),
                    ("ⲕⲟⲥ", "ⲕⲟⲥ", "V"),
                ],
            ),
            (-1.8, [("ⲉ", "ⲉ", "PREP"), ("ⲁⲥⲕⲟⲥ", "ⲁⲥⲕⲟⲥ", "N")]),
        ],
        known_greek_bare_words=known | {"ασκος"},
    )
    assert best5 == [("ⲉ", "ⲉ", "PREP"), ("ⲁⲥⲕⲟⲥ", "ⲁⲥⲕⲟⲥ", "N")]


def test_two_stage_smoke_train_save_load_and_eval_gates(tmp_path: Path) -> None:
    s1 = _make_sent(
        "gold.1",
        [
            ("ⲙⲛϭⲟⲙ", [("ⲙⲛ", "ⲙⲛ", "EXIST", None), ("ϭⲟⲙ", "ϭⲟⲙ", "N", None)]),
            (
                "ⲛⲛⲉⲩⲓⲙⲉ",
                [
                    ("ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT", None),
                    ("ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS", None),
                    ("ⲉⲓⲙⲉ", "ⲉⲓⲙⲉ", "V", None),
                ],
            ),
        ],
        seg_quality="gold",
        tag_quality="gold",
    )
    s2 = _make_sent(
        "auto.1",
        [
            (
                "ⲡⲁⲥⲡⲁⲥⲙⲟⲥ",
                [("ⲡ", "ⲡ", "ART", None), ("ⲁⲥⲡⲁⲥⲙⲟⲥ", "ⲁⲥⲡⲁⲥⲙⲟⲥ", "N", "Greek")],
            ),
        ],
        seg_quality="automatic",
        tag_quality="automatic",
    )
    out_dir = tmp_path / "an_v3"
    known = frozenset({"ασπασμος"})
    _an, metrics = train_neural_analyzer(
        train_sentences=[s1, s2],
        val_sentences=[s1],
        out_dir=out_dir,
        device="cpu",
        epochs=1,
        stage2_polish_epochs=1,
        batch_size=4,
        d_model=32,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        ctx_radius=2,
        max_src_len=64,
        horner_noise_prob=0.0,
        known_greek_bare_words=known,
        seed=7,
    )
    assert (out_dir / "greek_loan_vocab.json").is_file()
    assert metrics.bound_group_count == 2

    reloaded = NeuralCopticAnalyzer.load(out_dir, device="cpu")
    assert reloaded.known_greek_bare_words == known

    # Verify log-prob ensemble loading & decoding works cleanly
    ens = NeuralCopticAnalyzer.load_ensemble([out_dir, out_dir], device="cpu")
    assert len(ens.extra_models) == 1
    ens_rep = evaluate_analyzer_detailed(ens, [s1], beam_size=2)
    assert ens_rep.bound_group_count == 2

    rep = evaluate_analyzer_detailed(reloaded, [s1], beam_size=2)
    assert rep.bound_group_count == 2
    assert set(rep.class_metrics) == {"NEG", "EXIST", "PRON", "VERB", "NOUN", "NUM"}
    assert rep.class_metrics["EXIST"].count == 1
    assert rep.class_metrics["NEG"].count == 1
    assert "composite_gate_score" in rep.to_dict()

    # Verify Horner diagnostic harness runs cleanly
    assert len(HORNER_NT_DIAGNOSTIC_CASES) == 18
    diag = evaluate_horner_diagnostic(
        reloaded,
        cases=(
            HornerDiagnosticCase(
                case_id="smoke",
                unit_id="test.1",
                raw_text="ⲙⲛ̅ϭⲟⲙ",
                raw_group="ⲙⲛϭⲟⲙ",
                occurrence=0,
                required_norm_pos=(("ⲙⲛ", "EXIST"), ("ϭⲟⲙ", "N")),
            ),
        ),
        beam_size=2,
    )
    assert diag.total == 1

    # Verify analyze_units preserves orig strings
    u = CopticUnit(
        unit_id="test.1",
        source_id="test",
        book="test",
        chapter=1,
        verse=1,
        original_text="ⲙⲛ̅ϭⲟⲙ",
        normalized_text="ⲙⲛϭⲟⲙ",
        morphemes=[],
    )
    analyzed_units = reloaded.analyze_units([u], beam_size=2)
    assert len(analyzed_units) == 1
    assert analyzed_units[0].morphemes
    assert all(m.orig for m in analyzed_units[0].morphemes)


def test_audit_horner_nt_units_detects_all_four_error_classes() -> None:
    bad_unit = CopticUnit(
        unit_id="test.bad.1",
        source_id="horner",
        book="test",
        chapter=1,
        verse=1,
        original_text="ⲛⲛⲉⲩⲓⲙⲉ ⲙⲛϭⲟⲙ ⲡⲁⲥⲡⲁⲥⲙⲟⲥ",
        normalized_text="ⲛ ⲛⲉⲩ ⲓⲙⲉ ⲙⲛ ϭⲟⲙ ⲡⲁ ⲥⲡⲁⲥⲙⲟⲥ",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲛ", lemma="ⲛ", pos="PREP"),
            CopticMorpheme(group_seq=0, norm="ⲛⲉⲩ", lemma="ⲡⲉⲩ", pos="PPOS"),
            CopticMorpheme(group_seq=0, norm="ⲓⲙⲉ", lemma="ⲓⲙⲉ", pos="N"),
            CopticMorpheme(group_seq=1, norm="ⲙⲛ", lemma="ⲙⲛ", pos="PREP"),
            CopticMorpheme(group_seq=1, norm="ϭⲟⲙ", lemma="ϭⲟⲙ", pos="N"),
            CopticMorpheme(group_seq=2, norm="ⲡⲁ", lemma="ⲡⲁ", pos="PPOS"),
            CopticMorpheme(group_seq=2, norm="ⲥⲡⲁⲥⲙⲟⲥ", lemma="ⲥⲡⲁⲥⲙⲟⲥ", pos="N"),
        ],
    )
    clean_unit = CopticUnit(
        unit_id="test.clean.1",
        source_id="horner",
        book="test",
        chapter=1,
        verse=2,
        original_text="ⲛⲛⲉⲩⲓⲙⲉ ⲙⲛϭⲟⲙ ⲡⲁⲥⲡⲁⲥⲙⲟⲥ",
        normalized_text="ⲛⲛⲉ ⲩ ⲉⲓⲙⲉ ⲙⲛ ϭⲟⲙ ⲡ ⲁⲥⲡⲁⲥⲙⲟⲥ",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲛⲛⲉ", lemma="ⲛⲛⲉ", pos="ANEGOPT"),
            CopticMorpheme(group_seq=0, norm="ⲩ", lemma="ⲛⲧⲟⲟⲩ", pos="PPERS"),
            CopticMorpheme(group_seq=0, norm="ⲉⲓⲙⲉ", lemma="ⲉⲓⲙⲉ", pos="V"),
            CopticMorpheme(group_seq=1, norm="ⲙⲛ", lemma="ⲙⲛ", pos="EXIST"),
            CopticMorpheme(group_seq=1, norm="ϭⲟⲙ", lemma="ϭⲟⲙ", pos="N"),
            CopticMorpheme(group_seq=2, norm="ⲡ", lemma="ⲡ", pos="ART"),
            CopticMorpheme(group_seq=2, norm="ⲁⲥⲡⲁⲥⲙⲟⲥ", lemma="ⲁⲥⲡⲁⲥⲙⲟⲥ", pos="N"),
        ],
    )
    known = frozenset({"ασπασμος"})
    bad_rep = audit_horner_nt_units([bad_unit], known_greek_bare_words=known)
    assert bad_rep.misparsed_anegopt == 1
    assert bad_rep.mistagged_exist == 1
    assert bad_rep.unnormalized_horner_ei == 1
    assert bad_rep.broken_loanword_boundaries == 1

    clean_rep = audit_horner_nt_units([clean_unit], known_greek_bare_words=known)
    assert clean_rep.misparsed_anegopt == 0
    assert clean_rep.mistagged_exist == 0
    assert clean_rep.unnormalized_horner_ei == 0
    assert clean_rep.broken_loanword_boundaries == 0
