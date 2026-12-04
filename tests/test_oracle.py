# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 1A candidate oracle, error attribution, and trace JSONL."""

from __future__ import annotations

from pathlib import Path

from zetodos_thomas.align.lemma_aligner import LexicalCandidate, LexicalTranslationModel
from zetodos_thomas.eval.benchmark import _AttestedGreekLemmatiser
from zetodos_thomas.eval.oracle import (
    ERROR_BUCKETS,
    audit_thomas_proper_names,
    compute_error_attribution_nt,
    compute_error_attribution_poxy_convergent,
    compute_feature_deltas,
    evaluate_nt_oracle,
    evaluate_poxy_oracle,
    load_unit_traces_jsonl,
    save_unit_traces_jsonl,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import (
    CopticAnalyzer,
    _TrainedCopticTables,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.decoder_v2 import RerankWeights
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap, FragmentClauseSpan
from zetodos_thomas.schemas.fragment import (
    FragmentCorpus,
    FragmentTranscription,
    FragmentWord,
)
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)


def _mini_inflector() -> GreekInflector:
    return GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "εἶπεν": [("λέγω", "V-:3AAI-S--", -0.1)],
            "λέγει": [("λέγω", "V-:3PAI-S--", -0.1)],
            "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", -0.1)],
            "Ἰησοῦ": [("Ἰησοῦς", "N-:----GSM-", -0.1)],
            "λόγος": [("λόγος", "N-:----NSM-", -0.1)],
            "λόγον": [("λόγος", "N-:----ASM-", -0.1)],
            "κόσμος": [("κόσμος", "N-:----NSM-", -0.1)],
            "κόσμον": [("κόσμος", "N-:----ASM-", -0.1)],
            "πατήρ": [("πατήρ", "N-:----NSM-", -0.1)],
            "υἱός": [("υἱός", "N-:----NSM-", -0.1)],
            "φῶς": [("φῶς", "N-:----NSN-", -0.1)],
            "ζωή": [("ζωή", "N-:----NSF-", -0.1)],
            "οἶκος": [("οἶκος", "N-:----NSM-", -0.1)],
            "βασιλεία": [("βασιλεία", "N-:----NSF-", -0.1)],
            "λίθος": [("λίθος", "N-:----NSM-", -0.1)],
            "ξύλον": [("ξύλον", "N-:----NSN-", -0.1)],
            "εὑρήσει": [("εὑρίσκω", "V-:3FAI-S--", -0.1)],
            "ὁ": [("ὁ", "RA:----NSM-", -0.1)],
            "καί": [("καί", "C-:--------", -0.1)],
        },
        known_lemmas={
            "λέγω": ("λέγω", "V-"),
            "Ἰησοῦς": ("Ἰησοῦς", "N-"),
            "λόγος": ("λόγος", "N-"),
            "κόσμος": ("κόσμος", "N-"),
            "πατήρ": ("πατήρ", "N-"),
            "υἱός": ("υἱός", "N-"),
            "φῶς": ("φῶς", "N-"),
            "ζωή": ("ζωή", "N-"),
            "οἶκος": ("οἶκος", "N-"),
            "βασιλεία": ("βασιλεία", "N-"),
            "λίθος": ("λίθος", "N-"),
            "ξύλον": ("ξύλον", "N-"),
            "εὑρίσκω": ("εὑρίσκω", "V-"),
        },
    )


def _make_greek_unit(
    unit_id: str,
    tokens_spec: list[tuple[str, str, str, str]],
) -> GreekUnit:
    toks = [
        GreekToken(
            id=f"{unit_id}.{idx}",
            unit_id=unit_id,
            seq=idx,
            surface=surf,
            normalized=surf,
            lemma=lem,
            morph=GreekMorphFeatures.from_morphgnt(pos, parse),
        )
        for idx, (surf, lem, pos, parse) in enumerate(tokens_spec)
    ]
    txt = " ".join(s for s, _, _, _ in tokens_spec)
    return GreekUnit(
        unit_id=unit_id,
        source_id="morphgnt-sblgnt",
        book="john",
        chapter=3,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        tokens=toks,
    )


def _make_coptic_unit(
    unit_id: str,
    morphs_spec: list[tuple[int, str, str, str]],
    *,
    source_id: str = "copsahhorner",
    original_text: str | None = None,
) -> CopticUnit:
    ms = [
        CopticMorpheme(
            seq=idx,
            group_seq=g_seq,
            norm=norm,
            lemma=lem,
            pos=pos,
        )
        for idx, (g_seq, norm, lem, pos) in enumerate(morphs_spec)
    ]
    txt = original_text if original_text is not None else " ".join(m.norm for m in ms)
    return CopticUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=3,
        verse=1,
        original_text=txt,
        normalized_text=" ".join(m.norm for m in ms),
        morphemes=ms,
    )


def test_jsonl_trace_roundtrip(tmp_path: Path) -> None:
    traces = [
        UnitTrace(
            unit_id="john.3.1",
            model_id="model-v5",
            coptic_text="ⲡ ϣⲁϫⲉ",
            selected_text="ὁ λόγος",
            chunks=[
                ChunkTrace(
                    unit_id="john.3.1",
                    chunk_idx=0,
                    coptic_seqs=[0, 1],
                    coptic_text="ⲡ ϣⲁϫⲉ",
                    selected_text="ὁ λόγος",
                    selected_stage="pass2",
                    stage_winners={"pass1": "ὁ κόσμος", "pass2": "ὁ λόγος"},
                    hard_loan_labels=["λόγος"],
                    candidates=[
                        ScoredCandidate(
                            text="ὁ κόσμος",
                            token_ids=[1, 5, 9, 2],
                            stage="pass1",
                            features={"fwd_n": -0.4, "rev_n": -0.9, "bip_bonus": 0.5},
                            total_score=-0.4,
                        ),
                        ScoredCandidate(
                            text="ὁ λόγος",
                            token_ids=[1, 5, 11, 2],
                            stage="pass2",
                            features={"fwd_n": -0.5, "rev_n": -0.6, "bip_bonus": 1.0},
                            total_score=-0.1,
                        ),
                    ],
                )
            ],
        ),
        UnitTrace(
            unit_id="thomas.3",
            model_id="model-v5",
            coptic_text="ⲡ ⲱⲛⲉ ⲡ ϣⲉ",
            selected_text="λίθος ξύλον",
            chunks=[
                ChunkTrace(
                    unit_id="thomas.3",
                    chunk_idx=0,
                    coptic_seqs=[0, 1],
                    coptic_text="ⲡ ⲱⲛⲉ",
                    selected_text="λίθος",
                    selected_stage="pass1",
                    stage_winners={"pass1": "λίθος"},
                    candidates=[
                        ScoredCandidate(text="λίθος", stage="pass1", total_score=-0.2)
                    ],
                ),
                ChunkTrace(
                    unit_id="thomas.3",
                    chunk_idx=1,
                    coptic_seqs=[2, 3],
                    coptic_text="ⲡ ϣⲉ",
                    selected_text="ξύλον",
                    selected_stage="pass1",
                    stage_winners={"pass1": "ξύλον"},
                    candidates=[
                        ScoredCandidate(text="ξύλον", stage="pass1", total_score=-0.3)
                    ],
                ),
            ],
        ),
    ]
    out_p = tmp_path / "traces.jsonl"
    save_unit_traces_jsonl(traces, out_p)
    reloaded = load_unit_traces_jsonl(out_p)
    assert reloaded == traces


def test_nt_oracle_ge_selected_and_stage_monotonicity() -> None:
    inf = _mini_inflector()
    weights = RerankWeights(
        w_fwd=1.0,
        w_rev=0.65,
        w_lm=0.08,
        w_bipartite_cov=1.2,
        w_agree=0.55,
    )

    c_u1 = _make_coptic_unit(
        "john.3.1", [(0, "ⲡ", "ⲡ", "ART"), (0, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N")]
    )
    g_u1 = _make_greek_unit(
        "john.3.1",
        [
            ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
            ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
            ("λόγον", "λόγος", "N-", "----ASM-"),
        ],
    )
    # Selected misses λόγον; pass1 has λόγος; pass2 has exact λόγον
    tr1 = UnitTrace(
        unit_id="john.3.1",
        coptic_text=c_u1.normalized_text,
        selected_text="εἶπεν Ἰησοῦς κόσμον",
        chunks=[
            ChunkTrace(
                unit_id="john.3.1",
                chunk_idx=0,
                coptic_seqs=[0, 1],
                selected_text="εἶπεν Ἰησοῦς κόσμον",
                selected_stage="pass1",
                stage_winners={"pass1": "εἶπεν Ἰησοῦς κόσμον"},
                candidates=[
                    ScoredCandidate(
                        text="εἶπεν Ἰησοῦς κόσμον",
                        stage="pass1",
                        features={
                            "fwd_n": -0.30,
                            "rev_n": -0.50,
                            "bip_bonus": 0.66,
                            "agree_pen": 0.0,
                        },
                        total_score=0.17,
                    ),
                    ScoredCandidate(
                        text="εἶπεν Ἰησοῦς λόγος",
                        stage="pass1",
                        features={
                            "fwd_n": -0.45,
                            "rev_n": -0.40,
                            "bip_bonus": 1.00,
                            "agree_pen": 0.5,
                        },
                        total_score=0.11,
                    ),
                    ScoredCandidate(
                        text="εἶπεν Ἰησοῦς λόγον",
                        stage="pass2",
                        features={
                            "fwd_n": -0.55,
                            "rev_n": -0.35,
                            "bip_bonus": 1.00,
                            "agree_pen": 0.0,
                        },
                        total_score=0.15,
                    ),
                ],
            )
        ],
    )

    # Multi-chunk unit 2: chunk 0 improves in pass2b, chunk 1 improves in pass3_agree
    c_u2 = _make_coptic_unit(
        "john.3.2",
        [
            (0, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N"),
            (1, "ⲱⲛϩ", "ⲱⲛϩ", "N"),
        ],
    )
    g_u2 = _make_greek_unit(
        "john.3.2",
        [
            ("φῶς", "φῶς", "N-", "----NSN-"),
            ("ζωή", "ζωή", "N-", "----NSF-"),
        ],
    )
    tr2 = UnitTrace(
        unit_id="john.3.2",
        coptic_text=c_u2.normalized_text,
        selected_text="οἶκος βασιλεία",
        chunks=[
            ChunkTrace(
                unit_id="john.3.2",
                chunk_idx=0,
                coptic_seqs=[0],
                selected_text="οἶκος",
                selected_stage="pass1",
                stage_winners={"pass1": "οἶκος"},
                candidates=[
                    ScoredCandidate(
                        text="οἶκος",
                        stage="pass1",
                        features={"fwd_n": -0.2, "rev_n": -0.8},
                        total_score=-0.72,
                    ),
                    ScoredCandidate(
                        text="φῶς",
                        stage="pass2b",
                        features={"fwd_n": -0.4, "rev_n": -0.6},
                        total_score=-0.79,
                    ),
                ],
            ),
            ChunkTrace(
                unit_id="john.3.2",
                chunk_idx=1,
                coptic_seqs=[1],
                selected_text="βασιλεία",
                selected_stage="pass1",
                stage_winners={"pass1": "βασιλεία"},
                candidates=[
                    ScoredCandidate(
                        text="βασιλεία",
                        stage="pass1",
                        features={"fwd_n": -0.2, "rev_n": -0.8},
                        total_score=-0.72,
                    ),
                    ScoredCandidate(
                        text="ζωή",
                        stage="pass3_agree",
                        features={"fwd_n": -0.35, "rev_n": -0.65},
                        total_score=-0.77,
                    ),
                ],
            ),
        ],
    )

    stages, feat_summary, oracle_info = evaluate_nt_oracle(
        unit_traces=[tr1, tr2],
        coptic_units={"john.3.1": c_u1, "john.3.2": c_u2},
        greek_units={"john.3.1": g_u1, "john.3.2": g_u2},
        selected_generated=None,
        inflector=inf,
        weights=weights,
        split_name="test_nt",
    )
    by_st = {m.stage: m for m in stages}

    # Strict oracle >= selected on all_stages across every metric
    assert (
        by_st["all_stages"].ordered_content_lemma_f1
        >= by_st["selected"].ordered_content_lemma_f1
    )
    assert (
        by_st["all_stages"].per_metric_ordered_surface_f1
        >= by_st["selected"].ordered_inflected_surface_f1
    )
    assert by_st["all_stages"].per_metric_chrf_pp >= by_st["selected"].chrf_pp
    assert (
        by_st["all_stages"].per_metric_content_lemma_f1
        >= by_st["selected"].content_lemma_f1
    )

    # Monotonic stage progression
    assert (
        by_st["pass1"].ordered_content_lemma_f1
        <= by_st["pass1+pass2"].ordered_content_lemma_f1
        <= by_st["pass1+pass2+pass2b"].ordered_content_lemma_f1
        <= by_st["all_stages"].ordered_content_lemma_f1
    )
    assert by_st["all_stages"].ordered_content_lemma_f1 == 1.0
    assert by_st["all_stages"].selection_gap_ordered_lemma_f1 == round(
        by_st["all_stages"].ordered_content_lemma_f1
        - by_st["selected"].ordered_content_lemma_f1,
        4,
    )

    # Feature delta table should detect fwd_n hurting the oracle and rev_n helping
    assert feat_summary.gap_pair_count == 3
    rows_by_f = {r.feature: r for r in feat_summary.rows}
    assert rows_by_f["fwd_n"].weighted_score_delta < 0.0
    assert rows_by_f["rev_n"].weighted_score_delta > 0.0
    assert oracle_info["john.3.1"]["oracle_f1"] == 1.0


def test_poxy_oracle_ge_selected_multichunk() -> None:
    inf = _mini_inflector()
    lemmatiser = _AttestedGreekLemmatiser(
        exact_map={
            "λιθοσ": ("λίθος", "N-"),
            "ξυλον": ("ξύλον", "N-"),
            "ευρησει": ("εὑρίσκω", "V-"),
        },
        ita_map={
            "λιθοσ": ("λίθος", "N-"),
            "ξυλον": ("ξύλον", "N-"),
            "ευρισι": ("εὑρίσκω", "V-"),
        },
        inflector=inf,
    )
    frag = FragmentCorpus(
        id="test-frags",
        title="Test P.Oxy.",
        transcriptions=[
            FragmentTranscription(
                id="poxy-1-dclp",
                manuscript_id="P.Oxy. 1",
                tm_id="62838",
                source_id="poxy-1-dclp",
                lines=[],
                words=[
                    FragmentWord(
                        word_index=0,
                        line_id="l1",
                        surviving_text="λίθος",
                        full_editorial_word="λίθος",
                        has_unclear=False,
                    ),
                    FragmentWord(
                        word_index=1,
                        line_id="l1",
                        surviving_text="ξύλον",
                        full_editorial_word="ξύλον",
                        has_unclear=False,
                    ),
                    FragmentWord(
                        word_index=2,
                        line_id="l1",
                        surviving_text="εὑρήσει",
                        full_editorial_word="εὑρήσει",
                        has_unclear=False,
                    ),
                ],
            )
        ],
    )
    cmap = FragmentClauseMap(
        id="test-map",
        spans=[
            FragmentClauseSpan(
                span_id="thomas.77.test.a",
                unit_id="thomas.77",
                transcription_id="poxy-1-dclp",
                coptic_start=0,
                coptic_end=4,
                frag_word_start=0,
                frag_word_end=3,
                divergent_witness=False,
            )
        ],
    )
    c_u = _make_coptic_unit(
        "thomas.77",
        [
            (0, "ⲱⲛⲉ", "ⲱⲛⲉ", "N"),
            (1, "ϣⲉ", "ϣⲉ", "N"),
            (2, "ϩⲉ", "ϩⲉ", "V"),
            (3, "ⲡ", "ⲡ", "ART"),
        ],
        source_id="dilley-thomas",
    )
    tr = UnitTrace(
        unit_id="thomas.77",
        coptic_text=c_u.normalized_text,
        selected_text="οἶκος κόσμος",
        chunks=[
            ChunkTrace(
                unit_id="thomas.77",
                chunk_idx=0,
                coptic_seqs=[0, 1],
                selected_text="οἶκος",
                selected_stage="pass1",
                stage_winners={"pass1": "οἶκος"},
                candidates=[
                    ScoredCandidate(text="οἶκος", stage="pass1", total_score=-0.4),
                    ScoredCandidate(
                        text="λίθος ξύλον", stage="pass2", total_score=-0.5
                    ),
                ],
            ),
            ChunkTrace(
                unit_id="thomas.77",
                chunk_idx=1,
                coptic_seqs=[2, 3],
                selected_text="κόσμος",
                selected_stage="pass1",
                stage_winners={"pass1": "κόσμος"},
                candidates=[
                    ScoredCandidate(text="κόσμος", stage="pass1", total_score=-0.4),
                    ScoredCandidate(
                        text="εὑρήσει", stage="pass3_agree", total_score=-0.5
                    ),
                ],
            ),
        ],
    )

    stages_by_stratum, _poxy_feats = evaluate_poxy_oracle(
        clause_map=cmap,
        frag_corpus=frag,
        thomas_units={"thomas.77": c_u},
        thomas_traces={"thomas.77": tr},
        selected_generated=None,
        lemmatiser=lemmatiser,
        inflector=inf,
    )
    conv = {m.stage: m for m in stages_by_stratum["convergent"]}
    assert (
        conv["all_stages"].surviving_only_ordered_content_lemma_f1
        >= conv["selected"].surviving_only_ordered_content_lemma_f1
    )
    assert conv["all_stages"].surviving_only_ordered_content_lemma_f1 == 1.0
    assert (
        conv["all_stages"].per_metric_clear_char_f1_itacism
        >= conv["selected"].clear_surviving_char_f1_itacism
    )
    assert (
        conv["pass1"].surviving_only_ordered_content_lemma_f1
        <= conv["pass1+pass2"].surviving_only_ordered_content_lemma_f1
        <= conv["all_stages"].surviving_only_ordered_content_lemma_f1
    )


def test_five_bucket_attribution_sums_to_100_percent_all_buckets() -> None:
    """Exercise all 5 mutually exclusive error buckets and verify exact 100% sum."""
    inf = _mini_inflector()
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})

    # Build minimal LexicalTranslationModel:
    # - ϣⲁϫⲉ|N -> λόγος (used for Bucket 3: pruned_or_unproposed_in_search)
    # - ⲟⲩⲟⲉⲓⲛ|N -> φῶς (used for Bucket 1: CopticAnalyzer mis-tagged ⲟⲩⲟⲉⲓⲛ as PREP!)
    lex_model = LexicalTranslationModel(
        by_lemma_pos={
            ("ϣⲁϫⲉ", "N"): [
                LexicalCandidate("λόγος", "N-", 2.0, 0.9, 0.9, "N", 10.0, 0.0)
            ],
            ("ⲟⲩⲟⲉⲓⲛ", "N"): [
                LexicalCandidate("φῶς", "N-", 2.0, 0.9, 0.9, "N", 10.0, 0.0)
            ],
        },
        by_lemma={
            "ϣⲁϫⲉ": [LexicalCandidate("λόγος", "N-", 2.0, 0.9, 0.9, "N", 10.0, 0.0)],
            "ⲟⲩⲟⲉⲓⲛ": [LexicalCandidate("φῶς", "N-", 2.0, 0.9, 0.9, "N", 10.0, 0.0)],
        },
    )
    analyzer = CopticAnalyzer(
        _TrainedCopticTables(
            group_lex={},
            stem_lex={"ⲟⲩⲟⲉⲓⲛ": [("ⲟⲩⲟⲉⲓⲛ", "N", 0.0)]},
            proclitic_lex={},
            suffix_lex={},
            intra_bigram={},
            bigram_pos={},
            trigram_pos={},
            unigram_pos={},
            morph_pos_logp={},
        )
    )

    # Gold has 5 content lemmas (all missed by selected "οἶκος"):
    # 1. πατήρ -> Bucket 5: damaged_by_postprocessing (pass1 won, pass3_agree dropped)
    # 2. υἱός  -> Bucket 4: generated_but_misranked (in pass1 beam #2, not selected)
    # 3. λόγος -> Bucket 3: pruned_or_unproposed_in_search (in lex_model for ϣⲁϫⲉ|N)
    # 4. φῶς   -> Bucket 1: coptic_analysis_error (morph ⲟⲩⲟⲉⲓⲛ mis-tagged as PREP)
    # 5. ζωή   -> Bucket 2: missing_lexical_candidate (absent from lexicon & analyzer)
    c_u = _make_coptic_unit(
        "john.3.9",
        [
            (0, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"),
            (1, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "PREP"),  # Deliberate POS tag error!
            (2, "ⲣⲁⲣ", "ⲣⲁⲣ", "N"),  # Unknown Coptic word -> missing lexical
        ],
        source_id="copsahhorner",
        original_text="ϣⲁϫⲉ ⲟⲩⲟⲉⲓⲛ ⲣⲁⲣ",
    )
    g_u = _make_greek_unit(
        "john.3.9",
        [
            ("πατήρ", "πατήρ", "N-", "----NSM-"),
            ("υἱός", "υἱός", "N-", "----NSM-"),
            ("λόγος", "λόγος", "N-", "----NSM-"),
            ("φῶς", "φῶς", "N-", "----NSN-"),
            ("ζωή", "ζωή", "N-", "----NSF-"),
        ],
    )
    tr = UnitTrace(
        unit_id="john.3.9",
        coptic_text=c_u.normalized_text,
        selected_text="οἶκος",
        chunks=[
            ChunkTrace(
                unit_id="john.3.9",
                chunk_idx=0,
                coptic_seqs=[0, 1, 2],
                selected_text="οἶκος",
                selected_stage="pass3_agree",
                stage_winners={
                    "pass1": "πατήρ",
                    "pass3_agree": "οἶκος",
                },
                candidates=[
                    ScoredCandidate(
                        text="πατήρ",
                        stage="pass1",
                        features={"fwd_n": -0.3, "agree_pen": 0.5},
                        total_score=-0.575,
                    ),
                    ScoredCandidate(
                        text="υἱός",
                        stage="pass1",
                        features={"fwd_n": -0.5, "agree_pen": 0.0},
                        total_score=-0.50,
                    ),
                    ScoredCandidate(
                        text="οἶκος",
                        stage="pass3_agree",
                        features={"fwd_n": -0.35, "agree_pen": 0.0},
                        total_score=-0.35,
                    ),
                ],
            )
        ],
    )

    ea = compute_error_attribution_nt(
        split_name="test_5buckets",
        unit_traces=[tr],
        coptic_units={"john.3.9": c_u},
        greek_units={"john.3.9": g_u},
        selected_generated=None,
        inflector=inf,
        coptic_analyzer=analyzer,
        ccl_lexicon=ccl,
        lexical_model=lex_model,
        native_gloss_hints=None,
    )

    assert ea.total_gold_content_lemmas == 5
    assert ea.total_matched_content_lemmas == 0
    assert ea.total_missed_content_lemmas == 5
    assert sum(ea.bucket_counts.values()) == ea.total_missed_content_lemmas
    assert abs(sum(ea.bucket_pcts.values()) - 100.0) <= 0.05
    for bkt in ERROR_BUCKETS:
        assert ea.bucket_counts[bkt] == 1, (
            f"Expected 1 in {bkt}, got {ea.bucket_counts}"
        )
        assert ea.bucket_pcts[bkt] == 20.0
    assert ea.unit_level_stage_regressions.get("pass1") == 1


def test_poxy_convergent_error_attribution_sums_to_100_percent() -> None:
    inf = _mini_inflector()
    lemmatiser = _AttestedGreekLemmatiser(
        exact_map={
            "λιθοσ": ("λίθος", "N-"),
            "ξυλον": ("ξύλον", "N-"),
        },
        ita_map={
            "λιθοσ": ("λίθος", "N-"),
            "ξυλον": ("ξύλον", "N-"),
        },
        inflector=inf,
    )
    frag = FragmentCorpus(
        id="test-frags",
        title="Test",
        transcriptions=[
            FragmentTranscription(
                id="poxy-1-dclp",
                manuscript_id="P.Oxy. 1",
                tm_id="62838",
                source_id="poxy-1-dclp",
                lines=[],
                words=[
                    FragmentWord(
                        word_index=0,
                        line_id="l1",
                        surviving_text="λίθος",
                        full_editorial_word="λίθος",
                    ),
                    FragmentWord(
                        word_index=1,
                        line_id="l1",
                        surviving_text="ξύλον",
                        full_editorial_word="ξύλον",
                    ),
                ],
            )
        ],
    )
    cmap = FragmentClauseMap(
        id="test-map",
        spans=[
            FragmentClauseSpan(
                span_id="thomas.77.test",
                unit_id="thomas.77",
                transcription_id="poxy-1-dclp",
                coptic_start=0,
                coptic_end=2,
                frag_word_start=0,
                frag_word_end=2,
                divergent_witness=False,
            )
        ],
    )
    c_u = _make_coptic_unit(
        "thomas.77", [(0, "ⲱⲛⲉ", "ⲱⲛⲉ", "N"), (1, "ϣⲉ", "ϣⲉ", "N")], source_id="dilley"
    )
    tr = UnitTrace(
        unit_id="thomas.77",
        coptic_text=c_u.normalized_text,
        selected_text="οἶκος",
        chunks=[
            ChunkTrace(
                unit_id="thomas.77",
                chunk_idx=0,
                coptic_seqs=[0, 1],
                selected_text="οἶκος",
                selected_stage="pass1",
                stage_winners={"pass1": "οἶκος"},
                candidates=[
                    ScoredCandidate(text="οἶκος", stage="pass1", total_score=-0.3),
                    ScoredCandidate(text="λίθος", stage="pass1", total_score=-0.5),
                ],
            )
        ],
    )
    ea = compute_error_attribution_poxy_convergent(
        clause_map=cmap,
        frag_corpus=frag,
        thomas_units={"thomas.77": c_u},
        thomas_traces={"thomas.77": tr},
        selected_generated=None,
        lemmatiser=lemmatiser,
        inflector=inf,
        ccl_lexicon=None,
        lexical_model=None,
        native_gloss_hints={"ϣⲉ|N": "ξύλον"},
    )
    assert ea.total_missed_content_lemmas == 2
    assert sum(ea.bucket_counts.values()) == 2
    assert abs(sum(ea.bucket_pcts.values()) - 100.0) <= 0.05
    assert ea.bucket_counts["generated_but_misranked"] == 1
    assert ea.bucket_counts["pruned_or_unproposed_in_search"] == 1


def test_feature_deltas_and_proper_name_audit() -> None:
    w = RerankWeights(w_fwd=1.0, w_rev=0.65, w_bipartite_cov=1.2)
    orc = ScoredCandidate(
        text="A",
        features={"fwd_n": -0.8, "rev_n": -0.3, "bip_bonus": 1.0, "bpe_len": 12.0},
        total_score=0.205,
    )
    sel = ScoredCandidate(
        text="B",
        features={"fwd_n": -0.4, "rev_n": -0.5, "bip_bonus": 0.9, "bpe_len": 10.0},
        total_score=0.355,
    )
    summary = compute_feature_deltas(
        [(orc, sel, 0.25)], split_name="unit_test", total_evaluated=1, weights=w
    )
    assert summary.rows[0].feature == "fwd_n"
    assert summary.rows[0].weighted_score_delta == -0.4
    by_f = {r.feature: r for r in summary.rows}
    assert by_f["rev_n"].weighted_score_delta == round(0.65 * 0.2, 4)

    # Proper name audit
    c_u = _make_coptic_unit(
        "thomas.61",
        [
            (0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD"),
            (1, "ⲓⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP"),
            (2, "ⲥⲓⲙⲱⲛ", "ⲥⲓⲙⲱⲛ", "NPROP"),
            (3, "ⲥⲁⲗⲱⲙⲏ", "ⲥⲁⲗⲱⲙⲏ", "NPROP"),
        ],
        source_id="dilley-thomas",
    )
    gen = GeneratedUnit(
        unit_id="thomas.61",
        coptic_source_id="dilley-thomas",
        coptic_text=c_u.normalized_text,
        greek_text="εἶπεν Ἰησοῦς Σίμων Σαλώμη",
        tokens=[
            GeneratedToken(
                seq=0,
                surface="εἶπεν",
                lemma="λέγω",
                morph=GreekMorphFeatures(pos="V-"),
            ),
            GeneratedToken(
                seq=1,
                surface="Ἰησοῦς",
                lemma="Ἰησοῦς",
                morph=GreekMorphFeatures(pos="N-"),
            ),
            GeneratedToken(
                seq=2,
                surface="Σίμων",
                lemma="Σίμων",
                morph=GreekMorphFeatures(pos="N-"),
            ),
            GeneratedToken(
                seq=3,
                surface="Σαλώμη",
                lemma="Σαλώμη",
                morph=GreekMorphFeatures(pos="N-"),
            ),
        ],
    )
    audit = audit_thomas_proper_names([c_u], {"thomas.61": gen})
    assert audit.target_surface_counts["Ἰησοῦς"] == 1
    assert audit.target_surface_counts["Σίμων"] == 1
    assert audit.target_surface_counts["Σαλώμη"] == 1
    assert audit.peje_is_total == 1
    assert audit.peje_is_nominative_jesus == 1
    assert audit.peje_is_oblique_jesus_units == []
