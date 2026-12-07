# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & adversarial tests for BidirectionalSemanticVerifier."""

from __future__ import annotations

from pathlib import Path

import pytest

from zetodos_thomas.eval.semantic_verifier import (
    BidirectionalSemanticVerifier,
    SemanticVerificationReport,
    build_adversarial_minimal_pairs,
    evaluate_adversarial_minimal_pairs,
    extract_clean_coptic_negation_events,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"
TAGGER_PATH = REPO_ROOT / "data" / "experiments" / "greek_tagger" / "morph_tagger.json"


def _m(
    seq: int,
    group_seq: int,
    norm: str,
    lemma: str,
    pos: str,
    *,
    lang: str | None = None,
    dep_rel: str | None = None,
    head_seq: int | None = None,
) -> CopticMorpheme:
    return CopticMorpheme(
        seq=seq,
        group_seq=group_seq,
        orig=norm,
        norm=norm,
        lemma=lemma,
        pos=pos,
        lang=lang,
        dep_rel=dep_rel,
        head_seq=head_seq,
    )


@pytest.fixture(scope="module")
def verifier() -> BidirectionalSemanticVerifier:
    has_sharded = (MODEL_V5_DIR / "morph-tagger-meta.json.gz").is_file()
    if not MODEL_V5_DIR.is_dir() or (not has_sharded and not TAGGER_PATH.is_file()):
        pytest.skip("model-v5 or trained KoineMorphTagger artifact not present locally")
    return BidirectionalSemanticVerifier.from_model_dir(
        MODEL_V5_DIR, tagger_path=None if has_sharded else TAGGER_PATH
    )


# ---------------------------------------------------------------------------
# Axis 2: Clean Coptic Negation Extraction (Horner `ⲛⲛⲉ+noun` Fix)
# ---------------------------------------------------------------------------


def test_clean_coptic_negation_fixes_horner_nnerome_false_positive() -> None:
    """Horner `ⲙⲧⲟ ⲉⲃⲟⲗ ⲛⲛⲉ ⲣⲱⲙⲉ` (`PREP ⲛ + ART ⲛⲉ`) must NOT be a negation."""
    morphemes = [
        _m(0, 0, "ⲙ", "ⲛ", "PREP"),
        _m(1, 0, "ⲡ", "ⲡ", "ART"),
        _m(2, 0, "ⲙⲧⲟ", "ⲙⲧⲟ", "N"),
        _m(3, 1, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
        _m(4, 2, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _m(5, 2, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        _m(6, 3, "ϯ", "ⲁⲛⲟⲕ", "PPERS"),
        _m(7, 3, "ⲛⲁ", "ⲛⲁ", "FUT"),
        _m(8, 3, "ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "ϩⲟⲙⲟⲗⲟⲅⲉⲓ", "V", lang="Greek"),
    ]
    assert extract_clean_coptic_negation_events(morphemes) == []


def test_clean_coptic_negation_fixes_horner_nne_ppos_noun_false_positive() -> None:
    """Horner `ⲛⲛⲉ ⲩ ⲛⲟⲃⲉ` (`PREP ⲛ + PPOS ⲛⲉⲩ + N`) must NOT be a negation."""
    morphemes = [
        _m(0, 0, "ⲕⲱ", "ⲕⲱ", "V"),
        _m(1, 1, "ⲉⲃⲟⲗ", "ⲉⲃⲟⲗ", "ADV"),
        _m(2, 2, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _m(3, 2, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS"),
        _m(4, 2, "ⲛⲟⲃⲉ", "ⲛⲟⲃⲉ", "N"),
    ]
    assert extract_clean_coptic_negation_events(morphemes) == []


def test_clean_coptic_negation_preserves_genuine_anegopt_and_other_negators() -> None:
    """Genuine ANEGOPT, ANEGPST, NEG, EXIST/PTC, and circumfix negations are kept."""
    # Genuine negative optative: `ϫⲉⲕⲁⲥ ⲛⲛⲉ ⲩ ϫⲟⲟ ⲥ` ("lest they say it")
    m_opt = [
        _m(0, 0, "ϫⲉⲕⲁⲥ", "ϫⲉⲕⲁⲁⲥ", "CONJ"),
        _m(1, 1, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _m(2, 1, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS"),
        _m(3, 1, "ϫⲟⲟ", "ϫⲱ", "V"),
        _m(4, 1, "ⲥ", "ⲛⲧⲟⲥ", "PPERO"),
    ]
    ev_opt = extract_clean_coptic_negation_events(m_opt)
    assert len(ev_opt) == 1
    assert ev_opt[0][2] == "prohib"

    # Genuine `ϫⲉⲕⲁⲥ ⲛⲛⲉ ⲗⲁⲁⲩ ⲉⲓ` (indefinite subject `ⲗⲁⲁⲩ` + verb)
    m_laau = [
        _m(0, 0, "ϫⲉⲕⲁⲥ", "ϫⲉⲕⲁⲁⲥ", "CONJ"),
        _m(1, 1, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _m(2, 2, "ⲗⲁⲁⲩ", "ⲗⲁⲁⲩ", "N"),
        _m(3, 3, "ⲉⲓ", "ⲉⲓ", "V"),
    ]
    assert len(extract_clean_coptic_negation_events(m_laau)) == 1

    # Circumfix `ⲛ ... ⲁⲛ` collapses to 1 indicative negation
    m_circ = [
        _m(0, 0, "ⲛ", "ⲛ", "NEG"),
        _m(1, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(2, 0, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
        _m(3, 1, "ⲁⲛ", "ⲁⲛ", "NEG"),
    ]
    ev_circ = extract_clean_coptic_negation_events(m_circ)
    assert len(ev_circ) == 1
    assert ev_circ[0][2] == "indic"

    # Negative existential `ⲙⲙⲛ` tagged PTC (`john.3.2` pattern) + `ⲉⲓⲙⲏⲧⲓ`
    m_exist = [
        _m(0, 0, "ⲙⲙⲛ", "ⲙⲙⲛ", "PTC"),
        _m(1, 1, "ϣϭⲟⲙ", "ϭⲟⲙ", "N"),
        _m(2, 2, "ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏⲧⲓ", "CONJ"),
    ]
    assert len(extract_clean_coptic_negation_events(m_exist)) == 2


def test_clean_coptic_negation_on_real_matthew_10_32_and_33() -> None:
    """Verify real Horner matthew.10.32/33 (`ⲛⲛⲉⲣⲱⲙⲉ`) have 0 clean negations."""
    sword_dir = REPO_ROOT / "data" / "downloads" / "sword"
    morphgnt_dir = REPO_ROOT / "data" / "downloads" / "morphgnt-sblgnt"
    if not (sword_dir.is_dir() and morphgnt_dir.is_dir() and MODEL_V5_DIR.is_dir()):
        pytest.skip("Horner SWORD or MorphGNT not present locally")
    from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
    from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer

    pairs = pair_horner_morphgnt(sword_root=sword_dir, morphgnt_dir=morphgnt_dir)
    by_id = {
        g.unit_id: c
        for c, g in pairs
        if g.unit_id in {"matthew.10.32", "matthew.10.33"}
    }
    analyzer = CopticAnalyzer.load_shards(MODEL_V5_DIR)
    for uid in ("matthew.10.32", "matthew.10.33"):
        c_u = analyzer.analyze_units([by_id[uid]])[0]
        assert extract_clean_coptic_negation_events(c_u.morphemes) == []


# ---------------------------------------------------------------------------
# All 21 Adversarial Minimal Pairs (All 7 Axes)
# ---------------------------------------------------------------------------


def test_all_adversarial_minimal_pairs_pass_100_percent(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    """Faithful Greek must strictly beat every corrupted minimal pair across 7 axes."""
    pairs = build_adversarial_minimal_pairs()
    assert len(pairs) >= 20
    axes_covered = {p.axis for p in pairs}
    assert len(axes_covered) == 7

    res = evaluate_adversarial_minimal_pairs(verifier)
    assert res["composite_accuracy"] == 1.0, [
        r for r in res["pairs"] if not r["composite_passed"]
    ]
    assert res["target_feature_accuracy"] == 1.0, [
        r for r in res["pairs"] if not r["target_feature_passed"]
    ]


# ---------------------------------------------------------------------------
# Axis-by-Axis Targeted Unit Tests
# ---------------------------------------------------------------------------


def test_axis1_bidirectional_lexical_grounding_and_clause_drops(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    morphemes = [
        _m(0, 0, "ⲁ", "ⲁ", "APST"),
        _m(1, 0, "ⲡ", "ⲡ", "ART"),
        _m(2, 0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        _m(3, 1, "ⲃⲱⲕ", "ⲃⲱⲕ", "V"),
        _m(4, 2, "ⲉ", "ⲉ", "PREP"),
        _m(5, 2, "ⲧ", "ⲡ", "ART"),
        _m(6, 2, "ⲡⲟⲗⲓⲥ", "ⲡⲟⲗⲓⲥ", "N", lang="Greek"),
        _m(7, 3, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ"),
        _m(8, 4, "ⲁ", "ⲁ", "APST"),
        _m(9, 4, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(10, 4, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
        _m(11, 5, "ⲉ", "ⲉ", "PREP"),
        _m(12, 5, "ⲡ", "ⲡ", "ART"),
        _m(13, 5, "ⲏⲓ", "ⲏⲓ", "N"),
    ]
    rep_ok = verifier.verify(
        morphemes, "ὁ ἄνθρωπος ἐπορεύθη εἰς τήν πόλιν καί εἶδεν τόν οἶκον"
    )
    assert rep_ok.src_lex_recall == 1.0
    assert rep_ok.tgt_lex_precision == 1.0
    assert rep_ok.bidir_lex_f1 == 1.0
    assert rep_ok.min_clause_recall == 1.0
    assert rep_ok.dropped_clause_count == 0

    # Hallucinating unrelated nouns drops tgt_lex_precision strictly
    rep_hal = verifier.verify(
        morphemes,
        "ὁ ἄνθρωπος ἐπορεύθη εἰς τήν πόλιν καί εἶδεν τόν οἶκον "
        "καί τόν ἵππον καί τήν θάλασσαν",
    )
    assert rep_hal.tgt_lex_precision < rep_ok.tgt_lex_precision
    assert rep_hal.bidir_lex_f1 < rep_ok.bidir_lex_f1

    # Dropping clause 2 completely triggers dropped_clause_count >= 1 & min_clause == 0
    rep_drop = verifier.verify(morphemes, "ὁ ἄνθρωπος ἐπορεύθη εἰς τήν πόλιν")
    assert rep_drop.dropped_clause_count >= 1
    assert rep_drop.min_clause_recall == 0.0
    assert rep_drop.src_lex_recall < rep_ok.src_lex_recall


def test_axis2_polarity_and_koine_mood_legality(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    # Circumflex relative `οὗ` must NOT be counted as a negation
    m_pos = [
        _m(0, 0, "ⲡ", "ⲡ", "ART"),
        _m(1, 0, "ⲙⲁ", "ⲙⲁ", "N"),
        _m(2, 1, "ⲉⲧ", "ⲉⲧⲉⲣⲉ", "CREL"),
        _m(3, 1, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(4, 1, "ⲙⲙⲁⲩ", "ⲙⲙⲁⲩ", "ADV"),
    ]
    rep_rel = verifier.verify(m_pos, "ὁ τόπος οὗ ἐστίν ἐκεῖ")
    assert rep_rel.greek_neg_count == 0
    assert rep_rel.neg_exact_match == 1.0

    # Emphatic `οὐ μή` counts as 1 negation unit; Subjunctive legal, Aorist Ind illegal
    m_neg = [
        _m(0, 0, "ⲛⲛⲉ", "ⲛⲛⲉ", "ANEGOPT"),
        _m(1, 0, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(2, 0, "ⲙⲟⲩ", "ⲙⲟⲩ", "V"),
    ]
    rep_subj = verifier.verify(m_neg, "οὐ μή ἀποθάνῃ")
    assert rep_subj.greek_neg_count == 1
    assert rep_subj.neg_exact_match == 1.0
    assert rep_subj.neg_mood_error_rate == 0.0

    rep_bad_ou_me = verifier.verify(m_neg, "οὐ μή ἀπέθανεν")
    assert rep_bad_ou_me.neg_mood_error_rate > 0.0

    # Articular participle `ὁ οὐ πιστεύων` illegal vs `ὁ μή πιστεύων` legal
    rep_art_bad = verifier.verify(m_neg, "ὁ οὐ πιστεύων")
    rep_art_ok = verifier.verify(m_neg, "ὁ μή πιστεύων")
    assert rep_art_bad.neg_mood_error_rate > 0.0
    assert rep_art_ok.neg_mood_error_rate == 0.0

    # Standalone `μή` + Aorist Indicative illegal
    rep_me_bad = verifier.verify(m_neg, "μή ἐποίησεν τοῦτο")
    assert rep_me_bad.neg_mood_error_rate > 0.0


def test_axis5_role_consistency_with_and_without_ud(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    # Linear Sahidic WITHOUT UD annotations (`dep_rel=None`)
    m_no_ud = [
        _m(0, 0, "ⲁ", "ⲁ", "APST"),
        _m(1, 0, "ⲡ", "ⲡ", "ART"),
        _m(2, 0, "ⲙⲟⲩⲓ", "ⲙⲟⲩⲓ", "N"),
        _m(3, 1, "ⲟⲩⲱⲙ", "ⲟⲩⲱⲙ", "V"),
        _m(4, 2, "ⲙ", "ⲛ", "PREP"),
        _m(5, 2, "ⲡ", "ⲡ", "ART"),
        _m(6, 2, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    ]
    rep_good = verifier.verify(m_no_ud, "ὁ λέων ἔφαγεν τόν ἄνθρωπον")
    rep_swap = verifier.verify(m_no_ud, "ὁ ἄνθρωπος ἔφαγεν τόν λέοντα")
    assert rep_good.role_match_rate == 1.0
    assert rep_good.role_swap_violation == 0.0
    assert rep_swap.role_match_rate == 0.0
    assert rep_swap.role_swap_violation == 1.0
    assert rep_good.composite_semantic_score > rep_swap.composite_semantic_score


def test_axis6_contextual_tagged_agreement_critic_coverage_and_normalization(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    # 1. Sandwiched postpositives & attributive genitives: 0 false positives
    for legal in (
        "ὁ δέ ἄνθρωπος εἶπεν αὐτοῖς",
        "ὁ τοῦ θεοῦ υἱός ἦλθεν",
        "τά τέκνα ἔρχεται πρός τόν πατέρα",  # Neuter plural + 3sg verb exception
        "εἷς τῶν μαθητῶν εἶπεν αὐτῷ",  # Partitive genitive
        "ζωή αἰώνιος ἐστίν αὕτη",  # 2-termination feminine -ος adjective
        "ἐν τῷ εἶναι αὐτόν ἐν τῷ οἴκῳ",  # Articular infinitive + ἐν+Dat
        "ταῦτα τά σημεῖα ἐποίησεν ὁ Ἰησοῦς",  # Neuter N/A syncretism
        "οὐδείς δύναται δουλεύειν δύο κυρίοις",  # Dative valency
    ):
        viols = verifier.detect_tagged_agreement_violations(legal.split())
        assert viols == [], f"Unexpected false positive on {legal!r}: {viols}"

    # 2. True grammatical violations caught across all sub-checks
    illegal_cases = [
        ("ἐκ τῆς ἀκανθῶν", "art_head"),
        ("οἱ μαθηταί εἶπεν αὐτῷ", "subj_verb_sv"),
        ("εἶπεν οἱ μαθηταί αὐτῷ", "subj_verb_vs"),
        ("ἐγώ λέγει ὑμῖν", "pron_verb_agree"),
        ("πᾶς ἡ πόλις ἐξῆλθεν", "dem_quant_agree"),
        ("ὁ ἄνθρωπος αὕτη ἦλθεν", "dem_quant_agree"),
        ("μακαρία ἐστίν ὁ ἄνθρωπος", "pred_agree"),
        ("μακάριος ἡ κοιλία ἡ βαστάσασα σε", "pred_agree"),
        ("ἡ εἰκών φανερόν ἐστίν", "pred_agree"),
        ("ἐν τόν οἶκον", "prep_case"),
        ("εἰς τῷ οἴκῳ", "prep_case"),
        ("διά τῷ λόγῳ", "prep_case"),
        ("οὐδείς δύναται δουλεύειν δύο κυρίους", "verb_valency"),
    ]
    for bad_sent, expected_kind in illegal_cases:
        viols = verifier.detect_tagged_agreement_violations(bad_sent.split())
        kinds = {v.kind for v in viols}
        assert expected_kind in kinds, (
            f"Expected {expected_kind!r} on {bad_sent!r}, got {viols}"
        )

    # 3. Length normalization: 1 violation in a longer sentence has smaller rate
    short_rep = verifier.verify([], "ἐν τόν οἶκον")
    long_rep = verifier.verify(
        [], "ὁ ἄνθρωπος ἦλθεν καί εἰσῆλθεν καί ἔμεινεν ἐν τόν οἶκον"
    )
    assert 0.0 < long_rep.tagged_agree_error_rate < short_rep.tagged_agree_error_rate
    assert short_rep.tagged_agree_error_rate <= 1.0


def test_empty_inputs_and_feature_schema_consistency(
    verifier: BidirectionalSemanticVerifier,
) -> None:
    rep_empty = verifier.verify([], "")
    assert isinstance(rep_empty, SemanticVerificationReport)
    feats = rep_empty.to_features()
    expected_keys = {
        "src_lex_recall",
        "tgt_lex_precision",
        "bidir_lex_f1",
        "min_clause_recall",
        "dropped_clause_count",
        "dropped_clause_rate",
        "neg_missing_rate",
        "neg_extra_rate",
        "neg_error_rate",
        "neg_exact_match",
        "neg_mood_error_rate",
        "morph_person_num_match",
        "morph_mood_tense_match",
        "morph_vimp_match",
        "quantifier_parity",
        "nprop_count_diff",
        "nprop_subject_nom_ok",
        "role_match_rate",
        "role_swap_violation",
        "tagged_agree_error_rate",
        "content_len_ratio_err",
        "repetition_error_rate",
        "composite_semantic_score",
    }
    assert expected_keys.issubset(feats.keys())
    for k, v in feats.items():
        assert isinstance(v, float), f"feature {k} is not float: {type(v)}"

    # Deterministic repeat call hits caches identically
    m_one = [_m(0, 0, "ⲡ", "ⲡ", "ART"), _m(1, 0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N")]
    f1 = verifier.score_features(m_one, "ὁ ἄνθρωπος")
    f2 = verifier.score_features(m_one, "ὁ ἄνθρωπος")
    assert f1 == f2
