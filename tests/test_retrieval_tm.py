# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 2E offline retrieval TM and contextual word-sense scorer."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from zetodos_thomas.experiments.retrieval_tm.index import (
    BilingualRetrievalIndex,
    coptic_retrieval_tokens,
    extract_coptic_ud_arcs,
    norm_greek_lemma,
)
from zetodos_thomas.experiments.retrieval_tm.sense_scorer import (
    RetrievalSenseScorer,
)
from zetodos_thomas.ingest.holdouts import (
    SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
    HoldoutValidationError,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL_PKG_DIR = (
    REPO_ROOT / "python" / "zetodos_thomas" / "experiments" / "retrieval_tm"
)


def _make_coptic(
    unit_id: str,
    specs: list[tuple[str, str, str, int | None, str | None]],
    *,
    source_id: str = "copsahhorner",
) -> CopticUnit:
    morphemes = [
        CopticMorpheme(
            seq=i,
            group_seq=i,
            norm=norm,
            lemma=lemma,
            pos=pos,
            head_seq=head_seq,
            dep_rel=dep_rel,
        )
        for i, (norm, lemma, pos, head_seq, dep_rel) in enumerate(specs)
    ]
    txt = " ".join(m.norm for m in morphemes)
    return CopticUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        morphemes=morphemes,
    )


def _make_greek(
    unit_id: str,
    specs: list[tuple[str, str, str, str]],
    *,
    source_id: str = "morphgnt-sblgnt",
) -> GreekUnit:
    tokens = [
        GreekToken(
            id=f"{unit_id}.{i}",
            unit_id=unit_id,
            seq=i,
            surface=surf,
            normalized=surf,
            lemma=lemma,
            morph=GreekMorphFeatures.from_morphgnt(pos, parse),
        )
        for i, (surf, lemma, pos, parse) in enumerate(specs)
    ]
    txt = " ".join(t.surface for t in tokens)
    return GreekUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        tokens=tokens,
    )


def _build_synthetic_index() -> BilingualRetrievalIndex:
    """Build a small deterministic synthetic bitext index covering all 4 layers."""
    # Pair 0 (clean NT): ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ + ⲛⲟⲉⲓⲕ = ἄρτος with ⲑⲁⲃ (ζύμη)
    c0 = _make_coptic(
        "john.6.11",
        [
            ("ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "V", None, "root"),
            ("ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "N", 0, "nsubj"),
            ("ⲑⲁⲃ", "ⲑⲁⲃ", "N", 0, "obl"),
            ("ⲛⲟϭ", "ⲛⲟϭ", "N", 4, "amod"),
            ("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", 0, "obj"),
        ],
    )
    g0 = _make_greek(
        "john.6.11",
        [
            ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
            ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
            ("ζύμην", "ζύμη", "N-", "----ASF-"),
            ("μέγαν", "μέγας", "A-", "----ASM-"),
            ("ἄρτον", "ἄρτος", "N-", "----ASM-"),
        ],
    )
    a0 = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    # Pair 1 (clean NT): ⲛⲟⲉⲓⲕ = ἄρτος with ⲑⲁⲃ (ζύμη) again
    c1 = _make_coptic(
        "john.6.12",
        [
            ("ⲁ", "ⲁ", "APST", 1, "aux"),
            ("ⲧⲁⲙⲓⲟ", "ⲧⲁⲙⲓⲟ", "V", None, "root"),
            ("ⲑⲁⲃ", "ⲑⲁⲃ", "N", 1, "obl"),
            ("ⲛⲟϭ", "ⲛⲟϭ", "N", 4, "amod"),
            ("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", 1, "obj"),
        ],
    )
    g1 = _make_greek(
        "john.6.12",
        [
            ("ἐποίησεν", "ποιέω", "V-", "3AAI-S--"),
            ("ζύμην", "ζύμη", "N-", "----ASF-"),
            ("μέγαν", "μέγας", "A-", "----ASM-"),
            ("ἄρτον", "ἄρτος", "N-", "----ASM-"),
        ],
    )
    a1 = [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3)]

    # Pair 2 (clean NT): ⲛⲟⲉⲓⲕ = μοιχός with ⲣⲉϥϫⲓⲟⲩⲉ (κλέπτης) + COP ⲡⲉ
    c2 = _make_coptic(
        "john.8.1",
        [
            ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", 1, "nsubj"),
            ("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None, "root"),
            ("ⲡⲉ", "ⲡⲉ", "COP", 1, "cop"),
            ("ⲣⲉϥϫⲓⲟⲩⲉ", "ⲣⲉϥϫⲓⲟⲩⲉ", "N", 1, "conj"),
        ],
    )
    g2 = _make_greek(
        "john.8.1",
        [
            ("ἄνθρωπος", "ἄνθρωπος", "N-", "----NSM-"),
            ("μοιχός", "μοιχός", "N-", "----NSM-"),
            ("ἐστίν", "εἰμί", "V-", "3PAI-S--"),
            ("κλέπτης", "κλέπτης", "N-", "----NSM-"),
        ],
    )
    a2 = [(0, 0), (1, 1), (2, 2), (3, 3)]

    # Pair 3 (clean OT): ϩⲉ + obl:ⲉ ϩⲓⲉⲓⲧ -> πίπτω + εἰς βόθυνον
    c3 = _make_coptic(
        "ot.Proverbs.26.27",
        [
            ("ⲁ", "ⲁ", "APST", 1, "aux"),
            ("ϩⲉ", "ϩⲉ", "V", None, "root"),
            ("ⲉ", "ⲉ", "PREP", 3, "case"),
            ("ϩⲓⲉⲓⲧ", "ϩⲓⲉⲓⲧ", "N", 1, "obl"),
        ],
        source_id="sahidic-ot",
    )
    g3 = _make_greek(
        "ot.Proverbs.26.27",
        [
            ("ἔπεσεν", "πίπτω", "V-", "3AAI-S--"),
            ("εἰς", "εἰς", "P-", "--------"),
            ("βόθυνον", "βόθυνος", "N-", "----ASM-"),
        ],
        source_id="lxx-swete",
    )
    a3 = [(0, 0), (1, 0), (2, 1), (3, 2)]

    # Pair 4 (clean OT): ϩⲉ + obj ⲁϩⲟ -> εὑρίσκω θησαυρόν
    c4 = _make_coptic(
        "ot.Proverbs.2.4",
        [
            ("ⲁ", "ⲁ", "APST", 1, "aux"),
            ("ϩⲉ", "ϩⲉ", "V", None, "root"),
            ("ⲁϩⲟ", "ⲁϩⲟ", "N", 1, "obj"),
        ],
        source_id="sahidic-ot",
    )
    g4 = _make_greek(
        "ot.Proverbs.2.4",
        [
            ("εὗρεν", "εὑρίσκω", "V-", "3AAI-S--"),
            ("θησαυρόν", "θησαυρός", "N-", "----ASM-"),
        ],
        source_id="lxx-swete",
    )
    a4 = [(0, 0), (1, 0), (2, 1)]

    # Pair 5 (SYNOPTIC NT parallel: john.8.51 in SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS)
    assert "john.8.51" in SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS
    c5 = _make_coptic(
        "john.8.51",
        [
            ("ϫⲓ", "ϫⲓ", "V", None, "root"),
            ("ϯⲡⲉ", "ϯⲡⲉ", "N", 0, "obj"),
            ("ⲙⲟⲩ", "ⲙⲟⲩ", "N", 1, "nmod"),
        ],
    )
    g5 = _make_greek(
        "john.8.51",
        [
            ("γεύσηται", "γεύομαι", "V-", "3AMS-S--"),
            ("θανάτου", "θάνατος", "N-", "----GSM-"),
        ],
    )
    a5 = [(0, 0), (1, 0), (2, 1)]

    # Extra clean Greek sentences reinforcing (ἄρτος, ζύμη) & (μοιχός, κλέπτης)
    extra_greek = [
        ("af.ign.0", "apostolic-fathers", "ἄρτος ζύμη μέγας"),
        ("af.ign.1", "apostolic-fathers", "ἄρτος ζύμη γυνή"),
        ("af.ign.2", "apostolic-fathers", "μοιχός κλέπτης ἄνθρωπος"),
        ("af.ign.3", "apostolic-fathers", "πίπτω εἰς βόθυνος"),
        ("af.ign.4", "apostolic-fathers", "εὑρίσκω θησαυρός ἀγρός"),
    ]

    return BilingualRetrievalIndex.build_from_bitext(
        nt_pairs=[(c0, g0), (c1, g1), (c2, g2), (c5, g5)],
        ot_pairs=[(c3, g3), (c4, g4)],
        extra_greek_sentences=extra_greek,
        precomputed_alignments=[a0, a1, a2, a5, a3, a4],
    )


def test_multi_granularity_index_build_save_load_roundtrip(tmp_path: Path) -> None:
    """All 4 retrieval layers populate cleanly and round-trip through .json.gz."""
    idx = _build_synthetic_index()
    assert idx.metadata.nt_unit_count == 4
    assert idx.metadata.nt_clean_unit_count == 3
    assert idx.metadata.nt_synoptic_unit_count == 1
    assert idx.metadata.ot_unit_count == 2
    assert idx.metadata.phrase_pair_count > 0
    assert idx.metadata.morph_pattern_pair_count > 0
    assert idx.metadata.dep_triple_pair_count > 0
    assert idx.metadata.polysemous_lemma_count >= 2  # ⲛⲟⲉⲓⲕ and ϩⲉ
    assert "ⲛⲟⲉⲓⲕ" in idx.polysemous_senses
    assert "ϩⲉ" in idx.polysemous_senses

    # Layer 1 check: exact/lemmatized phrase ⲡⲉϫⲉ|V ⲓⲏⲥⲟⲩⲥ|N -> λέγω Ἰησοῦς
    phr_hits = idx.lookup_phrases("ⲡⲉϫⲉ|V ⲓⲏⲥⲟⲩⲥ|N", min_raw_count=0.5, min_prob=0.1)
    assert phr_hits
    assert norm_greek_lemma("Ἰησοῦς") in phr_hits[0][0].key_lemmas

    # Layer 3 check: case-collapsed UD triple ϩⲉ|V|obl:ⲉ|ϩⲓⲉⲓⲧ|N -> (πίπτω, βόθυνος)
    dep_hits = idx.lookup_dep_triples(
        "ϩⲉ|V|obl:ⲉ|ϩⲓⲉⲓⲧ|N", min_raw_count=0.5, min_prob=0.1
    )
    assert dep_hits
    assert dep_hits[0][0].head_greek_bare == norm_greek_lemma("πίπτω")
    assert dep_hits[0][0].child_greek_bare == norm_greek_lemma("βόθυνος")

    # Round-trip save & load via gzipped JSON
    out_gz = tmp_path / "tm_index.json.gz"
    idx.save(out_gz)
    assert out_gz.is_file()
    reloaded = BilingualRetrievalIndex.load(out_gz)
    assert reloaded.to_dict() == idx.to_dict()


def test_exclude_synoptic_thomas_masking_query_and_build() -> None:
    """Synoptic NT parallel counts vanish cleanly under exclude_synoptic_thomas=True."""
    idx = _build_synthetic_index()

    # Phrase from john.8.51 (Synoptic parallel): present by default, gone when masked
    syn_key = "ϫⲓ|V ϯⲡⲉ|N"
    hits_default = idx.lookup_phrases(
        syn_key, exclude_synoptic_thomas=False, min_raw_count=0.5, min_prob=0.1
    )
    hits_masked = idx.lookup_phrases(
        syn_key, exclude_synoptic_thomas=True, min_raw_count=0.5, min_prob=0.1
    )
    assert len(hits_default) >= 1
    assert hits_masked == []

    # UD triple from john.8.51 (ϯⲡⲉ -> ⲙⲟⲩ) also disappears when masked
    syn_dep = "ϯⲡⲉ|N|nmod|ⲙⲟⲩ|N"
    assert idx.lookup_dep_triples(
        syn_dep, exclude_synoptic_thomas=False, min_raw_count=0.5, min_prob=0.1
    )
    assert (
        idx.lookup_dep_triples(
            syn_dep, exclude_synoptic_thomas=True, min_raw_count=0.5, min_prob=0.1
        )
        == []
    )

    # Non-synoptic NT phrase remains intact under exclude_synoptic_thomas=True
    clean_hits = idx.lookup_phrases(
        "ⲡⲉϫⲉ|V ⲓⲏⲥⲟⲩⲥ|N",
        exclude_synoptic_thomas=True,
        min_raw_count=0.5,
        min_prob=0.1,
    )
    assert len(clean_hits) >= 1

    # Scorer respects exclude_synoptic_thomas=True on Synoptic-only phrases
    scorer = RetrievalSenseScorer(idx)
    c_syn = _make_coptic(
        "probe.taste",
        [
            ("ϫⲓ", "ϫⲓ", "V", None, "root"),
            ("ϯⲡⲉ", "ϯⲡⲉ", "N", 0, "obj"),
            ("ⲙⲟⲩ", "ⲙⲟⲩ", "N", 1, "nmod"),
        ],
    )
    sc_def = scorer.score_candidate(
        c_syn.morphemes, "γεύομαι θάνατος", exclude_synoptic_thomas=False
    )
    sc_mask = scorer.score_candidate(
        c_syn.morphemes, "γεύομαι θάνατος", exclude_synoptic_thomas=True
    )
    assert sc_def.phrases_retrieved > 0
    assert sc_mask.phrases_retrieved == 0
    assert sc_mask.tm_phrase_hit_rate == 0.0

    # Build-time exclusion skips Synoptic unit cleanly
    c_clean = _make_coptic(
        "john.6.11",
        [("ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "V", None, "root"), ("ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "N", 0, "nsubj")],
    )
    g_clean = _make_greek(
        "john.6.11",
        [("εἶπεν", "λέγω", "V-", "3AAI-S--"), ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-")],
    )
    c_syn_u = _make_coptic(
        "john.8.51", [("ϫⲓ", "ϫⲓ", "V", None, "root"), ("ϯⲡⲉ", "ϯⲡⲉ", "N", 0, "obj")]
    )
    g_syn_u = _make_greek("john.8.51", [("γεύσηται", "γεύομαι", "V-", "3AMS-S--")])
    idx_strict = BilingualRetrievalIndex.build_from_bitext(
        nt_pairs=[(c_clean, g_clean), (c_syn_u, g_syn_u)],
        ot_pairs=[],
        exclude_synoptic_thomas=True,
        precomputed_alignments=[[(0, 0), (1, 1)]],
    )
    assert idx_strict.metadata.nt_unit_count == 1
    assert idx_strict.metadata.nt_synoptic_unit_count == 0
    assert syn_key not in idx_strict.phrases


def test_contextual_sense_log_odds_discrimination_and_proposals() -> None:
    """Sense scorer cleanly separates ἄρτος+ζύμη vs μοιχός+ζύμη and pit vs find."""
    idx = _build_synthetic_index()
    scorer = RetrievalSenseScorer(idx)

    # 1. ⲛⲟⲉⲓⲕ in leaven (ⲑⲁⲃ / ζύμη) context -> ἄρτος beats μοιχός
    ms_loaves = _make_coptic(
        "probe.loaves",
        [
            ("ⲑⲁⲃ", "ⲑⲁⲃ", "N", 2, "obl"),
            ("ⲛⲟϭ", "ⲛⲟϭ", "N", 2, "amod"),
            ("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None, "root"),
        ],
    ).morphemes
    sc_artos = scorer.score_candidate(ms_loaves, "ζύμη μέγας ἄρτος")
    sc_moichos = scorer.score_candidate(ms_loaves, "ζύμη μέγας μοιχός")
    assert sc_artos.ctx_sense_log_odds > sc_moichos.ctx_sense_log_odds
    assert sc_moichos.ctx_sense_clash_pen > sc_artos.ctx_sense_clash_pen

    # 2. ⲛⲟⲉⲓⲕ in thief (ⲣⲉϥϫⲓⲟⲩⲉ / κλέπτης) + COP context -> μοιχός beats ἄρτος
    ms_adult = _make_coptic(
        "probe.adult",
        [
            ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N", 1, "nsubj"),
            ("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None, "root"),
            ("ⲡⲉ", "ⲡⲉ", "COP", 1, "cop"),
            ("ⲣⲉϥϫⲓⲟⲩⲉ", "ⲣⲉϥϫⲓⲟⲩⲉ", "N", 1, "conj"),
        ],
    ).morphemes
    sc_ad_ok = scorer.score_candidate(ms_adult, "ἄνθρωπος μοιχός εἰμί κλέπτης")
    sc_ad_bad = scorer.score_candidate(ms_adult, "ἄνθρωπος ἄρτος εἰμί κλέπτης")
    assert sc_ad_ok.ctx_sense_log_odds > sc_ad_bad.ctx_sense_log_odds
    assert sc_ad_bad.ctx_sense_clash_pen > sc_ad_ok.ctx_sense_clash_pen

    # 3. ϩⲉ + ⲉ ϩⲓⲉⲓⲧ (pit) -> πίπτω beats εὑρίσκω
    ms_pit = _make_coptic(
        "probe.pit",
        [
            ("ⲁ", "ⲁ", "APST", 1, "aux"),
            ("ϩⲉ", "ϩⲉ", "V", None, "root"),
            ("ⲉ", "ⲉ", "PREP", 3, "case"),
            ("ϩⲓⲉⲓⲧ", "ϩⲓⲉⲓⲧ", "N", 1, "obl"),
        ],
    ).morphemes
    sc_fall = scorer.score_candidate(ms_pit, "πίπτω εἰς βόθυνος")
    sc_find_wrong = scorer.score_candidate(ms_pit, "εὑρίσκω εἰς βόθυνος")
    assert sc_fall.ctx_sense_log_odds > sc_find_wrong.ctx_sense_log_odds
    assert sc_fall.tm_dep_hit_rate > sc_find_wrong.tm_dep_hit_rate

    # 4. Decode-time propose_sense_candidates ranks right sense #1 from Coptic alone
    props_loaves = scorer.propose_sense_candidates(ms_loaves, top_k=2)
    noeik_l = next(p for p in props_loaves if p.coptic_lemma == "ⲛⲟⲉⲓⲕ")
    assert noeik_l.candidates[0].greek_bare == norm_greek_lemma("ἄρτος")

    props_adult = scorer.propose_sense_candidates(ms_adult, top_k=2)
    noeik_a = next(p for p in props_adult if p.coptic_lemma == "ⲛⲟⲉⲓⲕ")
    assert noeik_a.candidates[0].greek_bare == norm_greek_lemma("μοιχός")

    props_pit = scorer.propose_sense_candidates(ms_pit, top_k=2)
    he_p = next(p for p in props_pit if p.coptic_lemma == "ϩⲉ")
    assert he_p.candidates[0].greek_bare == norm_greek_lemma("πίπτω")

    # 5. All output features stay strictly bounded
    for sc in (sc_artos, sc_moichos, sc_ad_ok, sc_ad_bad, sc_fall, sc_find_wrong):
        assert 0.0 <= sc.tm_phrase_hit_rate <= 1.0
        assert 0.0 <= sc.tm_dep_hit_rate <= 1.0
        assert 0.0 <= sc.tm_morph_hit_rate <= 1.0
        assert -4.0 <= sc.ctx_sense_log_odds <= 4.0
        assert 0.0 <= sc.ctx_sense_clash_pen <= 4.0


def test_zero_leakage_refusal_thomas_poxy_dev_holdout_and_blind() -> None:
    """Index builder must refuse Thomas, P.Oxy., NT dev/holdout, and blind corpus."""
    g_ok = _make_greek("john.1.1", [("λόγος", "λόγος", "N-", "----NSM-")])
    c_ok = _make_coptic("john.1.1", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None, "root")])

    # 1. Refuse Dilley Thomas unit_id & source_id
    c_thomas = _make_coptic(
        "thomas.96",
        [("ⲛⲟⲉⲓⲕ", "ⲛⲟⲉⲓⲕ", "N", None, "root")],
        source_id="dilley-thomas",
    )
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(c_thomas, g_ok)],
            ot_pairs=[],
            precomputed_alignments=[[(0, 0)]],
        )

    # 2. Refuse P.Oxy. fragment witness
    g_poxy = _make_greek(
        "poxy-654-dclp.1",
        [("λόγος", "λόγος", "N-", "----NSM-")],
        source_id="poxy-654-dclp",
    )
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(c_ok, g_poxy)],
            ot_pairs=[],
            precomputed_alignments=[[(0, 0)]],
        )

    # 3. Refuse NT dev / holdout via excluded_ids
    c_hold = _make_coptic("matthew.5.3", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None, "root")])
    g_hold = _make_greek("matthew.5.3", [("λόγος", "λόγος", "N-", "----NSM-")])
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(c_hold, g_hold)],
            ot_pairs=[],
            excluded_ids={"matthew.5.3"},
            precomputed_alignments=[[(0, 0)]],
        )

    # 4. Refuse Wave 1B Blind Corpus OT unit_id and bare Greek overlap
    c_blind = _make_coptic(
        "ot.Proverbs.30.12",
        [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N", None, "root")],
        source_id="sahidic-ot",
    )
    g_blind = _make_greek(
        "ot.Proverbs.30.12",
        [("ἔκγονον", "ἔκγονον", "N-", "----NSN-")],
        source_id="lxx-swete",
    )
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[],
            ot_pairs=[(c_blind, g_blind)],
            excluded_ids={"ot.Proverbs.30.12"},
            precomputed_alignments=[[(0, 0)]],
        )

    # 5. Refuse bare Greek text overlap in extra patristic sentences too
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(c_ok, g_ok)],
            ot_pairs=[],
            extra_greek_sentences=[("af.test.0", "apostolic-fathers", "ἔκγονον κακόν")],
            excluded_greek_bare={"εκγονον κακον"},
            precomputed_alignments=[[(0, 0)]],
        )


def test_retrieval_model_modules_sealed_from_eval_and_fragments() -> None:
    """AST scan: index.py and sense_scorer.py stay sealed from eval/fragments."""
    forbidden = ("fragments", "dclp_fragments", "fragment_clause_map", "eval")
    for fname in ("index.py", "sense_scorer.py"):
        py_file = RETRIEVAL_PKG_DIR / fname
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    segs = set(alias.name.split("."))
                    for bad in forbidden:
                        assert bad not in segs, f"{fname} imports {alias.name!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                segs = set(node.module.split("."))
                for bad in forbidden:
                    assert bad not in segs, f"{fname} imports {node.module!r}"


def test_ud_arc_extraction_handles_chunk_offset_seqs() -> None:
    """UD arc extraction resolves head_seq robustly on offset chunk slices."""
    ms = [
        CopticMorpheme(
            seq=10,
            group_seq=4,
            norm="ϩⲉ",
            lemma="ϩⲉ",
            pos="V",
            head_seq=None,
            dep_rel="root",
        ),
        CopticMorpheme(
            seq=11,
            group_seq=5,
            norm="ⲉ",
            lemma="ⲉ",
            pos="PREP",
            head_seq=12,
            dep_rel="case",
        ),
        CopticMorpheme(
            seq=12,
            group_seq=5,
            norm="ϩⲓⲉⲓⲧ",
            lemma="ϩⲓⲉⲓⲧ",
            pos="N",
            head_seq=10,
            dep_rel="obl",
        ),
    ]
    arcs = extract_coptic_ud_arcs(ms)
    toks = coptic_retrieval_tokens(ms)
    assert len(toks) == 3
    obl_arc = next(a for a in arcs if a.dep_rel == "obl")
    assert obl_arc.head_idx == 0
    assert obl_arc.child_idx == 2
    assert obl_arc.rel_with_case == "obl:ⲉ"


def test_saved_artifacts_zero_blind_overlap_if_present() -> None:
    """When tm_index.json.gz & blind_corpus.json exist locally, verify provenance."""
    summary_path = (
        REPO_ROOT / "data" / "experiments" / "retrieval_tm" / "eval_summary.json"
    )
    if not summary_path.is_file():
        pytest.skip("Wave 2E eval_summary.json not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    meta = summary["index_metadata"]
    assert meta["nt_unit_count"] == 7782
    assert meta["ot_unit_count"] == 17592
    assert meta["v5_nt_provenance_match"] is True
    assert meta["v5_ot_provenance_match"] is True
    assert meta["verified_zero_overlap_blind"] is True
