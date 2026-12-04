# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 1B challenge suite, scorers, and blind corpus zero-overlap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zetodos_thomas.eval.challenge_suite import (
    MODEL_V5_REL,
    TIER_STRICT_BITEXT,
    TIER_V5_SEQ2SEQ_LM_BT,
    ApophthegmataParallelAudit,
    BlindCorpusDataset,
    BlindCorpusItem,
    BlindProvenanceProof,
    ChallengeReport,
    ModelEvaluationBundle,
    _clean_swete_apparatus_greek,
    audit_apophthegmata_parallels,
    build_challenge_probes,
    build_fresh_blind_corpus,
    evaluate_blind_corpus,
    format_challenge_report_markdown,
    score_probe_output,
    summarize_challenge_results,
    verify_blind_corpus_zero_overlap,
)
from zetodos_thomas.ingest.holdouts import (
    HoldoutValidationError,
    assert_clean_training_unit,
)
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_inflector() -> tuple[GreekInflector, KoineAgreementCritic]:
    """Build a self-contained offline inflector + agreement critic for tests."""
    surface_analyses: dict[str, list[tuple[str, str, float]]] = {
        # Proper names
        "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", 0.0)],
        "Ἰησοῦ": [("Ἰησοῦς", "N-:----DSM-", 0.0)],
        "Ἰησοῦν": [("Ἰησοῦς", "N-:----ASM-", 0.0)],
        "Σίμων": [("Σίμων", "N-:----NSM-", 0.0)],
        "Σίμωνι": [("Σίμων", "N-:----DSM-", 0.0)],
        "Πέτρος": [("Πέτρος", "N-:----NSM-", 0.0)],
        "Πέτρῳ": [("Πέτρος", "N-:----DSM-", 0.0)],
        "Πετρῶν": [("Πέτρος", "N-:----GPM-", 0.0)],
        "Σαλώμη": [("Σαλώμη", "N-:----NSF-", 0.0)],
        "Σαλωμών": [("Σαλώμη", "N-:----GPF-", 0.0)],
        "Ἀδάμ": [("Ἀδάμ", "N-:----NSM-", 0.0)],
        "Ἰάκωβος": [("Ἰάκωβος", "N-:----NSM-", 0.0)],
        "Μαρίαν": [("Μαρία", "N-:----ASF-", 0.0)],
        "Μωϋσῆς": [("Μωϋσῆς", "N-:----NSM-", 0.0)],
        # Role-swap nouns & verbs
        "λέων": [("λέων", "N-:----NSM-", 0.0)],
        "λέοντα": [("λέων", "N-:----ASM-", 0.0)],
        "ἄνθρωπος": [("ἄνθρωπος", "N-:----NSM-", 0.0)],
        "ἄνθρωπον": [("ἄνθρωπος", "N-:----ASM-", 0.0)],
        "ἀνθρώπων": [("ἄνθρωπος", "N-:----GPM-", 0.0)],
        "φάγεται": [("ἐσθίω", "V-:3FDI-S--", 0.0)],
        "ἐσθίει": [("ἐσθίω", "V-:3PAI-S--", 0.0)],
        "μαθητής": [("μαθητής", "N-:----NSM-", 0.0)],
        "μαθητήν": [("μαθητής", "N-:----ASM-", 0.0)],
        "διδάσκαλος": [("διδάσκαλος", "N-:----NSM-", 0.0)],
        "διδάσκαλον": [("διδάσκαλος", "N-:----ASM-", 0.0)],
        "εἶδεν": [("ὁράω", "V-:3AAI-S--", 0.0)],
        "πατήρ": [("πατήρ", "N-:----NSM-", 0.0)],
        "πατέρα": [("πατήρ", "N-:----ASM-", 0.0)],
        "υἱός": [("υἱός", "N-:----NSM-", 0.0)],
        "υἱόν": [("υἱός", "N-:----ASM-", 0.0)],
        "ἀγαπᾷ": [("ἀγαπάω", "V-:3PAI-S--", 0.0)],
        "βασιλεύς": [("βασιλεύς", "N-:----NSM-", 0.0)],
        "βασιλέα": [("βασιλεύς", "N-:----ASM-", 0.0)],
        "δοῦλος": [("δοῦλος", "N-:----NSM-", 0.0)],
        "δοῦλον": [("δοῦλος", "N-:----ASM-", 0.0)],
        "ἐκάλεσεν": [("καλέω", "V-:3AAI-S--", 0.0)],
        # Morphology / polarity / senses / hallucination
        "λέγω": [("λέγω", "V-:1PAI-S--", 0.0)],
        "λέγει": [("λέγω", "V-:3PAI-S--", 0.0)],
        "εἶπεν": [("λέγω", "V-:3AAI-S--", 0.0)],
        "εἶπον": [("λέγω", "V-:3AAI-P--", 0.0)],
        "εἶδον": [("ὁράω", "V-:3AAI-P--", 0.0)],
        "ἀκούετε": [("ἀκούω", "V-:2PAI-P--", 0.0)],
        "ἀκούσῃ": [("ἀκούω", "V-:3AAS-S--", 0.0)],
        "ἤκουσεν": [("ἀκούω", "V-:3AAI-S--", 0.0)],
        "ζητοῦσιν": [("ζητέω", "V-:3PAI-P--", 0.0)],
        "ζητεῖτε": [("ζητέω", "V-:2PAD-P--", 0.0)],
        "οἴδαμεν": [("οἶδα", "V-:1XAI-P--", 0.0)],
        "οἶδα": [("οἶδα", "V-:1XAI-S--", 0.0)],
        "εὑρήσετε": [("εὑρίσκω", "V-:2FAI-P--", 0.0)],
        "εὗρεν": [("εὑρίσκω", "V-:3AAI-S--", 0.0)],
        "εὑρήσει": [("εὑρίσκω", "V-:3FAI-S--", 0.0)],
        "ἔπεσεν": [("πίπτω", "V-:3AAI-S--", 0.0)],
        "πέσητε": [("πίπτω", "V-:2AAS-P--", 0.0)],
        "ζήσεται": [("ζάω", "V-:3FMI-S--", 0.0)],
        "μακάριος": [("μακάριος", "A-:----NSM-", 0.0)],
        "μακαρία": [("μακάριος", "A-:----NSF-", 0.0)],
        "κοιλία": [("κοιλία", "N-:----NSF-", 0.0)],
        "ἄρτους": [("ἄρτος", "N-:----APM-", 0.0)],
        "ἄρτον": [("ἄρτος", "N-:----ASM-", 0.0)],
        "μοιχός": [("μοιχός", "N-:----NSM-", 0.0)],
        "ἔσχισεν": [("σχίζω", "V-:3AAI-S--", 0.0)],
        "ἔφθασεν": [("φθάνω", "V-:3AAI-S--", 0.0)],
        "θάνατος": [("θάνατος", "N-:----NSM-", 0.0)],
        "ἀποθανεῖται": [("ἀποθνῄσκω", "V-:3FMI-S--", 0.0)],
        "θεός": [("θεός", "N-:----NSM-", 0.0)],
        "φῶς": [("φῶς", "N-:----NSN-", 0.0)],
        "ἐστίν": [("εἰμί", "V-:3PAI-S--", 0.0)],
        "πόλιν": [("πόλις", "N-:----ASF-", 0.0)],
        "ἠγόρασεν": [("ἀγοράζω", "V-:3AAI-S--", 0.0)],
        "ἔδωκεν": [("δίδωμι", "V-:3AAI-S--", 0.0)],
        "πτωχοῖς": [("πτωχός", "A-:----DPM-", 0.0)],
        "φοβοῦ": [("φοβέομαι", "V-:2PND-S--", 0.0)],
        "ἐάν": [("ἐάν", "C-:--------", 0.0)],
        "οὐ": [("οὐ", "D-:--------", 0.0)],
        "οὐκ": [("οὐ", "D-:--------", 0.0)],
        "μή": [("μή", "D-:--------", 0.0)],
        "μήπως": [("μήπως", "C-:--------", 0.0)],
        "λόγον": [("λόγος", "N-:----ASM-", 0.0)],
        "οἶκος": [("οἶκος", "N-:----NSM-", 0.0)],
        "ὄρος": [("ὄρος", "N-:----ASN-", 0.0)],
    }
    paradigms = {
        (lem, sig): surf
        for surf, plist in surface_analyses.items()
        for lem, sig, _ in plist
    }
    inf = GreekInflector(
        paradigms=paradigms,
        coarse_paradigms={},
        lemma_genders={
            "ἄνθρωπος": "M",
            "κοιλία": "F",
            "λέων": "M",
            "θεός": "M",
            "φῶς": "N",
        },
        surface_analyses=surface_analyses,
    )
    critic = KoineAgreementCritic(inf, inf, extended_predicates=True)
    return inf, critic


def test_challenge_probes_structure_and_coverage() -> None:
    probes = build_challenge_probes()
    assert 35 <= len(probes) <= 50
    ids = [p.probe_id for p in probes]
    assert len(ids) == len(set(ids)), "probe_ids must be unique"

    expected_categories = {
        "proper_name_case_parity",
        "agent_patient_role_swap",
        "polarity_negation_scope",
        "morphological_contrasts",
        "polysemous_word_sense",
        "hallucination_omission",
    }
    cats = {p.category for p in probes}
    assert cats == expected_categories
    for cat in expected_categories:
        cat_probes = [p for p in probes if p.category == cat]
        assert len(cat_probes) >= 6, f"category {cat} has too few probes"

    for p in probes:
        assert p.coptic_unit.morphemes
        assert [m.seq for m in p.coptic_unit.morphemes] == list(
            range(len(p.coptic_unit.morphemes))
        )
        assert_clean_training_unit(
            p.coptic_unit.unit_id, source_id=p.coptic_unit.source_id
        )

    # Every role-swap and word-sense pair group must have 2 minimal-pair sides
    for cat in ("agent_patient_role_swap", "polysemous_word_sense"):
        groups: dict[str, int] = {}
        for p in probes:
            if p.category == cat:
                assert p.pair_group is not None
                groups[p.pair_group] = groups.get(p.pair_group, 0) + 1
        assert len(groups) == 4
        assert all(cnt == 2 for cnt in groups.values())


def test_scorers_proper_names_and_role_swaps() -> None:
    inf, critic = _make_mini_inflector()
    probes = {p.probe_id: p for p in build_challenge_probes()}

    # Category 1: Proper-name case & entity parity
    r_ok = score_probe_output(
        probes["pn_jesus_nom"], "εἶπεν Ἰησοῦς", analyzer=inf, critic=critic
    )
    assert r_ok.passed and r_ok.score == 1.0

    r_dup = score_probe_output(
        probes["pn_jesus_nom"], "εἶπεν Ἰησοῦς Ἰησοῦς", analyzer=inf, critic=critic
    )
    assert not r_dup.passed and any("count=2" in f for f in r_dup.failures)

    r_obl_wrong = score_probe_output(
        probes["pn_jesus_nom"], "εἶπεν τῷ Ἰησοῦ", analyzer=inf, critic=critic
    )
    assert not r_obl_wrong.passed

    r_dat_ok = score_probe_output(
        probes["pn_jesus_dat"], "εἶπον τῷ Ἰησοῦ", analyzer=inf, critic=critic
    )
    assert r_dat_ok.passed

    r_salome_pl = score_probe_output(
        probes["pn_salome_nom"], "εἶπεν Σαλωμών", analyzer=inf, critic=critic
    )
    assert not r_salome_pl.passed

    r_halluc_name = score_probe_output(
        probes["pn_adam_nom"], "Ἀδάμ καὶ Μωϋσῆς", analyzer=inf, critic=critic
    )
    assert not r_halluc_name.passed
    assert any("spurious" in f for f in r_halluc_name.failures)

    # Category 2: Agent / Patient role swap
    r_swap_a = score_probe_output(
        probes["swap_lion_eats_man"],
        "ὁ λέων φάγεται τὸν ἄνθρωπον",
        analyzer=inf,
        critic=critic,
    )
    r_swap_b = score_probe_output(
        probes["swap_man_eats_lion"],
        "ὁ ἄνθρωπος φάγεται τὸν λέοντα",
        analyzer=inf,
        critic=critic,
    )
    assert r_swap_a.passed and r_swap_b.passed

    # Swapping cases on lion-eats-man must FAIL
    r_swap_reversed = score_probe_output(
        probes["swap_lion_eats_man"],
        "ὁ ἄνθρωπος φάγεται τὸν λέοντα",
        analyzer=inf,
        critic=critic,
    )
    assert not r_swap_reversed.passed

    _, _, cats_good = summarize_challenge_results([r_swap_a, r_swap_b])
    assert cats_good["agent_patient_role_swap"].pair_consistency_rate == 1.0
    _, _, cats_bad = summarize_challenge_results([r_swap_reversed, r_swap_b])
    assert cats_bad["agent_patient_role_swap"].pair_consistency_rate == 0.0


def test_scorers_polarity_morph_senses_and_hallucination() -> None:
    inf, critic = _make_mini_inflector()
    probes = {p.probe_id: p for p in build_challenge_probes()}

    # Category 3: Polarity & negation scope
    assert score_probe_output(
        probes["pol_aff_know"], "οἶδα τὸν λόγον", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["pol_aff_know"], "οὐκ οἶδα τὸν λόγον", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["pol_neg_an_know"], "οὐκ οἶδα τὸν λόγον", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["pol_neg_an_know"], "μὴ οἶδα τὸν λόγον", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["pol_prohib_mpr"], "μὴ φοβοῦ", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["pol_prohib_mpr"], "οὐ φοβοῦ", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["pol_conj_mepos"], "μήπως πέσητε", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["pol_conj_mepos"], "οὐ πέσητε", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["pol_double_neg"],
        "οὐκ εἶδεν καὶ οὐκ ἔδωκεν",
        analyzer=inf,
        critic=critic,
    ).passed
    assert not score_probe_output(
        probes["pol_double_neg"], "οὐκ εἶδεν καὶ ἔδωκεν", analyzer=inf, critic=critic
    ).passed

    # Category 4: Morphological contrasts
    assert score_probe_output(
        probes["morph_1sg_verb"], "λέγω", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["morph_1sg_verb"], "λέγει", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["morph_pred_masc"],
        "μακάριος ὁ ἄνθρωπος",
        analyzer=inf,
        critic=critic,
    ).passed
    assert not score_probe_output(
        probes["morph_pred_masc"],
        "μακαρία ὁ ἄνθρωπος",
        analyzer=inf,
        critic=critic,
    ).passed
    assert score_probe_output(
        probes["morph_pred_fem"],
        "μακαρία ἡ κοιλία",
        analyzer=inf,
        critic=critic,
    ).passed
    assert score_probe_output(
        probes["morph_imp_and_fut"],
        "ζητεῖτε καὶ εὑρήσετε",
        analyzer=inf,
        critic=critic,
    ).passed
    assert score_probe_output(
        probes["morph_cond_eshope"],
        "ἐὰν ἀκούσῃ ζήσεται",
        analyzer=inf,
        critic=critic,
    ).passed

    # Category 5: Polysemous word-sense pairs
    assert score_probe_output(
        probes["sense_he_find"], "εὗρεν", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["sense_he_find"], "ἔπεσεν", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_he_fall_pit"], "ἔπεσεν", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_noeik_loaves"], "ἄρτους", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["sense_noeik_loaves"], "μοιχός", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_noeik_adulterer"], "μοιχός", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_poh_split"], "ἔσχισεν", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_poh_reach"], "ἔφθασεν", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_mou_noun"], "ὁ θάνατος τῶν ἀνθρώπων", analyzer=inf, critic=critic
    ).passed
    assert not score_probe_output(
        probes["sense_mou_noun"], "ἀποθανεῖται", analyzer=inf, critic=critic
    ).passed
    assert score_probe_output(
        probes["sense_mou_verb"], "ἀποθανεῖται", analyzer=inf, critic=critic
    ).passed

    # Category 6: Hallucination & omission
    assert score_probe_output(
        probes["ho_short_god_light"],
        "ὁ θεὸς φῶς ἐστίν",
        analyzer=inf,
        critic=critic,
    ).passed
    assert not score_probe_output(
        probes["ho_short_god_light"],
        "ὁ θεὸς φῶς ἐστίν Μωϋσῆς",
        analyzer=inf,
        critic=critic,
    ).passed
    assert score_probe_output(
        probes["ho_multiclause_3_city_bread"],
        "ὁ ἄνθρωπος πόλιν ἠγόρασεν ἄρτον καὶ ἔδωκεν τοῖς πτωχοῖς",
        analyzer=inf,
        critic=critic,
    ).passed
    # Dropping the third clause must fail
    r_drop = score_probe_output(
        probes["ho_multiclause_3_city_bread"],
        "ὁ ἄνθρωπος πόλιν ἠγόρασεν ἄρτον",
        analyzer=inf,
        critic=critic,
    )
    assert not r_drop.passed and any("dropped clause 3" in f for f in r_drop.failures)


def test_clean_swete_apparatus_greek_filters_corrupt_ocr() -> None:
    known = frozenset({"και", "ειδεν", "ο", "θεος", "κυριος", "δοξα", "λογος"})
    # Valid standalone and attested leading verse digits are stripped cleanly
    clean = _clean_swete_apparatus_greek(
        "59 καί εἶδεν 10ὁ θεός κύριος δόξα",
        known_surf_bare=known,
        known_lem_bare=known,
    )
    assert clean == "καί εἶδεν ὁ θεός κύριος δόξα"
    # OCR-corrupted leading digit '6δόν' where 'δόν' is unattested is rejected
    assert (
        _clean_swete_apparatus_greek(
            "καί εἶδεν 6δόν θεός κύριος δόξα",
            known_surf_bare=known,
            known_lem_bare=known,
        )
        is None
    )
    # Known OCR typo word is rejected
    assert (
        _clean_swete_apparatus_greek(
            "καί εἶδεν ὁ θεός κυρίρυ λόγος",
            known_surf_bare=known,
            known_lem_bare=known,
        )
        is None
    )


def test_verify_blind_corpus_zero_overlap_catches_leaks_and_evaluates_mock() -> None:
    inf, critic = _make_mini_inflector()
    cu = CopticUnit(
        unit_id="ot.Proverbs.30.12",
        source_id="scriptorium-sahidic-ot",
        book="ot.proverbs",
        chapter=30,
        verse=12,
        original_text="ⲡ ⲛⲟⲩⲧⲉ",
        normalized_text="ⲡ ⲛⲟⲩⲧⲉ",
        morphemes=[
            CopticMorpheme(seq=0, group_seq=0, norm="ⲡ", lemma="ⲡ", pos="ART"),
            CopticMorpheme(seq=1, group_seq=0, norm="ⲛⲟⲩⲧⲉ", lemma="ⲛⲟⲩⲧⲉ", pos="N"),
        ],
    )
    proof = BlindProvenanceProof(
        model_id="model-v5",
        ot_train_unit_count=1,
        ot_train_unit_ids_sha256="0" * 64,
        ot_train_sha256_verified=True,
        nt_train_unit_count=1,
        nt_train_unit_ids_sha256="1" * 64,
        nt_train_sha256_verified=True,
        swete_bt_count=1,
        patristic_bt_count=0,
        bt_cache_path="mock",
        eflomal_ot_pair_count=1,
        zero_overlap_with_v5_ot_train_ids=True,
        zero_overlap_with_v5_ot_train_greek=True,
        zero_overlap_with_v5_bt_greek=True,
        zero_overlap_tier1_with_v4_and_eflomal=True,
        zero_overlap_tier2_with_v5_all_clean_greek=True,
    )
    ap_audit = ApophthegmataParallelAudit(
        total_tt_files=0,
        files_with_greek_source_meta=0,
        local_greek_ap_available=False,
        used_in_v5_coptic_denoising=True,
        future_expansion_notes="mock",
    )
    item = BlindCorpusItem(
        unit_id="ot.Proverbs.30.12",
        book="Proverbs",
        chapter=30,
        verse=12,
        swete_ref="29.Proverbia.txt:24.35",
        genre="wisdom",
        tier=TIER_STRICT_BITEXT,
        coptic_text="ⲡ ⲛⲟⲩⲧⲉ",
        greek_reference="ὁ θεός φῶς ἐστίν",
        coptic_unit=cu,
    )
    ds = BlindCorpusDataset(
        total_count=1,
        tier_counts={TIER_STRICT_BITEXT: 1},
        genre_counts={"wisdom": 1},
        book_counts={"Proverbs": 1},
        provenance_proof=proof,
        apophthegmata_audit=ap_audit,
        items=[item],
    )

    # Clean verification passes
    verify_blind_corpus_zero_overlap(
        ds,
        v5_ot_train_ids={"ot.Genesis.1.1"},
        v5_ot_train_greek_bare={"εν αρχη"},
        v5_bt_greek_bare={"αλλος λογος"},
        v5_swete_clean_bare=set(),
        v4_ot_ids={"ot.Genesis.1.1"},
        eflomal_ot_ids={"ot.Genesis.1.1"},
        nt_all_ids={"john.1.1"},
    )
    # Injected overlap with v5 ot_train ID raises
    with pytest.raises(ValueError, match="leaks training unit_id"):
        verify_blind_corpus_zero_overlap(
            ds,
            v5_ot_train_ids={"ot.Proverbs.30.12"},
            v5_ot_train_greek_bare=set(),
            v5_bt_greek_bare=set(),
            v5_swete_clean_bare=set(),
            v4_ot_ids=set(),
            eflomal_ot_ids=set(),
            nt_all_ids=set(),
        )
    # Injected overlap with v5 BT Greek raises
    with pytest.raises(ValueError, match="matches v5 BT cache"):
        verify_blind_corpus_zero_overlap(
            ds,
            v5_ot_train_ids=set(),
            v5_ot_train_greek_bare=set(),
            v5_bt_greek_bare={"ο θεος φως εστιν"},
            v5_swete_clean_bare=set(),
            v4_ot_ids=set(),
            eflomal_ot_ids=set(),
            nt_all_ids=set(),
        )
    # Injected Thomas unit raises HoldoutValidationError
    bad_ds = ds.model_copy(
        update={"items": [item.model_copy(update={"unit_id": "thomas.1"})]}
    )
    with pytest.raises(HoldoutValidationError):
        verify_blind_corpus_zero_overlap(
            bad_ds,
            v5_ot_train_ids=set(),
            v5_ot_train_greek_bare=set(),
            v5_bt_greek_bare=set(),
            v5_swete_clean_bare=set(),
            v4_ot_ids=set(),
            eflomal_ot_ids=set(),
            nt_all_ids=set(),
        )

    # Mock perfect echo decoder scores 1.0 across ordered lemma F1, surface F1, chrF++
    class _EchoDecoder:
        def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
            words = ["ὁ", "θεός", "φῶς", "ἐστίν"]
            toks = [
                GeneratedToken(
                    seq=i,
                    surface=w,
                    lemma=inf.analyze_surface(w)[0][0],
                    morph=inf.analyze_surface(w)[0][1],
                )
                for i, w in enumerate(words)
            ]
            return GeneratedUnit(
                unit_id=unit.unit_id,
                coptic_source_id=unit.source_id,
                coptic_text=unit.normalized_text,
                greek_text=" ".join(words),
                tokens=toks,
            )

    ov, by_tier, by_genre, samples = evaluate_blind_corpus(
        _EchoDecoder(), ds, analyzer=inf, critic=critic
    )
    assert ov.unit_count == 1
    assert ov.ordered_content_lemma_f1 == 1.0
    assert ov.ordered_inflected_surface_f1 == 1.0
    assert ov.chrf_pp == 1.0
    assert TIER_STRICT_BITEXT in by_tier
    assert "wisdom" in by_genre
    assert len(samples) == 1

    # Markdown formatter renders cleanly
    report = ChallengeReport(
        blind_corpus_summary={
            "total_count": 1,
            "tier_counts": ds.tier_counts,
            "genre_counts": ds.genre_counts,
            "book_counts": ds.book_counts,
        },
        provenance_proof=proof,
        apophthegmata_audit=ap_audit,
        models={
            "mock": ModelEvaluationBundle(
                model_id="mock",
                beam_size=4,
                device="cpu",
                elapsed_seconds=0.1,
                challenge_probe_count=0,
                challenge_passed_count=0,
                challenge_overall_pass_rate=0.0,
                challenge_overall_mean_score=0.0,
                blind_overall=ov,
                blind_by_tier=by_tier,
                blind_by_genre=by_genre,
            )
        },
    )
    md = format_challenge_report_markdown(report)
    assert "Fresh Blind Corpus" in md
    assert "mock" in md


def test_real_blind_corpus_cryptographic_zero_overlap_against_model_v5() -> None:
    """Verify live Fresh Blind Corpus against model-v5 provenance SHA-256 & BT cache."""
    v5_prov_path = REPO_ROOT / MODEL_V5_REL / "training-provenance.json"
    ot_zip = REPO_ROOT / "data/downloads/sahidic-ot/sahidic.ot_TT.zip"
    bt_cache = REPO_ROOT / "data/downloads/.cache-bt-v5-clean-pat1-b3-ex0.json"
    if not (v5_prov_path.is_file() and ot_zip.is_file() and bt_cache.is_file()):
        pytest.skip("Local downloads or model-v5 provenance unavailable")

    prov = json.loads(v5_prov_path.read_text(encoding="utf-8"))
    ds = build_fresh_blind_corpus(REPO_ROOT)

    assert ds.total_count >= 80
    assert ds.tier_counts.get(TIER_STRICT_BITEXT, 0) >= 40
    assert ds.tier_counts.get(TIER_V5_SEQ2SEQ_LM_BT, 0) >= 40
    assert len(ds.genre_counts) == 4
    assert len(ds.book_counts) >= 10

    # Cryptographic provenance parity with frozen model-v5/training-provenance.json
    assert ds.provenance_proof.ot_train_sha256_verified is True
    assert ds.provenance_proof.ot_train_unit_count == prov["ot_train_unit_count"]
    assert (
        ds.provenance_proof.ot_train_unit_ids_sha256 == prov["ot_train_unit_ids_sha256"]
    )
    assert ds.provenance_proof.nt_train_sha256_verified is True
    assert (
        ds.provenance_proof.nt_train_unit_ids_sha256 == prov["nt_train_unit_ids_sha256"]
    )
    assert ds.provenance_proof.swete_bt_count == prov["extra"]["swete_bt_count"]
    assert ds.provenance_proof.patristic_bt_count == prov["extra"]["patristic_bt_count"]
    assert ds.provenance_proof.zero_overlap_with_v5_ot_train_ids is True
    assert ds.provenance_proof.zero_overlap_with_v5_bt_greek is True
    assert ds.provenance_proof.zero_overlap_tier1_with_v4_and_eflomal is True
    assert ds.provenance_proof.zero_overlap_tier2_with_v5_all_clean_greek is True

    # Apophthegmata audit confirms local CC-BY-4.0 files & Greek parallel metadata
    ap = audit_apophthegmata_parallels(REPO_ROOT)
    assert ap.total_tt_files == 126
    assert ap.files_with_greek_source_meta >= 80
    assert ap.local_greek_ap_available is False
