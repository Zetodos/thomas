# SPDX-License-Identifier: Apache-2.0
"""Tests for upgraded OOV Greek morphology, multi-parse I/O, and KoineMorphTagger."""

from __future__ import annotations

from pathlib import Path

import pytest

from zetodos_thomas.ingest.holdouts import HoldoutValidationError, load_nt_split
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"
MORPHGNT_DIR = REPO_ROOT / "data" / "downloads" / "morphgnt-sblgnt"
SPLIT_PATH = REPO_ROOT / "data" / "training" / "splits" / "nt-split-v1.json"
TRAINED_TAGGER_PATH = (
    REPO_ROOT / "data" / "experiments" / "greek_tagger" / "morph_tagger.json"
)


def _unit(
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
                id=f"{unit_id}.{idx}",
                unit_id=unit_id,
                seq=idx,
                surface=surf,
                normalized=surf,
                lemma=lem,
                morph=GreekMorphFeatures.from_morphgnt(pos, code),
            )
        )
    text = " ".join(r[0] for r in rows)
    return GreekUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=1,
        verse=1,
        original_text=text,
        normalized_text=text,
        tokens=toks,
    )


def test_upgraded_oov_verb_suffixes_and_temporal_deaugmentation() -> None:
    known = {
        "λυω": ("λύω", "V-"),
        "πιστευω": ("πιστεύω", "V-"),
        "θαυμαζω": ("θαυμάζω", "V-"),
        "κρινω": ("κρίνω", "V-"),
        "ελεγχω": ("ἐλέγχω", "V-"),
        "ακουω": ("ἀκούω", "V-"),
        "ελπιζω": ("ἐλπίζω", "V-"),
        "ομολογεω": ("ὁμολογέω", "V-"),
        "αιτεω": ("αἰτέω", "V-"),
        "ποιεω": ("ποιέω", "V-"),
    }
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas=known,
    )
    legacy = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas=known,
    )
    legacy.engine_generation = "legacy"

    # 1sg/2sg/1pl/2pl/3pl aorist active indicative
    for form, exp_sig in (
        ("ἔλυσα", "V-:1AAI-S--"),
        ("ἔλυσας", "V-:2AAI-S--"),
        ("ἐλύσαμεν", "V-:1AAI-P--"),
        ("ἐλύσατε", "V-:2AAI-P--"),
        ("ἔλυσαν", "V-:3AAI-P--"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == "λύω" and mf.signature() == exp_sig for lem, mf, _ in parses
        ), f"Expected ('λύω', {exp_sig}) for {form}, got {parses}"

    # Present & aorist active subjunctives (iota subscript distinguishes -ῃ/-ῃς)
    for form, exp_lem, exp_sig in (
        ("κρίνῃς", "κρίνω", "V-:2PAS-S--"),
        ("κρίνῃ", "κρίνω", "V-:3PAS-S--"),
        ("κρίνωμεν", "κρίνω", "V-:1PAS-P--"),
        ("κρίνητε", "κρίνω", "V-:2PAS-P--"),
        ("λύσω", "λύω", "V-:1AAS-S--"),
        ("θαυμάσῃς", "θαυμάζω", "V-:2AAS-S--"),
        ("θαυμάσῃ", "θαυμάζω", "V-:3AAS-S--"),
        ("λύσωμεν", "λύω", "V-:1AAS-P--"),
        ("λύσητε", "λύω", "V-:2AAS-P--"),
        ("λύσωσιν", "λύω", "V-:3AAS-P--"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.signature() == exp_sig for lem, mf, _ in parses
        ), f"Expected ({exp_lem}, {exp_sig}) for {form}, got {parses}"

    # Aorist passive singular & subjunctive
    for form, exp_lem, exp_sig in (
        ("ἐλύθην", "λύω", "V-:1API-S--"),
        ("ἐλύθης", "λύω", "V-:2API-S--"),
        ("ἐλύθη", "λύω", "V-:3API-S--"),
        ("λυθῶ", "λύω", "V-:1APS-S--"),
        ("λυθῇς", "λύω", "V-:2APS-S--"),
        ("ἐλεγχθῇ", "ἐλέγχω", "V-:3APS-S--"),
        ("λυθῶσιν", "λύω", "V-:3APS-P--"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.signature() == exp_sig for lem, mf, _ in parses
        ), f"Expected ({exp_lem}, {exp_sig}) for {form}, got {parses}"
    # Polytonic iota-subscript guard: ἐλύθη (ind) != subj, ἐλεγχθῇ (subj) != ind
    assert not any(mf.mood == "S" for _, mf, _ in inf.analyze_surface("ἐλύθη"))
    assert not any(mf.mood == "I" for _, mf, _ in inf.analyze_surface("ἐλεγχθῇ"))

    # Perfect active indicative & participles (with reduplication stripping)
    for form, exp_lem, exp_sig in (
        ("λέλυκα", "λύω", "V-:1XAI-S--"),
        ("λέλυκας", "λύω", "V-:2XAI-S--"),
        ("λέλυκεν", "λύω", "V-:3XAI-S--"),
        ("λελύκαμεν", "λύω", "V-:1XAI-P--"),
        ("λελύκατε", "λύω", "V-:2XAI-P--"),
        ("λελύκασιν", "λύω", "V-:3XAI-P--"),
        ("πεπίστευκα", "πιστεύω", "V-:1XAI-S--"),
        ("λελυκώς", "λύω", "V-:-XAPNSM-"),
        ("λελυκότος", "λύω", "V-:-XAPGSM-"),
        ("λελυκότες", "λύω", "V-:-XAPNPM-"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.signature() == exp_sig for lem, mf, _ in parses
        ), f"Expected ({exp_lem}, {exp_sig}) for {form}, got {parses}"

    # Aorist active & passive participles
    for form, exp_lem, exp_sig in (
        ("λύσας", "λύω", "V-:-AAPNSM-"),
        ("λύσαντος", "λύω", "V-:-AAPGSM-"),
        ("λύσαντα", "λύω", "V-:-AAPASM-"),
        ("λύσαντες", "λύω", "V-:-AAPNPM-"),
        ("λυθείς", "λύω", "V-:-APPNSM-"),
        ("λυθέντος", "λύω", "V-:-APPGSM-"),
        ("λυθέντες", "λύω", "V-:-APPNPM-"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.signature() == exp_sig for lem, mf, _ in parses
        ), f"Expected ({exp_lem}, {exp_sig}) for {form}, got {parses}"

    # Temporal augment de-augmentation: η->α/ε, ω->ο, ῃ->αι/ει
    for form, exp_lem, exp_sig in (
        ("ἤκουσα", "ἀκούω", "V-:1AAI-S--"),
        ("ἤλπισα", "ἐλπίζω", "V-:1AAI-S--"),
        ("ὡμολόγησα", "ὁμολογέω", "V-:1AAI-S--"),
        ("ᾐτήσαμεν", "αἰτέω", "V-:1AAI-P--"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.signature() == exp_sig for lem, mf, _ in parses
        ), (
            f"Temporal de-aug failed for {form}: "
            f"expected ({exp_lem}, {exp_sig}), got {parses}"
        )

    # Legacy gating keeps pre-v5 behavior frozen
    assert legacy.analyze_surface("ἤκουσα")[0][0] != "ἀκούω"
    assert legacy.analyze_surface("λελυκώς")[0][0] != "λύω"


def test_upgraded_oov_nouns_third_decl_iota_sub_and_multiparse_syncretism() -> None:
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={
            "βασιλεία": "F",
            "πόλις": "F",
            "βασιλεύς": "M",
            "σάρξ": "F",
            "ἐλπίς": "F",
            "ἄρχων": "M",
            "τέκνον": "N",
            "λόγος": "M",
        },
        surface_analyses={
            "καλή": [("καλός", "A-:----NSF-", -0.2)],
            "ὑμετέρᾳ": [("ὑμέτερος", "A-:----DSF-", -0.3)],
        },
        known_lemmas={
            "βασιλεια": ("βασιλεία", "N-"),
            "πολις": ("πόλις", "N-"),
            "βασιλευς": ("βασιλεύς", "N-"),
            "σαρξ": ("σάρξ", "N-"),
            "ελπις": ("ἐλπίς", "N-"),
            "αρχων": ("ἄρχων", "N-"),
            "τεκνον": ("τέκνον", "N-"),
            "λογος": ("λόγος", "N-"),
            "καλος": ("καλός", "A-"),
            "υμετερος": ("ὑμέτερος", "A-"),
            "τεκνω": ("τεκνόω", "V-"),
            "λογω": ("λογόω", "V-"),
        },
    )

    # 3rd-declension endings (-ες, -ας, -ος, -ι, -α, -σι/-σιν, -εως, -εῖς)
    for form, exp_lem, exp_case, exp_num in (
        ("ἄρχοντες", "ἄρχων", "N", "P"),
        ("ἄρχοντας", "ἄρχων", "A", "P"),
        ("σαρκός", "σάρξ", "G", "S"),
        ("σαρκί", "σάρξ", "D", "S"),
        ("ἐλπίδα", "ἐλπίς", "A", "S"),
        ("σαρξίν", "σάρξ", "D", "P"),
        ("πόλεως", "πόλις", "G", "S"),
        ("βασιλεῖς", "βασιλεύς", "N", "P"),
    ):
        parses = inf.analyze_surface(form)
        assert any(
            lem == exp_lem and mf.case == exp_case and mf.number == exp_num
            for lem, mf, _ in parses
        ), f"Expected {exp_lem} ({exp_case}{exp_num}) for {form}, got {parses}"

    # Polytonic feminine dative singular (-ᾳ, -ῃ) vs nominative (-α, -η)
    dat_bas = inf.analyze_surface("βασιλείᾳ")
    assert any(
        lem == "βασιλεία" and mf.signature() == "N-:----DSF-" for lem, mf, _ in dat_bas
    )
    assert not any(mf.case == "N" for _, mf, _ in dat_bas)

    # Bare homograph guard: καλῇ (iota sub) must NOT be shadowed by attested καλή (NSF)
    dat_kal = inf.analyze_surface("καλῇ")
    assert dat_kal[0][0] == "καλός" and dat_kal[0][1].signature() == "A-:----DSF-"

    # Bare homograph guard: ὑμετέρα (no iota sub) != ὑμετέρᾳ (DSF)
    nom_hum = inf.analyze_surface("ὑμετέρα")
    nom_hum_sigs = {mf.signature() for lem, mf, _ in nom_hum if lem == "ὑμέτερος"}
    assert "A-:----NSF-" in nom_hum_sigs
    assert "A-:----DSF-" not in nom_hum_sigs

    # Multi-parse syncretism (NO first-rule short-circuiting!):
    # Syncretic OOV -ον adjective returns ASM, NSN, ASN (not a 2sg verb imperative!)
    kalon = inf.analyze_surface("καλόν")
    kalon_sigs = {mf.signature() for lem, mf, _ in kalon if lem == "καλός"}
    assert {"A-:----ASM-", "A-:----NSN-", "A-:----ASN-"} <= kalon_sigs
    assert not any(mf.mood == "D" for _, mf, _ in kalon)

    # Syncretic OOV -ας feminine noun returns BOTH GSF and APF
    bas_as = inf.analyze_surface("βασιλείας")
    bas_sigs = {mf.signature() for lem, mf, _ in bas_as if lem == "βασιλεία"}
    assert {"N-:----GSF-", "N-:----APF-"} <= bas_sigs


def test_multi_analyzer_json_roundtrip_and_zero_leakage(tmp_path: Path) -> None:
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={"σῶμα": "N", "λόγος": "M"},
        surface_analyses={
            "σῶμα": [
                ("σῶμα", "N-:----NSN-", -0.5),
                ("σῶμα", "N-:----ASN-", -0.9),
            ],
            "αὐτῶν": [
                ("αὐτός", "RP:----GPM-", -0.1),
                ("αὐτός", "RP:----GPN-", -2.5),
                ("αὐτός", "RP:----GPF-", -2.9),
                ("αὐτός", "A-:----GPN-", -4.5),
            ],
        },
        known_lemmas={"σωμα": ("σῶμα", "N-"), "λογος": ("λόγος", "N-")},
    )
    out_path = inf.save_multi_analyzer_json(tmp_path / "multi-analyzer.json")
    reloaded = GreekInflector.load_multi_analyzer_json(out_path)
    # All 4 parses preserved (no 3-parse truncation!)
    assert len(reloaded.analyze_surface("αὐτῶν")) == 4
    assert {mf.signature() for _, mf, _ in reloaded.analyze_surface("σῶμα")} == {
        "N-:----NSN-",
        "N-:----ASN-",
    }
    assert reloaded.lemma_gender("σῶμα") == "N"

    # Zero-leakage refusal on build_multi_parse_index_from_morphgnt
    if MORPHGNT_DIR.is_dir():
        with pytest.raises(HoldoutValidationError):
            GreekInflector.build_multi_parse_index_from_morphgnt(
                morphgnt_dir=MORPHGNT_DIR,
                include_unit_ids={"thomas.1"},
            )
        with pytest.raises(HoldoutValidationError):
            GreekInflector.build_multi_parse_index_from_morphgnt(
                morphgnt_dir=MORPHGNT_DIR,
                include_unit_ids={"poxy-654-dclp.1"},
            )
        with pytest.raises(HoldoutValidationError):
            GreekInflector.build_multi_parse_index_from_morphgnt(
                morphgnt_dir=MORPHGNT_DIR,
                include_unit_ids={"john.3.16"},
                exclude_unit_ids={"john.3.16"},
            )


def test_tagger_train_save_load_and_neuter_disambiguation_synthetic(
    tmp_path: Path,
) -> None:
    # Build a small clean synthetic Koine training set demonstrating neuter N vs A
    train_units = [
        _unit(
            "john.1.1",
            [
                ("τὸ", "ὁ", "RA:----NSN-"),
                ("σῶμά", "σῶμα", "N-:----NSN-"),
                ("ἐστιν", "εἰμί", "V-:3PAI-S--"),
                ("καλόν", "καλός", "A-:----NSN-"),
            ],
        ),
        _unit(
            "john.1.2",
            [
                ("τὸ", "ὁ", "RA:----NSN-"),
                ("πνεῦμά", "πνεῦμα", "N-:----NSN-"),
                ("ἐστιν", "εἰμί", "V-:3PAI-S--"),
                ("ἀγαθόν", "ἀγαθός", "A-:----NSN-"),
            ],
        ),
        _unit(
            "john.1.3",
            [
                ("ὁ", "ὁ", "RA:----NSM-"),
                ("υἱὸς", "υἱός", "N-:----NSM-"),
                ("βλέπει", "βλέπω", "V-:3PAI-S--"),
                ("τὸ", "ὁ", "RA:----ASN-"),
                ("σῶμα", "σῶμα", "N-:----ASN-"),
            ],
        ),
        _unit(
            "john.1.4",
            [
                ("εἰς", "εἰς", "P-:--------"),
                ("τὸ", "ὁ", "RA:----ASN-"),
                ("πνεῦμα", "πνεῦμα", "N-:----ASN-"),
            ],
        ),
        _unit(
            "john.1.5",
            [
                ("βλέπω", "βλέπω", "V-:1PAI-S--"),
                ("τὸ", "ὁ", "RA:----ASN-"),
                ("τέκνον", "τέκνον", "N-:----ASN-"),
            ],
        ),
        _unit(
            "john.1.6",
            [
                ("ἐὰν", "ἐάν", "C-:--------"),
                ("λύσω", "λύω", "V-:1AAS-S--"),
                ("τὸ", "ὁ", "RA:----ASN-"),
                ("σῶμα", "σῶμα", "N-:----ASN-"),
            ],
        ),
        _unit(
            "john.1.7",
            [
                ("λύσω", "λύω", "V-:1FAI-S--"),
                ("τὸ", "ὁ", "RA:----ASN-"),
                ("τέκνον", "τέκνον", "N-:----ASN-"),
            ],
        ),
    ] * 4

    tagger = KoineMorphTagger.train(
        train_units, epochs=6, jackknife_folds=1, seed=42, min_weight=0.0
    )
    model_path = tagger.save_json(tmp_path / "mini_tagger.json")
    reloaded = KoineMorphTagger.load_json(model_path)

    # Empty & punctuation handling
    assert reloaded.tag_sentence([]) == []
    punct_res = reloaded.tag_sentence(["εἰς", "τὸ", "πνεῦμα", "."])
    assert len(punct_res) == 4
    assert punct_res[1][1].signature() == "RA:----ASN-"
    assert punct_res[2][1].signature() == "N-:----ASN-"

    # Neuter Nominative (copula) vs Neuter Accusative (transitive + masc subject)
    nom_res = reloaded.tag_sentence(["τὸ", "σῶμά", "ἐστιν", "καλόν"])
    acc_res = reloaded.tag_sentence(["ὁ", "υἱὸς", "βλέπει", "τὸ", "σῶμα"])
    assert tagger.tag_sentence(["τὸ", "σῶμά", "ἐστιν", "καλόν"]) == nom_res
    assert nom_res[0][1].case == "N" and nom_res[1][1].case == "N"
    assert acc_res[3][1].case == "A" and acc_res[4][1].case == "A"

    # Mood disambiguation: ἐάν + λύσω (1AAS-S) vs standalone λύσω (1FAI-S)
    subj_res = reloaded.tag_sentence(["ἐὰν", "λύσω", "τὸ", "σῶμα"])
    fut_res = reloaded.tag_sentence(["λύσω", "τὸ", "τέκνον"])
    assert subj_res[1][1].mood == "S"
    assert fut_res[0][1].mood == "I" and fut_res[0][1].tense == "F"


def test_tagger_refuses_thomas_poxy_dev_and_holdout_units() -> None:
    good = _unit("john.1.1", [("λόγος", "λόγος", "N-:----NSM-")])
    # Refuses Gospel of Thomas unit_id and source_id
    with pytest.raises(HoldoutValidationError):
        KoineMorphTagger.train(
            [
                good,
                _unit(
                    "thomas.1",
                    [("λόγος", "λόγος", "N-:----NSM-")],
                    source_id="dilley-thomas",
                ),
            ]
        )
    # Refuses P.Oxy. fragment unit_id and source_id
    with pytest.raises(HoldoutValidationError):
        KoineMorphTagger.train(
            [
                good,
                _unit(
                    "poxy-654-dclp.1",
                    [("λόγος", "λόγος", "N-:----NSM-")],
                    source_id="poxy-654-dclp",
                ),
            ]
        )
    # Refuses explicitly excluded dev/holdout unit IDs
    if SPLIT_PATH.is_file():
        split = load_nt_split(SPLIT_PATH)
        dev_id = next(
            uid
            for p in split.passages
            if p.role is PassageRole.DEV
            for uid in p.unit_ids
        )
        hold_id = next(
            uid
            for p in split.passages
            if p.role is PassageRole.HOLDOUT
            for uid in p.unit_ids
        )
        with pytest.raises(HoldoutValidationError):
            KoineMorphTagger.train(
                [_unit(dev_id, [("λόγος", "λόγος", "N-:----NSM-")])],
                excluded_ids={dev_id, hold_id},
            )
        with pytest.raises(HoldoutValidationError):
            KoineMorphTagger.train(
                [_unit(hold_id, [("λόγος", "λόγος", "N-:----NSM-")])],
                excluded_ids={dev_id, hold_id},
            )


def test_trained_morphgnt_tagger_artifact_disambiguates_koine_syncretisms() -> None:
    if (MODEL_V5_DIR / "morph-tagger-meta.json.gz").is_file():
        tagger = KoineMorphTagger.load_shards(MODEL_V5_DIR)
    elif TRAINED_TAGGER_PATH.is_file():
        tagger = KoineMorphTagger.load_json(TRAINED_TAGGER_PATH)
    else:
        pytest.skip("Trained tagger artifact not present in model-v5 or experiments")
    assert tagger.metadata.get("train_unit_count") == 7782

    # 1. Neuter Nom vs Acc across copula, passive, prep, transitive, and 1sg verb
    cop = tagger.tag_sentence(["τὸ", "σῶμά", "ἐστιν", "καλόν"])
    assert cop[0][1].signature() == "RA:----NSN-"
    assert cop[1][1].signature() == "N-:----NSN-"

    pas = tagger.tag_sentence(["τὰ", "ἔργα", "ἐφανερώθη"])
    assert pas[0][1].signature() == "RA:----NPN-"
    assert pas[1][1].signature() == "N-:----NPN-"

    prep = tagger.tag_sentence(["εἰς", "τὸ", "πνεῦμα"])
    assert prep[1][1].signature() == "RA:----ASN-"
    assert prep[2][1].signature() == "N-:----ASN-"

    subj_obj = tagger.tag_sentence(["ὁ", "υἱὸς", "ποιεῖ", "τὰ", "ἔργα"])
    assert subj_obj[3][1].signature() == "RA:----APN-"
    assert subj_obj[4][1].signature() == "N-:----APN-"

    first_sg = tagger.tag_sentence(["βλέπω", "τὸ", "τέκνον"])
    assert first_sg[1][1].signature() == "RA:----ASN-"
    assert first_sg[2][1].signature() == "N-:----ASN-"

    # 2. Ambiguous particles/pronouns: οὗ vs οὐ, ἡ/ἤ/ᾗ/ᾖ, αὐτή vs αὕτη, τίς vs τις
    hou_ou = tagger.tag_sentence(["οὗ", "οὐκ", "ἔστιν", "κλέπτης"])
    assert hou_ou[0][0] == "ὅς" and hou_ou[0][1].pos == "RR"
    assert hou_ou[1][0] == "οὐ" and hou_ou[1][1].pos == "D-"

    eta = tagger.tag_sentence(
        ["ἡ", "γυνὴ", "ἐὰν", "ᾖ", "ἐν", "ᾗ", "πόλει", "ἤ", "οἰκίᾳ"]
    )
    assert eta[0][1].pos == "RA"
    assert eta[3][0] == "εἰμί" and eta[3][1].mood == "S"
    assert eta[5][0] == "ὅς" and eta[5][1].signature() == "RR:----DSF-"
    assert eta[7][0] == "ἤ" and eta[7][1].pos == "C-"

    aute = tagger.tag_sentence(["αὕτη", "ἐστὶν", "ἡ", "γυνὴ", "καὶ", "αὐτὴ", "εἶπεν"])
    assert aute[0][0] == "οὗτος" and aute[0][1].pos == "RD"
    assert aute[5][0] == "αὐτός" and aute[5][1].pos == "RP"

    tis = tagger.tag_sentence(["τίς", "ἐστιν", "ἄνθρωπός", "τις"])
    assert tis[0][0] == "τίς" and tis[3][0] == "τις"

    # 3. Verb mood after ἐάν / ἵνα / οὐ μή and indicative with explicit subject
    subjs = tagger.tag_sentence(
        ["ἐὰν", "ποιήσωσιν", "ἵνα", "κρίνῃ", "καὶ", "οὐ", "μὴ", "θαυμάσῃς"]
    )
    assert subjs[1][1].mood == "S"
    assert subjs[3][1].mood == "S"
    assert subjs[7][1].mood == "S"

    ind_2p = tagger.tag_sentence(["ὑμεῖς", "ποιεῖτε", "τὰ", "ἔργα"])
    assert ind_2p[1][1].signature() == "V-:2PAI-P--"
    assert ind_2p[3][1].signature() == "N-:----APN-"
