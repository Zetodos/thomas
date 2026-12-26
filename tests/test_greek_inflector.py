# SPDX-License-Identifier: Apache-2.0
"""Tests for the empirical + rule-based Koine Greek surface analyzer."""

from __future__ import annotations

from pathlib import Path

import pytest

from zetodos_thomas.morphology.greek_inflector import GreekInflector


@pytest.mark.corpus
def test_morphgnt_genders_and_swete_surface_analysis(morphgnt_dir: Path) -> None:
    inf = GreekInflector.build(morphgnt_dir=morphgnt_dir)
    assert inf.lemma_gender("ἀνατολή") == "F"
    assert inf.lemma_gender("πνεῦμα") == "N"
    assert inf.lemma_gender("βασιλεύς") == "M"

    # Surface analyzer recovers lemmas cleanly for Swete LXX forms
    parses = inf.analyze_surface("ἐποίησεν")
    assert any(lem == "ποιέω" for lem, _m, _lp in parses)

    for raw, exp_lem, exp_pos in (
        ("πρωὶ", "πρωΐ", {"D-"}),
        ("ἐπʼ", "ἐπί", {"P-"}),
        ("ΕΝ", "ἐν", {"P-"}),
        ("ἐπεφέρετο", "ἐπιφέρω", {"V-"}),
        ("ἀλλοφύλων", "ἀλλόφυλος", {"N-", "A-"}),
    ):
        sw_parses = inf.analyze_surface(raw)
        assert sw_parses[0][0] == exp_lem
        assert sw_parses[0][1].pos in exp_pos


def test_analyzer_parses_third_decl_and_regular_verb_forms() -> None:
    inf = GreekInflector(
        paradigms={
            ("ποιμήν", "N-:----NSM-"): "ποιμήν",
            ("ποιμήν", "N-:----ASM-"): "ποιμένα",
            ("φρέαρ", "N-:----GSN-"): "φρέατος",
        },
        coarse_paradigms={},
        lemma_genders={"ποιμήν": "M", "φρέαρ": "N", "τρυγών": "F"},
        surface_analyses={
            "ποιμήν": [("ποιμήν", "N-:----NSM-", 0.0)],
            "ποιμένα": [("ποιμήν", "N-:----ASM-", 0.0)],
            "φρέατος": [("φρέαρ", "N-:----GSN-", 0.0)],
        },
        known_lemmas={
            "ποιμην": ("ποιμήν", "N-"),
            "φρεαρ": ("φρέαρ", "N-"),
            "σπειρω": ("σπείρω", "V-"),
            "τρυγων": ("τρυγών", "N-"),
            "θεριζω": ("θερίζω", "V-"),
        },
    )
    assert inf.analyze_surface("ποιμένι")[0][0] == "ποιμήν"
    assert inf.analyze_surface("φρέατι")[0][0] == "φρέαρ"
    # Exact known citation lemmas & regular -σω / -εύων / -άζων verb parsing
    assert inf.analyze_surface("σπείρω")[0][0] == "σπείρω"
    assert inf.analyze_surface("σπείρω")[0][1].pos == "V-"
    assert inf.analyze_surface("τρυγών")[0][0] == "τρυγών"
    assert inf.analyze_surface("τρυγών")[0][1].case == "N"
    assert inf.analyze_surface("θερίσω")[0][0] == "θερίζω"
    sit_lem, sit_mf, _ = inf.analyze_surface("σιτεύων")[0]
    assert sit_lem == "σιτεύω"
    assert sit_mf.pos == "V-" and sit_mf.mood == "P" and sit_mf.case == "N"
    assert sit_mf.number == "S" and sit_mf.gender == "M"
