# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v3 Coptic representation modes (R0/R1/R2/R3) and EXIST fixes."""

from __future__ import annotations

from zetodos_thomas.coptic.representation import (
    V2CopticFormatter,
    format_dual_coptic,
    format_raw_bound_groups_from_text,
    format_raw_bound_groups_from_unit,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit


def _sample_unit() -> CopticUnit:
    morphs = [
        CopticMorpheme(group_seq=0, norm="ⲡⲁⲓ", lemma="ⲡⲁⲓ", pos="PDEM"),
        CopticMorpheme(group_seq=1, norm="ⲉⲧⲉ", lemma="ⲉⲧⲉⲣⲉ", pos="CREL"),
        CopticMorpheme(group_seq=1, norm="ⲩⲛⲧⲏ", lemma="ⲟⲩⲛⲧⲁ", pos="EXIST"),
        CopticMorpheme(group_seq=1, norm="ⲧⲛ", lemma="ⲛⲧⲱⲧⲛ", pos="PPERO"),
        CopticMorpheme(group_seq=1, norm="ϥ", lemma="ⲛⲧⲟϥ", pos="PPERO"),
        CopticMorpheme(group_seq=2, norm="ⲛ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(group_seq=2, norm="ⲣⲉϥⲧⲟⲟⲩ", lemma="ⲣⲉϥⲧⲟⲟⲩ", pos="N"),
    ]
    return CopticUnit(
        unit_id="test.rep.1",
        source_id="unit-test",
        book="test",
        chapter=1,
        verse=1,
        original_text="ⲡⲁⲓ ⲉⲧⲉⲩⲛⲧⲏⲧⲛϥ ⲛⲣⲉϥⲧⲟⲟⲩ",
        normalized_text="ⲡⲁⲓ ⲉⲧⲉ ⲩⲛⲧⲏ ⲧⲛ ϥ ⲛ ⲣⲉϥⲧⲟⲟⲩ",
        morphemes=morphs,
    )


def test_existential_ynthy_canonicalizes_to_ounthy() -> None:
    fmt = V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset())
    u = _sample_unit()
    r0 = fmt.format_unit(u)
    assert "ουντη" in r0.split()
    assert "υντη" not in r0.split()


def test_raw_bound_groups_zero_analyzer_matches_unit_groups() -> None:
    u = _sample_unit()
    from_text = format_raw_bound_groups_from_text("ⲡⲁⲓ ⲉⲧⲉⲩⲛ̅ⲧⲏⲧⲛ̅ϥ̅ ⲛ̅ⲣⲉϥⲧⲟⲟⲩ.")
    from_unit = format_raw_bound_groups_from_unit(u, prefer_original_text=False)
    from_orig = format_raw_bound_groups_from_unit(u, prefer_original_text=True)
    assert from_text == "παι ετευντητνϥ νρεϥτοου"
    assert from_unit == from_text
    assert from_orig == from_text


def test_structured_bound_groups_and_dual_formatting() -> None:
    fmt = V2CopticFormatter(
        norm_pos_counts={("ⲧⲟⲟⲩ", "V"): 10},
        greek_verb_stems=frozenset(),
    )
    u = _sample_unit()
    r2 = fmt.format_unit_structured(u)
    assert r2 == "παι | ετε ουντη τν ϥ | ν ρεϥ τοου"

    r1 = format_raw_bound_groups_from_unit(u)
    dual_full = format_dual_coptic(r1, r2)
    dual_dropped = format_dual_coptic(r1, None)
    assert dual_full == f"<RAW> {r1} <MORPH> {r2}"
    assert dual_dropped == f"<RAW> {r1}"
