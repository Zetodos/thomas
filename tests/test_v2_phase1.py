# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & integration tests for v2 Phase 1 foundation modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from zetodos_thomas.coptic.horner_norm import (
    extract_horner_bound_groups,
    normalize_horner_bound_group,
)
from zetodos_thomas.coptic.representation import (
    TAG_EX,
    TAG_NEG,
    TAG_NUM,
    TAG_V,
    TAG_VS,
    V2CopticFormatter,
)
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.scriptorium_lit import (
    is_open_commercial_license,
    parse_tt_bound_group_sentences,
)
from zetodos_thomas.lexicon.ccl_multisense import (
    MultiSenseCclLexicon,
    build_strongs_multisense_bridge,
)
from zetodos_thomas.lexicon.koine_loan_gen import (
    build_koine_loan_training_pairs,
    harvest_koine_loan_inventory,
    has_initial_rough_breathing,
    is_greek_loan_token,
    polytonic_to_coptic_loan_surface,
    verb_lemma_to_coptic_borrowing_stems,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_horner_nomina_sacra_expansion_has_zero_diaeresis_false_positives() -> None:
    assert normalize_horner_bound_group("ⲓ̅ⲥ̅") == "ⲓⲏⲥⲟⲩⲥ"
    assert normalize_horner_bound_group("ⲡⲉϫⲉⲓ̅ⲥ̅") == "ⲡⲉϫⲉⲓⲏⲥⲟⲩⲥ"
    assert normalize_horner_bound_group("ϩⲙ̅ⲡⲉⲭ̅ⲥ̅") == "ϩⲙⲡⲉⲭⲣⲓⲥⲧⲟⲥ"
    assert normalize_horner_bound_group("ⲙ̅ⲡⲉⲡ̅ⲛ̅ⲁ̅") == "ⲙⲡⲉⲡⲛⲉⲩⲙⲁ"
    assert normalize_horner_bound_group("ϩⲛⲑⲓⲗⲏⲙ") == "ϩⲛⲑⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ"
    # Diaeresis `ⲓ̈` on `ⲡⲟⲗⲓ̈ⲥ` and normal endings `ⲡϫⲟⲉⲓⲥ` / `ⲁϫⲓⲥ` must NEVER expand
    assert normalize_horner_bound_group("ⲙⲡⲟⲗⲓ̈ⲥ") == "ⲙⲡⲟⲗⲓⲥ"
    assert normalize_horner_bound_group("ⲡϫⲟⲉⲓⲥ") == "ⲡϫⲟⲉⲓⲥ"
    assert normalize_horner_bound_group("ⲁϫⲓⲥ") == "ⲁϫⲓⲥ"
    groups = extract_horner_bound_groups("ⲡⲉϫⲉⲓ̅ⲥ̅. ⲙ̅ⲡⲟⲗⲓ̈ⲥ ϩⲙ̅ⲡⲉⲭ̅ⲥ̅")
    assert groups == ["ⲡⲉϫⲉⲓⲏⲥⲟⲩⲥ", "ⲙⲡⲟⲗⲓⲥ", "ϩⲙⲡⲉⲭⲣⲓⲥⲧⲟⲥ"]


def test_scriptorium_license_filter_rejects_nc_nd_and_none() -> None:
    assert is_open_commercial_license("CC-BY 4.0")
    assert is_open_commercial_license(
        "<a href='https://creativecommons.org/licenses/by-sa/4.0/'>CC-BY-SA 4.0</a>"
    )
    assert not is_open_commercial_license(
        "<a href='https://creativecommons.org/licenses/by-nc-sa/4.0/'>"
        "CC BY-NC-SA 4.0</a>"
    )
    assert not is_open_commercial_license("CC-BY-ND 4.0")
    assert not is_open_commercial_license("NONE")
    assert not is_open_commercial_license("")


def test_parse_tt_bound_group_sentences() -> None:
    tt = """
<meta corpus="test" license="CC-BY 4.0" segmentation="gold" tagging="gold">
<translation translation="In the beginning">
<orig_group orig_group="ϩⲛⲧⲁⲣⲭⲏ">
<norm_group norm_group="ϩⲛⲧⲁⲣⲭⲏ">
<norm xml:id="u1" pos="PREP" lemma="ϩⲛ" norm="ϩⲛ">ϩⲛ</norm>
<norm xml:id="u2" pos="ART" lemma="ⲡ" norm="ⲧ">ⲧ</norm>
<norm xml:id="u3" pos="N" lemma="ⲁⲣⲭⲏ" lang="Greek" norm="ⲁⲣⲭⲏ">ⲁⲣⲭⲏ</norm>
</norm_group>
</orig_group>
</translation>
"""
    sents = parse_tt_bound_group_sentences(
        tt,
        doc_id="lit.test.1",
        corpus="test",
        source_id="scriptorium-sahidic-lit",
        is_gold_seg=True,
        is_gold_tag=True,
    )
    assert len(sents) == 1
    assert len(sents[0].groups) == 1
    assert sents[0].groups[0].orig_group == "ϩⲛⲧⲁⲣⲭⲏ"
    assert [m[0] for m in sents[0].groups[0].morphemes] == ["ϩⲛ", "ⲧ", "ⲁⲣⲭⲏ"]
    assert sents[0].groups[0].morphemes[2][3] == "Greek"


def test_v2_representation_disambiguates_homographs_and_canonicalizes(
    tmp_path: Path,
) -> None:
    counts = {
        ("ⲧⲟⲟⲩ", "N"): 400,
        ("ⲧⲟⲟⲩ", "V"): 12,
        ("ⲙⲣⲣⲉ", "N"): 50,
        ("ⲙⲉ", "V"): 500,
        ("ⲛⲉϩ", "N"): 150,
        ("ⲛⲟⲩϩⲉ", "V"): 20,
        ("ⲉⲓϣⲉ", "V"): 30,
        ("ϣⲟⲟⲡ", "VSTAT"): 500,
        ("ϣⲱⲡⲉ", "V"): 900,
        ("ⲁϩⲟ", "N"): 80,
        ("ⲕⲱⲕ", "V"): 15,
        ("ⲧⲁⲗⲟ", "V"): 40,
        ("ⲉⲓⲱ", "V"): 25,
        ("ϩⲟⲙⲛⲧ", "N"): 30,
        ("ⲉⲣⲱⲧⲉ", "N"): 20,
    }
    fmt = V2CopticFormatter(
        norm_pos_counts=counts,
        greek_verb_stems=frozenset({"ⲡⲁⲣⲁⲧⲏⲣⲉⲓ", "ⲭⲣⲱ", "ϩⲩⲃⲣⲓⲍⲉ"}),
        use_pos_tags=True,
    )

    # 1. Cross-POS homographs cleanly separated
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲧⲟⲟⲩ", lemma="ⲧⲟⲟⲩ", pos="N")
    ) == ["τοου"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲧⲟⲟⲩ", lemma="ⲧⲟⲟⲩ", pos="V")
    ) == [TAG_V, "τοου"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲥⲉ", lemma="ⲥⲉ", pos="NUM")
    ) == [TAG_NUM, "σε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲥⲉ", lemma="ⲛⲧⲟⲟⲩ", pos="PPERS")
    ) == ["σε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲙⲛ", lemma="ⲙⲛ", pos="EXIST")
    ) == [TAG_EX, "μμν"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲧⲙ", lemma="ⲧⲙ", pos="NEG")
    ) == [TAG_NEG, "τμ"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲉⲧⲙ", lemma="ⲛⲧⲱⲧⲛ", pos="PPERS")
    ) == ["ετετν"]

    # 2. Rare statives canonicalize to `<VS> lemma`, frequent statives stay intact
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲟϣⲉ", lemma="ⲉⲓϣⲉ", pos="VSTAT")
    ) == [TAG_VS, "ειϣε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϣⲟⲟⲡ", lemma="ϣⲱⲡⲉ", pos="VSTAT")
    ) == [TAG_VS, "ϣοοπ"]

    # 3. Same-POS lemma & Subakhmimic orthographic canonicalization
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲙⲣⲣⲉ", lemma="ⲙⲉ", pos="V")
    ) == [TAG_V, "με"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲛⲉϩ", lemma="ⲛⲟⲩϩⲉ", pos="V")
    ) == [TAG_V, "νουϩε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲉϩⲱⲣ", lemma="ⲁϩⲟ", pos="N")
    ) == ["αϩο"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲕⲉⲕ", lemma="ⲕⲱⲕ", pos="V")
    ) == [TAG_V, "κωκ"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲧⲉⲗⲟ", lemma="ⲧⲉⲗⲟ", pos="V")
    ) == [TAG_V, "ταλο"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲉⲓⲱⲉ", lemma="ⲉⲓⲱⲉ", pos="V")
    ) == [TAG_V, "ειω"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϩⲟⲙⲧ", lemma="ϩⲟⲙⲧ", pos="N")
    ) == ["ϩομντ"]

    # 4. Uniform light-verb & derivational splitting
    assert fmt.format_morpheme(
        CopticMorpheme(
            group_seq=0, norm="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", lemma="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", pos="V", lang="Greek"
        )
    ) == ["ρ", TAG_V, "παρατηρει"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲣⲭⲣⲱ", lemma="ⲣⲭⲣⲱ", pos="V")
    ) == ["ρ", TAG_V, "χρω"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲣϩⲩⲃⲣⲓⲍⲉ", lemma="ⲣϩⲩⲃⲣⲓⲍⲉ", pos="V")
    ) == ["ρ", TAG_V, "ϩυβριζε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲣⲉϥⲧⲟⲟⲩ", lemma="ⲣⲉϥⲧⲟⲟⲩ", pos="N")
    ) == ["ρεϥ", TAG_V, "τοου"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϫⲓⲉⲣⲱⲧⲉ", lemma="ϫⲓⲉⲣⲱⲧⲉ", pos="V")
    ) == [TAG_V, "ϫι", "ερωτε"]

    # 5. JSON save/load roundtrip
    out_p = tmp_path / "fmt.json"
    fmt.save_json(out_p)
    reloaded = V2CopticFormatter.load_json(out_p)
    u = CopticUnit(
        unit_id="test.1",
        source_id="test",
        book="test",
        chapter=1,
        verse=1,
        original_text="",
        normalized_text="",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", lemma="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", pos="V"),
            CopticMorpheme(group_seq=1, norm="ⲧⲟⲟⲩ", lemma="ⲧⲟⲟⲩ", pos="V"),
        ],
    )
    assert reloaded.format_unit(u) == "ρ <V> παρατηρει <V> τοου"

    # 6. Default tag-free v2.1 mode: unified script + `ⲙⲛ/EXIST -> ⲙⲙⲛ` + deriv aug
    fmt_clean = V2CopticFormatter(
        norm_pos_counts=counts,
        greek_verb_stems=frozenset({"ⲡⲁⲣⲁⲧⲏⲣⲉⲓ", "ⲭⲣⲱ", "ϩⲩⲃⲣⲓⲍⲉ"}),
    )
    assert fmt_clean.use_pos_tags is False
    assert fmt_clean.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲙⲛ", lemma="ⲙⲛ", pos="EXIST")
    ) == ["μμν"]
    assert fmt_clean.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲙⲛ", lemma="ⲙⲛ", pos="PREP")
    ) == ["μν"]
    assert fmt_clean.format_morpheme(
        CopticMorpheme(
            group_seq=0, norm="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", lemma="ⲣⲡⲁⲣⲁⲧⲏⲣⲉⲓ", pos="V", lang="Greek"
        )
    ) == ["ρ", "παρατηρει"]
    assert fmt_clean.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲣⲉϥⲧⲟⲟⲩ", lemma="ⲣⲉϥⲧⲟⲟⲩ", pos="N")
    ) == ["ρεϥ", "τοου"]


def test_koine_loan_orthography_and_tokenizer_guard() -> None:
    assert has_initial_rough_breathing("ὅλως")
    assert has_initial_rough_breathing("ἡμέρα")
    assert has_initial_rough_breathing("ὑβρίζω")
    assert not has_initial_rough_breathing("ἀνάγκη")
    assert polytonic_to_coptic_loan_surface("ὅλως") == "ϩολως"
    assert polytonic_to_coptic_loan_surface("ἑρμηνεία") == "ϩερμηνεια"

    assert "παρατηρει" in verb_lemma_to_coptic_borrowing_stems("παρατηρέω")
    assert "επιθυμει" in verb_lemma_to_coptic_borrowing_stems("ἐπιθυμέω")
    assert "ϩυβριζε" in verb_lemma_to_coptic_borrowing_stems("ὑβρίζω")
    assert "παραγε" in verb_lemma_to_coptic_borrowing_stems("παράγω")
    assert "χρω" in verb_lemma_to_coptic_borrowing_stems("χράομαι")

    known = frozenset({"ολως", "υβριζω", "ερμηνεια", "παραγω", "δυναμις", "εμπορος"})
    # Every Greek loanword — including rough-breathing `ϩ` loans — MUST be protected
    assert is_greek_loan_token("▁παραγε", known_greek_bare_words=known)
    assert is_greek_loan_token("▁ϩολως", known_greek_bare_words=known)
    assert is_greek_loan_token("▁ϩυβριζε", known_greek_bare_words=known)
    assert is_greek_loan_token("▁ϩερμηνεια", known_greek_bare_words=known)
    assert is_greek_loan_token("▁δυναμις", known_greek_bare_words=known)
    # Native Coptic tokens MUST NOT be blocked
    assert not is_greek_loan_token("▁ϣαϫε", known_greek_bare_words=known)
    assert not is_greek_loan_token("▁ϩητ", known_greek_bare_words=known)
    assert not is_greek_loan_token("▁τοου", known_greek_bare_words=known)
    assert not is_greek_loan_token("▁ⲧⲟⲟⲩ", known_greek_bare_words=known)
    assert not is_greek_loan_token("<V>", known_greek_bare_words=known)


@pytest.mark.corpus
def test_multisense_ccl_preserves_all_homograph_senses_and_strongs_bridge(
    ccl_xml: Path, strongs_xml: Path
) -> None:
    ccl = MultiSenseCclLexicon.from_tei_xml(ccl_xml)

    # Every previously truncated homograph MUST retain ALL distinct senses!
    sir_en = " | ".join(ccl.all_english_senses("ⲥⲓⲣ", "N")).lower()
    assert "butter" in sir_en and "leaven" in sir_en
    assert not ccl.is_monosemous("ⲥⲓⲣ", "N")

    soi_en = " | ".join(ccl.all_english_senses("ⲥⲟⲓ", "N")).lower()
    assert "back" in soi_en and "beam" in soi_en
    assert not ccl.is_monosemous("ⲥⲟⲓ", "N")

    je_en = " | ".join(ccl.all_english_senses("ϫⲏ", "N")).lower()
    assert "bowl" in je_en and "speck" in je_en

    shote_en = " | ".join(ccl.all_english_senses("ϣⲱⲧⲉ", "N")).lower()
    assert "well" in shote_en and "dough" in shote_en

    mese_en = " | ".join(ccl.all_english_senses("ⲙⲏⲥⲉ", "N")).lower()
    assert "child-birth" in mese_en and "usury" in mese_en

    # Cross-POS separation: `ⲧⲟⲟⲩ/N`=mountain, `ⲧⲟⲟⲩ/V`=buy (both monosemous)
    assert "mountain" in " ".join(ccl.all_english_senses("ⲧⲟⲟⲩ", "N")).lower()
    assert "buy" in " ".join(ccl.all_english_senses("ⲧⲟⲟⲩ", "V")).lower()
    assert ccl.is_monosemous("ⲧⲟⲟⲩ", "N")
    assert ccl.is_monosemous("ⲧⲟⲟⲩ", "V")

    # Strong's bridge recovers previously missed & truncated senses cleanly!
    bridge = build_strongs_multisense_bridge(ccl, strongs_xml)
    by_key = {(r.coptic_orth, r.coarse_pos): r for r in bridge}
    assert ("ⲁⲃⲱ", "N") in by_key
    assert any(
        g in by_key[("ⲁⲃⲱ", "N")].greek_lemmas
        for g in ("σαγήνη", "δίκτυον", "ἀμφίβληστρον")
    )
    assert "ζύμη" in by_key[("ⲥⲓⲣ", "N")].greek_lemmas
    assert "δοκός" in by_key[("ⲥⲟⲓ", "N")].greek_lemmas
    assert "φύραμα" in by_key[("ϣⲱⲧⲉ", "N")].greek_lemmas
    assert "τόκος" in by_key[("ⲙⲏⲥⲉ", "N")].greek_lemmas
    assert "ἀγοράζω" in by_key[("ⲧⲟⲟⲩ", "V")].greek_lemmas
    assert by_key[("ⲧⲟⲟⲩ", "V")].is_monosemous
    assert "γωνία" in by_key[("ⲕⲱϩ", "N")].greek_lemmas
    assert "ἐκδύω" in by_key[("ⲕⲱⲕ", "V")].greek_lemmas
    assert "ἐκκρέμαμαι" in by_key[("ⲉⲓϣⲉ", "V")].greek_lemmas


@pytest.mark.corpus
def test_koine_loan_inventory_covers_unattested_verbs_and_rough_breathing(
    morphgnt_dir: Path, blind_policy_v6: BlindExclusionPolicy
) -> None:
    inv = harvest_koine_loan_inventory(
        repo_root=REPO_ROOT, blind_policy=blind_policy_v6
    )
    assert len(inv.verb_lemmas) >= 2200
    assert len(inv.rough_breathing_surfaces) >= 1000
    # Verify previously-OOV Koine verbs are in the universal Coptic verb stem set
    for stem in (
        "ⲡⲁⲣⲁⲧⲏⲣⲉⲓ",
        "ⲉⲡⲓⲑⲩⲙⲉⲓ",
        "ⲡⲁⲣⲁⲅⲉ",
        "ⲇⲓⲁⲕⲟⲛⲉⲓ",
        "ϩⲩⲃⲣⲓⲍⲉ",
        "ⲧⲏⲣⲉⲓ",
        "ⲭⲣⲱ",
        "ⲡⲁⲣⲁⲓⲧⲉⲓ",
        "ⲡⲁⲣⲁⲇⲉⲭⲉ",
    ):
        assert stem in inv.coptic_verb_stems, f"missing Koine verb stem {stem}"
    pairs = build_koine_loan_training_pairs(inv, max_rough_pairs=500)
    assert any(src == "ρ παρατηρει" for src, _ in pairs)
    assert any(src == "ϩολως" for src, _ in pairs)
