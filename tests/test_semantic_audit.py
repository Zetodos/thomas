# SPDX-License-Identifier: Apache-2.0
"""Unit tests for granular semantic faithfulness & hard regression gate."""

from __future__ import annotations

from zetodos_thomas.eval.semantic_audit import (
    audit_corpus_semantics,
    audit_unit_semantics,
    count_coptic_negations,
    extract_coptic_1st_2nd_persons,
    summarize_semantic_audit_dict,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
)


class _StubInflector(GreekInflector):
    """Minimal offline GreekInflector stub for deterministic unit testing."""

    def __init__(self) -> None:
        super().__init__(
            paradigms={},
            coarse_paradigms={},
            lemma_genders={},
            surface_analyses={},
        )
        self._table: dict[str, tuple[str, GreekMorphFeatures]] = {
            "εἶπεν": (
                "λέγω",
                GreekMorphFeatures(
                    pos="V-", person="3", tense="A", voice="A", mood="I", number="S"
                ),
            ),
            "ἔχετε": (
                "ἔχω",
                GreekMorphFeatures(
                    pos="V-", person="2", tense="P", voice="A", mood="I", number="P"
                ),
            ),
            "ἐρωτήσωμεν": (
                "ἐρωτάω",
                GreekMorphFeatures(
                    pos="V-", person="1", tense="A", voice="A", mood="S", number="P"
                ),
            ),
            "ἐρωτήσωσιν": (
                "ἐρωτάω",
                GreekMorphFeatures(
                    pos="V-", person="3", tense="A", voice="A", mood="S", number="P"
                ),
            ),
            "γνώσονται": (
                "γινώσκω",
                GreekMorphFeatures(
                    pos="V-", person="3", tense="F", voice="D", mood="I", number="P"
                ),
            ),
            "θεραπεύετε": (
                "θεραπεύω",
                GreekMorphFeatures(
                    pos="V-", person="2", tense="P", voice="A", mood="I", number="P"
                ),
            ),
            "θεραπεύεσθε": (
                "θεραπεύω",
                GreekMorphFeatures(
                    pos="V-", person="2", tense="P", voice="P", mood="I", number="P"
                ),
            ),
            "κόσμον": (
                "κόσμος",
                GreekMorphFeatures(pos="N-", case="A", number="S", gender="M"),
            ),
            "λίθον": (
                "λίθος",
                GreekMorphFeatures(pos="N-", case="A", number="S", gender="M"),
            ),
            "ξύλον": (
                "ξύλον",
                GreekMorphFeatures(pos="N-", case="A", number="S", gender="N"),
            ),
            "λόγος": (
                "λόγος",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
            "πατήρ": (
                "πατήρ",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
            "υἱός": (
                "υἱός",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
            "βασιλεία": (
                "βασιλεία",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="F"),
            ),
            "οὐρανός": (
                "οὐρανός",
                GreekMorphFeatures(pos="N-", case="N", number="S", gender="M"),
            ),
        }

    def analyze_surface(
        self, surface: str
    ) -> list[tuple[str, GreekMorphFeatures, float]]:
        hit = self._table.get(surface.strip(".,;·"))
        if hit is not None:
            return [(hit[0], hit[1], 0.0)]
        return []


def _mk_unit(uid: str, specs: list[tuple[str, str, str | None]]) -> CopticUnit:
    morphs = [
        CopticMorpheme(
            group_seq=i,
            norm=norm,
            lemma=norm,
            pos=pos,
            lang=lang,
        )
        for i, (norm, pos, lang) in enumerate(specs)
    ]
    txt = " ".join(s[0] for s in specs)
    return CopticUnit(
        unit_id=uid,
        source_id="unit-test",
        book="test",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        morphemes=morphs,
    )


def test_coptic_negation_counts_circumfix_and_negative_existential() -> None:
    # Circumfix `ⲛ ... ⲁⲛ` must count as 1, negative EXIST `ⲙⲛⲧⲏ` as 1, `ⲟⲩⲇⲉ` as 1
    u = _mk_unit(
        "test.neg.1",
        [
            ("ⲛ", "NEG", None),
            ("ⲧⲉⲧⲛ", "PPERS", None),
            ("ⲥⲟⲟⲩⲛ", "V", None),
            ("ⲁⲛ", "NEG", None),
            ("ⲟⲩⲇⲉ", "CONJ", "Greek"),
            ("ⲙⲛⲧⲏ", "EXIST", None),
            ("ⲧⲛ", "PPERO", None),
        ],
    )
    assert count_coptic_negations(u.morphemes) == 3


def test_coptic_lemma_disambiguates_tn_2pl_vs_1pl() -> None:
    # `ⲧⲛ/PPERS` with lemma `ⲛⲧⲱⲧⲛ` is 2PL (e.g. `ⲙⲡⲉ-ⲧⲛ`), NOT 1PL!
    m_2p = CopticMorpheme(group_seq=0, norm="ⲧⲛ", lemma="ⲛⲧⲱⲧⲛ", pos="PPERS")
    m_1p = CopticMorpheme(group_seq=1, norm="ⲧⲛ", lemma="ⲁⲛⲟⲛ", pos="PPERS")
    assert extract_coptic_1st_2nd_persons([m_2p]) == {"2P"}
    assert extract_coptic_1st_2nd_persons([m_1p]) == {"1P"}


def test_polarity_inversion_caught() -> None:
    inf = _StubInflector()
    u = _mk_unit(
        "test.pol.1",
        [
            ("ⲙⲛⲧⲏ", "EXIST", None),
            ("ⲧⲛ", "PPERO", None),
            ("ⲕⲟⲥⲙⲟⲥ", "N", "Greek"),
        ],
    )
    bad = audit_unit_semantics(u, "ἔχετε τὸν κόσμον", inflector=inf)
    good = audit_unit_semantics(u, "οὐκ ἔχετε τὸν κόσμον", inflector=inf)
    assert bad.polarity_mismatch is True
    assert good.polarity_mismatch is False


def test_person_number_swap_and_dropped_object_caught() -> None:
    inf = _StubInflector()
    # Coptic: 3pl asking 2pl (`ⲧⲏⲩⲧⲛ`)
    u = _mk_unit(
        "test.pn.1",
        [
            ("ϫⲛⲉ", "V", None),
            ("ⲧⲏⲩⲧⲛ", "PPERO", None),
        ],
    )
    assert extract_coptic_1st_2nd_persons(u.morphemes) == {"2P"}
    # Flipped to 1pl (`ἐρωτήσωμεν ὑμᾶς`) -> flags spurious 1P
    bad_1p = audit_unit_semantics(u, "ἐὰν ἐρωτήσωμεν ὑμᾶς", inflector=inf)
    assert "1P" in bad_1p.spurious_1st_2nd_persons
    # Dropped `ὑμᾶς` (`τότε γνώσονται`) -> flags missing 2P
    bad_drop = audit_unit_semantics(u, "τότε γνώσονται", inflector=inf)
    assert "2P" in bad_drop.missing_1st_2nd_persons
    # Faithful (`ἐὰν ἐρωτήσωσιν ὑμᾶς`) -> clean!
    good = audit_unit_semantics(u, "ἐὰν ἐρωτήσωσιν ὑμᾶς", inflector=inf)
    assert good.missing_1st_2nd_persons == ()
    assert good.spurious_1st_2nd_persons == ()


def test_severe_omission_and_reference_verb_voice() -> None:
    inf = _StubInflector()
    u = _mk_unit(
        "test.om.1",
        [
            ("ⲡⲱϩ", "V", None),
            ("ϣⲉ", "N", None),
            ("ϥⲓ", "V", None),
            ("ⲱⲛⲉ", "N", None),
            ("ϣⲁϫⲉ", "N", None),
            ("ⲉⲓⲱⲧ", "N", None),
            ("ϣⲏⲣⲉ", "N", None),
        ],
    )
    om = audit_unit_semantics(u, "λίθον", inflector=inf)
    assert om.severe_omission is True

    # Voice flip: active gold `θεραπεύετε` vs passive pred `θεραπεύεσθε`
    u_v = _mk_unit("test.voice.1", [("ⲑⲉⲣⲁⲡⲉⲩⲉ", "V", "Greek")])
    rep = audit_corpus_semantics(
        [u_v],
        {"test.voice.1": "θεραπεύεσθε"},
        inflector=inf,
        references={"test.voice.1": "θεραπεύετε"},
    )
    assert rep.ref_verb_voice_accuracy == 0.0
    assert rep.ref_verb_person_num_accuracy == 1.0
    summ = summarize_semantic_audit_dict(rep)
    assert summ["unit_count"] == 1
    assert summ["ref_verb_voice_accuracy"] == 0.0
