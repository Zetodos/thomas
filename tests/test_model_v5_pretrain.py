# SPDX-License-Identifier: Apache-2.0
"""Unit tests for model-v5 pre-training upgrades, BT filter, and Koine sandhi."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.lexicon.gloss_bridge import (
    _extract_en_content_words,
    build_ccl_strongs_bridge,
)
from zetodos_thomas.neural.corpus import (
    ParallelExample,
    apply_koine_sandhi,
    resolve_morpheme_loan_hint,
    serialize_coptic_morphemes,
)
from zetodos_thomas.neural.trainer import (
    _beam_decode_batch,
    _greedy_decode_batch,
    count_coptic_head_tokens,
    make_faithful_forward_pairs_epoch,
)
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.linguistic import CopticMorpheme


def _m(
    seq: int,
    norm: str,
    lemma: str,
    pos: str,
    *,
    lang: str | None = None,
) -> CopticMorpheme:
    return CopticMorpheme(
        seq=seq,
        group_seq=seq,
        norm=norm,
        lemma=lemma,
        pos=pos,
        lang=lang,
    )


def test_apply_koine_sandhi_handles_vowels_diphthongs_and_consonants() -> None:
    assert apply_koine_sandhi("οὐ ὄψεσθε τόν πατέρα") == "οὐκ ὄψεσθε τόν πατέρα"
    assert apply_koine_sandhi("οὐ εὑρήσετε αὐτόν") == "οὐχ εὑρήσετε αὐτόν"
    assert apply_koine_sandhi("οὐ ἑαυτούς εἶδον") == "οὐχ ἑαυτούς εἶδον"
    assert apply_koine_sandhi("οὐ οὗτος ἐστίν") == "οὐχ οὗτος ἐστίν"
    assert apply_koine_sandhi("οὐ αἰτεῖτε καί οὐ βλέπετε") == (
        "οὐκ αἰτεῖτε καί οὐ βλέπετε"
    )
    assert apply_koine_sandhi("ἐκ αὐτοῦ καί ἐκ τοῦ οὐρανοῦ") == (
        "ἐξ αὐτοῦ καί ἐκ τοῦ οὐρανοῦ"
    )
    assert apply_koine_sandhi("Οὐ εὑρήσετε Ἐκ ἀρχῆς") == "Οὐχ εὑρήσετε Ἐξ ἀρχῆς"


def test_count_coptic_head_tokens_ignores_tag_arguments() -> None:
    s = (
        "<DOM_BT> π ρωμε <LEM> ρωμε <GLOSS> ἄνθρωπος "
        "να <POS_FUT> ϭινε <GLOSS> εὑρίσκω π κοσμος <LOAN> κόσμος"
    )
    heads = count_coptic_head_tokens(s)
    assert heads == ["π", "ρωμε", "να", "ϭινε", "π", "κοσμος"]


def test_explicit_morph_cues_and_compound_decomposition_opt_in() -> None:
    hints = {
        "ⲡⲱϣⲉ|V": "μερίζω",
        "ϫⲟⲉⲓⲥ|N": "κύριος",
        "ⲟⲩⲟⲉⲓⲛ|N": "φῶς",
    }
    ms = [
        _m(0, "ⲙⲡ", "ⲙⲡⲉ", "ANEGPST"),
        _m(1, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(2, "ⲣⲉϥⲡⲱϣⲉ", "ⲣⲉϥⲡⲱϣⲉ", "N"),
        _m(3, "ⲙⲛⲧϫⲟⲉⲓⲥ", "ⲙⲛⲧϫⲟⲉⲓⲥ", "N"),
        _m(4, "ⲣⲙⲟⲩⲟⲉⲓⲛ", "ⲣⲙⲟⲩⲟⲉⲓⲛ", "N"),
    ]
    # Legacy v4 mode (defaults False) keeps exact backward compatibility
    s_v4, _ = serialize_coptic_morphemes(
        ms, greekify=True, native_gloss_hints=hints, canonicalize_preps=True
    )
    assert "<POS_ANEGPST>" not in s_v4
    assert "<GLOSS>" not in s_v4

    # v5 mode emits explicit polarity/tense cues & productive Sahidic compound hints
    s_v5, _ = serialize_coptic_morphemes(
        ms,
        greekify=True,
        native_gloss_hints=hints,
        canonicalize_preps=True,
        explicit_morph_cues=True,
        decompose_compounds=True,
    )
    assert "<POS_ANEGPST>" in s_v5
    assert "<GLOSS> μερίζω" in s_v5
    assert "<GLOSS> κύριος" in s_v5
    assert "<GLOSS> φῶς" in s_v5


def test_resolve_morpheme_loan_hint_handles_exact_ccl_orth_variants() -> None:
    entry = LoanwordEntry(
        coptic_lemma="ⲱⲫⲉⲗⲉⲓⲥⲑⲁⲓ",
        greek_lemma="ὠφελέω",
        greek_pos="V-",
        gender=None,
    )
    particle = LoanwordEntry(
        coptic_lemma="ϩⲟⲧⲉ",
        greek_lemma="ὅτε",
        greek_pos="C-",
        gender=None,
    )
    ccl = CclLexicon(
        loanwords={"ⲱⲫⲉⲗⲉⲓ": [entry], "ⲱⲫⲉⲗⲉⲓⲥⲑⲁⲓ": [entry], "ϩⲟⲧⲉ": [particle]},
        itacism_index={},
        greek_genders={},
    )
    # Exact CCL orthography variant ⲱⲫⲉⲗⲉⲓ inside ⲣⲱⲫⲉⲗⲉⲓ resolves even if lang=None
    m_loan = _m(0, "ⲣⲱⲫⲉⲗⲉⲓ", "ⲣⲱⲫⲉⲗⲉⲓ", "V", lang=None)
    assert resolve_morpheme_loan_hint(m_loan, ccl) == "ὠφελέω"
    # Native ⲣϩⲟⲧⲉ ("fear") must still NOT collide with closed-class particle ὅτε
    m_native = _m(1, "ⲣϩⲟⲧⲉ", "ⲣϩⲟⲧⲉ", "V", lang=None)
    assert resolve_morpheme_loan_hint(m_native, ccl) is None


def test_gloss_bridge_preserves_egyptian_etym_and_multi_orth_and_cleans_strongs(
    tmp_path: Path,
) -> None:
    # Broken leading Strong's etymology fragment must be stripped
    ws = _extract_en_content_words(
        "but perhaps strengthened from the base of convolution); "
        "properly, to nourish, suckle"
    )
    assert "convolution" not in ws
    assert "nourish" in ws
    assert "suck" in ws

    ccl_xml = tmp_path / "ccl.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
  <entry>
    <form type="lemma"><orth>ⲃⲁϣⲟⲣ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
    <etym><ref target="#123" type="WCNae"/></etym>
    <sense><quote xml:lang="en">fox</quote></sense>
  </entry>
  <entry>
    <form type="lemma"><orth>ϫⲟ</orth><orth>ϫⲟⲉ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
    <sense><quote xml:lang="en">wall</quote></sense>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲕⲟⲥⲙⲟⲥ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
    <etym><ref type="greek_lemma::grl_lemma">κόσμος</ref></etym>
    <sense><quote xml:lang="en">world</quote></sense>
  </entry>
</body></text></TEI>
""",
        encoding="utf-8",
    )
    strongs_xml = tmp_path / "strongs.xml"
    strongs_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<strongsdictionary><entries>
  <entry><greek unicode="ἀλώπηξ"/><strongs_def>a fox</strongs_def></entry>
  <entry><greek unicode="τεῖχος"/><strongs_def>a wall</strongs_def></entry>
  <entry><greek unicode="κόσμος"/><strongs_def>the world</strongs_def></entry>
</entries></strongsdictionary>
""",
        encoding="utf-8",
    )
    res = build_ccl_strongs_bridge(ccl_xml=ccl_xml, strongs_xml=strongs_xml)
    pairs = {(m.coptic_lemma, m.greek_lemma) for m in res.native_pairs}
    # Egyptian WCNae etymology kept!
    assert ("ⲃⲁϣⲟⲣ", "ἀλώπηξ") in pairs
    # Both Sahidic orthographies indexed!
    assert ("ϫⲟ", "τεῖχος") in pairs
    assert ("ϫⲟⲉ", "τεῖχος") in pairs
    # Greek loanword entry still skipped cleanly!
    assert all(m.coptic_lemma != "ⲕⲟⲥⲙⲟⲥ" for m in res.native_pairs)


def test_neg_imp_oversample_and_beam_bt_decoder() -> None:
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})
    ex_plain = ParallelExample(
        unit_id="nt.1",
        domain_tag="<DOM_NT>",
        coptic_morphemes=(_m(0, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),),
        greek_target="ἄνθρωπος",
    )
    ex_neg = ParallelExample(
        unit_id="nt.2",
        domain_tag="<DOM_NT>",
        coptic_morphemes=(
            _m(0, "ⲙⲡⲣ", "ⲙⲡⲣ", "NEG"),
            _m(1, "ϣⲓⲛⲉ", "ϣⲓⲛⲉ", "V"),
        ),
        greek_target="μή ζητεῖτε",
    )
    pairs = make_faithful_forward_pairs_epoch(
        nt_train=[ex_plain, ex_neg],
        ot_train=[],
        clause_aug=[],
        multiverse_aug=[],
        lex_aug=[],
        bt_pairs=[],
        ccl_lexicon=ccl,
        nt_repeat=1,
        rng=random.Random(7),
        explicit_morph_cues=True,
        decompose_compounds=True,
        neg_imp_oversample=1.0,
    )
    assert len(pairs) == 3
    assert sum(1 for p in pairs if p.tgt_text == "μή ζητεῖτε") == 2
    assert sum(1 for p in pairs if "<POS_NEG>" in p.src_text) == 2

    # Tiny seq2seq model smoke test for vectorized beam + repetition-penalty decode
    cfg = Seq2SeqConfig(
        vocab_size=32,
        d_model=16,
        n_heads=2,
        d_ff=32,
        num_enc_layers=1,
        num_dec_layers=1,
        dropout=0.0,
        attn_dropout=0.0,
    )
    torch.manual_seed(0)
    m = KoineSeq2SeqTransformer(cfg)
    src = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, 0]], dtype=torch.long)
    out_g = _greedy_decode_batch(m, src, max_new_tokens=6, repetition_penalty=1.1)
    out_b = _beam_decode_batch(
        m, src, max_new_tokens=6, beam_size=3, repetition_penalty=1.08
    )
    assert len(out_g) == 2 and len(out_b) == 2
    assert all(len(s) <= 6 for s in out_b)


def test_seq2seq_config_v4_backward_compatibility() -> None:
    v4_json = {
        "vocab_size": 8000,
        "d_model": 384,
        "n_heads": 6,
        "d_ff": 1536,
        "num_enc_layers": 5,
        "num_dec_layers": 5,
        "greekify_source": True,
        "canonicalize_preps": True,
    }
    cfg = Seq2SeqConfig.model_validate(v4_json)
    assert cfg.explicit_morph_cues is False
    assert cfg.decompose_compounds is False


def test_bipartite_oute_an_collapses_to_single_negation_event() -> None:
    from zetodos_thomas.neural.constrained_beam import extract_coptic_negation_events

    ms = [
        _m(0, "ⲟⲩⲧⲉ", "ⲟⲩⲧⲉ", "CONJ"),
        _m(1, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(2, "ⲟⲩⲱⲙ", "ⲟⲩⲱⲙ", "V"),
        _m(3, "ⲁⲛ", "ⲁⲛ", "NEG"),
        _m(4, "ⲟⲩⲧⲉ", "ⲟⲩⲧⲉ", "CONJ"),
        _m(5, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(6, "ⲕⲱ", "ⲕⲱ", "V"),
        _m(7, "ⲁⲛ", "ⲁⲛ", "NEG"),
    ]
    events = extract_coptic_negation_events(ms)
    assert len(events) == 2


def test_agreement_critic_parses_contract_participle_on_known_verb() -> None:
    from zetodos_thomas.morphology.agreement import KoineAgreementCritic
    from zetodos_thomas.morphology.greek_inflector import GreekInflector

    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "βλασφημῶν": [("βλάσφημος", "A-:----GPM-", -2.0)],
            "ἁμαρτιῶν": [("ἁμαρτία", "N-:----GPF-", -1.0)],
        },
        known_lemmas={"βλασφημεω": ("βλασφημέω", "V-")},
    )
    critic = KoineAgreementCritic(inf, inf)
    assert critic.detect_violations(["ὁ", "βλασφημῶν"]) == []
    assert len(critic.detect_violations(["ὁ", "ἁμαρτιῶν"])) == 1


def test_resolve_morpheme_loan_hint_blocks_cross_pos_native_collisions() -> None:
    tamieion = LoanwordEntry(
        coptic_lemma="ⲧⲁⲙⲓⲟⲛ",
        greek_lemma="ταμεῖον",
        greek_pos="N-",
        gender="N",
    )
    opheleo = LoanwordEntry(
        coptic_lemma="ⲱⲫⲉⲗⲉⲓⲥⲑⲁⲓ",
        greek_lemma="ὠφελέω",
        greek_pos="V-",
        gender=None,
    )
    ccl = CclLexicon(
        loanwords={
            "ⲧⲁⲙⲓⲟ": [tamieion],
            "ⲧⲁⲙⲓⲟⲛ": [tamieion],
            "ⲱⲫⲉⲗⲉⲓ": [opheleo],
        },
        itacism_index={},
        greek_genders={},
    )
    # Native Coptic verb ⲧⲁⲙⲓⲟ ("create") must NEVER collide with Greek noun ταμεῖον
    assert (
        resolve_morpheme_loan_hint(_m(0, "ⲧⲁⲙⲓⲟ", "ⲧⲁⲙⲓⲟ", "V", lang=None), ccl) is None
    )
    # Explicit Greek loanword noun ⲧⲁⲙⲓⲟⲛ still resolves
    assert (
        resolve_morpheme_loan_hint(_m(1, "ⲧⲁⲙⲓⲟⲛ", "ⲧⲁⲙⲓⲟⲛ", "N", lang="Greek"), ccl)
        == "ταμεῖον"
    )
    # Compound verb ⲣⲱⲫⲉⲗⲉⲓ (lang=None) with Greek V- still resolves
    assert (
        resolve_morpheme_loan_hint(_m(2, "ⲣⲱⲫⲉⲗⲉⲓ", "ⲣⲱⲫⲉⲗⲉⲓ", "V", lang=None), ccl)
        == "ὠφελέω"
    )


def test_serialize_nprop_vbd_ae_and_no_compound_or_head_leaks() -> None:
    hints = {
        "ⲡⲉⲧⲣⲟⲥ|N": "Πέτρος",
        "ⲛⲓⲕⲟⲇⲏⲙⲟⲥ|NPROP": "Νικόδημος",
        "ⲛⲁⲓⲁⲧ|V": "μακάριος",
        "ⲣⲓⲕⲉ|N": "κλίνω",
        "ϭⲱⲙ|N": "χωρίον",
        "ⲛⲏⲩ|V": "οὐράνιος",
        "ⲁⲥⲟⲩ|N": "τιμή",
    }
    known_coptic = frozenset({"ⲉⲥⲟⲟⲩ", "ⲉⲓ", "ϭⲙϭⲱⲙ"})
    ms = [
        _m(0, "ⲡⲉⲧⲣⲟⲥ", "ⲡⲉⲧⲣⲟⲥ", "NPROP"),
        _m(1, "ⲛⲓⲕⲟⲇⲏⲙⲟⲥ", "ⲛⲓⲕⲟⲇⲏⲙⲟⲥ", "NPROP"),
        _m(2, "ⲛⲉⲉⲓⲁⲧ", "ⲛⲉⲉⲓⲁⲧ", "VBD"),
        _m(3, "ⲣⲓⲕⲉ", "ⲣⲓⲕⲉ", "V"),
        _m(4, "ϭⲙϭⲱⲙ", "ϭⲙϭⲱⲙ", "V"),
        _m(5, "ⲛⲏⲩ", "ⲉⲓ", "V"),
        _m(6, "ⲉⲥⲟⲟⲩ", "ⲉⲥⲟⲟⲩ", "N"),
    ]
    s, _ = serialize_coptic_morphemes(
        ms,
        greekify=False,
        native_gloss_hints=hints,
        explicit_morph_cues=True,
        decompose_compounds=True,
        known_coptic_lemmas=known_coptic,
    )
    assert "<GLOSS> Πέτρος" in s
    assert "<GLOSS> Νικόδημος" in s
    assert "<GLOSS> μακάριος" in s
    assert "<GLOSS> κλίνω" in s
    assert "χωρίον" not in s
    assert "οὐράνιος" not in s
    assert "τιμή" not in s


def test_negation_possessive_and_speech_intro_polarity_guard() -> None:
    from zetodos_thomas.morphology.greek_inflector import GreekInflector
    from zetodos_thomas.neural.constrained_beam import (
        count_spurious_phrase_repeats,
        extract_coptic_negation_events,
        propose_polarity_repairs,
    )

    # Negative possessive existential `ⲙⲛⲧⲁ` and `ⲉⲓⲙⲏⲧⲓ` count as negation events
    ms_poss = [_m(0, "ⲙⲛⲧⲁ", "ⲙⲛⲧⲁ", "EXIST"), _m(1, "ϥ", "ⲛⲧⲟϥ", "PPERO")]
    assert len(extract_coptic_negation_events(ms_poss)) == 1
    ms_unless = [
        _m(0, "ⲙⲛ", "ⲙⲛ", "EXIST"),
        _m(1, "ϭⲟⲙ", "ϭⲟⲙ", "N"),
        _m(2, "ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏⲧⲓ", "CONJ"),
    ]
    assert len(extract_coptic_negation_events(ms_unless)) == 2

    # Speech-intro guard: never insert `οὐ` before `λέγει ὁ Ἰησοῦς`
    ms_speech = [
        _m(0, "ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD"),
        _m(1, "ⲓⲏⲥⲟⲩⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP"),
        _m(2, "ⲙⲉ", "ϣⲁⲣⲉ", "ANEGAOR"),
        _m(3, "ⲩ", "ⲛⲧⲟⲟⲩ", "PPERS"),
        _m(4, "ϫⲉⲗⲉ", "ϫⲱⲱⲗⲉ", "V"),
        _m(5, "ⲉⲗⲟⲟⲗⲉ", "ⲉⲗⲟⲟⲗⲉ", "N"),
    ]
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "λέγει": [("λέγω", "V-:3PAI--", -1.0)],
            "ὁ": [("ὁ", "RA:----NSM-", -1.0)],
            "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", -1.0)],
            "τρυγῶσιν": [("τρυγάω", "V-:3PAI--", -1.0)],
            "σταφυλήν": [("σταφυλή", "N-:----ASF-", -1.0)],
        },
        known_lemmas={},
    )
    cands = propose_polarity_repairs(
        ["λέγει", "ὁ", "Ἰησοῦς", "τρυγῶσιν", "σταφυλήν"],
        ms_speech,
        inf,
    )
    assert cands
    assert all(c[0] != "οὐ" and c[0] != "μή" for c in cands)
    assert any(c[:4] == ["λέγει", "ὁ", "Ἰησοῦς", "οὐ"] for c in cands)

    # 4-gram clause-loop detector catches repeated clause even when an unrelated
    # noun repeats twice in the same chunk.
    ms_chunk = [
        _m(0, "ϩⲟⲟⲩ", "ϩⲟⲟⲩ", "N"),
        _m(1, "ϩⲟⲟⲩ", "ϩⲟⲟⲩ", "N"),
        _m(2, "ⲕⲱ", "ⲕⲱ", "V"),
        _m(3, "ϣⲧⲏⲛ", "ϣⲧⲏⲛ", "N"),
    ]
    loop_words = [
        "λέγει",
        "Ἰησοῦς",
        "ὅταν",
        "γυμνός",
        "ἦτε",
        "καί",
        "ἀφῆτε",
        "αὐτά",
        "ὑποκάτω",
        "τῶν",
        "ποδῶν",
        "λέγει",
        "Ἰησοῦς",
        "ὅταν",
        "γυμνός",
        "ἦτε",
        "καί",
        "ἀφῆτε",
        "αὐτά",
        "ὑποκάτω",
    ]
    assert count_spurious_phrase_repeats(loop_words, ms_chunk) > 0


def test_coptic_analyzer_staurogram_nprop_and_abbreviation_filter(
    tmp_path: Path,
) -> None:
    from zetodos_thomas.morphology.coptic_analyzer import (
        _expand_horner_staurograms,
        _extract_ccl_stems,
        _greek_nprop_to_coptic_stems,
    )

    assert _expand_horner_staurograms("ⲙⲡⲉϥⲥxⲟⲥ") == "ⲙⲡⲉϥⲥⲧⲁⲩⲣⲟⲥ"
    assert _expand_horner_staurograms("ⲁⲩⲥxⲟⲩ") == "ⲁⲩⲥⲧⲁⲩⲣⲟⲩ"
    assert "ⲡⲉⲧⲣⲟⲥ" in _greek_nprop_to_coptic_stems("Πέτρος")
    assert "ⲓⲱϩⲁⲛⲛⲏⲥ" in _greek_nprop_to_coptic_stems("Ἰωάννης")
    assert "ⲧⲓⲧⲟⲥ" in _greek_nprop_to_coptic_stems("Τίτος")
    assert "ⲙⲁⲕⲉⲇⲟⲛⲓⲁ" in _greek_nprop_to_coptic_stems("Μακεδονία")

    ccl_xml = tmp_path / "ccl_abbr.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
  <entry>
    <form type="lemma"><orth>ⲥⲧⲁⲩⲣⲟⲥ</orth><usg type="geo">S</usg></form>
    <form type="abbreviated"><orth>ⲥⲣⲟⲥ</orth><usg type="geo">S</usg></form>
    <form type="inflected"><orth>ⲧⲣⲟⲥ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲟⲓⲕⲟⲛⲟⲙⲟⲥ</orth><usg type="geo">S</usg></form>
    <form type="inflected"><orth>ⲟⲓⲕ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲡⲟⲗⲓⲥ</orth><usg type="geo">S</usg></form>
    <gramGrp><pos>Subst.</pos></gramGrp>
  </entry>
</body></text></TEI>
""",
        encoding="utf-8",
    )
    stems = _extract_ccl_stems(ccl_xml)
    assert "ⲥⲧⲁⲩⲣⲟⲥ" in stems
    assert "ⲡⲟⲗⲓⲥ" in stems
    assert "ⲥⲣⲟⲥ" not in stems
    assert "ⲧⲣⲟⲥ" not in stems
    assert "ⲟⲓⲕ" not in stems


def test_greek_inflector_verb_signatures_and_morph_rules() -> None:
    from zetodos_thomas.morphology.greek_inflector import (
        _VERB_SUFFIX_RULES,
        GreekInflector,
    )
    from zetodos_thomas.schemas.linguistic import GreekMorphFeatures

    # Every MorphGNT 8-slot signature in _VERB_SUFFIX_RULES must parse cleanly
    for _suf, _stem_t, sig, _allow_oov in _VERB_SUFFIX_RULES:
        assert sig.startswith("V-:") and len(sig) == 11, f"Invalid sig: {sig}"
        mf = GreekMorphFeatures.from_morphgnt("V-", sig[3:])
        assert mf.signature() == sig

    known = {
        "κατοικεω": ("κατοικέω", "V-"),
        "πενθεω": ("πενθέω", "V-"),
        "ξηραινω": ("ξηραίνω", "V-"),
        "εμπιμπλημι": ("ἐμπίμπλημι", "V-"),
        "καταραομαι": ("καταράομαι", "V-"),
        "ζεω": ("ζέω", "V-"),
        "συλλεγω": ("συλλέγω", "V-"),
        "καιω": ("καίω", "V-"),
        "αποκαλυπτω": ("ἀποκαλύπτω", "V-"),
    }
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas=known,
    )
    assert inf.analyze_surface("κατοικήσουσιν")[0][0] == "κατοικέω"
    assert inf.analyze_surface("πενθήσετε")[0][0] == "πενθέω"
    assert inf.analyze_surface("ἐξηράνθησαν")[0][0] == "ξηραίνω"
    assert inf.analyze_surface("ἐμπλησθήσονται")[0][0] == "ἐμπίμπλημι"
    assert inf.analyze_surface("καταρωμένους")[0][0] == "καταράομαι"
    assert inf.analyze_surface("ἔζεσεν")[0][0] == "ζέω"
    assert inf.analyze_surface("συλλέξεις")[0][0] == "συλλέγω"
    assert inf.analyze_surface("σιτεύων")[0][0] == "σιτεύω"
    assert inf.analyze_surface("καιθήσεται")[0][1].pos == "UNK"
    assert inf.analyze_surface("ἀκατακαλύπτουσιν")[0][1].pos == "UNK"


def test_ccl_lexicon_exact_lemma_ranking_accent_canon_and_nprop_guard(
    tmp_path: Path,
) -> None:
    ccl_xml = tmp_path / "ccl_rank.xml"
    ccl_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>
  <entry>
    <form type="lemma"><orth>ⲡⲁⲣⲁⲕⲗⲏⲥⲓⲥ</orth><usg type="geo">S</usg></form>
    <form type="inflected"><orth>ⲡⲁⲣⲁⲕⲁⲗⲉⲓ</orth><usg type="geo">S</usg></form>
    <etym>
      <ref type="greek_lemma::grl_lemma">παράκλησις</ref>
      <ref type="greek_lemma::grl_pos">Subst.</ref>
    </etym>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲡⲁⲣⲁⲕⲁⲗⲉⲓ</orth><usg type="geo">S</usg></form>
    <etym>
      <ref type="greek_lemma::grl_lemma">παρακαλέω</ref>
      <ref type="greek_lemma::grl_pos">Vb.</ref>
    </etym>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲡⲟⲗⲓⲥ</orth><usg type="geo">S</usg></form>
    <etym>
      <ref type="greek_lemma::grl_lemma">πὀλις</ref>
      <ref type="greek_lemma::grl_pos">Subst.</ref>
    </etym>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲁⲣⲣⲏⲛ</orth><usg type="geo">S</usg></form>
    <etym>
      <ref type="greek_lemma::grl_lemma">ἄῤῥην</ref>
      <ref type="greek_lemma::grl_pos">Adj.</ref>
    </etym>
  </entry>
  <entry>
    <form type="lemma"><orth>ⲡⲁⲗⲓⲛ</orth><usg type="geo">S</usg></form>
    <etym>
      <ref type="greek_lemma::grl_lemma">πάλιν</ref>
      <ref type="greek_lemma::grl_pos">Adv.</ref>
    </etym>
  </entry>
</body></text></TEI>
""",
        encoding="utf-8",
    )
    lex = CclLexicon.from_tei_xml(
        ccl_xml, canonical_greek_lemmas={"πολις": "πόλις"}, clean_abbrevs=True
    )
    # Exact coptic_lemma (`ⲡⲁⲣⲁⲕⲁⲗⲉⲓ`) ranks ahead of homograph variant
    assert lex.resolve(norm="ⲡⲁⲣⲁⲕⲁⲗⲉⲓ", lemma="ⲡⲁⲣⲁⲕⲁⲗⲉⲓ", pos="V")[0].greek_lemma == (
        "παρακαλέω"
    )
    # Accent canonicalized & medial rho breathing normalized
    assert lex.resolve(norm="ⲡⲟⲗⲓⲥ", lemma="ⲡⲟⲗⲓⲥ", pos="N")[0].greek_lemma == "πόλις"
    assert lex.resolve(norm="ⲁⲣⲣⲏⲛ", lemma="ⲁⲣⲣⲏⲛ", pos="N")[0].greek_lemma == "ἄρρην"
    # NPROP must never trigger fuzzy itacism collisions
    assert lex.resolve(norm="ⲡⲁⲗⲏⲛ", lemma="ⲡⲁⲗⲏⲛ", pos="NPROP") == []


def test_corpus_ocr_casing_chunking_and_compound_e_stripping() -> None:
    from zetodos_thomas.neural.corpus import (
        _is_clean_greek_sentence,
        _resolve_compound_gloss_hint,
        degreekify_coptic,
        greekify_coptic,
        make_sub_coptic_unit,
        normalize_greek_sentence_casing,
        split_coptic_unit_for_neural,
    )

    assert (
        normalize_greek_sentence_casing(
            "Καί εἶπεν Πέτρος", proper_bare_lemmas={"πετρος"}
        )
        == "καί εἶπεν Πέτρος"
    )
    assert (
        normalize_greek_sentence_casing("Πέτρος εἶπεν", proper_bare_lemmas={"πετρος"})
        == "Πέτρος εἶπεν"
    )
    assert _is_clean_greek_sentence("καί εἶπεν αὐτῷ ὁ Ἰησοῦς")
    assert not _is_clean_greek_sentence("123 καί εἶπεν αὐτῷ")
    assert not _is_clean_greek_sentence("ΜΑΤΘΑΙΟΝ εἶπεν αὐτῷ")
    assert degreekify_coptic(greekify_coptic("ⲡⲉⲧⲣⲟⲥ ϣⲁϫⲉ")) == "ⲡⲉⲧⲣⲟⲥ ϣⲁϫⲉ"
    assert (
        _resolve_compound_gloss_hint("ⲣⲉϥϫⲓⲟⲩⲉ", "N", {"ϫⲓⲟⲩ|V": "κλέπτω"}) == "κλέπτω"
    )

    # Chunk splitter must never start a chunk on postpositive `ⲇⲉ` or split after `ϩⲓⲛⲁ`
    ms = [
        _m(0, "ⲁ", "ⲁ", "APST"),
        _m(1, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(2, "ⲃⲱⲕ", "ⲃⲱⲕ", "V"),
        _m(3, "ⲉ", "ⲉ", "PREP"),
        _m(4, "ⲡ", "ⲡ", "ART"),
        _m(5, "ⲏⲓ", "ⲏⲓ", "N"),
        _m(6, "ϩⲓⲛⲁ", "ϩⲓⲛⲁ", "CONJ"),
        _m(7, "ϫⲉ", "ϫⲉ", "CONJ"),
        _m(8, "ⲛⲧⲟϥ", "ⲛⲧⲟϥ", "PPERI"),
        _m(9, "ⲇⲉ", "ⲇⲉ", "PTC"),
        _m(10, "ϥ", "ⲛⲧⲟϥ", "PPERS"),
        _m(11, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
        _m(12, "ⲉ", "ⲉ", "PREP"),
        _m(13, "ⲡ", "ⲡ", "ART"),
        _m(14, "ⲟⲩⲟⲉⲓⲛ", "ⲟⲩⲟⲉⲓⲛ", "N"),
    ]
    unit = make_sub_coptic_unit(ms, unit_id="u1", source_id="test")
    chunks = split_coptic_unit_for_neural(unit, max_morphemes=10, min_tail_morphemes=3)
    assert len(chunks) == 2
    assert chunks[1][0].norm != "ⲇⲉ"
    assert chunks[0][-1].norm != "ϩⲓⲛⲁ"


def test_reannotate_and_verify_bt_coptic_zero_fake_hints_and_polarity() -> None:
    from zetodos_thomas.morphology.greek_inflector import GreekInflector
    from zetodos_thomas.neural.trainer import reannotate_and_verify_bt_coptic

    kosmos_ent = LoanwordEntry(
        coptic_lemma="ⲕⲟⲥⲙⲟⲥ",
        greek_lemma="κόσμος",
        greek_pos="N-",
        gender="M",
    )
    ccl = CclLexicon(
        loanwords={"ⲕⲟⲥⲙⲟⲥ": [kosmos_ent]},
        itacism_index={},
        greek_genders={"κόσμος": "M"},
    )
    hints = {"ⲛⲁⲩ|V": "βλέπω", "ⲟⲩⲟⲉⲓⲛ|N": "φῶς"}
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "οὐκ": [("οὐ", "D-:--------", -1.0)],
            "εἶδεν": [("βλέπω", "V-:3AAI----", -1.0)],
            "τόν": [("ὁ", "RA:----ASM-", -1.0)],
            "κόσμον": [("κόσμος", "N-:----ASM-", -1.0)],
            "οἶκον": [("οἶκος", "N-:----ASM-", -1.0)],
            "βλέπει": [("βλέπω", "V-:3PAI----", -1.0)],
            "φῶς": [("φῶς", "N-:----ASN-", -1.0)],
        },
        known_lemmas={
            "κοσμος": ("κόσμος", "N-"),
            "βλεπω": ("βλέπω", "V-"),
            "φως": ("φῶς", "N-"),
        },
    )

    # Pure-Coptic BT with stray hallucinated <GLOSS> is stripped and verified
    raw_c = "<DOM_NT> μπ <POS_ANEGPST> ϥ ναυ <GLOSS> ψεῦδος ε π κοσμος"
    ok_src, ok_st = reannotate_and_verify_bt_coptic(
        raw_c,
        "οὐκ εἶδεν τόν κόσμον",
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inf,
        domain_tag="<DOM_BT>",
    )
    assert ok_st == "ok"
    assert ok_src is not None
    assert "<LOAN> κόσμος" in ok_src
    assert "<GLOSS> βλέπω" in ok_src
    assert "ψεῦδος" not in ok_src

    # Polarity inversion (Coptic negated, Greek positive) must be rejected
    bad_pol, pol_st = reannotate_and_verify_bt_coptic(
        raw_c,
        "εἶδεν τόν κόσμον",
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inf,
    )
    assert bad_pol is None and pol_st == "polarity"

    # Uncorroborated <LOAN> (κόσμος absent from Greek) must be rejected
    bad_loan, loan_st = reannotate_and_verify_bt_coptic(
        raw_c,
        "οὐκ εἶδεν τόν οἶκον",
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inf,
    )
    assert bad_loan is None and loan_st == "fake_loan"

    # Uncorroborated <GLOSS> (φῶς absent from Greek) must be rejected
    bad_gl, gl_st = reannotate_and_verify_bt_coptic(
        "<DOM_NT> μπ <POS_ANEGPST> ϥ ναυ ε π ουοειν",
        "οὐκ εἶδεν τόν οἶκον",
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inf,
    )
    assert bad_gl is None and gl_st == "fake_gloss"

    # Dirty ASCII OCR Greek must be rejected
    bad_ocr, ocr_st = reannotate_and_verify_bt_coptic(
        raw_c,
        "οὐκ εἶδεν 123 κόσμον",
        ccl_lexicon=ccl,
        native_gloss_hints=hints,
        inflector=inf,
    )
    assert bad_ocr is None and ocr_st == "dirty_greek"

    # Seq2SeqConfig backward compatibility for reverse_pure_coptic
    v4_cfg = Seq2SeqConfig.model_validate({"vocab_size": 8000})
    assert v4_cfg.reverse_pure_coptic is False

    # BT loop detector catches tight/triple loops while allowing distant parallelism
    from zetodos_thomas.neural.trainer import _has_bt_ngram_loop

    assert _has_bt_ngram_loop(["α", "ϥ", "ϫω", "α", "ϥ", "ϫω"])
    assert _has_bt_ngram_loop(["α", "ϥ", "ϫω", "π", "α", "ϥ", "ϫω"])
    assert not _has_bt_ngram_loop(
        [
            "αυω",
            "α",
            "ϥ",
            "ϫω",
            "ν",
            "π",
            "ϫοεις",
            "ν",
            "π",
            "καϩ",
            "αυω",
            "α",
            "ϥ",
            "βωκ",
        ]
    )


def test_constrained_beam_short_chunk_min_step_vstat_cands_and_pass2_floor(
    tmp_path: Path,
) -> None:
    from zetodos_thomas.align.lemma_aligner import (
        LexicalCandidate,
        LexicalTranslationModel,
    )
    from zetodos_thomas.morphology.greek_inflector import GreekInflector
    from zetodos_thomas.neural.constrained_beam import (
        build_chunk_lexical_constraints,
        build_coptic_content_candidate_sets,
        build_missing_content_constraints,
        is_grammaticalized_prep_noun,
    )
    from zetodos_thomas.neural.corpus import SPECIAL_USER_SYMBOLS_V3
    from zetodos_thomas.neural.tokenizer import BilingualTokenizer

    # Build tiny deterministic tokenizer for trie construction
    tok = BilingualTokenizer.train(
        texts=[
            "γίνεσθε παράγοντες ἄρτος μέρη κάλλος ὧδε",
            "γίνεσθε παράγω παράγων ἄρτον μέρος",
        ]
        * 20,
        out_prefix=tmp_path / "tok",
        vocab_size=384,
        user_defined_symbols=SPECIAL_USER_SYMBOLS_V3,
    )
    parago = LoanwordEntry(
        coptic_lemma="ⲡⲁⲣⲁⲅⲉ",
        greek_lemma="παράγω",
        greek_pos="V-",
        gender=None,
    )
    ccl = CclLexicon(loanwords={"ⲡⲁⲣⲁⲅⲉ": [parago]}, itacism_index={}, greek_genders={})
    inf = GreekInflector(
        paradigms={
            ("παράγω", "V-:-PAPNPM-"): "παράγοντες",
            ("ἄρτος", "N-:----ASM-"): "ἄρτον",
            ("μέρος", "N-:----ASN-"): "μέρος",
        },
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas={},
    )

    # 1. Short 6-morpheme chunk with trailing loanword must have min_step == 0
    ms_short = [
        _m(0, "ϣⲱⲡⲉ", "ϣⲱⲡⲉ", "V"),
        _m(1, "ⲉ", "ⲉⲣⲉ", "CCIRC"),
        _m(2, "ⲧⲉⲧⲛ", "ⲛⲧⲱⲧⲛ", "PPERS"),
        _m(3, "ⲣ", "ⲉⲓⲣⲉ", "V"),
        _m(4, "ⲡⲁⲣⲁⲅⲉ", "ⲡⲁⲣⲁⲅⲉ", "V", lang="Greek"),
    ]
    cts = build_chunk_lexical_constraints(
        ms_short, ccl_lexicon=ccl, inflector=inf, tokenizer=tok
    )
    assert len(cts) == 1
    assert cts[0].is_hard_loan
    assert cts[0].min_step == 0

    # 2. VSTAT morpheme resolves `|VS` in native_gloss_hints
    ms_vstat = [_m(0, "ⲡⲟⲣϣ", "ⲡⲱⲣϣ", "VSTAT")]
    csets = build_coptic_content_candidate_sets(
        ms_vstat, native_gloss_hints={"ⲡⲱⲣϣ|VS": "στρώννυμι"}
    )
    assert csets and "στρωννυμι" in csets[0][1]

    # 3. `PDEM + ⲥⲁ` ("here/there") is treated as grammaticalized
    ms_here = [
        _m(0, "ⲛ", "ⲛ", "PREP"),
        _m(1, "ⲡⲓ", "ⲡⲓ", "PDEM"),
        _m(2, "ⲥⲁ", "ⲥⲁ", "N"),
    ]
    assert is_grammaticalized_prep_noun(ms_here, 2)

    # 4. Pass-2 non-loan noun floor rejects noisy high-count low-prob noun, keeps strong
    noisy_cand = LexicalCandidate(
        greek_lemma="μέρος",
        greek_pos="N-",
        score=0.10,
        prob_g_given_c=0.10,
        prob_c_given_g=0.05,
        count_nt=10.0,
        count_ot=0.0,
        provenance="N",
    )
    strong_cand = LexicalCandidate(
        greek_lemma="ἄρτος",
        greek_pos="N-",
        score=0.60,
        prob_g_given_c=0.60,
        prob_c_given_g=0.55,
        count_nt=5.0,
        count_ot=0.0,
        provenance="N",
    )
    lex_m = LexicalTranslationModel(
        by_lemma_pos={
            ("ⲥⲁ", "N"): [noisy_cand],
            ("ⲟⲉⲓⲕ", "N"): [strong_cand],
        },
        by_lemma={"ⲥⲁ": [noisy_cand], "ⲟⲉⲓⲕ": [strong_cand]},
    )
    ms_p2 = [
        _m(0, "ⲡ", "ⲡ", "ART"),
        _m(1, "ⲥⲁ", "ⲥⲁ", "N"),
        _m(2, "ⲡ", "ⲡ", "ART"),
        _m(3, "ⲟⲉⲓⲕ", "ⲟⲉⲓⲕ", "N"),
    ]
    rep = build_missing_content_constraints(
        ms_p2,
        existing_constraints=[],
        predicted_greek_lemmas=[],
        ccl_lexicon=ccl,
        lexical_model=lex_m,
        inflector=inf,
        tokenizer=tok,
    )
    assert [ct.label for ct in rep] == ["ἄρτος"]
