# SPDX-License-Identifier: Apache-2.0
"""Zero-retrain v5 inference follow-ups. Legacy tracks stay on the old engine."""

from __future__ import annotations

import json
from pathlib import Path

from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    _bare_greek_key,
)
from zetodos_thomas.neural.constrained_beam import (
    ConstraintTrie,
    _strip_bare,
    bind_legacy_inference,
    build_chunk_lexical_constraints,
    build_coptic_content_candidate_sets,
    build_missing_content_constraints,
    count_greek_negations,
    extract_coptic_negation_events,
    finished_hypothesis_bpe_len,
    native_nprop_gloss_kind,
    negation_count_penalty,
    pass1_min_keep_bank,
    propose_polarity_repairs,
    reset_legacy_inference,
    satisfies_hard_loans,
    select_constrained_hypotheses,
    singular_name_surfaces,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, GreekMorphFeatures


def _m(
    seq: int, norm: str, lemma: str, pos: str, lang: str | None = None
) -> CopticMorpheme:
    return CopticMorpheme(
        seq=seq, group_seq=seq, norm=norm, lemma=lemma, pos=pos, lang=lang
    )


def test_optional_pass1_bank_keeps_hard_loan_hypotheses() -> None:
    assert (
        pass1_min_keep_bank(
            n_constraints=4,
            has_full=True,
            has_repair=False,
            n_optional=2,
        )
        == 2
    )
    assert (
        pass1_min_keep_bank(
            n_constraints=8,
            has_full=True,
            has_repair=True,
            n_optional=1,
        )
        == 6
    )
    assert finished_hypothesis_bpe_len([1, 9, 8, 7, 2]) == 3
    token = bind_legacy_inference(True)
    try:
        assert (
            pass1_min_keep_bank(
                n_constraints=4,
                has_full=True,
                has_repair=False,
                n_optional=2,
            )
            == 4
        )
    finally:
        reset_legacy_inference(token)


def test_relative_hou_and_mepws_and_extra_negations() -> None:
    assert count_greek_negations(["οὗ", "ἐστιν", "οὐ"]) == 1
    assert count_greek_negations(["οὐ", "μή"]) == 1
    ms = [_m(0, "ⲙⲏⲡⲱⲥ", "ⲙⲏⲡⲱⲥ", "CONJ"), _m(1, "ⲃⲱⲕ", "ⲃⲱⲕ", "V")]
    assert extract_coptic_negation_events(ms) == [(0, 0, "prohib")]
    assert negation_count_penalty(0, 2) == 0.30
    assert negation_count_penalty(2, 0) == 1.35 * 2
    assert negation_count_penalty(2, 1) == 0.15
    assert negation_count_penalty(1, 1) == 0.0
    token = bind_legacy_inference(True)
    try:
        assert count_greek_negations(["οὗ"]) == 1
        assert extract_coptic_negation_events(ms) == []
        assert negation_count_penalty(0, 2) == 0.0
        assert negation_count_penalty(2, 3) == 0.0
    finally:
        reset_legacy_inference(token)


def test_optional_bank_returns_higher_scoring_lower_bank() -> None:
    """Two optional constraints must not hide a better hard-loan hypothesis."""
    hard = ConstraintTrie(
        label="loan",
        lemma_bare="loan",
        edges={0: {}},
        terminals=frozenset(),
        token_tuples=frozenset({(1,)}),
        bare_surfaces=frozenset({"loan"}),
        source_seq=0,
        is_hard_loan=True,
    )
    opt_a = ConstraintTrie(
        label="εἰμί",
        lemma_bare="ειμι",
        edges={0: {}},
        terminals=frozenset(),
        token_tuples=frozenset({(2,)}),
        bare_surfaces=frozenset({"ειμι"}),
        source_seq=1,
        is_optional=True,
    )
    opt_b = ConstraintTrie(
        label="ὅς",
        lemma_bare="ος",
        edges={0: {}},
        terminals=frozenset(),
        token_tuples=frozenset({(3,)}),
        bare_surfaces=frozenset({"ος"}),
        source_seq=2,
        is_optional=True,
    )
    constraints = [hard, opt_a, opt_b]
    word_starts = [True] * 24
    eos = 9

    def _seq(*toks: int) -> list[int]:
        return [0, *toks, eos]

    full = [(_seq(1, 2, 3, 10 + i), -5.0) for i in range(8)]
    mid = [(_seq(1, 2, 11, i), -4.0) for i in range(4)]
    best = (_seq(1, 12), -0.05)
    missing_loan = (_seq(2, 3, 13), 5.0)
    picked = select_constrained_hypotheses(
        {3: full, 2: mid, 1: [best, missing_loan]},
        constraints,
        word_starts,
        beam_size=8,
        eos_id=eos,
        n_constraints=3,
    )
    seqs = [tuple(seq) for seq, _score in picked]
    assert tuple(best[0]) in seqs
    assert picked[0][0] == best[0]
    assert all(1 in seq for seq, _score in picked)
    assert tuple(missing_loan[0]) not in seqs


def test_mepws_matches_faithful_lest_without_extra_repair() -> None:
    ms = [_m(0, "ⲙⲏⲡⲱⲥ", "ⲙⲏⲡⲱⲥ", "CONJ"), _m(1, "ⲃⲱⲕ", "ⲃⲱⲕ", "V")]
    assert count_greek_negations(["μήπως", "ἔλθωσιν"]) == 1
    assert count_greek_negations(["εἰ", "μήποτε", "ἔλθῃ"]) == 1
    assert count_greek_negations(["μήπως", "οὐ"]) == 2
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas={},
    )
    assert propose_polarity_repairs(["μήπως", "ἔλθωσιν"], ms, inf) == []
    assert propose_polarity_repairs(["ἵνα", "μήποτε", "ἔλθῃ"], ms, inf) == []


def test_hatn_does_not_drop_find() -> None:
    from zetodos_thomas.align.lemma_aligner import (
        LexicalCandidate,
        LexicalTranslationModel,
    )

    lex = LexicalTranslationModel(
        by_lemma_pos={
            ("ϩⲉ", "V"): [
                LexicalCandidate(
                    greek_lemma="εὑρίσκω",
                    greek_pos="V-",
                    score=0.4,
                    prob_g_given_c=0.4,
                    prob_c_given_g=0.4,
                    count_nt=10.0,
                    count_ot=0.0,
                    provenance="N",
                ),
                LexicalCandidate(
                    greek_lemma="πίπτω",
                    greek_pos="V-",
                    score=0.3,
                    prob_g_given_c=0.3,
                    prob_c_given_g=0.3,
                    count_nt=8.0,
                    count_ot=0.0,
                    provenance="N",
                ),
            ]
        },
        by_lemma={},
    )
    beside = [_m(0, "ϩⲉ", "ϩⲉ", "V"), _m(1, "ϩⲁⲧⲛ", "ϩⲁⲧⲛ", "PREP")]
    csets = dict(build_coptic_content_candidate_sets(beside, lexical_model=lex))
    assert "ευρισκω" in csets[0]
    assert "πιπτω" in csets[0]
    # ϩⲁⲧⲛ in a later unrelated clause still leaves both senses of ϩⲉ.
    split = [
        _m(0, "ϩⲉ", "ϩⲉ", "V"),
        _m(1, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        _m(2, "ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ"),
        _m(3, "ϩⲁⲧⲛ", "ϩⲁⲧⲛ", "PREP"),
        _m(4, "ⲏⲓ", "ⲏⲓ", "N"),
    ]
    far = dict(build_coptic_content_candidate_sets(split, lexical_model=lex))
    assert "ευρισκω" in far[0]
    pit = [
        _m(0, "ϩⲉ", "ϩⲉ", "V"),
        _m(1, "ϩⲓⲉⲓⲧ", "ϩⲓⲉⲓⲧ", "N"),
    ]
    down = dict(build_coptic_content_candidate_sets(pit, lexical_model=lex))
    assert "ευρισκω" not in down[0]
    assert "πιπτω" in down[0]


def test_gloss_vstat_floor_and_pass1_bpe_anchor(tmp_path: Path) -> None:
    from zetodos_thomas.align.lemma_aligner import (
        LexicalCandidate,
        LexicalTranslationModel,
    )
    from zetodos_thomas.neural.corpus import SPECIAL_USER_SYMBOLS_V3
    from zetodos_thomas.neural.tokenizer import BilingualTokenizer

    tok = BilingualTokenizer.train(
        texts=["διψάω διψᾷ ἄρτος ἄρτον ἐστίν ὅν Σαλώμη"] * 40,
        out_prefix=tmp_path / "tok",
        vocab_size=384,
        user_defined_symbols=SPECIAL_USER_SYMBOLS_V3,
    )
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas={
            "διψαω": ("διψάω", "V-"),
            "αρτος": ("ἄρτος", "N-"),
        },
    )
    low = LexicalCandidate(
        greek_lemma="διψάω",
        greek_pos="V-",
        score=0.25,
        prob_g_given_c=0.25,
        prob_c_given_g=0.2,
        count_nt=4.0,
        count_ot=0.0,
        provenance="N",
    )
    lex = LexicalTranslationModel(
        by_lemma_pos={("ⲉⲓⲃⲉ", "VSTAT"): [low]},
        by_lemma={"ⲉⲓⲃⲉ": [low]},
    )
    ms = [_m(0, "ⲟⲃⲉ", "ⲉⲓⲃⲉ", "VSTAT")]
    bare = build_missing_content_constraints(
        ms,
        existing_constraints=[],
        predicted_greek_lemmas=[],
        ccl_lexicon=ccl,
        lexical_model=lex,
        inflector=inf,
        tokenizer=tok,
        min_prob=0.50,
    )
    assert bare == []
    corroborated = build_missing_content_constraints(
        ms,
        existing_constraints=[],
        predicted_greek_lemmas=[],
        ccl_lexicon=ccl,
        lexical_model=lex,
        inflector=inf,
        tokenizer=tok,
        native_gloss_hints={"ⲉⲓⲃⲉ|VS": "διψάω"},
        min_prob=0.50,
    )
    assert [ct.label for ct in corroborated] == ["διψάω"]

    bread = LexicalCandidate(
        greek_lemma="ἄρτος",
        greek_pos="N-",
        score=0.8,
        prob_g_given_c=0.8,
        prob_c_given_g=0.8,
        count_nt=12.0,
        count_ot=0.0,
        provenance="N",
    )
    lex_n = LexicalTranslationModel(
        by_lemma_pos={("ⲟⲉⲓⲕ", "N"): [bread]},
        by_lemma={"ⲟⲉⲓⲕ": [bread]},
    )
    long_ms = [_m(i, "ϣⲁϫⲉ", "ϣⲁϫⲉ", "N") for i in range(12)]
    long_ms[-1] = _m(11, "ⲟⲉⲓⲕ", "ⲟⲉⲓⲕ", "N")
    long_ms = [
        m.model_copy(update={"seq": i, "group_seq": i}) for i, m in enumerate(long_ms)
    ]
    short_win = build_missing_content_constraints(
        long_ms,
        existing_constraints=[],
        predicted_greek_lemmas=[],
        ccl_lexicon=ccl,
        lexical_model=lex_n,
        inflector=inf,
        tokenizer=tok,
    )
    anchored = build_missing_content_constraints(
        long_ms,
        existing_constraints=[],
        predicted_greek_lemmas=[],
        ccl_lexicon=ccl,
        lexical_model=lex_n,
        inflector=inf,
        tokenizer=tok,
        est_tgt_len=40,
    )
    assert short_win and anchored
    assert anchored[0].min_step > short_win[0].min_step
    token = bind_legacy_inference(True)
    try:
        ignored = build_missing_content_constraints(
            long_ms,
            existing_constraints=[],
            predicted_greek_lemmas=[],
            ccl_lexicon=ccl,
            lexical_model=lex_n,
            inflector=inf,
            tokenizer=tok,
            est_tgt_len=40,
        )
    finally:
        reset_legacy_inference(token)
    assert ignored[0].min_step == short_win[0].min_step


def test_nprop_gloss_needs_transliteration_and_singular_forms(
    tmp_path: Path,
) -> None:
    from zetodos_thomas.neural.corpus import SPECIAL_USER_SYMBOLS_V3
    from zetodos_thomas.neural.tokenizer import BilingualTokenizer

    tok = BilingualTokenizer.train(
        texts=["Σαλώμη ἐστίν ὅν ἄνθρωπος"] * 40,
        out_prefix=tmp_path / "nprop-tok",
        vocab_size=352,
        user_defined_symbols=SPECIAL_USER_SYMBOLS_V3,
    )
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={"Σαλώμη": "F"},
        surface_analyses={},
        known_lemmas={"σαλωμη": ("Σαλώμη", "N-")},
    )
    published = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "data/mappings/model-v5/native-gloss-hints.json"
        ).read_text(encoding="utf-8")
    )
    assert published["ⲥⲁⲗⲱⲙⲏ|NPROP"] == "Σαλώμη"
    assert published["ⲥⲟⲗⲟⲙⲱⲛ|NPROP"] == "Σαλώμη"
    assert native_nprop_gloss_kind("ⲥⲁⲗⲱⲙⲏ", published["ⲥⲁⲗⲱⲙⲏ|NPROP"]) == "hard"
    assert native_nprop_gloss_kind("ⲥⲟⲗⲟⲙⲱⲛ", published["ⲥⲟⲗⲟⲙⲱⲛ|NPROP"]) == "soft"
    hints = {
        "ⲥⲁⲗⲱⲙⲏ|NPROP": published["ⲥⲁⲗⲱⲙⲏ|NPROP"],
        "ⲥⲟⲗⲟⲙⲱⲛ|NPROP": published["ⲥⲟⲗⲟⲙⲱⲛ|NPROP"],
    }
    solomon = build_chunk_lexical_constraints(
        [_m(0, "ⲥⲟⲗⲟⲙⲱⲛ", "ⲥⲟⲗⲟⲙⲱⲛ", "NPROP")],
        ccl_lexicon=ccl,
        inflector=inf,
        tokenizer=tok,
        native_gloss_hints=hints,
    )
    assert solomon == []
    ms = [_m(0, "ⲥⲁⲗⲱⲙⲏ", "ⲥⲁⲗⲱⲙⲏ", "NPROP")]
    cts = build_chunk_lexical_constraints(
        ms,
        ccl_lexicon=ccl,
        inflector=inf,
        tokenizer=tok,
        native_gloss_hints=hints,
    )
    assert len(cts) == 1, "uncorroborated or unencoded name is not a retained loan"
    assert cts[0].is_hard_loan
    singular = {_strip_bare(form) for form in singular_name_surfaces(inf, "Σαλώμη")}
    assert singular
    assert cts[0].bare_surfaces <= singular
    assert all(not form.endswith("ων") for form in cts[0].bare_surfaces)
    # A plural genitive lookalike shares the lemma and is still not the constraint.
    plural = "σαλωμων"
    assert plural not in cts[0].bare_surfaces
    word_starts = tok.word_start_flags()
    salome_ids = tok.encode("Σαλώμη", add_bos=False, add_eos=False)
    assert salome_ids, "singular surface did not encode; constraint is unsatisfied"
    passing = [tok.bos_id, *salome_ids, tok.eos_id]
    assert satisfies_hard_loans(passing, cts, word_starts, eos_id=tok.eos_id)
    missing = [tok.bos_id, tok.eos_id]
    assert not satisfies_hard_loans(missing, cts, word_starts, eos_id=tok.eos_id)
    noun_only = build_chunk_lexical_constraints(
        ms,
        ccl_lexicon=ccl,
        inflector=inf,
        tokenizer=tok,
        native_gloss_hints={"ⲥⲁⲗⲱⲙⲏ|N": "Σαλώμη"},
    )
    assert noun_only == []
    token = bind_legacy_inference(True)
    try:
        legacy_cts = build_chunk_lexical_constraints(
            ms,
            ccl_lexicon=ccl,
            inflector=inf,
            tokenizer=tok,
            native_gloss_hints={"ⲥⲁⲗⲱⲙⲏ|NPROP": "Σαλώμη"},
        )
    finally:
        reset_legacy_inference(token)
    assert legacy_cts == []
    cop = [
        _m(0, "ⲡⲉ", "ⲡⲉ", "COP"),
        _m(1, "ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
    ]
    loan = LoanwordEntry(coptic_lemma="ⲣⲱⲙⲉ", greek_lemma="ἄνθρωπος", greek_pos="N-")
    # Copula is optional; a real loan stays mandatory. ἄνθρωπος may be UNK here,
    # so only assert the copula flag on a chunk the tiny vocab can encode.
    eimi = build_chunk_lexical_constraints(
        cop,
        ccl_lexicon=CclLexicon(
            loanwords={"ⲣⲱⲙⲉ": [loan]}, itacism_index={}, greek_genders={}
        ),
        inflector=inf,
        tokenizer=tok,
    )
    optional = [ct for ct in eimi if ct.label == "εἰμί"]
    assert optional and optional[0].is_optional and not optional[0].is_hard_loan


def test_predicate_adjective_gaps_and_repairs() -> None:
    inf = GreekInflector(
        paradigms={
            ("μακάριος", "A-:----NSM-"): "μακάριος",
            ("μακάριος", "A-:----NSF-"): "μακαρία",
            ("μακάριος", "A-:----NPM-"): "μακάριοι",
            ("μακάριος", "A-:----NPF-"): "μακάριαι",
        },
        coarse_paradigms={},
        lemma_genders={"μοναχός": "M", "πτωχός": "M", "γυνή": "F"},
        surface_analyses={
            "μακαρία": [("μακάριος", "A-:----NSF-", 0.0)],
            "μακάριος": [("μακάριος", "A-:----NSM-", 0.0)],
            "μακάριοι": [("μακάριος", "A-:----NPM-", 0.0)],
            "μακάριαι": [("μακάριος", "A-:----NPF-", 0.0)],
            "ἐστίν": [("εἰμί", "V-:3PAI-S--", 0.0)],
            "μοναχός": [("μοναχός", "N-:----NSM-", 0.0)],
            "πτωχοῖς": [("πτωχός", "N-:----DPM-", 0.0)],
            "γυνή": [("γυνή", "N-:----NSF-", 0.0)],
        },
        known_lemmas={"μακαριος": ("μακάριος", "A-")},
    )
    critic = KoineAgreementCritic(inf, inf, extended_predicates=True)
    legacy = KoineAgreementCritic(inf, inf, extended_predicates=False)
    anarthrous = ["μακαρία", "ἐστίν", "μοναχός"]
    dative = ["μακαρία", "ἐστίν", "τοῖς", "πτωχοῖς"]
    pronoun = ["ὑμεῖς", "μακαρία"]
    assert critic.detect_violations(anarthrous)
    assert critic.detect_violations(dative) == []
    assert critic.detect_violations(pronoun)
    fixed_noun = ["μακάριος", "ἐστίν", "μοναχός"]
    assert fixed_noun in critic.propose_repairs(anarthrous)
    assert critic.detect_violations(fixed_noun) == []
    assert critic.propose_repairs(dative) == []
    pronoun_fixes = critic.propose_repairs(pronoun)
    assert ["ὑμεῖς", "μακάριαι"] in pronoun_fixes
    assert ["ὑμεῖς", "μακάριοι"] not in pronoun_fixes
    assert critic.detect_violations(["ὑμεῖς", "μακάριαι"]) == []
    assert not critic.detect_violations(["μακαρία", "ἐστίν", "ἡ", "γυνή"])
    assert not critic.detect_violations(["μακάριος", "ἐστίν", "τοῖς", "πτωχοῖς"])
    assert not legacy.detect_violations(anarthrous)
    assert not legacy.detect_violations(pronoun)


def test_osin_and_aino_future_passive_parses() -> None:
    known = {
        "τρυγαω": ("τρυγάω", "V-"),
        "ποιεω": ("ποιέω", "V-"),
        "ξηραινω": ("ξηραίνω", "V-"),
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
    moods = {hit[1].mood for hit in inf.analyze_surface("τρυγῶσιν")}
    lemmas = {hit[0] for hit in inf.analyze_surface("τρυγῶσιν")}
    assert lemmas == {"τρυγάω"}
    assert moods == {"I", "S"}
    poieo = inf.analyze_surface("ποιῶσιν")
    assert {hit[0] for hit in poieo} == {"ποιέω"}
    assert {hit[1].mood for hit in poieo} == {"S"}
    both = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas={
            "τρυγαω": ("τρυγάω", "V-"),
            "τρυγεω": ("τρυγέω", "V-"),
        },
    )
    competing = both.analyze_surface("τρυγῶσιν")
    assert {hit[0] for hit in competing} == {"τρυγάω", "τρυγέω"}
    assert any(hit[0] == "τρυγάω" and hit[1].mood == "I" for hit in competing)
    assert any(hit[0] == "τρυγέω" and hit[1].mood == "S" for hit in competing)
    fut = inf.analyze_surface("ξηρανθήσεται")[0]
    assert fut[0] == "ξηραίνω"
    assert fut[1].tense == "F" and fut[1].voice == "P" and fut[1].number == "S"
    feat = GreekMorphFeatures(
        pos="V-", person="3", tense="F", voice="P", mood="I", number="S"
    )
    assert _bare_greek_key(inf.inflect("ξηραίνω", feat)) == "ξηρανθησεται"
    assert _bare_greek_key(legacy.inflect("ξηραίνω", feat)) == "ξηραινθησεται"
    assert legacy.analyze_surface("τρυγῶσιν")[0][0] != "τρυγάω"
    assert legacy.analyze_surface("ξηρανθήσεται")[0][0] != "ξηραίνω"


def test_attested_osin_keeps_tense_and_adds_only_present_ambiguity() -> None:
    from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector

    repo = Path(__file__).resolve().parents[1]
    inf = load_analyzer_inflector(repo / "data/mappings/model-v5")
    born = inf.analyze_surface("γεννῶσι")
    born_moods = {h[1].mood for h in born if h[0] == "γεννάω" and h[1].tense == "P"}
    assert born_moods >= {"I", "S"}
    live = inf.analyze_surface("ζῶσιν")
    live_moods = {h[1].mood for h in live if h[0] == "ζάω" and h[1].tense == "P"}
    assert live_moods >= {"I", "S"}
    aor = inf.analyze_surface("καταστρηνιάσωσιν")
    assert aor[0][0] == "καταστρηνιάω"
    assert aor[0][1].tense == "A" and aor[0][1].mood == "S"
    assert not any(h[1].tense == "P" and h[1].mood == "I" for h in aor)
    speak = inf.analyze_surface("λαλῶσιν")
    assert any(h[0] == "λαλέω" and h[1].mood == "S" for h in speak)
    assert not any(
        h[0] == "λαλέω" and h[1].tense == "P" and h[1].mood == "I" for h in speak
    )
