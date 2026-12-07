# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Factored PBSMT phrase extraction, stack decoding, and zero-leakage."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from zetodos_thomas.experiments.pbsmt.decoder import (
    FactoredPbsmtDecoder,
    PbsmtWeights,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.experiments.pbsmt.phrase_extractor import (
    ORIENT_DISC,
    ORIENT_MONO,
    ORIENT_SWAP,
    FactoredPhraseTable,
    extract_consistent_phrases,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.holdouts import HoldoutValidationError
from zetodos_thomas.ingest.paths import resolve_thomas_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.reconstruct.koine_lm import KoineNgramLM, morph_lm_key
from zetodos_thomas.schemas.candidate_trace import ChunkTrace
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PBSMT_DIR = REPO_ROOT / "python" / "zetodos_thomas" / "experiments" / "pbsmt"


def _make_coptic_unit(
    unit_id: str,
    specs: list[tuple[str, str, str]],
    *,
    source_id: str = "copsahhorner",
    langs: list[str | None] | None = None,
) -> CopticUnit:
    ms: list[CopticMorpheme] = []
    for idx, (norm, lemma, pos) in enumerate(specs):
        ms.append(
            CopticMorpheme(
                group_seq=idx,
                norm=norm,
                lemma=lemma,
                pos=pos,
                lang=langs[idx] if langs else None,
            )
        )
    txt = " ".join(s[0] for s in specs)
    return CopticUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        morphemes=ms,
    )


def _make_greek_unit(
    unit_id: str,
    specs: list[tuple[str, str, str, str]],
    *,
    source_id: str = "morphgnt-sblgnt",
) -> GreekUnit:
    toks: list[GreekToken] = []
    for idx, (surf, lemma, pos, parse) in enumerate(specs):
        toks.append(
            GreekToken(
                id=f"{unit_id}.{idx}",
                unit_id=unit_id,
                seq=idx,
                surface=surf,
                normalized=surf,
                lemma=lemma,
                morph=GreekMorphFeatures.from_morphgnt(pos, parse),
            )
        )
    txt = " ".join(s[0] for s in specs)
    return GreekUnit(
        unit_id=unit_id,
        source_id=source_id,
        book="john",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        tokens=toks,
    )


def test_extract_consistent_phrases_monotone_crossing_and_unaligned() -> None:
    # 1. Pure monotone 3x3 -> all 6 contiguous spans (1..3)
    mono = extract_consistent_phrases(3, 3, [(0, 0), (1, 1), (2, 2)])
    spans = {(o.f_start, o.f_end, o.e_start, o.e_end) for o in mono}
    assert spans == {
        (0, 0, 0, 0),
        (1, 1, 1, 1),
        (2, 2, 2, 2),
        (0, 1, 0, 1),
        (1, 2, 1, 2),
        (0, 2, 0, 2),
    }
    for o in mono:
        assert o.lr_orient == ORIENT_MONO
        assert o.rl_orient == ORIENT_MONO

    # 2. Swap on positions 0 and 1: (0,1), (1,0), (2,2)
    swapped = extract_consistent_phrases(3, 3, [(0, 1), (1, 0), (2, 2)])
    by_span = {(o.f_start, o.f_end, o.e_start, o.e_end): o for o in swapped}
    # Consistent spans must include individual swapped tokens & merged [0..1]
    assert (0, 0, 1, 1) in by_span
    assert (1, 1, 0, 0) in by_span
    assert (0, 1, 0, 1) in by_span
    assert (2, 2, 2, 2) in by_span
    assert (0, 2, 0, 2) in by_span
    # Inconsistent crossing span [1..2] -> [0..2] MUST NOT be extracted
    assert (1, 2, 0, 2) not in by_span
    # Check swap orientations:
    # Span f=[1..1], e=[0..0] has (f_s-1=0, e_e+1=1) in alignment -> lr = SWAP
    assert by_span[(1, 1, 0, 0)].lr_orient == ORIENT_SWAP
    # Span f=[0..0], e=[1..1] has (f_e+1=1, e_s-1=0) in alignment -> rl = SWAP
    assert by_span[(0, 0, 1, 1)].rl_orient == ORIENT_SWAP

    # 3. Unaligned boundary words allowed up to 1 token only
    # Target 0 and 1 are unaligned; (0, 2) is aligned.
    unaligned = extract_consistent_phrases(1, 3, [(0, 2)], max_unaligned_boundary=1)
    u_spans = {(o.f_start, o.f_end, o.e_start, o.e_end) for o in unaligned}
    assert (0, 0, 2, 2) in u_spans
    assert (0, 0, 1, 2) in u_spans  # expanded 1 unaligned token left
    assert (0, 0, 0, 2) not in u_spans  # 2 unaligned tokens exceeds limit=1


def test_msd_counts_four_features_and_save_load_roundtrip(tmp_path: Path) -> None:
    c1 = _make_coptic_unit(
        "john.1.1",
        [("ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD"), ("ⲓⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP")],
    )
    g1 = _make_greek_unit(
        "john.1.1",
        [
            ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
            ("ὁ", "ὁ", "RA", "----NSM-"),
            ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
        ],
    )
    # Second sentence swaps source order relative to Greek
    c2 = _make_coptic_unit(
        "john.1.2",
        [("ⲓⲥ", "ⲓⲏⲥⲟⲩⲥ", "NPROP"), ("ⲡⲉϫⲉ", "ⲡⲉϫⲉ", "VBD")],
    )
    g2 = _make_greek_unit(
        "john.1.2",
        [
            ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
            ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
        ],
    )

    table = FactoredPhraseTable.build_from_bitext(
        nt_pairs=[(c1, g1), (c2, g2)],
        ot_pairs=[],
        precomputed_alignments=[[(0, 0), (1, 2)], [(0, 1), (1, 0)]],
    )

    # Exact multiword phrase `ⲡⲉϫⲉ|VBD ⲓⲏⲥⲟⲩⲥ|N` -> `εἶπεν ὁ Ἰησοῦς`
    hits = table.lookup_surface(("ⲡⲉϫⲉ|VBD", "ⲓⲏⲥⲟⲩⲥ|N"))
    assert hits
    top = hits[0]
    assert top.target_surfaces == ("εἶπεν", "ὁ", "Ἰησοῦς")
    # All 4 phrase features must be valid negative/zero log-probabilities
    assert top.log_p_ef <= 0.0
    assert top.log_p_fe <= 0.0
    assert top.log_lex_ef <= 0.0
    assert top.log_lex_fe <= 0.0
    assert top.count_nt > 0.0
    # MSD probabilities sum to ~1.0
    assert math.isclose(sum(math.exp(x) for x in top.msd_lr), 1.0, rel_tol=1e-2)
    assert math.isclose(sum(math.exp(x) for x in top.msd_rl), 1.0, rel_tol=1e-2)

    # Swapped unigram `ⲡⲉϫⲉ|VBD` -> `εἶπεν` must have non-trivial swap mass in lr
    v_hits = table.lookup_surface(("ⲡⲉϫⲉ|VBD",))
    assert v_hits
    assert v_hits[0].msd_lr[ORIENT_SWAP] > v_hits[0].msd_lr[ORIENT_DISC]

    # Save/load roundtrip for both .json and .json.gz
    for fname in ("pt.json", "pt.json.gz"):
        p = tmp_path / fname
        table.save(p)
        reloaded = FactoredPhraseTable.load(p)
        assert reloaded.lookup_surface(("ⲡⲉϫⲉ|VBD", "ⲓⲏⲥⲟⲩⲥ|N")) == hits
        assert (
            reloaded.stats["surface_phrase_pairs"]
            == table.stats["surface_phrase_pairs"]
        )


def test_factored_morph_template_generalization_via_inflector() -> None:
    # Train on 2 sentences with `APST + PPERS(3ms) + V` -> 3sg Aorist Active Ind
    c1 = _make_coptic_unit(
        "john.2.1",
        [("ⲁ", "ⲁ", "APST"), ("ϥ", "ⲛⲧⲟϥ", "PPERS"), ("ϫⲱ", "ϫⲱ", "V")],
    )
    g1 = _make_greek_unit("john.2.1", [("εἶπεν", "λέγω", "V-", "3AAI-S--")])
    c2 = _make_coptic_unit(
        "john.2.2",
        [("ⲁ", "ⲁ", "APST"), ("ϥ", "ⲛⲧⲟϥ", "PPERS"), ("ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V")],
    )
    g2 = _make_greek_unit("john.2.2", [("ἤκουσεν", "ἀκούω", "V-", "3AAI-S--")])

    inflector = GreekInflector(
        paradigms={
            ("λέγω", "V-:3AAI-S--"): "εἶπεν",
            ("ἀκούω", "V-:3AAI-S--"): "ἤκουσεν",
            ("νηστεύω", "V-:3AAI-S--"): "ἐνήστευσεν",
        },
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
    )
    ccl = CclLexicon(
        loanwords={
            "ⲣⲛⲏⲥⲧⲉⲩⲉ": [
                LoanwordEntry(
                    coptic_lemma="ⲣⲛⲏⲥⲧⲉⲩⲉ",
                    greek_lemma="νηστεύω",
                    greek_pos="V-",
                )
            ]
        },
        itacism_index={},
        greek_genders={},
    )

    table = FactoredPhraseTable.build_from_bitext(
        nt_pairs=[(c1, g1), (c2, g2)],
        ot_pairs=[],
        ccl_lexicon=ccl,
        precomputed_alignments=[[(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (2, 0)]],
    )
    # Factored template `(ⲁ|APST, ⲛⲧⲟϥ|PPERS, <V>)` must be learned empirically
    tmpls = table.lookup_templates(("ⲁ|APST", "ⲛⲧⲟϥ|PPERS", "<V>"))
    assert tmpls
    assert tmpls[0].template_tokens == ("<SLOT>|V-:3AAI-S--",)

    lm = KoineNgramLM(
        unigram_logp={
            morph_lm_key(
                "νηστεύω", GreekMorphFeatures.from_morphgnt("V-", "3AAI-S--")
            ): -1.0
        },
        bigram_logp={},
        trigram_logp={},
        surface_bi_logp={},
    )
    dec = FactoredPbsmtDecoder(
        phrase_table=table,
        ngram_lm=lm,
        paradigm_inflector=inflector,
        ccl_lexicon=ccl,
        use_rescorer=False,
    )
    # Test unseen Coptic verb `ⲣⲛⲏⲥⲧⲉⲩⲉ` (Greek loanword) in `APST + 3ms + V`
    test_u = _make_coptic_unit(
        "john.2.3",
        [
            ("ⲁ", "ⲁ", "APST"),
            ("ϥ", "ⲛⲧⲟϥ", "PPERS"),
            ("ⲣⲛⲏⲥⲧⲉⲩⲉ", "ⲣⲛⲏⲥⲧⲉⲩⲉ", "V"),
        ],
        langs=[None, None, "Greek"],
    )
    nbest = dec.decode_chunk_nbest(test_u.morphemes)
    assert nbest
    assert any("ἐνήστευσεν" in h.text for h in nbest)


def test_stack_decoder_reordering_nbest_and_chunk_trace_export(
    tmp_path: Path,
) -> None:
    # Two-phrase sentence where LM strongly prefers reversed order (B A) over (A B)
    c1 = _make_coptic_unit(
        "john.3.1",
        [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"), ("ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N")],
    )
    g1 = _make_greek_unit(
        "john.3.1",
        [
            ("θεός", "θεός", "N-", "----NSM-"),
            ("λόγος", "λόγος", "N-", "----NSM-"),
        ],
    )
    c2 = _make_coptic_unit(
        "john.3.2",
        [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"), ("ⲛⲟⲩⲧⲉ", "ⲛⲟⲩⲧⲉ", "N")],
    )
    g2 = _make_greek_unit(
        "john.3.2",
        [
            ("θεός", "θεός", "N-", "----NSM-"),
            ("ῥῆμα", "ῥῆμα", "N-", "----NSN-"),
        ],
    )
    table = FactoredPhraseTable.build_from_bitext(
        nt_pairs=[(c1, g1), (c2, g2)],
        ot_pairs=[],
        precomputed_alignments=[[(0, 1), (1, 0)], [(0, 1), (1, 0)]],
    )
    k_theos = morph_lm_key("θεός", GreekMorphFeatures.from_morphgnt("N-", "----NSM-"))
    k_logos = morph_lm_key("λόγος", GreekMorphFeatures.from_morphgnt("N-", "----NSM-"))
    k_rhema = morph_lm_key("ῥῆμα", GreekMorphFeatures.from_morphgnt("N-", "----NSN-"))
    lm = KoineNgramLM(
        unigram_logp={k_theos: -1.0, k_logos: -1.0, k_rhema: -1.2},
        bigram_logp={
            ("<s>", k_theos): -0.2,
            (k_theos, k_logos): -0.2,
            (k_theos, k_rhema): -0.4,
            (k_logos, "</s>"): -0.2,
        },
        trigram_logp={("<s>", k_theos, k_logos): -0.1},
        surface_bi_logp={("<s>", "θεός"): -0.1, ("θεός", "λόγος"): -0.1},
    )
    inflector = GreekInflector(
        paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
    )
    dec = FactoredPbsmtDecoder(
        phrase_table=table,
        ngram_lm=lm,
        paradigm_inflector=inflector,
        weights=PbsmtWeights(
            beam_size=16,
            distortion_limit=4,
            w_lm=1.5,
            w_dist=0.1,
            nbest_size=10,
        ),
        use_rescorer=False,
    )

    traces: list[ChunkTrace] = []
    gen = dec.decode_unit(c1, trace_out=traces)
    assert gen.greek_text == "θεός λόγος"
    assert len(traces) == 1
    tr = traces[0]
    assert tr.unit_id == "john.3.1"
    assert len(tr.candidates) >= 2
    assert all(c.source_generator == "pbsmt" for c in tr.candidates)
    # Distinct candidate texts in N-best
    cand_texts = [c.text for c in tr.candidates]
    assert len(cand_texts) == len(set(cand_texts))
    assert "θεός λόγος" in cand_texts
    assert "θεός ῥῆμα" in cand_texts

    # Verify JSONL export and Pydantic roundtrip
    jsonl_path = tmp_path / "candidates_test.jsonl"
    write_chunk_traces_jsonl(traces, jsonl_path)
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    loaded_tr = ChunkTrace.model_validate(json.loads(lines[0]))
    assert loaded_tr.selected_text == "θεός λόγος"
    assert loaded_tr.candidates[0].source_generator == "pbsmt"


def test_strict_zero_leakage_refusal_and_clean_imports() -> None:
    good_c = _make_coptic_unit("john.1.1", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N")])
    good_g = _make_greek_unit("john.1.1", [("λόγος", "λόγος", "N-", "----NSM-")])

    # Synthetic Thomas, P.Oxy., holdout, and dev units must raise HoldoutValidationError
    bad_cases = [
        (
            _make_coptic_unit(
                "thomas.1", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N")], source_id="dilley-thomas"
            ),
            good_g,
            None,
        ),
        (
            good_c,
            _make_greek_unit(
                "poxy-654-dclp.1",
                [("λόγος", "λόγος", "N-", "----NSM-")],
                source_id="poxy-654-dclp",
            ),
            None,
        ),
        (
            _make_coptic_unit("matthew.13.31", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N")]),
            _make_greek_unit("matthew.13.31", [("λόγος", "λόγος", "N-", "----NSM-")]),
            {"matthew.13.31"},  # NT holdout
        ),
        (
            _make_coptic_unit("matthew.5.3", [("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N")]),
            _make_greek_unit("matthew.5.3", [("λόγος", "λόγος", "N-", "----NSM-")]),
            {"matthew.5.3"},  # NT dev
        ),
    ]
    for bc, bg, excl in bad_cases:
        with pytest.raises(HoldoutValidationError):
            FactoredPhraseTable.build_from_bitext(
                nt_pairs=[(bc, bg)],
                ot_pairs=[],
                excluded_ids=excl,
                precomputed_alignments=[[(0, 0)]],
            )

    # Real Dilley Thomas unit must also be refused at runtime
    thomas = load_thomas_corpus(resolve_thomas_path(REPO_ROOT))
    thomas_7 = next(u for u in thomas.units if u.unit_id == "thomas.7")
    with pytest.raises(HoldoutValidationError):
        FactoredPhraseTable.build_from_bitext(
            nt_pairs=[(thomas_7, good_g)],
            ot_pairs=[],
            precomputed_alignments=[[(0, 0)]],
        )

    # AST scan: phrase_extractor.py and decoder.py must NEVER import eval or fragments
    forbidden_imports = ("eval", "fragments", "dclp_fragments", "fragment_clause_map")
    forbidden_literals = (
        "greek-thomas-fragments",
        "fragment-clause-map",
        "dclp/",
        "sahidica",
        "ntaeg",
        "bohairica",
        "ud_coptic",
        "coptic_scriptorium_mark",
    )
    for fname in ("phrase_extractor.py", "decoder.py"):
        fpath = PBSMT_DIR / fname
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_imports:
                        assert bad not in alias.name, f"{fname} imports {alias.name!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden_imports:
                    assert bad not in node.module, f"{fname} imports {node.module!r}"
        low = src.lower()
        for lit in forbidden_literals:
            assert lit not in low, f"{fname} references forbidden literal {lit!r}"
