# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 2B Hybrid MBR, Clause Splicing & Round-Trip Verification."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from torch import Tensor

from zetodos_thomas.experiments.mbr.clause_splicer import (
    POSTPOSITIVE_MARKERS_BARE,
    ClauseSpliceConfig,
    extract_coptic_clauses,
    find_greek_clause_boundaries,
    generate_clause_splices,
    splice_and_rescore_chunk,
)
from zetodos_thomas.experiments.mbr.roundtrip import (
    batched_greedy_reverse_decode_with_model,
    compute_roundtrip_features,
    compute_roundtrip_gap_deltas,
    count_serialized_coptic_negations,
    extract_serialized_coptic_content_lemmas,
)
from zetodos_thomas.experiments.mbr.selector import (
    MbrConfig,
    QualityAwareMbrSelector,
    _merge_candidates,
    analyze_greek_candidate,
    compute_posterior_weights,
    koine_mbr_utility,
    morph_tag_lcs_f1,
    ordered_content_lemma_lcs_f1,
    sentence_chrf_pp,
)
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.s4_selector import _is_lfs_pointer
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"
TAGGER_PATH = REPO_ROOT / "data" / "experiments" / "greek_tagger" / "morph_tagger.json"
V5_TOKENIZER_PATH = MODEL_V5_DIR / "tokenizer.model"


def _load_optional_tagger() -> KoineMorphTagger | None:
    if (MODEL_V5_DIR / "morph-tagger-meta.json.gz").is_file():
        return KoineMorphTagger.load_shards(MODEL_V5_DIR)
    if TAGGER_PATH.is_file():
        return KoineMorphTagger.load_json(TAGGER_PATH)
    return None


def test_koine_mbr_utility_symmetry_reflexivity_and_bounds() -> None:
    """Composite utility & components must satisfy [0, 1] bounds, u(h,h)=1, symmetry."""
    tagger = _load_optional_tagger()
    s1 = "μακάριοι οἱ πτωχοί τῷ πνεύματι ὅτι αὐτῶν ἐστίν ἡ βασιλεία τῶν οὐρανῶν"
    s2 = "μακάριοι οἱ πτωχοί ἐν πνεύματι ὅτι ἡ βασιλεία τῶν οὐρανῶν"
    s3 = "λέγω ὑμῖν ἀμήν"

    a1 = analyze_greek_candidate(s1, tagger=tagger)
    a2 = analyze_greek_candidate(s2, tagger=tagger)
    a3 = analyze_greek_candidate(s3, tagger=tagger)
    a_empty = analyze_greek_candidate("", tagger=tagger)

    for a in (a1, a2, a3):
        assert ordered_content_lemma_lcs_f1(a, a) == pytest.approx(1.0)
        assert morph_tag_lcs_f1(a, a) == pytest.approx(1.0)
        assert sentence_chrf_pp(a, a, beta=2.0, symmetric=True) == pytest.approx(1.0)
        assert sentence_chrf_pp(a, a, beta=2.0, symmetric=False) == pytest.approx(1.0)
        assert koine_mbr_utility(a, a, symmetric_chrf=True) == pytest.approx(1.0)

    # Empty string edge cases
    assert koine_mbr_utility(a_empty, a_empty) == pytest.approx(1.0)
    assert koine_mbr_utility(a1, a_empty) == pytest.approx(0.0)
    assert koine_mbr_utility(a_empty, a1) == pytest.approx(0.0)

    # Strict symmetry & [0, 1] bounds across unequal-length Koine pairs
    for x, y in ((a1, a2), (a1, a3), (a2, a3)):
        u_xy = koine_mbr_utility(x, y, symmetric_chrf=True)
        u_yx = koine_mbr_utility(y, x, symmetric_chrf=True)
        assert 0.0 <= u_xy <= 1.0
        assert u_xy == pytest.approx(u_yx, abs=1e-9)
        assert ordered_content_lemma_lcs_f1(x, y) == pytest.approx(
            ordered_content_lemma_lcs_f1(y, x), abs=1e-9
        )
        assert morph_tag_lcs_f1(x, y) == pytest.approx(morph_tag_lcs_f1(y, x), abs=1e-9)

    # Close pair must outscore unrelated sentence
    assert koine_mbr_utility(a1, a2) > koine_mbr_utility(a1, a3) + 0.40

    # Ordered content-lemma LCS must penalize inverted word order
    ord_a = analyze_greek_candidate("ἄνθρωπος βλέπει πόλιν μεγάλην", tagger=tagger)
    ord_b = analyze_greek_candidate("μεγάλην πόλιν βλέπει ἄνθρωπος", tagger=tagger)
    assert ordered_content_lemma_lcs_f1(ord_a, ord_b) < 0.5


def test_mbr_posteriors_and_multi_generator_consensus_selection() -> None:
    """Multi-generator consensus MBR suppresses single-model outliers & exports."""
    tagger = _load_optional_tagger()
    # Outlier has slightly higher single-model fwd_n in v5, but consensus candidates
    # across v5 + knn_mt + pbsmt strongly agree on "ἐπί τῶν δωμάτων".
    cands = [
        ScoredCandidate(
            text="κηρύξατε ἐπί τῶν δώρων καί τάς ἀγέλας",
            source_generator="v5_beam",
            features={
                "fwd_n": -0.40,
                "lm_n": -3.9,
                "agree_pen": 0.0,
                "bare_copy_pen": 0.0,
                "under_pen": 0.0,
            },
            total_score=-0.40,
        ),
        ScoredCandidate(
            text="κηρύξατε ἐπί τῶν δωμάτων",
            source_generator="v5_beam",
            features={
                "fwd_n": -0.48,
                "lm_n": -3.5,
                "agree_pen": 0.0,
                "bare_copy_pen": 0.0,
                "under_pen": 0.0,
            },
            total_score=-0.48,
        ),
        ScoredCandidate(
            text="κηρύξατε ἐπί τῶν δωμάτων",
            source_generator="knn_mt",
            features={
                "fwd_n": -0.45,
                "lm_n": -3.5,
                "agree_pen": 0.0,
                "bare_copy_pen": 0.0,
                "under_pen": 0.0,
            },
            total_score=-0.45,
        ),
        ScoredCandidate(
            text="κηρύξατε ἐπί τῶν δωμάτων",
            source_generator="pbsmt",
            features={
                "pbsmt_norm": -1.2,
                "neural_lm": -3.5,
                "agree_pen": 0.0,
            },
            total_score=-1.2,
        ),
        ScoredCandidate(
            text="κηρύξατε ἐπί τά δώματα",
            source_generator="pbsmt",
            features={
                "pbsmt_norm": -1.35,
                "neural_lm": -3.8,
                "agree_pen": 0.0,
            },
            total_score=-1.35,
        ),
    ]

    merged = _merge_candidates(cands)
    assert len(merged) == 3  # exact duplicate merged across v5 + knn_mt + pbsmt
    for mode in ("neural", "noisy_channel", "multi_gen"):
        q = compute_posterior_weights(merged, MbrConfig(posterior_mode=mode, tau=0.25))
        assert len(q) == len(merged)
        assert all(p >= 0.0 for p in q)
        assert sum(q) == pytest.approx(1.0, abs=1e-9)

    selector = QualityAwareMbrSelector(tagger=tagger)
    cfg = MbrConfig(
        posterior_mode="multi_gen",
        tau=0.25,
        gamma_fwd=0.0,
        gamma_lm=0.04,
        gamma_pen=0.15,
    )
    res = selector.select(cands, config=cfg)
    assert res.selected is not None
    assert res.selected.norm_text == "κηρύξατε ἐπί τῶν δωμάτων"
    assert set(res.selected.generators) == {"v5", "knn_mt", "pbsmt"}
    assert "mbr_utility" in res.selected.features
    assert res.selected.features["mbr_gen_count"] == 3.0
    assert 0.0 <= res.selected.mbr_utility <= 1.0

    # Hard penalties in Hybrid MBR demote penalized candidates
    penalized = [
        ScoredCandidate(
            text="μακάριοι οἱ πτωχοί",
            source_generator="v5_beam",
            features={
                "fwd_n": -0.30,
                "lm_n": -3.5,
                "agree_pen": 1.5,
                "bare_copy_pen": 2.0,
                "under_pen": 0.0,
            },
        ),
        ScoredCandidate(
            text="μακάριοι οἱ πτωχοί τῷ πνεύματι",
            source_generator="v5_beam",
            features={
                "fwd_n": -0.35,
                "lm_n": -3.4,
                "agree_pen": 0.0,
                "bare_copy_pen": 0.0,
                "under_pen": 0.0,
            },
        ),
    ]
    res_pen = selector.select(
        penalized,
        config=MbrConfig(
            posterior_mode="neural",
            tau=0.25,
            gamma_lm=0.05,
            gamma_pen=0.30,
        ),
    )
    assert res_pen.selected is not None
    assert res_pen.selected.norm_text == "μακάριοι οἱ πτωχοί τῷ πνεύματι"


def _make_two_clause_coptic_morphemes(seq_offset: int = 10) -> list[CopticMorpheme]:
    """Synthetic 2-clause Coptic chunk: '... ⲁⲩⲱ ...' with non-zero seq offset."""
    specs = [
        ("ⲡ", "ⲡ", "ART"),
        ("ⲣⲱⲙⲉ", "ⲣⲱⲙⲉ", "N"),
        ("ⲁ", "ⲁ", "APST"),
        ("ϥ", "ⲛⲧⲟϥ", "PPERS"),
        ("ⲥⲱⲧⲙ", "ⲥⲱⲧⲙ", "V"),
        ("ⲉ", "ⲉ", "PREP"),
        ("ⲡ", "ⲡ", "ART"),
        ("ϣⲁϫⲉ", "ϣⲁϫⲉ", "N"),
        ("ⲁⲩⲱ", "ⲁⲩⲱ", "CONJ"),
        ("ⲁ", "ⲁ", "APST"),
        ("ϥ", "ⲛⲧⲟϥ", "PPERS"),
        ("ⲃⲱⲕ", "ⲃⲱⲕ", "V"),
        ("ⲉ", "ⲉ", "PREP"),
        ("ⲡ", "ⲡ", "ART"),
        ("ⲏⲓ", "ⲏⲓ", "N"),
    ]
    return [
        CopticMorpheme(
            seq=seq_offset + i,
            group_seq=i,
            norm=norm,
            lemma=lem,
            pos=pos,
        )
        for i, (norm, lem, pos) in enumerate(specs)
    ]


def test_clause_splicer_boundaries_and_seam_preservation() -> None:
    """Clause splicer respects Wackernagel postpositives & avoids seam artifacts."""
    # 1. Clause boundary detection: postpositive δέ splits at i-1, καί/ἀλλά at i
    words_post = "ὁ ἄνθρωπος ἤκουσεν τόν λόγον εἶπεν δέ αὐτοῖς ἀλλά ἐπορεύθη".split()
    bounds = find_greek_clause_boundaries(words_post, min_side_words=2)
    b_map = {b.split_idx: b for b in bounds}
    # "εἶπεν" is at index 5, "δέ" at index 6 -> split at 5 so right starts "εἶπεν δέ"
    assert 5 in b_map
    assert b_map[5].is_postpositive is True
    assert b_map[5].marker_bare == "δε"
    assert words_post[5] == "εἶπεν"
    # "ἀλλά" is at index 8 -> split at 8
    assert 8 in b_map
    assert b_map[8].is_postpositive is False
    assert b_map[8].marker_bare == "αλλα"

    # 2. Coptic clause extraction with non-zero seq_offset preserves orig_seqs
    ms = _make_two_clause_coptic_morphemes(seq_offset=25)
    clauses = extract_coptic_clauses(ms, unit_id="test.chunk")
    assert len(clauses) == 2
    assert clauses[0].orig_seqs[0] == 25
    assert clauses[1].leading_coptic_marker == "ⲁⲩⲱ"
    assert "και" in clauses[1].expected_greek_markers

    # 3. Splicing combines Clause 1 from v5 with Clause 2 from pbsmt cleanly
    cand_v5 = ScoredCandidate(
        text="ὁ ἄνθρωπος ἤκουσεν τόν λόγον καί ἔπεσεν εἰς τόν κῆπον",
        source_generator="v5",
        total_score=-0.4,
    )
    cand_pbsmt = ScoredCandidate(
        text="ἄνθρωπος ἀκούει λόγους καί ἐπορεύθη εἰς τόν οἶκον",
        source_generator="pbsmt",
        total_score=-1.2,
    )
    n_cl, metas = generate_clause_splices(
        ms,
        [cand_v5, cand_pbsmt],
        decoder=None,
        config=ClauseSpliceConfig(min_clause_words=2, max_splices_per_chunk=10),
    )
    assert n_cl == 2
    spliced_texts = {m.text for m in metas}
    expected = "ὁ ἄνθρωπος ἤκουσεν τόν λόγον καί ἐπορεύθη εἰς τόν οἶκον"
    assert expected in spliced_texts
    for m in metas:
        # Seam check: right segment never starts with a bare Wackernagel postpositive
        r_words = m.right_segment.split()
        assert r_words
        assert r_words[0] not in POSTPOSITIVE_MARKERS_BARE
        assert m.left_segment.split()[-1] != r_words[0]

    # Offline wrapper returns ScoredCandidate objects with splice metadata
    res = splice_and_rescore_chunk(
        unit_id="test.chunk",
        chunk_idx=0,
        morphemes=ms,
        candidates=[cand_v5, cand_pbsmt],
        decoder=None,
    )
    assert res.num_coptic_clauses == 2
    assert len(res.spliced_candidates) == len(metas)
    assert all(c.source_generator == "spliced" for c in res.spliced_candidates)

    # Single-clause chunk must produce zero splices
    single_ms = ms[:8]
    n_single, single_metas = generate_clause_splices(
        single_ms, [cand_v5, cand_pbsmt], decoder=None
    )
    assert n_single == 1
    assert single_metas == []


def test_roundtrip_coptic_features_and_gap_delta_direction() -> None:
    """Round-trip Coptic features catch omissions, hallucinations & polarity flips."""
    orig = (
        "<DOM_NT> αυω πεϫα <LEM> πεϫε ϥ ϫε π ετ να <POS_FUT> ϩε "
        "ε τ ϩερμηνεια ν νει ϣαϫε ϥ να <POS_FUT> ϫιϯπε αν <POS_NEG> ν π μου <PUNCT>"
    )
    lems = extract_serialized_coptic_content_lemmas(orig)
    assert "πεϫε" in lems
    assert "ϩε" in lems
    assert "ϩερμηνεια" in lems
    assert "ϣαϫε" in lems
    assert "ϫιϯπε" in lems
    assert "μου" in lems
    # Function morphemes & explicit <POS_FUT>/<POS_NEG> must be excluded
    assert "αυω" not in lems
    assert "αν" not in lems
    assert count_serialized_coptic_negations(orig) == 1

    # 1. Exact identity round-trip
    f_exact, _, _ = compute_roundtrip_features(orig, orig)
    assert f_exact.rt_coptic_content_recall == pytest.approx(1.0)
    assert f_exact.rt_coptic_content_prec == pytest.approx(1.0)
    assert f_exact.rt_coptic_content_f1 == pytest.approx(1.0)
    assert f_exact.rt_neg_diff == 0.0

    # 2. Omission: drop 'ϩερμηνεια' and 'μου'
    rt_omit = (
        "<DOM_NT> πεϫα <LEM> πεϫε ϥ ϫε π ετ να <POS_FUT> ϩε "
        "ν νει ϣαϫε ϥ να <POS_FUT> ϫιϯπε αν <POS_NEG>"
    )
    f_omit, _, _ = compute_roundtrip_features(orig, rt_omit)
    assert f_omit.rt_coptic_content_recall < 0.75
    assert f_omit.rt_coptic_content_prec == pytest.approx(1.0)
    assert f_omit.rt_coptic_content_f1 < f_exact.rt_coptic_content_f1
    assert f_omit.rt_neg_diff == 0.0

    # 3. Hallucination + polarity drop: add spurious 'ϩβσω', drop 'αν <POS_NEG>'
    rt_hall = (
        "<DOM_NT> πεϫα <LEM> πεϫε ϥ ϫε π ετ να <POS_FUT> ϩε "
        "ε τ ϩερμηνεια ν τ ϩβσω ν νει ϣαϫε ϥ να <POS_FUT> ϫιϯπε ν π μου"
    )
    f_hall, _, _ = compute_roundtrip_features(orig, rt_hall)
    assert f_hall.rt_coptic_content_recall == pytest.approx(1.0)
    assert f_hall.rt_coptic_content_prec < 1.0
    assert f_hall.rt_neg_diff == 1.0

    # 4. Gap-pair delta direction check (rt_f1 helps oracle vs rev_n hurts oracle)
    gap_items = [
        (
            "u1#0",
            [
                ("sel_cand", 0.50, {"rev_n": -0.80, "rt_coptic_content_f1": 0.45}),
                ("ora_cand", 0.85, {"rev_n": -1.10, "rt_coptic_content_f1": 0.90}),
            ],
            "sel_cand",
        ),
        (
            "u2#0",
            [
                ("sel_cand", 0.60, {"rev_n": -0.70, "rt_coptic_content_f1": 0.55}),
                ("ora_cand", 0.90, {"rev_n": -0.95, "rt_coptic_content_f1": 0.88}),
            ],
            "sel_cand",
        ),
    ]
    diag = compute_roundtrip_gap_deltas(
        gap_items,
        feature_specs=(("rev_n", True), ("rt_coptic_content_f1", True)),
    )
    assert diag["n_gap_pairs"] == 2
    rows_raw = diag["rows"]
    assert isinstance(rows_raw, list)
    rows = {r["feature"]: r for r in rows_raw}
    assert rows["rev_n"]["delta_oracle_minus_selected"] < 0.0
    assert rows["rev_n"]["pct_hurts_oracle"] == 100.0
    assert rows["rt_coptic_content_f1"]["delta_oracle_minus_selected"] > 0.0
    assert rows["rt_coptic_content_f1"]["pct_helps_oracle"] == 100.0


class _MockTokenizer:
    """Minimal deterministic tokenizer for unit-testing batched greedy decode."""

    pad_id = 0
    bos_id = 1
    eos_id = 2
    unk_id = 3

    def __init__(self) -> None:
        self._pieces = [
            "<pad>",
            "<s>",
            "</s>",
            "<unk>",
            "<DOM_NT>",
            "πεϫε",
            "ϣαϫε",
            "μου",
            "<REV_COPTIC>",
            "λόγος",
            "θανάτου",
        ]
        self._to_id = {p: i for i, p in enumerate(self._pieces)}

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    def id_to_piece(self, tid: int) -> str:
        return self._pieces[tid]

    def encode(self, text: str) -> list[int]:
        ids = [self.bos_id]
        for w in text.split():
            ids.append(self._to_id.get(w, self.unk_id))
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        toks = [
            self._pieces[i]
            for i in ids
            if i not in {self.pad_id, self.bos_id, self.eos_id}
            and 0 <= i < len(self._pieces)
        ]
        return " ".join(toks)


class _ScriptedReverseModel:
    """Mock reverse transformer emitting deterministic scripted token IDs."""

    def __init__(self, script: list[int], vocab_size: int) -> None:
        self._script = script
        self._vocab_size = vocab_size

    def encode(self, src_ids: Tensor) -> tuple[Tensor, Tensor]:
        bsz, s_len = src_ids.shape
        return torch.zeros((bsz, s_len, 4)), src_ids.eq(0)

    def precompute_cross_kv(self, memory: Tensor) -> list[tuple[Tensor, Tensor]]:
        return [(memory, memory)]

    def decode_step(
        self,
        next_tok_ids: Tensor,
        *,
        step_idx: int,
        cross_kv: list[tuple[Tensor, Tensor]],
        src_pad_mask: Tensor | None,
        past_self_kv: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor]]]:
        bsz = next_tok_ids.size(0)
        logits = torch.full((bsz, self._vocab_size), -10.0)
        tid = self._script[step_idx] if step_idx < len(self._script) else 2
        logits[:, tid] = 10.0
        return logits, torch.zeros((bsz, 4)), cross_kv


def test_batched_greedy_reverse_decode_mock_and_real_tokenizer() -> None:
    """Verify batched KV-cached greedy decoding on mock model AND real BPE tokenizer."""
    # 1. Mock deterministic reverse model
    mock_tok = _MockTokenizer()
    # Script emits: <DOM_NT>(4), πεϫε(5), ϣαϫε(6), </s>(2)
    mock_model = _ScriptedReverseModel([4, 5, 6, 2], vocab_size=mock_tok.vocab_size)
    decoded = batched_greedy_reverse_decode_with_model(
        mock_model,
        mock_tok,
        ["λόγος", "λόγος θανάτου"],
        max_new_tokens=10,
        batch_size=2,
        device="cpu",
    )
    assert decoded == ["<DOM_NT> πεϫε ϣαϫε", "<DOM_NT> πεϫε ϣαϫε"]
    rt_feats, orig_l, rt_l = compute_roundtrip_features(
        "<DOM_NT> πεϫε ϣαϫε", decoded[0]
    )
    assert orig_l == ["πεϫε", "ϣαϫε"]
    assert rt_l == ["πεϫε", "ϣαϫε"]
    assert rt_feats.rt_coptic_content_f1 == pytest.approx(1.0)

    # 2. Real model-v5 BilingualTokenizer with compact KoineSeq2SeqTransformer
    if V5_TOKENIZER_PATH.is_file() and not _is_lfs_pointer(V5_TOKENIZER_PATH):
        real_tok = BilingualTokenizer.load(V5_TOKENIZER_PATH)
        torch.manual_seed(0)
        tiny_cfg = Seq2SeqConfig(
            vocab_size=real_tok.vocab_size,
            d_model=32,
            n_heads=2,
            d_ff=64,
            num_enc_layers=1,
            num_dec_layers=1,
            dropout=0.0,
            attn_dropout=0.0,
            pad_id=real_tok.pad_id,
            bos_id=real_tok.bos_id,
            eos_id=real_tok.eos_id,
        )
        tiny_model = KoineSeq2SeqTransformer(tiny_cfg).eval()
        out = batched_greedy_reverse_decode_with_model(
            tiny_model,
            real_tok,
            ["εἶπεν Ἰησοῦς", "μακάριοι οἱ πτωχοί"],
            max_new_tokens=12,
            batch_size=2,
            device="cpu",
        )
        assert len(out) == 2
        assert all(isinstance(s, str) for s in out)
        # Round-trip features must be well-bounded on real tokenizer output
        rt_f, _, _ = compute_roundtrip_features("<DOM_NT> πεϫε ιησουσ", out[0])
        assert 0.0 <= rt_f.rt_coptic_content_recall <= 1.0
        assert 0.0 <= rt_f.rt_coptic_content_prec <= 1.0
        assert 0.0 <= rt_f.rt_coptic_content_f1 <= 1.0
        assert rt_f.rt_neg_diff >= 0.0
