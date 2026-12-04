# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 2A diverse candidate generation and cross-generation pooling."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from zetodos_thomas.align.lemma_aligner import LexicalCandidate, LexicalTranslationModel
from zetodos_thomas.experiments.diverse_gen.pooler import (
    DiverseCandidatePooler,
    DiversePoolConfig,
    build_counterfactual_gloss_source,
    detect_ambiguous_morphemes,
    epsilon_sample_ensemble,
    kv_constrained_beam_search,
    kv_unconstrained_beam_search,
    load_chunk_traces_jsonl,
    resolve_safe_torch_device,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.constrained_beam import _DEMOTIC_CHARS, has_local_loop_repeat
from zetodos_thomas.neural.corpus import serialize_coptic_morphemes
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, RerankWeights
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import (
    KoineCausalLM,
    KoineCausalLMConfig,
    KoineSeq2SeqTransformer,
    Seq2SeqConfig,
)
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"


class _TinyTokenizer:
    """Minimal deterministic tokenizer matching ``BilingualTokenizer`` API."""

    def __init__(self, vocab_size: int = 48) -> None:
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3
        self.vocab_size = vocab_size
        self._pieces: dict[int, str] = {
            0: "<pad>",
            1: "<s>",
            2: "</s>",
            3: "<unk>",
            4: "<DOM_NT>",
            5: "<GLOSS>",
            6: "<LOAN>",
            7: "\u2581ϣⲁϫⲉ",  # Demotic letter token (must be banned in Greek output)
        }
        for tid in range(8, vocab_size):
            prefix = "\u2581" if tid % 2 == 0 else ""
            # Pure Greek lowercase characters so normalize_greek_target preserves them
            letter = chr(ord("α") + ((tid - 8) % 16))
            self._pieces[tid] = f"{prefix}{letter}ω"

    def id_to_piece(self, tid: int) -> str:
        return self._pieces[int(tid)]

    def word_start_flags(self) -> list[bool]:
        return [
            (tid >= 8 and self._pieces[tid].startswith("\u2581"))
            for tid in range(self.vocab_size)
        ]

    def encode(
        self, text: str, *, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        toks = [
            8 + (sum(ord(ch) for ch in w) % (self.vocab_size - 10))
            for w in text.split()
        ]
        if not toks:
            toks = [8]
        out = toks
        if add_bos:
            out = [self.bos_id, *out]
        if add_eos:
            out = [*out, self.eos_id]
        return out

    def decode(self, ids: list[int]) -> str:
        parts = [
            self._pieces[i]
            for i in ids
            if i not in {self.pad_id, self.bos_id, self.eos_id}
        ]
        return "".join(parts).replace("\u2581", " ").strip()


def _tiny_seq2seq(seed: int, vocab_size: int = 48) -> KoineSeq2SeqTransformer:
    torch.manual_seed(seed)
    cfg = Seq2SeqConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_heads=2,
        d_ff=32,
        num_enc_layers=1,
        num_dec_layers=1,
        dropout=0.0,
        attn_dropout=0.0,
        max_len=64,
    )
    m = KoineSeq2SeqTransformer(cfg)
    m.eval()
    return m


def _tiny_lm(seed: int, vocab_size: int = 48) -> KoineCausalLM:
    torch.manual_seed(seed)
    cfg = KoineCausalLMConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_heads=2,
        d_ff=32,
        num_layers=1,
        dropout=0.0,
        attn_dropout=0.0,
        max_len=64,
    )
    lm = KoineCausalLM(cfg)
    lm.eval()
    return lm


def _build_synthetic_pooler(
    *,
    v5_seeds: tuple[int, ...] = (11, 22, 33),
    v4_seeds: tuple[int, ...] = (44, 55),
    lexical_model: LexicalTranslationModel | None = None,
    native_gloss_hints: dict[str, str] | None = None,
) -> DiverseCandidatePooler:
    tok = cast(BilingualTokenizer, _TinyTokenizer(vocab_size=48))
    empty_ccl = CclLexicon(
        loanwords={}, itacism_index={}, greek_genders={}, source_sha256="test"
    )
    empty_inf = GreekInflector(
        paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
    )
    v5_dec = NeuralKoineDecoder(
        tokenizer=tok,
        forward_models=[_tiny_seq2seq(s) for s in v5_seeds],
        ccl_lexicon=empty_ccl,
        analyzer_inflector=empty_inf,
        reverse_model=_tiny_seq2seq(99),
        koine_lm=_tiny_lm(101),
        weights=RerankWeights(
            beam_size=4,
            len_alpha=0.95,
            use_constrained_beam=False,
            use_coverage_repair=False,
        ),
        device="cpu",
        native_gloss_hints=native_gloss_hints,
        lexical_model=lexical_model,
        inference_generation="v5",
    )
    v4_dec = NeuralKoineDecoder(
        tokenizer=tok,
        forward_models=[_tiny_seq2seq(s) for s in v4_seeds],
        ccl_lexicon=empty_ccl,
        analyzer_inflector=empty_inf,
        reverse_model=None,
        koine_lm=_tiny_lm(202),
        weights=RerankWeights(
            beam_size=4,
            len_alpha=1.0,
            use_constrained_beam=False,
            use_coverage_repair=False,
        ),
        device="cpu",
        native_gloss_hints=native_gloss_hints,
        lexical_model=lexical_model,
        inference_generation="legacy",
    )
    cfg = DiversePoolConfig(
        wide_beam_size=4,
        wide_max_total_beams=12,
        wide_geom_beam_size=3,
        wide_geom_max_total_beams=10,
        per_seed_beam_size=2,
        per_seed_max_total_beams=8,
        eps_n_samples=8,
        eps_epsilon=0.02,
        eps_temperature=0.9,
        eps_seed=42,
        gloss_masked_beam_size=2,
        sense_alt_beam_size=2,
        v4_beam_size=3,
    )
    return DiverseCandidatePooler(v5_decoder=v5_dec, v4_decoder=v4_dec, config=cfg)


def test_resolve_safe_torch_device() -> None:
    dev = resolve_safe_torch_device("auto")
    assert dev.type in {"cpu", "mps", "cuda"}
    assert resolve_safe_torch_device("cpu").type == "cpu"


def test_deterministic_epsilon_sampling_and_filtering() -> None:
    """Epsilon sampling must be reproducible for fixed seed and filter banned/loops."""
    tok = cast(BilingualTokenizer, _TinyTokenizer(vocab_size=48))
    models = [_tiny_seq2seq(101), _tiny_seq2seq(202)]
    src_ids = tok.encode("<DOM_NT> αω βω γω")
    dev = torch.device("cpu")

    run_a = epsilon_sample_ensemble(
        forward_models=models,
        tokenizer=tok,
        src_ids=src_ids,
        n_samples=16,
        epsilon=0.02,
        temperature=0.9,
        seed=42,
        max_new_tokens=10,
        min_new_tokens=2,
        len_alpha=0.95,
        device=dev,
    )
    run_b = epsilon_sample_ensemble(
        forward_models=models,
        tokenizer=tok,
        src_ids=src_ids,
        n_samples=16,
        epsilon=0.02,
        temperature=0.9,
        seed=42,
        max_new_tokens=10,
        min_new_tokens=2,
        len_alpha=0.95,
        device=dev,
    )
    run_diff_seed = epsilon_sample_ensemble(
        forward_models=models,
        tokenizer=tok,
        src_ids=src_ids,
        n_samples=16,
        epsilon=0.02,
        temperature=0.9,
        seed=99,
        max_new_tokens=10,
        min_new_tokens=2,
        len_alpha=0.95,
        device=dev,
    )

    assert run_a == run_b
    assert sum(cnt for _, _, cnt in run_a) == 16
    assert [s for s, _, _ in run_a] != [s for s, _, _ in run_diff_seed]

    # Verify banned tokens (pad/bos/unk/control/Demotic) and local loops never appear
    for seq, _sc, _cnt in run_a:
        assert seq[0] == tok.bos_id
        assert seq[-1] == tok.eos_id
        inner = seq[1:-1]
        assert len(inner) >= 2
        for tid in inner:
            assert tid >= 8
            piece = tok.id_to_piece(tid)
            assert not piece.startswith("<")
            assert not any(ch in _DEMOTIC_CHARS for ch in piece)
        # No step in seq triggered a local loop repeat
        for idx in range(1, len(seq) - 1):
            assert not has_local_loop_repeat(seq[:idx], seq[idx])


def test_data_driven_ambiguity_detection_and_counterfactual_gloss() -> None:
    """Ambiguity detection is strictly empirical and <GLOSS> substitution is exact."""
    lex = LexicalTranslationModel(
        by_lemma_pos={
            # Case 1: Gloss conflict + competing top-2 (like ⲛⲟⲉⲓⲕ)
            ("ⲛⲟⲉⲓⲕ", "N"): [
                LexicalCandidate("μοιχός", "N-", -0.79, 0.19, 0.38, "N", 2.0, 2.0),
                LexicalCandidate("ἄρτος", "N-", -0.94, 0.42, 0.04, "N", 4.0, 6.0),
            ],
            # Case 2: Competing top-2 without default gloss (like ϩⲉ)
            ("ϩⲉ", "V"): [
                LexicalCandidate("εὑρίσκω", "V-", 0.84, 0.46, 0.67, "N", 120.0, 130.0),
                LexicalCandidate("πίπτω", "V-", 0.01, 0.23, 0.56, "N", 46.0, 126.0),
            ],
            # Case 3: High-entropy diffuse polysemy (like ⲡⲱϩ)
            ("ⲡⲱϩ", "V"): [
                LexicalCandidate(
                    "διαρρήγνυμι", "V-", -0.91, 0.125, 0.56, "N", 5.0, 8.0
                ),
                LexicalCandidate("σχίζω", "V-", -1.11, 0.114, 0.46, "N", 5.0, 6.0),
                LexicalCandidate("φθάνω", "V-", -1.77, 0.065, 0.41, "N", 4.0, 0.0),
            ],
            # Case 4: Unambiguous word (must NOT trigger)
            ("ⲥϩⲓⲙⲉ", "N"): [
                LexicalCandidate("γυνή", "N-", 1.50, 0.90, 0.92, "N", 200.0, 200.0),
                LexicalCandidate("θῆλυς", "A-", -2.50, 0.03, 0.10, "N", 2.0, 1.0),
            ],
        },
        by_lemma={},
    )
    gloss_hints = {"ⲛⲟⲉⲓⲕ|N": "μοιχός"}
    morphemes = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲧ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(seq=1, group_seq=0, norm="ⲥϩⲓⲙⲉ", lemma="ⲥϩⲓⲙⲉ", pos="N"),
        CopticMorpheme(seq=2, group_seq=1, norm="ϩⲉ", lemma="ϩⲉ", pos="V"),
        CopticMorpheme(seq=3, group_seq=2, norm="ⲛⲟⲉⲓⲕ", lemma="ⲛⲟⲉⲓⲕ", pos="N"),
        CopticMorpheme(seq=4, group_seq=3, norm="ⲡⲱϩ", lemma="ⲡⲱϩ", pos="V"),
    ]
    base_txt, spans = serialize_coptic_morphemes(
        morphemes,
        ccl_lexicon=None,
        domain_tag="<DOM_NT>",
        greekify=True,
        native_gloss_hints=gloss_hints,
        legacy_engine=False,
    )

    specs = detect_ambiguous_morphemes(
        morphemes,
        lexical_model=lex,
        ccl_lexicon=None,
        native_gloss_hints=gloss_hints,
        base_serialized_text=base_txt,
        char_spans=spans,
        max_morphemes=3,
    )
    flagged_lemmas = [s.coptic_lemma for s in specs]
    assert "ⲥϩⲓⲙⲉ" not in flagged_lemmas
    # Gloss conflict (ⲛⲟⲉⲓⲕ) ranks first, diffuse polysemy (ⲡⲱϩ) second, ϩⲉ third
    assert flagged_lemmas == ["ⲛⲟⲉⲓⲕ", "ⲡⲱϩ", "ϩⲉ"]
    assert specs[0].gloss_conflict is True
    assert specs[0].top_senses[0][0] == "ἄρτος"  # sorted by prob_g_given_c!
    assert specs[1].diffuse_polysemy is True
    assert specs[2].competing_top2 is True

    # Verify max_morphemes=2 cap
    top2 = detect_ambiguous_morphemes(
        morphemes,
        lexical_model=lex,
        ccl_lexicon=None,
        native_gloss_hints=gloss_hints,
        base_serialized_text=base_txt,
        char_spans=spans,
        max_morphemes=2,
    )
    assert [s.coptic_lemma for s in top2] == ["ⲛⲟⲉⲓⲕ", "ⲡⲱϩ"]

    # Counterfactual substitution replaces existing <GLOSS>, inserts new, and drops
    replaced = build_counterfactual_gloss_source(
        base_txt, spans, target_seq=3, alt_gloss="ἄρτος"
    )
    assert "νοεικ <GLOSS> ἄρτος" in replaced
    assert "μοιχός" not in replaced

    inserted = build_counterfactual_gloss_source(
        base_txt, spans, target_seq=2, alt_gloss="πίπτω"
    )
    assert "ϩε <GLOSS> πίπτω" in inserted
    assert "νοεικ <GLOSS> μοιχός" in inserted  # other morphemes untouched

    removed = build_counterfactual_gloss_source(
        base_txt, spans, target_seq=3, alt_gloss=None
    )
    assert "<GLOSS>" not in removed


@pytest.mark.skipif(
    not (MODEL_V5_DIR / "native-gloss-hints.json").is_file(),
    reason="frozen model-v5 shards not present",
)
def test_real_v5_lexicon_flags_all_four_polysemous_lemmas() -> None:
    """Data-driven detector over frozen model-v5 tables flags all 4 polysemes."""
    lex = LexicalTranslationModel.load_shards(MODEL_V5_DIR)
    ccl = CclLexicon.load_json(MODEL_V5_DIR / "ccl-loanwords.json")
    gh = json.loads((MODEL_V5_DIR / "native-gloss-hints.json").read_text("utf-8"))

    for cop_lem, cop_pos, expected_senses in (
        ("ⲛⲟⲉⲓⲕ", "N", {"ἄρτος", "μοιχός"}),
        ("ϩⲉ", "V", {"εὑρίσκω", "πίπτω"}),
        ("ⲡⲱϩ", "V", {"διαρρήγνυμι", "σχίζω", "φθάνω"}),
        ("ϣⲓⲛⲉ", "V", {"ζητέω", "ἀσπάζομαι"}),
    ):
        ms = [
            CopticMorpheme(seq=0, group_seq=0, norm=cop_lem, lemma=cop_lem, pos=cop_pos)
        ]
        base_txt, spans = serialize_coptic_morphemes(
            ms,
            ccl_lexicon=ccl,
            domain_tag="<DOM_NT>",
            greekify=True,
            native_gloss_hints=gh,
            legacy_engine=False,
        )
        specs = detect_ambiguous_morphemes(
            ms,
            lexical_model=lex,
            ccl_lexicon=ccl,
            native_gloss_hints=gh,
            base_serialized_text=base_txt,
            char_spans=spans,
            max_morphemes=2,
        )
        assert len(specs) == 1, f"expected {cop_lem}|{cop_pos} to be flagged"
        found_senses = {s[0] for s in specs[0].top_senses}
        assert expected_senses.issubset(found_senses)


def test_inter_seed_variance_and_arith_vs_geom_scoring() -> None:
    """Verify exact inter-seed std, Jensen arith >= geom, and 0-std identity."""
    # Case A: identical seeds -> v5_seed_std == 0.0 and arith == geom
    pooler_same = _build_synthetic_pooler(v5_seeds=(77, 77, 77), v4_seeds=(44,))
    ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲡ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(seq=1, group_seq=0, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N"),
    ]
    cands = [
        ScoredCandidate(
            text="αω βω", source_generator="v5_wide_beam", stage="wide_arith"
        ),
        ScoredCandidate(text="γω δω εω", source_generator="v4_beam", stage="v4_pass1"),
    ]
    out_same = pooler_same.enrich_pool_features(cands, morphemes=ms)
    for c in out_same:
        assert abs(c.features["v5_seed_std"]) < 1e-5
        assert abs(c.features["v5_fwd_arith_n"] - c.features["v5_fwd_geom_n"]) < 1e-5
        assert c.features["v5_rev_n"] < 0.0
        assert c.features["v5_lm_n"] < 0.0
        assert c.features["v4_fwd_n"] < 0.0
        assert c.features["v4_lm_n"] < 0.0

    # Case B: distinct seeds -> match manual analytical calculation & arith >= geom
    pooler_diff = _build_synthetic_pooler(v5_seeds=(11, 22, 33), v4_seeds=(44, 55))
    out_diff = pooler_diff.enrich_pool_features(cands, morphemes=ms)
    src_txt, _ = pooler_diff._serialize_v5_chunk(ms)
    src_ids = pooler_diff.v5.tokenizer.encode(src_txt)
    src_t = torch.tensor([src_ids], dtype=torch.long)

    for c in out_diff:
        seq = c.token_ids
        assert seq is not None and len(seq) >= 2
        tgt_in = torch.tensor([seq[:-1]], dtype=torch.long)
        tgt_out = torch.tensor([seq[1:]], dtype=torch.long)
        denom = (len(seq) - 1) ** pooler_diff.v5.weights.len_alpha
        per_seed_vals: list[float] = []
        with torch.no_grad():
            for m in pooler_diff.v5.forward_models:
                logits, _ = m(src_t, tgt_in, return_cross_attn=False)
                lp = F.log_softmax(logits, dim=-1)
                tok_lp = lp.gather(2, tgt_out.unsqueeze(-1)).squeeze(-1)
                per_seed_vals.append(float(tok_lp.sum().item()) / denom)
        mean_v = sum(per_seed_vals) / len(per_seed_vals)
        std_v = math.sqrt(
            sum((x - mean_v) ** 2 for x in per_seed_vals) / len(per_seed_vals)
        )
        assert c.features["v5_seed_std"] > 0.0
        assert abs(c.features["v5_seed_std"] - std_v) < 1e-4
        assert abs(c.features["v5_fwd_geom_n"] - mean_v) < 1e-4
        # Jensen's inequality: log(mean(p_m)) >= mean(log(p_m))
        assert c.features["v5_fwd_arith_n"] >= c.features["v5_fwd_geom_n"] - 1e-5


def test_geom_vs_arith_beam_and_chunk_trace_jsonl_roundtrip(tmp_path: Path) -> None:
    """Verify pool_chunk end-to-end, all features present, and JSONL round-trip."""
    pooler = _build_synthetic_pooler()
    ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲁ", lemma="ⲁ", pos="APST"),
        CopticMorpheme(seq=1, group_seq=0, norm="ϥ", lemma="ⲛⲧⲟϥ", pos="PPERS"),
        CopticMorpheme(seq=2, group_seq=0, norm="ϩⲉ", lemma="ϩⲉ", pos="V"),
    ]
    # Also directly exercise unconstrained & constrained geom/arith beam helpers
    src_txt, _ = pooler._serialize_v5_chunk(ms)
    src_ids = pooler.v5.tokenizer.encode(src_txt)
    h_arith = kv_unconstrained_beam_search(
        forward_models=pooler.v5.forward_models,
        tokenizer=pooler.v5.tokenizer,
        src_ids=src_ids,
        beam_size=3,
        max_new_tokens=8,
        min_new_tokens=2,
        device=torch.device("cpu"),
        ensemble_mode="arith",
    )
    h_geom = kv_constrained_beam_search(
        forward_models=pooler.v5.forward_models,
        tokenizer=pooler.v5.tokenizer,
        src_ids=src_ids,
        constraints=[],
        beam_size=3,
        max_new_tokens=8,
        min_new_tokens=2,
        device=torch.device("cpu"),
        ensemble_mode="geom",
    )
    assert len(h_arith) >= 1
    assert len(h_geom) >= 1

    res = pooler.pool_chunk(ms, unit_id="test.unit.1", chunk_idx=0)
    tr = res.trace
    assert tr.unit_id == "test.unit.1"
    assert tr.chunk_idx == 0
    assert tr.coptic_seqs == [0, 1, 2]
    assert len(tr.candidates) >= 1
    # Unique normalized texts (non-redundant pool)
    texts = [c.text for c in tr.candidates]
    assert len(texts) == len(set(texts))

    required_feats = {
        "v5_fwd_arith_n",
        "v5_fwd_geom_n",
        "v5_seed_std",
        "v5_rev_n",
        "v5_lm_n",
        "v4_fwd_n",
        "v4_lm_n",
        "n_generators_agree",
    }
    for cand in tr.candidates:
        assert required_feats.issubset(cand.features.keys())
        assert cand.features["n_generators_agree"] >= 1.0

    # Round-trip ChunkTrace through JSONL
    out_path = tmp_path / "candidates_test.jsonl"
    write_chunk_traces_jsonl([tr], out_path)
    reloaded = load_chunk_traces_jsonl(out_path)
    assert len(reloaded) == 1
    assert reloaded[0].model_dump() == tr.model_dump()
