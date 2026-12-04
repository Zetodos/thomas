# SPDX-License-Identifier: Apache-2.0
"""Production unit tests for promoted S4 model-v5 inference & sharded artifacts.

Runs 100% offline with zero external downloads and zero materialized Git LFS
blobs required (safe for CI ``ubuntu-latest``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
import torch

from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.lexicon.bilingual_tm import (
    BilingualRetrievalIndex,
    DepTripleTarget,
    PhraseTarget,
    RetrievalIndexMetadata,
    RetrievalSenseScorer,
    SenseEntry,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, RerankWeights
from zetodos_thomas.neural.mbr_utility import analyze_greek_candidate, koine_mbr_utility
from zetodos_thomas.neural.s4_selector import (
    S4CandidateSelector,
    S4SelectorConfig,
    _is_lfs_pointer,
    select_s4_support_and_shortlist,
)
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"


def _mini_greek_unit(uid: str, words: list[tuple[str, str, str, str]]) -> GreekUnit:
    toks = [
        GreekToken(
            id=f"{uid}.{i}",
            unit_id=uid,
            seq=i,
            surface=surf,
            normalized=surf,
            lemma=lem,
            morph=GreekMorphFeatures.from_morphgnt(pos, parse),
        )
        for i, (surf, lem, pos, parse) in enumerate(words)
    ]
    txt = " ".join(w[0] for w in words)
    return GreekUnit(
        unit_id=uid,
        source_id="morphgnt-sblgnt",
        book="john",
        chapter=1,
        verse=1,
        original_text=txt,
        normalized_text=txt,
        tokens=toks,
    )


def test_committed_s4_sidecar_artifacts_schema_provenance_and_size_limit() -> None:
    """Every committed non-LFS file under model-v5 must stay strictly < 1024 KiB."""
    cfg_path = MODEL_V5_DIR / "s4-selector.json"
    if not cfg_path.is_file():
        pytest.skip("s4-selector.json not packaged yet")

    # Enforce < 1024 KiB pre-commit limit on all non-LFS files in model-v5
    for p in sorted(MODEL_V5_DIR.iterdir()):
        if not p.is_file():
            continue
        if p.suffix in {".safetensors", ".model"}:
            continue
        assert p.stat().st_size < 1024 * 1024, (
            f"{p.name} is {p.stat().st_size} bytes (>= 1024 KiB)"
        )

    cfg = S4SelectorConfig.load_json(cfg_path)
    assert cfg.schema_version == "s4-selector-v1"
    assert cfg.enforce_hard_loan_guard is True
    assert cfg.mbr_tau > 0.0
    assert cfg.reg_c > 0.0
    assert len(cfg.feature_names) == 26
    assert set(cfg.raw_weights.keys()) == set(cfg.feature_names)
    assert set(cfg.feature_means.keys()) == set(cfg.feature_names)
    assert set(cfg.feature_stds.keys()) == set(cfg.feature_names)
    # Must NOT include pruned round-trip features
    assert all(not fn.startswith("rt_") for fn in cfg.feature_names)

    # Strict NT-Dev-only provenance check
    split = load_nt_split(resolve_nt_split_path(REPO_ROOT))
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    assert cfg.nt_dev_unit_count == 51
    assert set(cfg.nt_dev_unit_ids) == dev_ids
    assert not (set(cfg.nt_dev_unit_ids) & holdout_ids)
    assert all(not u.startswith("thomas.") for u in cfg.nt_dev_unit_ids)

    # Sharded morph-tagger and retrieval-tm must exist and load cleanly
    assert (MODEL_V5_DIR / "morph-tagger-meta.json.gz").is_file()
    assert list(MODEL_V5_DIR.glob("morph-tagger-w-*.json.gz"))
    assert (MODEL_V5_DIR / "retrieval-tm-meta.json.gz").is_file()
    assert list(MODEL_V5_DIR.glob("retrieval-tm-phrases-*.json.gz"))


def test_morph_tagger_sharded_roundtrip_parity(tmp_path: Path) -> None:
    """``KoineMorphTagger.save_shards`` / ``load_shards`` preserves weights & tags."""
    units = [
        _mini_greek_unit(
            "john.1.1",
            [
                ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
                ("ὁ", "ὁ", "RA", "----NSM-"),
                ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
            ],
        ),
        _mini_greek_unit(
            "john.1.2",
            [
                ("ὁ", "ὁ", "RA", "----NSM-"),
                ("λόγος", "λόγος", "N-", "----NSM-"),
                ("ἦν", "εἰμί", "V-", "3IAI-S--"),
            ],
        ),
        _mini_greek_unit(
            "john.1.3",
            [
                ("τόν", "ὁ", "RA", "----ASM-"),
                ("λόγον", "λόγος", "N-", "----ASM-"),
                ("ἔχει", "ἔχω", "V-", "3PAI-S--"),
            ],
        ),
    ]
    tagger = KoineMorphTagger.train(units, epochs=2, jackknife_folds=2, seed=7)
    shards = tagger.save_shards(tmp_path, max_bytes=2000)
    assert len(shards) >= 2
    reloaded = KoineMorphTagger.load_shards(tmp_path)
    assert reloaded._weights == tagger._weights
    assert reloaded.metadata == tagger.metadata
    sent = ["εἶπεν", "ὁ", "Ἰησοῦς"]
    assert reloaded.tag_sentence(sent) == tagger.tag_sentence(sent)


def test_retrieval_tm_sharded_roundtrip_parity(tmp_path: Path) -> None:
    """``BilingualRetrievalIndex.save_shards`` / ``load_shards`` preserves S4 scores."""
    idx = BilingualRetrievalIndex(
        phrases={
            "ⲡⲉϫⲉ|V ⲓⲏⲥⲟⲩⲥ|N": [
                PhraseTarget(
                    greek_lemmas=("λεγω", "ιησους"),
                    key_lemmas=("λεγω", "ιησους"),
                    best_surface="εἶπεν Ἰησοῦς",
                    nt_clean=12.0,
                    nt_syn=1.0,
                    ot=0.0,
                )
            ]
        },
        phrase_src_totals={"ⲡⲉϫⲉ|V ⲓⲏⲥⲟⲩⲥ|N": (12.0, 1.0, 0.0)},
        morph_patterns={},
        morph_src_totals={},
        dep_triples={
            "ⲡⲉϫⲉ|V|nsubj|ⲓⲏⲥⲟⲩⲥ|N": [
                DepTripleTarget(
                    head_greek_bare="λεγω",
                    child_greek_bare="ιησους",
                    head_greek_canon="λέγω",
                    child_greek_canon="Ἰησοῦς",
                    nt_clean=10.0,
                    nt_syn=0.0,
                    ot=0.0,
                )
            ]
        },
        dep_triple_totals={"ⲡⲉϫⲉ|V|nsubj|ⲓⲏⲥⲟⲩⲥ|N": (10.0, 0.0, 0.0)},
        dep_pos_triples={},
        dep_pos_totals={},
        unigram_lex={
            "ϣⲓⲛⲉ|V": [
                SenseEntry("ζητεω", "ζητέω", "V-", 8.0, 0.0, 4.0, 0.5),
                SenseEntry("ασπαζομαι", "ἀσπάζομαι", "V-", 5.0, 0.0, 1.0, 0.2),
            ]
        },
        polysemous_senses={
            "ϣⲓⲛⲉ": [
                SenseEntry("ζητεω", "ζητέω", "V-", 8.0, 0.0, 4.0, 0.5),
                SenseEntry("ασπαζομαι", "ἀσπάζομαι", "V-", 5.0, 0.0, 1.0, 0.2),
            ]
        },
        sense_ctx_counts={
            "ϣⲓⲛⲉ": {
                "ζητεω": {"pos:V": (8.0, 0.0, 4.0), "bow:ϭⲓⲛⲉ": (5.0, 0.0, 1.0)},
                "ασπαζομαι": {"pos:V": (5.0, 0.0, 1.0), "bow:ⲥⲟⲛ": (5.0, 0.0, 1.0)},
            }
        },
        greek_lemma_df={"ζητεω": (20, 0), "ασπαζομαι": (15, 0), "ευρισκω": (25, 0)},
        greek_cooc={"ζητεω": {"ευρισκω": (10, 0)}, "ασπαζομαι": {"ευρισκω": (0, 0)}},
        metadata=RetrievalIndexMetadata(
            nt_unit_count=10,
            ot_unit_count=10,
            greek_cooc_total_sents_clean=100,
        ),
    )
    shards = idx.save_shards(tmp_path, max_bytes=4096, compact_for_runtime=True)
    assert any(p.name == "retrieval-tm-meta.json.gz" for p in shards)
    reloaded = BilingualRetrievalIndex.load_shards(tmp_path)

    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "εἶπεν": [("λέγω", "V-:3AAI-S--", -0.1)],
            "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", -0.1)],
            "ζητεῖτε": [("ζητέω", "V-:2PAM-P--", -0.1)],
            "εὑρήσετε": [("εὑρίσκω", "V-:2FAI-P--", -0.1)],
        },
    )
    s_orig = RetrievalSenseScorer(idx, analyzer_inflector=inf)
    s_rel = RetrievalSenseScorer(reloaded, analyzer_inflector=inf)
    ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ϣⲓⲛⲉ", lemma="ϣⲓⲛⲉ", pos="V"),
        CopticMorpheme(seq=1, group_seq=1, norm="ϭⲓⲛⲉ", lemma="ϭⲓⲛⲉ", pos="V"),
    ]
    r1 = s_orig.score_candidate(ms, "ζητεῖτε εὑρήσετε")
    r2 = s_rel.score_candidate(ms, "ζητεῖτε εὑρήσετε")
    assert r1.to_feature_dict() == r2.to_feature_dict()
    assert r2.ctx_sense_log_odds > 0.0


def test_is_lfs_pointer_helper(tmp_path: Path) -> None:
    ptr = tmp_path / "weights.safetensors"
    ptr.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "0" * 64 + "\n"
        "size 123456\n",
        encoding="utf-8",
    )
    assert _is_lfs_pointer(ptr) is True
    real = tmp_path / "real.bin"
    real.write_bytes(b"\x00\x01\x02\x03" * 400)
    assert _is_lfs_pointer(real) is False


def test_s4_shortlist_and_mbr_utility_determinism() -> None:
    """Shortlist selection preserves baseline, top-1 per generator, and sense_alt."""
    cands = [
        ScoredCandidate(
            text="εἶπεν Ἰησοῦς",
            source_generator="v5_beam8",
            features={
                "v5_fwd_geom_n": -0.4,
                "v4_fwd_n": -0.5,
                "v5_lm_n": -3.2,
                "v5_rev_n": -0.8,
                "hard_loan_ok": 1.0,
                "gen_v5_beam8": 1.0,
            },
        ),
        ScoredCandidate(
            text="λέγει Ἰησοῦς",
            source_generator="v4_beam",
            features={
                "v5_fwd_geom_n": -0.5,
                "v4_fwd_n": -0.3,
                "v5_lm_n": -3.1,
                "v5_rev_n": -0.7,
                "hard_loan_ok": 1.0,
                "gen_v4_beam": 1.0,
            },
        ),
        ScoredCandidate(
            text="ζητεῖτε Ἰησοῦν",
            source_generator="v5_sense_branch",
            features={
                "v5_fwd_geom_n": -1.5,
                "v4_fwd_n": -1.6,
                "v5_lm_n": -4.0,
                "v5_rev_n": -1.4,
                "hard_loan_ok": 1.0,
                "gen_v5_sense_branch": 1.0,
                "gen_sense_alt": 1.0,
            },
        ),
    ]
    short, supp = select_s4_support_and_shortlist(
        cands,
        generators=("v5_beam8", "v4_beam", "v5_sense_branch"),
        v5_selected_text="εἶπεν Ἰησοῦς",
        shortlist_k=3,
        support_k=3,
        has_v4=True,
    )
    assert set(short) == {0, 1, 2}
    assert set(supp) == {0, 1, 2}
    a0 = analyze_greek_candidate("εἶπεν Ἰησοῦς")
    a1 = analyze_greek_candidate("λέγει Ἰησοῦς")
    assert 0.0 < koine_mbr_utility(a0, a1) < 1.0
    assert koine_mbr_utility(a0, a0) == pytest.approx(1.0)


class _TinyMockTokenizer:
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
            "▁λόγος",
            "▁θεός",
            "▁εἶπεν",
            "▁Ἰησοῦς",
            "▁<DOM_NT>",
            "▁ⲡⲉϫⲉ",
            "▁ⲓⲥ",
        ]
        self._to_id = {p: i for i, p in enumerate(self._pieces)}

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    def id_to_piece(self, tid: int) -> str:
        return self._pieces[tid]

    def word_start_flags(self) -> list[bool]:
        return [p.startswith("▁") for p in self._pieces]

    def encode(self, text: str) -> list[int]:
        ids = [self.bos_id]
        for w in text.split():
            ids.append(self._to_id.get(f"▁{w}", self.unk_id))
        ids.append(self.eos_id)
        return ids

    def encode_with_coptic_seq_map(
        self, text: str, char_spans: list[tuple[int, int, int]]
    ) -> tuple[list[int], list[int | None]]:
        ids = self.encode(text)
        seqs: list[int | None] = [None] * len(ids)
        if char_spans and len(ids) >= 3:
            seqs[1] = char_spans[0][0]
        return ids, seqs

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i in {self.pad_id, self.bos_id, self.eos_id} or i >= len(self._pieces):
                continue
            p = self._pieces[i]
            out.append(p[1:] if p.startswith("▁") else p)
        return " ".join(out)

    def piece_word_groups(self, ids: list[int]) -> list[tuple[str, list[int]]]:
        groups: list[tuple[str, list[int]]] = []
        for pos, tid in enumerate(ids):
            if tid in {self.pad_id, self.bos_id, self.eos_id} or tid >= len(
                self._pieces
            ):
                continue
            p = self._pieces[tid]
            w = p[1:] if p.startswith("▁") else p
            if w and not w.startswith("<"):
                groups.append((w, [pos]))
        return groups


def test_neural_decoder_with_s4_selector_end_to_end_tiny_model() -> None:
    """Verify ``NeuralKoineDecoder`` invokes ``S4CandidateSelector`` cleanly on CPU."""
    tok = _TinyMockTokenizer()
    torch.manual_seed(0)
    cfg = Seq2SeqConfig(
        vocab_size=tok.vocab_size,
        d_model=16,
        n_heads=2,
        d_ff=32,
        num_enc_layers=1,
        num_dec_layers=1,
        dropout=0.0,
        attn_dropout=0.0,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
    )
    fwd = KoineSeq2SeqTransformer(cfg).eval()
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "εἶπεν": [("λέγω", "V-:3AAI-S--", -0.1)],
            "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", -0.1)],
            "λόγος": [("λόγος", "N-:----NSM-", -0.1)],
            "θεός": [("θεός", "N-:----NSM-", -0.1)],
        },
    )
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})
    dec = NeuralKoineDecoder(
        tokenizer=cast(BilingualTokenizer, tok),
        forward_models=[fwd],
        ccl_lexicon=ccl,
        analyzer_inflector=inf,
        weights=RerankWeights(beam_size=2, use_constrained_beam=False),
        device="cpu",
        inference_generation="v5",
    )
    s4_cfg = S4SelectorConfig(
        generators=["v5_beam8", "v5_eps_sample"],
        shortlist_k=8,
        support_k=16,
        mbr_tau=0.10,
        feature_names=["v5_fwd_geom_n", "unified_mbr_utility", "hard_loan_ok"],
        feature_means={
            "v5_fwd_geom_n": -1.0,
            "unified_mbr_utility": 0.5,
            "hard_loan_ok": 1.0,
        },
        feature_stds={
            "v5_fwd_geom_n": 0.5,
            "unified_mbr_utility": 0.1,
            "hard_loan_ok": 0.1,
        },
        raw_weights={
            "v5_fwd_geom_n": 0.2,
            "unified_mbr_utility": 0.8,
            "hard_loan_ok": 0.1,
        },
    )
    dec.s4_selector = S4CandidateSelector(
        config=s4_cfg,
        v5_decoder=dec,
        v4_decoder=None,
        tagger=None,
        verifier=None,
        sense_scorer=None,
    )
    unit = CopticUnit(
        unit_id="test.s4.1",
        source_id="unit-test",
        book="john",
        chapter=1,
        verse=1,
        original_text="ⲡⲉϫⲉ ⲓⲥ",
        normalized_text="ⲡⲉϫⲉ ⲓⲥ",
        morphemes=[
            CopticMorpheme(seq=0, group_seq=0, norm="ⲡⲉϫⲉ", lemma="ⲡⲉϫⲉ", pos="VBD"),
            CopticMorpheme(seq=1, group_seq=1, norm="ⲓⲥ", lemma="ⲓⲏⲥⲟⲩⲥ", pos="NPROP"),
        ],
    )
    traces: list = []
    gen = dec.decode_unit(unit, trace_out=traces)
    assert gen.greek_text.strip()
    assert len(gen.tokens) > 0
    assert traces
    assert traces[0].selected_stage == "s4_selector"


def test_real_s4_sharded_loaders_smoke() -> None:
    """Verify committed model-v5 sharded tagger & TM load cleanly on CI."""
    if not (MODEL_V5_DIR / "morph-tagger-meta.json.gz").is_file():
        pytest.skip("Committed sharded morph-tagger not present")
    tagger = KoineMorphTagger.load_shards(MODEL_V5_DIR)
    tagged = tagger.tag_sentence(["εἶπεν", "ὁ", "Ἰησοῦς"])
    assert tagged[2][0] == "Ἰησοῦς"
    assert tagged[2][1].case == "N"

    if not (MODEL_V5_DIR / "retrieval-tm-meta.json.gz").is_file():
        pytest.skip("Committed sharded retrieval-tm not present")
    tm = BilingualRetrievalIndex.load_shards(MODEL_V5_DIR)
    assert tm.metadata.nt_unit_count > 7000
    assert tm.metadata.verified_zero_overlap_blind is True
    assert json.loads((MODEL_V5_DIR / "s4-selector.json").read_text(encoding="utf-8"))
