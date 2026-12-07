# SPDX-License-Identifier: Apache-2.0
"""Production unit tests for promoted S4 model-v5 inference & sharded artifacts.

Runs 100% offline with zero external downloads and zero materialized Git LFS
blobs required (safe for CI ``ubuntu-latest``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from zetodos_thomas.align.lemma_aligner import (
    LexicalCandidate,
    LexicalTranslationModel,
)
from zetodos_thomas.eval.benchmark import run_full_evaluation
from zetodos_thomas.experiments.bakeoff.promote_s4 import (
    PROMOTED_S4_FEATURES,
    PROMOTED_S4_GENERATORS,
    PROMOTION_PROVENANCE_FILENAME,
    export_s4_selector_config,
)
from zetodos_thomas.experiments.bakeoff.run_bakeoff import (
    BakeoffCandidate,
    FittedLinearSelector,
    UnifiedChunkPool,
    _hard_loan_effective_indices,
    compute_mbr_utility_from_matrix,
    score_linear_selector,
    select_support_and_shortlist,
)
from zetodos_thomas.experiments.rerank.calibrate import (
    build_passage_grouped_folds,
    build_whole_passage_folds,
)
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
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.neural.constrained_beam import ConstraintTrie
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder, RerankWeights
from zetodos_thomas.neural.diverse_pooler import ChunkPoolResult
from zetodos_thomas.neural.mbr_utility import analyze_greek_candidate, koine_mbr_utility
from zetodos_thomas.neural.s4_selector import (
    S4_MANIFEST_FILENAME,
    S4_SELECTOR_FILENAME,
    S4BundleError,
    S4CandidateSelector,
    S4RuntimeManifest,
    S4SelectorConfig,
    _is_lfs_pointer,
    resolve_public_s4_mode,
    select_s4_support_and_shortlist,
)
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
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

    def encode(
        self, text: str, *, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for w in text.split():
            ids.append(self._to_id.get(f"▁{w}", self.unk_id))
        if add_eos:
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


def _build_mini_tagger_and_tm() -> tuple[
    KoineMorphTagger,
    BilingualRetrievalIndex,
    GreekInflector,
    BidirectionalSemanticVerifier,
    RetrievalSenseScorer,
]:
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
                ("ζητεῖτε", "ζητέω", "V-", "2PAM-P--"),
                ("καί", "καί", "C-", "--------"),
                ("εὑρήσετε", "εὑρίσκω", "V-", "2FAI-P--"),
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
    tm = BilingualRetrievalIndex(
        phrases={
            "ϣⲓⲛⲉ|V ϭⲓⲛⲉ|V": [
                PhraseTarget(
                    greek_lemmas=("ζητεω", "ευρισκω"),
                    key_lemmas=("ζητεω", "ευρισκω"),
                    best_surface="ζητεῖτε εὑρήσετε",
                    nt_clean=12.0,
                    nt_syn=0.0,
                    ot=2.0,
                )
            ]
        },
        phrase_src_totals={"ϣⲓⲛⲉ|V ϭⲓⲛⲉ|V": (12.0, 0.0, 2.0)},
        morph_patterns={},
        morph_src_totals={},
        dep_triples={},
        dep_triple_totals={},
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
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "εἶπεν": [("λέγω", "V-:3AAI-S--", -0.1)],
            "Ἰησοῦς": [("Ἰησοῦς", "N-:----NSM-", -0.1)],
            "ζητεῖτε": [("ζητέω", "V-:2PAM-P--", -0.1)],
            "ἀσπάζεσθε": [("ἀσπάζομαι", "V-:2PMM-P--", -0.1)],
            "εὑρήσετε": [("εὑρίσκω", "V-:2FAI-P--", -0.1)],
            "λόγος": [("λόγος", "N-:----NSM-", -0.1)],
            "θεός": [("θεός", "N-:----NSM-", -0.1)],
        },
    )
    lex_sh = [
        LexicalCandidate("ζητέω", "V-", 0.75, 0.7, 0.8, "N", 10.0, 4.0),
        LexicalCandidate("ἀσπάζομαι", "V-", 0.45, 0.3, 0.7, "N", 5.0, 1.0),
    ]
    lex_ch = [LexicalCandidate("εὑρίσκω", "V-", 0.90, 0.9, 0.9, "N", 15.0, 5.0)]
    lex_model = LexicalTranslationModel(
        by_lemma_pos={("ϣⲓⲛⲉ", "V"): lex_sh, ("ϭⲓⲛⲉ", "V"): lex_ch},
        by_lemma={"ϣⲓⲛⲉ": lex_sh, "ϭⲓⲛⲉ": lex_ch},
    )
    ccl = CclLexicon(loanwords={}, itacism_index={}, greek_genders={})
    verifier = BidirectionalSemanticVerifier(
        tagger=tagger,
        lexical_model=lex_model,
        ccl_lexicon=ccl,
        idiom_table=IdiomAndValencyTable(),
        native_gloss_hints={},
    )
    sense_scorer = RetrievalSenseScorer(tm, morph_tagger=tagger, analyzer_inflector=inf)
    return tagger, tm, inf, verifier, sense_scorer


def test_morph_tagger_load_shards_rejects_missing_or_tampered_shard(
    tmp_path: Path,
) -> None:
    """Missing or tampered tagger shards fail loudly instead of silently degrading."""
    tagger, _, _, _, _ = _build_mini_tagger_and_tm()
    shards = tagger.save_shards(tmp_path, max_bytes=1500)
    weight_shards = [p for p in shards if "-w-" in p.name]
    assert weight_shards

    # Tamper 1 byte -> hash mismatch raises ValueError
    target = weight_shards[0]
    orig_bytes = target.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    target.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        KoineMorphTagger.load_shards(tmp_path, verify_hashes=True)

    # Delete a required shard -> raises FileNotFoundError
    target.unlink()
    with pytest.raises(FileNotFoundError, match="Missing morph tagger shard"):
        KoineMorphTagger.load_shards(tmp_path, verify_hashes=True)

    # Restore -> loads cleanly again
    target.write_bytes(orig_bytes)
    reloaded = KoineMorphTagger.load_shards(tmp_path, verify_hashes=True)
    assert reloaded._weights == tagger._weights


def test_retrieval_tm_load_shards_rejects_missing_or_tampered_shard(
    tmp_path: Path,
) -> None:
    """Missing or tampered retrieval TM shards fail loudly instead of truncating."""
    _, tm, _, _, _ = _build_mini_tagger_and_tm()
    shards = tm.save_shards(tmp_path, max_bytes=4096, compact_for_runtime=True)
    data_shards = [p for p in shards if p.name != "retrieval-tm-meta.json.gz"]
    assert data_shards

    target = data_shards[0]
    orig_bytes = target.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    target.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BilingualRetrievalIndex.load_shards(tmp_path, verify_hashes=True)

    target.unlink()
    with pytest.raises(FileNotFoundError, match="Missing retrieval TM shard"):
        BilingualRetrievalIndex.load_shards(tmp_path, verify_hashes=True)

    target.write_bytes(orig_bytes)
    reloaded = BilingualRetrievalIndex.load_shards(tmp_path, verify_hashes=True)
    assert reloaded.metadata.nt_unit_count == tm.metadata.nt_unit_count


def test_s4_production_vs_experimental_parity() -> None:
    """Production ``S4CandidateSelector`` must match ``run_bakeoff`` scoring/ranking."""
    tagger, _tm, inf, verifier, sense_scorer = _build_mini_tagger_and_tm()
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
    dec = NeuralKoineDecoder(
        tokenizer=cast(BilingualTokenizer, tok),
        forward_models=[fwd],
        ccl_lexicon=CclLexicon(loanwords={}, itacism_index={}, greek_genders={}),
        analyzer_inflector=inf,
        weights=RerankWeights(beam_size=2, use_constrained_beam=False),
        device="cpu",
    )

    morphemes = [
        CopticMorpheme(seq=0, group_seq=0, norm="ϣⲓⲛⲉ", lemma="ϣⲓⲛⲉ", pos="V"),
        CopticMorpheme(seq=1, group_seq=1, norm="ϭⲓⲛⲉ", lemma="ϭⲓⲛⲉ", pos="V"),
    ]
    raw_cands = [
        ScoredCandidate(
            text="ἀσπάζεσθε εὑρήσετε",
            source_generator="v5_beam8",
            stage="pass1_beam",
            features={
                "v5_fwd_geom_n": -0.35,
                "v5_fwd_arith_n": -0.34,
                "v5_seed_std": 0.08,
                "v5_rev_n": -0.75,
                "v5_lm_n": -3.10,
                "v4_fwd_n": -0.45,
                "v4_lm_n": -3.20,
                "n_generators_agree": 1.0,
                "hard_loan_ok": 1.0,
                "gen_v5_beam8": 1.0,
            },
        ),
        ScoredCandidate(
            text="ζητεῖτε εὑρήσετε",
            source_generator="v5_sense_branch",
            stage="sense_alt",
            features={
                "v5_fwd_geom_n": -0.42,
                "v5_fwd_arith_n": -0.40,
                "v5_seed_std": 0.04,
                "v5_rev_n": -0.68,
                "v5_lm_n": -2.85,
                "v4_fwd_n": -0.32,
                "v4_lm_n": -2.90,
                "n_generators_agree": 3.0,
                "hard_loan_ok": 1.0,
                "gen_v5_sense_branch": 1.0,
                "gen_v4_beam": 1.0,
                "gen_v5_per_seed": 1.0,
                "gen_sense_alt": 1.0,
            },
        ),
        ScoredCandidate(
            text="εἶπεν Ἰησοῦς",
            source_generator="v5_eps_sample",
            stage="eps_sample",
            features={
                "v5_fwd_geom_n": -0.90,
                "v5_fwd_arith_n": -0.88,
                "v5_seed_std": 0.15,
                "v5_rev_n": -1.20,
                "v5_lm_n": -3.60,
                "v4_fwd_n": -0.95,
                "v4_lm_n": -3.50,
                "n_generators_agree": 1.0,
                "hard_loan_ok": 0.0,
                "gen_v5_eps_sample": 1.0,
            },
        ),
    ]

    # Build experimental UnifiedChunkPool directly from the shared fixture
    bake_cands: list[BakeoffCandidate] = []
    for c in raw_cands:
        feats = dict(c.features)
        for fk, fv in verifier.verify(morphemes, c.text).to_features().items():
            feats[fk] = float(fv)
        for fk, fv in (
            sense_scorer.score_candidate(morphemes, c.text).to_feature_dict().items()
        ):
            feats[fk] = float(fv)
        gens = [
            g
            for g in PROMOTED_S4_GENERATORS
            if float(c.features.get(f"gen_{g}", 0.0)) > 0.5 or c.source_generator == g
        ]
        stages = [c.stage]
        if float(c.features.get("gen_sense_alt", 0.0)) > 0.5:
            stages.append("sense_alt")
        bake_cands.append(
            BakeoffCandidate(
                text=c.text,
                generators=sorted(set(gens)),
                stages=sorted(set(stages)),
                features=feats,
            )
        )

    exp_short, exp_supp = select_support_and_shortlist(
        bake_cands, v5_selected_text=raw_cands[0].text, shortlist_k=32, support_k=64
    )
    prod_short, prod_supp = select_s4_support_and_shortlist(
        raw_cands,
        generators=PROMOTED_S4_GENERATORS,
        v5_selected_text=raw_cands[0].text,
        shortlist_k=32,
        support_k=64,
        has_v4=True,
    )
    assert prod_short == exp_short
    assert prod_supp == exp_supp

    analyses = [
        analyze_greek_candidate(c.text, tagger=tagger, inflector=inf) for c in raw_cands
    ]
    mbr_mat = [
        [
            1.0
            if s_i == j_i
            else round(koine_mbr_utility(analyses[s_i], analyses[j_i]), 6)
            for j_i in exp_supp
        ]
        for s_i in exp_short
    ]
    pool = UnifiedChunkPool(
        unit_id="parity.1",
        chunk_idx=0,
        v5_selected_text=raw_cands[0].text,
        hard_loan_labels=["loan:test"],
        total_pool_size=len(bake_cands),
        shortlist_indices=exp_short,
        support_indices=exp_supp,
        mbr_utility_matrix=mbr_mat,
        candidates=bake_cands,
    )

    # Non-trivial weights spanning every promoted S4 feature group
    raw_w = {fn: 0.0 for fn in PROMOTED_S4_FEATURES}
    raw_w.update(
        {
            "v5_fwd_geom_n": 0.45,
            "v4_fwd_n": 0.35,
            "v5_lm_n": 0.12,
            "n_generators_agree": 0.18,
            "unified_mbr_utility": 0.60,
            "bidir_lex_f1": 0.55,
            "ctx_sense_log_odds": 0.40,
            "tm_phrase_hit_rate": 0.25,
            "tagged_agree_error_rate": -0.30,
            "hard_loan_ok": 0.15,
        }
    )
    fitted = FittedLinearSelector(
        name="S4_parity_test",
        feature_names=list(PROMOTED_S4_FEATURES),
        feature_means={fn: 0.0 for fn in PROMOTED_S4_FEATURES},
        feature_stds={fn: 1.0 for fn in PROMOTED_S4_FEATURES},
        std_weights=dict(raw_w),
        raw_weights=dict(raw_w),
        mbr_tau=0.10,
        reg_c=0.003,
        cv_objective=0.63,
        enforce_hard_loan_guard=True,
    )
    exp_mbr = compute_mbr_utility_from_matrix(pool, tau=0.10)

    # Export identically via promote_s4.export_s4_selector_config -> production selector
    prod_cfg = export_s4_selector_config(fitted, nt_dev_unit_ids=["luke.6.1"])
    selector = S4CandidateSelector(
        config=prod_cfg,
        v5_decoder=dec,
        v4_decoder=dec,  # activates v4_fwd_n + v4 MBR posterior identically
        tagger=tagger,
        verifier=verifier,
        sense_scorer=sense_scorer,
        s4_mode="strict",
    )

    class _StubPooler:
        def pool_chunk(self, *_args: Any, **_kwargs: Any) -> ChunkPoolResult:
            return ChunkPoolResult(
                trace=ChunkTrace(
                    unit_id="parity.1",
                    chunk_idx=0,
                    candidates=[c.model_copy(deep=True) for c in raw_cands],
                )
            )

    selector.pooler = cast(Any, _StubPooler())
    # Hard loan trie requiring "εὑρήσετε" so candidate 2 fails hard_loan_ok (0.0)
    # while candidates 0 & 1 satisfy it — matching raw_cands' hard_loan_ok flags.
    # Instead test with empty constraints first (all hard_loan_ok=1.0), then guarded.
    for c in bake_cands:
        c.features["hard_loan_ok"] = 1.0
    pool_unconstrained = pool.model_copy(
        update={"hard_loan_labels": [], "candidates": bake_cands}
    )
    exp_scores_u = score_linear_selector(pool_unconstrained, fitted)
    exp_order_u = sorted(
        exp_short,
        key=lambda i: (
            exp_scores_u[i],
            float(pool_unconstrained.candidates[i].features.get("v5_fwd_geom_n", -1e9)),
            pool_unconstrained.candidates[i].text,
        ),
        reverse=True,
    )

    ranked_beams, prod_recs = selector.rerank_chunk(
        morphemes,
        v5_beam8_hyps=[(raw_cands[0].text, "pass1_beam")],
        v5_selected_text=raw_cands[0].text,
        constraints=[],
    )
    assert len(ranked_beams) == len(prod_recs) == len(exp_short)
    assert [r.text for r in prod_recs] == [raw_cands[i].text for i in exp_order_u]

    by_text_idx = {raw_cands[i].text: i for i in range(len(raw_cands))}
    for rec in prod_recs:
        idx = by_text_idx[rec.text]
        assert rec.features["unified_mbr_utility"] == pytest.approx(
            exp_mbr[idx], abs=1e-5
        )
        assert rec.total_score == pytest.approx(exp_scores_u[idx], abs=1e-5)
        for fk in PROMOTED_S4_FEATURES:
            if fk == "unified_mbr_utility":
                continue
            assert rec.features[fk] == pytest.approx(
                bake_cands[idx].features[fk], abs=1e-6
            )

    # Verify hard-loan guard parity when a hard loan trie forces candidate 2
    # ("εἶπεν Ἰησοῦς") over higher-scoring candidates 0 and 1
    hl_trie = ConstraintTrie.from_surfaces(
        label="loan:ιησουσ",
        lemma="Ἰησοῦς",
        surfaces=["Ἰησοῦς"],
        tokenizer=cast(BilingualTokenizer, tok),
        source_seq=0,
        is_hard_loan=True,
    )
    assert hl_trie is not None
    hl_bake = [c.model_copy(deep=True) for c in bake_cands]
    hl_bake[0].features["hard_loan_ok"] = 0.0
    hl_bake[1].features["hard_loan_ok"] = 0.0
    hl_bake[2].features["hard_loan_ok"] = 1.0
    pool_hl = pool.model_copy(
        update={"hard_loan_labels": ["loan:ιησουσ"], "candidates": hl_bake}
    )
    exp_hl_scores = score_linear_selector(pool_hl, fitted)
    eff_hl = _hard_loan_effective_indices(
        pool_hl, exp_short, enforce_hard_loan_guard=True
    )
    exp_hl_best = max(eff_hl, key=lambda i: exp_hl_scores[i])
    assert exp_hl_best == 2

    ranked_hl, prod_hl_recs = selector.rerank_chunk(
        morphemes,
        v5_beam8_hyps=[(raw_cands[0].text, "pass1_beam")],
        v5_selected_text=raw_cands[0].text,
        constraints=[hl_trie],
    )
    assert ranked_hl[0][1] == raw_cands[exp_hl_best].text == "εἶπεν Ἰησοῦς"
    assert prod_hl_recs[0].features["hard_loan_ok"] == 1.0


def test_s4_strict_bundle_failures_and_explicit_degraded_off_modes(
    tmp_path: Path,
) -> None:
    """Strict S4 refuses incomplete/tampered/LFS bundles; degraded/off are explicit."""
    tagger, tm, inf, _verifier, _sense_scorer = _build_mini_tagger_and_tm()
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
    dec = NeuralKoineDecoder(
        tokenizer=cast(BilingualTokenizer, tok),
        forward_models=[fwd],
        ccl_lexicon=CclLexicon(loanwords={}, itacism_index={}, greek_genders={}),
        analyzer_inflector=inf,
        weights=RerankWeights(beam_size=2, use_constrained_beam=False),
        device="cpu",
    )

    v1_dir = tmp_path / "model-v1"
    v4_dir = tmp_path / "model-v4"
    v5_dir = tmp_path / "model-v5"
    for d in (v1_dir, v4_dir, v5_dir):
        d.mkdir(parents=True)

    # Minimal valid files for manifest construction
    IdiomAndValencyTable().save_json(v1_dir / "idiom-valency.json")
    for fname in (
        "training-provenance.json",
        "decoder-weights.json",
        "ccl-loanwords.json",
        "coptic-ud-0.json",
        "greek-0.json",
        "lemma-0.json",
        "koine-lm-0.json",
    ):
        (v1_dir / fname).write_text("{}", encoding="utf-8")

    for fname in (
        "training-provenance.json",
        "seq2seq-config.json",
        "koine-lm-config.json",
        "ccl-loanwords.json",
        "native-gloss-hints.json",
        "greek-0.json",
        "lemma-0.json",
    ):
        (v4_dir / fname).write_text("{}", encoding="utf-8")
    (v4_dir / "rerank-weights.json").write_text(
        json.dumps({"use_v1_draft": True}), encoding="utf-8"
    )
    (v4_dir / "tokenizer.model").write_bytes(b"fake-spm-v4")
    (v4_dir / "tokenizer.vocab").write_text("", encoding="utf-8")
    (v4_dir / "forward-0.safetensors").write_bytes(b"fake-weights-v4")
    (v4_dir / "reverse.safetensors").write_bytes(b"fake-rev-v4")
    (v4_dir / "koine-lm.safetensors").write_bytes(b"fake-lm-v4")

    for fname in (
        "training-provenance.json",
        "seq2seq-config.json",
        "koine-lm-config.json",
        "rerank-weights.json",
        "ccl-loanwords.json",
        "native-gloss-hints.json",
        "coptic-ud-0.json",
        "coptic-meta.json",
        "coptic-groups-0.json",
        "coptic-stems-0.json",
        "greek-0.json",
        "lemma-0.json",
    ):
        (v5_dir / fname).write_text("{}", encoding="utf-8")
    (v5_dir / "tokenizer.model").write_bytes(b"fake-spm-v5")
    (v5_dir / "tokenizer.vocab").write_text("", encoding="utf-8")
    (v5_dir / "forward-0.safetensors").write_bytes(b"fake-weights-v5")
    (v5_dir / "reverse.safetensors").write_bytes(b"fake-rev-v5")
    (v5_dir / "koine-lm.safetensors").write_bytes(b"fake-lm-v5")

    tagger.save_shards(v5_dir, prefix="morph-tagger", max_bytes=1500)
    tm.save_shards(
        v5_dir, prefix="retrieval-tm", max_bytes=4096, compact_for_runtime=True
    )
    s4_cfg = S4SelectorConfig(
        generators=["v5_beam8", "v4_beam"],
        feature_names=["v5_fwd_geom_n", "v4_fwd_n", "unified_mbr_utility"],
        feature_means={
            "v5_fwd_geom_n": -0.5,
            "v4_fwd_n": -0.6,
            "unified_mbr_utility": 0.5,
        },
        feature_stds={
            "v5_fwd_geom_n": 0.5,
            "v4_fwd_n": 0.5,
            "unified_mbr_utility": 0.2,
        },
        raw_weights={"v5_fwd_geom_n": 0.5, "v4_fwd_n": 0.3, "unified_mbr_utility": 0.2},
    )
    s4_cfg.save_json(v5_dir / S4_SELECTOR_FILENAME)

    # 1. Missing s4-runtime-manifest.json fails in strict mode
    with pytest.raises(S4BundleError, match=r"s4-runtime-manifest\.json"):
        S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=dec,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            s4_mode="strict",
        )

    # Build real manifest
    manifest = S4RuntimeManifest.build_for_dirs(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir
    )
    manifest.save_json(v5_dir / S4_MANIFEST_FILENAME)
    assert (
        manifest.verify_bundle(
            v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
        )
        == []
    )
    assert "coptic-meta.json" in manifest.coptic_analyzer_names()
    assert any(a.path == "../model-v4/reverse.safetensors" for a in manifest.artifacts)

    # 1b. Extra loaded weights/shards and shadow override files must fail verify
    #     AND fail NeuralKoineDecoder.from_model_dir BEFORE opening any weights.
    extra_fwd = v5_dir / "forward-9.safetensors"
    extra_fwd.write_bytes(b"unexpected-forward")
    extra_errs = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("forward-9.safetensors" in err for err in extra_errs)
    with pytest.raises(S4BundleError, match="forward-9"):
        NeuralKoineDecoder.from_model_dir(
            v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, s4_mode="strict"
        )
    extra_fwd.unlink()

    shadow_idiom = v5_dir / "idiom-valency.json"
    shadow_idiom.write_text("{}", encoding="utf-8")
    shadow_errs = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("idiom-valency.json" in err for err in shadow_errs)
    shadow_idiom.unlink()

    extra_tagger = v5_dir / "morph-tagger-w-9.json.gz"
    extra_tagger.write_bytes(b"unexpected-shard")
    extra_mt_errs = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("morph-tagger-w-9.json.gz" in err for err in extra_mt_errs)
    extra_tagger.unlink()

    # 1c. Deleting or tampering a source-analyzer shard fails verification AND
    #     blocks NeuralKoineDecoder.from_model_dir and run_full_evaluation BEFORE
    #     falling back to model-v1.
    groups_path = v5_dir / "coptic-groups-0.json"
    groups_bytes = groups_path.read_bytes()
    groups_path.unlink()
    missing_groups = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("coptic-groups-0.json" in err for err in missing_groups)
    with pytest.raises(S4BundleError, match="coptic-groups-0"):
        NeuralKoineDecoder.from_model_dir(
            v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, s4_mode="strict"
        )
    groups_path.write_bytes(groups_bytes)
    meta_path = v5_dir / "coptic-meta.json"
    meta_bytes = meta_path.read_bytes()
    meta_path.write_bytes(meta_bytes + b" ")
    tampered = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("coptic-meta.json" in err for err in tampered)
    with pytest.raises(S4BundleError, match="coptic-meta"):
        NeuralKoineDecoder.from_model_dir(
            v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, s4_mode="strict"
        )
    meta_path.write_bytes(meta_bytes)

    # 2. Tampering any manifest artifact fails verify_bundle AND strict loader
    orig_idiom = (v1_dir / "idiom-valency.json").read_bytes()
    (v1_dir / "idiom-valency.json").write_bytes(orig_idiom + b" ")
    errs = manifest.verify_bundle(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir, verify_hashes=True
    )
    assert any("idiom-valency.json" in e for e in errs)
    with pytest.raises(S4BundleError, match="Incomplete or invalid S4 runtime bundle"):
        S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=dec,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            s4_mode="strict",
        )
    (v1_dir / "idiom-valency.json").write_bytes(orig_idiom)

    # 3. Git LFS pointer in model-v4 fails strict verify, passes CI verify_bundle
    v4_fwd_p = v4_dir / "forward-0.safetensors"
    v4_fwd_bytes = v4_fwd_p.read_bytes()
    v4_fwd_sha = hashlib.sha256(v4_fwd_bytes).hexdigest()
    v4_fwd_p.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{v4_fwd_sha}\n"
        f"size {len(v4_fwd_bytes)}\n",
        encoding="utf-8",
    )
    # CI mode (allow_lfs_pointers=True) validates pointer oid + size cleanly
    assert (
        manifest.verify_bundle(
            v5_dir,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            verify_hashes=True,
            allow_lfs_pointers=True,
        )
        == []
    )
    # Runtime mode (allow_lfs_pointers=False) strictly rejects the LFS pointer
    with pytest.raises(S4BundleError, match="unmaterialized Git LFS pointer"):
        S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=dec,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            s4_mode="strict",
        )

    # 4. Explicit degraded mode succeeds with RuntimeWarning and reports missing v4
    with pytest.warns(RuntimeWarning, match="EXPLICIT DEGRADED mode"):
        degraded_sel = S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=dec,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            s4_mode="degraded",
        )
    assert degraded_sel.status.degraded is True
    assert degraded_sel.status.verified_complete is False
    assert "v4_beam" not in degraded_sel.status.active_generators
    assert any(
        "v4_beam" in note or "LFS" in note
        for note in degraded_sel.status.missing_or_disabled_components
    )

    # 5. Strict rerank_chunk refuses silent mean substitution for missing feature
    strict_sel = S4CandidateSelector(
        config=s4_cfg,
        v5_decoder=dec,
        v4_decoder=None,
        tagger=None,
        verifier=None,
        sense_scorer=None,
        s4_mode="strict",
    )
    with pytest.raises(S4BundleError, match="cannot substitute training means"):
        strict_sel.rerank_chunk(
            [CopticMorpheme(seq=0, group_seq=0, norm="ⲡⲉϫⲉ", lemma="ⲡⲉϫⲉ", pos="VBD")],
            v5_beam8_hyps=[("εἶπεν Ἰησοῦς", "pass1_beam")],
            v5_selected_text="εἶπεν Ἰησοῦς",
            constraints=[],
        )

    # 6. s4_mode="off" is rejected by S4CandidateSelector.from_model_dir
    with pytest.raises(ValueError, match="off"):
        S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=dec,
            v1_model_dir=v1_dir,
            v4_model_dir=v4_dir,
            s4_mode="off",
        )


def test_public_v5_stays_strict_when_both_s4_metadata_files_are_gone(
    tmp_path: Path,
) -> None:
    """Deleting the manifest and the selector must not silently turn S4 off."""
    assert resolve_public_s4_mode(is_v5=True, requested=None) == "strict"
    assert resolve_public_s4_mode(is_v5=True, requested="off") == "off"
    assert resolve_public_s4_mode(is_v5=False, requested=None) is None

    # Even with a valid sibling model-v1 CopticAnalyzer present, public v5
    # entrypoints (NeuralKoineDecoder strict & run_full_evaluation default)
    # must fail closed with S4BundleError BEFORE loading weights or analyzer.
    mappings_dir = tmp_path / "data" / "mappings"
    v1_dir = mappings_dir / "model-v1"
    v5_dir = mappings_dir / "model-v5"
    v1_dir.mkdir(parents=True)
    v5_dir.mkdir(parents=True)
    (v1_dir / "coptic-meta.json").write_text("{}", encoding="utf-8")
    (v5_dir / "seq2seq-config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(S4BundleError, match=r"s4-runtime-manifest\.json"):
        NeuralKoineDecoder.from_model_dir(v5_dir, v1_model_dir=v1_dir, s4_mode="strict")

    with pytest.raises(S4BundleError, match=r"s4-runtime-manifest\.json"):
        run_full_evaluation(repo_root=tmp_path, model_dir=v5_dir)

    with pytest.raises(S4BundleError, match=r"s4-runtime-manifest\.json"):
        S4CandidateSelector.from_model_dir(
            v5_dir,
            v5_decoder=cast(Any, None),
            s4_mode="strict",
        )


def test_strict_coptic_analyzer_rejects_missing_and_extra_shards(
    tmp_path: Path,
) -> None:
    (tmp_path / "coptic-meta.json").write_text("{}", encoding="utf-8")
    (tmp_path / "coptic-stems-0.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="coptic-groups"):
        CopticAnalyzer.load_shards(tmp_path, strict=True)
    (tmp_path / "coptic-groups-0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "coptic-groups-9.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="extra"):
        CopticAnalyzer.load_shards(
            tmp_path,
            strict=True,
            expected_names={
                "coptic-meta.json",
                "coptic-groups-0.json",
                "coptic-stems-0.json",
            },
        )


def test_strict_eval_refuses_missing_or_tampered_analyzer_without_v1_fallback(
    tmp_path: Path,
) -> None:
    """``run_full_evaluation`` verifies manifest BEFORE loading ``CopticAnalyzer``."""
    mappings = tmp_path / "data" / "mappings"
    v1_dir = mappings / "model-v1"
    v4_dir = mappings / "model-v4"
    v5_dir = mappings / "model-v5"
    for d in (v1_dir, v4_dir, v5_dir):
        d.mkdir(parents=True)

    # Plant a sibling model-v1 Coptic analyzer that a buggy fallback might load
    (v1_dir / "coptic-meta.json").write_text("{}", encoding="utf-8")
    (v1_dir / "coptic-groups-0.json").write_text("{}", encoding="utf-8")
    (v1_dir / "coptic-stems-0.json").write_text("{}", encoding="utf-8")
    IdiomAndValencyTable().save_json(v1_dir / "idiom-valency.json")
    for fname in (
        "training-provenance.json",
        "decoder-weights.json",
        "ccl-loanwords.json",
        "coptic-ud-0.json",
        "greek-0.json",
        "lemma-0.json",
        "koine-lm-0.json",
    ):
        (v1_dir / fname).write_text("{}", encoding="utf-8")
    for fname in (
        "training-provenance.json",
        "seq2seq-config.json",
        "koine-lm-config.json",
        "ccl-loanwords.json",
        "native-gloss-hints.json",
        "greek-0.json",
        "lemma-0.json",
    ):
        (v4_dir / fname).write_text("{}", encoding="utf-8")
    (v4_dir / "rerank-weights.json").write_text(
        json.dumps({"use_v1_draft": True}), encoding="utf-8"
    )
    (v4_dir / "tokenizer.model").write_bytes(b"fake-spm-v4")
    (v4_dir / "tokenizer.vocab").write_text("", encoding="utf-8")
    (v4_dir / "forward-0.safetensors").write_bytes(b"fake-weights-v4")
    (v4_dir / "reverse.safetensors").write_bytes(b"fake-rev-v4")
    (v4_dir / "koine-lm.safetensors").write_bytes(b"fake-lm-v4")
    for fname in (
        "training-provenance.json",
        "seq2seq-config.json",
        "koine-lm-config.json",
        "rerank-weights.json",
        "ccl-loanwords.json",
        "native-gloss-hints.json",
        "coptic-ud-0.json",
        "coptic-meta.json",
        "coptic-groups-0.json",
        "coptic-stems-0.json",
        "greek-0.json",
        "lemma-0.json",
    ):
        (v5_dir / fname).write_text("{}", encoding="utf-8")
    (v5_dir / "tokenizer.model").write_bytes(b"fake-spm-v5")
    (v5_dir / "tokenizer.vocab").write_text("", encoding="utf-8")
    (v5_dir / "forward-0.safetensors").write_bytes(b"fake-weights-v5")
    (v5_dir / "reverse.safetensors").write_bytes(b"fake-rev-v5")
    (v5_dir / "koine-lm.safetensors").write_bytes(b"fake-lm-v5")

    tagger, tm, _, _, _ = _build_mini_tagger_and_tm()
    tagger.save_shards(v5_dir, prefix="morph-tagger", max_bytes=1500)
    tm.save_shards(
        v5_dir, prefix="retrieval-tm", max_bytes=4096, compact_for_runtime=True
    )
    S4SelectorConfig(
        generators=["v5_beam8"],
        feature_names=["v5_fwd_geom_n"],
        feature_means={"v5_fwd_geom_n": -0.5},
        feature_stds={"v5_fwd_geom_n": 0.5},
        raw_weights={"v5_fwd_geom_n": 1.0},
    ).save_json(v5_dir / S4_SELECTOR_FILENAME)
    manifest = S4RuntimeManifest.build_for_dirs(
        v5_dir, v1_model_dir=v1_dir, v4_model_dir=v4_dir
    )
    manifest.save_json(v5_dir / S4_MANIFEST_FILENAME)

    # Deleting v5 coptic-meta.json must NOT fall back to v1 coptic-meta.json
    meta_bytes = (v5_dir / "coptic-meta.json").read_bytes()
    (v5_dir / "coptic-meta.json").unlink()
    with pytest.raises(S4BundleError, match="coptic-meta"):
        run_full_evaluation(repo_root=tmp_path, model_dir=v5_dir)
    (v5_dir / "coptic-meta.json").write_bytes(meta_bytes)

    # Extra unverified coptic-groups-9.json must also be rejected before loading
    extra_grp = v5_dir / "coptic-groups-9.json"
    extra_grp.write_text("{}", encoding="utf-8")
    with pytest.raises(S4BundleError, match="coptic-groups-9"):
        run_full_evaluation(repo_root=tmp_path, model_dir=v5_dir)
    extra_grp.unlink()


def test_committed_s4_manifest_and_provenance_integrity() -> None:
    """CI-safe verification of committed S4 bundle manifest & promotion provenance."""
    manifest_p = MODEL_V5_DIR / S4_MANIFEST_FILENAME
    prov_p = MODEL_V5_DIR / PROMOTION_PROVENANCE_FILENAME
    if not manifest_p.is_file() or not prov_p.is_file():
        pytest.skip("S4 bundle manifest / provenance not yet generated")

    manifest = S4RuntimeManifest.load_json(manifest_p)
    assert manifest.schema_version == "s4-runtime-manifest-v1"
    assert manifest.bundle_id == "model-v5-s4-v1"
    assert len(manifest.artifacts) == 118
    assert "coptic-meta.json" in manifest.coptic_analyzer_names()
    assert any(a.path == "../model-v4/reverse.safetensors" for a in manifest.artifacts)
    components = {a.component for a in manifest.artifacts}
    assert components == {
        "v5_base",
        "selector",
        "morph_tagger",
        "retrieval_tm",
        "v1_aux",
        "v4_aux",
    }
    v1_paths = {a.path for a in manifest.artifacts if a.component == "v1_aux"}
    assert any(p.endswith("idiom-valency.json") for p in v1_paths)
    assert any(p.endswith("decoder-weights.json") for p in v1_paths)

    # Must pass both locally (materialized LFS) and on CI (Git LFS pointer oid+size)
    errors = manifest.verify_bundle(
        MODEL_V5_DIR, verify_hashes=True, allow_lfs_pointers=True
    )
    assert errors == [], f"Committed S4 manifest errors: {errors}"

    # Verify provenance JSON matches committed hashes and carries honest disclosures
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    assert prov["schema_version"] == "s4-promotion-provenance-v1"
    assert prov["unified_single_engine"] is True
    assert prov["supersedes_pr"] == 51

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    shipped = prov["shipped_artifact_hashes_sha256"]
    assert shipped["s4_selector_json"] == _sha(MODEL_V5_DIR / S4_SELECTOR_FILENAME)
    assert shipped["s4_runtime_manifest_json"] == _sha(manifest_p)
    for fname, expected_sha in shipped["morph_tagger_shards"].items():
        assert _sha(MODEL_V5_DIR / fname) == expected_sha
    for fname, expected_sha in shipped["retrieval_tm_shards"].items():
        assert _sha(MODEL_V5_DIR / fname) == expected_sha

    cal = prov["calibration"]
    assert cal["nt_dev_unit_count"] == 51
    assert len(cal["cv_5fold_contiguous_block"]["folds"]) == 5
    assert len(cal["sensitivity_2fold_whole_passage"]["folds"]) == 2
    assert set(cal["nt_dev_passages"].keys()) == {"luke.6", "john.3"}

    live = prov["live_production_results"]
    assert live["thomas_115"]["output_sha256"] == _sha(
        REPO_ROOT / "data/generated/thomas-generated-v5.json"
    )
    eval_report_p = REPO_ROOT / "data/generated/eval-report-v5.json"
    assert live["eval_report_sha256"] == _sha(eval_report_p)
    eval_report_data = json.loads(eval_report_p.read_text(encoding="utf-8"))
    assert eval_report_data["s4_runtime_status"]["manifest_sha256"] == _sha(manifest_p)
    assert "residual_failures" in live["challenge_suite_46_diagnostic"]
    t1 = live["tier1_ot_lxx_46_diagnostic"]
    assert t1["unit_count"] == 46
    assert len(t1["unit_ids"]) == 46
    assert t1["swete_monolingual_greek_overlap_count"] == 44
    assert len(t1["predictions_sha256"]) == 64


def test_nt_dev_5block_and_2passage_folds_cover_both_passages() -> None:
    """Verify NT Dev's 5 contiguous-block folds and 2 whole-passage folds."""
    split = load_nt_split(resolve_nt_split_path(REPO_ROOT))
    dev_ids = [
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    ]
    assert len(dev_ids) == 51

    folds_5 = build_passage_grouped_folds(dev_ids, n_folds=5)
    assert len(folds_5) == 5
    seen_5 = [uid for f in folds_5 for uid in f.val_unit_ids]
    assert len(seen_5) == 51
    assert set(seen_5) == set(dev_ids)
    for f in folds_5:
        assert not (set(f.train_unit_ids) & set(f.val_unit_ids))
        assert set(f.train_unit_ids) | set(f.val_unit_ids) == set(dev_ids)

    folds_2 = build_whole_passage_folds(dev_ids)
    assert len(folds_2) == 2
    by_ch = {f.book_chapter: f for f in folds_2}
    assert set(by_ch.keys()) == {"luke.6", "john.3"}
    assert len(by_ch["luke.6"].val_unit_ids) == 30
    assert len(by_ch["luke.6"].train_unit_ids) == 21
    assert len(by_ch["john.3"].val_unit_ids) == 21
    assert len(by_ch["john.3"].train_unit_ids) == 30
    for f in folds_2:
        assert all(u.startswith(f"{f.book_chapter}.") for u in f.val_unit_ids)
        assert all(not u.startswith(f"{f.book_chapter}.") for u in f.train_unit_ids)
