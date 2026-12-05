# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 1D Adaptive Domain-Weighted kNN-MT prototype."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from zetodos_thomas.experiments.knn_mt.datastore import (
    DOMAIN_NT,
    DOMAIN_OT,
    DatastoreMetadata,
    DatastoreSourceExample,
    KnnDatastore,
    extract_datastore_from_examples,
    load_blind_corpus_exclusions,
    resolve_safe_torch_device,
    validate_datastore_example,
)
from zetodos_thomas.experiments.knn_mt.decoder import (
    KnnDecodeConfig,
    KnnStepStats,
    compute_adaptive_lambda,
    interpolate_knn_log_probs,
    knn_constrained_ensemble_beam_search,
    knn_ensemble_beam_search,
    load_chunk_traces_jsonl,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.ingest.holdouts import HoldoutValidationError
from zetodos_thomas.neural.constrained_beam import ConstraintTrie
from zetodos_thomas.neural.tokenizer import BilingualTokenizer
from zetodos_thomas.neural.transformer import KoineSeq2SeqTransformer, Seq2SeqConfig
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme


class _TinyTokenizer:
    """Minimal deterministic tokenizer matching BilingualTokenizer's decode API."""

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
            5: "<DOM_OT>",
        }
        for tid in range(6, vocab_size):
            # Even IDs start a new word (SentencePiece \u2581), odd IDs continue
            prefix = "\u2581" if tid % 2 == 0 else ""
            self._pieces[tid] = f"{prefix}α{tid}"

    def id_to_piece(self, tid: int) -> str:
        return self._pieces[int(tid)]

    def word_start_flags(self) -> list[bool]:
        return [
            (tid >= 6 and self._pieces[tid].startswith("\u2581"))
            for tid in range(self.vocab_size)
        ]

    def encode(
        self, text: str, *, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        toks = [
            6 + (sum(ord(ch) for ch in w) % (self.vocab_size - 8)) for w in text.split()
        ]
        if not toks:
            toks = [6]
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


def _tiny_model(vocab_size: int = 48, d_model: int = 16) -> KoineSeq2SeqTransformer:
    torch.manual_seed(42)
    cfg = Seq2SeqConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=2,
        d_ff=32,
        num_enc_layers=1,
        num_dec_layers=1,
        dropout=0.0,
        attn_dropout=0.0,
        max_len=64,
    )
    model = KoineSeq2SeqTransformer(cfg)
    model.eval()
    return model


def _sample_morphemes() -> tuple[CopticMorpheme, ...]:
    return (
        CopticMorpheme(seq=0, group_seq=0, norm="ⲡ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(seq=1, group_seq=0, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N"),
    )


def test_decode_with_hidden_matches_decode_step_hidden() -> None:
    """Verify datastore teacher-forced hidden vectors match incremental decode_step."""
    model = _tiny_model()
    src_ids = torch.tensor([[1, 8, 10, 12, 2]], dtype=torch.long)
    tgt_in = torch.tensor([[1, 14, 16, 18]], dtype=torch.long)

    with torch.no_grad():
        memory, spm = model.encode(src_ids)
        logits_tf, hidden_tf = model.decode_with_hidden(tgt_in, memory, spm)

        cross_kv = model.precompute_cross_kv(memory)
        past_kv = None
        step_hiddens: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []
        for t in range(tgt_in.size(1)):
            lg, h, past_kv = model.decode_step(
                tgt_in[:, t],
                step_idx=t,
                cross_kv=cross_kv,
                src_pad_mask=spm,
                past_self_kv=past_kv,
            )
            step_hiddens.append(h)
            step_logits.append(lg)

        stacked_h = torch.stack(step_hiddens, dim=1)
        stacked_lg = torch.stack(step_logits, dim=1)
        assert torch.allclose(hidden_tf, stacked_h, atol=1e-4)
        assert torch.allclose(logits_tf, stacked_lg, atol=1e-4)


def test_datastore_extract_save_load_roundtrip(tmp_path: Path) -> None:
    """Build an fp16 datastore from clean examples, persist to .npz, and reload."""
    model = _tiny_model()
    tok = _TinyTokenizer()
    examples = [
        DatastoreSourceExample(
            unit_id="john.1.1",
            source_id="copsahhorner",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="ἐν ἀρχῇ ἦν ὁ λόγος",
        ),
        DatastoreSourceExample(
            unit_id="matthew.7.5",
            source_id="copsahhorner",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=True,
            morphemes=_sample_morphemes(),
            greek_target="ἔκβαλε πρῶτον τήν δοκόν",
        ),
        DatastoreSourceExample(
            unit_id="ot.Genesis.1.1",
            source_id="sahidic-ot",
            domain_id=DOMAIN_OT,
            domain_tag="<DOM_OT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="ἐν ἀρχῇ ἐποίησεν ὁ θεός",
        ),
    ]

    ds = extract_datastore_from_examples(
        model=model,
        tokenizer=cast(BilingualTokenizer, tok),
        examples=examples,
        device="cpu",
    )
    assert len(ds) > 0
    assert ds.keys.dtype == torch.float16
    assert ds.vals.dtype == torch.int16
    assert ds.domains.dtype == torch.uint8
    assert ds.is_synoptic.dtype == torch.bool
    assert ds._contiguous_blocks is True
    assert ds.metadata.nt_unit_count == 2
    assert ds.metadata.nt_synoptic_unit_count == 1
    assert ds.metadata.ot_unit_count == 1
    assert ds.metadata.nt_keys > 0
    assert ds.metadata.nt_synoptic_keys > 0
    assert ds.metadata.ot_keys > 0

    norms = ds.keys.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-2)

    out_path = tmp_path / "test_datastore.npz"
    ds.save(out_path)
    loaded = KnnDatastore.load(out_path)
    assert len(loaded) == len(ds)
    assert torch.equal(loaded.keys, ds.keys)
    assert torch.equal(loaded.vals, ds.vals)
    assert torch.equal(loaded.domains, ds.domains)
    assert torch.equal(loaded.is_synoptic, ds.is_synoptic)
    assert loaded.metadata == ds.metadata


@pytest.mark.parametrize("contiguous", [True, False])
def test_exact_cosine_search_domain_bonus_and_synoptic_masking(
    contiguous: bool,
) -> None:
    """Verify exact cosine top-K math, NT bonus, nt_only, and exclude_synoptic."""
    # Construct 4 orthogonal/known unit vectors in R^4
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])  # NT non-synoptic -> tok 10
    e1 = torch.tensor([0.9, math.sqrt(1 - 0.81), 0.0, 0.0])  # NT synoptic -> tok 12
    e2 = torch.tensor([0.95, 0.0, math.sqrt(1 - 0.9025), 0.0])  # OT -> tok 14
    e3 = torch.tensor([0.0, 0.0, 0.0, 1.0])  # OT -> tok 16

    if contiguous:
        keys = torch.stack([e0, e1, e2, e3], dim=0)
        vals = torch.tensor([10, 12, 14, 16], dtype=torch.int16)
        doms = torch.tensor(
            [DOMAIN_NT, DOMAIN_NT, DOMAIN_OT, DOMAIN_OT], dtype=torch.uint8
        )
        syns = torch.tensor([False, True, False, False], dtype=torch.bool)
    else:
        # Deliberately interleave OT/NT/synoptic to exercise general mask fallback
        keys = torch.stack([e2, e1, e3, e0], dim=0)
        vals = torch.tensor([14, 12, 16, 10], dtype=torch.int16)
        doms = torch.tensor(
            [DOMAIN_OT, DOMAIN_NT, DOMAIN_OT, DOMAIN_NT], dtype=torch.uint8
        )
        syns = torch.tensor([False, True, False, False], dtype=torch.bool)

    ds = KnnDatastore(
        keys=keys,
        vals=vals,
        domains=doms,
        is_synoptic=syns,
        metadata=DatastoreMetadata(d_model=4, vocab_size=32),
    )
    assert ds._contiguous_blocks is contiguous

    # Query aligned with e1 (the synoptic key)
    q_syn = e1.unsqueeze(0)
    res_incl = ds.search(q_syn, k=2, temperature=0.05, exclude_synoptic=False)
    assert float(res_incl.probs[0].sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert int(res_incl.probs[0].argmax().item()) == 12
    assert float(res_incl.max_cos[0].item()) == pytest.approx(1.0, abs=2e-3)

    # Masking synoptic keys must completely zero out tok 12
    res_excl = ds.search(q_syn, k=2, temperature=0.05, exclude_synoptic=True)
    assert float(res_excl.probs[0, 12].item()) == 0.0
    assert float(res_excl.probs[0].sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert int(res_excl.probs[0].argmax().item()) == 10  # e0 has cos=0.9 > e2 cos=0.855

    # nt_only=True + exclude_synoptic=True leaves only e0 (tok 10)
    res_nt = ds.search(
        q_syn, k=4, temperature=0.05, nt_only=True, exclude_synoptic=True
    )
    assert float(res_nt.probs[0, 10].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(res_nt.nt_neighbor_frac[0].item()) == pytest.approx(1.0, abs=1e-5)

    # Domain bonus boosts NT (e0, raw cos=0.95 with q_mid) above OT (e2, raw cos=0.98)
    q_ot_near = e2.unsqueeze(0)
    res_no_bonus = ds.search(
        q_ot_near, k=1, temperature=0.05, domain_bonus_nt=0.0, exclude_synoptic=True
    )
    assert int(res_no_bonus.probs[0].argmax().item()) == 14  # OT wins with cos=1.0
    res_bonus = ds.search(
        q_ot_near, k=1, temperature=0.05, domain_bonus_nt=0.10, exclude_synoptic=True
    )
    assert int(res_bonus.probs[0].argmax().item()) == 10  # NT (0.95+0.10=1.05) wins!
    # Raw max_cos remains unboosted (~0.95, never > 1.0)
    assert float(res_bonus.max_cos[0].item()) == pytest.approx(0.95, abs=5e-3)


def test_adaptive_lambda_gating_behavior() -> None:
    """Distant neighbors -> lambda ≈ 0; close + high-entropy -> high lambda."""
    cfg_adapt = KnnDecodeConfig(
        mode="adaptive",
        lambda_max=0.40,
        sim_threshold=0.80,
        sim_scale=20.0,
        entropy_scale=2.0,
    )
    max_cos = torch.tensor([0.20, 0.80, 0.98, 0.98])
    entropy = torch.tensor([2.0, 2.0, 0.0, 2.0])
    lam = compute_adaptive_lambda(max_cos, entropy, cfg_adapt)

    # Distant neighbor (cos=0.20 << 0.80): sigmoid(-12) ≈ 6e-6 -> lambda ≈ 0
    assert float(lam[0].item()) < 1e-4
    # At threshold (cos=0.80), sigmoid(0)=0.5, ent_gate=1.0 -> 0.5 * 0.40 = 0.20
    assert float(lam[1].item()) == pytest.approx(0.20, abs=1e-4)
    # Close neighbor, confident neural (H=0 -> ent_gate=0.5) vs uncertain (H>=H0 -> 1.0)
    assert float(lam[3].item()) == pytest.approx(2.0 * float(lam[2].item()), rel=1e-4)
    assert float(lam[3].item()) > 0.38

    # Fixed mode ignores cosine similarity and entropy
    cfg_fixed = KnnDecodeConfig(mode="fixed", lambda_fixed=0.18)
    lam_f = compute_adaptive_lambda(max_cos, entropy, cfg_fixed)
    assert torch.allclose(lam_f, torch.full_like(lam_f, 0.18))


def test_interpolate_knn_log_probs_shifts_prediction_only_when_close() -> None:
    """Verify kNN interpolation leaves neural logits intact at lam=0 or distant key."""
    vocab_size = 32
    keys = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    vals = torch.tensor([20], dtype=torch.int16)
    doms = torch.tensor([DOMAIN_NT], dtype=torch.uint8)
    syns = torch.tensor([False], dtype=torch.bool)
    ds = KnnDatastore(
        keys=keys,
        vals=vals,
        domains=doms,
        is_synoptic=syns,
        metadata=DatastoreMetadata(d_model=4, vocab_size=vocab_size),
    )

    # Neural model moderately prefers token 10 (prob ~0.55) over token 20
    logits = torch.full((1, vocab_size), -4.0)
    logits[0, 10] = 0.5
    logits[0, 12] = -0.2
    step_lp = F.log_softmax(logits, dim=-1)

    # 1. lambda=0 must return exact neural log-probs
    cfg_zero = KnnDecodeConfig(mode="fixed", lambda_fixed=0.0)
    lp0, lam0, res0 = interpolate_knn_log_probs(step_lp, keys, ds, cfg_zero)
    assert torch.allclose(lp0, step_lp, atol=1e-6)
    assert float(lam0[0].item()) == 0.0
    assert res0 is None

    # 2. Orthogonal (distant) query under adaptive gate keeps token 10
    q_far = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    cfg_adapt = KnnDecodeConfig(
        mode="adaptive",
        k=1,
        temperature=0.05,
        lambda_max=0.80,
        sim_threshold=0.75,
        sim_scale=20.0,
        entropy_scale=1.5,
    )
    stats_far = KnnStepStats()
    lp_far, lam_far, _ = interpolate_knn_log_probs(
        step_lp, q_far, ds, cfg_adapt, stats=stats_far
    )
    assert float(lam_far[0].item()) < 1e-4
    assert int(lp_far[0].argmax().item()) == 10
    assert stats_far.top1_changed_count == 0

    # 3. Exact matching query flips argmax to datastore token 20
    stats_near = KnnStepStats()
    lp_near, lam_near, _ = interpolate_knn_log_probs(
        step_lp, keys, ds, cfg_adapt, stats=stats_near
    )
    assert float(lam_near[0].item()) > 0.5
    assert int(lp_near[0].argmax().item()) == 20
    assert stats_near.top1_changed_count == 1


def test_knn_beam_search_unconstrained_constrained_and_trace_jsonl(
    tmp_path: Path,
) -> None:
    """Smoke-test unconstrained & hard-loan-constrained kNN beam + ChunkTrace IO."""
    model = _tiny_model(vocab_size=48, d_model=16)
    tok = _TinyTokenizer(vocab_size=48)
    examples = [
        DatastoreSourceExample(
            unit_id="john.1.2",
            source_id="copsahhorner",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="οὗτος ἦν ἐν ἀρχῇ",
        )
    ]
    ds = extract_datastore_from_examples(
        model=model,
        tokenizer=cast(BilingualTokenizer, tok),
        examples=examples,
        device="cpu",
    )
    cfg = KnnDecodeConfig(mode="adaptive", k=4, lambda_max=0.25, sim_threshold=0.5)
    src_ids = [1, 8, 10, 12, 2]

    # Unconstrained kNN beam search
    st_unc = KnnStepStats()
    hyps_unc = knn_ensemble_beam_search(
        forward_models=[model],
        tokenizer=cast(BilingualTokenizer, tok),
        src_ids=src_ids,
        datastore=ds,
        knn_config=cfg,
        beam_size=3,
        max_new_tokens=8,
        min_new_tokens=2,
        len_alpha=0.9,
        device=torch.device("cpu"),
        stats=st_unc,
    )
    assert hyps_unc
    assert st_unc.total_steps > 0
    assert hyps_unc[0][0][0] == tok.bos_id
    assert hyps_unc[0][0][-1] == tok.eos_id

    # Constrained kNN beam search forcing word-initial token 14 -> continuation 15
    trie = ConstraintTrie(
        label="test_loan",
        lemma_bare="test_loan",
        token_tuples=frozenset({(14, 15)}),
        edges={0: {14: 1}, 1: {15: 2}},
        terminals=frozenset({2}),
        bare_surfaces=frozenset({"test_loan"}),
        source_seq=1,
        rel_pos=0.5,
        is_hard_loan=True,
    )
    st_con = KnnStepStats()
    hyps_con = knn_constrained_ensemble_beam_search(
        forward_models=[model],
        tokenizer=cast(BilingualTokenizer, tok),
        src_ids=src_ids,
        constraints=[trie],
        datastore=ds,
        knn_config=cfg,
        beam_size=3,
        max_new_tokens=10,
        min_new_tokens=2,
        len_alpha=0.9,
        device=torch.device("cpu"),
        stats=st_con,
    )
    assert hyps_con
    assert st_con.total_steps > 0
    assert any(
        any(seq[i : i + 2] == [14, 15] for i in range(len(seq) - 1))
        for seq, _ in hyps_con
    )

    # ChunkTrace JSONL round-trip with source_generator="knn_mt"
    trace = ChunkTrace(
        unit_id="john.1.2",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡ ϣⲁϫⲉ",
        selected_text="λόγος",
        selected_stage="pass1",
        stage_winners={"pass1": "λόγος"},
        hard_loan_labels=["test_loan"],
        candidates=[
            ScoredCandidate(
                text="λόγος",
                token_ids=hyps_con[0][0],
                source_generator="knn_mt",
                stage="pass1",
                total_score=-0.5,
                features={"fwd_n": -0.5, "knn_mean_lambda": 0.12},
            )
        ],
    )
    jsonl_path = tmp_path / "candidates_test.jsonl"
    write_chunk_traces_jsonl([trace], jsonl_path)
    reloaded = load_chunk_traces_jsonl(jsonl_path)
    assert len(reloaded) == 1
    assert reloaded[0].candidates[0].source_generator == "knn_mt"
    assert reloaded[0].selected_text == "λόγος"


def test_strict_zero_leakage_refuses_dev_holdout_thomas_poxy_and_blind(
    tmp_path: Path,
) -> None:
    """Datastore builder must raise HoldoutValidationError on any forbidden unit."""
    model = _tiny_model()
    tok = _TinyTokenizer()
    blind_file = tmp_path / "blind_corpus.json"
    blind_file.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "unit_id": "ot.Proverbs.30.12",
                        "greek_reference": "ἔκγονον κακόν δίκαιον ἑαυτόν κρίνει",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    blind_ids, blind_greek_bare = load_blind_corpus_exclusions(blind_file)
    excluded_ids = {"matthew.6.1", "matthew.5.3"} | blind_ids

    forbidden_cases = [
        # NT dev unit
        DatastoreSourceExample(
            unit_id="matthew.6.1",
            source_id="copsahhorner",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="προσέχετε τήν δικαιοσύνην",
        ),
        # NT holdout unit
        DatastoreSourceExample(
            unit_id="matthew.5.3",
            source_id="copsahhorner",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="μακάριοι οἱ πτωχοί",
        ),
        # Dilley Thomas logion
        DatastoreSourceExample(
            unit_id="thomas.1",
            source_id="dilley-thomas",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="καί εἶπεν",
        ),
        # P.Oxy. fragment witness
        DatastoreSourceExample(
            unit_id="poxy-654-dclp.1",
            source_id="poxy-654-dclp",
            domain_id=DOMAIN_NT,
            domain_tag="<DOM_NT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="οὗτοι οἱ λόγοι",
        ),
        # Blind corpus unit by ID
        DatastoreSourceExample(
            unit_id="ot.Proverbs.30.12",
            source_id="sahidic-ot",
            domain_id=DOMAIN_OT,
            domain_tag="<DOM_OT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="διαφορος στοχος",
        ),
        # Disguised blind corpus unit caught via Greek target text
        DatastoreSourceExample(
            unit_id="ot.Genesis.99.99",
            source_id="sahidic-ot",
            domain_id=DOMAIN_OT,
            domain_tag="<DOM_OT>",
            is_synoptic=False,
            morphemes=_sample_morphemes(),
            greek_target="ἔκγονον κακόν δίκαιον ἑαυτόν κρίνει",
        ),
    ]

    for bad_ex in forbidden_cases:
        with pytest.raises(HoldoutValidationError):
            validate_datastore_example(
                bad_ex,
                excluded_ids=excluded_ids,
                excluded_greek_bare=blind_greek_bare,
            )
        with pytest.raises(HoldoutValidationError):
            extract_datastore_from_examples(
                model=model,
                tokenizer=cast(BilingualTokenizer, tok),
                examples=[bad_ex],
                excluded_ids=excluded_ids,
                excluded_greek_bare=blind_greek_bare,
                device="cpu",
            )


def test_resolve_safe_torch_device_never_crashes() -> None:
    """Device resolver must always return a valid usable torch.device."""
    dev = resolve_safe_torch_device("auto")
    assert dev.type in {"cpu", "mps", "cuda"}
    dev_cpu = resolve_safe_torch_device("cpu")
    assert dev_cpu == torch.device("cpu")
