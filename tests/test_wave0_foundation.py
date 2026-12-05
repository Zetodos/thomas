# SPDX-License-Identifier: Apache-2.0
"""Wave 0 foundation tests: PR #50 NPROP fix, inflector fixes, KV-cache, tracing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    _augment_verb_stem,
    _bare_greek_key,
    _guess_gender_from_suffix,
)
from zetodos_thomas.neural.constrained_beam import (
    ConstraintTrie,
    _apply_passive_match,
    _ou_sandhi_variant,
    propose_polarity_repairs,
    singular_name_surfaces,
)
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.transformer import (
    KoineSeq2SeqTransformer,
    Seq2SeqConfig,
    resolve_torch_device,
)
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme, GreekMorphFeatures

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5_DIR = REPO_ROOT / "data" / "mappings" / "model-v5"


def test_singular_name_surfaces_preserves_jesus_and_simon_even_on_paradigm_shards() -> (
    None
):
    """PR #50 regression test: nominative Ἰησοῦς and Σίμων must never be dropped."""
    if not (MODEL_V5_DIR / "greek-paradigms-0.json").is_file():
        pytest.skip("model-v5 shards not present")
    p_inf = GreekInflector.load_shards(MODEL_V5_DIR)
    a_inf = load_analyzer_inflector(MODEL_V5_DIR)

    for lemma in ("Ἰησοῦς", "Σίμων", "Πέτρος", "Σαλώμη"):
        forms_p = singular_name_surfaces(p_inf, lemma)
        forms_a = singular_name_surfaces(p_inf, lemma, analyzer=a_inf)
        assert lemma in forms_p, f"{lemma} dropped on paradigm inflector: {forms_p}"
        assert lemma in forms_a, f"{lemma} dropped with analyzer: {forms_a}"

    salome = singular_name_surfaces(p_inf, "Σαλώμη", analyzer=a_inf)
    assert "Σαλώμη" in salome
    assert "Σαλωμών" not in salome
    peter = singular_name_surfaces(p_inf, "Πέτρος", analyzer=a_inf)
    assert "Πέτρος" in peter
    assert "Πετρῶν" not in peter


def test_inflector_preverb_augment_gender_and_aorist_participle() -> None:
    assert _augment_verb_stem("ἐπιθυμέω") == "επεθυμ"
    assert _augment_verb_stem("ἀποκρύπτω") == "απεκρυπτ"
    assert _guess_gender_from_suffix("βασιλεία") == "F"
    assert _guess_gender_from_suffix("παιδίον") == "N"
    assert _guess_gender_from_suffix("ἀρχιερεύς") == "M"
    assert _guess_gender_from_suffix("πατήρ") == "M"

    inf = GreekInflector(
        paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
    )
    gen_sg = inf.inflect(
        "λύω",
        GreekMorphFeatures(
            pos="V-", tense="A", voice="A", mood="P", case="G", number="S", gender="M"
        ),
    )
    nom_pl = inf.inflect(
        "λύω",
        GreekMorphFeatures(
            pos="V-", tense="A", voice="A", mood="P", case="N", number="P", gender="M"
        ),
    )
    fem_acc = inf.inflect(
        "λύω",
        GreekMorphFeatures(
            pos="V-", tense="A", voice="A", mood="P", case="A", number="S", gender="F"
        ),
    )
    assert _bare_greek_key(gen_sg) == "λυσαντος"
    assert _bare_greek_key(nom_pl) == "λυσαντες"
    assert _bare_greek_key(fem_acc) == "λυσασαν"


def test_ou_sandhi_and_min_count_constraint() -> None:
    assert _ou_sandhi_variant("δύναται") == "οὐ"
    assert _ou_sandhi_variant("ἐστίν") == "οὐκ"
    assert _ou_sandhi_variant("εὑρήσει") == "οὐχ"

    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={"ἐστίν": [("εἰμί", "V-:3PAI-S--", 0.0)]},
    )
    ms = [
        CopticMorpheme(seq=0, group_seq=0, norm="ⲁⲛ", lemma="ⲁⲛ", pos="NEG"),
        CopticMorpheme(seq=1, group_seq=1, norm="ϣⲱⲡⲉ", lemma="ϣⲱⲡⲉ", pos="V"),
    ]
    cands = propose_polarity_repairs(["ἐστίν"], ms, inf, max_candidates=6)
    assert ["οὐκ", "ἐστίν"] in cands
    assert ["οὐ", "ἐστίν"] in cands

    # min_count=2 must not flip the satisfied bit on the first occurrence
    ct = ConstraintTrie(
        label="test",
        lemma_bare="test",
        edges={0: {5: 1}},
        terminals=frozenset({1}),
        token_tuples=frozenset({(5,)}),
        bare_surfaces=frozenset({"test"}),
        source_seq=0,
        min_count=2,
    )
    word_starts = [True] * 10
    assert _apply_passive_match([1, 5], 0, [ct], word_starts) == 0
    assert _apply_passive_match([1, 5, 6, 5], 0, [ct], word_starts) == 1


def test_kv_cache_and_hidden_numerical_parity() -> None:
    torch.manual_seed(123)
    cfg = Seq2SeqConfig(
        vocab_size=64,
        d_model=48,
        n_heads=4,
        d_ff=96,
        num_enc_layers=2,
        num_dec_layers=2,
    )
    model = KoineSeq2SeqTransformer(cfg)
    model.eval()

    src = torch.tensor([[1, 7, 12, 5, 2, 0, 0]], dtype=torch.long)
    tgt_seqs = torch.tensor(
        [
            [1, 9, 14, 22, 8],
            [1, 9, 14, 31, 4],
            [1, 15, 3, 11, 20],
        ],
        dtype=torch.long,
    )
    with torch.no_grad():
        mem, src_pad = model.encode(src)
        full_logits, _ = model.decode(
            tgt_seqs, mem.expand(3, -1, -1), src_pad.expand(3, -1)
        )
        hid_logits, hid = model.decode_with_hidden(
            tgt_seqs, mem.expand(3, -1, -1), src_pad.expand(3, -1)
        )
        assert torch.allclose(full_logits, hid_logits, atol=1e-5)
        assert hid.shape == (3, 5, cfg.d_model)

        # Incremental step-by-step decoding with beam reordering (start B=1 -> B=3)
        cross_kv = model.precompute_cross_kv(mem)
        logits0, h0, pkv = model.decode_step(
            tgt_seqs[:1, 0], step_idx=0, cross_kv=cross_kv, src_pad_mask=src_pad
        )
        assert torch.allclose(logits0[0], full_logits[0, 0], atol=1e-4)
        assert torch.allclose(h0[0], hid[0, 0], atol=1e-4)

        # Expand single BOS cache to 3 beams
        idx = torch.tensor([0, 0, 0], dtype=torch.long)
        pkv = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in pkv]
        for step in range(1, tgt_seqs.size(1)):
            step_logits, step_h, pkv = model.decode_step(
                tgt_seqs[:, step],
                step_idx=step,
                cross_kv=cross_kv,
                src_pad_mask=src_pad,
                past_self_kv=pkv,
            )
            assert torch.allclose(step_logits, full_logits[:, step, :], atol=1e-4)
            assert torch.allclose(step_h, hid[:, step, :], atol=1e-4)

        # Verify MPS parity when Apple Silicon MPS is available
        if torch.backends.mps.is_available():
            dev = resolve_torch_device("mps")
            model_mps = KoineSeq2SeqTransformer(cfg).to(dev)
            model_mps.load_state_dict(model.state_dict())
            model_mps.eval()
            mem_m, pad_m = model_mps.encode(src.to(dev))
            ckv_m = model_mps.precompute_cross_kv(mem_m)
            l0_m, _, pkv_m = model_mps.decode_step(
                tgt_seqs[:1, 0].to(dev),
                step_idx=0,
                cross_kv=ckv_m,
                src_pad_mask=pad_m,
            )
            assert torch.allclose(l0_m.cpu()[0], full_logits[0, 0], atol=1e-3)
            idx_m = idx.to(dev)
            pkv_m = [
                (k.index_select(0, idx_m), v.index_select(0, idx_m)) for k, v in pkv_m
            ]
            l1_m, _, _ = model_mps.decode_step(
                tgt_seqs[:, 1].to(dev),
                step_idx=1,
                cross_kv=ckv_m,
                src_pad_mask=pad_m,
                past_self_kv=pkv_m,
            )
            assert torch.allclose(l1_m.cpu(), full_logits[:, 1, :], atol=1e-3)


def test_candidate_trace_schema_roundtrip() -> None:
    ct = ChunkTrace(
        unit_id="thomas.2",
        chunk_idx=0,
        coptic_seqs=[0, 1],
        coptic_text="ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ",
        selected_text="εἶπεν Ἰησοῦς",
        stage_winners={"pass1": "εἶπεν Ἰησοῦς"},
        candidates=[
            ScoredCandidate(
                text="εἶπεν Ἰησοῦς",
                token_ids=[1, 10, 20, 2],
                source_generator="v5_beam",
                stage="pass1",
                features={"fwd_n": -0.5, "rev_n": -0.8},
                total_score=-1.02,
            )
        ],
    )
    reloaded = ChunkTrace.model_validate_json(ct.model_dump_json())
    assert reloaded == ct
