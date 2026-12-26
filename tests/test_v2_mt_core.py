# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2 accent-safe tokenizer, T5 decoder dropout, and loanword audit."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
import torch

from zetodos_thomas.coptic.representation import MORPH_SPECIAL_TOKENS, V2CopticFormatter
from zetodos_thomas.eval.loanword_audit import audit_loanwords_per_occurrence
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.mt.backtranslate import _is_valid_bt_coptic
from zetodos_thomas.mt.dataset import Seq2SeqExample, maybe_counterfactual_swap
from zetodos_thomas.mt.decode import V2ClauseDecoder, split_coptic_into_clauses
from zetodos_thomas.mt.model import PhilTaConfig, PhilTaT5Model
from zetodos_thomas.mt.tokenizer import (
    DEMOTIC_LETTERS,
    TASK_COP2GRC,
    V2UnigramTokenizer,
    build_semantic_embedding_inits,
)
from zetodos_thomas.mt.train import (
    V2TrainConfig,
    build_scale_invariant_adamw,
    train_v2_seq2seq,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

DOWNLOADS_DIR = Path(__file__).resolve().parents[1] / "data" / "downloads"


def _tiny_config(
    vocab_size: int,
    *,
    base_vocab_size: int | None = None,
    d_model: int = 16,
    num_layers: int = 1,
) -> PhilTaConfig:
    return PhilTaConfig(
        vocab_size=vocab_size,
        base_vocab_size=base_vocab_size or vocab_size,
        d_model=d_model,
        d_kv=d_model // 2,
        d_ff=d_model * 2,
        num_layers=num_layers,
        num_decoder_layers=num_layers,
        num_heads=2,
        dropout_rate=0.0,
    )


def _tiny_tokenizer(*greek_words: str) -> V2UnigramTokenizer:
    specials = ["<pad>", "</s>", "<unk>"]
    pieces = [(s, 0.0) for s in specials] + [(f"▁{w}", -1.0) for w in greek_words]
    tok = V2UnigramTokenizer(
        pieces=pieces, special_tokens=specials, base_vocab_size=len(pieces)
    )
    tok.extend_with_v2_coptic(
        native_coptic_texts=["ϣαϫε"] * 15,
        known_greek_bare_words=frozenset(),
        max_native_tokens=5,
        min_freq=5,
    )
    return tok


def _assert_coptic_extension_contract(
    tok: V2UnigramTokenizer, *, base_vocab: int, pretrained_vocab: int, save_to: Path
) -> None:
    """Pretrained ids stay fixed and no Greek loanword becomes a Coptic token."""
    assert tok.base_vocab_size == base_vocab
    assert tok.pretrained_vocab_size == pretrained_vocab
    assert len(tok) == pretrained_vocab
    pretrained_pieces = list(tok.itos)

    # Deliberately feed high-frequency Greek loanwords + native Coptic words
    added = tok.extend_with_v2_coptic(
        native_coptic_texts=[
            "παραγε ϩολως ϩυβριζε ϩερμηνεια δυναμις εμπορος ϣαϫε ϩητ ⲧⲟⲟⲩ ϣημ ρωμε"
        ]
        * 25,
        known_greek_bare_words=frozenset(
            {"παραγω", "ολως", "υβριζω", "ερμηνεια", "δυναμις", "εμπορος"}
        ),
        max_native_tokens=50,
        min_freq=5,
        extra_native_lemmas=["βαϣορ", "δυναμις"],
    )
    # ZERO Greek or rough-breathing `ϩ` loanwords may be added to Coptic vocab!
    leaked = {
        "▁παραγε",
        "▁ϩολως",
        "▁ϩυβριζε",
        "▁ϩερμηνεια",
        "▁δυναμις",
        "▁εμπορος",
    } & set(added)
    assert not leaked, f"Greek loanwords leaked: {leaked}"
    assert {"▁ϣαϫε", "▁ϩητ", "▁βαϣορ", "▁ⲧⲟⲟⲩ"} <= set(added)
    assert set(DEMOTIC_LETTERS) | set(MORPH_SPECIAL_TOKENS) <= set(tok.stoi)
    assert tok.itos[:pretrained_vocab] == pretrained_pieces
    assert all(tok.stoi[piece] >= pretrained_vocab for piece in added)

    # Special tags encode as single atomic tokens and survive save/load roundtrip
    sample = f"{TASK_COP2GRC} ρ <V> παρατηρει <VS> ειϣε ϣαϫε"
    assert {TASK_COP2GRC, "<V>", "<VS>"} <= set(tok.tokenize(sample))
    tok.save_json(save_to)
    assert V2UnigramTokenizer.load_json(save_to).encode(sample) == tok.encode(sample)

    # Semantic init covers added words, `ϩ`, and POS tags
    inits = build_semantic_embedding_inits(
        tokenizer=tok,
        base_embeddings=torch.randn(pretrained_vocab, 16),
        old_vocab_size=pretrained_vocab,
        coptic_to_greek_glosses={"ϣⲁϫⲉ": ["λόγος"], "ⲣⲱⲙⲉ": ["ἄνθρωπος"]},
    )
    assert {tok.stoi[p] for p in ("▁ϣαϫε", "<V>", "▁ϩ")} <= set(inits)


def test_v2_tokenizer_coptic_extension_contract(tmp_path: Path) -> None:
    letters = "αβγδεζηθικλμνξοπρστυφχψω"
    words = ("λόγος", "ἄνθρωπος", "ὁ", "ἡ", "καί", "εἶπεν", "ἐστίν", "οὐ", "δύο")
    vocab = [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]
    vocab += [[f"▁{w}", -5.0] for w in words]
    vocab += [[p, -9.0] for c in letters for p in (c, f"▁{c}")]
    # One added token directly after the vocab; config.json pads the other sentinels
    added_tokens = [{"id": len(vocab), "content": "<extra_id_0>", "special": True}]
    tokenizer_json = tmp_path / "tokenizer.json"
    tokenizer_json.write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": added_tokens}),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"vocab_size": len(vocab) + 20}), encoding="utf-8"
    )
    _assert_coptic_extension_contract(
        V2UnigramTokenizer.from_pretrained_json(tokenizer_json),
        base_vocab=len(vocab),
        pretrained_vocab=len(vocab) + 20,
        save_to=tmp_path / "v2-tok.json",
    )


@pytest.mark.corpus
@pytest.mark.parametrize(
    ("backbone", "base_vocab", "pretrained_vocab"),
    [("philta", 64003, 64103), ("greta", 32003, 32103)],
)
def test_pretrained_tokenizers_coptic_extension_contract(
    backbone: str, base_vocab: int, pretrained_vocab: int, tmp_path: Path
) -> None:
    tokenizer_json = DOWNLOADS_DIR / backbone / "tokenizer.json"
    if not tokenizer_json.is_file():
        pytest.skip(f"{backbone} tokenizer not downloaded")
    _assert_coptic_extension_contract(
        V2UnigramTokenizer.from_pretrained_json(tokenizer_json),
        base_vocab=base_vocab,
        pretrained_vocab=pretrained_vocab,
        save_to=tmp_path / "v2-tok.json",
    )


def test_t5_decoder_word_dropout_only_applies_in_training() -> None:
    model = PhilTaT5Model(_tiny_config(64))
    src = torch.tensor([[5, 6, 7, 1]], dtype=torch.long)
    tgt = torch.tensor([[8, 9, 10, 11, 1]], dtype=torch.long)

    def logits(p: float) -> torch.Tensor:
        return model(input_ids=src, labels=tgt, decoder_word_dropout_p=p)[0]

    model.train()
    assert logits(1.0).shape == (1, 5, 64)
    assert not torch.allclose(logits(1.0), logits(0.0))
    model.eval()
    assert torch.allclose(logits(1.0), logits(0.0))


def test_per_occurrence_loanword_audit_catches_masked_repeated_miss() -> None:
    entry = LoanwordEntry(
        coptic_lemma="ⲡⲁⲣⲁⲓⲧⲉⲓ",
        greek_lemma="παραιτέομαι",
        greek_pos="V-",
    )
    ccl = CclLexicon(
        loanwords={"ⲡⲁⲣⲁⲓⲧⲉⲓ": [entry]},
        itacism_index={},
        greek_genders={},
    )
    # Saying with TWO occurrences of `ⲡⲁⲣⲁⲓⲧⲉⲓ`, output translates only ONE!
    u = CopticUnit(
        unit_id="test.64",
        source_id="test",
        book="test",
        chapter=64,
        verse=0,
        original_text="",
        normalized_text="",
        morphemes=[
            CopticMorpheme(
                group_seq=0,
                norm="ⲣⲡⲁⲣⲁⲓⲧⲉⲓ",
                lemma="ⲣⲡⲁⲣⲁⲓⲧⲉⲓ",
                pos="V",
                lang="Greek",
            ),
            CopticMorpheme(
                group_seq=1,
                norm="ⲡⲁⲣⲁⲓⲧⲉⲓ",
                lemma="ⲡⲁⲣⲁⲓⲧⲉⲓ",
                pos="V",
                lang="Greek",
            ),
        ],
    )
    rep = audit_loanwords_per_occurrence(
        [u], {"test.64": "παραιτοῦμαι καὶ ἠρνήσαντο"}, ccl=ccl
    )
    assert rep.ccl_content_total == 2
    assert rep.ccl_content_hits == 1
    assert len([m for m in rep.misses if m.category == "ccl_content"]) == 1


def test_clause_splitter_counterfactual_swap_and_bt_filter() -> None:
    # 1. Clause splitter splits cleanly at `ⲁⲩⲱ` without breaking bound groups
    morphs = [
        CopticMorpheme(group_seq=i, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N")
        for i in range(24)
    ]
    morphs.append(CopticMorpheme(group_seq=24, norm="ⲁⲩⲱ", lemma="ⲁⲩⲱ", pos="CONJ"))
    morphs.extend(
        CopticMorpheme(group_seq=25 + i, norm="ⲣⲱⲙⲉ", lemma="ⲣⲱⲙⲉ", pos="N")
        for i in range(12)
    )
    clauses = split_coptic_into_clauses(morphs, target_max_morphs=28)
    assert len(clauses) == 2
    assert clauses[1][0].norm == "ⲁⲩⲱ"

    # 2. Counterfactual antonym swap flips `βρρε/καινόν` <-> `ας/παλαιόν`
    #    and NEVER corrupts substrings like `βασιλευσ`!
    swapped = maybe_counterfactual_swap(
        "ηρπ ν βρρε ε ασκος", "οἶνον καινόν εἰς ἀσκούς", random.Random(0)
    )
    assert swapped is not None
    assert "ας" in swapped[0] and "παλαιόν" in swapped[1]
    assert (
        maybe_counterfactual_swap("π βασιλευσ", "ὁ παλαιός βασιλεύς", random.Random(0))
        is None
    )

    # 3. BT validator accepts clean morph-tagged Sahidic and rejects loops/ASCII
    assert _is_valid_bt_coptic(
        "α π ρωμε <V> ϫοο ς ϫε π ουοειν <VS> ϣοοπ",
        "εἶπεν ὁ ἄνθρωπος ὅτι τὸ φῶς ἐστιν",
    )
    assert not _is_valid_bt_coptic("hello world test foo bar", "καὶ εἶπεν ὁ ἄνθρωπος")
    assert not _is_valid_bt_coptic(
        "α π ρωμε α π ρωμε α π ρωμε α π ρωμε",
        "εἶπεν ὁ ἄνθρωπος ὅτι τὸ φῶς ἐστιν",
    )


def _clause_decoder(
    tok: V2UnigramTokenizer, *, rev_model: PhilTaT5Model | None
) -> V2ClauseDecoder:
    cfg = _tiny_config(len(tok), base_vocab_size=tok.base_vocab_size)
    return V2ClauseDecoder(
        fwd_model=PhilTaT5Model(cfg),
        rev_model=rev_model,
        extra_fwd_models=[(PhilTaT5Model(cfg), tok)],
        tokenizer=tok,
        formatter=V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset()),
        inflector=GreekInflector(
            paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
        ),
        beam_size=2,
        device="cpu",
    )


def test_v2_clause_decoder_runs_dual_backbone_with_real_models() -> None:
    torch.manual_seed(0)
    tok = _tiny_tokenizer("καί", "λόγος", "ὁ", "ἄνθρωπος")
    rev = PhilTaT5Model(_tiny_config(len(tok), base_vocab_size=tok.base_vocab_size))
    out = _clause_decoder(tok, rev_model=rev).decode_clause_text("ϣαϫε")
    # Greek decoding must never emit an added Coptic piece
    assert out
    assert set(out.split()) <= {"καί", "λόγος", "ὁ", "ἄνθρωπος"}


@pytest.mark.parametrize(
    ("use_reverse", "expected"), [(False, "λόγος"), (True, "ἄνθρωπος")]
)
def test_v2_clause_decoder_pools_backbones_and_reranks(
    monkeypatch: pytest.MonkeyPatch, use_reverse: bool, expected: str
) -> None:
    """Each backbone proposes one candidate; only the reverse model prefers #2."""
    tok = _tiny_tokenizer("λόγος", "ἄνθρωπος")
    rev = PhilTaT5Model(_tiny_config(len(tok), base_vocab_size=tok.base_vocab_size))
    dec = _clause_decoder(tok, rev_model=rev if use_reverse else None)
    backbones = [dec.fwd_model, dec.extra_fwd_models[0][0]]
    for model, word in zip(backbones, ("λόγος", "ἄνθρωπος"), strict=True):
        beams = [[([tok.stoi[f"▁{word}"]], -1.0)]]
        monkeypatch.setattr(model, "beam_search", lambda beams=beams, **_: beams)
        monkeypatch.setattr(
            model, "sequence_log_probs", lambda **_: torch.tensor([-1.0, -2.0])
        )
    monkeypatch.setattr(
        rev, "sequence_log_probs", lambda **_: torch.tensor([-90.0, -1.0])
    )
    assert dec.decode_clause_text("ϣαϫε") == expected


def test_rebalance_all_scales_preserves_logits_under_extreme_adafactor_scales() -> None:
    cfg = _tiny_config(64, d_model=32, num_layers=2)
    torch.manual_seed(7)
    m = PhilTaT5Model(cfg).eval()
    # Simulate bowphs/PhilTa extreme Flax Adafactor weight-scale ratios
    with torch.no_grad():
        m.shared.weight.mul_(120.0)
        m.encoder.final_layer_norm.weight.mul_(0.05)
        m.decoder.final_layer_norm.weight.mul_(0.004)
        m.lm_head.weight.mul_(220.0)
        for blk in m.decoder.block:
            b: Any = blk
            b.layer[0].layer_norm.weight.mul_(0.02)
            b.layer[1].layer_norm.weight.mul_(0.01)
            b.layer[2].layer_norm.weight.mul_(0.02)
            b.layer[2].DenseReluDense.wo.weight.mul_(30.0)
    src = torch.tensor([[5, 6, 7, 1]], dtype=torch.long)
    tgt = torch.tensor([[8, 9, 10, 1]], dtype=torch.long)
    with torch.no_grad():
        logits_before, _ = m(input_ids=src, labels=tgt)
    stats = m.rebalance_all_scales()
    assert stats["shared_scale_div"] > 50.0
    assert stats["out_head_scale"] > 50.0
    with torch.no_grad():
        logits_after, _ = m(input_ids=src, labels=tgt)
    assert (logits_before - logits_after).abs().max().item() < 1e-3
    # Shared & all LayerNorm weights are now cleanly around RMS ~ 1.0
    assert 0.5 < m.shared.weight.pow(2).mean().sqrt().item() < 2.0
    assert (
        abs(m.decoder.final_layer_norm.weight.pow(2).mean().sqrt().item() - 1.0) < 0.05
    )
    # Calling a second time is a clean no-op
    stats2 = m.rebalance_all_scales()
    assert stats2["shared_scale_div"] == 1.0
    assert stats2["out_head_scale"] == 1.0


def test_scale_invariant_adamw_and_trainer_smoke(tmp_path: Path) -> None:
    tok = _tiny_tokenizer("καί", "λόγος", "ὁ")
    m = PhilTaT5Model(_tiny_config(len(tok), base_vocab_size=tok.base_vocab_size))
    opt, lrs = build_scale_invariant_adamw(m, base_rel_lr=1e-3)
    assert len(opt.param_groups) == len(lrs) > 0
    assert all(g["weight_decay"] == 0.0 for g in opt.param_groups)

    ex = [
        Seq2SeqExample(uid="u1", domain="t", src=f"{TASK_COP2GRC} ϣαϫε", tgt="ὁ λόγος")
    ]
    res = train_v2_seq2seq(
        model=m,
        tokenizer=tok,
        epoch_example_fn=lambda _s: ex * 4,
        val_examples=ex,
        out_dir=tmp_path / "run",
        cfg=V2TrainConfig(
            epochs=1, batch_size=2, grad_accum=1, grad_checkpointing=False
        ),
        device="cpu",
        tag="smoke",
    )
    assert res["best_val_loss"] >= 0.0
    assert (tmp_path / "run" / "best" / "model.safetensors").is_file()
