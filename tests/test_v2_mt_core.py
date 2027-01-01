# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2 accent-safe tokenizer, T5 decoder dropout, and loanword audit."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
import torch

from zetodos_thomas.coptic.representation import (
    MORPH_SPECIAL_TOKENS,
    V2CopticFormatter,
    clean_coptic_token,
    repair_bound_group_loan_oversplits,
)
from zetodos_thomas.eval.loanword_audit import audit_loanwords_per_occurrence
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, LoanwordEntry
from zetodos_thomas.lexicon.ccl_multisense import MultiSenseCclLexicon
from zetodos_thomas.lexicon.koine_loan_gen import (
    CORE_NATIVE_COPTIC_WORDS,
    KoineLoanInventory,
    build_koine_loan_training_pairs,
    fold_greek_itacism,
    is_greek_loan_token,
)
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.mt.backtranslate import _is_valid_bt_coptic
from zetodos_thomas.mt.dataset import (
    Seq2SeqExample,
    build_empirical_cop_grc_lexicon,
    maybe_counterfactual_swap,
)
from zetodos_thomas.mt.decode import (
    V2ClauseDecoder,
    split_coptic_into_clauses,
    split_glued_greek_words,
)
from zetodos_thomas.mt.model import PhilTaConfig, PhilTaT5Model
from zetodos_thomas.mt.tokenizer import (
    DEMOTIC_LETTERS,
    TASK_COP2GRC,
    TASK_GRC2COP,
    V2UnigramTokenizer,
    build_semantic_embedding_inits,
)
from zetodos_thomas.mt.train import (
    V2TrainConfig,
    build_scale_invariant_adamw,
    encode_v2_example,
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
    clauses = split_coptic_into_clauses(
        morphs, target_max_morphs=28, max_whole_morphs=32
    )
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


def test_v22_bugfix_regressions(tmp_path: Path) -> None:
    """Lock all v2.2 forensic bug fixes against regression."""
    # 1. Glued Greek word splitter fixes `ἐγώεἰμι` and `οὐδέβρῶσις`
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "ἐγώ": [("ἐγώ", "RP|1---NS--", -1.0)],
            "εἰμι": [("εἰμί", "V-|1PAI---", -1.0)],
            "οὐδέ": [("οὐδέ", "C-|--------", -1.0)],
            "βρῶσις": [("βρῶσις", "N-|----NSF-", -1.0)],
        },
    )
    assert split_glued_greek_words("ἐγώεἰμι τό φῶς", inf) == "ἐγώ εἰμι τό φῶς"
    assert split_glued_greek_words("οὐδέβρῶσις", inf) == "οὐδέ βρῶσις"

    # 2. Formatter: splits `ϯⲕⲁⲣⲡⲟⲥ`, splits crasis `ⲡⲉⲓⲱⲧ`, never corrupts `ⲟⲙⲟⲩ`
    fmt = V2CopticFormatter(
        norm_pos_counts={
            ("ϯⲕⲁⲣⲡⲟⲥ", "V"): 40,
            ("ⲁⲙⲟⲩ", "V"): 50,
            ("ⲧⲣⲁ", "V"): 10,
            ("ⲧⲁⲗⲟ", "V"): 30,
        },
        greek_verb_stems=frozenset(),
        greek_noun_stems=frozenset({"ⲕⲁⲣⲡⲟⲥ"}),
        use_pos_tags=False,
    )
    m_karpos = CopticMorpheme(group_seq=0, norm="ϯⲕⲁⲣⲡⲟⲥ", lemma="ϯⲕⲁⲣⲡⲟⲥ", pos="V")
    assert fmt.format_morpheme(m_karpos) == ["ϯ", "καρπος"]
    m_peiwt = CopticMorpheme(group_seq=1, norm="ⲡⲉⲓⲱⲧ", lemma="ⲡⲉⲓⲱⲧ", pos="N")
    assert fmt.format_morpheme(m_peiwt) == ["π", "ειωτ"]
    m_omou = CopticMorpheme(group_seq=2, norm="ⲟⲙⲟⲩ", lemma="ⲟⲙⲟⲩ", pos="V")
    assert fmt.canonicalize_morpheme(m_omou)[0] == "ⲟⲙⲟⲩ"
    m_tre = CopticMorpheme(group_seq=3, norm="ⲧⲣⲉ", lemma="ⲧⲣⲉ", pos="V")
    assert fmt.canonicalize_morpheme(m_tre)[0] == "ⲧⲣⲉ"
    m_telo = CopticMorpheme(group_seq=4, norm="ⲧⲉⲗⲟ", lemma="ⲧⲉⲗⲟ", pos="V")
    assert fmt.canonicalize_morpheme(m_telo)[0] == "ⲧⲁⲗⲟ"

    # 3. Tokenizer guard: protects native function words, blocks Greek itacisms
    bare_grc = frozenset({"ν", "μ", "αν", "ει", "εξουσια", "παραδεισος", "παραγω"})
    ita_grc = frozenset(fold_greek_itacism(w) for w in bare_grc if len(w) >= 5)
    for nat in ("ϩν", "ϩμ", "να", "νε", "αν", "ετ", "ου", "ρ", "ει", "ουν"):
        assert not is_greek_loan_token(
            nat, known_greek_bare_words=bare_grc, known_greek_itacism=ita_grc
        )
    for loan in ("εξουσεια", "παραδισος", "παραγε"):
        assert is_greek_loan_token(
            loan, known_greek_bare_words=bare_grc, known_greek_itacism=ita_grc
        )

    # 4. koine_loan_pairs never emits native Coptic homograph collisions
    inv = KoineLoanInventory(
        verb_lemmas=frozenset({"παράγω"}),
        noun_adj_lemmas=frozenset({"λόγος"}),
        function_words=frozenset({"ἄν", "εἰ", "εἰς", "οὖν", "ἀλλά"}),
        rough_breathing_surfaces=frozenset({"ὅλως", "ἕν"}),
        coptic_verb_stems=frozenset(),
        bare_greek_words=bare_grc,
    )
    pairs = build_koine_loan_training_pairs(inv, use_pos_tags=False)
    srcs = {s for s, _ in pairs}
    assert srcs.isdisjoint(CORE_NATIVE_COPTIC_WORDS)
    assert "αλλα" in srcs and "ϩολως" in srcs and "παραγε" in srcs

    # 5. MultiSenseCclLexicon parses DDGLC <etym><ref type="greek_lemma::grl_lemma">
    tei = tmp_path / "mini_ccl.xml"
    tei.write_text(
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
        '<entry xml:id="C1">'
        '<form type="lemma"><orth>ⲡⲁⲣⲁⲅⲉ</orth></form>'
        "<gramGrp><pos>Vb.</pos></gramGrp>"
        '<etym><ref type="greek_lemma::grl_lemma">παράγω</ref></etym>'
        '<sense><cit><quote xml:lang="en">to pass by</quote></cit></sense>'
        "</entry></body></text></TEI>",
        encoding="utf-8",
    )
    ms = MultiSenseCclLexicon.from_tei_xml(tei)
    recs = ms.lookup(clean_coptic_token("ⲡⲁⲣⲁⲅⲉ"), "V")
    assert len(recs) == 1 and recs[0].greek_etym == "παράγω"


def test_v23_audit_fixes() -> None:
    """Lock all v2.3 audit fixes: tokenizer, formatter, IBM-1, clauses, ensemble."""
    # 1. Whole-word-only guard + base_only=True: zero prefix-eating on Coptic OR Greek,
    #    zero mutation of pretrained base scores, standalone function words stay atomic!
    vocab = [
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        ("▁", -3.0),
        ("▁α", -9.5),
        ("▁τα", -9.5),
        ("▁ταχ", -6.0),
        ("▁πνευμα", -5.5),
        ("▁αγαθ", -5.5),
        ("▁αβ", -6.5),
        ("▁κακ", -5.8),
        ("▁κα", -9.5),
        ("▁ναόν", -6.0),
        ("▁να", -9.5),
        ("α", -7.0),
        ("β", -7.0),
        ("ω", -7.0),
        ("ο", -7.0),
        ("ν", -7.0),
        ("ς", -7.0),
        ("ο", -7.0),
        ("σ", -7.0),
        ("κ", -7.0),
        ("χ", -7.0),
        ("βω", -7.0),
        ("ον", -6.0),
        ("ος", -6.0),
        ("ευμα", -6.5),
        ("γαθ", -6.5),
        ("κος", -6.5),
        ("χα", -6.5),
        ("όν", -6.5),
    ]
    # Deduplicate piece names cleanly
    seen_p: set[str] = set()
    uniq_vocab: list[tuple[str, float]] = []
    for p, sc in vocab:
        if p not in seen_p:
            seen_p.add(p)
            uniq_vocab.append((p, sc))
    tok = V2UnigramTokenizer(
        pieces=uniq_vocab,
        special_tokens=["<pad>", "</s>", "<unk>"],
        base_vocab_size=len(uniq_vocab),
        pretrained_vocab_size=len(uniq_vocab),
    )
    orig_ta_score = tok.scores["▁τα"]
    tok.extend_with_v2_coptic(
        native_coptic_texts=["πν ϣαϫε *ωϣ"] * 10,
        known_greek_bare_words=frozenset({"πνευμα", "αγαθον", "ταχα", "κακος"}),
        max_native_tokens=20,
        min_freq=5,
    )
    # Pretrained base score is NEVER mutated & `*ωϣ` junk is NEVER added
    assert tok.scores["▁τα"] == orig_ta_score
    assert "▁*ωϣ" not in tok.stoi
    # Standalone Coptic function words stay atomic
    assert tok.tokenize("α") == ["▁α"]
    assert tok.tokenize("πν") == ["▁πν"]
    # Prefix-eating is IMPOSSIBLE on longer Coptic/loan/Greek words!
    assert tok.tokenize("πνευμα") == ["▁πνευμα"]
    assert tok.tokenize("ταχα") == ["▁ταχ", "α"]
    assert tok.tokenize("αγαθον") == ["▁αγαθ", "ον"]
    assert tok.tokenize("κακος") == ["▁κακ", "ος"]
    assert tok.tokenize("αβω") == ["▁αβ", "ω"]
    # base_only=True strictly forbids any tid >= base_vocab_size on Greek targets/inputs
    grc_ids = tok.encode("ναόν πνευμα", add_eos=False, base_only=True)
    assert all(tid < tok.base_vocab_size for tid in grc_ids)
    ex_fwd = Seq2SeqExample(
        uid="u", domain="d", src=f"{TASK_COP2GRC} πν ϣαϫε", tgt="ναόν"
    )
    ex_rev = Seq2SeqExample(
        uid="u", domain="d", src=f"{TASK_GRC2COP} ναόν", tgt="πν ϣαϫε"
    )
    _fs, ft = encode_v2_example(tok, ex_fwd)
    rs, _rt = encode_v2_example(tok, ex_rev)
    assert all(tid < tok.base_vocab_size for tid in ft if tid != tok.eos_id)
    assert all(tid < tok.base_vocab_size for tid in rs[1:] if tid != tok.eos_id)

    # 2. Formatter preserves attested VSTAT, plurals, VIMP, and PDEM!
    fmt = V2CopticFormatter(
        norm_pos_counts={
            ("ϩⲟⲃⲥ", "VSTAT"): 6,
            ("ϩⲱⲃⲥ", "V"): 80,
            ("ⲃⲏⲧ", "VSTAT"): 3,
            ("ⲃⲱⲧⲉ", "V"): 50,
            ("ⲥϩⲓⲟⲙⲉ", "N"): 15,
            ("ⲥϩⲓⲙⲉ", "N"): 200,
            ("ⲁⲙⲏⲉⲓⲧⲛ", "VIMP"): 2,
            ("ⲉⲓ", "V"): 300,
            ("ⲧⲏ", "PDEM"): 2,
            ("ⲡⲏ", "PDEM"): 40,
            ("ⲁϩⲟ", "N"): 30,
        },
        greek_verb_stems=frozenset(),
        use_pos_tags=False,
    )
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=0, norm="ϩⲟⲃⲥ", lemma="ϩⲱⲃⲥ", pos="VSTAT")
        )[0]
        == "ϩⲟⲃⲥ"
    )
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=1, norm="ⲃⲏⲧ", lemma="ⲃⲱⲧⲉ", pos="VSTAT")
        )[0]
        == "ⲃⲏⲧ"
    )
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=2, norm="ⲥϩⲓⲟⲙⲉ", lemma="ⲥϩⲓⲙⲉ", pos="N")
        )[0]
        == "ⲥϩⲓⲟⲙⲉ"
    )
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=3, norm="ⲁⲙⲏⲉⲓⲧⲛ", lemma="ⲉⲓ", pos="VIMP")
        )[0]
        == "ⲁⲙⲏⲉⲓⲧⲛ"
    )
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=4, norm="ⲧⲏ", lemma="ⲡⲏ", pos="PDEM")
        )[0]
        == "ⲧⲏ"
    )
    # Truly unseen (`nf == 0`) noun variant still maps to attested lemma
    assert (
        fmt.canonicalize_morpheme(
            CopticMorpheme(group_seq=5, norm="ⲉϩⲱⲣ", lemma="ⲁϩⲟ", pos="N")
        )[0]
        == "ⲁϩⲟ"
    )

    # 3. Bound-group over-split repair merges `ⲛⲓ+ⲕⲟⲇⲏⲙⲟⲥ` but NEVER `ⲡ+ⲛⲟⲙⲟⲥ`!
    u_split = CopticUnit(
        unit_id="john.3.1",
        source_id="test",
        book="john",
        chapter=3,
        verse=1,
        original_text="",
        normalized_text="",
        morphemes=[
            CopticMorpheme(seq=0, group_seq=0, norm="ⲛⲓ", lemma="ⲡ", pos="ART"),
            CopticMorpheme(
                seq=1, group_seq=0, norm="ⲕⲟⲇⲏⲙⲟⲥ", lemma="ⲕⲟⲇⲏⲙⲟⲥ", pos="NPROP"
            ),
            CopticMorpheme(seq=2, group_seq=1, norm="ⲡ", lemma="ⲡ", pos="ART"),
            CopticMorpheme(seq=3, group_seq=1, norm="ⲛⲟⲙⲟⲥ", lemma="ⲛⲟⲙⲟⲥ", pos="N"),
        ],
    )
    repaired = repair_bound_group_loan_oversplits(
        u_split,
        known_greek_bare_words=frozenset({"νικοδημος", "νομος"}),
        attested_coptic_words=frozenset(),
    )
    assert [m.norm for m in repaired.morphemes] == ["ⲛⲓⲕⲟⲇⲏⲙⲟⲥ", "ⲡ", "ⲛⲟⲙⲟⲥ"]

    # 4. Empirical IBM-1 lexicon learns `μουι -> λέων` cleanly from bitext
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "λέων": [("λέων", "N-|----NSM-", -1.0)],
            "ἄνθρωπος": [("ἄνθρωπος", "N-|----NSM-", -1.0)],
            "εἶπεν": [("λέγω", "V-|3AAI-S--", -1.0)],
        },
    )
    bitext = [
        ("u1", "π μουι ε ϥ ουωμ", "λέων ἄνθρωπος"),
        ("u2", "π μουι", "λέων"),
        ("u3", "π μουι πεϫα ϥ", "λέων εἶπεν"),
        ("u4", "π ρωμε πεϫα ϥ", "ἄνθρωπος εἶπεν"),
    ]
    init_map, native_pairs = build_empirical_cop_grc_lexicon(bitext, inf, iterations=4)
    assert init_map["μουι"][0][0] == "λέων"
    assert ("μουι", "λέων") in native_pairs

    # 5. Syntax- & punctuation-aware clause splitter never chops `verb | object`
    #    or `subject | verb`!
    ms_p = [
        CopticMorpheme(group_seq=i, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N")
        for i in range(18)
    ]
    ms_p.append(CopticMorpheme(group_seq=18, norm=".", lemma=".", pos="PUNCT"))
    ms_p.append(CopticMorpheme(group_seq=19, norm="ⲁ", lemma="ⲁ", pos="APST"))
    ms_p.append(CopticMorpheme(group_seq=19, norm="ϥ", lemma="ⲛⲧⲟϥ", pos="PPERS"))
    ms_p.append(CopticMorpheme(group_seq=19, norm="ⲥⲱⲧⲡ", lemma="ⲥⲱⲧⲡ", pos="V"))
    ms_p.append(CopticMorpheme(group_seq=20, norm="ⲙ", lemma="ⲛ", pos="PREP"))
    ms_p.extend(
        CopticMorpheme(group_seq=21 + i, norm="ⲧⲃⲧ", lemma="ⲧⲃⲧ", pos="N")
        for i in range(18)
    )
    cls_p = split_coptic_into_clauses(ms_p, target_max_morphs=24, hard_max_morphs=32)
    assert len(cls_p) == 2
    # Split cleanly at sentence punctuation, NOT before `ⲙ`!
    assert cls_p[1][0].norm == "ⲁ"

    # Single-sentence 44-morph unit stays whole under default max_whole_morphs=48,
    # while a 64-morph multi-sentence passage splits into balanced ~28-morph clauses.
    ms_44 = [
        CopticMorpheme(group_seq=i, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N")
        for i in range(44)
    ]
    assert len(split_coptic_into_clauses(ms_44)) == 1
    ms_64 = [
        CopticMorpheme(group_seq=i, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="N")
        for i in range(64)
    ]
    cls_64 = split_coptic_into_clauses(ms_64)
    assert len(cls_64) >= 2 and all(len(c) <= 40 for c in cls_64)

    # Proclitic negation glued to consonant-initial known word splits cleanly,
    # while attested vowel-initial compounds (`οὐκέτι`) are never split.
    from zetodos_thomas.mt.decode import split_glued_greek_words

    inf_glue = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "βλέπεις": [("βλέπω", "V-|2PAI-S--", -1.0)],
            "οὐκέτι": [("οὐκέτι", "D-|--------", -1.0)],
        },
    )
    assert (
        split_glued_greek_words("οὐκβλέπεις οὐκέτι", inf_glue) == "οὐκ βλέπεις οὐκέτι"
    )

    # BT validator rejects polytonic Greek verbatim copies & accepts valid Sahidic
    from zetodos_thomas.mt.backtranslate import _is_valid_bt_coptic

    assert not _is_valid_bt_coptic(
        "χάρις ὑμῖν καὶ εἰρήνη ἀπὸ θεοῦ",
        "χάρις ὑμῖν καὶ εἰρήνη ἀπὸ θεοῦ",
    )
    assert not _is_valid_bt_coptic(
        "χαρις υμιν και ειρηνη απο θεου",
        "χάρις ὑμῖν καὶ εἰρήνη ἀπὸ θεοῦ",
    )
    assert _is_valid_bt_coptic(
        "τ χαρις νη τν μν τ ειρηνη εβολ ϩιτν π νουτε",
        "χάρις ὑμῖν καὶ εἰρήνη ἀπὸ θεοῦ",
    )

    # 6. Token-level ensemble_beam_search runs cleanly on 2 same-vocab models
    torch.manual_seed(0)
    t_ens = _tiny_tokenizer("καί", "λόγος", "ὁ", "ἄνθρωπος")
    cfg_e = _tiny_config(len(t_ens), base_vocab_size=t_ens.base_vocab_size)
    m1 = PhilTaT5Model(cfg_e)
    m2 = PhilTaT5Model(cfg_e)
    dec_e = V2ClauseDecoder(
        fwd_model=m1,
        extra_fwd_models=[(m2, t_ens)],
        tokenizer=t_ens,
        formatter=V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset()),
        inflector=GreekInflector(
            paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
        ),
        beam_size=2,
        use_token_ensemble=True,
        device="cpu",
    )
    out_e = dec_e.decode_clause_text("ϣαϫε")
    assert out_e and set(out_e.split()) <= {"καί", "λόγος", "ὁ", "ἄνθρωπος"}

    # Hybrid pooling combines consensus ensemble beams with individual model beams
    dec_h = V2ClauseDecoder(
        fwd_model=m1,
        extra_fwd_models=[(m2, t_ens)],
        tokenizer=t_ens,
        formatter=V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset()),
        inflector=GreekInflector(
            paradigms={}, coarse_paradigms={}, lemma_genders={}, surface_analyses={}
        ),
        beam_size=2,
        use_token_ensemble=True,
        hybrid_pool=True,
        device="cpu",
    )
    out_h = dec_h.decode_clause_text("ϣαϫε")
    assert out_h and set(out_h.split()) <= {"καί", "λόγος", "ὁ", "ἄνθρωπος"}


def test_v24_swete_ocr_hygiene() -> None:
    from zetodos_thomas.greek.text import has_greek_ocr_defect

    # Clean polytonic Greek + legitimate enclitics/proclitics pass
    assert not has_greek_ocr_defect("ὁ λόγος τοῦ θεοῦ ἐστιν ζῶν καὶ ἀλλ’ οὐκ ἔστιν")
    assert not has_greek_ocr_defect("εἰσιν τινες οἱ λέγουσιν ὅτι")
    # OCR defects are caught cleanly
    assert has_greek_ocr_defect("ἐπὶτὴν γῆν αββα")
    assert has_greek_ocr_defect("ὁ ἀνήρ ανασσή")  # missing accent >= 5
    assert has_greek_ocr_defect("ιιορευθεὶς ὁ ἀνήρ")  # double iota
    assert has_greek_ocr_defect("καταδυυαστεύουσαι")  # double upsilon
    assert has_greek_ocr_defect("διεγόγγυςεν αὐτοῖς")  # internal final sigma
    assert has_greek_ocr_defect("ὲπάφη")  # missing breathing on initial vowel
    assert has_greek_ocr_defect("θαλασσης")  # missing accent len >= 5


def test_v24_ibm1_content_only_and_homograph_disambiguation(tmp_path: Path) -> None:
    from zetodos_thomas.coptic.representation import TAG_NUM, TAG_V

    # 1. Content-only IBM-1 ignores Greek function words (`ὁ`, `δέ`, `εἰς`, `καί`)
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "ὁ": [("ὁ", "RA|--------", -0.1)],
            "δέ": [("δέ", "C-|--------", -0.1)],
            "εἰς": [("εἰς", "P-|--------", -0.1)],
            "καί": [("καί", "C-|--------", -0.1)],
            "ἔρρηξεν": [("ῥήγνυμι", "V-|3AAI-S--", -0.1)],
            "ἔσχισεν": [("σχίζω", "V-|3AAI-S--", -0.1)],
            "ἄρτον": [("ἄρτος", "N-|--ASM-", -0.1)],
            "οἶνον": [("οἶνος", "N-|--ASM-", -0.1)],
            "ἱμάτιον": [("ἱμάτιον", "N-|--ASN-", -0.1)],
        },
    )
    pairs = [
        ("u1", "α ϥ πωϩ μ π οεικ", "ὁ δὲ ἔσχισεν εἰς τὸν ἄρτον"),
        ("u2", "α ϥ πωϩ μ π ηρπ", "ὁ δὲ ἔσχισεν καὶ εἰς οἶνον"),
        ("u3", "α ϥ πωϩ μ π ϩοιτε", "ὁ δὲ ἔσχισεν καὶ ἱμάτιον"),
        ("u4", "π οεικ α ϥ ουωμ", "ὁ δὲ ἄρτος εἰς"),
    ]
    init_map, native_pairs = build_empirical_cop_grc_lexicon(pairs, inf, iterations=4)
    assert "πωϩ" in init_map
    aligned_grc = {g for g, _ in init_map["πωϩ"]}
    assert "σχίζω" in aligned_grc
    assert aligned_grc.isdisjoint({"ὁ", "δέ", "εἰς", "καί", "<NULL>"})
    assert "<NULL>" not in init_map
    assert ("πωϩ", "σχίζω") in native_pairs

    # 2. Selective homograph disambiguation emits <NUM>/<V> only for listed forms
    fmt = V2CopticFormatter(
        norm_pos_counts={("ϫⲟ", "V"): 50, ("ϫⲟ", "N"): 30, ("ⲥⲉ", "NUM"): 20},
        greek_verb_stems=frozenset(),
        use_pos_tags=False,
        homograph_num_forms=frozenset({"ⲥⲉ"}),
        homograph_nv_forms=frozenset({"ϫⲟ"}),
    )
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲥⲉ", lemma="ⲥⲉ", pos="NUM")
    ) == [TAG_NUM, "σε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲥⲉ", lemma="ⲛⲧⲟⲟⲩ", pos="PPERS")
    ) == ["σε"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϫⲟ", lemma="ϫⲟ", pos="V")
    ) == [TAG_V, "ϫο"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϫⲟ", lemma="ϫⲟ", pos="N")
    ) == ["ϫο"]
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ⲣⲉϥϫⲟ", lemma="ⲣⲉϥϫⲟ", pos="N")
    ) == ["ρεϥ", TAG_V, "ϫο"]

    # Unlisted words stay completely untagged
    assert fmt.format_morpheme(
        CopticMorpheme(group_seq=0, norm="ϣⲁϫⲉ", lemma="ϣⲁϫⲉ", pos="V")
    ) == ["ϣαϫε"]

    # Round-trip save_json / load_json preserves homograph sets
    p = tmp_path / "fmt.json"
    fmt.save_json(p)
    loaded = V2CopticFormatter.load_json(p)
    assert loaded.homograph_num_forms == frozenset({"ⲥⲉ"})
    assert loaded.homograph_nv_forms == frozenset({"ϫⲟ"})

    # Legacy JSON without homograph keys defaults to empty frozensets
    legacy = json.loads(p.read_text(encoding="utf-8"))
    legacy.pop("homograph_num_forms")
    legacy.pop("homograph_nv_forms")
    p_leg = tmp_path / "legacy.json"
    p_leg.write_text(json.dumps(legacy), encoding="utf-8")
    loaded_leg = V2CopticFormatter.load_json(p_leg)
    assert loaded_leg.homograph_num_forms == frozenset()
    assert loaded_leg.homograph_nv_forms == frozenset()

    # Tokenizer keeps <V> and <NUM> atomic
    tok = _tiny_tokenizer("σπείρω", "τοῖχος", "ἑξήκοντα")
    t_out = tok.tokenize(f"{TAG_V} ϫο {TAG_NUM} σε")
    assert TAG_V in t_out and TAG_NUM in t_out
    assert t_out[0] == TAG_V
    assert tok.tokenize(f"{TAG_V} ϣαϫε {TAG_NUM} σε")[:4] == [
        TAG_V,
        "▁ϣαϫε",
        TAG_NUM,
        "▁σε",
    ]


def test_v24_ccl_canonicalization_and_contextual_loan_frames() -> None:
    from zetodos_thomas.greek.text import has_greek_ocr_defect
    from zetodos_thomas.lexicon.ccl_lexicon import _resolve_canonical_greek
    from zetodos_thomas.mt.dataset import build_contextual_loan_frames

    canon = {
        "δειπνεω": "δειπνέω",
        "χραομαι": "χράομαι",
        "παραγω": "παράγω",
    }
    assert (
        _resolve_canonical_greek("δειπνεύω", canon, canonicalize_euo_verbs=True)
        == "δειπνέω"
    )
    assert (
        _resolve_canonical_greek("χράω", canon, canonicalize_euo_verbs=True)
        == "χράομαι"
    )
    # Attested active verbs remain unchanged
    assert (
        _resolve_canonical_greek("παράγω", canon, canonicalize_euo_verbs=True)
        == "παράγω"
    )
    # Breathing collisions are strictly rejected (`ὅρος` != `ὄρος`, `ἕκτος` != `ἐκτός`)
    assert (
        _resolve_canonical_greek("ὅρος", {"ορος": "ὄρος"}, canonicalize_euo_verbs=True)
        == "ὅρος"
    )
    assert (
        _resolve_canonical_greek(
            "ἕκτος", {"εκτος": "ἐκτός"}, canonicalize_euo_verbs=True
        )
        == "ἕκτος"
    )
    # Lowercase source never adopts uppercase proper-noun lemma
    assert (
        _resolve_canonical_greek("ἄλφα", {"αλφα": "Ἄλφα"}, canonicalize_euo_verbs=True)
        == "ἄλφα"
    )

    ccl = CclLexicon(
        loanwords={
            "ⲉⲙⲡⲟⲣⲟⲥ": [
                LoanwordEntry(
                    coptic_lemma="ⲉⲙⲡⲟⲣⲟⲥ",
                    greek_lemma="ἔμπορος",
                    greek_pos="N-",
                    gender="M",
                )
            ],
            "ⲇⲓⲡⲛⲉⲓ": [
                LoanwordEntry(
                    coptic_lemma="ⲇⲓⲡⲛⲉⲓ",
                    greek_lemma="δειπνέω",
                    greek_pos="V-",
                )
            ],
            "ⲭⲣⲱ": [
                LoanwordEntry(
                    coptic_lemma="ⲭⲣⲱ",
                    greek_lemma="χράομαι",
                    greek_pos="V-",
                )
            ],
        },
        itacism_index={},
        greek_genders={"ἔμπορος": "M"},
    )
    inf = GreekInflector(
        paradigms={
            ("δειπνέω", "V-:3AAI-S--"): "ἐδείπνησεν",
            ("χράομαι", "V-:3PMS-S--"): "χρῆται",
        },
        coarse_paradigms={},
        lemma_genders={"ἔμπορος": "M"},
        surface_analyses={},
    )
    frames = build_contextual_loan_frames(
        ccl, inf, {"εμπορος": 0, "διπνει": 0, "χρω": 0}
    )
    assert ("π εμπορος", "ὁ ἔμπορος") in frames
    emp_acc_opts = {
        ("α ϥ ναυ ε υ εμπορος", "εἶδεν ἔμπορον"),
        ("α ϥ ϭινε μ π εμπορος", "εὗρεν τὸν ἔμπορον"),
        ("α ϥ ϫⲓ μ π εμπορος", "ἔλαβεν τὸν ἔμπορον"),
    }
    assert len(emp_acc_opts & set(frames)) == 1
    assert sum(1 for s, _ in frames if "εμπορος" in s) <= 2
    assert ("ϥ ρ διπνει", "δειπνεῖ") in frames
    assert ("α ϥ ρ διπνει", "ἐδείπνησεν") in frames
    assert sum(1 for s, _ in frames if "διπνει" in s) <= 2
    assert ("ϥ ρ χρω", "χρῆται") in frames
    assert all(not has_greek_ocr_defect(tgt) for _, tgt in frames)
