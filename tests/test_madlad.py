# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MADLAD-400-3B-MT training utilities, sanitization, and formatting."""

from __future__ import annotations

import random

import torch

from zetodos_thomas.coptic.representation import V2CopticFormatter
from zetodos_thomas.mt.madlad import (
    StochasticBF16Adafactor,
    build_length_grouped_batches,
    cosine_lr,
    format_coptic_for_madlad,
    sanitize_madlad_greek_target,
    verify_tokenizer_targets_clean,
)
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit


def test_sanitize_madlad_greek_target_clears_eos_colliding_codepoints() -> None:
    # Matt 21:5 `πραῢς`, Swete `ᾡδῆς`, and rare grave+iota-sub codepoints
    raw = "ἔρχεταί σοι πραῢς   ψαλμὸς ᾡδῆς ῲ ᾇ ᾂ ᾃ ᾓ ᾣ"
    cleaned = sanitize_madlad_greek_target(raw)
    for bad in ("ῢ", "ᾡ", "ῲ", "ᾇ", "ᾂ", "ᾃ", "ᾓ", "ᾣ"):
        assert bad not in cleaned
    assert "πραΰς" in cleaned
    assert "ᾠδῆς" in cleaned
    assert "  " not in cleaned


def test_format_coptic_for_madlad_supports_r2_and_r3_dual_v2_dialects() -> None:
    fmt = V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset())
    unit = CopticUnit(
        unit_id="test.1",
        source_id="test",
        book="test",
        chapter=1,
        verse=1,
        original_text="ⲡⲉϫⲉⲓⲏⲥⲟⲩⲥ ⲙⲛϭⲟⲙ",
        normalized_text="ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ ⲙⲛ ϭⲟⲙ",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲡⲉϫⲉ", lemma="ⲡⲉϫⲉ", pos="VBD"),
            CopticMorpheme(group_seq=0, norm="ⲓⲏⲥⲟⲩⲥ", lemma="ⲓⲏⲥⲟⲩⲥ", pos="NPROP"),
            CopticMorpheme(group_seq=1, norm="ⲙⲛ", lemma="ⲙⲛ", pos="EXIST"),
            CopticMorpheme(group_seq=1, norm="ϭⲟⲙ", lemma="ϭⲟⲙ", pos="N"),
        ],
    )
    sah_r2 = format_coptic_for_madlad(unit, mode="r2", formatter=fmt, dialect="sah")
    assert sah_r2.startswith("<2grc> ")
    assert "[boh]" not in sah_r2
    assert " | " in sah_r2

    boh_r2 = format_coptic_for_madlad(unit, mode="r2", formatter=fmt, dialect="boh")
    assert boh_r2.startswith("<2grc> [boh] ")
    assert " | " in boh_r2

    dual_full = format_coptic_for_madlad(
        unit, mode="r3_dual_v2", formatter=fmt, dialect="sah", drop_morph_view=False
    )
    assert dual_full.startswith("<2grc> <RAW> ")
    assert "<MORPH>" in dual_full and " | " in dual_full

    dual_drop = format_coptic_for_madlad(
        unit, mode="r3_dual_v2", formatter=fmt, dialect="sah", drop_morph_view=True
    )
    assert dual_drop.startswith("<2grc> <RAW> ")
    assert "<MORPH>" not in dual_drop


def test_stochastic_bf16_adafactor_updates_small_lr_without_underflow() -> None:
    torch.manual_seed(42)
    w2d = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    w1d = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    opt = StochasticBF16Adafactor([w2d, w1d], lr=5e-4, weight_decay=0.01)

    init_sum = float(w2d.float().sum().item())
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = (w2d.float() ** 2).mean() + (w1d.float() ** 2).mean()
        loss.backward()
        opt.step()

    assert float(w2d.float().sum().item()) < init_sum
    assert torch.isfinite(w2d).all() and torch.isfinite(w1d).all()


def test_length_grouped_batches_cosine_lr_and_tokenizer_guard() -> None:
    rows = [{"src": "a" * (i + 1), "tgt": "b" * (i + 1)} for i in range(25)]
    batches = build_length_grouped_batches(rows, batch_size=4, rng=random.Random(7))
    assert len(batches) == 6
    assert all(len(b) == 4 for b in batches)

    assert cosine_lr(0, 100, 10, 2e-4, 2e-5) < 2e-4
    assert abs(cosine_lr(10, 100, 10, 2e-4, 2e-5) - 2e-4) < 1e-12
    assert abs(cosine_lr(100, 100, 10, 2e-4, 2e-5) - 2e-5) < 1e-12

    class _FakeTok:
        unk_token_id = 0
        eos_token_id = 2

        def encode(self, txt: str, *, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [2 if ch == "!" else 5 for ch in txt]

    verify_tokenizer_targets_clean(_FakeTok(), [{"unit_id": "ok.1", "tgt": "καὶ"}])
    try:
        verify_tokenizer_targets_clean(
            _FakeTok(), [{"unit_id": "bad.1", "tgt": "πρα!ς"}]
        )
    except ValueError as exc:
        assert "bad.1" in str(exc)
    else:
        raise AssertionError("expected ValueError on EOS collision")
