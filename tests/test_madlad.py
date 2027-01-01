# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MADLAD-400-3B-MT training utilities, sanitization, and formatting."""

from __future__ import annotations

import random

import torch

from zetodos_thomas.coptic.horner_norm import extract_horner_bound_groups
from zetodos_thomas.coptic.representation import V2CopticFormatter
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.mt.madlad import (
    StochasticBF16Adafactor,
    _should_use_original_raw_text,
    _slice_clause_original_text,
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


def test_coptic_hygiene_strips_editorial_linebreak_and_keeps_intra_word_brackets() -> (
    None
):
    # U+2CBB Lacau line-break marker, en-dash, and U+FFFD replacement char
    assert normalize_coptic("ⲟⲩⲛⲟⲻⲙⲟⲥ – ⲧⲙⲻⲙⲟⲩ\ufffd") == "ⲟⲩⲛⲟⲙⲟⲥ ⲧⲙⲙⲟⲩ"

    # Intra-word Horner & Thomas diplomatic brackets must NOT shatter bound groups
    assert extract_horner_bound_groups("ϩⲙⲡⲉⲓⲟⲣⲇⲁⲛ<ⲛ>ⲏⲥ ϯⲛⲁⲧ<ⲛ>ⲛⲟⲟⲩ") == [
        "ϩⲙⲡⲉⲓⲟⲣⲇⲁⲛⲛⲏⲥ",
        "ϯⲛⲁⲧⲛⲛⲟⲟⲩ",
    ]
    assert extract_horner_bound_groups("ⲛ̄ϣⲟ(ⲛ)ⲧⲉ ⲡⲉϥⲉⲓ̣[ⲱ]ⲧ⳿ ⲙⲡⲉϥⲥⳁⲟⲥ") == [
        "ⲛϣⲟⲛⲧⲉ",
        "ⲡⲉϥⲉⲓⲱⲧ",
        "ⲙⲡⲉϥⲥⲧⲁⲩⲣⲟⲥ",
    ]
    # Non-Coptic English notes inside brackets still drop cleanly
    assert extract_horner_bound_groups("[ (revelation 12:18) ⲁⲩⲱ ⲁϥⲃⲱⲕ ]") == [
        "ⲁⲩⲱ",
        "ⲁϥⲃⲱⲕ",
    ]


def test_dual_view_raw_selection_recovers_dropped_morphemes_and_slices_clauses() -> (
    None
):
    fmt = V2CopticFormatter(norm_pos_counts={}, greek_verb_stems=frozenset())
    # Simulates Acts of Pilate actp.9.2f where Scriptorium dropped `ⲟⲩⲱϣⲧ` as PUNCT
    ap_unit = CopticUnit(
        unit_id="actp.9.2f",
        source_id="acts-pilate-sahidic",
        book="acts_pilate",
        chapter=9,
        verse=2,
        original_text="ⲁⲧⲉⲧⲛⲻⲟⲩⲱϣⲧ ⲛⲁϥ",
        normalized_text="ⲁ ⲧⲉⲧⲛ ⲛⲁ ϥ",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲁ", lemma="ⲁ", pos="APST"),
            CopticMorpheme(group_seq=0, norm="ⲧⲉⲧⲛ", lemma="ⲛⲧⲱⲧⲛ", pos="PPERS"),
            CopticMorpheme(group_seq=1, norm="ⲛⲁ", lemma="ⲛⲁ", pos="PREP"),
            CopticMorpheme(group_seq=1, norm="ϥ", lemma="ⲛⲧⲟϥ", pos="PPERO"),
        ],
    )
    raw_groups = extract_horner_bound_groups(ap_unit.original_text)
    assert raw_groups == ["ⲁⲧⲉⲧⲛⲟⲩⲱϣⲧ", "ⲛⲁϥ"]
    unique_gseqs = [0, 1]
    assert _should_use_original_raw_text(
        ap_unit, is_horner=False, raw_groups=raw_groups, unique_group_seqs=unique_gseqs
    )
    dual = format_coptic_for_madlad(
        ap_unit,
        mode="r3_dual_v2",
        formatter=fmt,
        dialect="sah",
        prefer_original_text=True,
    )
    assert "<RAW> ατετνουωϣτ ναϥ <MORPH> α τετν | να ϥ" in dual

    # Clause slicing preserves exact aligned raw bound groups for multi-clause units
    cl_orig, cl_pref = _slice_clause_original_text(
        ap_unit.morphemes[:2], raw_groups=raw_groups, unique_group_seqs=unique_gseqs
    )
    assert cl_pref is True and cl_orig == "ⲁⲧⲉⲧⲛⲟⲩⲱϣⲧ"

    # Synthetic morpheme-spaced probes (original_text == normalized_text)
    # reconstruct bound groups cleanly via group_seq
    probe_unit = CopticUnit(
        unit_id="challenge.probe",
        source_id="challenge",
        book="challenge",
        chapter=1,
        verse=1,
        original_text="ⲡⲉϫⲁ ⲩ ⲛ ⲓⲏⲥⲟⲩⲥ",
        normalized_text="ⲡⲉϫⲁ ⲩ ⲛ ⲓⲏⲥⲟⲩⲥ",
        morphemes=[
            CopticMorpheme(group_seq=0, norm="ⲡⲉϫⲁ", lemma="ⲡⲉϫⲉ", pos="VBD"),
            CopticMorpheme(group_seq=0, norm="ⲩ", lemma="ⲛⲧⲟⲟⲩ", pos="PPERS"),
            CopticMorpheme(group_seq=1, norm="ⲛ", lemma="ⲛ", pos="PREP"),
            CopticMorpheme(group_seq=1, norm="ⲓⲏⲥⲟⲩⲥ", lemma="ⲓⲏⲥⲟⲩⲥ", pos="NPROP"),
        ],
    )
    p_raw = extract_horner_bound_groups(probe_unit.original_text)
    assert not _should_use_original_raw_text(
        probe_unit, is_horner=False, raw_groups=p_raw, unique_group_seqs=[0, 1]
    )
