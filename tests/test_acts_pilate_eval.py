# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the non-biblical Acts of Pilate Ch. 9-11 eval fixture."""

from __future__ import annotations

from pathlib import Path

from zetodos_thomas.eval.acts_pilate_eval import (
    ACTS_PILATE_EVAL_SPECS,
    _load_greek_acts_pilate_words,
    _merge_sahidic_sentences,
    load_acts_pilate_eval_items,
)
from zetodos_thomas.ingest.scriptorium_lit import BoundGroupRecord, ScriptoriumSentence


def test_acts_pilate_specs_are_unique_and_valid() -> None:
    ids = [s.item_id for s in ACTS_PILATE_EVAL_SPECS]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 20
    for s in ACTS_PILATE_EVAL_SPECS:
        assert s.sahidic_indices
        assert s.greek_word_end > s.greek_word_start


def test_merge_sahidic_sentences_preserves_group_boundaries() -> None:
    s1 = ScriptoriumSentence(
        doc_id="d1",
        corpus="acts.pilate",
        source_id="test",
        is_gold_seg=False,
        is_gold_tag=False,
        groups=(
            BoundGroupRecord(
                "ⲁⲡⲓⲗⲁⲧⲟⲥ",
                "ⲁⲡⲓⲗⲁⲧⲟⲥ",
                (("ⲁ", "ⲁ", "APST", None), ("ⲡⲓⲗⲁⲧⲟⲥ", "ⲡⲓⲗⲁⲧⲟⲥ", "NPROP", "Greek")),
            ),
        ),
    )
    s2 = ScriptoriumSentence(
        doc_id="d1",
        corpus="acts.pilate",
        source_id="test",
        is_gold_seg=False,
        is_gold_tag=False,
        groups=(BoundGroupRecord("ⲙⲟⲩⲧⲉ", "ⲙⲟⲩⲧⲉ", (("ⲙⲟⲩⲧⲉ", "ⲙⲟⲩⲧⲉ", "V", None),)),),
    )
    u = _merge_sahidic_sentences("actp.test", [s1, s2])
    assert u.original_text == "ⲁⲡⲓⲗⲁⲧⲟⲥ ⲙⲟⲩⲧⲉ"
    assert [m.group_seq for m in u.morphemes] == [0, 0, 1]


def test_load_greek_acts_pilate_words_parses_morphgnt_columns(tmp_path: Path) -> None:
    p = tmp_path / "acts_pilate.txt"
    p.write_text(
        "ActP.9.1 V- 3PAI-S-- λέγει λέγει λέγει λέγω grc RWB\n"
        "ActP.9.1 RP 3---DPM- αὐτοῖς· αὐτοῖς αὐτοῖς αὐτός grc RWB\n",
        encoding="utf-8",
    )
    parsed = _load_greek_acts_pilate_words(p)
    assert parsed["ActP.9.1"] == ["λέγει", "αὐτοῖς·"]


def test_load_acts_pilate_missing_downloads_returns_empty(tmp_path: Path) -> None:
    assert load_acts_pilate_eval_items(repo_root=tmp_path) == []
