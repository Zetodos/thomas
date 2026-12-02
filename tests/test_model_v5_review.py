# SPDX-License-Identifier: Apache-2.0
"""Review fixes: legacy engine gate and v5 reuse fingerprints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zetodos_thomas.ingest.holdouts import load_nt_split, sha256_file
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.compat_fingerprint import (
    PUBLISHED_V5_EFFECTIVE_COMMAND,
    CompatReuseError,
    V5CompatSettings,
    assert_bt_cache_compatible,
    assert_fingerprint_match,
    assert_v5_artifact_reuse,
    file_sha256,
    format_v5_command,
    hash_unit_ids,
    v5_compat_fingerprint,
)
from zetodos_thomas.neural.constrained_beam import (
    bind_legacy_inference,
    extract_coptic_negation_events,
    reset_legacy_inference,
)
from zetodos_thomas.neural.decoder_v2 import (
    inference_generation_for_dir,
    v5_single_glyph,
)
from zetodos_thomas.reconstruct.chunker import _split_clauses
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme


def _settings(**overrides: object) -> V5CompatSettings:
    base = dict(
        seeds=5,
        epochs=26,
        ft_epochs=6,
        pretrain_epochs=6,
        coverage_loss_weight=0.5,
        align_loss_weight=0.3,
        use_patristic_bt=True,
        use_apop_denoise=True,
        use_v1_draft=False,
        bt_beam_size=3,
        neg_imp_oversample=0.5,
        explicit_morph_cues=True,
        decompose_compounds=True,
        max_len=384,
        vocab_size=8000,
        d_model=384,
        layers=6,
        lm_layers=6,
        exclude_synoptic_thomas=False,
    )
    base.update(overrides)
    return V5CompatSettings(**base)  # type: ignore[arg-type]


def _fingerprint(**overrides: object) -> str:
    pins = dict(
        nt_split_sha256="a" * 64,
        nt_train_unit_ids_sha256="b" * 64,
        ot_train_unit_ids_sha256="c" * 64,
        excluded_holdout_sha256="d" * 64,
        excluded_dev_sha256="e" * 64,
        excluded_synoptic_sha256="f" * 64,
        ccl_xml_sha256="1" * 64,
        tokenizer_sha256="2" * 64,
        seq2seq_config_sha256="3" * 64,
        settings=_settings(),
    )
    pins.update(overrides)
    return v5_compat_fingerprint(**pins)  # type: ignore[arg-type]


def _m(seq: int, norm: str, lemma: str, pos: str) -> CopticMorpheme:
    return CopticMorpheme(seq=seq, group_seq=seq, norm=norm, lemma=lemma, pos=pos)


def test_inference_generation_is_legacy_except_model_v5(tmp_path) -> None:
    assert inference_generation_for_dir(tmp_path / "model-v4") == "legacy"
    assert inference_generation_for_dir(tmp_path / "model-v1") == "legacy"
    assert inference_generation_for_dir(tmp_path / "model-v5") == "v5"


def test_single_glyph_penalty_is_v5_only() -> None:
    assert v5_single_glyph("α", inference_generation="v5", unaccented=False)
    assert not v5_single_glyph("α", inference_generation="legacy", unaccented=False)
    assert not v5_single_glyph("ὁ", inference_generation="v5", unaccented=False)
    assert not v5_single_glyph("α", inference_generation="v5", unaccented=True)


def test_legacy_inflector_does_not_use_v5_contract_future_parse() -> None:
    known = {"κατοικεω": ("κατοικέω", "V-")}
    v5 = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas=known,
    )
    legacy = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={},
        known_lemmas=known,
    )
    legacy.engine_generation = "legacy"
    assert v5.analyze_surface("κατοικήσουσιν")[0][0] == "κατοικέω"
    assert legacy.analyze_surface("κατοικήσουσιν")[0][0] != "κατοικέω"


def test_contract_participle_synthesis_is_off_for_legacy_critic() -> None:
    inf = GreekInflector(
        paradigms={},
        coarse_paradigms={},
        lemma_genders={},
        surface_analyses={
            "βλασφημῶν": [("βλάσφημος", "A-:----GPM-", -2.0)],
        },
        known_lemmas={"βλασφημεω": ("βλασφημέω", "V-")},
    )
    v5 = KoineAgreementCritic(inf, inf, contract_participles=True)
    legacy = KoineAgreementCritic(inf, inf, contract_participles=False)
    assert v5.detect_violations(["ὁ", "βλασφημῶν"]) == []
    assert legacy.detect_violations(["ὁ", "βλασφημῶν"])


def test_legacy_clause_split_still_breaks_after_hina() -> None:
    ms = [
        _m(0, "ⲃⲱⲕ", "ⲃⲱⲕ", "V"),
        _m(1, "ϩⲓⲛⲁ", "ϩⲓⲛⲁ", "CONJ"),
        _m(2, "ϫⲉ", "ϫⲉ", "CONJ"),
        _m(3, "ⲛⲁⲩ", "ⲛⲁⲩ", "V"),
    ]
    legacy = _split_clauses(ms, legacy_clause_split=True)
    current = _split_clauses(ms, legacy_clause_split=False)
    assert any(clause[0].lemma == "ϫⲉ" for clause in legacy)
    assert all(clause[0].lemma != "ϫⲉ" for clause in current)


def test_legacy_negation_events_skip_eimeeti() -> None:
    ms = [_m(0, "ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏⲧⲓ", "CONJ")]
    token = bind_legacy_inference(True)
    try:
        assert extract_coptic_negation_events(ms) == []
    finally:
        reset_legacy_inference(token)
    assert len(extract_coptic_negation_events(ms)) == 1


def test_reuse_refuses_missing_fingerprint() -> None:
    with pytest.raises(CompatReuseError, match="missing"):
        assert_fingerprint_match(stored=None, current="abc", kind="auxiliary")
    with pytest.raises(CompatReuseError, match="missing"):
        assert_v5_artifact_reuse(
            reuse_aux=True,
            reuse_seeds=False,
            provenance={"extra": {}},
            current_fingerprint="abc",
        )


def test_reuse_refuses_different_fingerprint_and_seeds_without_aux() -> None:
    current = _fingerprint()
    other = _fingerprint(tokenizer_sha256="9" * 64)
    assert current != other
    with pytest.raises(CompatReuseError, match="differs"):
        assert_v5_artifact_reuse(
            reuse_aux=True,
            reuse_seeds=True,
            provenance={"extra": {"compat_fingerprint": other}},
            current_fingerprint=current,
        )
    with pytest.raises(CompatReuseError, match="without auxiliary"):
        assert_v5_artifact_reuse(
            reuse_aux=False,
            reuse_seeds=True,
            provenance={"extra": {"compat_fingerprint": current}},
            current_fingerprint=current,
        )


def test_reuse_accepts_matching_fingerprint() -> None:
    current = _fingerprint()
    assert_v5_artifact_reuse(
        reuse_aux=True,
        reuse_seeds=True,
        provenance={"extra": {"compat_fingerprint": current}},
        current_fingerprint=current,
    )


def test_bt_cache_refuses_missing_fingerprint_and_foreign_greek() -> None:
    current = _fingerprint()
    with pytest.raises(CompatReuseError, match="missing"):
        assert_bt_cache_compatible(
            {"swete": [["coptic", "λόγος"]], "patristic": []},
            fingerprint=current,
            allowed_greek={"λόγος"},
        )
    with pytest.raises(CompatReuseError, match="outside"):
        assert_bt_cache_compatible(
            {
                "compat_fingerprint": current,
                "swete": [["coptic", "ξένος"]],
                "patristic": [],
            },
            fingerprint=current,
            allowed_greek={"λόγος"},
        )


def test_bt_cache_accepts_allowed_greek() -> None:
    current = _fingerprint()
    assert_bt_cache_compatible(
        {
            "compat_fingerprint": current,
            "swete": [["serialized", "λόγος"]],
            "patristic": [],
        },
        fingerprint=current,
        allowed_greek={"λόγος"},
    )


def test_settings_change_changes_fingerprint() -> None:
    assert _fingerprint() != _fingerprint(settings=_settings(seeds=3))


def test_published_v5_run_is_fresh_and_fingerprinted() -> None:
    repo = Path(__file__).resolve().parents[1]
    prov_path = repo / "data/mappings/model-v5/training-provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    extra = prov["extra"]
    assert extra["run_mode"] == "fresh"
    assert extra["effective_command"] == PUBLISHED_V5_EFFECTIVE_COMMAND
    assert extra["bt_checks"] == "heuristic"
    assert format_v5_command(_settings(), reuse_aux=False, reuse_seeds=False) == (
        PUBLISHED_V5_EFFECTIVE_COMMAND
    )
    split_path = resolve_nt_split_path(repo)
    split = load_nt_split(split_path)
    holdout = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    dev = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    model_dir = repo / "data/mappings/model-v5"
    current = v5_compat_fingerprint(
        nt_split_sha256=sha256_file(split_path),
        nt_train_unit_ids_sha256=prov["nt_train_unit_ids_sha256"],
        ot_train_unit_ids_sha256=prov["ot_train_unit_ids_sha256"],
        excluded_holdout_sha256=hash_unit_ids(holdout),
        excluded_dev_sha256=hash_unit_ids(dev),
        excluded_synoptic_sha256=hash_unit_ids([]),
        ccl_xml_sha256=prov["ccl_xml_sha256"],
        tokenizer_sha256=file_sha256(model_dir / "tokenizer.model"),
        seq2seq_config_sha256=file_sha256(model_dir / "seq2seq-config.json"),
        settings=_settings(),
    )
    assert extra["compat_fingerprint"] == current


def test_fingerprint_is_stable_json() -> None:
    assert _fingerprint() == _fingerprint()
    raw = json.dumps({"schema": "v5-compat-1"})
    assert "v5-compat-1" in raw
