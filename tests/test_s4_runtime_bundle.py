# SPDX-License-Identifier: Apache-2.0
"""S4 runtime bundle, selector parity, and contiguous-block CV checks."""

from __future__ import annotations

import inspect
import json
import re
import shutil
from pathlib import Path
from typing import cast

import pytest

from zetodos_thomas.experiments.rerank.calibrate import (
    build_passage_grouped_folds,
    build_whole_passage_holdouts,
    score_linear_model,
)
from zetodos_thomas.experiments.s4_provenance import build_promotion_provenance
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
from zetodos_thomas.neural.diverse_pooler import (
    V4_GENERATOR_BINDS_LEGACY_INFERENCE,
    DiverseCandidatePooler,
)
from zetodos_thomas.neural.s4_runtime import (
    S4Ablation,
    S4Artifact,
    S4RuntimeBundle,
    S4RuntimeIncomplete,
    build_promoted_bundle,
    model_roots,
    sha256_file,
    verify_s4_bundle,
)
from zetodos_thomas.neural.s4_selector import (
    S4CandidateSelector,
    S4SelectorConfig,
    apply_exported_s4_selector,
    select_s4_support_and_shortlist,
)
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures, GreekToken, GreekUnit

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_V5 = REPO_ROOT / "data" / "mappings" / "model-v5"
BUNDLE_PATH = MODEL_V5 / "s4-runtime-bundle.json"
PROVENANCE_PATH = MODEL_V5 / "s4-promotion-provenance.json"


def _mini_unit(uid: str, words: list[tuple[str, str, str, str]]) -> GreekUnit:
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
    text = " ".join(word[0] for word in words)
    return GreekUnit(
        unit_id=uid,
        source_id="morphgnt-sblgnt",
        book="john",
        chapter=1,
        verse=1,
        original_text=text,
        normalized_text=text,
        tokens=toks,
    )


def _candidates(config: S4SelectorConfig) -> list[ScoredCandidate]:
    names = config.feature_names
    rows: list[ScoredCandidate] = []
    for index, text in enumerate(("ἄλφα εἶπεν", "βῆτα εἶπεν", "γάμμα εἶπεν")):
        features = {
            name: round((index + 1) * 0.01 * (feature_i + 1), 6)
            for feature_i, name in enumerate(names)
        }
        features["hard_loan_ok"] = 1.0
        rows.append(
            ScoredCandidate(
                text=text,
                source_generator="v5_beam8",
                stage="fixture",
                features=features,
            )
        )
    return rows


def test_promoted_bundle_matches_checkout() -> None:
    committed = S4RuntimeBundle.load_json(BUNDLE_PATH)
    built = build_promoted_bundle(REPO_ROOT)
    assert committed.model_dump() == built.model_dump()
    assert committed.name == "s4-promoted-v5"
    assert committed.generators == [
        "v5_beam8",
        "v4_beam",
        "v5_sense_branch",
        "v5_per_seed",
        "v5_eps_sample",
    ]
    assert len(committed.required_features) == 26
    assert committed.v4_generator.legacy_source_serialization is True
    assert committed.v4_generator.binds_legacy_inference is True
    assert BUNDLE_PATH.stat().st_size < 1024 * 1024


def test_promoted_bundle_rejects_lfs_pointer_or_verifies() -> None:
    bundle = S4RuntimeBundle.load_json(BUNDLE_PATH)
    roots = model_roots(MODEL_V5)
    try:
        report = verify_s4_bundle(bundle, roots)
    except S4RuntimeIncomplete as exc:
        message = str(exc)
        assert "Git LFS pointer" in message
        assert "forward-0.safetensors" in message
        assert "training means" not in message.casefold() or "not dropped" in message
    else:
        assert report.mode == "complete"
        assert report.one_line().startswith("complete:s4-promoted-v5")
        assert "v4_beam" in report.generators


def test_missing_selector_or_bundle_does_not_disable_s4(tmp_path: Path) -> None:
    model_dir = tmp_path / "model-v5"
    model_dir.mkdir()
    shutil.copy(MODEL_V5 / "s4-selector.json", model_dir / "s4-selector.json")
    decoder = cast(NeuralKoineDecoder, None)
    with pytest.raises(
        S4RuntimeIncomplete,
        match=re.escape("s4-runtime-bundle.json"),
    ):
        S4CandidateSelector.from_model_dir(model_dir, v5_decoder=decoder)

    (model_dir / "s4-selector.json").unlink()
    shutil.copy(BUNDLE_PATH, model_dir / "s4-runtime-bundle.json")
    with pytest.raises(S4RuntimeIncomplete, match=re.escape("s4-selector.json")):
        S4CandidateSelector.from_model_dir(model_dir, v5_decoder=decoder)


def test_incomplete_bundle_and_explicit_ablation(tmp_path: Path) -> None:
    model_dir = tmp_path / "model-v5"
    model_dir.mkdir()
    payload = {"marker": "s4"}
    artifact = model_dir / "marker.json"
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    bundle = S4RuntimeBundle(
        generators=["v5_beam8", "v4_beam"],
        required_features=["v4_fwd_n", "v4_lm_n", "bidir_lex_f1"],
        artifacts=[
            S4Artifact(
                root="model-v5",
                path="marker.json",
                role="selector",
                sha256=sha256_file(artifact),
                size=artifact.stat().st_size,
                storage="blob",
            ),
            S4Artifact(
                root="model-v5",
                path="morph-tagger-meta.json.gz",
                role="tagger",
                sha256="0" * 64,
                size=1,
                storage="blob",
            ),
        ],
    )
    roots = {
        "model-v5": model_dir,
        "model-v4": tmp_path / "model-v4",
        "model-v1": tmp_path / "model-v1",
    }
    with pytest.raises(
        S4RuntimeIncomplete,
        match=re.escape("morph-tagger-meta.json.gz"),
    ):
        verify_s4_bundle(bundle, roots)

    report = verify_s4_bundle(
        bundle,
        roots,
        ablation=S4Ablation(name="no-tagger", drop_roles=["tagger"]),
    )
    assert report.mode == "ablation"
    assert report.ablation_name == "no-tagger"
    assert report.dropped_roles == ["tagger"]
    assert "morph_tagger" in report.skipped_components
    assert report.one_line() == "ablation:no-tagger dropped=tagger"
    assert "bidir_lex_f1" in report.imputed_features

    with pytest.raises(S4RuntimeIncomplete, match="non-empty name"):
        verify_s4_bundle(
            bundle,
            roots,
            ablation=S4Ablation(name="  ", drop_roles=["tagger"]),
        )


def test_extra_tagger_shard_fails_the_manifest(tmp_path: Path) -> None:
    model_dir = tmp_path / "model-v5"
    model_dir.mkdir()
    meta = model_dir / "morph-tagger-meta.json.gz"
    weights = model_dir / "morph-tagger-w-0.json.gz"
    meta.write_bytes(b"meta")
    weights.write_bytes(b"weights")
    extra = model_dir / "morph-tagger-w-9.json.gz"
    extra.write_bytes(b"extra")
    bundle = S4RuntimeBundle(
        generators=["v5_beam8", "v4_beam"],
        required_features=["v5_fwd_geom_n"],
        artifacts=[
            S4Artifact(
                root="model-v5",
                path=meta.name,
                role="tagger",
                sha256=sha256_file(meta),
                size=meta.stat().st_size,
                storage="blob",
            ),
            S4Artifact(
                root="model-v5",
                path=weights.name,
                role="tagger",
                sha256=sha256_file(weights),
                size=weights.stat().st_size,
                storage="blob",
            ),
        ],
    )
    roots = {
        "model-v5": model_dir,
        "model-v4": tmp_path / "model-v4",
        "model-v1": tmp_path / "model-v1",
    }
    with pytest.raises(
        S4RuntimeIncomplete,
        match=re.escape("extra=['morph-tagger-w-9.json.gz']"),
    ):
        verify_s4_bundle(bundle, roots)


def test_exported_selector_matches_linear_score_and_rejects_missing_features() -> None:
    config = S4SelectorConfig.load_json(MODEL_V5 / "s4-selector.json")
    candidates = _candidates(config)
    ranked = apply_exported_s4_selector(
        candidates,
        config,
        has_v4=True,
        v5_selected_text=candidates[0].text,
    )

    def _rank_key(cand: ScoredCandidate) -> tuple[float, float, str]:
        return (
            round(score_linear_model(cand.features, config.raw_weights), 6),
            cand.features["v5_fwd_geom_n"],
            cand.text,
        )

    expected_order = sorted(candidates, key=_rank_key, reverse=True)
    assert [rec.text for rec in ranked] == [cand.text for cand in expected_order]
    assert [rec.total_score for rec in ranked] == [
        _rank_key(cand)[0] for cand in expected_order
    ]
    narrow = config.model_copy(update={"shortlist_k": 1, "support_k": 2})
    short_idxs, _support = select_s4_support_and_shortlist(
        candidates,
        generators=narrow.generators,
        shortlist_k=1,
        support_k=2,
        has_v4=True,
    )
    picked = apply_exported_s4_selector(candidates, narrow, has_v4=True)
    assert len(picked) == 1
    assert picked[0].text == candidates[short_idxs[0]].text

    broken = candidates[2].model_copy(deep=True)
    broken.features.pop("bidir_lex_f1")
    with pytest.raises(S4RuntimeIncomplete, match="bidir_lex_f1"):
        apply_exported_s4_selector(
            [broken],
            config,
            has_v4=True,
        )

    mean = config.feature_means["bidir_lex_f1"]
    imputed = apply_exported_s4_selector(
        [broken],
        config,
        has_v4=True,
        imputed={"bidir_lex_f1": mean},
    )
    assert imputed[0].features["bidir_lex_f1"] == mean

    blocked = candidates[2].model_copy(deep=True)
    blocked.features["hard_loan_ok"] = 0.0
    blocked.features["unified_mbr_utility"] = 50.0
    guarded = apply_exported_s4_selector(
        [blocked, candidates[0]],
        config,
        has_v4=True,
        enforce_hard_loans=True,
    )
    assert guarded[0].text == candidates[0].text
    assert guarded[0].features["hard_loan_ok"] == 1.0


def test_tagger_manifest_does_not_read_extra_shards(tmp_path: Path) -> None:
    units = [
        _mini_unit(
            "john.1.1",
            [
                ("εἶπεν", "λέγω", "V-", "3AAI-S--"),
                ("ὁ", "ὁ", "RA", "----NSM-"),
                ("Ἰησοῦς", "Ἰησοῦς", "N-", "----NSM-"),
            ],
        )
    ]
    tagger = KoineMorphTagger.train(units, epochs=1, jackknife_folds=2, seed=3)
    tagger.save_shards(tmp_path, max_bytes=1500)
    (tmp_path / "morph-tagger-w-99.json.gz").write_bytes(
        (tmp_path / "morph-tagger-w-0.json.gz").read_bytes()
    )
    listed = sorted(tmp_path.glob("morph-tagger-w-*.json.gz"))
    listed = [path for path in listed if path.name != "morph-tagger-w-99.json.gz"]
    reloaded = KoineMorphTagger.load_shards(tmp_path, weight_paths=listed)
    assert reloaded._weights == tagger._weights


def test_contiguous_block_cv_and_whole_passage_holdouts() -> None:
    config = S4SelectorConfig.load_json(MODEL_V5 / "s4-selector.json")
    folds = build_passage_grouped_folds(config.nt_dev_unit_ids, n_folds=5)
    assert len(folds) == 5
    john_folds = [fold for fold in folds if fold.book_chapter == "john.3"]
    luke_folds = [fold for fold in folds if fold.book_chapter == "luke.6"]
    assert len(john_folds) > 1
    assert len(luke_folds) > 1
    seen: set[str] = set()
    for fold in folds:
        assert fold.val_unit_ids
        assert not (set(fold.val_unit_ids) & set(fold.train_unit_ids))
        seen.update(fold.val_unit_ids)
    assert seen == set(config.nt_dev_unit_ids)

    holdouts = build_whole_passage_holdouts(config.nt_dev_unit_ids)
    assert [fold.book_chapter for fold in holdouts] == ["john.3", "luke.6"]
    assert len(holdouts[0].val_unit_ids) == 21
    assert len(holdouts[1].val_unit_ids) == 30
    assert not (set(holdouts[0].val_unit_ids) & set(holdouts[1].val_unit_ids))


def test_v4_generator_stays_pinned_against_pr51() -> None:
    bundle = S4RuntimeBundle.load_json(BUNDLE_PATH)
    assert V4_GENERATOR_BINDS_LEGACY_INFERENCE is True
    assert "21a6c45327217274ee9877bd1c282a52e7ce764f" in bundle.v4_generator.pr_51_head
    prepare = inspect.getsource(DiverseCandidatePooler._prepare_v4_chunk_src)
    generate = inspect.getsource(DiverseCandidatePooler.generate_v4_cross_gen)
    assert "V4_GENERATOR_BINDS_LEGACY_INFERENCE" in prepare
    assert "V4_GENERATOR_BINDS_LEGACY_INFERENCE" in generate
    decoder_source = inspect.getsource(NeuralKoineDecoder.from_model_dir)
    assert "s4-runtime-bundle.json" in decoder_source
    assert 'inf_gen == "v5" and' not in decoder_source


def test_promotion_provenance_matches_checkout() -> None:
    committed = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    built = build_promotion_provenance(REPO_ROOT)
    assert committed == built
    assert PROVENANCE_PATH.stat().st_size < 1024 * 1024
    cv = committed["cross_validation"]
    assert cv["name"] == "contiguous-block"
    assert cv["whole_passage_holdouts"]["metrics"] is None
    assert committed["live_s4"]["challenge"]["probe_count"] == 46
    assert committed["live_s4"]["challenge"]["recorded_passed"] == 43
    assert committed["live_s4"]["challenge"]["per_probe_pass_vector"] is None
    assert committed["live_s4"]["tier1"]["recorded_ordered_content_lemma_f1"] == 0.4525
    baseline = committed["live_s4"]["pr50_baseline"]
    assert baseline["nt_ordered_inflected_surface_f1"] == 0.5663
    assert baseline["nt_morph_accuracy_on_matched_lemmas"] == 0.7743
    assert baseline["nt_chrf_pp"] == 0.4976
    assert baseline["nt_bleu_4"] == 0.2863
    assert baseline["poxy_convergent_surviving_only_ordered_content_lemma_f1"] == 0.4706
    assert {row["unit_id"] for row in committed["live_s4"]["residual_diagnostics"]} == {
        "thomas.0",
        "thomas.7",
        "thomas.96",
        "thomas.111",
    }
