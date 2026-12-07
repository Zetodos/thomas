# SPDX-License-Identifier: Apache-2.0
"""Tests for the locked model-v6 zero-exposure blind evaluation split and guards."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from zetodos_thomas.cli.app import app
from zetodos_thomas.eval.challenge_suite import (
    load_locked_blind_v6_corpus,
    verify_model_v6_zero_exposure,
)
from zetodos_thomas.experiments.knn_mt.datastore import (
    DOMAIN_NT,
    DatastoreSourceExample,
    validate_datastore_example,
)
from zetodos_thomas.experiments.pbsmt.phrase_extractor import FactoredPhraseTable
from zetodos_thomas.experiments.retrieval_tm.index import BilingualRetrievalIndex
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    HoldoutValidationError,
    sha256_file,
    validate_blind_split_artifact,
)
from zetodos_thomas.ingest.ot_swete import (
    BOOK_TO_SWETE_V6,
    load_ot_swete_pairs,
    load_sahidic_ot_chapters,
    parse_swete_file,
)
from zetodos_thomas.ingest.paths import BLIND_SPLIT_V6_REL
from zetodos_thomas.schemas.holdout import (
    ApopHoldoutSpec,
    BlindEvalSplit,
    BlindSplitIntegrity,
    OTHoldoutSpec,
)
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BLIND_SPLIT_PATH = REPO_ROOT / BLIND_SPLIT_V6_REL
DOWNLOADS_DIR = REPO_ROOT / "data" / "downloads"
_HAS_LOCAL_DOWNLOADS = (
    (DOWNLOADS_DIR / "sahidic-ot" / "sahidic.ot_TT.zip").is_file()
    and (DOWNLOADS_DIR / "lxx-swete").is_dir()
    and (DOWNLOADS_DIR / "apophthegmata-patrum").is_dir()
)

_COPTIC_OR_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff\u2c80-\u2cff]")


def _sample_coptic(unit_id: str, text: str = "ⲡ ϣⲁϫⲉ") -> CopticUnit:
    toks = text.split()
    return CopticUnit(
        unit_id=unit_id,
        source_id="copsahhorner",
        book="john",
        chapter=1,
        verse=1,
        original_text=text,
        normalized_text=text,
        morphemes=[
            CopticMorpheme(group_seq=i, norm=t, lemma=t, pos="N")
            for i, t in enumerate(toks)
        ],
    )


def _sample_greek(unit_id: str, text: str) -> GreekUnit:
    toks = text.split()
    return GreekUnit(
        unit_id=unit_id,
        source_id="morphgnt-sblgnt",
        book="john",
        chapter=1,
        verse=1,
        original_text=text,
        normalized_text=text,
        tokens=[
            GreekToken(
                id=f"{unit_id}.{i}",
                unit_id=unit_id,
                seq=i,
                surface=w,
                normalized=w,
                lemma=w,
                morph=GreekMorphFeatures.from_morphgnt("N-", "----NSM-"),
            )
            for i, w in enumerate(toks)
        ],
    )


def test_committed_blind_split_v6_is_valid_and_contains_zero_raw_text() -> None:
    """Committed blind-eval-v6-v1.json validates cleanly and has zero source text."""
    assert BLIND_SPLIT_PATH.is_file()
    assert BLIND_SPLIT_PATH.stat().st_size < 100 * 1024

    split = validate_blind_split_artifact(
        BLIND_SPLIT_PATH, book_to_swete=BOOK_TO_SWETE_V6
    )
    assert split.id == "blind-eval-v6-v1"
    assert split.target_model_series == "model-v6"
    assert split.integrity.resolved_ot_unit_count >= 450
    assert split.integrity.resolved_apop_unit_count >= 500
    assert split.integrity.resolved_swete_ref_count >= 500
    assert len(split.apophthegmata_holdout.excluded_doc_ids) == 99
    assert "28.Odae.txt" in split.ot_holdout.excluded_swete_files
    assert {"Habakkuk", "Jonah", "Prayer_of_Manasses", "Ruth", "Song_of_Solomon"} <= (
        set(split.ot_holdout.whole_books)
    )

    # Zero Coptic or Greek source text anywhere in the committed JSON
    raw_text = BLIND_SPLIT_PATH.read_text(encoding="utf-8")
    assert _COPTIC_OR_GREEK_RE.search(raw_text) is None


def test_validate_blind_split_enforces_multi_recension_completeness(
    tmp_path: Path,
) -> None:
    """Holding out a multi-recension book without all Swete files must fail."""
    bad_split = BlindEvalSplit(
        id="blind-bad-daniel",
        title="Bad Daniel Split",
        purpose="Test multi-recension enforcement",
        ot_holdout=OTHoldoutSpec(
            whole_books=["Daniel"],
            excluded_swete_files=["56.Daniel_translatio_Graeca.txt"],
        ),
        apophthegmata_holdout=ApopHoldoutSpec(),
        integrity=BlindSplitIntegrity(
            resolved_ot_unit_count=1,
            resolved_apop_unit_count=0,
            resolved_swete_ref_count=1,
            ot_unit_ids_sha256="a" * 64,
            apop_unit_ids_sha256="b" * 64,
            swete_refs_sha256="c" * 64,
            blocked_greek_5grams_sha256="d" * 64,
            blocked_coptic_bound_5grams_sha256="e" * 64,
        ),
    )
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_split.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(HoldoutValidationError, match=r"57\.Daniel_Theodotionis_versio"):
        validate_blind_split_artifact(bad_path, book_to_swete=BOOK_TO_SWETE_V6)


def test_verify_model_v6_zero_exposure_checks_hash_and_forbids_legacy_aux(
    tmp_path: Path,
) -> None:
    """verify_model_v6_zero_exposure passes clean provenance and rejects tampering."""
    expected_sha = sha256_file(BLIND_SPLIT_PATH)
    model_dir = tmp_path / "model-v6"
    model_dir.mkdir()
    clean_prov = {
        "schema_version": "1",
        "model_id": "model-v6",
        "blind_split_id": "blind-eval-v6-v1",
        "blind_split_sha256": expected_sha,
        "nt_train_unit_count": 7740,
        "ot_train_unit_count": 17800,
        "excluded_holdout_count": 41,
        "excluded_dev_count": 51,
        "excluded_blind_ot_book_count": 5,
        "excluded_blind_apop_doc_count": 99,
        "extra": {"self_contained": True},
    }
    prov_path = model_dir / "training-provenance.json"
    prov_path.write_text(json.dumps(clean_prov), encoding="utf-8")
    res = verify_model_v6_zero_exposure(model_dir, repo_root=REPO_ROOT)
    assert res["self_contained_verified"] is True
    assert res["blind_split_sha256"] == expected_sha

    # Tampered blind_split_sha256 must fail
    tampered = dict(clean_prov, blind_split_sha256="0" * 64)
    prov_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(HoldoutValidationError, match="blind_split_sha256"):
        verify_model_v6_zero_exposure(model_dir, repo_root=REPO_ROOT)

    # Linking legacy v4_aux_dir in provenance or manifest must fail
    legacy_prov = dict(clean_prov, extra={"v4_aux_dir": "../model-v4"})
    prov_path.write_text(json.dumps(legacy_prov), encoding="utf-8")
    with pytest.raises(HoldoutValidationError, match="v4_aux_dir"):
        verify_model_v6_zero_exposure(model_dir, repo_root=REPO_ROOT)

    prov_path.write_text(json.dumps(clean_prov), encoding="utf-8")
    (model_dir / "s4-runtime-manifest.json").write_text(
        json.dumps({"v1_aux_dir": "../model-v1"}), encoding="utf-8"
    )
    with pytest.raises(HoldoutValidationError, match="v1_aux_dir"):
        verify_model_v6_zero_exposure(model_dir, repo_root=REPO_ROOT)


def test_experiment_builders_enforce_blind_policy_refusals() -> None:
    """Retrieval TM, kNN datastore, and PBSMT refuse blind-policy violations."""
    policy = BlindExclusionPolicy(
        split_id="synthetic-blind",
        excluded_ot_books=frozenset({"Ruth"}),
        blocked_greek_5grams=frozenset({"εν αρχη ην ο λογοσ"}),
    )
    c_clean = _sample_coptic("john.1.1")
    g_blocked = _sample_greek("john.1.1", "ἐν ἀρχῇ ἦν ὁ λόγος")

    # 1. BilingualRetrievalIndex refuses blocked Greek 5-gram in NT or patristics
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(c_clean, g_blocked)],
            ot_pairs=[],
            blind_policy=policy,
            precomputed_alignments=[[(0, 0)]],
        )
    with pytest.raises(HoldoutValidationError):
        BilingualRetrievalIndex.build_from_bitext(
            nt_pairs=[(_sample_coptic("john.1.2"), _sample_greek("john.1.2", "λόγος"))],
            ot_pairs=[],
            extra_greek_sentences=[("af.1", "apostolic-fathers", "ἐν ἀρχῇ ἦν ὁ λόγος")],
            blind_policy=policy,
            precomputed_alignments=[[(0, 0)]],
        )

    # 2. kNN datastore validator refuses blocked Greek 5-gram and held-out OT book
    ex_bad_g = DatastoreSourceExample(
        unit_id="john.1.1",
        source_id="morphgnt-sblgnt",
        domain_id=DOMAIN_NT,
        domain_tag="<DOM_NT>",
        is_synoptic=False,
        morphemes=tuple(c_clean.morphemes),
        greek_target="ἐν ἀρχῇ ἦν ὁ λόγος",
    )
    with pytest.raises(HoldoutValidationError):
        validate_datastore_example(ex_bad_g, blind_policy=policy)

    ex_bad_ot = DatastoreSourceExample(
        unit_id="ot.Ruth.1.1",
        source_id="scriptorium-sahidic-ot",
        domain_id=DOMAIN_NT,
        domain_tag="<DOM_OT>",
        is_synoptic=False,
        morphemes=tuple(c_clean.morphemes),
        greek_target="καὶ ἐγένετο",
    )
    with pytest.raises(HoldoutValidationError):
        validate_datastore_example(ex_bad_ot, blind_policy=policy)

    # 3. FactoredPhraseTable refuses blocked Greek 5-gram
    with pytest.raises(HoldoutValidationError):
        FactoredPhraseTable.build_from_bitext(
            nt_pairs=[(c_clean, g_blocked)],
            ot_pairs=[],
            blind_policy=policy,
            precomputed_alignments=[[(0, 0)]],
        )


def test_build_v6_cli_refuses_missing_blind_split(tmp_path: Path) -> None:
    """``thomas model build-v6`` must exit non-zero when --blind-split is missing."""
    runner = CliRunner()
    missing = tmp_path / "missing-blind-split.json"
    result = runner.invoke(
        app,
        [
            "model",
            "build-v6",
            "--blind-split",
            str(missing),
            "--out-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1
    assert "missing locked blind split" in result.output


@pytest.mark.skipif(not _HAS_LOCAL_DOWNLOADS, reason="Local pinned downloads absent")
def test_local_blind_v6_end_to_end_zero_exposure_across_corpora() -> None:
    """Verify cryptographic digests & 0-overlap across OT, Swete, and Apophthegmata."""
    policy = resolve_blind_exclusion_policy(
        BLIND_SPLIT_PATH, downloads_dir=DOWNLOADS_DIR, verify_integrity=True
    )
    assert len(policy.excluded_ot_books) == 5
    assert len(policy.excluded_apop_doc_ids) == 99
    assert len(policy.blocked_greek_5grams) > 5000
    assert len(policy.blocked_coptic_bound_5grams) > 5000

    # 1. Locked paired OT blind corpus loads cleanly across all 4 genres & 9 books
    blind_items = load_locked_blind_v6_corpus(REPO_ROOT)
    assert len(blind_items) >= 450
    assert {it.genre for it in blind_items} == {
        "liturgical",
        "narrative",
        "prophetic",
        "wisdom",
    }
    assert len({it.book for it in blind_items}) == 9

    # 2. Filtered Sahidic OT has ZERO held-out books, chapters, or Coptic n-grams
    ot_zip = DOWNLOADS_DIR / "sahidic-ot" / "sahidic.ot_TT.zip"
    filtered_ot = load_sahidic_ot_chapters(
        ot_zip, include_unmapped=True, blind_policy=policy
    )
    assert not (set(filtered_ot) & policy.excluded_ot_books)
    for book, verses in filtered_ot.items():
        for (ch, _vs), unit in verses.items():
            assert not policy.is_excluded_ot_chapter(book, ch)
            assert not policy.should_exclude_coptic_unit(unit)

    # 3. Filtered OT x Swete pairs have ZERO overlap on Coptic or Greek side
    swete_dir = DOWNLOADS_DIR / "lxx-swete"
    filtered_pairs = load_ot_swete_pairs(
        tt_zip=ot_zip,
        swete_dir=swete_dir,
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=policy,
    )
    assert len(filtered_pairs) > 17000
    for c_u, g_u in filtered_pairs:
        assert not policy.should_exclude_coptic_unit(c_u)
        assert not policy.should_exclude_greek_text(
            g_u.normalized_text, unit_id=g_u.unit_id
        )

    # 4. Filtered Swete monolingual files have ZERO held-out files/refs/5-grams
    sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    for txt_path in sorted(sw_data.glob("*.txt")):
        parsed = parse_swete_file(txt_path, v6_hygiene=True, blind_policy=policy)
        if txt_path.name in policy.excluded_swete_files:
            assert not parsed
            continue
        for (ch, vs), words in parsed.items():
            assert not policy.is_excluded_swete_ref(txt_path.name, ch, vs)
            assert not policy.has_blocked_greek_overlap(" ".join(words))

    # 5. Filtered Apophthegmata excludes ALL 99 Greek-parallel docs & keeps non-parallel
    ap_units = load_apophthegmata_corpus(
        DOWNLOADS_DIR / "apophthegmata-patrum", blind_policy=policy
    )
    assert len(ap_units) > 50
    for ap_u in ap_units:
        assert not policy.should_exclude_coptic_unit(ap_u.coptic)
