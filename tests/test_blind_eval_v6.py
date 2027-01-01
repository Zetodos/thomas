# SPDX-License-Identifier: Apache-2.0
"""Tests for the locked model-v6 zero-exposure blind evaluation split and guards."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pytest

from zetodos_thomas.eval.challenge_suite import (
    load_locked_blind_v6_corpus,
    verify_model_v6_zero_exposure,
)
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
    OTChapterRange,
    OTHoldoutSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BLIND_SPLIT_PATH = REPO_ROOT / BLIND_SPLIT_V6_REL

_COPTIC_OR_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff\u2c80-\u2cff]")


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


def _tt(words: str) -> str:
    """One-verse SCRIPTORIUM ``.tt`` document with one bound group per word."""
    groups = "\n".join(
        f'<orig_group orig_group="{w}">\n'
        f'<norm xml:id="u{i}" pos="N" lemma="{w}" norm="{w}">\n</norm>\n</orig_group>'
        for i, w in enumerate(words.split())
    )
    return f'<verse_n verse_n="1">\n{groups}\n</verse_n>\n'


def _digest(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def test_resolved_policy_blocks_held_out_text_and_detects_corpus_drift(
    tmp_path: Path,
) -> None:
    """Synthetic end-to-end: resolve, leak-screen every corpus, reject tampering."""
    ruth = "ⲁⲥϣⲱⲡⲉ ϩⲛⲛⲉϩⲟⲟⲩ ⲛⲛⲉⲕⲣⲓⲧⲏⲥ ⲁⲩϩⲉⲃⲱⲱⲛ ϣⲱⲡⲉ"
    zip_path = tmp_path / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_data = tmp_path / "lxx-swete" / "data"
    ap_dir = tmp_path / "apophthegmata-patrum"
    for directory in (zip_path.parent, swete_data, ap_dir):
        directory.mkdir(parents=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("08_Ruth_01.tt", _tt(ruth))
        zf.writestr("20_Proverbs_01.tt", _tt("ⲙⲡⲁⲣϩⲟⲓⲙⲓⲁ ⲛⲥⲟⲗⲟⲙⲱⲛ"))
        zf.writestr("20_Proverbs_30.tt", _tt("ⲛⲁϣⲁϫⲉ ⲡⲁϣⲏⲣⲉ"))
        # Not held out itself, but quotes the held-out Ruth verse
        zf.writestr("01_Genesis_01.tt", _tt(f"ⲁⲩⲱ {ruth}"))
    ruth_swete = swete_data / "10.Ruth.txt"
    ruth_words = "καὶ ἐγένετο ἐν τῷ κρίνειν".split()
    ruth_swete.write_text(
        "".join(f"10.1.1 {w}\n" for w in ruth_words), encoding="utf-8"
    )
    (swete_data / "29.Proverbia.txt").write_text(
        "29.1.1 παροιμίαι\n29.24.24 τοὺς\n29.24.24 λόγους\n",
        encoding="utf-8",
    )
    (ap_dir / "AP.001.held.tt").write_text(_tt("ⲁϥϫⲟⲟⲥ ⲛϭⲓⲁⲡⲁ"), encoding="utf-8")
    (ap_dir / "AP.002.free.tt").write_text(_tt("ⲁϥⲟⲩⲱϣⲃ ⲛϭⲓⲡϩⲗⲗⲟ"), encoding="utf-8")

    split_path = tmp_path / "split.json"

    def resolve(
        integrity: BlindSplitIntegrity, *, verify: bool
    ) -> BlindExclusionPolicy:
        split = BlindEvalSplit(
            id="blind-synthetic",
            title="Synthetic split",
            purpose="Test policy resolution",
            ot_holdout=OTHoldoutSpec(
                whole_books=["Ruth"],
                chapter_ranges=[
                    OTChapterRange(book="Proverbs", chapter_start=30, chapter_end=30)
                ],
                excluded_swete_files=["10.Ruth.txt"],
            ),
            apophthegmata_holdout=ApopHoldoutSpec(excluded_doc_ids=["AP.001.held"]),
            integrity=integrity,
        )
        split_path.write_text(split.model_dump_json(), encoding="utf-8")
        return resolve_blind_exclusion_policy(
            split_path, downloads_dir=tmp_path, verify_integrity=verify
        )

    unlocked = BlindSplitIntegrity(
        resolved_ot_unit_count=2,
        resolved_apop_unit_count=1,
        resolved_swete_ref_count=2,
        ot_unit_ids_sha256=_digest(["ot.Ruth.1.1", "ot.Proverbs.30.1"]),
        apop_unit_ids_sha256="0" * 64,
        swete_refs_sha256=_digest(["10.Ruth.txt:1.1", "29.Proverbia.txt:24.24"]),
        blocked_greek_5grams_sha256=_digest(["και εγενετο εν τω κρινειν"]),
        blocked_coptic_bound_5grams_sha256="0" * 64,
    )
    draft = resolve(unlocked, verify=False)
    apop_ids = [u for u in draft.excluded_unit_ids if not u.startswith("ot.")]
    assert len(apop_ids) == 1
    locked = unlocked.model_copy(
        update={
            "apop_unit_ids_sha256": _digest(apop_ids),
            "blocked_coptic_bound_5grams_sha256": _digest(
                draft.blocked_coptic_bound_5grams
            ),
        }
    )
    policy = resolve(locked, verify=True)

    ot = load_sahidic_ot_chapters(zip_path, include_unmapped=True, blind_policy=policy)
    kept = {unit.unit_id for verses in ot.values() for unit in verses.values()}
    assert kept == {"ot.Proverbs.1.1"}
    assert parse_swete_file(ruth_swete, v6_hygiene=True, blind_policy=policy) == {}
    ap_units = load_apophthegmata_corpus(ap_dir, blind_policy=policy)
    assert len(ap_units) == 1
    assert "AP.002.free" in ap_units[0].coptic.unit_id

    ruth_swete.write_text(
        ruth_swete.read_text(encoding="utf-8").replace("κρίνειν", "κρίνων"),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutValidationError, match="blocked_greek_5grams_sha256"):
        resolve(locked, verify=True)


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


@pytest.mark.corpus
def test_local_blind_v6_end_to_end_zero_exposure_across_corpora(
    ot_zip: Path,
    swete_dir: Path,
    apophthegmata_dir: Path,
    blind_policy_v6: BlindExclusionPolicy,
) -> None:
    """Verify cryptographic digests & 0-overlap across OT, Swete, and Apophthegmata."""
    policy = blind_policy_v6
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
    filtered_ot = load_sahidic_ot_chapters(
        ot_zip, include_unmapped=True, blind_policy=policy
    )
    assert not (set(filtered_ot) & policy.excluded_ot_books)
    for book, verses in filtered_ot.items():
        for (ch, _vs), unit in verses.items():
            assert not policy.is_excluded_ot_chapter(book, ch)
            assert not policy.should_exclude_coptic_unit(unit)

    # 3. Filtered OT x Swete pairs have ZERO overlap on Coptic or Greek side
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
    # Neighbours of the transposed Proverbs 30-31 / Wisdom 7-9 blocks survive
    filtered_ids = {c_u.unit_id for c_u, _ in filtered_pairs}
    assert {"ot.Proverbs.24.23", "ot.Wisdom.11.7"} <= filtered_ids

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
    ap_units = load_apophthegmata_corpus(apophthegmata_dir, blind_policy=policy)
    assert len(ap_units) > 50
    for ap_u in ap_units:
        assert not policy.should_exclude_coptic_unit(ap_u.coptic)
