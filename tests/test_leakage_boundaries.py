# SPDX-License-Identifier: Apache-2.0
"""Strict AST, runtime refusal, checksum, and provenance zero-leakage checks."""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from zetodos_thomas.eval.benchmark import strip_greek_diacritics
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import (
    SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS,
    BlindExclusionPolicy,
    HoldoutValidationError,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
    sha256_or_lfs_oid,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.paths import (
    resolve_fragments_corpus_path,
    resolve_thomas_path,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "python" / "zetodos_thomas"
SPLIT_PATH = REPO_ROOT / "data" / "training" / "splits" / "nt-split-v1.json"
FRAGMENT_CLAUSE_MAP_PATH = REPO_ROOT / "data" / "evidence" / "fragment-clause-map.json"

# Generic Gospel speech-introduction 5-gram (not saying body) allowed in NT train
GENERIC_NARRATIVE_5GRAMS = frozenset({"λεγουσιν αυτω οι μαθηται αυτου"})

# Training & model packages that must NEVER touch fragment witnesses or eval
SEALED_MODEL_PACKAGES = ("coptic", "greek", "lexicon", "morphology", "mt")
# Training packages that must additionally never reference Dilley Thomas sources
THOMAS_BLIND_PACKAGES = ("coptic", "mt")
FORBIDDEN_FRAG_IMPORTS = frozenset(
    {"dclp_fragments", "fragments", "fragment_clause_map", "eval"}
)
FORBIDDEN_PATH_LITERALS = (
    "greek-thomas-fragments",
    "fragment-clause-map",
    "dclp/",
)
FORBIDDEN_GATED_LITERALS = (
    "sahidica",
    "ntaeg",
    "bohairica",
    "ud_coptic",
    "coptic_scriptorium_mark",
    "byt5",
    "mt5",
    "glot500",
    "copticmt",
)
FORBIDDEN_THOMAS_LITERALS = ("dilley-thomas", "thomas_gospel")
# Hardcoded Thomas/P.Oxy. lookup tables permanently banned from the codebase
BANNED_CURATED_SYMBOLS = (
    "_CURATED_IDIOMS",
    "_KNOWN_VERB_OBJECT_CASES",
    "_PROPER_AND_COMPOUND_FALLBACKS",
    "_POXY_LEX_STEM_FALLBACK",
)


def _imported_modules(tree: ast.AST) -> Iterator[str]:
    """Yield dotted import targets, including names in ``from pkg import name``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield from (f"{node.module or ''}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize(
    ("statement", "forbidden"),
    [
        ("import zetodos_thomas.eval.benchmark", True),
        ("from zetodos_thomas.eval.benchmark import x", True),
        ("from zetodos_thomas.ingest import fragments", True),
        ("from zetodos_thomas import eval", True),
        ("from .. import eval as e", True),
        ("from zetodos_thomas.ingest import morphgnt", False),
    ],
)
def test_import_scan_catches_every_import_form(statement: str, forbidden: bool) -> None:
    parts = {
        p for mod in _imported_modules(ast.parse(statement)) for p in mod.split(".")
    }
    assert bool(parts & FORBIDDEN_FRAG_IMPORTS) is forbidden


def test_model_packages_never_import_fragments_or_eval() -> None:
    """AST scan ensuring coptic/greek/lexicon/morphology/mt stay sealed."""
    for pkg in SEALED_MODEL_PACKAGES:
        pkg_dir = PKG_ROOT / pkg
        assert pkg_dir.is_dir(), f"expected sealed package dir {pkg_dir}"
        for py_file in pkg_dir.rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            for module in _imported_modules(ast.parse(src, filename=str(py_file))):
                bad = FORBIDDEN_FRAG_IMPORTS & set(module.split("."))
                assert not bad, f"{py_file} imports forbidden module {module!r}"
            low = src.lower()
            literals = FORBIDDEN_PATH_LITERALS + FORBIDDEN_GATED_LITERALS
            if pkg in THOMAS_BLIND_PACKAGES:
                literals += FORBIDDEN_THOMAS_LITERALS
            for lit in literals:
                assert lit not in low, f"{py_file} references forbidden {lit!r}"


def test_no_banned_curated_thomas_or_poxy_tables() -> None:
    """Ensure hardcoded idiom/loanword/eval fallback dicts stay permanently deleted."""
    for py_file in PKG_ROOT.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for sym in BANNED_CURATED_SYMBOLS:
            assert sym not in src, f"banned hardcoded table {sym} found in {py_file}"


def test_clean_nt_train_retains_canonical_nt_and_supports_synoptic_ablation() -> None:
    split = load_nt_split(SPLIT_PATH)
    default_train = clean_nt_train_ids(split)
    assert len(default_train) == 7782
    for uid in (
        "matthew.7.5",
        "john.8.51",
        "luke.4.24",
        "luke.8.17",
        "matthew.6.25",
        "matthew.23.13",
    ):
        assert uid in SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS
        assert uid in default_train

    ablated_train = clean_nt_train_ids(split, exclude_synoptic_thomas=True)
    assert len(SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS) >= 50
    assert not (ablated_train & SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS)
    assert len(ablated_train) == len(default_train) - len(
        SYNOPTIC_THOMAS_PARALLEL_EXCLUSIONS
    )


def test_runtime_refusal_of_thomas_poxy_and_excluded_units() -> None:
    """Training guards must reject Thomas, P.Oxy., and holdout units at runtime."""
    for bad_uid, bad_src in (
        ("thomas.1", "dilley-thomas"),
        ("poxy-654-dclp.1", "poxy-654-dclp"),
        ("matthew.13.31", "morphgnt-sblgnt"),
        ("john.1.1", "dilley-thomas-v6.2.0"),
    ):
        with pytest.raises(HoldoutValidationError):
            assert_clean_training_unit(
                bad_uid,
                source_id=bad_src,
                excluded_ids={"matthew.13.31"},
            )


def test_real_thomas_and_fragment_corpora_refused_at_runtime() -> None:
    """Read actual Dilley Thomas & P.Oxy. corpora and verify runtime refusal."""
    thomas = load_thomas_corpus(resolve_thomas_path(REPO_ROOT))
    assert len(thomas.units) == 115
    for unit in thomas.units:
        with pytest.raises(HoldoutValidationError):
            assert_clean_training_unit(unit.unit_id, source_id=unit.source_id)

    frags = load_fragment_corpus(resolve_fragments_corpus_path(REPO_ROOT))
    assert len(frags.transcriptions) == 3
    for tx in frags.transcriptions:
        with pytest.raises(HoldoutValidationError):
            assert_clean_training_unit(tx.id, source_id=tx.source_id)


def _poxy_surviving_5grams() -> set[str]:
    frags = load_fragment_corpus(resolve_fragments_corpus_path(REPO_ROOT))
    frag_by_id = {tx.id: tx for tx in frags.transcriptions}
    cmap = FragmentClauseMap.model_validate(
        json.loads(FRAGMENT_CLAUSE_MAP_PATH.read_text(encoding="utf-8"))
    )

    poxy_5grams: set[str] = set()
    for span in cmap.spans:
        tx = frag_by_id[span.transcription_id]
        run: list[str] = []
        for w in tx.words[span.frag_word_start : span.frag_word_end]:
            if (
                w.surviving_text.strip()
                and not w.is_truncated
                and not w.restored_text.strip()
                and not w.is_abbreviation
            ):
                norm = strip_greek_diacritics(w.surviving_text)
                if norm:
                    run.append(norm)
                    if len(run) >= 5:
                        poxy_5grams.add(" ".join(run[-5:]))
                    continue
            run.clear()
    return poxy_5grams


def test_fragment_corpus_yields_enough_surviving_5grams_to_scan() -> None:
    assert len(_poxy_surviving_5grams()) >= 50


@pytest.mark.corpus
def test_poxy_surviving_5grams_absent_from_clean_nt_train(morphgnt_dir: Path) -> None:
    """Verify no saying-body P.Oxy. unrestored 5-gram appears in clean NT train."""
    poxy_5grams = _poxy_surviving_5grams()
    split = load_nt_split(SPLIT_PATH)
    clean_ids = clean_nt_train_ids(split, exclude_synoptic_thomas=True)
    morphgnt = load_morphgnt_nt(morphgnt_dir)

    overlaps: list[tuple[str, str]] = []
    for uid in sorted(clean_ids):
        unit = morphgnt.get(uid)
        if unit is None:
            continue
        toks = [n for t in unit.tokens if (n := strip_greek_diacritics(t.surface))]
        for i in range(max(0, len(toks) - 4)):
            ng = " ".join(toks[i : i + 5])
            if ng in poxy_5grams and ng not in GENERIC_NARRATIVE_5GRAMS:
                overlaps.append((uid, ng))
    assert not overlaps, f"Unexpected P.Oxy. 5-gram overlap in clean NT: {overlaps}"


def test_digest_detects_tampering_and_reads_lfs_pointers(tmp_path: Path) -> None:
    """Mutating a provenance-tracked file breaks its digest; LFS pointers match."""
    sample = tmp_path / "artifact.json"
    sample.write_text('{"id":"v2"}\n', encoding="utf-8")
    digest = sha256_or_lfs_oid(sample)
    sample.write_text('{"id":"tampered"}\n', encoding="utf-8")
    assert sha256_or_lfs_oid(sample) != digest
    sample.write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize 12\n",
        encoding="utf-8",
    )
    assert sha256_or_lfs_oid(sample) == digest


def test_blind_policy_refused_in_core_training_guards() -> None:
    """Locked BlindExclusionPolicy blocks held-out OT books, chapters, and AP docs."""
    policy = BlindExclusionPolicy(
        split_id="blind-eval-v6-v1",
        excluded_ot_books=frozenset({"Ruth"}),
        excluded_ot_chapter_ranges=(("Proverbs", 30, 31),),
        excluded_apop_doc_ids=frozenset({"AP.001.syncletica"}),
    )
    for blocked_uid, src_id in (
        ("ot.Ruth.1.1", "scriptorium-sahidic-ot"),
        ("ot.Proverbs.30.1", "scriptorium-sahidic-ot"),
        ("ap.AP.001.syncletica.1.1", "scriptorium-apophthegmata"),
    ):
        with pytest.raises(HoldoutValidationError):
            assert_clean_training_unit(
                blocked_uid, source_id=src_id, blind_policy=policy
            )

    assert_clean_training_unit(
        "ot.Proverbs.29.1", source_id="scriptorium-sahidic-ot", blind_policy=policy
    )
    # A policy without n-gram indexes blocks by id only
    assert not policy.has_blocked_greek_overlap("λόγοι Ἀγοὺρ υἱοῦ Ἰακὲ ἀνδρός")
