# SPDX-License-Identifier: Apache-2.0
"""Tests for source manifests, MorphGNT ingest, path resolution, and CLI checks."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from zetodos_thomas.cli.app import app
from zetodos_thomas.ingest.dilley_thomas import TT_TAG_URL
from zetodos_thomas.ingest.download import (
    DownloadError,
    verify_checksum,
)
from zetodos_thomas.ingest.manifests import (
    load_manifest,
    validate_default_manifests,
    validate_manifests_dir,
)
from zetodos_thomas.ingest.morphgnt import MORPHGNT_BOOKS, load_morphgnt_nt
from zetodos_thomas.ingest.normalize import normalize_coptic, normalize_greek
from zetodos_thomas.ingest.paths import (
    find_repo_root,
    resolve_evidence_pilot_path,
    resolve_fragments_corpus_path,
    resolve_manifests_dir,
    resolve_thomas_path,
)
from zetodos_thomas.ingest.verify_inputs import verify_downloaded_sources
from zetodos_thomas.schemas.source import (
    GATED_DEFAULT_SOURCE_IDS,
    AvailabilityMode,
    SourceManifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
THOMAS_PATH = REPO_ROOT / "data" / "sources" / "thomas" / "dilley-thomas-v6.2.0.json"
FRAGMENTS_PATH = (
    REPO_ROOT / "data" / "sources" / "fragments" / "greek-thomas-fragments.json"
)
EVIDENCE_PATH = REPO_ROOT / "data" / "evidence" / "pilot" / "thomas-7-17-30-77.json"


def test_normalize_coptic_strips_overlines() -> None:
    original = "ϩⲛ̅ⲧⲉϩⲟⲩⲉ͡ⲓⲧⲉ ⲛ̅ϭⲓⲡϣⲁϫⲉ"
    normalized = normalize_coptic(original)
    assert "̅" not in normalized
    assert "͡" not in normalized
    assert "ϩⲛⲧⲉϩⲟⲩⲉⲓⲧⲉ" in normalized
    assert normalize_greek("  εν   αρχη  ") == "εν αρχη"


def test_committed_manifests_validate() -> None:
    manifests = validate_manifests_dir(MANIFESTS_DIR)
    ids = {m.id for m in manifests}
    assert ids == {
        "apostolic-fathers",
        "bowphs-greta",
        "bowphs-philta",
        "ccl-ddglc-tei",
        "copsahhorner",
        "dclp-poxy-1",
        "dclp-poxy-654",
        "dclp-poxy-655",
        "dilley-thomas",
        "first1k-koine-prose",
        "morphgnt-sblgnt",
        "scriptorium-apophthegmata",
        "scriptorium-sahidic-lit",
        "scriptorium-sahidic-ot",
        "strongs-greek",
        "swete-lxx",
    }
    assert ids.isdisjoint(GATED_DEFAULT_SOURCE_IDS)

    horner = load_manifest(MANIFESTS_DIR / "copsahhorner.json")
    assert horner.mode is AvailabilityMode.SETUP_DOWNLOAD
    assert horner.checksum.startswith("sha256:")
    assert horner.counterpart_source_id == "morphgnt-sblgnt"

    mg = load_manifest(MANIFESTS_DIR / "morphgnt-sblgnt.json")
    assert mg.counterpart_source_id == "copsahhorner"
    assert mg.spdx_or_custom == "CC-BY-SA-3.0"

    dilley = load_manifest(MANIFESTS_DIR / "dilley-thomas.json")
    assert dilley.mode is AvailabilityMode.SETUP_DOWNLOAD
    assert dilley.spdx_or_custom == "CC-BY-4.0"
    assert dilley.checksum.startswith("sha256:")
    assert dilley.url == TT_TAG_URL
    assert "Dilley" in dilley.attribution or "Dilley" in dilley.title


def test_wheel_force_includes_committed_manifests() -> None:
    """An installed wheel must ship every committed source manifest."""
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    force = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    missing = [
        path.name
        for path in sorted(MANIFESTS_DIR.glob("*.json"))
        if force.get(f"data/manifests/{path.name}")
        != f"zetodos_thomas/data/manifests/{path.name}"
    ]
    assert missing == []


def test_gated_source_rejected_in_default_set() -> None:
    good = SourceManifest(
        id="copsahhorner",
        title="t",
        version="1.5",
        url="https://example.invalid/horner",
        spdx_or_custom="custom:Public-Domain",
        attribution="Horner",
        mode=AvailabilityMode.SETUP_DOWNLOAD,
        checksum="sha256:" + ("a" * 64),
    )
    bad = SourceManifest(
        id="sahidica",
        title="Wells",
        version="1",
        url="https://example.invalid/sahidica",
        spdx_or_custom="custom:Wells",
        attribution="Wells",
        mode=AvailabilityMode.MANUAL_IMPORT,
        checksum="sha256:" + ("b" * 64),
        gate="JAK-14",
    )
    problems = validate_default_manifests([good, bad])
    assert any("sahidica" in p for p in problems)


def test_empty_checksum_rejected() -> None:
    problems = validate_default_manifests(
        [
            SourceManifest(
                id="morphgnt-sblgnt",
                title="MorphGNT",
                version="1",
                url="https://example.invalid/morphgnt",
                spdx_or_custom="CC-BY-SA-3.0",
                attribution="MorphGNT",
                mode=AvailabilityMode.SETUP_DOWNLOAD,
                checksum="",
            )
        ]
    )
    assert any("checksum" in p for p in problems)


@pytest.mark.corpus
def test_morphgnt_nt_loads_all_27_books(morphgnt_dir: Path) -> None:
    assert len(MORPHGNT_BOOKS) == 27
    units = load_morphgnt_nt(morphgnt_dir)
    assert len(units) > 7900
    john1_1 = units["john.1.1"]
    assert john1_1.tokens[0].lemma == "ἐν"
    assert john1_1.tokens[0].morph.pos == "P-"
    assert any(t.lemma == "λόγος" and t.morph.case == "N" for t in john1_1.tokens)


@pytest.mark.parametrize("extra_args", [[], ["--repo-root", str(REPO_ROOT)]])
def test_cli_sources_validate(extra_args: list[str]) -> None:
    result = CliRunner().invoke(app, ["sources", "validate", *extra_args])
    assert result.exit_code == 0, result.output
    for expected in (
        "copsahhorner",
        "morphgnt-sblgnt",
        "scriptorium-sahidic-ot",
        "swete-lxx",
        "dilley-thomas",
        "dclp-poxy-1",
        "thomas.0..thomas.114",
        "token-complete",
        "Sahidica",
        "OK: fragments",
        "OK: evidence pilot thomas-pilot-evidence-7-17-30-77-v1",
        "split horner-morphgnt-nt-split-v1",
        "omissions=11",
        "blind split blind-eval-v6-v1",
    ):
        assert expected in result.output


def test_cli_help_lists_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "thomas" in result.stdout.lower()
    assert "setup" in result.stdout
    assert "sources" in result.stdout


def test_find_repo_root_from_tests() -> None:
    assert find_repo_root(Path(__file__)) == REPO_ROOT


def test_verify_checksum(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    verify_checksum(
        path,
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    with pytest.raises(DownloadError, match="checksum mismatch"):
        verify_checksum(path, "sha256:" + "0" * 64)


def test_resolve_paths_prefer_checkout() -> None:
    assert resolve_manifests_dir(REPO_ROOT) == MANIFESTS_DIR
    assert resolve_thomas_path(REPO_ROOT) == THOMAS_PATH
    assert resolve_fragments_corpus_path(REPO_ROOT) == FRAGMENTS_PATH
    assert resolve_evidence_pilot_path(REPO_ROOT) == EVIDENCE_PATH


def test_verify_downloaded_sources_rejects_missing_dir(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for p in MANIFESTS_DIR.glob("*.json"):
        manifests.joinpath(p.name).write_text(
            p.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    with pytest.raises(DownloadError, match="missing"):
        verify_downloaded_sources(
            manifests_dir=manifests,
            downloads_dir=downloads,
        )
