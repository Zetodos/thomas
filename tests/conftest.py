# SPDX-License-Identifier: Apache-2.0
"""Session-scoped real-corpus fixtures shared by ``@pytest.mark.corpus`` tests.

Real corpora live in the gitignored ``data/downloads``; every fixture here skips
when its files are absent. Treat the loaded objects as read-only.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import pytest

from zetodos_thomas.ingest import ot_swete
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy, load_manifest_sha256
from zetodos_thomas.ingest.paths import BLIND_SPLIT_V6_REL
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit

REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS_DIR = REPO_ROOT / "data" / "downloads"

OtSwetePairs = list[tuple[CopticUnit, GreekUnit]]


def _require(*parts: str) -> Path:
    path = DOWNLOADS_DIR.joinpath(*parts)
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not downloaded")
    return path


@pytest.fixture(scope="session")
def _ot_chapters_parsed_once() -> Iterator[None]:
    """Memoize the pure chapter parser: it dominates every Sahidic OT load."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            ot_swete,
            "parse_ot_chapter_tt",
            lru_cache(maxsize=None)(ot_swete.parse_ot_chapter_tt),
        )
        yield


@pytest.fixture(scope="session")
def ot_zip(_ot_chapters_parsed_once: None) -> Path:
    return _require("sahidic-ot", "sahidic.ot_TT.zip")


@pytest.fixture(scope="session")
def swete_dir() -> Path:
    return _require("lxx-swete")


@pytest.fixture(scope="session")
def apophthegmata_dir() -> Path:
    return _require("apophthegmata-patrum")


@pytest.fixture(scope="session")
def morphgnt_dir() -> Path:
    return _require("morphgnt-sblgnt")


@pytest.fixture(scope="session")
def ccl_xml() -> Path:
    return _require("ccl-ddglc", "Comprehensive_Coptic_Lexicon-v1.2-2020.xml")


@pytest.fixture(scope="session")
def strongs_xml() -> Path:
    return _require("strongs-greek", "strongsgreek.xml")


@pytest.fixture(scope="session")
def ccl_lexicon(ccl_xml: Path) -> CclLexicon:
    manifest = REPO_ROOT / "data" / "manifests" / "ccl-ddglc-tei.json"
    return CclLexicon.from_tei_xml(
        ccl_xml, expected_sha256=load_manifest_sha256(manifest)
    )


@pytest.fixture(scope="session")
def ot_pairs_unrecovered(ot_zip: Path, swete_dir: Path) -> OtSwetePairs:
    return ot_swete.load_ot_swete_pairs(ot_zip, swete_dir)


@pytest.fixture(scope="session")
def ot_pairs_recovered(ot_zip: Path, swete_dir: Path) -> OtSwetePairs:
    return ot_swete.load_ot_swete_pairs(ot_zip, swete_dir, recover_versification=True)


@pytest.fixture(scope="session")
def blind_policy_v6(
    ot_zip: Path, swete_dir: Path, apophthegmata_dir: Path
) -> BlindExclusionPolicy:
    return resolve_blind_exclusion_policy(
        REPO_ROOT / BLIND_SPLIT_V6_REL,
        downloads_dir=DOWNLOADS_DIR,
        verify_integrity=True,
    )
