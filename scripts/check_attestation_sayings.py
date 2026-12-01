# SPDX-License-Identifier: Apache-2.0
"""Reject a malformed attestation catalog.

With no arguments, checks ``docs/attestations`` in this checkout. One
argument that is a directory checks that catalog instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

from zetodos_thomas.schemas.attestation import audit_catalog


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return here.parents[1]


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        print("usage: check_attestation_sayings.py [CATALOG_DIR]", file=sys.stderr)
        return 2
    root = Path(argv[0]) if argv else _repo_root() / "docs" / "attestations"
    try:
        audit_catalog(root)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
