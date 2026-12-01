# SPDX-License-Identifier: Apache-2.0
"""Reject malformed Gospel of Thomas attestation saying files.

Pre-commit passes the staged paths. Each path must be ``thomas-NNN.json``
and must validate as ``SayingAttestations``. No arguments is a no-op so a
commit that does not touch these files still succeeds.
"""

from __future__ import annotations

import sys
from pathlib import Path

from zetodos_thomas.schemas.attestation import load_saying_file


def main(argv: list[str]) -> int:
    if not argv:
        return 0

    failed = False
    for raw in argv:
        path = Path(raw)
        try:
            load_saying_file(path)
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
