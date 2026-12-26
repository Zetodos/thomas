# SPDX-License-Identifier: Apache-2.0
"""Typer application entry for the ``thomas`` v2 console script."""

from __future__ import annotations

from pathlib import Path

import typer

from zetodos_thomas.cli.analyzer_cmd import analyzer_app
from zetodos_thomas.cli.mt_cmd import mt_app
from zetodos_thomas.cli.sources import sources_app
from zetodos_thomas.ingest.download import DownloadError, download_all_sources
from zetodos_thomas.ingest.paths import require_repo_root

app = typer.Typer(
    name="thomas",
    help="Offline Gospel of Thomas v2 Sahidic-to-Koine translation tooling.",
    no_args_is_help=True,
)
app.add_typer(sources_app, name="sources")
app.add_typer(analyzer_app, name="analyzer")
app.add_typer(mt_app, name="mt")


@app.command("setup")
def setup_command(
    repo_root: Path | None = typer.Option(
        None,
        "--repo-root",
        help="Writable checkout root (default: auto-detect)",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-download and re-verify sources even when already present",
    ),
) -> None:
    """One-time network setup: download and verify pinned corpora and lexicons."""
    try:
        root = require_repo_root(repo_root)
        paths = download_all_sources(root, force=force)
        for name, path in sorted(paths.items()):
            typer.echo(f"OK: {name} -> {path}")
    except (DownloadError, FileNotFoundError, OSError, Exception) as exc:
        typer.secho(f"Setup failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc


@app.callback()
def main() -> None:
    """Zetodos Thomas v2 CLI."""


if __name__ == "__main__":
    app()
