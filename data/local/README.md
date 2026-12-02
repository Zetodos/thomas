# Local / restricted imports (gitignored)

User-supplied or gated corpora (if ever permitted) go here. Contents except this README are **not** committed.

Wells **Sahidica**, **NTAEG**, and **Bohairica** are **not** part of the default offline path. Do not place them under `data/sources/` or `data/manifests/` without an explicit rights decision and `manual-import` gate. See [`docs/source-licenses.md`](../../docs/source-licenses.md#gated-wells-sahidica--ntaeg--bohairica).

## Statistical aligner binary

`uv run thomas setup` (or `uv run python scripts/setup_aligners.py`) builds pinned `eflomal` into `data/local/aligners/`. That directory is gitignored. The pin is `eflomal` only (`python/zetodos_thomas/integrations/aligners/pins.py`). This checkout does not build `fast_align` or `atools`, and it has no `thomas align` command. `docs/statistical-aligner-comparison.md` is not in the repository.
