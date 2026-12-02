# Local downloads (gitignored)

Place explicit setup downloads here. Contents of this directory (except this README) are **not** committed.

## Download

From the repo root (requires network once):

```bash
uv run thomas setup
```

`thomas setup` fetches the pinned manifests (Horner, Dilley Thomas, CCL/DDGLC, Sahidic OT, MorphGNT SBLGNT, Swete LXX, Strong's Greek, Apostolic Fathers, First1K Koine prose, SCRIPTORIUM Apophthegmata), verifies their checksums, and builds local `eflomal`. It does not download Vaticanus TEI. There is no `thomas sources download` command and no `scripts/download_pilot_sources.py`.

Re-fetch even when local files already match:

```bash
uv run thomas setup --force
```

Skip the aligner build with `uv run thomas setup --skip-aligners`.

## Rebuild committed imports (optional)

After a successful setup, and only when the downloads are present:

```bash
uv run thomas sources build
```

That rewrites the Dilley corpus, the layered fragment JSON, and `data/training/splits/nt-split-v1.json`. There is no `sources build-pilot` or `sources build-thomas` command.

## Offline validate

Offline validation does **not** need this directory:

```bash
uv run thomas sources validate
```
