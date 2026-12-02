# Redistributable source texts

Committed, legally redistributable imports live here.

| Path | Contents |
| --- | --- |
| [`thomas/dilley-thomas-v6.2.0.json`](thomas/dilley-thomas-v6.2.0.json) | Dilley / SCRIPTORIUM Coptic Thomas (`CopticCorpus`): prologue + 114 logia, 6,516 morphemes (JAK-30, merged). |
| [`fragments/`](fragments/) | Greek Thomas P.Oxy. fragments (DCLP CC BY 3.0; evidence type G / evaluation-witness) |

There is no `data/sources/pilot/` tree and no committed Horner × Vaticanus pilot JSON. The NT split is [`data/training/splits/nt-split-v1.json`](../training/splits/nt-split-v1.json) (Horner × MorphGNT). Phrase-alignment fixtures used by tests live under [`tests/fixtures/alignment/`](../../tests/fixtures/alignment/). ID grammar: [`docs/id-scheme.md`](../../docs/id-scheme.md).

Omission, eval, and divergence catalogs: [`data/evidence/`](../evidence/).

Full module / TEI / TT downloads stay under gitignored [`data/downloads/`](../downloads/) after `uv run thomas setup`. See [`docs/greek-thomas-fragments.md`](../../docs/greek-thomas-fragments.md), [`docs/benchmark-holdouts.md`](../../docs/benchmark-holdouts.md), and [`docs/source-licenses.md`](../../docs/source-licenses.md). `docs/horner-vaticanus-alignment-notes.md` is not in the repository.
