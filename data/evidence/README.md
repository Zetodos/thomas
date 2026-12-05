# Evidence catalogs

Thomas-specific evidence inventories and policy catalogs (PLAN.md `data/evidence/`).

| Path | Contents | Owner |
| --- | --- | --- |
| [`pilot/thomas-7-17-30-77.json`](pilot/thomas-7-17-30-77.json) | Phase 1 pilot set for Thomas **7, 17, 30, 77** | JAK-34 |
| [`pilot/thomas-7-17-30-77.jsonl`](pilot/thomas-7-17-30-77.jsonl) | Same sayings, one JSON object per line | JAK-34 |
| [`omissions/john-8-pa-omission-fixture-v3.json`](omissions/john-8-pa-omission-fixture-v3.json) | John 8:1–11 omission fixtures used with `nt-split-v1` | JAK-43 |
| [`omissions/john-8-pa-omission-fixture-v1.json`](omissions/john-8-pa-omission-fixture-v1.json) | Earlier John 8:1–11 omission fixture; the Horner × Vaticanus split files it was written for are not in the tree | JAK-33 |
| [`divergences/greek-thomas-fragment-divergences-v1.json`](divergences/greek-thomas-fragment-divergences-v1.json) | Greek fragment vs Coptic sequence/edition divergences | JAK-33 |
| [`fragment-clause-map.json`](fragment-clause-map.json) | Evaluation-only Dilley morpheme to P.Oxy. word spans | — |

`data/evidence/eval/thomas-7-blinded-v1.json` is not in the repository. Published scores are [`data/generated/eval-report-v1.json`](../generated/eval-report-v1.json) through [`eval-report-v5.json`](../generated/eval-report-v5.json).

Schema (pilot): `zetodos_thomas.schemas.evidence.PilotEvidenceSet`.

Validate offline (with Dilley + fragment corpora present):

```bash
uv run thomas sources validate
```

Docs: [`docs/pilot-evidence-set.md`](../../docs/pilot-evidence-set.md),
[`docs/benchmark-holdouts.md`](../../docs/benchmark-holdouts.md).
Fragment TEI / Dilley Thomas text remain under `data/sources/` (JAK-30 / JAK-31).
