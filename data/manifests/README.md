# Source manifests

Per-source machine-readable **JSON** manifests (stable `id`).

- **Schema / policy:** [`docs/source-licenses.md`](../../docs/source-licenses.md#manifest-schema)
- **Typed model:** `zetodos_thomas.schemas.source.SourceManifest`
- **Validate:** `uv run thomas sources validate`

## Current manifests

| File | Source |
| --- | --- |
| [`apostolic-fathers.json`](apostolic-fathers.json) | Open Apostolic Fathers (CC BY-SA 4.0; `model-v3`–`model-v5` Koine prose and `model-v5` `retrieval-tm` sidecar) |
| [`ccl-ddglc-tei.json`](ccl-ddglc-tei.json) | Comprehensive Coptic Lexicon v1.2 / DDGLC (CC BY-SA 4.0) |
| [`copsahhorner.json`](copsahhorner.json) | CrossWire Horner Sahidic NT (default Sahidic) |
| [`dclp-poxy-1.json`](dclp-poxy-1.json) | DCLP P.Oxy. 1 Greek Thomas (CC BY 3.0) |
| [`dclp-poxy-654.json`](dclp-poxy-654.json) | DCLP P.Oxy. 654 Greek Thomas (CC BY 3.0) |
| [`dclp-poxy-655.json`](dclp-poxy-655.json) | DCLP P.Oxy. 655 Greek Thomas (CC BY 3.0) |
| [`dilley-thomas.json`](dilley-thomas.json) | Dilley / SCRIPTORIUM Coptic Thomas (primary target) |
| [`first1k-koine-prose.json`](first1k-koine-prose.json) | First1KGreek Epictetus and Philo (CC BY-SA 4.0; `model-v3`/`model-v4` Koine prose and `model-v5` `retrieval-tm` sidecar) |
| [`morphgnt-sblgnt.json`](morphgnt-sblgnt.json) | MorphGNT SBLGNT (default Greek NT spine) |
| [`scriptorium-apophthegmata.json`](scriptorium-apophthegmata.json) | SCRIPTORIUM Apophthegmata Patrum (CC BY 4.0) |
| [`scriptorium-sahidic-ot.json`](scriptorium-sahidic-ot.json) | SCRIPTORIUM Sahidic OT (CC BY-SA 4.0) |
| [`strongs-greek.json`](strongs-greek.json) | Strong's Greek dictionary XML (CC0 1.0) |
| [`swete-lxx.json`](swete-lxx.json) | Swete LXX (CC BY-SA 4.0) |

There is no `ntvmr-vaticanus-b.json`. Vaticanus is not the Greek NT spine.

`model-v5` and its `model-v5-s4-v1` runtime bundle (`s4-runtime-manifest.json`, `s4-promotion-provenance.json`, `s4-selector.json`, `morph-tagger-*.json.gz`, `retrieval-tm-*.json.gz`) do not add a source; they reuse only the manifests above. Both the Git LFS weights and the BY-SA-adapted S4 sidecar shards are licensed CC BY-SA 4.0 (see [`docs/source-licenses.md`](../../docs/source-licenses.md)).

Do **not** add Sahidica, NTAEG, or Bohairica to this default set.
Westcott–Hort is not a manifest.
Do **not** add P.Oxy. 5575 as a Thomas manuscript (independent parallel).
Fragment notes: [`docs/greek-thomas-fragments.md`](../../docs/greek-thomas-fragments.md).
