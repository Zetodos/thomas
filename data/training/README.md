# Training artifacts

Greek–Coptic training policy and the committed NT split.

| Path | Contents |
| --- | --- |
| [`splits/nt-split-v1.json`](splits/nt-split-v1.json) | Whole-passage train/dev/holdout for Horner × MorphGNT SBLGNT (`horner-morphgnt-nt-split-v1`: 7,782 train, 51 dev, 41 holdout) |

The older Horner × Vaticanus files (`horner-vaticanus-nt-split-v3.json`, `horner-vaticanus-nt-split-v2.json`, `horner-vaticanus-nt-v3-inventory.json`) are not in this tree. Do **not** place a competing NT split under `data/sources/`. Holdout policy: [`docs/benchmark-holdouts.md`](../../docs/benchmark-holdouts.md). Omission and divergence catalogs: [`data/evidence/`](../evidence/).
