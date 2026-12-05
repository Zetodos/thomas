# SPDX-License-Identifier: Apache-2.0
"""Compact provenance for the promoted S4 selector, tagger, and retrieval TM.

The record stores commands, input and content hashes, the contiguous-block
fold membership, and the committed live digests. It does not rerun neural
decoding and it does not vendor ``data/experiments`` caches.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.challenge_suite import build_challenge_probes
from zetodos_thomas.experiments.rerank.calibrate import (
    build_passage_grouped_folds,
    build_whole_passage_holdouts,
)
from zetodos_thomas.ingest.paths import resolve_nt_split_path
from zetodos_thomas.neural.s4_runtime import (
    PROMOTED_BUNDLE_NAME,
    build_promoted_bundle,
    sha256_file,
)

RECORDED_TIER1_ORD_LEM_F1 = 0.4525
RECORDED_CHALLENGE_PASSED = 43
RECORDED_CHALLENGE_COUNT = 46
PR50_HEAD = "f740a415041e2e48c856e09ba09a6e982863bc82"
PR49_HEAD = "5a757ba"

# Metrics read from f740a41:data/generated/eval-report-v5.json.
PR50_BASELINE = {
    "commit": PR50_HEAD,
    "nt_ordered_inflected_surface_f1": 0.5663,
    "nt_morph_accuracy_on_matched_lemmas": 0.7743,
    "nt_chrf_pp": 0.4976,
    "nt_bleu_4": 0.2863,
    "nt_ordered_content_lemma_f1": 0.6560,
    "poxy_convergent_surviving_only_ordered_content_lemma_f1": 0.4706,
}

ABLATION_TABLE = [
    {
        "component": "factored_pbsmt_and_clause_splice",
        "decision": "pruned",
        "recorded_effect": "+0.0000 top-1 gain",
    },
    {
        "component": "v5_wide_beam",
        "decision": "pruned",
        "recorded_effect": "slower and worse on P.Oxy. and the Tier 1 diagnostic",
    },
    {
        "component": "decoded_round_trip",
        "decision": "pruned",
        "recorded_effect": "dropping it improved dev CV, P.Oxy., and Tier 1",
    },
    {
        "component": "knn_mt_datastore",
        "decision": "pruned",
        "recorded_effect": "533 MB experimental cache, not part of the runtime bundle",
    },
    {
        "component": "five_generator_s4",
        "decision": "kept",
        "recorded_effect": (
            "26-feature pairwise Bradley-Terry, C=0.003, mbr_tau=0.10, "
            "contiguous-block CV J=0.633806, pair_count=25172"
        ),
    },
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        msg = f"{label} is not a JSON object"
        raise TypeError(msg)
    return {str(key): item for key, item in value.items()}


def _read_gzip_json(path: Path) -> dict[str, object]:
    with gzip.open(path, "rb") as fh:
        raw = json.loads(fh.read().decode("utf-8"))
    if not isinstance(raw, dict):
        msg = f"{path} is not a JSON object"
        raise TypeError(msg)
    return {str(key): value for key, value in raw.items()}


def _fold_digest(folds: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        rows.append(
            {
                "fold_idx": fold.fold_idx,
                "book_chapter": fold.book_chapter,
                "verse_range": fold.verse_range,
                "val_count": len(fold.val_unit_ids),
                "train_count": len(fold.train_unit_ids),
                "val_unit_ids": list(fold.val_unit_ids),
            }
        )
    return rows


def build_promotion_provenance(repo_root: Path) -> dict[str, Any]:
    """Return the deterministic promotion record for the current checkout."""
    repo_root = repo_root.resolve()
    mappings = repo_root / "data" / "mappings" / "model-v5"
    bundle = build_promoted_bundle(repo_root)
    selector = json.loads((mappings / "s4-selector.json").read_text(encoding="utf-8"))
    tagger_meta = _read_gzip_json(mappings / "morph-tagger-meta.json.gz")
    tm_raw = _read_gzip_json(mappings / "retrieval-tm-meta.json.gz")
    tm_meta = _as_dict(tm_raw["metadata"], "retrieval-tm metadata")
    split_path = resolve_nt_split_path(repo_root)
    eval_path = repo_root / "data" / "generated" / "eval-report-v5.json"
    thomas_path = repo_root / "data" / "generated" / "thomas-generated-v5.json"
    eval_report = json.loads(eval_path.read_text(encoding="utf-8"))
    thomas = json.loads(thomas_path.read_text(encoding="utf-8"))
    by_id = {unit["unit_id"]: unit["greek_text"] for unit in thomas["units"]}

    dev_ids = list(selector["nt_dev_unit_ids"])
    block_folds = build_passage_grouped_folds(dev_ids, n_folds=5)
    passage_folds = build_whole_passage_holdouts(dev_ids)
    probes = build_challenge_probes()
    probe_ids = [probe.probe_id for probe in probes]
    probe_digest = _sha256_text("\n".join(sorted(probe_ids)))

    nt = eval_report["nt_holdout"]
    poxy = eval_report["poxy_convergent"]
    return {
        "schema_version": "s4-promotion-provenance-v1",
        "bundle_name": PROMOTED_BUNDLE_NAME,
        "neural_rerun": False,
        "commands": [
            {
                "component": "morph_tagger",
                "command": (
                    "KoineMorphTagger.train_from_morphgnt("
                    "morphgnt_dir=<MorphGNT SBLGNT>, "
                    f"split_path={split_path.relative_to(repo_root)}, "
                    "epochs=10, jackknife_folds=5, seed=42, min_weight=0.1)"
                    ".save_shards(model_v5_dir, prefix='morph-tagger')"
                ),
                "note": (
                    "Hyperparameters are the values stored in "
                    "morph-tagger-meta.json.gz. The method defaults are "
                    "epochs=8 and min_weight=0.01; the committed tagger used "
                    "the values above. MorphGNT itself is a download and is "
                    "not in git. This change does not retrain the tagger."
                ),
            },
            {
                "component": "retrieval_tm",
                "command": (
                    "uv run python -m zetodos_thomas.experiments.retrieval_tm.run_eval "
                    "--rebuild-index"
                ),
                "note": (
                    "The runner writes data/experiments/retrieval_tm "
                    "(gitignored). The committed files are the compact runtime "
                    "shards from BilingualRetrievalIndex.save_shards"
                    "(compact_for_runtime=True). This change does not rebuild "
                    "the index. Input identity is the NT and OT id hashes "
                    "stored in retrieval-tm-meta.json.gz."
                ),
            },
            {
                "component": "s4_selector",
                "command": (
                    "uv run python -m zetodos_thomas.experiments.bakeoff.run_bakeoff"
                ),
                "note": (
                    "Fits the 26-feature pairwise Bradley-Terry model on the "
                    "NT dev candidate pool only, with 5-fold contiguous-block "
                    "CV. The runner exports winning_selector_config.json under "
                    "data/experiments (gitignored). The promoted copy is "
                    "data/mappings/model-v5/s4-selector.json. This change does "
                    "not rerun the bake-off or require it in CI."
                ),
            },
        ],
        "inputs": {
            "nt_split_path": str(split_path.relative_to(repo_root)),
            "nt_split_sha256": sha256_file(split_path),
            "nt_dev_unit_count": selector["nt_dev_unit_count"],
            "nt_dev_unit_ids_sha256": _sha256_text("\n".join(dev_ids)),
            "tagger_metadata": tagger_meta["metadata"],
            "tagger_meta_sha256": sha256_file(mappings / "morph-tagger-meta.json.gz"),
            "retrieval_tm_metadata": {
                key: tm_meta[key]
                for key in (
                    "nt_unit_count",
                    "nt_clean_unit_count",
                    "ot_unit_count",
                    "nt_weight",
                    "nt_train_unit_ids_sha256",
                    "ot_train_unit_ids_sha256",
                    "exclude_synoptic_at_build",
                )
                if key in tm_meta
            },
            "retrieval_tm_compact_for_runtime": bool(
                tm_raw.get("compact_for_runtime", False)
            ),
            "retrieval_tm_meta_sha256": sha256_file(
                mappings / "retrieval-tm-meta.json.gz"
            ),
            "v5_seq2seq_config_sha256": sha256_file(mappings / "seq2seq-config.json"),
            "v5_rerank_weights_sha256": sha256_file(mappings / "rerank-weights.json"),
        },
        "content_hashes": {
            "s4_selector_sha256": sha256_file(mappings / "s4-selector.json"),
            "bundle_artifacts": [
                {
                    "root": art.root,
                    "path": art.path,
                    "role": art.role,
                    "sha256": art.sha256,
                    "size": art.size,
                    "storage": art.storage,
                }
                for art in bundle.artifacts
            ],
        },
        "selector": {
            "schema_version": selector["schema_version"],
            "name": selector["name"],
            "generators": selector["generators"],
            "feature_count": len(selector["feature_names"]),
            "feature_names": selector["feature_names"],
            "reg_c": selector["reg_c"],
            "mbr_tau": selector["mbr_tau"],
            "pair_count": selector["pair_count"],
            "cv_objective": selector["cv_objective"],
            "cv_metrics": selector["cv_metrics"],
            "candidate_pool": "NT dev only",
        },
        "cross_validation": {
            "name": "contiguous-block",
            "fold_count": 5,
            "limitation": (
                "NT dev is two passages, john.3 (21 verses) and luke.6 "
                "(30 verses). Five folds split each passage into contiguous "
                "verse blocks. A block is not a held-out passage: neighboring "
                "verses in the same chapter can train the fold that evaluates "
                "the adjacent block."
            ),
            "folds": _fold_digest(block_folds),
            "whole_passage_holdouts": {
                "holdouts": _fold_digest(passage_folds),
                "metrics": None,
                "reason": (
                    "The NT-dev candidate pool lives under data/experiments "
                    "and is gitignored. This change does not rerun neural "
                    "decoding, so whole-passage held-out J is not invented. "
                    "The two holdouts are the sensitivity design: all of "
                    "john.3 against luke.6, and all of luke.6 against john.3."
                ),
            },
        },
        "ablation_table": ABLATION_TABLE,
        "ablation_table_note": (
            "Recorded at promotion from the bake-off. Not re-fit in this "
            "change. Large candidate caches stay gitignored."
        ),
        "live_s4": {
            "source": (
                "Committed decode in data/generated/eval-report-v5.json and "
                "data/generated/thomas-generated-v5.json. Not recomputed here."
            ),
            "eval_report_sha256": sha256_file(eval_path),
            "thomas_generated_sha256": sha256_file(thomas_path),
            "thomas_unit_count": len(thomas["units"]),
            "nt_holdout": {
                "unit_count": nt["unit_count"],
                "ordered_content_lemma_f1": nt["ordered_content_lemma_f1"],
                "ordered_inflected_surface_f1": nt["ordered_inflected_surface_f1"],
                "morph_accuracy_on_matched_lemmas": nt[
                    "morph_accuracy_on_matched_lemmas"
                ],
                "chrf_pp": nt["chrf_pp"],
                "bleu_4": nt["bleu_4"],
            },
            "poxy_convergent_surviving_only_ordered_lemma_f1": poxy[
                "surviving_only_ordered_content_lemma_f1"
            ],
            "pr50_baseline": PR50_BASELINE,
            "challenge": {
                "scope": (
                    "Development diagnostic. The 43/46 figure does not prove "
                    "semantic correctness."
                ),
                "recorded_passed": RECORDED_CHALLENGE_PASSED,
                "probe_count": len(probe_ids),
                "recorded_probe_count": RECORDED_CHALLENGE_COUNT,
                "probe_ids": probe_ids,
                "probe_ids_sha256": probe_digest,
                "per_probe_pass_vector": None,
                "per_probe_note": (
                    "The promotion recorded 43 passes out of 46. The three "
                    "failing probe ids are absent from the branch and from "
                    "local experiment caches (data/experiments/bakeoff/"
                    "winning_predictions_challenge.json, bakeoff_summary.json, "
                    "bakeoff_report.md). This record does not guess them. "
                    "The probe id list is the diagnostic set."
                ),
            },
            "tier1": {
                "scope": (
                    "46-verse parallel-row-excluded, potentially monolingually "
                    "exposed diagnostic. Swete monolingual overlap is an "
                    "exclusion only for Tier 2. This is not a verified unseen "
                    "end-to-end test."
                ),
                "recorded_ordered_content_lemma_f1": RECORDED_TIER1_ORD_LEM_F1,
                "unit_ids": None,
                "unit_id_note": (
                    "Realized Tier 1 ids are built by "
                    "eval.challenge_suite.build_fresh_blind_corpus from the "
                    "Sahidic OT zip and Swete files, which are not in this "
                    "checkout. They were not re-enumerated here."
                ),
            },
            "residual_diagnostics": [
                {
                    "unit_id": uid,
                    "greek_text": by_id[uid],
                    "note": note,
                }
                for uid, note in (
                    (
                        "thomas.0",
                        "Case disagreement on ὁ ζῶντος. Kept as a residual.",
                    ),
                    (
                        "thomas.7",
                        "Role assignment residual. Lion and man are swapped "
                        "relative to the saying.",
                    ),
                    (
                        "thomas.96",
                        "Adultery/loaves sense residual.",
                    ),
                    (
                        "thomas.111",
                        "Face/death residual.",
                    ),
                )
            ],
            "name_count_note": (
                "Jesus-form counts in the committed generation are a "
                "morphology audit of Ἰησοῦς / Ἰησοῦ / Ἰησοῦν. They are not "
                "full source parity and they do not show the sayings are "
                "semantically right."
            ),
        },
        "pr51_reconciliation": {
            "pr": 51,
            "head": "21a6c45327217274ee9877bd1c282a52e7ce764f",
            "decision": "superseded for the S4 runtime",
            "reason": (
                "PR 51 deletes the legacy inference gate, including "
                "bind_legacy_inference and legacy_engine. S4 now turns on from "
                "s4-runtime-bundle.json, not from inference_generation == v5. "
                "v4_beam remains an ensemble component. Its source serialization "
                "still passes legacy_engine=True and its beam and cross-score "
                "still bind legacy inference (V4_GENERATOR_BINDS_LEGACY_INFERENCE). "
                "Merging PR 51 unchanged would change that generator. This "
                "branch does not vendor PR 51's deletions."
            ),
        },
    }
