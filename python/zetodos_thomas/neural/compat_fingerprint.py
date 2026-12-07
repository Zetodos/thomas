# SPDX-License-Identifier: Apache-2.0
"""Compatibility fingerprint for model-v5 seed, auxiliary, and BT reuse.

A weight file is not certified for reuse unless this fingerprint is present and
matches the current corpus pins, tokenizer, config, and build settings. A
missing or different fingerprint refuses reuse instead of publishing a mixed run
under the current exclusion policy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zetodos_thomas.ingest.holdouts import sha256_file, sha256_or_lfs_oid

# The published model-v5 artifacts were produced by one fresh run (no
# ``--reuse-aux`` and no ``--reuse-seeds``). The non-default ``--seeds 5`` is
# required; every other flag matches the build-v5 defaults used for that run.
PUBLISHED_V5_EFFECTIVE_COMMAND = (
    "uv run thomas model build-v5 --seeds 5 --epochs 26 --ft-epochs 6 "
    "--pretrain-epochs 6 --cov-loss-weight 0.50 --align-loss-weight 0.30 "
    "--use-patristic-bt --use-apop-denoise --no-use-v1-draft --bt-beam-size 3 "
    "--neg-imp-oversample 0.50 --explicit-morph-cues --decompose-compounds "
    "--max-len 384 --vocab-size 8000 --d-model 384 --layers 6 --lm-layers 6 "
    "--include-synoptic-thomas --no-reuse-aux --no-reuse-seeds"
)

PUBLISHED_V5_RUN_MODE = "fresh"


class CompatReuseError(RuntimeError):
    """Seed, auxiliary, or back-translation reuse is not certified."""


def hash_unit_ids(unit_ids: Iterable[str]) -> str:
    """Stable SHA-256 of a unit-id set (order-independent)."""
    payload = "\n".join(sorted(set(unit_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class V5CompatSettings:
    """Build settings that change weights, tokenizer, or BT data."""

    seeds: int
    epochs: int
    ft_epochs: int
    pretrain_epochs: int
    coverage_loss_weight: float
    align_loss_weight: float
    use_patristic_bt: bool
    use_apop_denoise: bool
    use_v1_draft: bool
    bt_beam_size: int
    neg_imp_oversample: float
    explicit_morph_cues: bool
    decompose_compounds: bool
    max_len: int
    vocab_size: int
    d_model: int
    layers: int
    lm_layers: int
    exclude_synoptic_thomas: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "seeds": self.seeds,
            "epochs": self.epochs,
            "ft_epochs": self.ft_epochs,
            "pretrain_epochs": self.pretrain_epochs,
            "coverage_loss_weight": self.coverage_loss_weight,
            "align_loss_weight": self.align_loss_weight,
            "use_patristic_bt": self.use_patristic_bt,
            "use_apop_denoise": self.use_apop_denoise,
            "use_v1_draft": self.use_v1_draft,
            "bt_beam_size": self.bt_beam_size,
            "neg_imp_oversample": self.neg_imp_oversample,
            "explicit_morph_cues": self.explicit_morph_cues,
            "decompose_compounds": self.decompose_compounds,
            "max_len": self.max_len,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "layers": self.layers,
            "lm_layers": self.lm_layers,
            "exclude_synoptic_thomas": self.exclude_synoptic_thomas,
            "reverse_pure_coptic": True,
            "greekify_source": True,
            "canonicalize_preps": True,
        }


def v5_compat_fingerprint(
    *,
    nt_split_sha256: str,
    nt_train_unit_ids_sha256: str,
    ot_train_unit_ids_sha256: str,
    excluded_holdout_sha256: str,
    excluded_dev_sha256: str,
    excluded_synoptic_sha256: str,
    ccl_xml_sha256: str,
    tokenizer_sha256: str,
    seq2seq_config_sha256: str,
    settings: V5CompatSettings,
) -> str:
    """Return the immutable SHA-256 compatibility fingerprint."""
    payload = {
        "schema": "v5-compat-1",
        "nt_split_sha256": nt_split_sha256,
        "nt_train_unit_ids_sha256": nt_train_unit_ids_sha256,
        "ot_train_unit_ids_sha256": ot_train_unit_ids_sha256,
        "excluded_holdout_sha256": excluded_holdout_sha256,
        "excluded_dev_sha256": excluded_dev_sha256,
        "excluded_synoptic_sha256": excluded_synoptic_sha256,
        "ccl_xml_sha256": ccl_xml_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "seq2seq_config_sha256": seq2seq_config_sha256,
        "settings": settings.as_dict(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def assert_fingerprint_match(*, stored: str | None, current: str, kind: str) -> None:
    """Refuse reuse when ``stored`` is missing or not ``current``."""
    if not stored:
        msg = f"refusing {kind} reuse: compatibility fingerprint is missing"
        raise CompatReuseError(msg)
    if stored != current:
        msg = f"refusing {kind} reuse: compatibility fingerprint differs"
        raise CompatReuseError(msg)


def assert_v5_artifact_reuse(
    *,
    reuse_aux: bool,
    reuse_seeds: bool,
    provenance: Mapping[str, Any] | None,
    current_fingerprint: str,
) -> None:
    """Refuse seed or auxiliary reuse that is not fingerprint-certified.

    ``--reuse-seeds`` without ``--reuse-aux`` rebuilds the tokenizer and is
    refused even when vocabulary size is unchanged. Auxiliary reuse is refused
    when provenance has no fingerprint or the fingerprint differs.
    """
    if not reuse_aux and not reuse_seeds:
        return
    if reuse_seeds and not reuse_aux:
        msg = (
            "refusing seed reuse without auxiliary reuse: forward seeds are "
            "certified only with the tokenizer and config that produced them"
        )
        raise CompatReuseError(msg)
    extra = provenance.get("extra") if isinstance(provenance, Mapping) else None
    stored = extra.get("compat_fingerprint") if isinstance(extra, Mapping) else None
    stored_s = stored if isinstance(stored, str) and stored else None
    kind = "seed and auxiliary" if reuse_seeds else "auxiliary"
    assert_fingerprint_match(stored=stored_s, current=current_fingerprint, kind=kind)


def assert_bt_cache_compatible(
    cache: Mapping[str, Any],
    *,
    fingerprint: str,
    allowed_greek: set[str],
) -> None:
    """Refuse a BT cache with no fingerprint, a different one, or a foreign target."""
    stored = cache.get("compat_fingerprint")
    stored_s = stored if isinstance(stored, str) and stored else None
    assert_fingerprint_match(
        stored=stored_s, current=fingerprint, kind="back-translation cache"
    )
    for bucket in ("swete", "patristic"):
        pairs = cache.get(bucket, [])
        if not isinstance(pairs, Sequence):
            msg = f"refusing BT reuse: {bucket} cache is not a list of pairs"
            raise CompatReuseError(msg)
        for pair in pairs:
            if not isinstance(pair, Sequence) or len(pair) != 2:
                msg = "refusing BT reuse: malformed back-translation pair"
                raise CompatReuseError(msg)
            greek = str(pair[1])
            if greek not in allowed_greek:
                msg = (
                    "refusing BT reuse: cached Greek target is outside the "
                    "current allowed set"
                )
                raise CompatReuseError(msg)


def format_v5_command(
    settings: V5CompatSettings, *, reuse_aux: bool, reuse_seeds: bool
) -> str:
    """Render the build-v5 invocation that these settings represent."""
    parts = [
        "uv run thomas model build-v5",
        f"--seeds {settings.seeds}",
        f"--epochs {settings.epochs}",
        f"--ft-epochs {settings.ft_epochs}",
        f"--pretrain-epochs {settings.pretrain_epochs}",
        f"--cov-loss-weight {settings.coverage_loss_weight:.2f}",
        f"--align-loss-weight {settings.align_loss_weight:.2f}",
        "--use-patristic-bt" if settings.use_patristic_bt else "--no-use-patristic-bt",
        "--use-apop-denoise" if settings.use_apop_denoise else "--no-use-apop-denoise",
        "--use-v1-draft" if settings.use_v1_draft else "--no-use-v1-draft",
        f"--bt-beam-size {settings.bt_beam_size}",
        f"--neg-imp-oversample {settings.neg_imp_oversample:.2f}",
        "--explicit-morph-cues"
        if settings.explicit_morph_cues
        else "--no-explicit-morph-cues",
        "--decompose-compounds"
        if settings.decompose_compounds
        else "--no-decompose-compounds",
        f"--max-len {settings.max_len}",
        f"--vocab-size {settings.vocab_size}",
        f"--d-model {settings.d_model}",
        f"--layers {settings.layers}",
        f"--lm-layers {settings.lm_layers}",
        "--exclude-synoptic-thomas"
        if settings.exclude_synoptic_thomas
        else "--include-synoptic-thomas",
        "--reuse-aux" if reuse_aux else "--no-reuse-aux",
        "--reuse-seeds" if reuse_seeds else "--no-reuse-seeds",
    ]
    return " ".join(parts)


def file_sha256(path: Path) -> str:
    """Content SHA-256, or the Git LFS oid when the file is still a pointer."""
    if path.suffix in {".model", ".safetensors"}:
        return sha256_or_lfs_oid(path)
    return sha256_file(path)


@dataclass(frozen=True)
class V6CompatSettings:
    """Build settings affecting weights, tokenizer, hygiene, or BT in model-v6."""

    seeds: int
    epochs: int
    ft_epochs: int
    pretrain_epochs: int
    coverage_loss_weight: float
    align_loss_weight: float
    use_patristic_bt: bool
    use_apop_denoise: bool
    use_v1_draft: bool
    bt_beam_size: int
    neg_imp_oversample: float
    explicit_morph_cues: bool
    decompose_compounds: bool
    max_len: int
    vocab_size: int
    d_model: int
    layers: int
    lm_layers: int
    exclude_synoptic_thomas: bool
    v6_hygiene: bool = True
    gloss_dropout_prob: float = 0.0
    punct_dropout_prob: float = 0.0
    homograph_safe_gloss: bool = True
    multi_sense_gloss: bool = True
    explicit_morph_cues_v6: bool = True
    enhanced_unpunctuated_splits: bool = True
    bt_semantic_filter: bool = True
    bt_semantic_min_composite: float = 0.40
    bt_semantic_min_f1: float = 0.60

    def as_dict(self) -> dict[str, Any]:
        return {
            "seeds": self.seeds,
            "epochs": self.epochs,
            "ft_epochs": self.ft_epochs,
            "pretrain_epochs": self.pretrain_epochs,
            "coverage_loss_weight": self.coverage_loss_weight,
            "align_loss_weight": self.align_loss_weight,
            "use_patristic_bt": self.use_patristic_bt,
            "use_apop_denoise": self.use_apop_denoise,
            "use_v1_draft": self.use_v1_draft,
            "bt_beam_size": self.bt_beam_size,
            "neg_imp_oversample": self.neg_imp_oversample,
            "explicit_morph_cues": self.explicit_morph_cues,
            "decompose_compounds": self.decompose_compounds,
            "max_len": self.max_len,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "layers": self.layers,
            "lm_layers": self.lm_layers,
            "exclude_synoptic_thomas": self.exclude_synoptic_thomas,
            "reverse_pure_coptic": True,
            "greekify_source": True,
            "canonicalize_preps": True,
            "v6_hygiene": self.v6_hygiene,
            "gloss_dropout_prob": self.gloss_dropout_prob,
            "punct_dropout_prob": self.punct_dropout_prob,
            "homograph_safe_gloss": self.homograph_safe_gloss,
            "multi_sense_gloss": self.multi_sense_gloss,
            "explicit_morph_cues_v6": self.explicit_morph_cues_v6,
            "enhanced_unpunctuated_splits": self.enhanced_unpunctuated_splits,
            "bt_semantic_filter": self.bt_semantic_filter,
            "bt_semantic_min_composite": self.bt_semantic_min_composite,
            "bt_semantic_min_f1": self.bt_semantic_min_f1,
        }


def v6_compat_fingerprint(
    *,
    nt_split_sha256: str,
    blind_split_sha256: str,
    nt_train_unit_ids_sha256: str,
    ot_train_unit_ids_sha256: str,
    excluded_holdout_sha256: str,
    excluded_dev_sha256: str,
    excluded_synoptic_sha256: str,
    ccl_xml_sha256: str,
    tokenizer_sha256: str,
    seq2seq_config_sha256: str,
    settings: V6CompatSettings,
) -> str:
    """Return the immutable SHA-256 compatibility fingerprint for model-v6."""
    payload = {
        "schema": "v6-compat-1",
        "nt_split_sha256": nt_split_sha256,
        "blind_split_sha256": blind_split_sha256,
        "nt_train_unit_ids_sha256": nt_train_unit_ids_sha256,
        "ot_train_unit_ids_sha256": ot_train_unit_ids_sha256,
        "excluded_holdout_sha256": excluded_holdout_sha256,
        "excluded_dev_sha256": excluded_dev_sha256,
        "excluded_synoptic_sha256": excluded_synoptic_sha256,
        "ccl_xml_sha256": ccl_xml_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "seq2seq_config_sha256": seq2seq_config_sha256,
        "settings": settings.as_dict(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
