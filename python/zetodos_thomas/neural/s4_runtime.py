# SPDX-License-Identifier: Apache-2.0
"""Named S4 runtime bundle: required artifacts, hashes, and explicit ablation.

The promoted ``model-v5`` selector is an ensemble. ``v4_beam`` is one component
of that ensemble, together with the sealed tagger, retrieval TM, v1 idiom table,
v1 dependency parser, and the v1 draft decoder the v4 generator was fit with.
Loading S4 checks this manifest. A missing shard, a Git LFS pointer where the
manifest records weight bytes, or a hash mismatch raises
``S4RuntimeIncomplete``. Dropping a component is an ablation: it needs a name,
and the runtime report lists what was dropped.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/"
BUNDLE_SCHEMA = "s4-runtime-bundle-v1"
PROMOTED_BUNDLE_NAME = "s4-promoted-v5"
PR_51_HEAD = "21a6c45327217274ee9877bd1c282a52e7ce764f"

TAGGER_FEATURES: frozenset[str] = frozenset(
    {
        "bidir_lex_f1",
        "tgt_lex_precision",
        "min_clause_recall",
        "neg_error_rate",
        "neg_mood_error_rate",
        "morph_person_num_match",
        "quantifier_parity",
        "nprop_subject_nom_ok",
        "role_match_rate",
        "tagged_agree_error_rate",
        "content_len_ratio_err",
        "repetition_error_rate",
    }
)
TM_FEATURES: frozenset[str] = frozenset(
    {
        "tm_phrase_hit_rate",
        "tm_dep_hit_rate",
        "ctx_sense_log_odds",
        "ctx_sense_clash_pen",
    }
)
V4_FEATURES: frozenset[str] = frozenset({"v4_fwd_n", "v4_lm_n"})
ALLOWED_DROP_ROLES: frozenset[str] = frozenset(
    {
        "tagger",
        "retrieval_tm",
        "v1_idiom",
        "v1_parser",
        "v1_draft",
        "v4_generator",
    }
)

# (model directory name, filename glob, artifact role)
ARTIFACT_GROUPS: tuple[tuple[str, str, str], ...] = (
    ("model-v5", "s4-selector.json", "selector"),
    ("model-v5", "morph-tagger-*.json.gz", "tagger"),
    ("model-v5", "retrieval-tm-*.json.gz", "retrieval_tm"),
    ("model-v1", "idiom-valency.json", "v1_idiom"),
    ("model-v1", "coptic-ud-*.json", "v1_parser"),
    ("model-v1", "decoder-weights.json", "v1_draft"),
    ("model-v1", "ccl-loanwords.json", "v1_draft"),
    ("model-v1", "greek-meta.json", "v1_draft"),
    ("model-v1", "greek-paradigms-*.json", "v1_draft"),
    ("model-v1", "lemma-align-*.json", "v1_draft"),
    ("model-v1", "lemma-ctx-*.json", "v1_draft"),
    ("model-v1", "koine-lm-*.json", "v1_draft"),
    ("model-v4", "tokenizer.model", "v4_weight"),
    ("model-v4", "forward-*.safetensors", "v4_weight"),
    ("model-v4", "reverse.safetensors", "v4_weight"),
    ("model-v4", "koine-lm.safetensors", "v4_weight"),
    ("model-v4", "seq2seq-config.json", "v4_aux"),
    ("model-v4", "koine-lm-config.json", "v4_aux"),
    ("model-v4", "rerank-weights.json", "v4_aux"),
    ("model-v4", "ccl-loanwords.json", "v4_aux"),
    ("model-v4", "native-gloss-hints.json", "v4_aux"),
    ("model-v4", "greek-known-lemmas.json", "v4_aux"),
    ("model-v4", "greek-analyzer-*.json", "v4_aux"),
    ("model-v4", "greek-meta.json", "v4_aux"),
    ("model-v4", "greek-paradigms-*.json", "v4_aux"),
    ("model-v4", "lemma-align-*.json", "v4_aux"),
    ("model-v4", "lemma-ctx-*.json", "v4_aux"),
    ("model-v4", "training-provenance.json", "v4_aux"),
)

# Globs whose on-disk set must equal the manifest. Extra shards would change
# the loaded tables if a loader enumerated the directory.
GLOB_CONTRACTS: tuple[tuple[str, str, str], ...] = (
    ("model-v5", "morph-tagger-*.json.gz", "tagger"),
    ("model-v5", "retrieval-tm-*.json.gz", "retrieval_tm"),
    ("model-v1", "coptic-ud-*.json", "v1_parser"),
    ("model-v1", "greek-paradigms-*.json", "v1_draft"),
    ("model-v1", "lemma-align-*.json", "v1_draft"),
    ("model-v1", "lemma-ctx-*.json", "v1_draft"),
    ("model-v1", "koine-lm-*.json", "v1_draft"),
    ("model-v4", "forward-*.safetensors", "v4_weight"),
    ("model-v4", "greek-analyzer-*.json", "v4_aux"),
    ("model-v4", "greek-paradigms-*.json", "v4_aux"),
    ("model-v4", "lemma-align-*.json", "v4_aux"),
    ("model-v4", "lemma-ctx-*.json", "v4_aux"),
)

_ROLE_SKIPPED_BY_DROP: dict[str, frozenset[str]] = {
    "tagger": frozenset({"tagger"}),
    "retrieval_tm": frozenset({"retrieval_tm"}),
    "v1_idiom": frozenset({"v1_idiom"}),
    "v1_parser": frozenset({"v1_parser"}),
    "v1_draft": frozenset({"v1_draft"}),
    "v4_generator": frozenset({"v4_weight", "v4_aux"}),
}


class S4RuntimeIncomplete(RuntimeError):
    """An S4 run was requested and its runtime bundle is not complete."""


class S4Artifact(BaseModel):
    """One file the promoted S4 runtime must hash-match on load."""

    root: Literal["model-v5", "model-v4", "model-v1"]
    path: str
    role: str
    sha256: str
    size: int
    storage: Literal["blob", "git-lfs"]


class S4V4GeneratorPin(BaseModel):
    """Pinned decoding settings for the v4 ensemble generator."""

    name: str = "v4_beam"
    role: str = "ensemble_component"
    legacy_source_serialization: bool = True
    binds_legacy_inference: bool = True
    pr_51_head: str = PR_51_HEAD
    reconciliation: str = ""


class S4RuntimeBundle(BaseModel):
    """Complete-mode contract for one named S4 runtime."""

    schema_version: str = BUNDLE_SCHEMA
    name: str = PROMOTED_BUNDLE_NAME
    mode: Literal["complete"] = "complete"
    generators: list[str] = Field(default_factory=list)
    required_features: list[str] = Field(default_factory=list)
    v4_generator: S4V4GeneratorPin = Field(default_factory=S4V4GeneratorPin)
    artifacts: list[S4Artifact] = Field(default_factory=list)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> S4RuntimeBundle:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


class S4Ablation(BaseModel):
    """Explicit degraded S4 run. The name is reported with the dropped roles."""

    name: str
    drop_roles: list[str] = Field(default_factory=list)


class S4RuntimeReport(BaseModel):
    """What this process actually loaded, including any named ablation."""

    bundle_name: str
    mode: Literal["complete", "ablation", "unverified"]
    ablation_name: str = ""
    dropped_roles: list[str] = Field(default_factory=list)
    skipped_components: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    imputed_features: list[str] = Field(default_factory=list)
    generators: list[str] = Field(default_factory=list)
    verified_artifact_count: int = 0
    v4_generator_legacy_source_serialization: bool = False

    def one_line(self) -> str:
        if self.mode == "complete":
            gens = ",".join(self.generators)
            return f"complete:{self.bundle_name} generators={gens}"
        if self.mode == "ablation":
            dropped = ",".join(self.dropped_roles)
            return f"ablation:{self.ablation_name} dropped={dropped}"
        return "unverified:direct-construct"

    @classmethod
    def unverified(cls) -> S4RuntimeReport:
        """Direct constructor used by unit tests, not a production load."""
        return cls(bundle_name="direct-construct", mode="unverified")


def is_lfs_pointer(path: Path) -> bool:
    """Return True when ``path`` is an unmaterialized Git LFS pointer."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size > 1024:
            return False
        with path.open("rb") as fh:
            return fh.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
    except OSError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_git_lfs_pointer(path: Path) -> tuple[str, int] | None:
    """Return ``(oid, size)`` when ``path`` is a Git LFS pointer."""
    if not is_lfs_pointer(path):
        return None
    oid = ""
    size = -1
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split("sha256:", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(None, 1)[1])
    if len(oid) != 64 or size < 0:
        msg = f"malformed Git LFS pointer: {path}"
        raise S4RuntimeIncomplete(msg)
    return oid, size


def model_roots(
    model_dir: Path,
    *,
    v1_model_dir: Path | None = None,
    v4_model_dir: Path | None = None,
) -> dict[str, Path]:
    """Resolve the three model directories the promoted bundle names."""
    return {
        "model-v5": model_dir,
        "model-v4": (
            v4_model_dir if v4_model_dir is not None else model_dir.parent / "model-v4"
        ),
        "model-v1": (
            v1_model_dir if v1_model_dir is not None else model_dir.parent / "model-v1"
        ),
    }


def skipped_artifact_roles(drop_roles: Sequence[str]) -> set[str]:
    skipped: set[str] = set()
    for role in drop_roles:
        skipped.update(_ROLE_SKIPPED_BY_DROP.get(role, ()))
    return skipped


def imputed_feature_means(
    feature_means: Mapping[str, float],
    drop_roles: Sequence[str],
) -> dict[str, float]:
    """Training-mean fill for features whose component an ablation dropped."""
    names: set[str] = set()
    dropped = set(drop_roles)
    if "tagger" in dropped:
        names |= set(TAGGER_FEATURES)
    if "retrieval_tm" in dropped or "v1_parser" in dropped:
        names |= set(TM_FEATURES)
    if "v4_generator" in dropped:
        names |= set(V4_FEATURES)
    return {
        name: float(feature_means[name])
        for name in sorted(names)
        if name in feature_means
    }


def _content_identity(path: Path) -> tuple[str, int, Literal["blob", "git-lfs"]]:
    pointer = parse_git_lfs_pointer(path)
    if pointer is not None:
        oid, size = pointer
        return oid, size, "git-lfs"
    return sha256_file(path), path.stat().st_size, "blob"


def _model_root_name(value: str) -> Literal["model-v5", "model-v4", "model-v1"]:
    if value == "model-v5":
        return "model-v5"
    if value == "model-v4":
        return "model-v4"
    if value == "model-v1":
        return "model-v1"
    msg = f"unknown S4 artifact root {value}"
    raise S4RuntimeIncomplete(msg)


def build_promoted_bundle(repo_root: Path) -> S4RuntimeBundle:
    """Build the promoted bundle from the checkout's current artifact bytes."""
    mappings = repo_root / "data" / "mappings"
    selector_path = mappings / "model-v5" / "s4-selector.json"
    selector = json.loads(selector_path.read_text(encoding="utf-8"))
    artifacts: list[S4Artifact] = []
    for root_name, pattern, role in ARTIFACT_GROUPS:
        root = mappings / root_name
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matches:
            msg = f"promoted bundle group {root_name}/{pattern} matched no files"
            raise S4RuntimeIncomplete(msg)
        for path in matches:
            digest, size, storage = _content_identity(path)
            artifacts.append(
                S4Artifact(
                    root=_model_root_name(root_name),
                    path=path.name,
                    role=role,
                    sha256=digest,
                    size=size,
                    storage=storage,
                )
            )
    artifacts.sort(key=lambda art: (art.root, art.role, art.path))
    pin = S4V4GeneratorPin(
        reconciliation=(
            "This bundle supersedes PR 51 for the S4 runtime. PR 51 "
            f"({PR_51_HEAD}) removes bind_legacy_inference and the "
            "legacy_engine argument from the shared decoder. S4 turns on "
            "because this bundle is present, not because an inference_generation "
            "gate selected a v5 product engine. v4_beam stays in the ensemble. "
            "Its source serialization still passes legacy_engine=True and its "
            "beam and cross-score still bind legacy inference. Do not drop "
            "v4_beam, and do not delete those two calls, when the product-level "
            "gate is removed."
        )
    )
    return S4RuntimeBundle(
        generators=list(selector["generators"]),
        required_features=list(selector["feature_names"]),
        v4_generator=pin,
        artifacts=artifacts,
    )


def _check_artifact(art: S4Artifact, roots: Mapping[str, Path]) -> str | None:
    path = roots[art.root] / art.path
    if not path.is_file():
        return f"missing required {art.role} artifact {art.root}/{art.path}"
    if is_lfs_pointer(path):
        return (
            f"{art.root}/{art.path} is a Git LFS pointer, not the {art.role} "
            f"bytes (expected sha256 {art.sha256}, size {art.size})"
        )
    digest = sha256_file(path)
    size = path.stat().st_size
    if digest != art.sha256 or size != art.size:
        return (
            f"hash mismatch for {art.root}/{art.path}: "
            f"expected sha256 {art.sha256} size {art.size}, "
            f"got sha256 {digest} size {size}"
        )
    return None


def _check_globs(
    bundle: S4RuntimeBundle,
    roots: Mapping[str, Path],
    *,
    skip_roles: set[str],
) -> list[str]:
    problems: list[str] = []
    for root_name, pattern, role in GLOB_CONTRACTS:
        if role in skip_roles:
            continue
        expected = {
            art.path
            for art in bundle.artifacts
            if art.root == root_name
            and art.role == role
            and fnmatch.fnmatch(art.path, pattern)
        }
        if not expected:
            continue
        root = roots[root_name]
        if not root.is_dir():
            problems.append(f"missing {root_name} directory {root}")
            continue
        found = {p.name for p in root.glob(pattern) if p.is_file()}
        if found != expected:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            problems.append(
                f"shard set mismatch for {root_name}/{pattern}: "
                f"missing={missing} extra={extra}"
            )
    return problems


def _report_for(
    bundle: S4RuntimeBundle,
    *,
    ablation: S4Ablation | None,
    verified: int,
) -> S4RuntimeReport:
    dropped = list(ablation.drop_roles) if ablation is not None else []
    skipped: list[str] = []
    degraded: list[str] = []
    if "tagger" in dropped:
        skipped.extend(["morph_tagger", "semantic_verifier"])
    if "retrieval_tm" in dropped or "v1_parser" in dropped:
        skipped.append("retrieval_sense_scorer")
    if "v4_generator" in dropped:
        skipped.append("v4_beam")
    if "v1_idiom" in dropped and "tagger" not in dropped:
        degraded.append("v1_idiom")
    if "v1_draft" in dropped and "v4_generator" not in dropped:
        degraded.append("v4_source_draft")
    if "v1_parser" in dropped and "retrieval_tm" not in dropped:
        degraded.append("v1_parser")
    imputed = sorted(
        imputed_feature_means(
            {name: 0.0 for name in bundle.required_features},
            dropped,
        )
    )
    return S4RuntimeReport(
        bundle_name=bundle.name,
        mode="ablation" if ablation is not None else "complete",
        ablation_name=ablation.name if ablation is not None else "",
        dropped_roles=dropped,
        skipped_components=skipped,
        degraded_components=degraded,
        imputed_features=imputed,
        generators=[
            name
            for name in bundle.generators
            if name != "v4_beam" or "v4_generator" not in dropped
        ],
        verified_artifact_count=verified,
        v4_generator_legacy_source_serialization=(
            bundle.v4_generator.legacy_source_serialization
            and bundle.v4_generator.binds_legacy_inference
            and "v4_generator" not in dropped
        ),
    )


def verify_s4_bundle(
    bundle: S4RuntimeBundle,
    roots: Mapping[str, Path],
    *,
    ablation: S4Ablation | None = None,
) -> S4RuntimeReport:
    """Verify the bundle. Raise when a requested complete run is short a piece."""
    if bundle.schema_version != BUNDLE_SCHEMA:
        msg = (
            f"unsupported S4 bundle schema {bundle.schema_version!r} "
            f"(expected {BUNDLE_SCHEMA})"
        )
        raise S4RuntimeIncomplete(msg)
    if bundle.mode != "complete":
        msg = (
            f"S4 bundle {bundle.name!r} must be mode 'complete'. "
            "Degraded runs pass an explicit S4Ablation at load time."
        )
        raise S4RuntimeIncomplete(msg)
    if not bundle.v4_generator.legacy_source_serialization:
        msg = "S4 bundle dropped legacy source serialization for v4_beam"
        raise S4RuntimeIncomplete(msg)
    if not bundle.v4_generator.binds_legacy_inference:
        msg = "S4 bundle dropped legacy-inference binding for v4_beam"
        raise S4RuntimeIncomplete(msg)
    drop_roles: list[str] = []
    if ablation is not None:
        name = ablation.name.strip()
        if not name:
            msg = "S4 ablation requires a non-empty name"
            raise S4RuntimeIncomplete(msg)
        if not ablation.drop_roles:
            msg = f"S4 ablation {name!r} must name at least one dropped role"
            raise S4RuntimeIncomplete(msg)
        unknown = sorted(set(ablation.drop_roles) - ALLOWED_DROP_ROLES)
        if unknown:
            msg = f"S4 ablation {name!r} has unknown roles: {unknown}"
            raise S4RuntimeIncomplete(msg)
        if "selector" in ablation.drop_roles:
            msg = "S4 ablation cannot drop the selector"
            raise S4RuntimeIncomplete(msg)
        drop_roles = list(ablation.drop_roles)
    skip_roles = skipped_artifact_roles(drop_roles)
    problems: list[str] = []
    verified = 0
    for art in bundle.artifacts:
        if art.role in skip_roles:
            continue
        problem = _check_artifact(art, roots)
        if problem is None:
            verified += 1
        else:
            problems.append(problem)
    problems.extend(_check_globs(bundle, roots, skip_roles=skip_roles))
    if problems:
        listed = "\n- ".join(problems)
        mode = f"ablation {ablation.name!r}" if ablation is not None else "complete"
        msg = (
            f"S4 runtime bundle {bundle.name!r} is incomplete in {mode} mode "
            f"({len(problems)} problem(s)). Missing selector, tagger, TM, v1, "
            "or v4 artifacts are not dropped silently. Pass an explicit "
            f"S4Ablation to run without a named component.\n- {listed}"
        )
        raise S4RuntimeIncomplete(msg)
    report = _report_for(bundle, ablation=ablation, verified=verified)
    if ablation is None and "v4_beam" not in bundle.generators:
        msg = f"S4 bundle {bundle.name!r} is complete-mode but omits v4_beam"
        raise S4RuntimeIncomplete(msg)
    return report


def load_bundle(path: Path) -> S4RuntimeBundle:
    if not path.is_file():
        msg = f"missing S4 runtime bundle {path}"
        raise S4RuntimeIncomplete(msg)
    try:
        return S4RuntimeBundle.load_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        msg = f"unreadable S4 runtime bundle {path}: {exc}"
        raise S4RuntimeIncomplete(msg) from exc


def artifact_paths(
    bundle: S4RuntimeBundle,
    roots: Mapping[str, Path],
    *,
    role: str,
    suffix: str = "",
) -> list[Path]:
    """Absolute paths for one role, optionally filtered by a filename suffix."""
    paths: list[Path] = []
    for art in bundle.artifacts:
        if art.role != role:
            continue
        if suffix and not art.path.endswith(suffix) and suffix not in art.path:
            continue
        paths.append(roots[art.root] / art.path)
    return paths


def selector_matches_bundle(
    selector: Mapping[str, Any],
    bundle: S4RuntimeBundle,
) -> None:
    """Refuse a selector whose generators or features differ from the bundle."""
    generators = list(selector.get("generators") or [])
    features = list(selector.get("feature_names") or [])
    if generators != bundle.generators:
        msg = (
            "s4-selector.json generators do not match the runtime bundle: "
            f"selector={generators} bundle={bundle.generators}"
        )
        raise S4RuntimeIncomplete(msg)
    if features != bundle.required_features:
        msg = (
            "s4-selector.json feature_names do not match the runtime bundle "
            f"({len(features)} vs {len(bundle.required_features)})"
        )
        raise S4RuntimeIncomplete(msg)
    if len(features) != 26:
        msg = f"promoted S4 selector has {len(features)} features, expected 26"
        raise S4RuntimeIncomplete(msg)
