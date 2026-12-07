# SPDX-License-Identifier: Apache-2.0
"""Promoted offline S4 diverse-generation + multi-signal Bradley-Terry selector.

Zero-retrain production inference upgrade for ``model-v5``:
  1. Pools diverse hypotheses across 5 fast pure-neural generators:
     ``v5_beam8`` + ``v4_beam`` + ``v5_sense_branch`` + ``v5_per_seed`` +
     ``v5_eps_sample`` (KV-cached, shared encoder caches).
  2. Runs batched cross-generation neural scoring (``v5`` arith/geom/seed_std,
     ``v5`` reverse noisy channel, ``v5`` 6L LM, sibling ``v4`` forward + 4L LM).
  3. Builds a diverse top-32 shortlist & top-64 MBR support and scores the
     shortlist with:
       - Unified multi-generator Koine MBR utility (``tau=0.10``),
       - Sealed ``BidirectionalSemanticVerifier`` (7 orthogonal linguistic axes,
         12 bounded features),
       - Sealed ``RetrievalSenseScorer`` (phrase TM, UD dep TM, contextual sense),
       - Hard-loanword integrity check.
  4. Selects the winning translation via the strictly NT-Dev-51 5-fold CV
     L2-regularized Pairwise Bradley-Terry linear model (``s4-selector.json``).

Strictly offline and sealed from ``eval`` and ``fragments``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from zetodos_thomas.lexicon.bilingual_tm import (
    BilingualRetrievalIndex,
    RetrievalSenseScorer,
)
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.morphology.ud_parser import CopticDependencyParser
from zetodos_thomas.neural.constrained_beam import (
    ConstraintTrie,
    satisfies_hard_loans,
)
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.diverse_pooler import (
    DiverseCandidatePooler,
    DiversePoolConfig,
    RawHypothesis,
)
from zetodos_thomas.neural.mbr_utility import (
    CandidateAnalysis,
    analyze_greek_candidate,
    koine_mbr_utility,
)
from zetodos_thomas.schemas.candidate_trace import ScoredCandidate
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

if TYPE_CHECKING:
    from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder

_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/"
_DEFAULT_S4_GENERATORS: tuple[str, ...] = (
    "v5_beam8",
    "v4_beam",
    "v5_sense_branch",
    "v5_per_seed",
    "v5_eps_sample",
)
S4_MANIFEST_FILENAME = "s4-runtime-manifest.json"
S4_SELECTOR_FILENAME = "s4-selector.json"
S4_DEFAULT_BUNDLE_ID = "model-v5-s4-v1"
S4Mode = Literal["strict", "degraded", "off"]

# Globs the strict decoder and Coptic analyzer actually enumerate. A file that
# matches one of these and is absent from the manifest is loaded anyway, so
# verification must reject it.
_LOADED_INVENTORY_GLOBS: dict[str, tuple[str, ...]] = {
    "v5_base": (
        "forward-*.safetensors",
        "accent-uni-*.json",
        "greek-analyzer-*.json",
        "greek-paradigms-*.json",
        "lemma-align-*.json",
        "lemma-ctx-*.json",
        "coptic-groups-*.json",
        "coptic-stems-*.json",
        "coptic-ud-*.json",
    ),
    "v4_aux": (
        "forward-*.safetensors",
        "accent-uni-*.json",
        "greek-analyzer-*.json",
        "greek-paradigms-*.json",
        "lemma-align-*.json",
        "lemma-ctx-*.json",
    ),
    "v1_aux": (
        "greek-paradigms-*.json",
        "lemma-align-*.json",
        "lemma-ctx-*.json",
        "koine-lm-*.json",
        "coptic-ud-*.json",
    ),
}
# Single files the decoder or S4 loader consumes whenever they exist.
_LOADED_IF_PRESENT: dict[str, tuple[str, ...]] = {
    "v5_base": (
        "reverse.safetensors",
        "koine-lm.safetensors",
        "koine-lm-config.json",
        "coptic-meta.json",
        "greek-meta.json",
        "greek-known-lemmas.json",
        "native-gloss-hints.json",
        "rerank-weights.json",
        "idiom-valency.json",
    ),
    "v4_aux": (
        "reverse.safetensors",
        "koine-lm.safetensors",
        "koine-lm-config.json",
        "greek-meta.json",
        "greek-known-lemmas.json",
        "native-gloss-hints.json",
        "rerank-weights.json",
    ),
    "v1_aux": (
        "greek-meta.json",
        "decoder-weights.json",
    ),
}


def resolve_public_s4_mode(*, is_v5: bool, requested: str | None) -> S4Mode | None:
    """Return the S4 mode for a public v5 command.

    ``reconstruct`` and ``eval`` advertise strict as the model-v5 default.
    That default applies even when both S4 metadata files have been removed.
    ``requested="off"`` or ``"degraded"`` stays explicit. Other tracks keep
    ``None`` so the library loader does not turn S4 on.
    """
    if requested == "strict" or requested == "degraded" or requested == "off":
        return requested
    if is_v5:
        return "strict"
    return None


S4ComponentKind = Literal[
    "selector",
    "morph_tagger",
    "retrieval_tm",
    "v5_base",
    "v1_aux",
    "v4_aux",
]


class S4BundleError(FileNotFoundError):
    """Raised when a strict or requested S4 runtime bundle is incomplete or invalid."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_lfs_pointer(path: Path) -> tuple[str, int] | None:
    """Return ``(sha256, size_bytes)`` if ``path`` is a Git LFS pointer, else None."""
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > 1024:
            return None
        raw = path.read_bytes()
        if not raw.startswith(_LFS_POINTER_PREFIX):
            return None
        oid_sha = ""
        size_b = -1
        for line in raw.decode("utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("oid sha256:"):
                oid_sha = s.removeprefix("oid sha256:").strip()
            elif s.startswith("size "):
                try:
                    size_b = int(s.removeprefix("size ").strip())
                except ValueError:
                    size_b = -1
        if len(oid_sha) == 64 and size_b >= 0:
            return oid_sha, size_b
        return ("", -1)
    except OSError:
        return None


def _is_lfs_pointer(path: Path) -> bool:
    """Return True if ``path`` is an unmaterialized Git LFS pointer file."""
    return parse_lfs_pointer(path) is not None


class S4ArtifactEntry(BaseModel):
    """One required file inside a named S4 runtime bundle."""

    path: str
    sha256: str
    size_bytes: int
    component: S4ComponentKind
    is_lfs: bool = False


class S4RuntimeStatus(BaseModel):
    """Explicit runtime status of S4 selection on a loaded neural decoder."""

    bundle_id: str = ""
    mode: S4Mode = "off"
    active: bool = False
    verified_complete: bool = False
    degraded: bool = False
    missing_or_disabled_components: list[str] = Field(default_factory=list)
    active_generators: list[str] = Field(default_factory=list)
    manifest_sha256: str | None = None


class S4RuntimeManifest(BaseModel):
    """Complete, hash-verified artifact manifest for a named S4 runtime bundle."""

    schema_version: str = "s4-runtime-manifest-v1"
    bundle_id: str = S4_DEFAULT_BUNDLE_ID
    selector_file: str = S4_SELECTOR_FILENAME
    morph_tagger_prefix: str = "morph-tagger"
    retrieval_tm_prefix: str = "retrieval-tm"
    v1_aux_dir: str = "../model-v1"
    v4_aux_dir: str = "../model-v4"
    artifacts: list[S4ArtifactEntry] = Field(default_factory=list)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> S4RuntimeManifest:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def expected_shards_for(self, component: S4ComponentKind) -> dict[str, str]:
        """Return ``{filename: sha256}`` for all artifacts of ``component``."""
        return {
            Path(a.path).name: a.sha256
            for a in self.artifacts
            if a.component == component
        }

    def resolve_artifact_path(
        self,
        entry: S4ArtifactEntry,
        model_dir: Path,
        *,
        v1_model_dir: Path | None = None,
        v4_model_dir: Path | None = None,
    ) -> Path:
        if entry.component == "v1_aux" and v1_model_dir is not None:
            return v1_model_dir / Path(entry.path).name
        if entry.component == "v4_aux" and v4_model_dir is not None:
            return v4_model_dir / Path(entry.path).name
        return (model_dir / entry.path).resolve()

    def verify_bundle(
        self,
        model_dir: Path,
        *,
        v1_model_dir: Path | None = None,
        v4_model_dir: Path | None = None,
        verify_hashes: bool = True,
        allow_lfs_pointers: bool = False,
    ) -> list[str]:
        """Verify every declared artifact exists, is materialized, and matches SHA-256.

        Returns a list of human-readable error strings (empty iff complete and valid).
        When ``allow_lfs_pointers=True`` (for non-LFS CI validation), LFS pointer files
        have their declared ``oid sha256`` and ``size`` checked against the manifest.
        """
        errors: list[str] = []
        if not self.artifacts:
            errors.append(f"S4 manifest '{self.bundle_id}' declares zero artifacts")
            return errors
        for entry in self.artifacts:
            p = self.resolve_artifact_path(
                entry,
                model_dir,
                v1_model_dir=v1_model_dir,
                v4_model_dir=v4_model_dir,
            )
            if not p.is_file():
                errors.append(
                    f"[{entry.component}] missing required artifact: {entry.path} "
                    f"(resolved: {p})"
                )
                continue
            ptr = parse_lfs_pointer(p)
            if ptr is not None:
                if not allow_lfs_pointers:
                    errors.append(
                        f"[{entry.component}] unmaterialized Git LFS pointer: "
                        f"{entry.path} (run `git lfs pull`)"
                    )
                    continue
                if verify_hashes:
                    oid_sha, ptr_size = ptr
                    if oid_sha != entry.sha256 or ptr_size != entry.size_bytes:
                        errors.append(
                            f"[{entry.component}] Git LFS pointer mismatch for "
                            f"{entry.path}: expected ({entry.sha256}, "
                            f"{entry.size_bytes}), got ({oid_sha}, {ptr_size})"
                        )
                continue
            if verify_hashes:
                got_size = p.stat().st_size
                if got_size != entry.size_bytes:
                    errors.append(
                        f"[{entry.component}] size mismatch for {entry.path}: "
                        f"expected {entry.size_bytes} bytes, got {got_size}"
                    )
                    continue
                got_sha = _sha256_file(p)
                if got_sha != entry.sha256:
                    errors.append(
                        f"[{entry.component}] SHA-256 mismatch for {entry.path}: "
                        f"expected {entry.sha256}, got {got_sha}"
                    )
        errors.extend(
            self._inventory_errors(
                model_dir,
                v1_model_dir=v1_model_dir,
                v4_model_dir=v4_model_dir,
            )
        )
        return errors

    def _component_dir(
        self,
        component: str,
        model_dir: Path,
        *,
        v1_model_dir: Path | None,
        v4_model_dir: Path | None,
    ) -> Path:
        if component == "v4_aux":
            if v4_model_dir is not None:
                return v4_model_dir
            return (model_dir / self.v4_aux_dir).resolve()
        if component == "v1_aux":
            if v1_model_dir is not None:
                return v1_model_dir
            return (model_dir / self.v1_aux_dir).resolve()
        return model_dir

    def coptic_analyzer_names(self) -> set[str]:
        """Filenames of the v5 source analyzer shards declared by this manifest."""
        names: set[str] = set()
        for entry in self.artifacts:
            if entry.component != "v5_base":
                continue
            name = Path(entry.path).name
            if (
                name == "coptic-meta.json"
                or name.startswith("coptic-groups-")
                or name.startswith("coptic-stems-")
            ):
                names.add(name)
        return names

    def _inventory_errors(
        self,
        model_dir: Path,
        *,
        v1_model_dir: Path | None,
        v4_model_dir: Path | None,
    ) -> list[str]:
        """Reject files the strict path would load that the manifest omits."""
        errors: list[str] = []
        declared: dict[str, set[str]] = {}
        for entry in self.artifacts:
            declared.setdefault(entry.component, set()).add(Path(entry.path).name)
        for component, patterns in _LOADED_INVENTORY_GLOBS.items():
            root = self._component_dir(
                component,
                model_dir,
                v1_model_dir=v1_model_dir,
                v4_model_dir=v4_model_dir,
            )
            if not root.is_dir():
                continue
            known = declared.get(component, set())
            for pattern in patterns:
                found = {p.name for p in root.glob(pattern) if p.is_file()}
                expected = {name for name in known if fnmatch.fnmatch(name, pattern)}
                extra = sorted(found - expected)
                if extra:
                    errors.append(
                        f"[{component}] unexpected loaded shard matching {pattern}: "
                        f"{extra} (not in the verified manifest)"
                    )
        for component, names in _LOADED_IF_PRESENT.items():
            root = self._component_dir(
                component,
                model_dir,
                v1_model_dir=v1_model_dir,
                v4_model_dir=v4_model_dir,
            )
            if not root.is_dir():
                continue
            known = declared.get(component, set())
            for name in names:
                if (root / name).is_file() and name not in known:
                    errors.append(
                        f"[{component}] {name} is loaded when present but is "
                        "omitted from the verified manifest"
                    )
        if model_dir.is_dir():
            for component, pattern in (
                ("morph_tagger", f"{self.morph_tagger_prefix}-*.json.gz"),
                ("retrieval_tm", f"{self.retrieval_tm_prefix}-*.json.gz"),
            ):
                known = declared.get(component, set())
                found = {p.name for p in model_dir.glob(pattern) if p.is_file()}
                extra = sorted(found - known)
                if extra:
                    errors.append(
                        f"[{component}] unexpected shard matching {pattern}: "
                        f"{extra} (not in the verified manifest)"
                    )
        return errors

    @classmethod
    def build_for_dirs(
        cls,
        model_dir: Path,
        *,
        v1_model_dir: Path,
        v4_model_dir: Path,
        bundle_id: str = S4_DEFAULT_BUNDLE_ID,
        selector_file: str = S4_SELECTOR_FILENAME,
        morph_tagger_prefix: str = "morph-tagger",
        retrieval_tm_prefix: str = "retrieval-tm",
    ) -> S4RuntimeManifest:
        """Build a complete hash-verified manifest from materialized model dirs."""
        entries: list[S4ArtifactEntry] = []

        def _add(
            file_path: Path,
            rel_str: str,
            component: S4ComponentKind,
        ) -> None:
            if not file_path.is_file():
                raise S4BundleError(
                    f"Cannot build S4 manifest: missing [{component}] {file_path}"
                )
            if _is_lfs_pointer(file_path):
                raise S4BundleError(
                    f"Cannot build S4 manifest from unmaterialized Git LFS pointer: "
                    f"[{component}] {file_path}"
                )
            entries.append(
                S4ArtifactEntry(
                    path=rel_str,
                    sha256=_sha256_file(file_path),
                    size_bytes=file_path.stat().st_size,
                    component=component,
                    is_lfs=file_path.suffix in {".safetensors", ".model"},
                )
            )

        # 1. Selector config
        _add(model_dir / selector_file, selector_file, "selector")

        # 2. Morph tagger shards
        mt_paths = sorted(model_dir.glob(f"{morph_tagger_prefix}-*.json.gz"))
        if not mt_paths:
            raise S4BundleError(
                f"No morph-tagger shards ({morph_tagger_prefix}-*.json.gz) in "
                f"{model_dir}"
            )
        for p in mt_paths:
            _add(p, p.name, "morph_tagger")

        # 3. Retrieval TM shards
        tm_paths = sorted(model_dir.glob(f"{retrieval_tm_prefix}-*.json.gz"))
        if not tm_paths:
            raise S4BundleError(
                f"No retrieval-tm shards ({retrieval_tm_prefix}-*.json.gz) in "
                f"{model_dir}"
            )
        for p in tm_paths:
            _add(p, p.name, "retrieval_tm")

        # 4. Core model-v5 runtime artifacts
        v5_patterns = (
            "training-provenance.json",
            "seq2seq-config.json",
            "koine-lm-config.json",
            "rerank-weights.json",
            "ccl-loanwords.json",
            "native-gloss-hints.json",
            "tokenizer.model",
            "tokenizer.vocab",
            "forward-*.safetensors",
            "reverse.safetensors",
            "koine-lm.safetensors",
            "coptic-ud-*.json",
            "coptic-meta.json",
            "coptic-groups-*.json",
            "coptic-stems-*.json",
            "greek-*.json",
            "lemma-*.json",
        )
        seen_v5: set[str] = set()
        for pat in v5_patterns:
            matched = sorted(model_dir.glob(pat))
            if not matched:
                raise S4BundleError(
                    f"Missing required model-v5 artifact matching {pat!r} in "
                    f"{model_dir}"
                )
            for p in matched:
                if p.name not in seen_v5:
                    seen_v5.add(p.name)
                    _add(p, p.name, "v5_base")

        # 5. Auxiliary model-v1 runtime artifacts (idiom-valency + v4 <V1_DRAFT>)
        v1_rel = Path("..") / v1_model_dir.name
        v1_patterns = (
            "training-provenance.json",
            "decoder-weights.json",
            "idiom-valency.json",
            "ccl-loanwords.json",
            "coptic-ud-*.json",
            "greek-*.json",
            "lemma-*.json",
            "koine-lm-*.json",
        )
        seen_v1: set[str] = set()
        for pat in v1_patterns:
            matched = sorted(v1_model_dir.glob(pat))
            if not matched:
                raise S4BundleError(
                    f"Missing required model-v1 aux artifact matching {pat!r} in "
                    f"{v1_model_dir}"
                )
            for p in matched:
                if p.name not in seen_v1:
                    seen_v1.add(p.name)
                    _add(p, (v1_rel / p.name).as_posix(), "v1_aux")

        # 6. Auxiliary model-v4 neural cross-generator & cross-scorer artifacts
        v4_rel = Path("..") / v4_model_dir.name
        v4_patterns = (
            "training-provenance.json",
            "seq2seq-config.json",
            "koine-lm-config.json",
            "rerank-weights.json",
            "ccl-loanwords.json",
            "native-gloss-hints.json",
            "tokenizer.model",
            "tokenizer.vocab",
            "forward-*.safetensors",
            "reverse.safetensors",
            "koine-lm.safetensors",
            "greek-*.json",
            "lemma-*.json",
        )
        seen_v4: set[str] = set()
        for pat in v4_patterns:
            matched = sorted(v4_model_dir.glob(pat))
            if not matched:
                raise S4BundleError(
                    f"Missing required model-v4 aux artifact matching {pat!r} in "
                    f"{v4_model_dir}"
                )
            for p in matched:
                if p.name not in seen_v4:
                    seen_v4.add(p.name)
                    _add(p, (v4_rel / p.name).as_posix(), "v4_aux")

        entries.sort(key=lambda e: (e.component, e.path))
        return cls(
            bundle_id=bundle_id,
            selector_file=selector_file,
            morph_tagger_prefix=morph_tagger_prefix,
            retrieval_tm_prefix=retrieval_tm_prefix,
            v1_aux_dir=v1_rel.as_posix(),
            v4_aux_dir=v4_rel.as_posix(),
            artifacts=entries,
        )


def verify_strict_s4_bundle(
    model_dir: Path,
    *,
    v1_model_dir: Path | None = None,
    v4_model_dir: Path | None = None,
    verify_hashes: bool = True,
) -> tuple[S4RuntimeManifest, str]:
    """Fail-closed verification of ``s4-runtime-manifest.json`` before loading files.

    Verifies manifest presence, selector presence, every declared artifact
    (size + SHA-256, rejecting unmaterialized Git LFS pointers), and loaded-file
    inventory (rejecting extra globbed shards or unverified override files).
    Returns ``(manifest, manifest_sha256)``.
    """
    manifest_path = model_dir / S4_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise S4BundleError(
            f"Strict S4 mode requires {manifest_path}, which is missing. "
            "Run `uv run python -m zetodos_thomas.experiments.bakeoff.promote_s4` "
            "to package the bundle, or pass `--s4-mode degraded` / `--s4-mode off` "
            "explicitly."
        )
    manifest = S4RuntimeManifest.load_json(manifest_path)
    manifest_sha = _sha256_file(manifest_path)
    cfg_path = model_dir / manifest.selector_file
    if not cfg_path.is_file():
        raise S4BundleError(
            f"Missing S4 selector config: {cfg_path}. Pass `--s4-mode off` to "
            "run base model-v5 beam decoding without S4."
        )
    resolved_v1 = v1_model_dir
    if resolved_v1 is None:
        cand_v1 = (model_dir / manifest.v1_aux_dir).resolve()
        if cand_v1.is_dir():
            resolved_v1 = cand_v1
    resolved_v4 = v4_model_dir
    if resolved_v4 is None:
        cand_v4 = (model_dir / manifest.v4_aux_dir).resolve()
        if cand_v4.is_dir():
            resolved_v4 = cand_v4

    bundle_errors = manifest.verify_bundle(
        model_dir,
        v1_model_dir=resolved_v1,
        v4_model_dir=resolved_v4,
        verify_hashes=verify_hashes,
        allow_lfs_pointers=False,
    )
    if bundle_errors:
        joined = "\n  - ".join(bundle_errors)
        raise S4BundleError(
            f"Incomplete or invalid S4 runtime bundle "
            f"'{manifest.bundle_id}' in {model_dir}:\n  - {joined}\n"
            "Materialize missing Git LFS weights (`git lfs pull`) or "
            "restore missing artifacts, or opt in explicitly with "
            "`--s4-mode degraded` or `--s4-mode off`."
        )
    return manifest, manifest_sha


def _softmax(scores: Sequence[float], tau: float) -> list[float]:
    if not scores:
        return []
    eff_tau = max(tau, 1e-6)
    scaled = [s / eff_tau for s in scores]
    m = max(scaled)
    exps = [math.exp(max(x - m, -60.0)) for x in scaled]
    z = sum(exps)
    if z <= 0.0:
        return [1.0 / len(scores)] * len(scores)
    return [e / z for e in exps]


class S4SelectorConfig(BaseModel):
    """Serializable configuration for the promoted S4 Bradley-Terry selector."""

    schema_version: str = "s4-selector-v1"
    name: str = "S4_promoted_v5_bt"
    selection_criterion: str = ""
    generators: list[str] = Field(default_factory=lambda: list(_DEFAULT_S4_GENERATORS))
    shortlist_k: int = 32
    support_k: int = 64
    mbr_tau: float = 0.10
    reg_c: float = 0.003
    enforce_hard_loan_guard: bool = True
    cv_objective: float = 0.0
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    nt_dev_unit_count: int = 0
    nt_dev_unit_ids: list[str] = Field(default_factory=list)
    feature_names: list[str] = Field(default_factory=list)
    feature_means: dict[str, float] = Field(default_factory=dict)
    feature_stds: dict[str, float] = Field(default_factory=dict)
    std_weights: dict[str, float] = Field(default_factory=dict)
    raw_weights: dict[str, float] = Field(default_factory=dict)
    converged: bool = True
    pair_count: int = 0

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> S4SelectorConfig:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _s1_anchor_score(cand: ScoredCandidate, *, has_v4: bool) -> float:
    f = cand.features
    v5_g = float(f.get("v5_fwd_geom_n", -1e9))
    v4_f = float(f.get("v4_fwd_n", -1e9)) if has_v4 else v5_g
    return (
        v5_g
        + v4_f
        + 0.65 * float(f.get("v5_rev_n", 0.0))
        + 0.08 * float(f.get("v5_lm_n", 0.0))
    )


def select_s4_support_and_shortlist(
    candidates: Sequence[ScoredCandidate],
    *,
    generators: Sequence[str],
    v5_selected_text: str = "",
    shortlist_k: int = 32,
    support_k: int = 64,
    has_v4: bool = True,
) -> tuple[list[int], list[int]]:
    """Build diverse top-32 scoring shortlist & top-64 MBR pseudo-reference support."""
    n = len(candidates)
    if n == 0:
        return [], []

    def _base_neural(idx: int) -> float:
        f = candidates[idx].features
        v5_g = float(f.get("v5_fwd_geom_n", -1e9))
        v4_f = float(f.get("v4_fwd_n", -1e9)) if has_v4 else v5_g
        return v5_g + v4_f + 0.08 * float(f.get("v5_lm_n", 0.0))

    ranked_all = sorted(
        range(n),
        key=lambda i: (
            _base_neural(i),
            float(candidates[i].features.get("v5_fwd_geom_n", -1e9)),
            candidates[i].text,
        ),
        reverse=True,
    )

    short_set: set[int] = set()
    short_list: list[int] = []

    def _add_short(idx: int) -> None:
        if idx not in short_set:
            short_set.add(idx)
            short_list.append(idx)

    # 1. Guarantee v5 baseline selected candidate
    sel_norm = normalize_greek_target(v5_selected_text)
    if sel_norm:
        for i, c in enumerate(candidates):
            if c.text == sel_norm:
                _add_short(i)
                break

    # 2. Guarantee top-1 by S1 anchor, top-1 by v5_fwd_geom_n, top-1 by v4_fwd_n
    _add_short(
        max(range(n), key=lambda i: _s1_anchor_score(candidates[i], has_v4=has_v4))
    )
    _add_short(
        max(
            range(n),
            key=lambda i: float(candidates[i].features.get("v5_fwd_geom_n", -1e9)),
        )
    )
    if has_v4:
        _add_short(
            max(
                range(n),
                key=lambda i: float(candidates[i].features.get("v4_fwd_n", -1e9)),
            )
        )

    # 3. Guarantee top-1 from each enabled generator + counterfactual sense views
    for gname in generators:
        flag = f"gen_{gname}"
        g_idxs = [
            i
            for i in ranked_all
            if float(candidates[i].features.get(flag, 0.0)) > 0.5
            or candidates[i].source_generator == gname
        ]
        if g_idxs:
            _add_short(g_idxs[0])

    for flag_key, k_keep in (("gen_sense_alt", 2), ("gen_gloss_masked", 1)):
        st_idxs = [
            i
            for i in ranked_all
            if float(candidates[i].features.get(flag_key, 0.0)) > 0.5
        ]
        for idx in st_idxs[:k_keep]:
            _add_short(idx)

    # 4. Fill remaining shortlist slots preferring hard_loan_ok candidates first
    for idx in ranked_all:
        if len(short_list) >= shortlist_k:
            break
        if float(candidates[idx].features.get("hard_loan_ok", 1.0)) >= 0.5:
            _add_short(idx)
    for idx in ranked_all:
        if len(short_list) >= shortlist_k:
            break
        _add_short(idx)

    short_list.sort(key=lambda i: _base_neural(i), reverse=True)

    # Support S_64 = shortlist union top neural consensus candidates up to support_k
    supp_set: set[int] = set(short_list)
    supp_list: list[int] = list(short_list)
    for idx in ranked_all:
        if len(supp_list) >= max(support_k, len(short_list)):
            break
        if idx not in supp_set:
            supp_set.add(idx)
            supp_list.append(idx)

    return short_list, supp_list


class S4CandidateSelector:
    """Offline production S4 diverse pooler + multi-signal Bradley-Terry reranker."""

    def __init__(
        self,
        *,
        config: S4SelectorConfig,
        v5_decoder: NeuralKoineDecoder,
        v4_decoder: NeuralKoineDecoder | None = None,
        tagger: KoineMorphTagger | None = None,
        verifier: BidirectionalSemanticVerifier | None = None,
        sense_scorer: RetrievalSenseScorer | None = None,
        exclude_synoptic_thomas: bool = False,
        max_analysis_cache: int = 16_384,
        s4_mode: S4Mode = "strict",
        status: S4RuntimeStatus | None = None,
    ) -> None:
        self.config = config
        self.v5 = v5_decoder
        self.v4 = v4_decoder
        self.tagger = tagger
        self.verifier = verifier
        self.sense_scorer = sense_scorer
        self.exclude_synoptic_thomas = exclude_synoptic_thomas
        self.s4_mode: S4Mode = s4_mode
        self.status: S4RuntimeStatus = status or S4RuntimeStatus(
            bundle_id=config.name,
            mode=s4_mode,
            active=True,
            verified_complete=False,
            degraded=s4_mode == "degraded",
            active_generators=list(config.generators),
        )

        gen_set = set(config.generators)
        pool_cfg = DiversePoolConfig(
            enable_wide_beam="v5_wide_beam" in gen_set,
            enable_per_seed="v5_per_seed" in gen_set,
            enable_eps_sample="v5_eps_sample" in gen_set,
            enable_sense_branch="v5_sense_branch" in gen_set,
            enable_v4_cross_gen=("v4_beam" in gen_set and v4_decoder is not None),
        )
        self.pooler = DiverseCandidatePooler(
            v5_decoder=v5_decoder,
            v4_decoder=v4_decoder,
            config=pool_cfg,
        )
        self._max_analysis_cache = max_analysis_cache
        self._analysis_cache: dict[str, CandidateAnalysis] = {}

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        v5_decoder: NeuralKoineDecoder,
        v1_model_dir: Path | None = None,
        v4_model_dir: Path | None = None,
        device: str = "cpu",
        exclude_synoptic_thomas: bool = False,
        s4_mode: S4Mode = "strict",
        verify_hashes: bool = True,
        preverified_manifest: tuple[S4RuntimeManifest, str] | None = None,
    ) -> S4CandidateSelector:
        """Load S4 selector runtime bundle from ``model_dir``.

        In ``s4_mode="strict"`` (default), requires a complete, hash-verified
        ``s4-runtime-manifest.json`` covering selector weights, all morph-tagger
        and retrieval-TM shards, ``model-v5`` core files, and required ``model-v1``
        / ``model-v4`` auxiliary dependencies. Any missing file, SHA-256 mismatch,
        or unmaterialized Git LFS pointer raises :class:`S4BundleError`.

        In ``s4_mode="degraded"``, loads available components, records every
        missing/disabled dependency in ``status.missing_or_disabled_components``,
        and emits an explicit runtime warning.
        """
        if s4_mode == "off":
            raise ValueError("S4CandidateSelector.from_model_dir cannot run with off")

        manifest_path = model_dir / S4_MANIFEST_FILENAME
        cfg_path = model_dir / S4_SELECTOR_FILENAME
        missing_notes: list[str] = []
        manifest: S4RuntimeManifest | None = None
        manifest_sha: str | None = None
        already_verified = False

        if preverified_manifest is not None and s4_mode == "strict":
            manifest, manifest_sha = preverified_manifest
            cfg_path = model_dir / manifest.selector_file
            already_verified = True
        elif s4_mode == "strict":
            manifest, manifest_sha = verify_strict_s4_bundle(
                model_dir,
                v1_model_dir=v1_model_dir,
                v4_model_dir=v4_model_dir,
                verify_hashes=verify_hashes,
            )
            cfg_path = model_dir / manifest.selector_file
            already_verified = True
        elif manifest_path.is_file():
            manifest = S4RuntimeManifest.load_json(manifest_path)
            manifest_sha = _sha256_file(manifest_path)
            cfg_path = model_dir / manifest.selector_file
        else:
            missing_notes.append(f"missing manifest: {S4_MANIFEST_FILENAME}")

        if not cfg_path.is_file():
            raise S4BundleError(
                f"Missing S4 selector config: {cfg_path}. Pass `--s4-mode off` to "
                "run base model-v5 beam decoding without S4."
            )

        # Resolve auxiliary directories from explicit args or manifest defaults
        resolved_v1 = v1_model_dir
        if resolved_v1 is None:
            cand_v1 = (
                (model_dir / manifest.v1_aux_dir).resolve()
                if manifest is not None
                else (model_dir.parent / "model-v1")
            )
            if cand_v1.is_dir():
                resolved_v1 = cand_v1

        resolved_v4 = v4_model_dir
        if resolved_v4 is None:
            cand_v4 = (
                (model_dir / manifest.v4_aux_dir).resolve()
                if manifest is not None
                else (model_dir.parent / "model-v4")
            )
            if cand_v4.is_dir():
                resolved_v4 = cand_v4

        if manifest is not None and not already_verified:
            bundle_errors = manifest.verify_bundle(
                model_dir,
                v1_model_dir=resolved_v1,
                v4_model_dir=resolved_v4,
                verify_hashes=verify_hashes,
                allow_lfs_pointers=False,
            )
            if bundle_errors:
                missing_notes.extend(bundle_errors)

        config = S4SelectorConfig.load_json(cfg_path)
        mt_prefix = (
            manifest.morph_tagger_prefix if manifest is not None else "morph-tagger"
        )
        tm_prefix = (
            manifest.retrieval_tm_prefix if manifest is not None else "retrieval-tm"
        )
        mt_expected: Mapping[str, str] | None = (
            manifest.expected_shards_for("morph_tagger")
            if (manifest is not None and s4_mode == "strict")
            else None
        )
        tm_expected: Mapping[str, str] | None = (
            manifest.expected_shards_for("retrieval_tm")
            if (manifest is not None and s4_mode == "strict")
            else None
        )

        # 1. Contextual Greek morphological tagger
        tagger: KoineMorphTagger | None = None
        if (model_dir / f"{mt_prefix}-meta.json.gz").is_file():
            try:
                tagger = KoineMorphTagger.load_shards(
                    model_dir,
                    prefix=mt_prefix,
                    expected_shards=mt_expected,
                    verify_hashes=verify_hashes and s4_mode == "strict",
                )
            except (FileNotFoundError, ValueError, OSError) as exc:
                if s4_mode == "strict":
                    raise S4BundleError(
                        f"Failed to load morph tagger shards from {model_dir}: {exc}"
                    ) from exc
                missing_notes.append(f"morph_tagger load error: {exc}")
        elif s4_mode == "strict":
            raise S4BundleError(
                f"Missing required morph tagger metadata in {model_dir}"
            )
        else:
            missing_notes.append("morph_tagger disabled (missing metadata shard)")

        # 2. Bidirectional Semantic Verifier (requires tagger + idiom-valency)
        verifier: BidirectionalSemanticVerifier | None = None
        if tagger is not None:
            idiom_table: IdiomAndValencyTable | None = None
            idiom_p = model_dir / "idiom-valency.json"
            if not idiom_p.is_file() and resolved_v1 is not None:
                idiom_p = resolved_v1 / "idiom-valency.json"
            if idiom_p.is_file():
                idiom_table = IdiomAndValencyTable.load_json(idiom_p)
            elif s4_mode == "strict":
                raise S4BundleError(
                    f"Strict S4 mode requires idiom-valency.json (checked {model_dir} "
                    f"and {resolved_v1})"
                )
            else:
                missing_notes.append("idiom_valency disabled (missing file)")
            verifier = BidirectionalSemanticVerifier(
                tagger=tagger,
                lexical_model=v5_decoder.lexical_model,
                ccl_lexicon=v5_decoder.ccl_lexicon,
                idiom_table=idiom_table,
                native_gloss_hints=v5_decoder.native_gloss_hints,
            )
        elif s4_mode == "strict":
            raise S4BundleError("Strict S4 mode requires BidirectionalSemanticVerifier")
        else:
            missing_notes.append("semantic_verifier disabled (no morph_tagger)")

        # 3. Multi-granularity Retrieval TM & Contextual Sense Scorer
        sense_scorer: RetrievalSenseScorer | None = None
        if (model_dir / f"{tm_prefix}-meta.json.gz").is_file():
            try:
                tm_index = BilingualRetrievalIndex.load_shards(
                    model_dir,
                    prefix=tm_prefix,
                    expected_shards=tm_expected,
                    verify_hashes=verify_hashes and s4_mode == "strict",
                )
                ud_parser: CopticDependencyParser | None = None
                if any(model_dir.glob("coptic-ud-*.json")):
                    ud_parser = CopticDependencyParser.load_shards(model_dir)
                elif resolved_v1 is not None and any(
                    resolved_v1.glob("coptic-ud-*.json")
                ):
                    ud_parser = CopticDependencyParser.load_shards(resolved_v1)
                if ud_parser is None:
                    if s4_mode == "strict":
                        raise S4BundleError(
                            f"Strict S4 mode requires coptic-ud-*.json shards "
                            f"(checked {model_dir} and {resolved_v1})"
                        )
                    missing_notes.append(
                        "ud_parser disabled (missing coptic-ud shards)"
                    )
                sense_scorer = RetrievalSenseScorer(
                    tm_index,
                    morph_tagger=tagger,
                    analyzer_inflector=v5_decoder.inflector,
                    ud_parser=ud_parser,
                )
            except (FileNotFoundError, ValueError, OSError) as exc:
                if s4_mode == "strict":
                    raise S4BundleError(
                        f"Failed to load retrieval TM shards from {model_dir}: {exc}"
                    ) from exc
                missing_notes.append(f"retrieval_tm load error: {exc}")
        elif s4_mode == "strict":
            raise S4BundleError(
                f"Missing required retrieval TM metadata in {model_dir}"
            )
        else:
            missing_notes.append("retrieval_tm disabled (missing metadata shard)")

        # 4. Auxiliary model-v4 cross-generator & cross-scorer (required in strict mode)
        v4_decoder: NeuralKoineDecoder | None = None
        v4_needed = "v4_beam" in set(config.generators) or any(
            abs(config.raw_weights.get(k, 0.0)) > 1e-12 for k in ("v4_fwd_n", "v4_lm_n")
        )
        if v4_needed:
            v4_tok = (resolved_v4 / "tokenizer.model") if resolved_v4 else None
            v4_fwds = (
                sorted(resolved_v4.glob("forward-*.safetensors"))
                if resolved_v4 is not None
                else []
            )
            v4_lm_p = (resolved_v4 / "koine-lm.safetensors") if resolved_v4 else None
            v4_ready = (
                resolved_v4 is not None
                and resolved_v4.is_dir()
                and (resolved_v4 / "seq2seq-config.json").is_file()
                and v4_tok is not None
                and v4_tok.is_file()
                and not _is_lfs_pointer(v4_tok)
                and bool(v4_fwds)
                and not any(_is_lfs_pointer(p) for p in v4_fwds)
                and v4_lm_p is not None
                and v4_lm_p.is_file()
                and not _is_lfs_pointer(v4_lm_p)
            )
            if v4_ready and resolved_v4 is not None:
                from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder

                v4_decoder = NeuralKoineDecoder.from_model_dir(
                    resolved_v4,
                    v1_model_dir=resolved_v1,
                    device=device,
                    s4_mode="off",
                    require_v1_draft=s4_mode == "strict",
                )
            elif s4_mode == "strict":
                raise S4BundleError(
                    f"Strict S4 mode requires materialized auxiliary model-v4 weights "
                    f"(resolved: {resolved_v4}). Run `git lfs pull` or pass "
                    "`--s4-mode degraded` explicitly."
                )
            else:
                missing_notes.append(
                    "v4_beam & v4_fwd_n/v4_lm_n disabled "
                    f"(unavailable at {resolved_v4})"
                )

        active_gens = [
            g for g in config.generators if (g != "v4_beam" or v4_decoder is not None)
        ]
        dedup_notes = list(dict.fromkeys(missing_notes))
        is_degraded = s4_mode == "degraded" and (
            bool(dedup_notes)
            or manifest is None
            or len(active_gens) < len(config.generators)
        )
        status = S4RuntimeStatus(
            bundle_id=(manifest.bundle_id if manifest is not None else config.name),
            mode=s4_mode,
            active=True,
            verified_complete=(
                s4_mode == "strict" and manifest is not None and not dedup_notes
            ),
            degraded=is_degraded,
            missing_or_disabled_components=dedup_notes,
            active_generators=active_gens,
            manifest_sha256=manifest_sha,
        )
        if is_degraded:
            warnings.warn(
                f"Running S4 selector in EXPLICIT DEGRADED mode "
                f"(active_generators={active_gens}; missing={dedup_notes}). "
                "Outputs are NOT comparable to canonical strict model-v5-s4-v1.",
                RuntimeWarning,
                stacklevel=2,
            )

        return cls(
            config=config,
            v5_decoder=v5_decoder,
            v4_decoder=v4_decoder,
            tagger=tagger,
            verifier=verifier,
            sense_scorer=sense_scorer,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
            s4_mode=s4_mode,
            status=status,
        )

    def _get_analysis(self, text: str) -> CandidateAnalysis:
        norm = normalize_greek_target(text)
        hit = self._analysis_cache.get(norm)
        if hit is not None:
            return hit
        if len(self._analysis_cache) >= self._max_analysis_cache:
            self._analysis_cache.clear()
        an = analyze_greek_candidate(
            norm, tagger=self.tagger, inflector=self.v5.inflector
        )
        self._analysis_cache[norm] = an
        return an

    def _compute_unified_mbr(
        self,
        candidates: Sequence[ScoredCandidate],
        short_idxs: Sequence[int],
        supp_idxs: Sequence[int],
    ) -> dict[int, float]:
        if not short_idxs or not supp_idxs:
            return {}
        has_v4 = self.v4 is not None
        logits: list[float] = []
        for c_idx in supp_idxs:
            f = candidates[c_idx].features
            v5_g = float(f.get("v5_fwd_geom_n", -2.0))
            sc = v5_g + float(f.get("v4_fwd_n", -2.0)) if has_v4 else v5_g
            logits.append(sc)
        probs = _softmax(logits, self.config.mbr_tau)

        supp_analyses = [self._get_analysis(candidates[j].text) for j in supp_idxs]
        supp_pos = {c_idx: pos for pos, c_idx in enumerate(supp_idxs)}

        out: dict[int, float] = {}
        for s_idx in short_idxs:
            ai = supp_analyses[supp_pos[s_idx]]
            u_sum = 0.0
            for j_pos, (j_idx, qj) in enumerate(zip(supp_idxs, probs, strict=True)):
                if s_idx == j_idx:
                    u_sum += qj
                else:
                    u = koine_mbr_utility(
                        ai,
                        supp_analyses[j_pos],
                        w_lem_lcs=0.45,
                        w_chrf=0.40,
                        w_morph_f1=0.15,
                    )
                    u_sum += qj * u
            out[s_idx] = u_sum
        return out

    def rerank_chunk(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        v5_beam8_hyps: Sequence[tuple[str, str]],
        v5_selected_text: str,
        constraints: Sequence[ConstraintTrie],
        domain_tag: str = "<DOM_NT>",
        unit: CopticUnit | None = None,
        unit_id: str = "",
        chunk_idx: int = 0,
    ) -> tuple[list[tuple[list[int], str, float]], list[ScoredCandidate]]:
        """Generate S4 diverse pool, score top-32 shortlist, and return ranked beams.

        Returns ``(ranked_beams, scored_shortlist_records)`` where each item of
        ``ranked_beams`` is ``(v5_token_ids, model_greek_text, s4_score)``.
        """
        extra_hyps: list[RawHypothesis] = []
        for raw_txt, stage in v5_beam8_hyps:
            norm = normalize_greek_target(raw_txt)
            if norm:
                extra_hyps.append(
                    RawHypothesis(
                        text=norm,
                        token_ids=None,
                        source_generator="v5_beam8",
                        stage=stage,
                    )
                )
        sel_norm = normalize_greek_target(v5_selected_text)
        if sel_norm and not any(h.text == sel_norm for h in extra_hyps):
            extra_hyps.append(
                RawHypothesis(
                    text=sel_norm,
                    token_ids=None,
                    source_generator="v5_beam8",
                    stage="v5_selected",
                )
            )

        pool_res = self.pooler.pool_chunk(
            morphemes,
            unit_id=unit_id,
            chunk_idx=chunk_idx,
            unit=unit,
            domain_tag=domain_tag,
            extra_hyps=extra_hyps,
            baseline_top1_hint=sel_norm,
        )
        candidates = pool_res.trace.candidates
        if not candidates:
            return [], []

        # Hard-loan integrity check on every candidate in the pool
        hard_loans = [ct for ct in constraints if ct.is_hard_loan]
        word_starts = self.v5.tokenizer.word_start_flags()
        eos_id = self.v5.tokenizer.eos_id
        has_v4 = self.v4 is not None
        mean_v4_fwd = float(self.config.feature_means.get("v4_fwd_n", -0.712074))
        mean_v4_lm = float(self.config.feature_means.get("v4_lm_n", -3.81326))

        for cand in candidates:
            if not has_v4:
                if self.s4_mode == "strict" and any(
                    abs(self.config.raw_weights.get(k, 0.0)) > 1e-12
                    for k in ("v4_fwd_n", "v4_lm_n")
                ):
                    raise S4BundleError(
                        "Strict S4 mode cannot substitute training means for missing "
                        "v4_fwd_n/v4_lm_n features."
                    )
                cand.features["v4_fwd_n"] = mean_v4_fwd
                cand.features["v4_lm_n"] = mean_v4_lm
            if not hard_loans:
                cand.features["hard_loan_ok"] = 1.0
            else:
                seq = (
                    cand.token_ids
                    if cand.token_ids is not None
                    else self.v5.tokenizer.encode(self.v5._norm_model_greek(cand.text))
                )
                ok = satisfies_hard_loans(seq, hard_loans, word_starts, eos_id=eos_id)
                cand.features["hard_loan_ok"] = 1.0 if ok else 0.0

        short_idxs, supp_idxs = select_s4_support_and_shortlist(
            candidates,
            generators=self.config.generators,
            v5_selected_text=sel_norm,
            shortlist_k=self.config.shortlist_k,
            support_k=self.config.support_k,
            has_v4=has_v4,
        )
        if not short_idxs:
            return [], []

        # Unified multi-generator Koine MBR utility
        mbr_map = self._compute_unified_mbr(candidates, short_idxs, supp_idxs)

        # Score top-32 shortlist with semantic verifier & retrieval sense scorer
        scored_rows: list[tuple[int, float, float, ScoredCandidate]] = []
        raw_weights = self.config.raw_weights
        feat_means = self.config.feature_means
        for s_idx in short_idxs:
            cand = candidates[s_idx]
            feats = dict(cand.features)
            feats["unified_mbr_utility"] = round(mbr_map.get(s_idx, 0.0), 6)

            if self.verifier is not None:
                sem_f = self.verifier.verify(morphemes, cand.text).to_features()
                for fk, fv in sem_f.items():
                    feats[fk] = float(fv)

            if self.sense_scorer is not None:
                sense_f = self.sense_scorer.score_candidate(
                    morphemes,
                    cand.text,
                    exclude_synoptic_thomas=self.exclude_synoptic_thomas,
                ).to_feature_dict()
                for fk, fv in sense_f.items():
                    feats[fk] = float(fv)

            total = 0.0
            for fn, w in raw_weights.items():
                if abs(w) < 1e-12:
                    continue
                if fn not in feats:
                    if self.s4_mode == "strict":
                        raise S4BundleError(
                            f"Strict S4 mode missing required feature {fn!r} "
                            f"on candidate {cand.text!r}; refusing silent mean "
                            "substitution."
                        )
                    val = float(feat_means.get(fn, 0.0))
                else:
                    val = float(feats[fn])
                total += w * val

            hl_ok = float(feats.get("hard_loan_ok", 1.0))
            rec = cand.model_copy(
                update={
                    "stage": "s4_selector",
                    "features": feats,
                    "total_score": round(total, 6),
                }
            )
            scored_rows.append((s_idx, hl_ok, total, rec))

        # Enforce hard-loan integrity guard (rank compliant hypotheses strictly first)
        enforce_hl = bool(self.config.enforce_hard_loan_guard and hard_loans)
        has_any_hl_ok = any(hl_ok >= 0.5 for _, hl_ok, _, _ in scored_rows)

        def _sort_key(
            item: tuple[int, float, float, ScoredCandidate],
        ) -> tuple[int, float, float, str]:
            _idx, hl_ok, total, rec = item
            hl_tier = 1 if (not enforce_hl or not has_any_hl_ok or hl_ok >= 0.5) else 0
            v5_g = float(rec.features.get("v5_fwd_geom_n", -1e9))
            return (hl_tier, total, v5_g, rec.text)

        scored_rows.sort(key=_sort_key, reverse=True)

        ranked_beams: list[tuple[list[int], str, float]] = []
        records_out: list[ScoredCandidate] = []
        for _idx, _hl_ok, total, rec in scored_rows:
            model_txt = self.v5._norm_model_greek(rec.text)
            if not model_txt:
                continue
            seq = self.v5.tokenizer.encode(model_txt)
            ranked_beams.append((seq, model_txt, total))
            records_out.append(rec)

        return ranked_beams, records_out
