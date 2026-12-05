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

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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
from zetodos_thomas.neural.s4_runtime import (
    S4Ablation,
    S4RuntimeIncomplete,
    S4RuntimeReport,
    imputed_feature_means,
    load_bundle,
    model_roots,
    selector_matches_bundle,
    verify_s4_bundle,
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


def _is_lfs_pointer(path: Path) -> bool:
    """Return True if ``path`` is an unmaterialized Git LFS pointer file."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size > 1024:
            return False
        with path.open("rb") as fh:
            return fh.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
    except OSError:
        return False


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


def apply_exported_s4_selector(
    candidates: Sequence[ScoredCandidate],
    config: S4SelectorConfig,
    *,
    has_v4: bool,
    v5_selected_text: str = "",
    imputed: Mapping[str, float] | None = None,
    enforce_hard_loans: bool = False,
) -> list[ScoredCandidate]:
    """Rank a shortlist with the exported selector weights.

    This is the production scoring path. A trained feature that is absent, and
    not named in ``imputed``, raises. Training means are not a silent default.
    """
    filled = dict(imputed or {})
    short_idxs, _supp = select_s4_support_and_shortlist(
        candidates,
        generators=config.generators,
        v5_selected_text=v5_selected_text,
        shortlist_k=config.shortlist_k,
        support_k=config.support_k,
        has_v4=has_v4,
    )
    scored_rows: list[tuple[int, float, float, ScoredCandidate]] = []
    for s_idx in short_idxs:
        cand = candidates[s_idx]
        feats = dict(cand.features)
        missing: list[str] = []
        total = 0.0
        for fn, w in config.raw_weights.items():
            if abs(w) < 1e-12:
                continue
            if fn in feats:
                val = float(feats[fn])
            elif fn in filled:
                val = float(filled[fn])
                feats[fn] = val
            else:
                missing.append(fn)
                continue
            total += w * val
        if missing:
            msg = (
                "trained S4 features missing from candidate "
                f"{cand.text!r}: {', '.join(missing)}. Refusing to substitute "
                "training means. Name the dropped component in an S4Ablation."
            )
            raise S4RuntimeIncomplete(msg)
        hl_ok = float(feats.get("hard_loan_ok", 1.0))
        rec = cand.model_copy(
            update={
                "stage": "s4_selector",
                "features": feats,
                "total_score": round(total, 6),
            }
        )
        scored_rows.append((s_idx, hl_ok, total, rec))

    enforce_hl = bool(config.enforce_hard_loan_guard and enforce_hard_loans)
    has_any_hl_ok = any(hl_ok >= 0.5 for _, hl_ok, _, _ in scored_rows)

    def _sort_key(
        item: tuple[int, float, float, ScoredCandidate],
    ) -> tuple[int, float, float, str]:
        _idx, hl_ok, total, rec = item
        hl_tier = 1 if (not enforce_hl or not has_any_hl_ok or hl_ok >= 0.5) else 0
        v5_g = float(rec.features.get("v5_fwd_geom_n", -1e9))
        return (hl_tier, total, v5_g, rec.text)

    scored_rows.sort(key=_sort_key, reverse=True)
    return [rec for _idx, _hl, _total, rec in scored_rows]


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
        runtime_report: S4RuntimeReport | None = None,
    ) -> None:
        self.config = config
        self.v5 = v5_decoder
        self.v4 = v4_decoder
        self.tagger = tagger
        self.verifier = verifier
        self.sense_scorer = sense_scorer
        self.exclude_synoptic_thomas = exclude_synoptic_thomas
        self.runtime_report = runtime_report or S4RuntimeReport.unverified()
        self.imputed_features = imputed_feature_means(
            config.feature_means,
            self.runtime_report.dropped_roles,
        )

        gen_set = set(config.generators)
        wants_v4 = "v4_beam" in gen_set
        if wants_v4 and v4_decoder is None and self.runtime_report.mode == "complete":
            msg = "complete S4 runtime includes v4_beam but no v4 decoder was loaded"
            raise S4RuntimeIncomplete(msg)
        if (
            wants_v4
            and v4_decoder is None
            and self.runtime_report.mode == "ablation"
            and "v4_generator" not in self.runtime_report.dropped_roles
        ):
            msg = (
                f"S4 ablation {self.runtime_report.ablation_name!r} left v4_beam "
                "enabled and did not load a v4 decoder"
            )
            raise S4RuntimeIncomplete(msg)
        pool_cfg = DiversePoolConfig(
            enable_wide_beam="v5_wide_beam" in gen_set,
            enable_per_seed="v5_per_seed" in gen_set,
            enable_eps_sample="v5_eps_sample" in gen_set,
            enable_sense_branch="v5_sense_branch" in gen_set,
            enable_v4_cross_gen=wants_v4 and v4_decoder is not None,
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
        ablation: S4Ablation | None = None,
    ) -> S4CandidateSelector:
        """Load the named S4 bundle. Incomplete runs raise.

        A missing bundle, selector, tagger, TM, v1 idiom/parser/draft, or v4
        weight (including a Git LFS pointer) does not disable S4 and does not
        substitute training means. Pass ``ablation`` to drop a named component
        and record that drop on the runtime report.
        """
        bundle_path = model_dir / "s4-runtime-bundle.json"
        selector_path = model_dir / "s4-selector.json"
        if not bundle_path.is_file() and selector_path.is_file():
            msg = (
                f"{selector_path.name} is present but {bundle_path.name} is "
                "missing. Refusing to run S4 without the runtime bundle."
            )
            raise S4RuntimeIncomplete(msg)
        if bundle_path.is_file() and not selector_path.is_file():
            msg = (
                f"{bundle_path.name} requires {selector_path.name}, which is "
                "missing. Refusing to disable S4."
            )
            raise S4RuntimeIncomplete(msg)
        if not bundle_path.is_file():
            msg = (
                "S4 load was requested but neither s4-runtime-bundle.json nor "
                f"s4-selector.json is in {model_dir}"
            )
            raise S4RuntimeIncomplete(msg)

        bundle = load_bundle(bundle_path)
        roots = model_roots(
            model_dir,
            v1_model_dir=v1_model_dir,
            v4_model_dir=v4_model_dir,
        )
        report = verify_s4_bundle(bundle, roots, ablation=ablation)
        config = S4SelectorConfig.load_json(selector_path)
        selector_matches_bundle(config.model_dump(), bundle)
        dropped = set(report.dropped_roles)
        v1_root = roots["model-v1"]
        v4_root = roots["model-v4"]

        tagger: KoineMorphTagger | None = None
        if "tagger" not in dropped:
            weight_paths = [
                roots["model-v5"] / art.path
                for art in bundle.artifacts
                if art.role == "tagger" and "-w-" in art.path
            ]
            tagger = KoineMorphTagger.load_shards(
                model_dir,
                prefix="morph-tagger",
                weight_paths=weight_paths,
            )

        idiom_table: IdiomAndValencyTable | None = None
        if "v1_idiom" not in dropped and "tagger" not in dropped:
            idiom_path = v1_root / "idiom-valency.json"
            idiom_table = IdiomAndValencyTable.load_json(idiom_path)

        verifier: BidirectionalSemanticVerifier | None = None
        if tagger is not None:
            verifier = BidirectionalSemanticVerifier(
                tagger=tagger,
                lexical_model=v5_decoder.lexical_model,
                ccl_lexicon=v5_decoder.ccl_lexicon,
                idiom_table=idiom_table,
                native_gloss_hints=v5_decoder.native_gloss_hints,
            )

        sense_scorer: RetrievalSenseScorer | None = None
        if "retrieval_tm" not in dropped and "v1_parser" not in dropped:
            shard_paths = [
                roots["model-v5"] / art.path
                for art in bundle.artifacts
                if art.role == "retrieval_tm"
                and art.path != "retrieval-tm-meta.json.gz"
            ]
            tm_index = BilingualRetrievalIndex.load_shards(
                model_dir,
                prefix="retrieval-tm",
                shard_paths=shard_paths,
            )
            parser_paths = [
                v1_root / art.path
                for art in bundle.artifacts
                if art.role == "v1_parser"
            ]
            ud_parser = CopticDependencyParser.load_shards(v1_root, paths=parser_paths)
            if ud_parser is None:
                msg = f"v1 dependency parser shards missing under {v1_root}"
                raise S4RuntimeIncomplete(msg)
            sense_scorer = RetrievalSenseScorer(
                tm_index,
                morph_tagger=tagger,
                analyzer_inflector=v5_decoder.inflector,
                ud_parser=ud_parser,
            )

        v4_decoder: NeuralKoineDecoder | None = None
        if "v4_beam" in set(config.generators) and "v4_generator" not in dropped:
            from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder

            v1_for_v4: Path | None = v1_root
            if "v1_draft" in dropped:
                v1_for_v4 = model_dir / ".s4-ablation-no-v1-draft"
            v4_decoder = NeuralKoineDecoder.from_model_dir(
                v4_root,
                v1_model_dir=v1_for_v4,
                device=device,
                enable_s4=False,
            )

        loaded = cls(
            config=config,
            v5_decoder=v5_decoder,
            v4_decoder=v4_decoder,
            tagger=tagger,
            verifier=verifier,
            sense_scorer=sense_scorer,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
            runtime_report=report,
        )
        loaded.imputed_features = imputed_feature_means(
            config.feature_means,
            report.dropped_roles,
        )
        return loaded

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

        for cand in candidates:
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

        for s_idx in short_idxs:
            cand = candidates[s_idx]
            cand.features["unified_mbr_utility"] = round(mbr_map.get(s_idx, 0.0), 6)
            if self.verifier is not None:
                sem_f = self.verifier.verify(morphemes, cand.text).to_features()
                for fk, fv in sem_f.items():
                    cand.features[fk] = float(fv)
            if self.sense_scorer is not None:
                sense_f = self.sense_scorer.score_candidate(
                    morphemes,
                    cand.text,
                    exclude_synoptic_thomas=self.exclude_synoptic_thomas,
                ).to_feature_dict()
                for fk, fv in sense_f.items():
                    cand.features[fk] = float(fv)

        imputed = dict(self.imputed_features)
        if self.runtime_report.mode == "unverified":
            for fn, mean in self.config.feature_means.items():
                imputed.setdefault(fn, float(mean))
        records_out_ranked = apply_exported_s4_selector(
            candidates,
            self.config,
            has_v4=has_v4,
            v5_selected_text=sel_norm,
            imputed=imputed,
            enforce_hard_loans=bool(hard_loans),
        )

        ranked_beams: list[tuple[list[int], str, float]] = []
        records_out: list[ScoredCandidate] = []
        for rec in records_out_ranked:
            total = float(rec.total_score or 0.0)
            model_txt = self.v5._norm_model_greek(rec.text)
            if not model_txt:
                continue
            seq = self.v5.tokenizer.encode(model_txt)
            ranked_beams.append((seq, model_txt, total))
            records_out.append(rec)

        return ranked_beams, records_out
