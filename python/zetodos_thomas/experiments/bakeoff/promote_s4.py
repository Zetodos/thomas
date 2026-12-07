# SPDX-License-Identifier: Apache-2.0
"""Automated, deterministic promotion & provenance pipeline for ``model-v5`` S4.

Reproduces the complete promoted S4 runtime bundle under ``data/mappings/model-v5/``
strictly from the 51-verse NT ``dev`` partition (zero NT holdout, P.Oxy., Thomas,
or OT diagnostic access during fitting):

  1. Persists lossless, deterministic (``mtime=0``) sharded sidecars with
     embedded per-shard SHA-256 manifests:
       - ``morph-tagger-*.json.gz`` (from MorphGNT-train ``KoineMorphTagger``)
       - ``retrieval-tm-*.json.gz`` (clean NT/OT/Patristics ``BilingualRetrievalIndex``)
  2. Builds (or loads) the 51-verse NT ``dev`` candidate pool using the exact
     5 production pure-neural generators (``v5_beam8``, ``v4_beam``,
     ``v5_sense_branch``, ``v5_per_seed``, ``v5_eps_sample``) under the single
     unified inference engine, plus production shortlist, MBR utility,
     ``BidirectionalSemanticVerifier``, and ``RetrievalSenseScorer``.
  3. Fits the 26-feature L2-regularized Pairwise Bradley-Terry selector via
     5-fold contiguous-block CV (splitting NT Dev's 2 passages ``luke.6`` and
     ``john.3`` into 5 contiguous blocks) AND runs 2-fold whole-passage
     held-out sensitivity (train ``john.3`` -> val ``luke.6`` and vice versa).
  4. Exports ``s4-selector.json`` directly from the fitted selector and builds
     the complete hash-verified runtime bundle manifest
     ``s4-runtime-manifest.json`` (``model-v5-s4-v1``) covering ``model-v5``,
     sharded sidecars, ``model-v1`` aux (``idiom-valency.json`` + ``<V1_DRAFT>``),
     and ``model-v4`` aux weights.
  5. Boots the live strict production decoder, regenerates canonical outputs
     (``thomas-generated-v5.json``, ``eval-report-v5.json``), evaluates live S4
     on the 46-probe development challenge suite and the 46-verse
     parallel-row-excluded (44/46 Swete monolingually exposed) OT x LXX Tier 1
     diagnostic, and commits ``s4-promotion-provenance.json``.

Runnable via::

    uv run python -m zetodos_thomas.experiments.bakeoff.promote_s4 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    evaluate_nt_holdouts,
    evaluate_poxy_fragments_detailed,
)
from zetodos_thomas.eval.challenge_suite import (
    TIER_STRICT_BITEXT,
    BlindCorpusDataset,
    _reconstruct_v5_training_sets,
    build_challenge_probes,
    build_fresh_blind_corpus,
    evaluate_blind_corpus,
    evaluate_challenge_suite,
)
from zetodos_thomas.experiments.bakeoff.run_bakeoff import (
    BT_C_GRID,
    FULL_BT_FEATURES,
    BakeoffCandidate,
    FittedLinearSelector,
    UnifiedChunkPool,
    _load_unified_pools_jsonl,
    _precompute_nt_dev_units,
    _save_unified_pools_jsonl,
    assert_strict_nt_dev_only,
    fit_bt_selector_cv,
)
from zetodos_thomas.experiments.rerank.calibrate import (
    _load_nt_split_pairs,
    build_passage_grouped_folds,
    build_whole_passage_folds,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.bilingual_tm import (
    BilingualRetrievalIndex,
    RetrievalSenseScorer,
)
from zetodos_thomas.lexicon.idioms import IdiomAndValencyTable
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.morphology.semantic_verifier import BidirectionalSemanticVerifier
from zetodos_thomas.morphology.ud_parser import CopticDependencyParser
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.constrained_beam import (
    build_chunk_lexical_constraints,
    extract_coptic_negation_events,
    satisfies_hard_loans,
)
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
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
from zetodos_thomas.neural.s4_selector import (
    S4_DEFAULT_BUNDLE_ID,
    S4_MANIFEST_FILENAME,
    S4_SELECTOR_FILENAME,
    S4RuntimeManifest,
    S4SelectorConfig,
    select_s4_support_and_shortlist,
)
from zetodos_thomas.schemas.candidate_trace import ChunkTrace
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit

PROMOTED_S4_GENERATORS: tuple[str, ...] = (
    "v5_beam8",
    "v4_beam",
    "v5_sense_branch",
    "v5_per_seed",
    "v5_eps_sample",
)
PROMOTED_S4_FEATURES: tuple[str, ...] = tuple(
    fn for fn in FULL_BT_FEATURES if not fn.startswith("rt_")
)
PROMOTED_DEV_POOL_CACHE_REL = Path(
    "data/experiments/bakeoff/cache/promoted_s4_nt_dev_unified.jsonl"
)
PROMOTION_PROVENANCE_FILENAME = "s4-promotion-provenance.json"
DEFAULT_TAGGER_JSON_REL = Path("data/experiments/greek_tagger/morph_tagger.json")
DEFAULT_TM_GZ_REL = Path("data/experiments/retrieval_tm/tm_index.json.gz")
DEFAULT_BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")
DEFAULT_BAKEOFF_SUMMARY_REL = Path("data/experiments/bakeoff/bakeoff_summary.json")
GENERATED_THOMAS_V5_REL = Path("data/generated/thomas-generated-v5.json")
EVAL_REPORT_V5_REL = Path("data/generated/eval-report-v5.json")
RESIDUAL_SPOTLIGHT_THOMAS_IDS: tuple[str, ...] = (
    "thomas.0",
    "thomas.7",
    "thomas.96",
    "thomas.111",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_canonical_json(obj: object) -> str:
    payload = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def export_s4_selector_config(
    fitted: FittedLinearSelector,
    *,
    nt_dev_unit_ids: Sequence[str],
    generators: Sequence[str] = PROMOTED_S4_GENERATORS,
    shortlist_k: int = 32,
    support_k: int = 64,
    selection_criterion: str = (
        "Fit strictly on NT Dev (51 verses across luke.6 [30 vv] and john.3 [21 vv]) "
        "via 5-fold contiguous-block CV objective "
        "J = 0.45*ord_lem_f1 + 0.30*ord_surf_f1 + 0.25*chrf_pp "
        "(zero holdout, P.Oxy., Thomas, or OT diagnostic access); "
        "paired with 2-fold whole-passage held-out sensitivity in "
        "s4-promotion-provenance.json"
    ),
) -> S4SelectorConfig:
    """Losslessly convert a calibrated ``FittedLinearSelector`` to production config."""
    return S4SelectorConfig(
        schema_version="s4-selector-v1",
        name=fitted.name,
        selection_criterion=selection_criterion,
        generators=list(generators),
        shortlist_k=shortlist_k,
        support_k=support_k,
        mbr_tau=float(fitted.mbr_tau),
        reg_c=float(fitted.reg_c),
        enforce_hard_loan_guard=bool(fitted.enforce_hard_loan_guard),
        cv_objective=float(fitted.cv_objective),
        cv_metrics={k: float(v) for k, v in fitted.cv_metrics.items()},
        nt_dev_unit_count=len(nt_dev_unit_ids),
        nt_dev_unit_ids=list(nt_dev_unit_ids),
        feature_names=list(fitted.feature_names),
        feature_means={k: float(v) for k, v in fitted.feature_means.items()},
        feature_stds={k: float(v) for k, v in fitted.feature_stds.items()},
        std_weights={k: float(v) for k, v in fitted.std_weights.items()},
        raw_weights={k: float(v) for k, v in fitted.raw_weights.items()},
        converged=bool(fitted.converged),
        pair_count=int(fitted.pair_count),
    )


def build_promoted_nt_dev_pools(
    *,
    nt_dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    allowed_nt_dev_ids: set[str],
    v5_decoder: NeuralKoineDecoder,
    v4_decoder: NeuralKoineDecoder,
    tagger: KoineMorphTagger,
    verifier: BidirectionalSemanticVerifier,
    sense_scorer: RetrievalSenseScorer,
    generators: Sequence[str] = PROMOTED_S4_GENERATORS,
    shortlist_k: int = 32,
    support_k: int = 64,
) -> list[UnifiedChunkPool]:
    """Build exact 5-generator unified-engine NT Dev candidate pools for S4 fitting."""
    assert_strict_nt_dev_only(
        [cu.unit_id for cu, _ in nt_dev_pairs],
        allowed_nt_dev_ids,
        context="build_promoted_nt_dev_pools",
    )
    gen_set = set(generators)
    pooler = DiverseCandidatePooler(
        v5_decoder=v5_decoder,
        v4_decoder=v4_decoder,
        config=DiversePoolConfig(
            enable_wide_beam="v5_wide_beam" in gen_set,
            enable_per_seed="v5_per_seed" in gen_set,
            enable_eps_sample="v5_eps_sample" in gen_set,
            enable_sense_branch="v5_sense_branch" in gen_set,
            enable_v4_cross_gen="v4_beam" in gen_set,
        ),
    )
    word_starts = v5_decoder.tokenizer.word_start_flags()
    eos_id = v5_decoder.tokenizer.eos_id
    analysis_cache: dict[str, CandidateAnalysis] = {}

    def _get_analysis(txt: str) -> CandidateAnalysis:
        norm = normalize_greek_target(txt)
        hit = analysis_cache.get(norm)
        if hit is not None:
            return hit
        an = analyze_greek_candidate(
            norm, tagger=tagger, inflector=v5_decoder.inflector
        )
        analysis_cache[norm] = an
        return an

    pools: list[UnifiedChunkPool] = []
    t0 = time.perf_counter()
    for u_idx, (c_unit, _g_unit) in enumerate(nt_dev_pairs, start=1):
        traces: list[ChunkTrace] = []
        v5_decoder.decode_unit(c_unit, trace_out=traces)
        chunks = split_coptic_unit_for_neural(
            c_unit,
            max_morphemes=v5_decoder.weights.max_morphemes,
            min_tail_morphemes=v5_decoder.weights.min_tail_morphemes,
        )
        for ch_idx, ch_ms in enumerate(chunks):
            tr = traces[ch_idx] if ch_idx < len(traces) else None
            extra_hyps: list[RawHypothesis] = []
            sel_norm = normalize_greek_target(tr.selected_text if tr else "")
            if tr is not None:
                for sc in tr.candidates:
                    norm_t = normalize_greek_target(sc.text)
                    if norm_t:
                        extra_hyps.append(
                            RawHypothesis(
                                text=norm_t,
                                token_ids=None,
                                source_generator="v5_beam8",
                                stage=sc.stage,
                            )
                        )
            if sel_norm and not any(h.text == sel_norm for h in extra_hyps):
                extra_hyps.append(
                    RawHypothesis(
                        text=sel_norm,
                        token_ids=None,
                        source_generator="v5_beam8",
                        stage="v5_selected",
                    )
                )

            pool_res = pooler.pool_chunk(
                ch_ms,
                unit_id=c_unit.unit_id,
                chunk_idx=ch_idx,
                unit=c_unit,
                domain_tag="<DOM_NT>",
                extra_hyps=extra_hyps,
                baseline_top1_hint=sel_norm,
            )
            cands = pool_res.trace.candidates
            constraints = (
                build_chunk_lexical_constraints(
                    ch_ms,
                    ccl_lexicon=v5_decoder.ccl_lexicon,
                    inflector=v5_decoder.paradigm_inflector,
                    tokenizer=v5_decoder.tokenizer,
                    lexical_model=v5_decoder.lexical_model,
                    unaccented=v5_decoder._unaccented,
                    native_gloss_hints=v5_decoder.native_gloss_hints,
                    analyzer_inflector=v5_decoder.inflector,
                )
                if v5_decoder.weights.use_constrained_beam
                else []
            )
            hard_loans = [ct for ct in constraints if ct.is_hard_loan]
            hard_loan_labels = [ct.label for ct in hard_loans]

            for cand in cands:
                if not hard_loans:
                    cand.features["hard_loan_ok"] = 1.0
                else:
                    seq = (
                        cand.token_ids
                        if cand.token_ids is not None
                        else v5_decoder.tokenizer.encode(
                            v5_decoder._norm_model_greek(cand.text)
                        )
                    )
                    ok = satisfies_hard_loans(
                        seq, hard_loans, word_starts, eos_id=eos_id
                    )
                    cand.features["hard_loan_ok"] = 1.0 if ok else 0.0

            short_idxs, supp_idxs = select_s4_support_and_shortlist(
                cands,
                generators=generators,
                v5_selected_text=sel_norm,
                shortlist_k=shortlist_k,
                support_k=support_k,
                has_v4=True,
            )
            short_set = set(short_idxs)
            supp_set = set(supp_idxs)

            # Pairwise Koine MBR utility matrix [len(short_idxs) x len(supp_idxs)]
            supp_analyses = [_get_analysis(cands[j].text) for j in supp_idxs]
            supp_pos = {c_idx: pos for pos, c_idx in enumerate(supp_idxs)}
            mbr_mat: list[list[float]] = []
            for s_idx in short_idxs:
                ai = supp_analyses[supp_pos[s_idx]]
                row: list[float] = []
                for j_pos, j_idx in enumerate(supp_idxs):
                    if s_idx == j_idx:
                        row.append(1.0)
                    else:
                        row.append(
                            round(
                                koine_mbr_utility(
                                    ai,
                                    supp_analyses[j_pos],
                                    w_lem_lcs=0.45,
                                    w_chrf=0.40,
                                    w_morph_f1=0.15,
                                ),
                                6,
                            )
                        )
                mbr_mat.append(row)

            # Score shortlist with BidirectionalSemanticVerifier & RetrievalSenseScorer
            bake_cands: list[BakeoffCandidate] = []
            for c_idx, cand in enumerate(cands):
                feats = {k: float(v) for k, v in cand.features.items()}
                nosyn_feats: dict[str, float] = {}
                if c_idx in short_set:
                    sem_f = verifier.verify(ch_ms, cand.text).to_features()
                    for fk, fv in sem_f.items():
                        feats[fk] = float(fv)
                    sense_def = sense_scorer.score_candidate(
                        ch_ms, cand.text, exclude_synoptic_thomas=False
                    ).to_feature_dict()
                    for fk, fv in sense_def.items():
                        feats[fk] = float(fv)
                    sense_ns = sense_scorer.score_candidate(
                        ch_ms, cand.text, exclude_synoptic_thomas=True
                    ).to_feature_dict()
                    for fk, fv in sense_ns.items():
                        nosyn_feats[fk] = float(fv)
                gens_hit = [
                    g
                    for g in generators
                    if float(feats.get(f"gen_{g}", 0.0)) > 0.5
                    or cand.source_generator == g
                ]
                stages_hit = [cand.stage]
                for st_key in ("sense_alt", "gloss_masked"):
                    if float(feats.get(f"gen_{st_key}", 0.0)) > 0.5:
                        stages_hit.append(st_key)
                bake_cands.append(
                    BakeoffCandidate(
                        text=cand.text,
                        generators=sorted(set(gens_hit)),
                        stages=sorted(set(stages_hit)),
                        in_shortlist=c_idx in short_set,
                        in_support=c_idx in supp_set,
                        features=feats,
                        nosyn_features=nosyn_feats,
                    )
                )

            pools.append(
                UnifiedChunkPool(
                    unit_id=c_unit.unit_id,
                    chunk_idx=ch_idx,
                    coptic_seqs=[m.seq for m in ch_ms],
                    coptic_text=" ".join(m.norm for m in ch_ms if m.norm),
                    v5_selected_text=sel_norm,
                    hard_loan_labels=hard_loan_labels,
                    coptic_neg_count_fixed=len(extract_coptic_negation_events(ch_ms)),
                    total_pool_size=len(bake_cands),
                    shortlist_indices=short_idxs,
                    support_indices=supp_idxs,
                    mbr_utility_matrix=mbr_mat,
                    candidates=bake_cands,
                )
            )
        if u_idx % 10 == 0 or u_idx == len(nt_dev_pairs):
            dt = time.perf_counter() - t0
            print(
                f"[promote_s4] Built unified NT Dev pool: "
                f"{u_idx}/{len(nt_dev_pairs)} units ({dt:.1f}s)",
                flush=True,
            )
    return pools


def _count_jesus_and_names(units: Sequence[Any]) -> dict[str, Any]:
    nom = 0
    obl = 0
    acc = 0
    simon = 0
    salome = 0
    peje_total = 0
    peje_nom = 0
    for u in units:
        words = str(u.greek_text).split()
        for w in words:
            if w == "Ἰησοῦς":
                nom += 1
            elif w == "Ἰησοῦ":
                obl += 1
            elif w == "Ἰησοῦν":
                acc += 1
            elif w.startswith("Σίμων"):
                simon += 1
            elif w.startswith("Σαλώμη"):
                salome += 1
        c_txt = str(u.coptic_text)
        if "ⲡⲉϫⲉ ⲓⲥ" in c_txt or "ⲡⲉϫⲉ ⲓⲏⲥⲟⲩⲥ" in c_txt:
            peje_total += 1
            if "Ἰησοῦς" in words:
                peje_nom += 1
    return {
        "iesous_nom": nom,
        "iesou_oblique": obl,
        "iesoun_acc": acc,
        "iesous_total": nom + obl + acc,
        "simon_count": simon,
        "salome_count": salome,
        "peje_is_units_with_nom": f"{peje_nom}/{peje_total}",
    }


def _extract_wave3_ablation_summary(repo_root: Path) -> dict[str, Any]:
    """Extract compact Wave 3 selection & drop-one ablation summary if present."""
    p = repo_root / DEFAULT_BAKEOFF_SUMMARY_REL
    if not p.is_file():
        return {"available": False}
    raw = json.loads(p.read_text(encoding="utf-8"))
    systems_compact: dict[str, Any] = {}
    for sys_id, sdata in raw.get("systems", {}).items():
        if not isinstance(sdata, dict):
            continue
        systems_compact[sys_id] = {
            "nt_dev_oof": sdata.get("nt_dev_oof"),
            "nt_holdout": sdata.get("nt_holdout"),
            "poxy_conv_default": (sdata.get("poxy_default") or {}).get("convergent"),
            "poxy_nonsyn_default": (sdata.get("poxy_default") or {}).get(
                "non_synoptic"
            ),
            "poxy_conv_nosyn": (sdata.get("poxy_nosyn") or {}).get("convergent"),
            "poxy_nonsyn_nosyn": (sdata.get("poxy_nosyn") or {}).get("non_synoptic"),
            "challenge": sdata.get("challenge"),
            "tier1_ot_lxx": sdata.get("blind_tier1"),
        }
    return {
        "available": True,
        "source_path": str(DEFAULT_BAKEOFF_SUMMARY_REL),
        "source_sha256": _sha256_file(p),
        "winning_system_id": raw.get("winning_system_id"),
        "systems": systems_compact,
        "generator_ablation": raw.get("generator_ablation"),
        "feature_group_ablation": raw.get("feature_group_ablation"),
    }


def promote_s4_bundle(
    repo_root: Path,
    *,
    device: str = "cpu",
    rebuild_dev_pool: bool = False,
    dev_pool_path: Path | None = None,
    tagger_json_path: Path | None = None,
    tm_gz_path: Path | None = None,
    mbr_tau: float = 0.10,
    run_live_evals: bool = True,
    reuse_generated_reports: bool = False,
) -> dict[str, Any]:
    """Run complete reproducible promotion and emit committed provenance summary."""
    root = require_repo_root(repo_root)
    v1_dir = root / "data/mappings/model-v1"
    v4_dir = root / "data/mappings/model-v4"
    v5_dir = root / "data/mappings/model-v5"
    split_path = resolve_nt_split_path(root)
    split = load_nt_split(split_path)
    dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    dev_ids_ordered = [
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    ]

    # 1. Load & deterministically shard morph-tagger and retrieval-tm
    t_json = tagger_json_path or (root / DEFAULT_TAGGER_JSON_REL)
    tm_gz = tm_gz_path or (root / DEFAULT_TM_GZ_REL)
    if not t_json.is_file():
        raise FileNotFoundError(
            f"Missing trained morph tagger at {t_json}; run "
            "`uv run python -m zetodos_thomas.morphology.greek_tagger` first."
        )
    if not tm_gz.is_file():
        raise FileNotFoundError(
            f"Missing built retrieval TM at {tm_gz}; run "
            "`uv run python -m zetodos_thomas.experiments.retrieval_tm.run_eval` first."
        )

    tagger = KoineMorphTagger.load_json(t_json)
    mt_shards = tagger.save_shards(v5_dir, prefix="morph-tagger", max_bytes=600_000)
    tm_index = BilingualRetrievalIndex.load(tm_gz)
    tm_shards = tm_index.save_shards(
        v5_dir, prefix="retrieval-tm", max_bytes=600_000, compact_for_runtime=True
    )
    print(
        f"[promote_s4] Wrote {len(mt_shards)} morph-tagger shards and "
        f"{len(tm_shards)} retrieval-tm shards under {v5_dir}",
        flush=True,
    )

    # 2. Load NT Dev 51 pairs and build/load unified-engine 5-generator dev pool
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir, strict=True)
    nt_dev_pairs = _load_nt_split_pairs(root, coptic_analyzer, PassageRole.DEV)
    assert_strict_nt_dev_only(
        [c.unit_id for c, _ in nt_dev_pairs], dev_ids, context="promote_s4_dev_pairs"
    )
    v5_base = NeuralKoineDecoder.from_model_dir(
        v5_dir, v1_model_dir=v1_dir, device=device, s4_mode="off"
    )
    v4_base = NeuralKoineDecoder.from_model_dir(
        v4_dir,
        v1_model_dir=v1_dir,
        device=device,
        s4_mode="off",
        require_v1_draft=True,
    )
    idiom_table = IdiomAndValencyTable.load_json(v1_dir / "idiom-valency.json")
    ud_parser = CopticDependencyParser.load_shards(v5_dir)
    verifier = BidirectionalSemanticVerifier(
        tagger=tagger,
        lexical_model=v5_base.lexical_model,
        ccl_lexicon=v5_base.ccl_lexicon,
        idiom_table=idiom_table,
        native_gloss_hints=v5_base.native_gloss_hints,
    )
    tm_reloaded = BilingualRetrievalIndex.load_shards(v5_dir, prefix="retrieval-tm")
    sense_scorer = RetrievalSenseScorer(
        tm_reloaded,
        morph_tagger=tagger,
        analyzer_inflector=v5_base.inflector,
        ud_parser=ud_parser,
    )

    cache_path = dev_pool_path or (root / PROMOTED_DEV_POOL_CACHE_REL)
    if cache_path.is_file() and not rebuild_dev_pool:
        nt_dev_pools = _load_unified_pools_jsonl(cache_path)
        assert_strict_nt_dev_only(
            [p.unit_id for p in nt_dev_pools], dev_ids, context="cached_dev_pools"
        )
        print(
            f"[promote_s4] Loaded cached unified NT Dev pool ({len(nt_dev_pools)} "
            f"chunks) from {cache_path}",
            flush=True,
        )
    else:
        nt_dev_pools = build_promoted_nt_dev_pools(
            nt_dev_pairs=nt_dev_pairs,
            allowed_nt_dev_ids=dev_ids,
            v5_decoder=v5_base,
            v4_decoder=v4_base,
            tagger=tagger,
            verifier=verifier,
            sense_scorer=sense_scorer,
            generators=PROMOTED_S4_GENERATORS,
            shortlist_k=32,
            support_k=64,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _save_unified_pools_jsonl(nt_dev_pools, cache_path)
        print(
            f"[promote_s4] Saved unified NT Dev pool ({len(nt_dev_pools)} chunks) "
            f"to {cache_path}",
            flush=True,
        )
    dev_pool_sha = _sha256_file(cache_path)

    # 3. Fit 26-feature Pairwise Bradley-Terry selector strictly on NT Dev (51 vv):
    #    (a) 5-fold contiguous-block CV across luke.6 (3 blocks) & john.3 (2 blocks)
    #    (b) 2-fold whole-passage held-out sensitivity (luke.6 vs john.3)
    precomp = _precompute_nt_dev_units(
        nt_dev_pools,
        nt_dev_pairs,
        inflector=v5_base.inflector,
        ccl_lexicon=v5_base.ccl_lexicon,
        paradigm_inflector=v5_base.paradigm_inflector,
    )
    block_folds = build_passage_grouped_folds(dev_ids_ordered, n_folds=5)
    passage_folds = build_whole_passage_folds(dev_ids_ordered)

    fitted_5block, _ = fit_bt_selector_cv(
        name="S4_promoted_v5_bt",
        feature_names=PROMOTED_S4_FEATURES,
        precomp=precomp,
        folds=block_folds,
        allowed_nt_dev_ids=dev_ids,
        mbr_tau=mbr_tau,
        use_v5_only_mbr=False,
        enforce_hard_loan_guard=True,
        c_grid=BT_C_GRID,
    )
    fitted_2passage_grid, _ = fit_bt_selector_cv(
        name="S4_2passage_sensitivity",
        feature_names=PROMOTED_S4_FEATURES,
        precomp=precomp,
        folds=passage_folds,
        allowed_nt_dev_ids=dev_ids,
        mbr_tau=mbr_tau,
        use_v5_only_mbr=False,
        enforce_hard_loan_guard=True,
        c_grid=BT_C_GRID,
    )
    # Also evaluate the exact 5-block selected reg_c on the 2 whole-passage folds
    fitted_2passage_fixed_c, _ = fit_bt_selector_cv(
        name="S4_2passage_at_selected_c",
        feature_names=PROMOTED_S4_FEATURES,
        precomp=precomp,
        folds=passage_folds,
        allowed_nt_dev_ids=dev_ids,
        mbr_tau=mbr_tau,
        use_v5_only_mbr=False,
        enforce_hard_loan_guard=True,
        c_grid=(fitted_5block.reg_c,),
    )

    # 4. Write s4-selector.json and complete hash-verified s4-runtime-manifest.json
    selector_cfg = export_s4_selector_config(
        fitted_5block,
        nt_dev_unit_ids=dev_ids_ordered,
        generators=PROMOTED_S4_GENERATORS,
    )
    selector_path = v5_dir / S4_SELECTOR_FILENAME
    selector_cfg.save_json(selector_path)

    manifest = S4RuntimeManifest.build_for_dirs(
        v5_dir,
        v1_model_dir=v1_dir,
        v4_model_dir=v4_dir,
        bundle_id=S4_DEFAULT_BUNDLE_ID,
    )
    manifest_path = v5_dir / S4_MANIFEST_FILENAME
    manifest.save_json(manifest_path)

    # Verify strict production boot immediately (zero silent fallbacks)
    live_decoder = NeuralKoineDecoder.from_model_dir(
        v5_dir,
        v1_model_dir=v1_dir,
        v4_model_dir=v4_dir,
        device=device,
        s4_mode="strict",
        verify_s4_hashes=True,
    )
    assert live_decoder.s4_status is not None
    assert live_decoder.s4_status.verified_complete is True
    assert live_decoder.s4_status.degraded is False
    print(
        f"[promote_s4] Verified strict S4 runtime boot: "
        f"bundle={live_decoder.s4_status.bundle_id}, "
        f"artifacts={len(manifest.artifacts)}, reg_c={selector_cfg.reg_c}, "
        f"5-block CV J={selector_cfg.cv_objective:.6f}, "
        f"2-passage sensitivity J(fixed C)={fitted_2passage_fixed_c.cv_objective:.6f}",
        flush=True,
    )

    # 5. Live production evaluations across all benchmarks
    live_results: dict[str, Any] = {}
    if run_live_evals:
        from zetodos_thomas.eval.benchmark import EvalReport
        from zetodos_thomas.schemas.generated import GeneratedCorpus

        thomas_out = root / GENERATED_THOMAS_V5_REL
        eval_out = root / EVAL_REPORT_V5_REL
        can_reuse = False
        if reuse_generated_reports and thomas_out.is_file() and eval_out.is_file():
            existing_eval = EvalReport.model_validate_json(
                eval_out.read_text(encoding="utf-8")
            )
            existing_sha = (existing_eval.s4_runtime_status or {}).get(
                "manifest_sha256"
            )
            if existing_sha == live_decoder.s4_status.manifest_sha256:
                can_reuse = True
                print(
                    "[promote_s4] Reusing manifest-matched thomas-generated-v5.json "
                    "and eval-report-v5.json",
                    flush=True,
                )

        # 5a. Regenerate (or reuse manifest-matched) thomas-generated-v5.json
        thomas_corpus = load_thomas_corpus(resolve_thomas_path(root))
        if can_reuse:
            raw_thomas = json.loads(thomas_out.read_text(encoding="utf-8"))
            coptic_by_uid = {u.unit_id: u.normalized_text for u in thomas_corpus.units}
            for u_dict in raw_thomas.get("units", []):
                if not u_dict.get("coptic_text"):
                    u_dict["coptic_text"] = coptic_by_uid.get(
                        str(u_dict.get("unit_id", "")), ""
                    )
            gen_thomas = GeneratedCorpus.model_validate(raw_thomas)
        else:
            gen_thomas = live_decoder.decode_corpus(
                thomas_corpus.units, model_id="model-v5"
            )
            payload = gen_thomas.model_dump(mode="json", exclude_defaults=True)
            serialized = (
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            if len(serialized.encode("utf-8")) >= 1024 * 1024:
                for u in payload.get("units", []):
                    u.pop("clause_alternatives", None)
                    u.pop("coptic_text", None)
                    for tok in u.get("tokens", []):
                        if "alternatives" in tok and len(tok["alternatives"]) > 2:
                            tok["alternatives"] = tok["alternatives"][:2]
                serialized = (
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
            if len(serialized.encode("utf-8")) >= 1024 * 1024:
                for u in payload.get("units", []):
                    for tok in u.get("tokens", []):
                        tok.pop("alternatives", None)
                serialized = (
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
            thomas_out.write_text(serialized, encoding="utf-8")
            print(
                f"[promote_s4] Regenerated {thomas_out} "
                f"({thomas_out.stat().st_size} bytes)",
                flush=True,
            )

        by_uid = {u.unit_id: u for u in gen_thomas.units}
        live_results["thomas_115"] = {
            "output_path": str(GENERATED_THOMAS_V5_REL),
            "output_sha256": _sha256_file(thomas_out),
            "size_bytes": thomas_out.stat().st_size,
            "unit_count": len(gen_thomas.units),
            "token_count": sum(len(u.tokens) for u in gen_thomas.units),
            "proper_name_counts": _count_jesus_and_names(gen_thomas.units),
            "residual_diagnostic_spotlights": {
                uid: {
                    "coptic": by_uid[uid].coptic_text,
                    "greek": by_uid[uid].greek_text,
                }
                for uid in RESIDUAL_SPOTLIGHT_THOMAS_IDS
                if uid in by_uid
            },
        }

        # 5b. NT Holdout (41) + P.Oxy. (20 units / 29 spans)
        if can_reuse:
            eval_report = EvalReport.model_validate_json(
                eval_out.read_text(encoding="utf-8")
            )
            nt_metrics = eval_report.nt_holdout
            conv = eval_report.poxy_convergent
            assert eval_report.poxy_convergent_non_synoptic is not None
            assert eval_report.poxy_convergent_synoptic is not None
            nonsyn = eval_report.poxy_convergent_non_synoptic
            syn = eval_report.poxy_convergent_synoptic
            div = eval_report.poxy_divergent
            ov = eval_report.poxy_overall
        else:
            nt_metrics = evaluate_nt_holdouts(
                repo_root=root,
                model_dir=v5_dir,
                coptic_analyzer=coptic_analyzer,
                decoder=live_decoder,
            )
            conv, nonsyn, syn, div, ov, spans = evaluate_poxy_fragments_detailed(
                repo_root=root,
                decoder=live_decoder,
            )
            prov_v5 = json.loads(
                (v5_dir / "training-provenance.json").read_text(encoding="utf-8")
            )
            eval_report = EvalReport(
                id="eval-report-v5",
                model_id="model-v5",
                synoptic_parallels_excluded=int(
                    prov_v5.get("excluded_synoptic_thomas_count", 0)
                ),
                s4_runtime_status=live_decoder.s4_status.model_dump(mode="json"),
                nt_holdout=nt_metrics,
                poxy_convergent=conv,
                poxy_convergent_non_synoptic=nonsyn,
                poxy_convergent_synoptic=syn,
                poxy_divergent=div,
                poxy_overall=ov,
                spans=spans,
            )
            eval_out.write_text(
                json.dumps(
                    eval_report.model_dump(mode="json"), ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        live_results["nt_holdout_41_exposed"] = nt_metrics.model_dump(mode="json")
        live_results["poxy_exposed"] = {
            "convergent": conv.model_dump(mode="json"),
            "non_synoptic": nonsyn.model_dump(mode="json"),
            "synoptic": syn.model_dump(mode="json"),
            "divergent": div.model_dump(mode="json"),
            "overall": ov.model_dump(mode="json"),
        }
        live_results["eval_report_sha256"] = _sha256_file(eval_out)
        print(
            f"[promote_s4] Live NT Holdout Ord Lem F1="
            f"{nt_metrics.ordered_content_lemma_f1:.4f}, "
            f"P.Oxy. Conv={conv.surviving_only_ordered_content_lemma_f1:.4f}, "
            f"Non-Syn={nonsyn.surviving_only_ordered_content_lemma_f1:.4f}",
            flush=True,
        )

        # 5c. 46-probe development Challenge Suite (with explicit residual failures)
        critic = KoineAgreementCritic(
            live_decoder.inflector, live_decoder.paradigm_inflector
        )
        probes = build_challenge_probes()
        probe_res, overall_pass, pair_pass, cat_summ = evaluate_challenge_suite(
            live_decoder,
            analyzer=live_decoder.inflector,
            critic=critic,
            probes=probes,
        )
        failed_probes = [
            {
                "probe_id": r.probe_id,
                "category": r.category,
                "coptic": r.coptic_text,
                "english_gloss": r.english_gloss,
                "predicted_greek": r.predicted_greek,
                "failures": list(r.failures),
            }
            for r in probe_res
            if not r.passed
        ]
        chal_digest = _sha256_canonical_json(
            [[r.probe_id, r.predicted_greek, r.passed] for r in probe_res]
        )
        live_results["challenge_suite_46_diagnostic"] = {
            "scope_note": (
                "Development diagnostic minimal-pair suite (46 probes across 6 "
                "categories), NOT an independent blind test."
            ),
            "passed": sum(1 for r in probe_res if r.passed),
            "total": len(probe_res),
            "pass_rate": round(overall_pass, 4),
            "pair_pass_rate": round(pair_pass, 4),
            "by_category": {
                k: {
                    "passed": v.passed_count,
                    "total": v.probe_count,
                    "pass_rate": round(v.pass_rate, 4),
                }
                for k, v in sorted(cat_summ.items())
            },
            "residual_failures": failed_probes,
            "predictions_sha256": chal_digest,
        }
        print(
            f"[promote_s4] Live Challenge Suite: "
            f"{sum(1 for r in probe_res if r.passed)}/{len(probe_res)} "
            f"(pair={pair_pass:.4f})",
            flush=True,
        )

        # 5d. 46-verse parallel-row-excluded, monolingually exposed OT x LXX Tier 1
        blind_path = root / DEFAULT_BLIND_CORPUS_REL
        if blind_path.is_file():
            blind_ds = BlindCorpusDataset.model_validate_json(
                blind_path.read_text(encoding="utf-8")
            )
        else:
            blind_ds = build_fresh_blind_corpus(root, model_v5_dir=v5_dir)
        t1_items = [it for it in blind_ds.items if it.tier == TIER_STRICT_BITEXT]
        v5_sets = _reconstruct_v5_training_sets(root, v5_dir)
        swete_overlap_ids = sorted(
            it.unit_id
            for it in t1_items
            if strip_greek_to_bare(it.greek_reference) in v5_sets["v5_swete_clean_bare"]
        )
        t1_metrics, _by_tier, by_genre, t1_rows = evaluate_blind_corpus(
            live_decoder,
            blind_ds,
            analyzer=live_decoder.inflector,
            critic=critic,
            tier_filter=TIER_STRICT_BITEXT,
        )
        sorted_t1_pairs = sorted(
            [str(r["unit_id"]), str(r["predicted_greek"])] for r in t1_rows
        )
        t1_digest = _sha256_canonical_json(sorted_t1_pairs)
        t1_book_counts = dict(sorted(Counter(it.book for it in t1_items).items()))
        live_results["tier1_ot_lxx_46_diagnostic"] = {
            "scope_note": (
                "46-verse parallel-row-excluded, potentially monolingually exposed "
                "OT x LXX diagnostic (excluded from v5/v4/eflomal paired OT rows and "
                "v5 BT exact Greek strings; 44/46 Greek strings overlap v5 Swete "
                "monolingual clean Greek LM/denoising pool; CopticAnalyzer sees "
                "Sahidic OT; v4 monolingual/BT and subspan overlaps are not excluded)."
            ),
            "unit_count": len(t1_items),
            "unit_ids": [it.unit_id for it in t1_items],
            "book_counts": t1_book_counts,
            "swete_monolingual_greek_overlap_count": len(swete_overlap_ids),
            "swete_monolingual_non_overlap_unit_ids": sorted(
                set(it.unit_id for it in t1_items) - set(swete_overlap_ids)
            ),
            "metrics": t1_metrics.model_dump(mode="json"),
            "by_genre": {
                k: v.model_dump(mode="json") for k, v in sorted(by_genre.items())
            },
            "predictions_sha256": t1_digest,
        }

    # 6. Emit compact committed provenance & experiment summary JSON
    provenance_summary: dict[str, Any] = {
        "schema_version": "s4-promotion-provenance-v1",
        "bundle_id": manifest.bundle_id,
        "unified_single_engine": True,
        "supersedes_pr": 51,
        "reproduction_commands": {
            "train_morph_tagger": (
                "uv run python -m zetodos_thomas.morphology.greek_tagger "
                "--out data/experiments/greek_tagger/morph_tagger.json"
            ),
            "build_retrieval_tm": (
                "uv run python -m zetodos_thomas.experiments.retrieval_tm.run_eval "
                "--device cpu"
            ),
            "promote_s4_bundle": (
                "uv run python -m zetodos_thomas.experiments.bakeoff.promote_s4 "
                "--device cpu --rebuild-dev-pool"
            ),
            "reconstruct_thomas": (
                "uv run thomas reconstruct run --model v5 --s4-mode strict --all "
                "--out data/generated/thomas-generated-v5.json"
            ),
            "eval_nt_and_poxy": (
                "uv run thomas eval run --model v5 --s4-mode strict "
                "--report-out data/generated/eval-report-v5.json"
            ),
        },
        "input_hashes_sha256": {
            "nt_split_v1": _sha256_file(split_path),
            "model_v5_training_provenance": _sha256_file(
                v5_dir / "training-provenance.json"
            ),
            "model_v4_training_provenance": _sha256_file(
                v4_dir / "training-provenance.json"
            ),
            "model_v1_training_provenance": _sha256_file(
                v1_dir / "training-provenance.json"
            ),
            "morph_tagger_source_json": _sha256_file(t_json),
            "retrieval_tm_source_gz": _sha256_file(tm_gz),
            "nt_dev_candidate_pool_jsonl": dev_pool_sha,
        },
        "shipped_artifact_hashes_sha256": {
            "s4_selector_json": _sha256_file(selector_path),
            "s4_runtime_manifest_json": _sha256_file(manifest_path),
            "morph_tagger_shards": {p.name: _sha256_file(p) for p in mt_shards},
            "retrieval_tm_shards": {p.name: _sha256_file(p) for p in tm_shards},
        },
        "calibration": {
            "nt_dev_unit_count": len(dev_ids_ordered),
            "nt_dev_passages": {
                "luke.6": [u for u in dev_ids_ordered if u.startswith("luke.6.")],
                "john.3": [u for u in dev_ids_ordered if u.startswith("john.3.")],
            },
            "dev_pool_chunk_count": len(nt_dev_pools),
            "dev_pool_avg_candidates": round(
                sum(p.total_pool_size for p in nt_dev_pools)
                / max(len(nt_dev_pools), 1),
                2,
            ),
            "generators": list(PROMOTED_S4_GENERATORS),
            "feature_count": len(PROMOTED_S4_FEATURES),
            "feature_names": list(PROMOTED_S4_FEATURES),
            "mbr_tau": mbr_tau,
            "c_grid": list(BT_C_GRID),
            "cv_5fold_contiguous_block": {
                "description": (
                    "5-fold contiguous-block CV splitting NT Dev's 2 original "
                    "passages (luke.6 [30 vv] -> 3 blocks, john.3 [21 vv] -> 2 "
                    "blocks). Blocks within the same chapter share discourse "
                    "context and are NOT independent passage groups."
                ),
                "folds": [
                    {
                        "fold_idx": f.fold_idx,
                        "book_chapter": f.book_chapter,
                        "verse_range": f.verse_range,
                        "val_count": len(f.val_unit_ids),
                    }
                    for f in block_folds
                ],
                "selected_reg_c": fitted_5block.reg_c,
                "oof_objective": fitted_5block.cv_objective,
                "oof_metrics": fitted_5block.cv_metrics,
                "grid_scores": fitted_5block.grid_cv_scores,
                "pair_count": fitted_5block.pair_count,
                "converged": fitted_5block.converged,
            },
            "sensitivity_2fold_whole_passage": {
                "description": (
                    "Leave-one-whole-passage-out sensitivity on NT Dev: Fold 0 "
                    "trains on john.3 (21 vv) and evaluates on luke.6 (30 vv); "
                    "Fold 1 trains on luke.6 (30 vv) and evaluates on john.3 (21 vv)."
                ),
                "folds": [
                    {
                        "fold_idx": f.fold_idx,
                        "held_out_passage": f.book_chapter,
                        "verse_range": f.verse_range,
                        "val_count": len(f.val_unit_ids),
                    }
                    for f in passage_folds
                ],
                "at_selected_c": {
                    "reg_c": fitted_5block.reg_c,
                    "oof_objective": fitted_2passage_fixed_c.cv_objective,
                    "oof_metrics": fitted_2passage_fixed_c.cv_metrics,
                },
                "grid_best": {
                    "selected_reg_c": fitted_2passage_grid.reg_c,
                    "oof_objective": fitted_2passage_grid.cv_objective,
                    "oof_metrics": fitted_2passage_grid.cv_metrics,
                    "grid_scores": fitted_2passage_grid.grid_cv_scores,
                },
            },
        },
        "wave3_selection_and_ablation": _extract_wave3_ablation_summary(root),
        "live_production_results": live_results,
    }
    prov_out = v5_dir / PROMOTION_PROVENANCE_FILENAME
    prov_out.write_text(
        json.dumps(provenance_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[promote_s4] Wrote committed provenance summary to {prov_out} "
        f"({prov_out.stat().st_size} bytes)",
        flush=True,
    )
    return provenance_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducibly promote S4 selector, sidecars, and manifest onto model-v5."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--rebuild-dev-pool",
        action="store_true",
        help="Re-generate the 51-verse unified-engine NT Dev candidate pool.",
    )
    parser.add_argument(
        "--skip-live-evals",
        action="store_true",
        help="Skip regenerating Thomas/NT/P.Oxy./Challenge/Tier-1 live evaluations.",
    )
    parser.add_argument(
        "--reuse-generated-reports",
        action="store_true",
        help=(
            "Reuse existing thomas-generated-v5.json and eval-report-v5.json "
            "if eval-report-v5.json matches the exact S4 manifest SHA-256."
        ),
    )
    args = parser.parse_args(argv)
    root = require_repo_root(args.repo_root)
    promote_s4_bundle(
        root,
        device=args.device,
        rebuild_dev_pool=bool(args.rebuild_dev_pool),
        run_live_evals=not bool(args.skip_live_evals),
        reuse_generated_reports=bool(args.reuse_generated_reports),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
