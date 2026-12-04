# SPDX-License-Identifier: Apache-2.0
"""Wave 2A evaluation & candidate-pool export across 5 benchmarks.

Generates and saves diverse ``ChunkTrace`` JSONL pools under
``data/experiments/diverse_gen/`` for:
  1. NT Dev (51 verses) -> ``candidates_nt_dev.jsonl``
  2. NT Holdout (41 verses) -> ``candidates_nt_holdout.jsonl``
  3. P.Oxy. 20 Thomas units -> ``candidates_thomas_poxy.jsonl``
  4. Wave 1B Challenge Suite (46 probes) -> ``candidates_challenge.jsonl``
  5. Wave 1B Blind Tier 1 (n=46) -> ``candidates_blind_tier1.jsonl``

Then computes:
  - Per-generator standalone oracle & cumulative Union Oracle (starting from
    Wave 1A ``v5_beam8``, adding ``+v5_wide_beam``, ``+v5_per_seed``,
    ``+v5_eps_sample``, ``+v5_sense_branch``, ``+v4_cross_gen``, plus
    ``+Wave 1D kNN-MT`` and ``+Wave 1E PBSMT``!) across NT Dev, NT Holdout,
    P.Oxy. Convergent/Non-Synoptic, Blind Tier 1, and Challenge Suite.
  - Challenge Suite polysemy probe recovery (``ⲛⲟⲉⲓⲕ``, ``ϩⲉ``, ``ⲡⲱϩ``, ``ϣⲓⲛⲉ``).
  - Zero-tuning ``v5 + v4`` cross-scored selection check against ``model-v5`` baseline.
  - Per-generator wall-clock runtime per unit & Oracle-per-second ROI for Wave 3.

Runnable via::

    uv run python -m zetodos_thomas.experiments.diverse_gen.run_eval
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    FRAGMENT_CLAUSE_MAP_REL,
    _AttestedGreekLemmatiser,
    evaluate_poxy_fragments_detailed,
)
from zetodos_thomas.eval.challenge_suite import (
    TIER_STRICT_BITEXT,
    BlindCorpusDataset,
    BlindCorpusItem,
    ChallengeProbe,
    _score_blind_subset,
    build_challenge_probes,
    score_probe_output,
    summarize_challenge_results,
)
from zetodos_thomas.eval.oracle import (
    PoxyStageOracleMetrics,
    _aggregate_nt_counts,
    _build_loan_surface_to_meta,
    _build_poxy_chunk_cand_tokens,
    _nt_unit_raw_counts,
    _select_nt_unit_oracle_chunks,
    analyze_greek_text_tokens,
    evaluate_poxy_oracle,
    load_unit_traces_jsonl,
)
from zetodos_thomas.experiments.diverse_gen.pooler import (
    DiverseCandidatePooler,
    DiversePoolConfig,
    load_chunk_traces_jsonl,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.experiments.pbsmt.decoder import FactoredPbsmtDecoder
from zetodos_thomas.experiments.pbsmt.phrase_extractor import FactoredPhraseTable
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    require_repo_root,
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
from zetodos_thomas.reconstruct.koine_lm import KoineNgramLM
from zetodos_thomas.schemas.candidate_trace import (
    ChunkTrace,
    ScoredCandidate,
    UnitTrace,
)
from zetodos_thomas.schemas.evidence import FragmentClauseMap
from zetodos_thomas.schemas.generated import GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticUnit,
    GreekToken,
    GreekUnit,
)

DEFAULT_OUT_DIR_REL = Path("data/experiments/diverse_gen")
MODEL_V5_REL = Path("data/mappings/model-v5")
MODEL_V4_REL = Path("data/mappings/model-v4")
MODEL_V1_REL = Path("data/mappings/model-v1")
ORACLE_DIR_REL = Path("data/experiments/oracle")
KNN_DIR_REL = Path("data/experiments/knn_mt")
PBSMT_DIR_REL = Path("data/experiments/pbsmt")
BLIND_CORPUS_REL = Path("data/experiments/blind_eval/blind_corpus.json")

# Cumulative Union progression required for Wave 2A analysis
CUMULATIVE_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("v5_beam8_selected", ("v5_beam8_selected",)),
    ("v5_beam8", ("v5_beam8",)),
    ("+v5_wide_beam", ("v5_beam8", "v5_wide_beam")),
    ("+v5_per_seed", ("v5_beam8", "v5_wide_beam", "v5_per_seed")),
    ("+v5_eps_sample", ("v5_beam8", "v5_wide_beam", "v5_per_seed", "v5_eps_sample")),
    (
        "+v5_sense_branch",
        ("v5_beam8", "v5_wide_beam", "v5_per_seed", "v5_eps_sample", "v5_sense_branch"),
    ),
    (
        "+v4_cross_gen",
        (
            "v5_beam8",
            "v5_wide_beam",
            "v5_per_seed",
            "v5_eps_sample",
            "v5_sense_branch",
            "v4_beam",
        ),
    ),
    (
        "+knn_mt",
        (
            "v5_beam8",
            "v5_wide_beam",
            "v5_per_seed",
            "v5_eps_sample",
            "v5_sense_branch",
            "v4_beam",
            "knn_mt",
        ),
    ),
    (
        "+pbsmt",
        (
            "v5_beam8",
            "v5_wide_beam",
            "v5_per_seed",
            "v5_eps_sample",
            "v5_sense_branch",
            "v4_beam",
            "knn_mt",
            "pbsmt",
        ),
    ),
)

STANDALONE_SOURCES: tuple[str, ...] = (
    "v5_beam8",
    "v5_wide_beam",
    "v5_wide_arith",
    "v5_wide_geom",
    "v5_per_seed",
    "v5_eps_sample",
    "v5_sense_branch",
    "v5_gloss_masked",
    "v5_sense_alt",
    "v4_beam",
    "knn_mt",
    "pbsmt",
)


class _StaticUnitDecoder:
    """Minimal ``DecoderProtocol`` wrapper over precomputed ``GeneratedUnit``s."""

    def __init__(self, by_id: Mapping[str, GeneratedUnit]) -> None:
        self._by_id = by_id

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        return self._by_id[unit.unit_id]


def _load_nt_split_pairs(
    repo_root: Path,
    coptic_analyzer: CopticAnalyzer,
    role: PassageRole,
) -> list[tuple[CopticUnit, GreekUnit]]:
    downloads = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    target_ids = {uid for p in split.passages if p.role is role for uid in p.unit_ids}
    raw_pairs = pair_horner_morphgnt(
        sword_root=downloads / "sword",
        morphgnt_dir=downloads / "morphgnt-sblgnt",
    )
    selected = [(c_u, g_u) for c_u, g_u in raw_pairs if g_u.unit_id in target_ids]
    analyzed_c = coptic_analyzer.analyze_units([c for c, _ in selected])
    c_by_id = {c.unit_id: c for c in analyzed_c}
    return [(c_by_id[g.unit_id], g) for _, g in selected if g.unit_id in c_by_id]


def _blind_item_to_greek_unit(
    item: BlindCorpusItem,
    analyzer: GreekInflector,
) -> GreekUnit:
    """Build a ``GreekUnit`` matching ``_score_blind_subset`` lemma/surface counts."""
    ref_text = normalize_greek_target(item.greek_reference)
    tokens: list[GreekToken] = []
    for idx, word in enumerate(ref_text.split()):
        parses = analyzer.analyze_surface(word)
        if not parses:
            continue
        lem, mf, _lp = parses[0]
        tokens.append(
            GreekToken(
                id=f"{item.unit_id}.{idx}",
                unit_id=item.unit_id,
                seq=idx,
                surface=word,
                normalized=word,
                lemma=lem,
                morph=mf,
            )
        )
    return GreekUnit(
        unit_id=item.unit_id,
        source_id="fresh-blind-ot-lxx-v1",
        book=item.book,
        chapter=item.chapter,
        verse=item.verse,
        original_text=ref_text,
        normalized_text=ref_text,
        tokens=tokens,
    )


def _extract_source_candidates(
    diverse_chunks: Mapping[tuple[str, int], ChunkTrace],
    *,
    v5_beam8_chunks: Mapping[tuple[str, int], ChunkTrace],
    knn_chunks: Mapping[tuple[str, int], ChunkTrace] | None = None,
    pbsmt_chunks: Mapping[tuple[str, int], ChunkTrace] | None = None,
) -> dict[str, dict[tuple[str, int], list[ScoredCandidate]]]:
    """Partition candidates by generator source per ``(unit_id, chunk_idx)``."""
    by_src: dict[str, dict[tuple[str, int], list[ScoredCandidate]]] = defaultdict(
        lambda: defaultdict(list)
    )
    all_keys = sorted(set(diverse_chunks) | set(v5_beam8_chunks))

    def _dedup_list(cands: Sequence[ScoredCandidate]) -> list[ScoredCandidate]:
        seen: set[str] = set()
        out: list[ScoredCandidate] = []
        for c in cands:
            t = normalize_greek_target(c.text)
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(c.model_copy(update={"text": t}))
        return out

    flag_map: tuple[tuple[str, str], ...] = (
        ("v5_wide_beam", "gen_v5_wide_beam"),
        ("v5_wide_arith", "gen_v5_wide_arith"),
        ("v5_wide_geom", "gen_v5_wide_geom"),
        ("v5_per_seed", "gen_v5_per_seed"),
        ("v5_eps_sample", "gen_v5_eps_sample"),
        ("v5_sense_branch", "gen_v5_sense_branch"),
        ("v5_gloss_masked", "gen_gloss_masked"),
        ("v5_sense_alt", "gen_sense_alt"),
        ("v4_beam", "gen_v4_beam"),
    )

    for key in all_keys:
        b8 = v5_beam8_chunks.get(key)
        if b8 is not None:
            sel_t = normalize_greek_target(b8.selected_text)
            if sel_t:
                by_src["v5_beam8_selected"][key] = [
                    ScoredCandidate(
                        text=sel_t,
                        source_generator="v5_beam",
                        stage="selected",
                        total_score=0.0,
                    )
                ]
            b8_list = list(b8.candidates)
            if sel_t:
                b8_list.append(
                    ScoredCandidate(
                        text=sel_t,
                        source_generator="v5_beam",
                        stage=b8.selected_stage,
                    )
                )
            by_src["v5_beam8"][key] = _dedup_list(b8_list)

        div = diverse_chunks.get(key)
        if div is not None:
            for src_name, feat_flag in flag_map:
                matched = [
                    c
                    for c in div.candidates
                    if float(c.features.get(feat_flag, 0.0)) > 0.5
                ]
                by_src[src_name][key] = _dedup_list(matched)

        if knn_chunks and key in knn_chunks:
            kch = knn_chunks[key]
            klist = list(kch.candidates)
            if kch.selected_text:
                klist.append(
                    ScoredCandidate(
                        text=kch.selected_text,
                        source_generator="knn_mt",
                        stage=kch.selected_stage,
                    )
                )
            by_src["knn_mt"][key] = _dedup_list(klist)

        if pbsmt_chunks and key in pbsmt_chunks:
            pch = pbsmt_chunks[key]
            plist = list(pch.candidates)
            if pch.selected_text:
                plist.append(
                    ScoredCandidate(
                        text=pch.selected_text,
                        source_generator="pbsmt",
                        stage=pch.selected_stage,
                    )
                )
            by_src["pbsmt"][key] = _dedup_list(plist)

    return by_src


def _build_union_unit_traces(
    unit_ids: Sequence[str],
    chunk_meta: Mapping[str, list[ChunkTrace]],
    by_src: Mapping[str, Mapping[tuple[str, int], list[ScoredCandidate]]],
    sources: Sequence[str],
    *,
    baseline_selected: Mapping[tuple[str, int], str],
) -> tuple[list[UnitTrace], float]:
    """Assemble ``UnitTrace`` objects for the deduplicated union of ``sources``."""
    traces: list[UnitTrace] = []
    cand_counts: list[int] = []
    for uid in unit_ids:
        metas = chunk_meta[uid]
        out_chunks: list[ChunkTrace] = []
        for ch_meta in metas:
            key = (uid, ch_meta.chunk_idx)
            seen: set[str] = set()
            merged: list[ScoredCandidate] = []
            for src_name in sources:
                for cand in by_src.get(src_name, {}).get(key, ()):
                    t = normalize_greek_target(cand.text)
                    if t and t not in seen:
                        seen.add(t)
                        merged.append(cand.model_copy(update={"text": t}))
            # Fallback to baseline selected ONLY if sources produced 0 candidates
            # (keeps standalone generator evaluation honest when e.g. sense_branch
            # skips a chunk with 0 <GLOSS> and 0 ambiguous morphemes!).
            sel_txt = baseline_selected.get(key, "")
            if not merged and sel_txt:
                merged = [
                    ScoredCandidate(
                        text=sel_txt,
                        source_generator="fallback_selected",
                        stage="selected",
                    )
                ]
            cand_counts.append(len(merged))
            out_chunks.append(
                ChunkTrace(
                    unit_id=uid,
                    chunk_idx=ch_meta.chunk_idx,
                    coptic_seqs=list(ch_meta.coptic_seqs),
                    coptic_text=ch_meta.coptic_text,
                    selected_text=sel_txt
                    if sel_txt in seen
                    else (merged[0].text if merged else ""),
                    selected_stage="all_stages",
                    candidates=merged,
                )
            )
        traces.append(
            UnitTrace(
                unit_id=uid,
                model_id="+".join(sources),
                coptic_text=" ".join(c.coptic_text for c in out_chunks),
                selected_text=" ".join(
                    c.selected_text for c in out_chunks if c.selected_text
                ),
                chunks=out_chunks,
            )
        )
    avg_cands = round(sum(cand_counts) / max(len(cand_counts), 1), 2)
    return traces, avg_cands


def _eval_nt_like_union_oracle(
    *,
    label: str,
    unit_traces: Sequence[UnitTrace],
    coptic_units: Mapping[str, CopticUnit],
    greek_units: Mapping[str, GreekUnit],
    inflector: GreekInflector,
    ccl_lexicon: CclLexicon,
    paradigm_inflector: GreekInflector,
    avg_cands: float,
) -> dict[str, Any]:
    """Compute exact ``eval/oracle.py`` metrics on a merged ``UnitTrace`` pool."""
    joint_rows: list[dict[str, Any]] = []
    surf_rows: list[dict[str, Any]] = []
    chrf_rows: list[dict[str, Any]] = []
    bag_rows: list[dict[str, Any]] = []

    for tr in unit_traces:
        c_u = coptic_units[tr.unit_id]
        g_u = greek_units[tr.unit_id]
        seq_to_m = {m.seq: m for m in c_u.morphemes}
        lmaps = [
            _build_loan_surface_to_meta(
                [seq_to_m[sq] for sq in ch.coptic_seqs if sq in seq_to_m],
                ccl_lexicon=ccl_lexicon,
                paradigm_inflector=paradigm_inflector,
                legacy=False,
            )
            for ch in tr.chunks
        ]
        _, _, rc_j = _select_nt_unit_oracle_chunks(
            tr,
            g_u,
            stage_name="all_stages",
            inflector=inflector,
            chunk_loan_maps=lmaps,
            objective="ordered_lemma",
        )
        joint_rows.append(rc_j)
        _, _, rc_s = _select_nt_unit_oracle_chunks(
            tr,
            g_u,
            stage_name="all_stages",
            inflector=inflector,
            chunk_loan_maps=lmaps,
            objective="ordered_surface",
        )
        surf_rows.append(rc_s)
        _, _, rc_c = _select_nt_unit_oracle_chunks(
            tr,
            g_u,
            stage_name="all_stages",
            inflector=inflector,
            chunk_loan_maps=lmaps,
            objective="chrf_pp",
        )
        chrf_rows.append(rc_c)
        _, _, rc_b = _select_nt_unit_oracle_chunks(
            tr,
            g_u,
            stage_name="all_stages",
            inflector=inflector,
            chunk_loan_maps=lmaps,
            objective="bag_lemma",
        )
        bag_rows.append(rc_b)

    m = _aggregate_nt_counts(label, joint_rows, avg_cands=avg_cands)
    m_s = _aggregate_nt_counts(label, surf_rows, avg_cands=avg_cands)
    m_c = _aggregate_nt_counts(label, chrf_rows, avg_cands=avg_cands)
    m_b = _aggregate_nt_counts(label, bag_rows, avg_cands=avg_cands)
    return {
        "stage": label,
        "unit_count": m.unit_count,
        "avg_cands_per_chunk": avg_cands,
        "ordered_lemma_f1": m.ordered_content_lemma_f1,
        "ordered_surface_f1": m.ordered_inflected_surface_f1,
        "chrf_pp": m.chrf_pp,
        "bleu_4": m.bleu_4,
        "bag_lemma_f1": m.content_lemma_f1,
        "morph_acc": m.morph_accuracy_on_matched_lemmas,
        "per_metric_surface_f1": m_s.ordered_inflected_surface_f1,
        "per_metric_chrf_pp": m_c.chrf_pp,
        "per_metric_bag_lemma_f1": m_b.content_lemma_f1,
    }


def _eval_zero_tuning_selection_nt(
    *,
    unit_ids: Sequence[str],
    coptic_units: Mapping[str, CopticUnit],
    greek_units: Mapping[str, GreekUnit],
    diverse_chunks: Mapping[tuple[str, int], ChunkTrace],
    chunk_meta: Mapping[str, list[ChunkTrace]],
    v5_baseline_selected: Mapping[tuple[str, int], str],
    pooler: DiverseCandidatePooler,
) -> dict[str, dict[str, Any]]:
    """Evaluate zero-tuning cross-scored selection rules vs ``model-v5`` baseline."""
    rules: dict[str, Any] = {
        "v5_baseline": None,
        "v5_geom_only": lambda f: float(f.get("v5_fwd_geom_n", -1e9)),
        "v5_geom_plus_v4_fwd": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9)) + float(f.get("v4_fwd_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_lm_raw": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_008_v5_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_rev_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.65 * float(f.get("v5_rev_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
    }
    results: dict[str, dict[str, Any]] = {}
    for rule_name, score_fn in rules.items():
        rows: list[dict[str, Any]] = []
        for uid in unit_ids:
            c_u = coptic_units[uid]
            g_u = greek_units[uid]
            seq_to_m = {m.seq: m for m in c_u.morphemes}
            full_toks = []
            texts: list[str] = []
            for ch_m in chunk_meta[uid]:
                key = (uid, ch_m.chunk_idx)
                if score_fn is None:
                    chosen = v5_baseline_selected.get(key, "")
                else:
                    div_ch = diverse_chunks[key]
                    if div_ch.candidates:
                        best_c = max(
                            div_ch.candidates, key=lambda c: score_fn(c.features)
                        )
                        chosen = normalize_greek_target(best_c.text)
                    else:
                        chosen = v5_baseline_selected.get(key, "")
                texts.append(chosen)
                lmap = _build_loan_surface_to_meta(
                    [seq_to_m[sq] for sq in ch_m.coptic_seqs if sq in seq_to_m],
                    ccl_lexicon=pooler.v5.ccl_lexicon,
                    paradigm_inflector=pooler.v5.paradigm_inflector,
                    legacy=False,
                )
                full_toks.extend(
                    analyze_greek_text_tokens(
                        chosen,
                        pooler.v5.inflector,
                        loan_surface_to_meta=lmap,
                        default_coptic_seqs=ch_m.coptic_seqs or [0],
                    )
                )
            full_txt = " ".join(t for t in texts if t)
            rows.append(_nt_unit_raw_counts(full_toks, full_txt, g_u))
        agg = _aggregate_nt_counts(rule_name, rows, avg_cands=1.0)
        results[rule_name] = {
            "ordered_lemma_f1": agg.ordered_content_lemma_f1,
            "ordered_surface_f1": agg.ordered_inflected_surface_f1,
            "chrf_pp": agg.chrf_pp,
            "bleu_4": agg.bleu_4,
            "bag_lemma_f1": agg.content_lemma_f1,
            "morph_acc": agg.morph_accuracy_on_matched_lemmas,
        }
    return results


def _eval_zero_tuning_selection_poxy(
    *,
    repo_root: Path,
    poxy_units: Mapping[str, CopticUnit],
    diverse_chunks: Mapping[tuple[str, int], ChunkTrace],
    chunk_meta: Mapping[str, list[ChunkTrace]],
    v5_baseline_selected: Mapping[tuple[str, int], str],
    chunk_cand_tokens: Mapping[tuple[str, int], Mapping[str, list[Any]]],
    pooler: DiverseCandidatePooler,
) -> dict[str, dict[str, Any]]:
    """Evaluate zero-tuning cross-scored selection rules on P.Oxy. 20 units."""
    rules: dict[str, Any] = {
        "v5_baseline": None,
        "v5_geom_only": lambda f: float(f.get("v5_fwd_geom_n", -1e9)),
        "v5_geom_plus_v4_fwd": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9)) + float(f.get("v4_fwd_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_lm_raw": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_008_v5_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_rev_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.65 * float(f.get("v5_rev_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
    }
    out: dict[str, dict[str, Any]] = {}
    for rule_name, score_fn in rules.items():
        by_id: dict[str, GeneratedUnit] = {}
        for uid, c_u in poxy_units.items():
            toks: list[Any] = []
            texts: list[str] = []
            for ch_m in chunk_meta[uid]:
                key = (uid, ch_m.chunk_idx)
                if score_fn is None:
                    chosen = v5_baseline_selected.get(key, "")
                else:
                    div_ch = diverse_chunks[key]
                    best_c = (
                        max(div_ch.candidates, key=lambda c: score_fn(c.features))
                        if div_ch.candidates
                        else None
                    )
                    chosen = (
                        normalize_greek_target(best_c.text)
                        if best_c is not None
                        else v5_baseline_selected.get(key, "")
                    )
                texts.append(chosen)
                ch_toks = chunk_cand_tokens.get(key, {}).get(chosen)
                if ch_toks is None:
                    ch_toks = analyze_greek_text_tokens(
                        chosen,
                        pooler.v5.inflector,
                        default_coptic_seqs=ch_m.coptic_seqs or [0],
                    )
                for t in ch_toks:
                    toks.append(t.model_copy(update={"seq": len(toks)}))
            by_id[uid] = GeneratedUnit(
                unit_id=uid,
                coptic_source_id=c_u.source_id,
                coptic_text=c_u.normalized_text,
                greek_text=" ".join(t for t in texts if t),
                tokens=toks,
            )
        cv, ns, sy, dv, ov, _ = evaluate_poxy_fragments_detailed(
            repo_root=repo_root,
            decoder=_StaticUnitDecoder(by_id),
        )
        out[rule_name] = {
            "convergent_ord_f1": cv.surviving_only_ordered_content_lemma_f1,
            "convergent_clear_char_f1": cv.clear_surviving_char_f1_itacism,
            "non_syn_ord_f1": ns.surviving_only_ordered_content_lemma_f1,
            "non_syn_clear_char_f1": ns.clear_surviving_char_f1_itacism,
            "synoptic_ord_f1": sy.surviving_only_ordered_content_lemma_f1,
            "overall_ord_f1": ov.surviving_only_ordered_content_lemma_f1,
            "divergent_ord_f1": dv.surviving_only_ordered_content_lemma_f1,
        }
    return out


def _eval_challenge_pools(
    *,
    probes: Sequence[ChallengeProbe],
    diverse_chunks: Mapping[tuple[str, int], ChunkTrace],
    v5_beam8_chunks: Mapping[tuple[str, int], ChunkTrace],
    pooler: DiverseCandidatePooler,
) -> dict[str, Any]:
    """Compute standalone, union, zero-tune, and polysemy recovery on Challenge."""
    by_src = _extract_source_candidates(diverse_chunks, v5_beam8_chunks=v5_beam8_chunks)
    probe_by_uid = {p.coptic_unit.unit_id: p for p in probes}
    all_uids = [p.coptic_unit.unit_id for p in probes]

    def _score_subset(sources: Sequence[str]) -> dict[str, Any]:
        results = []
        cand_counts: list[int] = []
        for uid in all_uids:
            p = probe_by_uid[uid]
            key = (uid, 0)
            seen: set[str] = set()
            cands: list[str] = []
            for s in sources:
                for c in by_src.get(s, {}).get(key, ()):
                    t = normalize_greek_target(c.text)
                    if t and t not in seen:
                        seen.add(t)
                        cands.append(t)
            if not cands:
                b8 = v5_beam8_chunks.get(key)
                if b8 is not None and b8.selected_text:
                    cands = [normalize_greek_target(b8.selected_text)]
            cand_counts.append(len(cands))
            best_res = None
            for txt in cands:
                res = score_probe_output(
                    p,
                    txt,
                    analyzer=pooler.v5.inflector,
                    critic=pooler.v5.agreement_critic,
                )
                if best_res is None or (res.passed, res.score) > (
                    best_res.passed,
                    best_res.score,
                ):
                    best_res = res
            assert best_res is not None
            results.append(best_res)
        ov_pass, ov_sc, cats = summarize_challenge_results(results)
        poly = cats["polysemous_word_sense"]
        morph = cats["morphological_contrasts"]
        return {
            "avg_cands": round(sum(cand_counts) / max(len(cand_counts), 1), 2),
            "overall_passed": sum(1 for r in results if r.passed),
            "overall_total": len(results),
            "overall_pass_rate": ov_pass,
            "overall_mean_score": ov_sc,
            "polysemy_passed": poly.passed_count,
            "polysemy_total": poly.probe_count,
            "polysemy_pass_rate": poly.pass_rate,
            "polysemy_pair_consistency": poly.pair_consistency_rate,
            "morph_passed": morph.passed_count,
            "morph_total": morph.probe_count,
        }

    standalone: dict[str, Any] = {}
    for src in STANDALONE_SOURCES:
        if src in {"knn_mt", "pbsmt"}:
            continue
        standalone[src] = _score_subset([src])

    cumulative: list[dict[str, Any]] = []
    for label, srcs in CUMULATIVE_ORDER:
        if any(s in {"knn_mt", "pbsmt"} for s in srcs):
            continue
        row = _score_subset(srcs)
        row["step"] = label
        cumulative.append(row)

    # Zero-tuning selection check on Challenge Suite
    zero_tune_rules: dict[str, Any] = {
        "v5_baseline": None,
        "v5_geom_only": lambda f: float(f.get("v5_fwd_geom_n", -1e9)),
        "v5_geom_plus_v4_fwd": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9)) + float(f.get("v4_fwd_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_lm_raw": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_008_v5_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
        "v5_geom_plus_v4_fwd_plus_v5_rev_lm": lambda f: (
            float(f.get("v5_fwd_geom_n", -1e9))
            + float(f.get("v4_fwd_n", -1e9))
            + 0.65 * float(f.get("v5_rev_n", -1e9))
            + 0.08 * float(f.get("v5_lm_n", -1e9))
        ),
    }
    zero_tune: dict[str, Any] = {}
    for rname, sfn in zero_tune_rules.items():
        res_list = []
        for uid in all_uids:
            p = probe_by_uid[uid]
            key = (uid, 0)
            if sfn is None:
                pred = normalize_greek_target(v5_beam8_chunks[key].selected_text)
            else:
                div_ch = diverse_chunks[key]
                pred = (
                    normalize_greek_target(
                        max(div_ch.candidates, key=lambda c: sfn(c.features)).text
                    )
                    if div_ch.candidates
                    else ""
                )
            res_list.append(
                score_probe_output(
                    p,
                    pred,
                    analyzer=pooler.v5.inflector,
                    critic=pooler.v5.agreement_critic,
                )
            )
        ov_p, ov_s, cats = summarize_challenge_results(res_list)
        zero_tune[rname] = {
            "overall_passed": sum(1 for r in res_list if r.passed),
            "overall_total": len(res_list),
            "overall_pass_rate": ov_p,
            "overall_mean_score": ov_s,
            "polysemy_passed": cats["polysemous_word_sense"].passed_count,
            "polysemy_total": cats["polysemous_word_sense"].probe_count,
        }

    # Detailed probe-by-probe recovery for polysemy probes + morph_imp_and_fut (ϣⲓⲛⲉ)
    focus_probes = [
        p
        for p in probes
        if p.category == "polysemous_word_sense" or p.probe_id == "morph_imp_and_fut"
    ]
    polysemy_detail: list[dict[str, Any]] = []
    check_gens = (
        "v5_beam8_selected",
        "v5_beam8",
        "v5_wide_beam",
        "v5_per_seed",
        "v5_eps_sample",
        "v5_sense_branch",
        "v5_gloss_masked",
        "v5_sense_alt",
        "v4_beam",
    )
    for p in focus_probes:
        key = (p.coptic_unit.unit_id, 0)
        b8_sel_txt = normalize_greek_target(v5_beam8_chunks[key].selected_text)
        b8_sel_res = score_probe_output(
            p,
            b8_sel_txt,
            analyzer=pooler.v5.inflector,
            critic=pooler.v5.agreement_critic,
        )
        per_gen: dict[str, dict[str, Any]] = {}
        for gname in check_gens:
            best_r = None
            for cand in by_src.get(gname, {}).get(key, ()):
                r = score_probe_output(
                    p,
                    cand.text,
                    analyzer=pooler.v5.inflector,
                    critic=pooler.v5.agreement_critic,
                )
                if best_r is None or (r.passed, r.score) > (
                    best_r.passed,
                    best_r.score,
                ):
                    best_r = r
            if best_r is not None:
                per_gen[gname] = {
                    "passed": best_r.passed,
                    "score": best_r.score,
                    "best_text": best_r.predicted_greek,
                }
            else:
                per_gen[gname] = {"passed": False, "score": 0.0, "best_text": ""}
        polysemy_detail.append(
            {
                "probe_id": p.probe_id,
                "category": p.category,
                "coptic_text": p.coptic_unit.normalized_text,
                "english_gloss": p.english_gloss,
                "v5_baseline_passed": b8_sel_res.passed,
                "v5_baseline_text": b8_sel_txt,
                "per_generator": per_gen,
            }
        )

    return {
        "standalone": standalone,
        "cumulative": cumulative,
        "zero_tuning": zero_tune,
        "polysemy_detail": polysemy_detail,
    }


def _pool_units_with_progress(
    pooler: DiverseCandidatePooler,
    units: Sequence[CopticUnit],
    *,
    label: str,
) -> tuple[list[ChunkTrace], dict[str, list[float]], float]:
    """Pool every unit in ``units`` and collect chunk traces + per-generator timings."""
    traces: list[ChunkTrace] = []
    timings_by_gen: dict[str, list[float]] = defaultdict(list)
    t0 = time.perf_counter()
    n_tot = len(units)
    for idx, u in enumerate(units, start=1):
        ch_results = pooler.pool_unit(u)
        u_timings: dict[str, float] = defaultdict(float)
        for res in ch_results:
            traces.append(res.trace)
            for gname, dt in res.generator_timings.items():
                u_timings[gname] += dt
        for gname, dt in u_timings.items():
            timings_by_gen[gname].append(dt)
        if idx % 10 == 0 or idx == n_tot:
            elapsed = time.perf_counter() - t0
            print(
                f"[diverse_gen] {label}: {idx}/{n_tot} units ({elapsed:.1f}s, "
                f"{elapsed / idx:.2f}s/unit)",
                flush=True,
            )
    total_dt = round(time.perf_counter() - t0, 2)
    return traces, timings_by_gen, total_dt


def _decode_v5_beam8_chunks(
    v5_decoder: NeuralKoineDecoder,
    units: Sequence[CopticUnit],
    *,
    label: str,
) -> dict[tuple[str, int], ChunkTrace]:
    """Run frozen ``model-v5`` beam=8 tracing for splits lacking Wave 1A traces."""
    out: dict[tuple[str, int], ChunkTrace] = {}
    t0 = time.perf_counter()
    for idx, u in enumerate(units, start=1):
        tr_list: list[ChunkTrace] = []
        v5_decoder.decode_unit(u, trace_out=tr_list)
        for ch in tr_list:
            out[(ch.unit_id, ch.chunk_idx)] = ch
        if idx % 20 == 0 or idx == len(units):
            print(
                f"[diverse_gen] v5_beam8 {label}: {idx}/{len(units)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    return out


def _decode_pbsmt_chunks(
    repo_root: Path,
    units: Sequence[CopticUnit],
    *,
    v5_decoder: NeuralKoineDecoder,
    label: str,
) -> dict[tuple[str, int], ChunkTrace]:
    """Decode PBSMT 20-best candidates for splits without cached PBSMT JSONL."""
    pt_path = repo_root / PBSMT_DIR_REL / "phrase_table.json.gz"
    if not pt_path.is_file():
        return {}
    t0 = time.perf_counter()
    pt = FactoredPhraseTable.load(pt_path)
    ngram_lm = KoineNgramLM.load_shards(repo_root / MODEL_V1_REL)
    pbsmt_dec = FactoredPbsmtDecoder(
        phrase_table=pt,
        ngram_lm=ngram_lm,
        paradigm_inflector=v5_decoder.paradigm_inflector,
        analyzer_inflector=v5_decoder.inflector,
        ccl_lexicon=v5_decoder.ccl_lexicon,
        lexical_model=v5_decoder.lexical_model,
        use_rescorer=False,
        max_morphemes=v5_decoder.weights.max_morphemes,
        min_tail_morphemes=v5_decoder.weights.min_tail_morphemes,
    )
    out: dict[tuple[str, int], ChunkTrace] = {}
    for u in units:
        chunks = split_coptic_unit_for_neural(
            u,
            max_morphemes=v5_decoder.weights.max_morphemes,
            min_tail_morphemes=v5_decoder.weights.min_tail_morphemes,
            legacy_clause_split=False,
        )
        for ch_idx, ch_ms in enumerate(chunks):
            hyps = pbsmt_dec.decode_chunk_nbest(ch_ms, nbest_size=20)
            cands = [
                ScoredCandidate(
                    text=normalize_greek_target(h.text),
                    source_generator="pbsmt",
                    stage="pbsmt_raw",
                    total_score=round(float(h.pbsmt_score), 6),
                )
                for h in hyps
                if normalize_greek_target(h.text)
            ]
            out[(u.unit_id, ch_idx)] = ChunkTrace(
                unit_id=u.unit_id,
                chunk_idx=ch_idx,
                coptic_seqs=[m.seq for m in ch_ms],
                coptic_text=" ".join(m.norm for m in ch_ms if m.norm),
                selected_text=cands[0].text if cands else "",
                selected_stage="pbsmt_raw",
                candidates=cands,
            )
    print(
        f"[diverse_gen] pbsmt {label}: {len(units)} units "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out


def _format_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render concise, data-rich markdown report for Wave 2A."""
    lines: list[str] = [
        "# Wave 2A: Diverse Candidate Generation & Cross-Generation Pooling Report",
        "",
        f"- **Device**: `{summary['device']}`",
        f"- **Total runtime**: `{summary['total_elapsed_seconds']:.1f}s`",
        f"- **Config**: `{json.dumps(summary['config'], sort_keys=True)}`",
        "",
        "## 1. Cumulative Union Oracle Across All Evaluation Splits",
        "",
        "Starting from frozen Wave 1A `model-v5` (`beam=8`), cumulatively adding "
        "`v5_wide_beam` (arith beam=16 + geom beam=8), `v5_per_seed` "
        "(5 seeds x beam=4), `v5_eps_sample` (24 batched samples, eps=0.02, T=0.9), "
        "`v5_sense_branch` (gloss_masked + data-driven sense_alt), `v4_cross_gen` "
        "(`model-v4`), `Wave 1D kNN-MT`, and `Wave 1E PBSMT`:",
        "",
        (
            "| Cumulative Pool | NT Dev Ord F1 (Avg Cands) "
            "| NT Holdout Ord F1 (Avg Cands) | P.Oxy. Conv Ord F1 / Clear Char "
            "| P.Oxy. Non-Syn Ord F1 / Clear Char | Blind Tier 1 Ord F1 (Avg Cands) "
            "| Challenge Pass / Polysemy |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    nt_dev_cum = {r["stage"]: r for r in summary["nt_dev"]["cumulative"]}
    nt_hold_cum = {r["stage"]: r for r in summary["nt_holdout"]["cumulative"]}
    poxy_cum = {r["step"]: r for r in summary["poxy"]["cumulative"]}
    blind_cum = {r["stage"]: r for r in summary["blind_tier1"]["cumulative"]}
    chal_cum = {r["step"]: r for r in summary["challenge"]["cumulative"]}

    for step_name, _ in CUMULATIVE_ORDER:
        d = nt_dev_cum[step_name]
        h = nt_hold_cum[step_name]
        p = poxy_cum[step_name]
        b = blind_cum[step_name]
        ch = chal_cum.get(step_name)
        ch_str = (
            f"{ch['overall_passed']}/{ch['overall_total']} "
            f"({ch['polysemy_passed']}/{ch['polysemy_total']})"
            if ch is not None
            else "—"
        )
        lines.append(
            f"| `{step_name}` | "
            f"**{d['ordered_lemma_f1']:.4f}** ({d['avg_cands_per_chunk']:.1f}) | "
            f"**{h['ordered_lemma_f1']:.4f}** ({h['avg_cands_per_chunk']:.1f}) | "
            f"**{p['convergent_ord_f1']:.4f}** / {p['convergent_clear_char_f1']:.4f} | "
            f"**{p['non_syn_ord_f1']:.4f}** / {p['non_syn_clear_char_f1']:.4f} | "
            f"**{b['ordered_lemma_f1']:.4f}** ({b['avg_cands_per_chunk']:.1f}) | "
            f"{ch_str} |"
        )

    lines.extend(
        [
            "",
            "### 1b. Surface F1, chrF++, and Bag F1 (NT Holdout & Blind Tier 1)",
            "",
            (
                "| Cumulative Pool | NT Holdout Surf / chrF++ / Bag "
                "| NT Holdout Per-Metric Surf / chrF++ "
                "| Blind Tier 1 Surf / chrF++ / Bag |"
            ),
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for step_name, _ in CUMULATIVE_ORDER:
        h = nt_hold_cum[step_name]
        b = blind_cum[step_name]
        lines.append(
            f"| `{step_name}` | "
            f"{h['ordered_surface_f1']:.4f} / {h['chrf_pp']:.4f} "
            f"/ {h['bag_lemma_f1']:.4f} | "
            f"{h['per_metric_surface_f1']:.4f} / {h['per_metric_chrf_pp']:.4f} | "
            f"{b['ordered_surface_f1']:.4f} / {b['chrf_pp']:.4f} "
            f"/ {b['bag_lemma_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Standalone Per-Generator Oracle",
            "",
            (
                "| Generator | NT Dev Ord F1 (Cands) | NT Holdout Ord F1 (Cands) "
                "| P.Oxy. Conv Ord F1 | P.Oxy. Non-Syn Ord F1 "
                "| Blind Tier 1 Ord F1 (Cands) | Challenge Pass (Poly) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for src in STANDALONE_SOURCES:
        d = summary["nt_dev"]["standalone"][src]
        h = summary["nt_holdout"]["standalone"][src]
        p = summary["poxy"]["standalone"][src]
        b = summary["blind_tier1"]["standalone"][src]
        ch = summary["challenge"]["standalone"].get(src)
        ch_str = (
            f"{ch['overall_passed']}/{ch['overall_total']} "
            f"({ch['polysemy_passed']}/{ch['polysemy_total']})"
            if ch is not None
            else "—"
        )
        lines.append(
            f"| `{src}` | "
            f"{d['ordered_lemma_f1']:.4f} ({d['avg_cands_per_chunk']:.1f}) | "
            f"{h['ordered_lemma_f1']:.4f} ({h['avg_cands_per_chunk']:.1f}) | "
            f"{p['convergent_ord_f1']:.4f} | "
            f"{p['non_syn_ord_f1']:.4f} | "
            f"{b['ordered_lemma_f1']:.4f} ({b['avg_cands_per_chunk']:.1f}) | "
            f"{ch_str} |"
        )

    lines.extend(
        [
            "",
            "## 3. Challenge Polysemy Recovery (`ⲛⲟⲉⲓⲕ`, `ϩⲉ`, `ⲡⲱϩ`, `ϣⲓⲛⲉ`)",
            "",
            (
                "| Probe | Coptic | v5 Baseline | `v5_sense_branch` (masked / alt) "
                "| Best Pool Recovery (Generator) |"
            ),
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary["challenge"]["polysemy_detail"]:
        pg = row["per_generator"]
        b_status = "PASS" if row["v5_baseline_passed"] else "FAIL"
        sb = pg["v5_sense_branch"]
        gm = pg["v5_gloss_masked"]
        sa = pg["v5_sense_alt"]
        sb_str = (
            f"{'PASS' if sb['passed'] else 'FAIL'} "
            f"(mask={'P' if gm['passed'] else 'F'}, "
            f"alt={'P' if sa['passed'] else 'F'}): "
            f"`{sb['best_text']}`"
        )
        pass_gens = [
            g
            for g in (
                "v5_wide_beam",
                "v5_per_seed",
                "v5_eps_sample",
                "v5_sense_branch",
                "v4_beam",
            )
            if pg[g]["passed"]
        ]
        if pass_gens:
            first_g = pass_gens[0]
            best_str = (
                f"PASS via `{','.join(pass_gens)}` -> `{pg[first_g]['best_text']}`"
            )
        else:
            best_str = "FAIL across all generators"
        lines.append(
            f"| `{row['probe_id']}` | `{row['coptic_text']}` | "
            f"{b_status}: `{row['v5_baseline_text']}` | {sb_str} | {best_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Zero-Tuning `v5 + v4` Cross-Scored Selection Check",
            "",
            (
                "| Selection Rule | NT Dev Ord / Surf F1 "
                "| NT Holdout Ord / Surf F1 | P.Oxy. Conv / Non-Syn Ord F1 "
                "| Blind Tier 1 Ord / Surf F1 | Challenge Pass (Poly) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rule_name in (
        "v5_baseline",
        "v5_geom_only",
        "v5_geom_plus_v4_fwd",
        "v5_geom_plus_v4_fwd_plus_v5_lm_raw",
        "v5_geom_plus_v4_fwd_plus_008_v5_lm",
        "v5_geom_plus_v4_fwd_plus_v5_rev_lm",
    ):
        d = summary["nt_dev"]["zero_tuning"][rule_name]
        h = summary["nt_holdout"]["zero_tuning"][rule_name]
        p = summary["poxy"]["zero_tuning"][rule_name]
        b = summary["blind_tier1"]["zero_tuning"][rule_name]
        ch = summary["challenge"]["zero_tuning"][rule_name]
        ch_cell = (
            f"{ch['overall_passed']}/{ch['overall_total']} "
            f"({ch['polysemy_passed']}/{ch['polysemy_total']})"
        )
        lines.append(
            f"| `{rule_name}` | "
            f"{d['ordered_lemma_f1']:.4f} / {d['ordered_surface_f1']:.4f} | "
            f"{h['ordered_lemma_f1']:.4f} / {h['ordered_surface_f1']:.4f} | "
            f"{p['convergent_ord_f1']:.4f} / {p['non_syn_ord_f1']:.4f} | "
            f"{b['ordered_lemma_f1']:.4f} / {b['ordered_surface_f1']:.4f} | "
            f"{ch_cell} |"
        )

    lines.extend(
        [
            "",
            "## 5. Runtime per Unit & Oracle-per-Second ROI (Wave 3 Recommendations)",
            "",
            (
                "| Generator | Mean Sec / Unit | Marginal Δ NT Holdout F1 "
                "| Marginal Δ P.Oxy. Conv F1 | Marginal Δ Blind Tier 1 F1 "
                "| Mean Δ F1 (3 OOD Splits) | ROI (Δ F1 pts / sec) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary["runtime_roi"]:
        lines.append(
            f"| `{r['generator']}` | {r['mean_sec_per_unit']:.3f}s | "
            f"{r['delta_nt_holdout_f1']:+.4f} | {r['delta_poxy_conv_f1']:+.4f} | "
            f"{r['delta_blind_tier1_f1']:+.4f} | {r['mean_ood_delta_f1']:+.4f} | "
            f"**{r['roi_f1_pts_per_sec']:+.2f}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    repo_root: Path,
    out_dir: Path,
    device: str = "auto",
    reuse_pools: bool = False,
    config: DiversePoolConfig | None = None,
) -> dict[str, Any]:
    """Run full Wave 2A candidate pooling and multi-split oracle benchmark."""
    root = require_repo_root(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    pool_cfg = config or DiversePoolConfig()
    print("[diverse_gen] Loading model-v5 and model-v4...", flush=True)
    pooler = DiverseCandidatePooler.from_model_dirs(
        v5_dir=root / MODEL_V5_REL,
        v4_dir=root / MODEL_V4_REL,
        device=device,
        config=pool_cfg,
    )
    print(f"[diverse_gen] Loaded on device={pooler.v5.device}", flush=True)

    coptic_analyzer = CopticAnalyzer.load_shards(root / MODEL_V5_REL)

    # 1. Load all 5 datasets
    nt_dev_pairs = _load_nt_split_pairs(root, coptic_analyzer, PassageRole.DEV)
    nt_hold_pairs = _load_nt_split_pairs(root, coptic_analyzer, PassageRole.HOLDOUT)

    clause_map = FragmentClauseMap.model_validate_json(
        (root / FRAGMENT_CLAUSE_MAP_REL).read_text(encoding="utf-8")
    )
    frag_corpus = load_fragment_corpus(resolve_fragments_corpus_path(root))
    thomas_corpus = load_thomas_corpus(resolve_thomas_path(root))
    poxy_uid_set = {sp.unit_id for sp in clause_map.spans}
    poxy_units_list = [u for u in thomas_corpus.units if u.unit_id in poxy_uid_set]
    poxy_units_by_id = {u.unit_id: u for u in poxy_units_list}

    challenge_probes = build_challenge_probes()

    blind_ds = BlindCorpusDataset.model_validate_json(
        (root / BLIND_CORPUS_REL).read_text(encoding="utf-8")
    )
    blind_t1_items = [it for it in blind_ds.items if it.tier == TIER_STRICT_BITEXT]
    blind_t1_coptic = {it.unit_id: it.coptic_unit for it in blind_t1_items}
    blind_t1_greek = {
        it.unit_id: _blind_item_to_greek_unit(it, pooler.v5.inflector)
        for it in blind_t1_items
    }

    # 2. Pool or reload diverse candidates on all 5 datasets
    paths = {
        "nt_dev": out_dir / "candidates_nt_dev.jsonl",
        "nt_holdout": out_dir / "candidates_nt_holdout.jsonl",
        "thomas_poxy": out_dir / "candidates_thomas_poxy.jsonl",
        "challenge": out_dir / "candidates_challenge.jsonl",
        "blind_tier1": out_dir / "candidates_blind_tier1.jsonl",
    }
    split_units: dict[str, list[CopticUnit]] = {
        "nt_dev": [c for c, _ in nt_dev_pairs],
        "nt_holdout": [c for c, _ in nt_hold_pairs],
        "thomas_poxy": poxy_units_list,
        "challenge": [p.coptic_unit for p in challenge_probes],
        "blind_tier1": [it.coptic_unit for it in blind_t1_items],
    }

    diverse_traces_by_split: dict[str, list[ChunkTrace]] = {}
    all_gen_timings: dict[str, list[float]] = defaultdict(list)
    split_timings: dict[str, float] = {}

    for sname, units in split_units.items():
        p_out = paths[sname]
        if reuse_pools and p_out.is_file():
            diverse_traces_by_split[sname] = load_chunk_traces_jsonl(p_out)
            split_timings[sname] = 0.0
            n_reused = len(diverse_traces_by_split[sname])
            print(
                f"[diverse_gen] Reused {p_out.name} ({n_reused} chunks)",
                flush=True,
            )
        else:
            tr_list, g_times, dt = _pool_units_with_progress(pooler, units, label=sname)
            write_chunk_traces_jsonl(tr_list, p_out)
            diverse_traces_by_split[sname] = tr_list
            split_timings[sname] = dt
            for gname, vals in g_times.items():
                all_gen_timings[gname].extend(vals)

    # 3. Load external Wave 1A (oracle), Wave 1D (knn_mt), Wave 1E (pbsmt) traces
    def _unit_traces_to_chunk_map(
        ut_list: Sequence[UnitTrace],
        filter_uids: set[str] | None = None,
    ) -> dict[tuple[str, int], ChunkTrace]:
        res: dict[tuple[str, int], ChunkTrace] = {}
        for ut in ut_list:
            if filter_uids is not None and ut.unit_id not in filter_uids:
                continue
            for ch in ut.chunks:
                res[(ch.unit_id, ch.chunk_idx)] = ch
        return res

    def _chunk_traces_to_map(
        ch_list: Sequence[ChunkTrace],
        filter_uids: set[str] | None = None,
    ) -> dict[tuple[str, int], ChunkTrace]:
        return {
            (ch.unit_id, ch.chunk_idx): ch
            for ch in ch_list
            if filter_uids is None or ch.unit_id in filter_uids
        }

    v5_b8_nt_dev = _unit_traces_to_chunk_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_nt_dev.jsonl")
    )
    v5_b8_nt_hold = _unit_traces_to_chunk_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_nt_holdout.jsonl")
    )
    v5_b8_poxy = _unit_traces_to_chunk_map(
        load_unit_traces_jsonl(root / ORACLE_DIR_REL / "traces_thomas.jsonl"),
        filter_uids=poxy_uid_set,
    )
    v5_b8_challenge = _decode_v5_beam8_chunks(
        pooler.v5, split_units["challenge"], label="challenge"
    )
    v5_b8_blind_t1 = _decode_v5_beam8_chunks(
        pooler.v5, split_units["blind_tier1"], label="blind_tier1"
    )

    knn_nt_dev = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / KNN_DIR_REL / "candidates_nt_dev.jsonl")
    )
    knn_nt_hold = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / KNN_DIR_REL / "candidates_nt_holdout.jsonl")
    )
    knn_poxy = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / KNN_DIR_REL / "candidates_thomas.jsonl"),
        filter_uids=poxy_uid_set,
    )
    t1_uid_set = {it.unit_id for it in blind_t1_items}
    knn_blind_t1 = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / KNN_DIR_REL / "candidates_blind.jsonl"),
        filter_uids=t1_uid_set,
    )

    pbsmt_nt_dev = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / PBSMT_DIR_REL / "candidates_nt_dev.jsonl")
    )
    pbsmt_nt_hold = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / PBSMT_DIR_REL / "candidates_nt_holdout.jsonl")
    )
    pbsmt_poxy = _chunk_traces_to_map(
        load_chunk_traces_jsonl(root / PBSMT_DIR_REL / "candidates_thomas.jsonl"),
        filter_uids=poxy_uid_set,
    )
    pbsmt_blind_t1 = _decode_pbsmt_chunks(
        root, split_units["blind_tier1"], v5_decoder=pooler.v5, label="blind_tier1"
    )

    # Helper to evaluate NT-like splits (NT Dev, NT Holdout, Blind Tier 1)
    def _eval_nt_split_full(
        *,
        split_label: str,
        unit_ids: Sequence[str],
        coptic_by_id: Mapping[str, CopticUnit],
        greek_by_id: Mapping[str, GreekUnit],
        diverse_list: Sequence[ChunkTrace],
        v5_b8_map: Mapping[tuple[str, int], ChunkTrace],
        knn_map: Mapping[tuple[str, int], ChunkTrace],
        pbsmt_map: Mapping[tuple[str, int], ChunkTrace],
    ) -> dict[str, Any]:
        div_map = _chunk_traces_to_map(diverse_list)
        ch_meta: dict[str, list[ChunkTrace]] = defaultdict(list)
        for ch in diverse_list:
            ch_meta[ch.unit_id].append(ch)
        for uid in ch_meta:
            ch_meta[uid].sort(key=lambda c: c.chunk_idx)

        b8_sel = {
            k: normalize_greek_target(v.selected_text) for k, v in v5_b8_map.items()
        }
        by_src = _extract_source_candidates(
            div_map,
            v5_beam8_chunks=v5_b8_map,
            knn_chunks=knn_map,
            pbsmt_chunks=pbsmt_map,
        )

        cumulative_rows: list[dict[str, Any]] = []
        for step_name, srcs in CUMULATIVE_ORDER:
            ut_list, avg_c = _build_union_unit_traces(
                unit_ids, ch_meta, by_src, srcs, baseline_selected=b8_sel
            )
            row = _eval_nt_like_union_oracle(
                label=step_name,
                unit_traces=ut_list,
                coptic_units=coptic_by_id,
                greek_units=greek_by_id,
                inflector=pooler.v5.inflector,
                ccl_lexicon=pooler.v5.ccl_lexicon,
                paradigm_inflector=pooler.v5.paradigm_inflector,
                avg_cands=avg_c,
            )
            cumulative_rows.append(row)

        standalone_rows: dict[str, dict[str, Any]] = {}
        for src_name in STANDALONE_SOURCES:
            ut_list, avg_c = _build_union_unit_traces(
                unit_ids, ch_meta, by_src, (src_name,), baseline_selected=b8_sel
            )
            standalone_rows[src_name] = _eval_nt_like_union_oracle(
                label=src_name,
                unit_traces=ut_list,
                coptic_units=coptic_by_id,
                greek_units=greek_by_id,
                inflector=pooler.v5.inflector,
                ccl_lexicon=pooler.v5.ccl_lexicon,
                paradigm_inflector=pooler.v5.paradigm_inflector,
                avg_cands=avg_c,
            )

        zero_tuning = _eval_zero_tuning_selection_nt(
            unit_ids=unit_ids,
            coptic_units=coptic_by_id,
            greek_units=greek_by_id,
            diverse_chunks=div_map,
            chunk_meta=ch_meta,
            v5_baseline_selected=b8_sel,
            pooler=pooler,
        )
        print(
            f"[diverse_gen] Evaluated {split_label}: "
            f"v5_sel={cumulative_rows[0]['ordered_lemma_f1']:.4f} -> "
            f"v5_b8={cumulative_rows[1]['ordered_lemma_f1']:.4f} -> "
            f"5gen={cumulative_rows[6]['ordered_lemma_f1']:.4f} -> "
            f"full_union={cumulative_rows[-1]['ordered_lemma_f1']:.4f}",
            flush=True,
        )
        return {
            "cumulative": cumulative_rows,
            "standalone": standalone_rows,
            "zero_tuning": zero_tuning,
        }

    # 4. Evaluate NT Dev, NT Holdout, Blind Tier 1
    nt_dev_summary = _eval_nt_split_full(
        split_label="nt_dev",
        unit_ids=[g.unit_id for _, g in nt_dev_pairs],
        coptic_by_id={c.unit_id: c for c, _ in nt_dev_pairs},
        greek_by_id={g.unit_id: g for _, g in nt_dev_pairs},
        diverse_list=diverse_traces_by_split["nt_dev"],
        v5_b8_map=v5_b8_nt_dev,
        knn_map=knn_nt_dev,
        pbsmt_map=pbsmt_nt_dev,
    )
    nt_hold_summary = _eval_nt_split_full(
        split_label="nt_holdout",
        unit_ids=[g.unit_id for _, g in nt_hold_pairs],
        coptic_by_id={c.unit_id: c for c, _ in nt_hold_pairs},
        greek_by_id={g.unit_id: g for _, g in nt_hold_pairs},
        diverse_list=diverse_traces_by_split["nt_holdout"],
        v5_b8_map=v5_b8_nt_hold,
        knn_map=knn_nt_hold,
        pbsmt_map=pbsmt_nt_hold,
    )
    blind_t1_summary = _eval_nt_split_full(
        split_label="blind_tier1",
        unit_ids=[it.unit_id for it in blind_t1_items],
        coptic_by_id=blind_t1_coptic,
        greek_by_id=blind_t1_greek,
        diverse_list=diverse_traces_by_split["blind_tier1"],
        v5_b8_map=v5_b8_blind_t1,
        knn_map=knn_blind_t1,
        pbsmt_map=pbsmt_blind_t1,
    )
    # Cross-check exact BlindEvalMetrics on Blind Tier 1 zero-tuning winners
    blind_t1_exact: dict[str, Any] = {}
    div_b1_map = _chunk_traces_to_map(diverse_traces_by_split["blind_tier1"])
    for rname, sfn in (
        ("v5_baseline", None),
        (
            "v5_geom_plus_v4_fwd_plus_008_v5_lm",
            lambda f: (
                float(f.get("v5_fwd_geom_n", -1e9))
                + float(f.get("v4_fwd_n", -1e9))
                + 0.08 * float(f.get("v5_lm_n", -1e9))
            ),
        ),
        (
            "v5_geom_plus_v4_fwd_plus_v5_lm_raw",
            lambda f: (
                float(f.get("v5_fwd_geom_n", -1e9))
                + float(f.get("v4_fwd_n", -1e9))
                + float(f.get("v5_lm_n", -1e9))
            ),
        ),
    ):
        rows_b: list[tuple[BlindCorpusItem, GeneratedUnit]] = []
        for it in blind_t1_items:
            key = (it.unit_id, 0)
            if sfn is None:
                txt = normalize_greek_target(v5_b8_blind_t1[key].selected_text)
            else:
                ch = div_b1_map[key]
                txt = (
                    normalize_greek_target(
                        max(ch.candidates, key=lambda c: sfn(c.features)).text
                    )
                    if ch.candidates
                    else ""
                )
            toks = analyze_greek_text_tokens(
                txt,
                pooler.v5.inflector,
                default_coptic_seqs=[m.seq for m in it.coptic_unit.morphemes],
            )
            rows_b.append(
                (
                    it,
                    GeneratedUnit(
                        unit_id=it.unit_id,
                        coptic_source_id=it.coptic_unit.source_id,
                        coptic_text=it.coptic_unit.normalized_text,
                        greek_text=txt,
                        tokens=toks,
                    ),
                )
            )
        blind_t1_exact[rname] = _score_blind_subset(
            rows_b, analyzer=pooler.v5.inflector, critic=pooler.v5.agreement_critic
        ).model_dump()
    blind_t1_summary["exact_blind_metrics"] = blind_t1_exact

    # 5. Evaluate P.Oxy. 20 Thomas units using exact eval/oracle.py lacuna-aware scoring
    downloads = root / "data" / "downloads"
    nt_split = load_nt_split(resolve_nt_split_path(root))
    holdout_ids = {
        uid
        for p in nt_split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads / "lxx-swete",
    )
    poxy_div_list = diverse_traces_by_split["thomas_poxy"]
    poxy_div_map = _chunk_traces_to_map(poxy_div_list)
    poxy_ch_meta: dict[str, list[ChunkTrace]] = defaultdict(list)
    for ch in poxy_div_list:
        poxy_ch_meta[ch.unit_id].append(ch)
    for uid in poxy_ch_meta:
        poxy_ch_meta[uid].sort(key=lambda c: c.chunk_idx)
    poxy_b8_sel = {
        k: normalize_greek_target(v.selected_text) for k, v in v5_b8_poxy.items()
    }
    poxy_by_src = _extract_source_candidates(
        poxy_div_map,
        v5_beam8_chunks=v5_b8_poxy,
        knn_chunks=knn_poxy,
        pbsmt_chunks=pbsmt_poxy,
    )
    poxy_ordered_uids = [u.unit_id for u in poxy_units_list]

    # Precompute cross-attention span-sliceable tokens ONCE on the full superset!
    superset_sources = CUMULATIVE_ORDER[-1][1]
    superset_traces, _ = _build_union_unit_traces(
        poxy_ordered_uids,
        poxy_ch_meta,
        poxy_by_src,
        superset_sources,
        baseline_selected=poxy_b8_sel,
    )
    superset_by_uid = {ut.unit_id: ut for ut in superset_traces}
    poxy_chunk_cand_tokens = _build_poxy_chunk_cand_tokens(
        clause_map=clause_map,
        thomas_units=poxy_units_by_id,
        thomas_traces=superset_by_uid,
        selected_generated=None,
        inflector=pooler.v5.inflector,
        decoder=pooler.v5,
        ccl_lexicon=pooler.v5.ccl_lexicon,
        paradigm_inflector=pooler.v5.paradigm_inflector,
    )

    def _eval_poxy_subset(step_name: str, srcs: Sequence[str]) -> dict[str, Any]:
        ut_list, avg_c = _build_union_unit_traces(
            poxy_ordered_uids,
            poxy_ch_meta,
            poxy_by_src,
            srcs,
            baseline_selected=poxy_b8_sel,
        )
        ut_map = {ut.unit_id: ut for ut in ut_list}
        poxy_stages, _ = evaluate_poxy_oracle(
            clause_map=clause_map,
            frag_corpus=frag_corpus,
            thomas_units=poxy_units_by_id,
            thomas_traces=ut_map,
            selected_generated=None,
            lemmatiser=lemmatiser,
            inflector=pooler.v5.inflector,
            decoder=pooler.v5,
            ccl_lexicon=pooler.v5.ccl_lexicon,
            paradigm_inflector=pooler.v5.paradigm_inflector,
            weights=pooler.v5.weights,
            chunk_cand_tokens=poxy_chunk_cand_tokens,
        )

        def _all_stage(stratum: str) -> PoxyStageOracleMetrics:
            return next(m for m in poxy_stages[stratum] if m.stage == "all_stages")

        cv = _all_stage("convergent")
        ns = _all_stage("convergent_non_synoptic")
        sy = _all_stage("convergent_synoptic")
        ov = _all_stage("overall")
        return {
            "step": step_name,
            "avg_cands_per_chunk": avg_c,
            "convergent_ord_f1": cv.surviving_only_ordered_content_lemma_f1,
            "convergent_clear_char_f1": cv.clear_surviving_char_f1_itacism,
            "convergent_direct_clear_char_f1": cv.per_metric_clear_char_f1_itacism,
            "non_syn_ord_f1": ns.surviving_only_ordered_content_lemma_f1,
            "non_syn_clear_char_f1": ns.clear_surviving_char_f1_itacism,
            "non_syn_direct_clear_char_f1": ns.per_metric_clear_char_f1_itacism,
            "synoptic_ord_f1": sy.surviving_only_ordered_content_lemma_f1,
            "overall_ord_f1": ov.surviving_only_ordered_content_lemma_f1,
        }

    poxy_cumulative = [
        _eval_poxy_subset(step_name, srcs) for step_name, srcs in CUMULATIVE_ORDER
    ]
    poxy_standalone = {
        src_name: _eval_poxy_subset(src_name, (src_name,))
        for src_name in STANDALONE_SOURCES
    }
    poxy_zero_tuning = _eval_zero_tuning_selection_poxy(
        repo_root=root,
        poxy_units=poxy_units_by_id,
        diverse_chunks=poxy_div_map,
        chunk_meta=poxy_ch_meta,
        v5_baseline_selected=poxy_b8_sel,
        chunk_cand_tokens=poxy_chunk_cand_tokens,
        pooler=pooler,
    )
    print(
        f"[diverse_gen] Evaluated P.Oxy.: "
        f"Conv {poxy_cumulative[0]['convergent_ord_f1']:.4f} -> "
        f"b8 {poxy_cumulative[1]['convergent_ord_f1']:.4f} -> "
        f"5gen {poxy_cumulative[6]['convergent_ord_f1']:.4f} -> "
        f"full {poxy_cumulative[-1]['convergent_ord_f1']:.4f} | "
        f"Non-Syn {poxy_cumulative[0]['non_syn_ord_f1']:.4f} -> "
        f"full {poxy_cumulative[-1]['non_syn_ord_f1']:.4f}",
        flush=True,
    )

    # 6. Evaluate Challenge Suite (46 probes + polysemy detail)
    chal_div_map = _chunk_traces_to_map(diverse_traces_by_split["challenge"])
    challenge_summary = _eval_challenge_pools(
        probes=challenge_probes,
        diverse_chunks=chal_div_map,
        v5_beam8_chunks=v5_b8_challenge,
        pooler=pooler,
    )
    print(
        f"[diverse_gen] Evaluated Challenge Suite: "
        f"v5_sel={challenge_summary['cumulative'][0]['overall_passed']}/46 "
        f"(poly {challenge_summary['cumulative'][0]['polysemy_passed']}/8) -> "
        f"5gen={challenge_summary['cumulative'][-1]['overall_passed']}/46 "
        f"(poly {challenge_summary['cumulative'][-1]['polysemy_passed']}/8)",
        flush=True,
    )

    # 7. Compute per-generator runtime per unit & Oracle-per-second ROI
    nt_hold_by_step = {r["stage"]: r for r in nt_hold_summary["cumulative"]}
    poxy_by_step = {r["step"]: r for r in poxy_cumulative}
    blind_by_step = {r["stage"]: r for r in blind_t1_summary["cumulative"]}

    roi_specs: tuple[tuple[str, str, str], ...] = (
        ("v5_wide_beam", "v5_beam8", "+v5_wide_beam"),
        ("v5_per_seed", "+v5_wide_beam", "+v5_per_seed"),
        ("v5_eps_sample", "+v5_per_seed", "+v5_eps_sample"),
        ("v5_sense_branch", "+v5_eps_sample", "+v5_sense_branch"),
        ("v4_beam", "+v5_sense_branch", "+v4_cross_gen"),
    )
    runtime_roi: list[dict[str, Any]] = []
    for gen_key, prev_step, cur_step in roi_specs:
        vals = all_gen_timings.get(gen_key, [])
        mean_sec = sum(vals) / max(len(vals), 1)
        d_hold = round(
            nt_hold_by_step[cur_step]["ordered_lemma_f1"]
            - nt_hold_by_step[prev_step]["ordered_lemma_f1"],
            4,
        )
        d_poxy = round(
            poxy_by_step[cur_step]["convergent_ord_f1"]
            - poxy_by_step[prev_step]["convergent_ord_f1"],
            4,
        )
        d_blind = round(
            blind_by_step[cur_step]["ordered_lemma_f1"]
            - blind_by_step[prev_step]["ordered_lemma_f1"],
            4,
        )
        mean_d = round((d_hold + d_poxy + d_blind) / 3.0, 4)
        roi = round((mean_d * 100.0) / max(mean_sec, 1e-4), 2) if vals else 0.0
        runtime_roi.append(
            {
                "generator": gen_key,
                "n_units": len(vals),
                "mean_sec_per_unit": round(mean_sec, 4),
                "delta_nt_holdout_f1": d_hold,
                "delta_poxy_conv_f1": d_poxy,
                "delta_blind_tier1_f1": d_blind,
                "mean_ood_delta_f1": mean_d,
                "roi_f1_pts_per_sec": roi,
            }
        )
    if all_gen_timings.get("enrich_features"):
        ef_vals = all_gen_timings["enrich_features"]
        enrich_mean_sec = round(sum(ef_vals) / len(ef_vals), 4)
    else:
        enrich_mean_sec = 0.0

    summary: dict[str, Any] = {
        "device": str(pooler.v5.device),
        "total_elapsed_seconds": round(time.perf_counter() - t_global, 2),
        "split_pooling_seconds": split_timings,
        "enrich_features_mean_sec_per_unit": enrich_mean_sec,
        "config": pool_cfg.model_dump(mode="json"),
        "nt_dev": nt_dev_summary,
        "nt_holdout": nt_hold_summary,
        "poxy": {
            "cumulative": poxy_cumulative,
            "standalone": poxy_standalone,
            "zero_tuning": poxy_zero_tuning,
        },
        "blind_tier1": blind_t1_summary,
        "challenge": challenge_summary,
        "runtime_roi": runtime_roi,
    }

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_path = out_dir / "report.md"
    report_path.write_text(_format_markdown_report(summary), encoding="utf-8")
    print(f"[diverse_gen] Wrote {summary_path} and {report_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Wave 2A diverse candidate pooling & multi-split oracle eval."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_REL)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--reuse-pools",
        action="store_true",
        help="Reuse existing candidates_*.jsonl under out-dir if present.",
    )
    args = parser.parse_args(argv)
    run_evaluation(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        device=args.device,
        reuse_pools=args.reuse_pools,
    )


if __name__ == "__main__":
    main()
