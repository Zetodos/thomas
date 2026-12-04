# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""Wave 2E evaluation, feature export, and polysemy minimal-pair benchmark runner.

Builds (or loads) the zero-leakage 4-layer ``BilingualRetrievalIndex``,
benchmarks contextual sense discrimination on Wave 1B's Polysemy Minimal-Pair
Suite (+ ``ϣⲓⲛⲉ`` seek vs greet), scores every candidate across Wave 1A
(``traces_*.jsonl``), Wave 1D (PBSMT), and Wave 1E (kNN-MT) pools, exports
feature JSONLs under ``data/experiments/retrieval_tm/``, computes exact
``(oracle - selected)`` deltas and correlations, and measures standalone
reranking deltas (strictly tuned on NT Dev 51 only).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    CONTENT_POS,
    FragStratumMetrics,
    NtHoldoutMetrics,
    _AttestedGreekLemmatiser,
    _lcs_len,
    _morph_matches,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    evaluate_poxy_fragments_detailed,
    normalize_polytonic_surface,
)
from zetodos_thomas.eval.challenge_suite import ChallengeProbe, build_challenge_probes
from zetodos_thomas.eval.oracle import load_unit_traces_jsonl
from zetodos_thomas.experiments.retrieval_tm.index import (
    BilingualRetrievalIndex,
    GreekRetrievalToken,
    norm_greek_lemma,
    tag_greek_text_tokens,
)
from zetodos_thomas.experiments.retrieval_tm.sense_scorer import (
    RetrievalSenseScore,
    RetrievalSenseScorer,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.fragments import load_fragment_corpus
from zetodos_thomas.ingest.holdouts import load_nt_split
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.paths import (
    resolve_fragments_corpus_path,
    resolve_nt_split_path,
    resolve_thomas_path,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.schemas.candidate_trace import ChunkTrace
from zetodos_thomas.schemas.evidence import FragmentClauseMap
from zetodos_thomas.schemas.generated import GeneratedToken, GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekUnit,
)

DEFAULT_OUT_DIR_REL = Path("data/experiments/retrieval_tm")
MODEL_V5_REL = Path("data/mappings/model-v5")
TAGGER_REL = Path("data/experiments/greek_tagger/morph_tagger.json")
ORACLE_DIR_REL = Path("data/experiments/oracle")
PBSMT_DIR_REL = Path("data/experiments/pbsmt")
KNN_DIR_REL = Path("data/experiments/knn_mt")

FEATURE_KEYS: tuple[str, ...] = (
    "tm_phrase_hit_rate",
    "tm_dep_hit_rate",
    "ctx_sense_log_odds",
    "ctx_sense_clash_pen",
    "tm_morph_hit_rate",
)


# ----------------------------------------------------------------------
# Polysemy Minimal-Pair Suite (Wave 1B 8 probes + ϣⲓⲛⲉ seek vs greet pair)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class PolysemyMinimalPairCase:
    """One probe paired with faithful vs minimal-pair wrong-sense Greek candidates."""

    probe_id: str
    pair_group: str
    target_coptic_lemma: str
    description: str
    morphemes: tuple[CopticMorpheme, ...]
    faithful_greek: str
    wrong_greek: str
    target_sense_lemmas: tuple[str, ...]
    forbidden_sense_lemmas: tuple[str, ...]


def build_polysemy_minimal_pair_cases() -> list[PolysemyMinimalPairCase]:
    """Construct the 10-probe / 5-pair Polysemy Minimal-Pair Suite.

    Uses the exact 8 Wave 1B ``polysemous_word_sense`` probes plus the
    ``morph_imp_and_fut`` (``ϣⲓⲛⲉ`` seek) probe and a matched ``ϣⲓⲛⲉ`` greet
    probe, paired with faithful vs minimal-pair wrong-sense Greek candidates
    (incorporating actual ``model-v5`` Wave 1B error outputs).
    """
    probes_by_id: dict[str, ChallengeProbe] = {
        p.probe_id: p for p in build_challenge_probes()
    }

    # Exact minimal pairs (faithful_greek, wrong_greek, target_coptic_lemma)
    spec: list[tuple[str, str, str, str]] = [
        (
            "sense_he_find",
            "ϩⲉ",
            "καί εὗρεν θησαυρόν ἐν τῷ ἀγρῷ",
            "καί ἔπεσεν θησαυρόν ἐν τῷ ἀγρῷ",
        ),
        (
            "sense_he_fall_pit",
            "ϩⲉ",
            "καί ἔπεσεν εἰς βόθυνον",
            "καί εὗρεν εἰς βόθυνον",
        ),
        (
            "sense_noeik_loaves",
            "ⲛⲟⲉⲓⲕ",
            "καί ἔλαβεν ἡ γυνή μικράν ζύμην καί ἐποίησεν ἄρτους μεγάλους",
            "καί ἔλαβεν ἡ γυνή μικράν ζύμην καί ἐποίησεν μοιχούς μεγάλους",
        ),
        (
            "sense_noeik_adulterer",
            "ⲛⲟⲉⲓⲕ",
            "ὁ ἄνθρωπος ἐκεῖνος μοιχός ἐστίν καί κλέπτης ἐστίν",
            "ὁ ἄνθρωπος ἐκεῖνος ἄρτος ἐστίν καί κλέπτης ἐστίν",
        ),
        (
            "sense_poh_split",
            "ⲡⲱϩ",
            "καί ἔσχισεν ξύλον",
            "καί ἔφθασεν ξύλον",
        ),
        (
            "sense_poh_reach",
            "ⲡⲱϩ",
            "καί ἦλθεν εἰς τήν πόλιν",
            "καί εἰς τήν πόλιν ἐσχίσθη",
        ),
        (
            "sense_mou_noun",
            "ⲙⲟⲩ",
            "ὁ θάνατος τῶν ἀνθρώπων",
            "ἀποθνήσκει τῶν ἀνθρώπων",
        ),
        (
            "sense_mou_verb",
            "ⲙⲟⲩ",
            "ἀποθανεῖται ἐν ταῖς ἁμαρτίαις αὐτοῦ",
            "θάνατος ἐν ταῖς ἁμαρτίαις αὐτοῦ",
        ),
    ]

    cases: list[PolysemyMinimalPairCase] = []
    for pid, c_lem, faithful, wrong in spec:
        p = probes_by_id[pid]
        cases.append(
            PolysemyMinimalPairCase(
                probe_id=pid,
                pair_group=p.pair_group or pid,
                target_coptic_lemma=c_lem,
                description=p.description,
                morphemes=tuple(p.coptic_unit.morphemes),
                faithful_greek=faithful,
                wrong_greek=wrong,
                target_sense_lemmas=tuple(p.checks["target_sense_lemmas"]),
                forbidden_sense_lemmas=tuple(p.checks["forbidden_sense_lemmas"]),
            )
        )

    # 5th pair: ϣⲓⲛⲉ seek (Wave 1B morph_imp_and_fut) vs greet
    p_seek = probes_by_id["morph_imp_and_fut"]
    cases.append(
        PolysemyMinimalPairCase(
            probe_id="sense_shine_seek",
            pair_group="sense_shine",
            target_coptic_lemma="ϣⲓⲛⲉ",
            description=(
                "ϣⲓⲛⲉ (VIMP) + ϩⲉ ('Seek and you will find') -> ζητέω, never ἀσπάζομαι"
            ),
            morphemes=tuple(p_seek.coptic_unit.morphemes),
            faithful_greek="ζητεῖτε καί εὑρήσετε",
            wrong_greek="ἀσπάσασθε καί εὑρήσετε",
            target_sense_lemmas=("ζητέω", "ἐκζητέω", "ἐπιζητέω"),
            forbidden_sense_lemmas=("ἀσπάζομαι",),
        )
    )
    greet_morphemes = (
        CopticMorpheme(seq=0, group_seq=0, norm="ϣⲓⲛⲉ", lemma="ϣⲓⲛⲉ", pos="VIMP"),
        CopticMorpheme(seq=1, group_seq=1, norm="ⲉ", lemma="ⲉ", pos="PREP"),
        CopticMorpheme(seq=2, group_seq=1, norm="ⲛⲉ", lemma="ⲡ", pos="ART"),
        CopticMorpheme(seq=3, group_seq=1, norm="ⲥⲛⲏⲩ", lemma="ⲥⲟⲛ", pos="N"),
    )
    cases.append(
        PolysemyMinimalPairCase(
            probe_id="sense_shine_greet",
            pair_group="sense_shine",
            target_coptic_lemma="ϣⲓⲛⲉ",
            description=(
                "ϣⲓⲛⲉ ⲉ ⲛⲉ ⲥⲛⲏⲩ ('Greet the brothers') -> ἀσπάζομαι, never ζητέω"
            ),
            morphemes=greet_morphemes,
            faithful_greek="ἀσπάσασθε τούς ἀδελφούς",
            wrong_greek="ζητεῖτε τούς ἀδελφούς",
            target_sense_lemmas=("ἀσπάζομαι",),
            forbidden_sense_lemmas=("ζητέω", "ἐκζητέω", "ἐπιζητέω"),
        )
    )
    return cases


def evaluate_polysemy_suite(
    scorer: RetrievalSenseScorer,
    *,
    exclude_synoptic_thomas: bool = False,
) -> dict[str, Any]:
    """Evaluate contextual sense discrimination and proposals on 10 probes."""
    cases = build_polysemy_minimal_pair_cases()
    rows: list[dict[str, Any]] = []
    lo_wins = 0
    clash_wins = 0
    combined_wins = 0
    prop_top1_hits = 0
    prop_top2_hits = 0
    pair_both_ok: dict[str, list[bool]] = {}

    for case in cases:
        sc_ok = scorer.score_candidate(
            case.morphemes,
            case.faithful_greek,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
        )
        sc_bad = scorer.score_candidate(
            case.morphemes,
            case.wrong_greek,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
        )
        lo_delta = sc_ok.ctx_sense_log_odds - sc_bad.ctx_sense_log_odds
        clash_delta = sc_bad.ctx_sense_clash_pen - sc_ok.ctx_sense_clash_pen
        comb_ok = sc_ok.ctx_sense_log_odds - sc_ok.ctx_sense_clash_pen
        comb_bad = sc_bad.ctx_sense_log_odds - sc_bad.ctx_sense_clash_pen
        comb_delta = comb_ok - comb_bad

        lo_win = lo_delta > 1e-6
        clash_win = clash_delta > 1e-6
        comb_win = comb_delta > 1e-6
        if lo_win:
            lo_wins += 1
        if clash_win:
            clash_wins += 1
        if comb_win:
            combined_wins += 1
        pair_both_ok.setdefault(case.pair_group, []).append(comb_win)

        # Evaluate decode-time propose_sense_candidates on the target lemma
        proposals = scorer.propose_sense_candidates(
            case.morphemes,
            top_k=3,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
        )
        tgt_bares = {norm_greek_lemma(x) for x in case.target_sense_lemmas}
        forb_bares = {norm_greek_lemma(x) for x in case.forbidden_sense_lemmas}
        target_prop = next(
            (pr for pr in proposals if pr.coptic_lemma == case.target_coptic_lemma),
            None,
        )
        prop_cands = (
            [
                {
                    "lemma": c.greek_canon,
                    "bare": c.greek_bare,
                    "posterior": c.posterior,
                    "total": c.total_score,
                    "cop": c.cop_score,
                    "grc": c.grc_score,
                }
                for c in target_prop.candidates
            ]
            if target_prop is not None
            else []
        )
        top1_ok = bool(
            prop_cands
            and prop_cands[0]["bare"] in tgt_bares
            and prop_cands[0]["bare"] not in forb_bares
        )
        top2_ok = bool(any(c["bare"] in tgt_bares for c in prop_cands[:2]))
        if top1_ok:
            prop_top1_hits += 1
        if top2_ok:
            prop_top2_hits += 1

        rows.append(
            {
                "probe_id": case.probe_id,
                "pair_group": case.pair_group,
                "target_coptic_lemma": case.target_coptic_lemma,
                "faithful_greek": case.faithful_greek,
                "wrong_greek": case.wrong_greek,
                "faithful_log_odds": round(sc_ok.ctx_sense_log_odds, 4),
                "wrong_log_odds": round(sc_bad.ctx_sense_log_odds, 4),
                "log_odds_delta": round(lo_delta, 4),
                "faithful_clash_pen": round(sc_ok.ctx_sense_clash_pen, 4),
                "wrong_clash_pen": round(sc_bad.ctx_sense_clash_pen, 4),
                "clash_delta": round(clash_delta, 4),
                "combined_delta": round(comb_delta, 4),
                "log_odds_win": lo_win,
                "clash_win": clash_win,
                "combined_win": comb_win,
                "propose_top1_ok": top1_ok,
                "propose_top2_ok": top2_ok,
                "proposed_senses": prop_cands,
            }
        )

    n = len(cases)
    pairs_consistent = sum(1 for vs in pair_both_ok.values() if all(vs))
    return {
        "exclude_synoptic_thomas": exclude_synoptic_thomas,
        "total_probes": n,
        "total_pairs": len(pair_both_ok),
        "log_odds_wins": lo_wins,
        "log_odds_accuracy": round(lo_wins / max(n, 1), 4),
        "clash_pen_wins": clash_wins,
        "clash_pen_accuracy": round(clash_wins / max(n, 1), 4),
        "combined_wins": combined_wins,
        "combined_accuracy": round(combined_wins / max(n, 1), 4),
        "pair_consistency": round(pairs_consistent / max(len(pair_both_ok), 1), 4),
        "pairs_consistent": pairs_consistent,
        "propose_top1_hits": prop_top1_hits,
        "propose_top1_accuracy": round(prop_top1_hits / max(n, 1), 4),
        "propose_top2_hits": prop_top2_hits,
        "propose_top2_accuracy": round(prop_top2_hits / max(n, 1), 4),
        "mean_log_odds_delta": round(
            sum(r["log_odds_delta"] for r in rows) / max(n, 1), 4
        ),
        "mean_clash_delta": round(sum(r["clash_delta"] for r in rows) / max(n, 1), 4),
        "probes": rows,
    }


# ----------------------------------------------------------------------
# Loading splits, candidate pools, and chunk morpheme slices
# ----------------------------------------------------------------------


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


def _load_chunk_traces_jsonl(path: Path) -> list[ChunkTrace]:
    if not path.is_file():
        return []
    out: list[ChunkTrace] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            out.append(ChunkTrace.model_validate_json(line))
    return out


def _slice_chunk_morphemes(
    unit: CopticUnit,
    coptic_seqs: Sequence[int],
) -> list[CopticMorpheme]:
    if not coptic_seqs:
        return list(unit.morphemes)
    seq_set = set(coptic_seqs)
    sliced = [m for m in unit.morphemes if m.seq in seq_set]
    return sliced if sliced else list(unit.morphemes)


def _score_pools_and_export(
    *,
    split_name: str,
    coptic_by_id: Mapping[str, CopticUnit],
    oracle_traces_path: Path,
    pbsmt_path: Path,
    knn_path: Path,
    scorer: RetrievalSenseScorer,
    out_jsonl_path: Path,
    dual_synoptic_mode: bool = False,
    poxy_unit_ids: set[str] | None = None,
) -> dict[str, dict[tuple[str, int], list[dict[str, Any]]]]:
    """Score every candidate across Wave 1A/1D/1E pools and write JSONL export.

    Returns ``by_pool[pool_name][(unit_id, chunk_idx)] = list[scored_row]``.
    """
    pools: list[tuple[str, list[ChunkTrace]]] = []
    if oracle_traces_path.is_file():
        u_traces = load_unit_traces_jsonl(oracle_traces_path)
        ch_list = [ch for ut in u_traces for ch in ut.chunks]
        pools.append(("v5_oracle", ch_list))
    if pbsmt_path.is_file():
        pools.append(("pbsmt", _load_chunk_traces_jsonl(pbsmt_path)))
    if knn_path.is_file():
        pools.append(("knn_mt", _load_chunk_traces_jsonl(knn_path)))

    # Cache (unit_id, chunk_idx, text, exclude_synoptic) -> RetrievalSenseScore
    score_cache: dict[tuple[str, int, str, bool], RetrievalSenseScore] = {}
    by_pool: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {
        name: {} for name, _ in pools
    }
    export_rows: list[dict[str, Any]] = []

    for pool_name, chunks in pools:
        for ch in chunks:
            unit = coptic_by_id.get(ch.unit_id)
            if unit is None:
                continue
            ch_ms = _slice_chunk_morphemes(unit, ch.coptic_seqs)
            ckey = (ch.unit_id, ch.chunk_idx)
            chunk_rows: list[dict[str, Any]] = []
            sel_norm = normalize_greek_target(ch.selected_text)

            for c_idx, cand in enumerate(ch.candidates):
                txt = cand.text
                k_def = (ch.unit_id, ch.chunk_idx, txt, False)
                res_def = score_cache.get(k_def)
                if res_def is None:
                    res_def = scorer.score_candidate(
                        ch_ms, txt, exclude_synoptic_thomas=False
                    )
                    score_cache[k_def] = res_def

                feats_def = res_def.to_feature_dict()
                row: dict[str, Any] = {
                    "split": split_name,
                    "unit_id": ch.unit_id,
                    "chunk_idx": ch.chunk_idx,
                    "coptic_seqs": list(ch.coptic_seqs),
                    "pool": pool_name,
                    "source_generator": cand.source_generator,
                    "stage": cand.stage,
                    "cand_idx": c_idx,
                    "is_selected": (
                        normalize_greek_target(txt) == sel_norm
                        and cand.stage == ch.selected_stage
                    ),
                    "selected_text": ch.selected_text,
                    "selected_stage": ch.selected_stage,
                    "base_total_score": cand.total_score,
                    "text": txt,
                    "features": feats_def,
                    "diagnostics": {
                        "phrases_retrieved": res_def.phrases_retrieved,
                        "phrases_matched": res_def.phrases_matched,
                        "deps_retrieved": res_def.deps_retrieved,
                        "deps_matched": res_def.deps_matched,
                        "polysemous_evaluated": res_def.polysemous_evaluated,
                    },
                }
                if dual_synoptic_mode:
                    k_nosyn = (ch.unit_id, ch.chunk_idx, txt, True)
                    res_nosyn = score_cache.get(k_nosyn)
                    if res_nosyn is None:
                        res_nosyn = scorer.score_candidate(
                            ch_ms, txt, exclude_synoptic_thomas=True
                        )
                        score_cache[k_nosyn] = res_nosyn
                    row["is_poxy_unit"] = bool(
                        poxy_unit_ids is not None and ch.unit_id in poxy_unit_ids
                    )
                    row["features_default"] = feats_def
                    row["features_no_synoptic"] = res_nosyn.to_feature_dict()
                    row["diagnostics_no_synoptic"] = {
                        "phrases_retrieved": res_nosyn.phrases_retrieved,
                        "phrases_matched": res_nosyn.phrases_matched,
                        "deps_retrieved": res_nosyn.deps_retrieved,
                        "deps_matched": res_nosyn.deps_matched,
                        "polysemous_evaluated": res_nosyn.polysemous_evaluated,
                    }
                chunk_rows.append(row)
                export_rows.append(row)
            by_pool[pool_name][ckey] = chunk_rows

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl_path.open("w", encoding="utf-8") as fh:
        for r in export_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    return by_pool


# ----------------------------------------------------------------------
# Correlation & Oracle-Selected Delta Analytics
# ----------------------------------------------------------------------


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def _rank_list(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return _pearson(_rank_list(xs), _rank_list(ys))


def _dedup_chunk_candidates(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate chunk candidate rows by normalized text (keeping highest base)."""
    best_by_txt: dict[str, dict[str, Any]] = {}
    for r in rows:
        tn = normalize_greek_target(str(r["text"]))
        if not tn:
            continue
        prev = best_by_txt.get(tn)
        if prev is None:
            best_by_txt[tn] = r
            continue
        if r.get("is_selected") and not prev.get("is_selected"):
            best_by_txt[tn] = r
            continue
        s_new = float(r.get("base_total_score") or -1e9)
        s_old = float(prev.get("base_total_score") or -1e9)
        if s_new > s_old:
            best_by_txt[tn] = r
    return list(best_by_txt.values())


def _nt_cand_quality(
    cand_text: str,
    gold_content_lems: Sequence[str],
    gold_surfs: Sequence[str],
    *,
    tag_fn: Callable[[str], Sequence[GreekRetrievalToken]],
) -> tuple[float, float, float]:
    """Return ``(ord_lemma_f1, ord_surf_f1, combined_obj)`` for one NT candidate."""
    toks: Sequence[GreekRetrievalToken] = tag_fn(cand_text)
    p_lems = [t.lemma_bare for t in toks if t.pos in CONTENT_POS]
    p_surfs = [
        normalize_polytonic_surface(t.surface)
        for t in toks
        if t.pos != "X-" and normalize_polytonic_surface(t.surface)
    ]
    lf1 = (
        2.0
        * _lcs_len(p_lems, gold_content_lems)
        / max(len(p_lems) + len(gold_content_lems), 1)
    )
    sf1 = 2.0 * _lcs_len(p_surfs, gold_surfs) / max(len(p_surfs) + len(gold_surfs), 1)
    return (lf1, sf1, 0.60 * lf1 + 0.40 * sf1)


def _compute_oracle_delta_and_corr(
    *,
    chunk_items: Sequence[
        tuple[str, dict[str, Any], list[tuple[dict[str, Any], float]]]
    ],
    feature_field: str = "features",
    f1_gap_threshold: float = 0.02,
) -> dict[str, Any]:
    """Compute exact (oracle - selected) deltas & correlations across chunks.

    Each item is ``(label, selected_row, [(cand_row, cand_f1), ...])``.
    """
    gap_pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    # Pairwise deltas vs selected across ALL non-selected candidates
    pw_f_deltas: dict[str, list[float]] = {k: [] for k in FEATURE_KEYS}
    pw_q_deltas: list[float] = []
    # All-candidate raw correlation (centered within chunk)
    wc_f_vals: dict[str, list[float]] = {k: [] for k in FEATURE_KEYS}
    wc_q_vals: list[float] = []

    for _lbl, sel_row, scored_cands in chunk_items:
        if not scored_cands:
            continue
        sel_txt_n = normalize_greek_target(str(sel_row["text"]))
        sel_f1 = next(
            (
                q
                for r, q in scored_cands
                if normalize_greek_target(str(r["text"])) == sel_txt_n
            ),
            scored_cands[0][1],
        )
        orc_row, orc_f1 = max(scored_cands, key=lambda x: x[1])
        if orc_f1 > sel_f1 + f1_gap_threshold:
            gap_pairs.append((orc_row, sel_row, orc_f1 - sel_f1))

        sel_feats = sel_row[feature_field]
        mean_q = sum(q for _, q in scored_cands) / len(scored_cands)
        mean_fs = {
            k: sum(float(r[feature_field].get(k, 0.0)) for r, _ in scored_cands)
            / len(scored_cands)
            for k in FEATURE_KEYS
        }
        for r, q in scored_cands:
            feats = r[feature_field]
            wc_q_vals.append(q - mean_q)
            for k in FEATURE_KEYS:
                wc_f_vals[k].append(float(feats.get(k, 0.0)) - mean_fs[k])
            if normalize_greek_target(str(r["text"])) != sel_txt_n:
                pw_q_deltas.append(q - sel_f1)
                for k in FEATURE_KEYS:
                    pw_f_deltas[k].append(
                        float(feats.get(k, 0.0)) - float(sel_feats.get(k, 0.0))
                    )

    n_gap = len(gap_pairs)
    feat_rows: list[dict[str, Any]] = []
    for k in FEATURE_KEYS:
        if n_gap > 0:
            o_vals = [float(o[feature_field].get(k, 0.0)) for o, _, _ in gap_pairs]
            s_vals = [float(s[feature_field].get(k, 0.0)) for _, s, _ in gap_pairs]
            ds = [o - s for o, s in zip(o_vals, s_vals, strict=True)]
            q_gains = [g for _, _, g in gap_pairs]
            mean_o = sum(o_vals) / n_gap
            mean_s = sum(s_vals) / n_gap
            mean_d = sum(ds) / n_gap
            n_hi = sum(1 for d in ds if d > 1e-6)
            n_lo = sum(1 for d in ds if d < -1e-6)
            n_nz = n_hi + n_lo
            gap_pearson = _pearson(ds, q_gains)
            gap_spearman = _spearman(ds, q_gains)
        else:
            mean_o = mean_s = mean_d = gap_pearson = gap_spearman = 0.0
            n_hi = n_lo = n_nz = 0

        feat_rows.append(
            {
                "feature": k,
                "n_gap_pairs": n_gap,
                "mean_oracle": round(mean_o, 4),
                "mean_selected": round(mean_s, 4),
                "mean_delta_o_minus_s": round(mean_d, 4),
                "pct_oracle_higher": round(100.0 * n_hi / max(n_gap, 1), 1),
                "pct_oracle_lower": round(100.0 * n_lo / max(n_gap, 1), 1),
                "pct_nonzero": round(100.0 * n_nz / max(n_gap, 1), 1),
                "gap_pair_pearson_r": round(gap_pearson, 4),
                "gap_pair_spearman_rho": round(gap_spearman, 4),
                "pairwise_delta_pearson_r": round(
                    _pearson(pw_f_deltas[k], pw_q_deltas), 4
                ),
                "pairwise_delta_spearman_rho": round(
                    _spearman(pw_f_deltas[k], pw_q_deltas), 4
                ),
                "within_chunk_pearson_r": round(_pearson(wc_f_vals[k], wc_q_vals), 4),
                "within_chunk_spearman_rho": round(
                    _spearman(wc_f_vals[k], wc_q_vals), 4
                ),
            }
        )

    return {
        "total_evaluated": len(chunk_items),
        "gap_pair_count": n_gap,
        "mean_f1_gain_on_gap_pairs": round(
            sum(g for _, _, g in gap_pairs) / max(n_gap, 1), 4
        ),
        "pairwise_candidate_count": len(pw_q_deltas),
        "features": feat_rows,
    }


# ----------------------------------------------------------------------
# Standalone Reranking (tuned strictly on NT Dev 51) & Benchmark Eval
# ----------------------------------------------------------------------


def _text_to_generated_unit(
    c_unit: CopticUnit,
    chunk_texts: Sequence[tuple[Sequence[int], str]],
    *,
    morph_tagger: KoineMorphTagger,
) -> GeneratedUnit:
    tokens: list[GeneratedToken] = []
    for coptic_seqs, txt in chunk_texts:
        g_toks = tag_greek_text_tokens(txt, morph_tagger=morph_tagger)
        seq_list = list(coptic_seqs)
        n_g = max(len(g_toks), 1)
        n_c = len(seq_list)
        for gi, gt in enumerate(g_toks):
            if n_c > 0:
                c_lo = int(gi * n_c / n_g)
                c_hi = max(c_lo + 1, int((gi + 1) * n_c / n_g))
                mapped_seqs = seq_list[c_lo : min(c_hi, n_c)]
            else:
                mapped_seqs = []
            tokens.append(
                GeneratedToken(
                    seq=len(tokens),
                    surface=gt.surface,
                    lemma=gt.lemma_canon,
                    morph=gt.morph,
                    coptic_seqs=mapped_seqs,
                    provenance="N",
                    confidence=0.5,
                )
            )
    g_txt = normalize_greek_target(" ".join(t.surface for t in tokens))
    return GeneratedUnit(
        unit_id=c_unit.unit_id,
        coptic_source_id=c_unit.source_id,
        coptic_text=c_unit.normalized_text,
        greek_text=g_txt,
        tokens=tokens,
    )


def _evaluate_nt_pairs(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    generated_by_id: Mapping[str, GeneratedUnit],
) -> NtHoldoutMetrics:
    non_empty = under_translated = 0
    cl_m = cl_p = cl_g = cl_ord_m = 0
    all_m = all_p = all_g = 0
    sf_m = sf_p = sf_g = sf_ord_m = 0
    morph_checked = morph_ok = 0
    refs: list[str] = []
    hyps: list[str] = []

    for _c_u, g_unit in pairs:
        gen = generated_by_id[g_unit.unit_id]
        if gen.greek_text.strip() and gen.tokens:
            non_empty += 1
        refs.append(
            g_unit.normalized_text or " ".join(t.surface for t in g_unit.tokens)
        )
        hyps.append(gen.greek_text)

        p_content = [
            _norm_lemma(t.lemma) for t in gen.tokens if t.morph.pos in CONTENT_POS
        ]
        g_content = [
            _norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos in CONTENT_POS
        ]
        m_c, p_c, g_c = _multiset_overlap(p_content, g_content)
        cl_m += m_c
        cl_p += p_c
        cl_g += g_c
        cl_ord_m += _lcs_len(p_content, g_content)
        if g_c >= 4 and p_c < int(0.75 * g_c):
            under_translated += 1

        p_all = [_norm_lemma(t.lemma) for t in gen.tokens if t.morph.pos != "X-"]
        g_all = [_norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos != "X-"]
        m_a, p_a, g_a = _multiset_overlap(p_all, g_all)
        all_m += m_a
        all_p += p_a
        all_g += g_a

        p_surf = [
            normalize_polytonic_surface(t.surface)
            for t in gen.tokens
            if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
        ]
        g_surf = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_unit.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        m_s, p_s, g_s = _multiset_overlap(p_surf, g_surf)
        sf_m += m_s
        sf_p += p_s
        sf_g += g_s
        sf_ord_m += _lcs_len(p_surf, g_surf)

        used_gold: set[int] = set()
        for pt in gen.tokens:
            if pt.morph.pos == "X-":
                continue
            plem = _norm_lemma(pt.lemma)
            for idx, gt in enumerate(g_unit.tokens):
                if idx in used_gold or gt.morph.pos == "X-":
                    continue
                if _norm_lemma(gt.lemma) == plem:
                    used_gold.add(idx)
                    morph_checked += 1
                    if _morph_matches(pt, gt.morph):
                        morph_ok += 1
                    break

    cp, cr, cf1 = _prf(cl_m, cl_p, cl_g)
    cl_ord_p, cl_ord_r, cl_ord_f1 = _prf(cl_ord_m, cl_p, cl_g)
    _, _, af1 = _prf(all_m, all_p, all_g)
    _, _, sf1 = _prf(sf_m, sf_p, sf_g)
    _, _, s_ord_f1 = _prf(sf_ord_m, sf_p, sf_g)
    return NtHoldoutMetrics(
        unit_count=len(pairs),
        coverage=round(non_empty / max(len(pairs), 1), 4),
        ordered_content_lemma_precision=cl_ord_p,
        ordered_content_lemma_recall=cl_ord_r,
        ordered_content_lemma_f1=cl_ord_f1,
        ordered_inflected_surface_f1=s_ord_f1,
        morph_accuracy_on_matched_lemmas=round(morph_ok / max(morph_checked, 1), 4),
        chrf_pp=compute_chrf_pp(refs, hyps),
        bleu_4=compute_bleu_4(refs, hyps),
        content_lemma_precision=cp,
        content_lemma_recall=cr,
        content_lemma_f1=cf1,
        all_token_lemma_f1=af1,
        inflected_surface_f1=sf1,
        content_length_ratio=round(cl_p / max(cl_g, 1), 4),
        under_translated_count=under_translated,
    )


class _StaticUnitDecoder:
    """Thin DecoderProtocol wrapper over precomputed ``GeneratedUnit`` dict."""

    def __init__(self, by_id: Mapping[str, GeneratedUnit]) -> None:
        self._by_id = by_id

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        return self._by_id[unit.unit_id]


def _tune_rerank_weights_on_dev(
    dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    dev_pool_by_chunk: Mapping[tuple[str, int], list[dict[str, Any]]],
    *,
    tag_fn: Callable[[str], Sequence[GreekRetrievalToken]],
    use_base_score: bool = True,
) -> dict[str, float]:
    """Grid-search linear Wave 2E rerank weights strictly on NT Dev (51)."""
    # Precompute per-candidate exact LCS counts on NT Dev
    precomp: list[
        tuple[list[tuple[float, dict[str, float], int, int, int, int]], int, int]
    ] = []
    for c_u, g_u in dev_pairs:
        rows = dev_pool_by_chunk.get((c_u.unit_id, 0), [])
        if not rows:
            continue
        dedup = _dedup_chunk_candidates(rows)
        g_lems = [
            _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
        ]
        g_surfs = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_u.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        c_entries: list[tuple[float, dict[str, float], int, int, int, int]] = []
        for r in dedup:
            base = float(r.get("base_total_score") or 0.0) if use_base_score else 0.0
            toks: Sequence[GreekRetrievalToken] = tag_fn(str(r["text"]))
            p_l = [t.lemma_bare for t in toks if t.pos in CONTENT_POS]
            p_s = [
                normalize_polytonic_surface(t.surface)
                for t in toks
                if t.pos != "X-" and normalize_polytonic_surface(t.surface)
            ]
            c_entries.append(
                (
                    base,
                    dict(r["features"]),
                    _lcs_len(p_l, g_lems),
                    len(p_l),
                    _lcs_len(p_s, g_surfs),
                    len(p_s),
                )
            )
        precomp.append((c_entries, len(g_lems), len(g_surfs)))

    best_w = {
        "w_base": 1.0 if use_base_score else 0.0,
        "w_phrase": 0.0,
        "w_dep": 0.0,
        "w_sense": 0.0,
        "w_clash": 0.0,
    }
    best_obj = -1.0

    phrase_grid = (0.0, 0.10, 0.25, 0.45, 0.70) if use_base_score else (0.5, 1.0, 2.0)
    dep_grid = (0.0, 0.10, 0.25, 0.45) if use_base_score else (0.0, 0.5, 1.0)
    sense_grid = (0.0, 0.05, 0.15, 0.30) if use_base_score else (0.2, 0.5, 1.0)
    clash_grid = (0.0, 0.10, 0.25, 0.50) if use_base_score else (0.2, 0.5, 1.0)

    for wp in phrase_grid:
        for wd in dep_grid:
            for ws in sense_grid:
                for wc in clash_grid:
                    lm_m = lm_p = lm_g = 0
                    sf_m = sf_p = sf_g = 0
                    for c_entries, n_gl, n_gs in precomp:
                        best_c = max(
                            c_entries,
                            key=lambda e: (
                                e[0]
                                + wp * e[1].get("tm_phrase_hit_rate", 0.0)
                                + wd * e[1].get("tm_dep_hit_rate", 0.0)
                                + ws * e[1].get("ctx_sense_log_odds", 0.0)
                                - wc * e[1].get("ctx_sense_clash_pen", 0.0)
                            ),
                        )
                        lm_m += best_c[2]
                        lm_p += best_c[3]
                        lm_g += n_gl
                        sf_m += best_c[4]
                        sf_p += best_c[5]
                        sf_g += n_gs
                    lf1 = 2.0 * lm_m / max(lm_p + lm_g, 1)
                    sf1 = 2.0 * sf_m / max(sf_p + sf_g, 1)
                    obj = 0.60 * lf1 + 0.40 * sf1
                    if obj > best_obj + 1e-9:
                        best_obj = obj
                        best_w = {
                            "w_base": 1.0 if use_base_score else 0.0,
                            "w_phrase": wp,
                            "w_dep": wd,
                            "w_sense": ws,
                            "w_clash": wc,
                        }
    return best_w


def _select_reranked_units(
    units: Sequence[CopticUnit],
    pool_by_chunk: Mapping[tuple[str, int], list[dict[str, Any]]],
    *,
    weights: Mapping[str, float],
    feature_field: str,
    morph_tagger: KoineMorphTagger,
) -> dict[str, GeneratedUnit]:
    """Select top-1 reranked candidate per chunk and assemble ``GeneratedUnit``s."""
    chunks_by_uid: dict[str, list[tuple[int, list[dict[str, Any]]]]] = {}
    for (uid, ch_idx), rows in pool_by_chunk.items():
        chunks_by_uid.setdefault(uid, []).append((ch_idx, rows))

    w_base = float(weights.get("w_base", 1.0))
    wp = float(weights.get("w_phrase", 0.0))
    wd = float(weights.get("w_dep", 0.0))
    ws = float(weights.get("w_sense", 0.0))
    wc = float(weights.get("w_clash", 0.0))

    out: dict[str, GeneratedUnit] = {}
    for u in units:
        u_chunks = sorted(chunks_by_uid.get(u.unit_id, []), key=lambda x: x[0])
        chosen: list[tuple[Sequence[int], str]] = []
        for _ch_idx, rows in u_chunks:
            if not rows:
                continue
            dedup = _dedup_chunk_candidates(rows)
            best_r = max(
                dedup,
                key=lambda r: (
                    w_base * float(r.get("base_total_score") or 0.0)
                    + wp * float(r[feature_field].get("tm_phrase_hit_rate", 0.0))
                    + wd * float(r[feature_field].get("tm_dep_hit_rate", 0.0))
                    + ws * float(r[feature_field].get("ctx_sense_log_odds", 0.0))
                    - wc * float(r[feature_field].get("ctx_sense_clash_pen", 0.0)),
                    1 if r.get("is_selected") else 0,
                ),
            )
            chosen.append((best_r.get("coptic_seqs", []), str(best_r["text"])))
        out[u.unit_id] = _text_to_generated_unit(u, chosen, morph_tagger=morph_tagger)
    return out


def _select_baseline_units(
    units: Sequence[CopticUnit],
    pool_by_chunk: Mapping[tuple[str, int], list[dict[str, Any]]],
    *,
    morph_tagger: KoineMorphTagger,
) -> dict[str, GeneratedUnit]:
    """Assemble baseline ``selected_text`` per chunk as ``GeneratedUnit``s."""
    chunks_by_uid: dict[str, list[tuple[int, list[dict[str, Any]]]]] = {}
    for (uid, ch_idx), rows in pool_by_chunk.items():
        chunks_by_uid.setdefault(uid, []).append((ch_idx, rows))
    out: dict[str, GeneratedUnit] = {}
    for u in units:
        u_chunks = sorted(chunks_by_uid.get(u.unit_id, []), key=lambda x: x[0])
        chosen: list[tuple[Sequence[int], str]] = []
        for _ch_idx, rows in u_chunks:
            if not rows:
                continue
            chosen.append(
                (rows[0].get("coptic_seqs", []), str(rows[0]["selected_text"]))
            )
        out[u.unit_id] = _text_to_generated_unit(u, chosen, morph_tagger=morph_tagger)
    return out


def _merge_pools_by_chunk(
    by_pool: Mapping[str, Mapping[tuple[str, int], list[dict[str, Any]]]],
    pool_names: Sequence[str],
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Merge candidate lists across pools per ``(unit_id, chunk_idx)``."""
    merged: dict[tuple[str, int], list[dict[str, Any]]] = {}
    all_keys: set[tuple[str, int]] = set()
    for p in pool_names:
        all_keys.update(by_pool.get(p, {}).keys())
    for k in sorted(all_keys):
        rows: list[dict[str, Any]] = []
        for p in pool_names:
            rows.extend(by_pool.get(p, {}).get(k, []))
        if rows:
            merged[k] = rows
    return merged


def _evaluate_poxy_strata(
    repo_root: Path,
    gen_by_id: Mapping[str, GeneratedUnit],
) -> dict[str, dict[str, Any]]:
    """Run exact ``evaluate_poxy_fragments_detailed`` and extract strata."""
    conv, conv_nonsyn, conv_syn, div, overall, _summaries = (
        evaluate_poxy_fragments_detailed(
            repo_root=repo_root,
            decoder=_StaticUnitDecoder(gen_by_id),
        )
    )

    def _pack(s: FragStratumMetrics) -> dict[str, Any]:
        ord_f1 = s.surviving_only_ordered_content_lemma_f1
        return {
            "span_count": s.span_count,
            "unit_count": s.unit_count,
            "surviving_only_ordered_lemma_f1": ord_f1,
            "surviving_only_content_lemma_f1": s.surviving_only_content_lemma_f1,
            "clear_ink_char_f1": s.clear_surviving_char_f1_itacism,
            "surviving_char_f1_itacism": s.surviving_char_f1_itacism,
        }

    return {
        "convergent": _pack(conv),
        "convergent_non_synoptic": _pack(conv_nonsyn),
        "convergent_synoptic": _pack(conv_syn),
        "divergent": _pack(div),
        "overall": _pack(overall),
    }


def _build_poxy_chunk_eval_items(
    repo_root: Path,
    thomas_units: Sequence[CopticUnit],
    pool_by_chunk: Mapping[tuple[str, int], list[dict[str, Any]]],
    *,
    tag_fn: Callable[[str], Sequence[GreekRetrievalToken]],
) -> list[tuple[str, dict[str, Any], list[tuple[dict[str, Any], float]]]]:
    """Build per-chunk ``(label, selected, [(cand, poxy_f1)])`` on P.Oxy."""
    downloads = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    frags = load_fragment_corpus(resolve_fragments_corpus_path(repo_root))
    frag_by_id = {t.id: t for t in frags.transcriptions}
    cmap = FragmentClauseMap.model_validate(
        json.loads(
            (repo_root / "data/evidence/fragment-clause-map.json").read_text(
                encoding="utf-8"
            )
        )
    )
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads / "lxx-swete",
    )

    # Collect convergent span surviving-only gold content lemmas per unit
    spans_by_uid: dict[str, list[tuple[set[int], list[str]]]] = {}
    for sp in cmap.spans:
        if sp.divergent_witness:
            continue
        tx = frag_by_id[sp.transcription_id]
        surv_words = tx.words[sp.frag_word_start : sp.frag_word_end]
        g_so: list[str] = []
        for w in surv_words:
            r = lemmatiser.resolve_word(w, surviving_only=True)
            if r is not None and r[1] in CONTENT_POS:
                g_so.append(_norm_lemma(r[0]))
        if g_so:
            spans_by_uid.setdefault(sp.unit_id, []).append(
                (set(range(sp.coptic_start, sp.coptic_end)), g_so)
            )

    items: list[tuple[str, dict[str, Any], list[tuple[dict[str, Any], float]]]] = []
    for u in thomas_units:
        u_spans = spans_by_uid.get(u.unit_id)
        if not u_spans:
            continue
        for ch_idx in range(10):
            rows = pool_by_chunk.get((u.unit_id, ch_idx))
            if not rows:
                continue
            ch_seqs = set(rows[0].get("coptic_seqs", []))
            rel_spans = [(ss, gl) for ss, gl in u_spans if ss & ch_seqs]
            if not rel_spans:
                continue
            dedup = _dedup_chunk_candidates(rows)
            sel_row = next(
                (r for r in dedup if r.get("is_selected")),
                dedup[0],
            )
            scored_cands: list[tuple[dict[str, Any], float]] = []
            for r in dedup:
                toks: Sequence[GreekRetrievalToken] = tag_fn(str(r["text"]))
                p_lems = [t.lemma_bare for t in toks if t.pos in CONTENT_POS]
                matched = pred_n = gold_n = 0
                for _ss, g_so in rel_spans:
                    matched += _lcs_len(p_lems, g_so)
                    pred_n += len(p_lems)
                    gold_n += len(g_so)
                f1 = 2.0 * matched / max(pred_n + gold_n, 1)
                scored_cands.append((r, f1))
            items.append((f"{u.unit_id}#c{ch_idx}", sel_row, scored_cands))
    return items


# ----------------------------------------------------------------------
# Report Formatting & Main CLI
# ----------------------------------------------------------------------


def format_report_markdown(summary: Mapping[str, Any]) -> str:
    """Format concise, data-rich Wave 2E markdown report."""
    meta = summary["index_metadata"]
    poly_def = summary["polysemy_suite_default"]
    poly_nosyn = summary["polysemy_suite_no_synoptic"]
    lines: list[str] = [
        "# Wave 2E: Offline Retrieval TM & Contextual Word-Sense Report",
        "",
        "## 1. Zero-Leakage Offline Retrieval Index Stats",
        "",
        (
            f"- **Index file:** `{summary['index_path']}` "
            f"(**{summary['index_disk_mib']:.2f} MiB**, "
            f"build time **{meta['build_seconds']:.1f}s**, "
            f"reload **{summary['index_reload_ms']:.0f} ms**)"
        ),
        (
            f"- **Training corpora (100% clean):** "
            f"NT train = **{meta['nt_unit_count']}** "
            f"(`{meta['nt_clean_unit_count']}` clean + "
            f"`{meta['nt_synoptic_unit_count']}` Synoptic-tagged, "
            f"v5 provenance match=`{meta['v5_nt_provenance_match']}`), "
            f"OT train = **{meta['ot_unit_count']}** "
            f"(v5 provenance match=`{meta['v5_ot_provenance_match']}`, "
            f"blind excluded=`{meta['blind_excluded_count']}`, "
            f"zero blind overlap=`{meta['verified_zero_overlap_blind']}`), "
            f"Patristic/Koine Greek prose = **{meta['patristic_greek_sentences']}** "
            f"sentences (total Greek co-occ = "
            f"`{meta['greek_cooc_total_sents_clean']}` clean + "
            f"`{meta['greek_cooc_total_sents_syn']}` Synoptic)."
        ),
        (
            f"- **Layer 1 (Exact/Lemmatized Phrases, 2–6 morphemes):** "
            f"`{meta['phrase_source_count']:,}` source spans / "
            f"`{meta['phrase_pair_count']:,}` attested pairs"
        ),
        (
            f"- **Layer 2 (Morphological Construction Patterns):** "
            f"`{meta['morph_pattern_source_count']:,}` Coptic POS skeletons / "
            f"`{meta['morph_pattern_pair_count']:,}` Greek morph templates"
        ),
        (
            f"- **Layer 3 (UD Dependency Triples):** "
            f"`{meta['dep_triple_source_count']:,}` lexicalized triples "
            f"(`{meta['dep_triple_pair_count']:,}` pairs) + "
            f"`{meta['dep_pos_source_count']:,}` valency triples "
            f"(`{meta['dep_pos_pair_count']:,}` pairs)"
        ),
        (
            f"- **Layer 4 (Contextual Word-Sense Model):** "
            f"`{meta['polysemous_lemma_count']:,}` polysemous Coptic lemmas "
            f"(`{meta['total_sense_entries']:,}` competing senses), "
            f"`{meta['coptic_ctx_feature_count']:,}` Coptic NB features, "
            f"`{meta['greek_cooc_lemma_count']:,}` Greek lemmas / "
            f"`{meta['greek_cooc_pair_count']:,}` Greek co-occ PMI pairs"
        ),
        "",
        "## 2. Polysemy Minimal-Pair Suite Discrimination (10 Probes / 5 Pairs)",
        "",
        (
            f"- **Default (`exclude_synoptic=False`):** "
            f"`ctx_sense_log_odds` = **{poly_def['log_odds_wins']}/"
            f"{poly_def['total_probes']}** "
            f"({100 * poly_def['log_odds_accuracy']:.1f}%), "
            f"`ctx_sense_clash_pen` = **{poly_def['clash_pen_wins']}/"
            f"{poly_def['total_probes']}** "
            f"({100 * poly_def['clash_pen_accuracy']:.1f}%), "
            f"Combined = **{poly_def['combined_wins']}/{poly_def['total_probes']}** "
            f"({100 * poly_def['combined_accuracy']:.1f}%, pair consistency = "
            f"**{poly_def['pairs_consistent']}/{poly_def['total_pairs']}**), "
            f"Decode-time top-1 = **{poly_def['propose_top1_hits']}/"
            f"{poly_def['total_probes']}**, "
            f"top-2 = **{poly_def['propose_top2_hits']}/{poly_def['total_probes']}**."
        ),
        (
            f"- **Strict (`exclude_synoptic=True`):** "
            f"`ctx_sense_log_odds` = **{poly_nosyn['log_odds_wins']}/"
            f"{poly_nosyn['total_probes']}** "
            f"({100 * poly_nosyn['log_odds_accuracy']:.1f}%), "
            f"`ctx_sense_clash_pen` = **{poly_nosyn['clash_pen_wins']}/"
            f"{poly_nosyn['total_probes']}** "
            f"({100 * poly_nosyn['clash_pen_accuracy']:.1f}%), "
            f"Combined = **{poly_nosyn['combined_wins']}/"
            f"{poly_nosyn['total_probes']}** "
            f"({100 * poly_nosyn['combined_accuracy']:.1f}%), "
            f"Decode-time top-1 = **{poly_nosyn['propose_top1_hits']}/"
            f"{poly_nosyn['total_probes']}**, "
            f"top-2 = **{poly_nosyn['propose_top2_hits']}/"
            f"{poly_nosyn['total_probes']}**."
        ),
        "",
        (
            "| Probe | Lemma | Faithful `log_odds` | Wrong `log_odds` | "
            "Δ `log_odds` | Faithful `clash` | Wrong `clash` | Δ `clash` | "
            "Top-1 Proposed | Pass |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |",
    ]
    for pr in poly_def["probes"]:
        top1 = pr["proposed_senses"][0]["lemma"] if pr["proposed_senses"] else "—"
        lines.append(
            f"| `{pr['probe_id']}` | `{pr['target_coptic_lemma']}` | "
            f"{pr['faithful_log_odds']:+.3f} | {pr['wrong_log_odds']:+.3f} | "
            f"**{pr['log_odds_delta']:+.3f}** | {pr['faithful_clash_pen']:.3f} | "
            f"{pr['wrong_clash_pen']:.3f} | **{pr['clash_delta']:+.3f}** | "
            f"`{top1}` | {'PASS' if pr['combined_win'] else 'FAIL'} |"
        )

    lines.extend(["", "## 3. `(Oracle − Selected)` Feature Deltas & Correlations", ""])
    for key, label in (
        ("nt_dev_v5", "NT Dev (51) — Wave 1A (`v5_oracle` pool)"),
        ("nt_holdout_v5", "NT Holdout (41) — Wave 1A (`v5_oracle` pool)"),
        (
            "poxy_conv_v5_default",
            "P.Oxy. Convergent — Wave 1A (`exclude_synoptic=False`)",
        ),
        (
            "poxy_conv_v5_no_synoptic",
            "P.Oxy. Convergent — Wave 1A (`exclude_synoptic=True`)",
        ),
        ("nt_dev_union", "NT Dev (51) — Union Pool (`v5 + pbsmt + knn_mt`)"),
        ("nt_holdout_union", "NT Holdout (41) — Union Pool (`v5 + pbsmt + knn_mt`)"),
        (
            "poxy_conv_union_default",
            "P.Oxy. Convergent — Union Pool (`exclude_synoptic=False`)",
        ),
        (
            "poxy_conv_union_no_synoptic",
            "P.Oxy. Convergent — Union Pool (`exclude_synoptic=True`)",
        ),
    ):
        block = summary["oracle_correlations"].get(key)
        if not block:
            continue
        lines.append(
            f"### {label} (`{block['gap_pair_count']}` gap pairs / "
            f"`{block['total_evaluated']}` chunks, "
            f"mean F1 gain `+{block['mean_f1_gain_on_gap_pairs']:.4f}`)"
        )
        lines.append("")
        lines.append(
            "| Feature | Mean Oracle | Mean Selected | Δ (O−S) | "
            "% O>S | % O<S | Pairwise Δ Pearson `r` | "
            "Pairwise Δ Spearman `ρ` | Within-Chunk `r` |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fr in block["features"]:
            lines.append(
                f"| `{fr['feature']}` | {fr['mean_oracle']:+.4f} | "
                f"{fr['mean_selected']:+.4f} | "
                f"**{fr['mean_delta_o_minus_s']:+.4f}** | "
                f"{fr['pct_oracle_higher']:.1f}% | "
                f"{fr['pct_oracle_lower']:.1f}% | "
                f"**{fr['pairwise_delta_pearson_r']:+.4f}** | "
                f"{fr['pairwise_delta_spearman_rho']:+.4f} | "
                f"{fr['within_chunk_pearson_r']:+.4f} |"
            )
        lines.append("")

    rr = summary["reranking"]
    lines.extend(
        [
            "## 4. Standalone Reranking Delta (Weights Tuned Strictly on NT Dev 51)",
            "",
            (
                f"- **Tuned `v5 + Wave2E` weights (NT Dev 51):** "
                f"`{rr['weights_v5_plus_2e']}`"
            ),
            (
                f"- **Tuned `Wave2E-only` weights (no base score, NT Dev 51):** "
                f"`{rr['weights_2e_only']}`"
            ),
            "",
            (
                "| Split / Mode | System | Ord Lemma F1 | Δ vs v5 | "
                "Ord Surf F1 / Clear Ink | chrF++ |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_k, title in (
        ("nt_dev", "NT Dev (51)"),
        ("nt_holdout", "NT Holdout (41)"),
    ):
        base = rr[split_k]["v5_selected"]
        for sys_k, sys_lbl in (
            ("v5_selected", "v5 baseline"),
            ("v5_plus_2e", "v5 + Wave2E"),
            ("v5_2e_only", "Wave2E only (v5 pool)"),
            ("union_plus_2e", "Union (v5+PBSMT+kNN) + Wave2E"),
        ):
            m = rr[split_k][sys_k]
            d_f1 = m["ordered_content_lemma_f1"] - base["ordered_content_lemma_f1"]
            lines.append(
                f"| {title} | {sys_lbl} | **{m['ordered_content_lemma_f1']:.4f}** | "
                f"{d_f1:+.4f} | {m['ordered_inflected_surface_f1']:.4f} | "
                f"{m['chrf_pp']:.4f} |"
            )

    for mode_k, mode_lbl in (
        ("poxy_default", "P.Oxy. Conv (default)"),
        ("poxy_no_synoptic", "P.Oxy. Conv (no-synoptic)"),
    ):
        base_p = rr[mode_k]["v5_selected"]["convergent"]
        for sys_k, sys_lbl in (
            ("v5_selected", "v5 baseline"),
            ("v5_plus_2e", "v5 + Wave2E"),
            ("v5_2e_only", "Wave2E only (v5 pool)"),
            ("union_plus_2e", "Union (v5+PBSMT+kNN) + Wave2E"),
        ):
            m = rr[mode_k][sys_k]["convergent"]
            d_f1 = (
                m["surviving_only_ordered_lemma_f1"]
                - base_p["surviving_only_ordered_lemma_f1"]
            )
            lines.append(
                f"| {mode_lbl} | {sys_lbl} | "
                f"**{m['surviving_only_ordered_lemma_f1']:.4f}** | "
                f"{d_f1:+.4f} | {m['clear_ink_char_f1']:.4f} | — |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_wave2e_eval(
    *,
    repo_root: Path,
    out_dir: Path,
    rebuild_index: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete Wave 2E index build, polysemy eval, pool scoring, and report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    v5_dir = repo_root / MODEL_V5_REL
    index_path = out_dir / "tm_index.json.gz"

    coptic_an = CopticAnalyzer.load_shards(v5_dir)
    tagger = KoineMorphTagger.load_json(repo_root / TAGGER_REL)
    analyzer_inf = load_analyzer_inflector(v5_dir)
    ccl = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")

    if rebuild_index or not index_path.is_file():
        index = BilingualRetrievalIndex.build_full(
            repo_root=repo_root,
            coptic_analyzer=coptic_an,
            morph_tagger=tagger,
            analyzer_inflector=analyzer_inf,
            ccl_lexicon=ccl,
            model_v5_dir=v5_dir,
            include_patristics=True,
            exclude_synoptic_thomas=False,
            nt_weight=3.0,
            seed=seed,
        )
        index.save(index_path)

    t_load = time.perf_counter()
    index = BilingualRetrievalIndex.load(index_path)
    reload_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
    disk_bytes = index_path.stat().st_size

    scorer = RetrievalSenseScorer(
        index,
        morph_tagger=tagger,
        analyzer_inflector=analyzer_inf,
        ud_parser=coptic_an._ud_parser,
    )

    # 1. Polysemy Minimal-Pair Suite (default & strict exclude_synoptic=True)
    poly_def = evaluate_polysemy_suite(scorer, exclude_synoptic_thomas=False)
    poly_nosyn = evaluate_polysemy_suite(scorer, exclude_synoptic_thomas=True)

    # 2. Load NT Dev (51), NT Holdout (41), and Dilley Thomas (115)
    dev_pairs = _load_nt_split_pairs(repo_root, coptic_an, PassageRole.DEV)
    holdout_pairs = _load_nt_split_pairs(repo_root, coptic_an, PassageRole.HOLDOUT)
    thomas = load_thomas_corpus(resolve_thomas_path(repo_root))

    cmap = FragmentClauseMap.model_validate(
        json.loads(
            (repo_root / "data/evidence/fragment-clause-map.json").read_text(
                encoding="utf-8"
            )
        )
    )
    poxy_unit_ids = {sp.unit_id for sp in cmap.spans}

    # 3. Score ALL Wave 1A + Wave 1D (PBSMT) + Wave 1E (kNN-MT) candidate pools
    dev_by_pool = _score_pools_and_export(
        split_name="nt_dev",
        coptic_by_id={c.unit_id: c for c, _ in dev_pairs},
        oracle_traces_path=repo_root / ORACLE_DIR_REL / "traces_nt_dev.jsonl",
        pbsmt_path=repo_root / PBSMT_DIR_REL / "candidates_nt_dev.jsonl",
        knn_path=repo_root / KNN_DIR_REL / "candidates_nt_dev.jsonl",
        scorer=scorer,
        out_jsonl_path=out_dir / "sense_features_nt_dev.jsonl",
        dual_synoptic_mode=False,
    )
    holdout_by_pool = _score_pools_and_export(
        split_name="nt_holdout",
        coptic_by_id={c.unit_id: c for c, _ in holdout_pairs},
        oracle_traces_path=repo_root / ORACLE_DIR_REL / "traces_nt_holdout.jsonl",
        pbsmt_path=repo_root / PBSMT_DIR_REL / "candidates_nt_holdout.jsonl",
        knn_path=repo_root / KNN_DIR_REL / "candidates_nt_holdout.jsonl",
        scorer=scorer,
        out_jsonl_path=out_dir / "sense_features_nt_holdout.jsonl",
        dual_synoptic_mode=False,
    )
    thomas_by_pool = _score_pools_and_export(
        split_name="thomas_poxy",
        coptic_by_id={u.unit_id: u for u in thomas.units},
        oracle_traces_path=repo_root / ORACLE_DIR_REL / "traces_thomas.jsonl",
        pbsmt_path=repo_root / PBSMT_DIR_REL / "candidates_thomas.jsonl",
        knn_path=repo_root / KNN_DIR_REL / "candidates_thomas.jsonl",
        scorer=scorer,
        out_jsonl_path=out_dir / "sense_features_thomas_poxy.jsonl",
        dual_synoptic_mode=True,
        poxy_unit_ids=poxy_unit_ids,
    )

    # 4. Build oracle-delta & correlation chunks for NT Dev, Holdout, P.Oxy.
    def _nt_chunk_items(
        pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        pool_map: Mapping[tuple[str, int], list[dict[str, Any]]],
    ) -> list[tuple[str, dict[str, Any], list[tuple[dict[str, Any], float]]]]:
        out_items: list[
            tuple[str, dict[str, Any], list[tuple[dict[str, Any], float]]]
        ] = []
        for c_u, g_u in pairs:
            rows = pool_map.get((c_u.unit_id, 0))
            if not rows:
                continue
            dedup = _dedup_chunk_candidates(rows)
            sel_r = next((r for r in dedup if r.get("is_selected")), dedup[0])
            g_lems = [
                _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
            ]
            g_surfs = [
                normalize_polytonic_surface(t.normalized or t.surface)
                for t in g_u.tokens
                if t.morph.pos != "X-"
                and normalize_polytonic_surface(t.normalized or t.surface)
            ]
            scored = [
                (
                    r,
                    _nt_cand_quality(
                        str(r["text"]), g_lems, g_surfs, tag_fn=scorer._tag_greek
                    )[0],
                )
                for r in dedup
            ]
            out_items.append((c_u.unit_id, sel_r, scored))
        return out_items

    dev_union = _merge_pools_by_chunk(dev_by_pool, ("v5_oracle", "pbsmt", "knn_mt"))
    holdout_union = _merge_pools_by_chunk(
        holdout_by_pool, ("v5_oracle", "pbsmt", "knn_mt")
    )
    thomas_union = _merge_pools_by_chunk(
        thomas_by_pool, ("v5_oracle", "pbsmt", "knn_mt")
    )

    poxy_v5_items = _build_poxy_chunk_eval_items(
        repo_root,
        thomas.units,
        thomas_by_pool["v5_oracle"],
        tag_fn=scorer._tag_greek,
    )
    poxy_union_items = _build_poxy_chunk_eval_items(
        repo_root,
        thomas.units,
        thomas_union,
        tag_fn=scorer._tag_greek,
    )

    oracle_corrs: dict[str, Any] = {
        "nt_dev_v5": _compute_oracle_delta_and_corr(
            chunk_items=_nt_chunk_items(dev_pairs, dev_by_pool["v5_oracle"]),
            feature_field="features",
        ),
        "nt_holdout_v5": _compute_oracle_delta_and_corr(
            chunk_items=_nt_chunk_items(holdout_pairs, holdout_by_pool["v5_oracle"]),
            feature_field="features",
        ),
        "poxy_conv_v5_default": _compute_oracle_delta_and_corr(
            chunk_items=poxy_v5_items,
            feature_field="features_default",
        ),
        "poxy_conv_v5_no_synoptic": _compute_oracle_delta_and_corr(
            chunk_items=poxy_v5_items,
            feature_field="features_no_synoptic",
        ),
        "nt_dev_union": _compute_oracle_delta_and_corr(
            chunk_items=_nt_chunk_items(dev_pairs, dev_union),
            feature_field="features",
        ),
        "nt_holdout_union": _compute_oracle_delta_and_corr(
            chunk_items=_nt_chunk_items(holdout_pairs, holdout_union),
            feature_field="features",
        ),
        "poxy_conv_union_default": _compute_oracle_delta_and_corr(
            chunk_items=poxy_union_items,
            feature_field="features_default",
        ),
        "poxy_conv_union_no_synoptic": _compute_oracle_delta_and_corr(
            chunk_items=poxy_union_items,
            feature_field="features_no_synoptic",
        ),
    }

    # 5. Standalone reranking delta (weights tuned strictly on NT Dev 51!)
    w_v5_plus_2e = _tune_rerank_weights_on_dev(
        dev_pairs,
        dev_by_pool["v5_oracle"],
        tag_fn=scorer._tag_greek,
        use_base_score=True,
    )
    w_2e_only = _tune_rerank_weights_on_dev(
        dev_pairs,
        dev_by_pool["v5_oracle"],
        tag_fn=scorer._tag_greek,
        use_base_score=False,
    )

    def _eval_nt_split_rerank(
        pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        v5_pool: Mapping[tuple[str, int], list[dict[str, Any]]],
        union_pool: Mapping[tuple[str, int], list[dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        c_units = [c for c, _ in pairs]
        base_u = _select_baseline_units(c_units, v5_pool, morph_tagger=tagger)
        v5_2e_u = _select_reranked_units(
            c_units,
            v5_pool,
            weights=w_v5_plus_2e,
            feature_field="features",
            morph_tagger=tagger,
        )
        only_2e_u = _select_reranked_units(
            c_units,
            v5_pool,
            weights=w_2e_only,
            feature_field="features",
            morph_tagger=tagger,
        )
        union_2e_u = _select_reranked_units(
            c_units,
            union_pool,
            weights=w_v5_plus_2e,
            feature_field="features",
            morph_tagger=tagger,
        )
        return {
            "v5_selected": _evaluate_nt_pairs(pairs, base_u).model_dump(),
            "v5_plus_2e": _evaluate_nt_pairs(pairs, v5_2e_u).model_dump(),
            "v5_2e_only": _evaluate_nt_pairs(pairs, only_2e_u).model_dump(),
            "union_plus_2e": _evaluate_nt_pairs(pairs, union_2e_u).model_dump(),
        }

    def _eval_poxy_rerank(feature_field: str) -> dict[str, dict[str, Any]]:
        base_u = _select_baseline_units(
            thomas.units, thomas_by_pool["v5_oracle"], morph_tagger=tagger
        )
        v5_2e_u = _select_reranked_units(
            thomas.units,
            thomas_by_pool["v5_oracle"],
            weights=w_v5_plus_2e,
            feature_field=feature_field,
            morph_tagger=tagger,
        )
        only_2e_u = _select_reranked_units(
            thomas.units,
            thomas_by_pool["v5_oracle"],
            weights=w_2e_only,
            feature_field=feature_field,
            morph_tagger=tagger,
        )
        union_2e_u = _select_reranked_units(
            thomas.units,
            thomas_union,
            weights=w_v5_plus_2e,
            feature_field=feature_field,
            morph_tagger=tagger,
        )
        return {
            "v5_selected": _evaluate_poxy_strata(repo_root, base_u),
            "v5_plus_2e": _evaluate_poxy_strata(repo_root, v5_2e_u),
            "v5_2e_only": _evaluate_poxy_strata(repo_root, only_2e_u),
            "union_plus_2e": _evaluate_poxy_strata(repo_root, union_2e_u),
        }

    reranking: dict[str, Any] = {
        "weights_v5_plus_2e": w_v5_plus_2e,
        "weights_2e_only": w_2e_only,
        "nt_dev": _eval_nt_split_rerank(dev_pairs, dev_by_pool["v5_oracle"], dev_union),
        "nt_holdout": _eval_nt_split_rerank(
            holdout_pairs, holdout_by_pool["v5_oracle"], holdout_union
        ),
        "poxy_default": _eval_poxy_rerank("features_default"),
        "poxy_no_synoptic": _eval_poxy_rerank("features_no_synoptic"),
    }

    summary: dict[str, Any] = {
        "index_path": str(index_path.relative_to(repo_root)),
        "index_disk_bytes": disk_bytes,
        "index_disk_mib": round(disk_bytes / (1024.0 * 1024.0), 3),
        "index_reload_ms": reload_ms,
        "index_metadata": index.metadata.to_dict(),
        "export_counts": {
            "nt_dev_rows": sum(
                len(v) for p in dev_by_pool.values() for v in p.values()
            ),
            "nt_holdout_rows": sum(
                len(v) for p in holdout_by_pool.values() for v in p.values()
            ),
            "thomas_poxy_rows": sum(
                len(v) for p in thomas_by_pool.values() for v in p.values()
            ),
        },
        "polysemy_suite_default": poly_def,
        "polysemy_suite_no_synoptic": poly_nosyn,
        "oracle_correlations": oracle_corrs,
        "reranking": reranking,
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        format_report_markdown(summary),
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave 2E offline retrieval TM & contextual word-sense evaluation."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: data/experiments/retrieval_tm).",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuilding tm_index.json.gz from scratch.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_dir = (args.out_dir or (repo_root / DEFAULT_OUT_DIR_REL)).resolve()
    summary = run_wave2e_eval(
        repo_root=repo_root,
        out_dir=out_dir,
        rebuild_index=bool(args.rebuild_index),
        seed=int(args.seed),
    )
    meta = summary["index_metadata"]
    poly = summary["polysemy_suite_default"]
    print(
        f"Built/loaded index: {summary['index_disk_mib']:.2f} MiB "
        f"(NT={meta['nt_unit_count']}, OT={meta['ot_unit_count']}, "
        f"phrases={meta['phrase_pair_count']}, "
        f"morph={meta['morph_pattern_pair_count']}, "
        f"ud_triples={meta['dep_triple_pair_count']}, "
        f"polysemous={meta['polysemous_lemma_count']})"
    )
    print(
        f"Polysemy suite (default): "
        f"log_odds={poly['log_odds_wins']}/{poly['total_probes']}, "
        f"clash={poly['clash_pen_wins']}/{poly['total_probes']}, "
        f"combined={poly['combined_wins']}/{poly['total_probes']}, "
        f"propose_top1={poly['propose_top1_hits']}/{poly['total_probes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
