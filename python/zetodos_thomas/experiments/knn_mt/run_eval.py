# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""Hyperparameter tuning (NT Dev 51 only) & 4-split evaluation for Wave 1D kNN-MT.

Strictly tunes all kNN-MT hyperparameters on NT dev (51 verses), then evaluates
the best dev configuration head-to-head against frozen post-Wave-0 ``model-v5``
across:
  1. NT dev (51 verses),
  2. NT holdout (41 verses),
  3. P.Oxy. 1 / 654 / 655 (20 units / 29 spans) — both default datastore AND
     strict ``exclude_synoptic=True`` mode (plus all 115 Dilley Thomas sayings
     exported to ``candidates_thomas.jsonl``),
  4. Wave 1B Fresh Blind Corpus (``blind_corpus.json``, Tier 1 n=46 & Overall n=115).

Also computes complementary oracle recall against ``data/experiments/oracle/``
traces (``traces_nt_holdout.jsonl`` and ``traces_thomas.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from zetodos_thomas.eval.benchmark import (
    CONTENT_POS,
    NtHoldoutMetrics,
    SpanEvalSummary,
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
    strip_greek_diacritics,
)
from zetodos_thomas.eval.challenge_suite import (
    TIER_STRICT_BITEXT,
    BlindCorpusDataset,
    BlindCorpusItem,
    BlindEvalMetrics,
    _score_blind_subset,
)
from zetodos_thomas.eval.oracle import load_unit_traces_jsonl
from zetodos_thomas.experiments.knn_mt.datastore import (
    DEFAULT_BLIND_CORPUS_REL,
    KnnDatastore,
    build_v5_datastore,
    resolve_safe_torch_device,
)
from zetodos_thomas.experiments.knn_mt.decoder import (
    KnnDecodeConfig,
    KnnKoineDecoder,
    write_chunk_traces_jsonl,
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
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.neural.decoder_v2 import NeuralKoineDecoder
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, UnitTrace
from zetodos_thomas.schemas.evidence import FragmentClauseMap
from zetodos_thomas.schemas.generated import GeneratedUnit
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit

DEFAULT_OUT_DIR_REL = Path("data/experiments/knn_mt")
MODEL_V5_REL = Path("data/mappings/model-v5")
ORACLE_DIR_REL = Path("data/experiments/oracle")


class _StaticUnitDecoder:
    """Minimal ``DecoderProtocol`` wrapper over precomputed ``GeneratedUnit`` map."""

    def __init__(self, by_id: dict[str, GeneratedUnit]) -> None:
        self._by_id = by_id

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        return self._by_id[unit.unit_id]


def _load_nt_split_pairs(
    repo_root: Path,
    coptic_analyzer: CopticAnalyzer,
    role: PassageRole,
) -> list[tuple[CopticUnit, GreekUnit]]:
    downloads = repo_root / "data/downloads"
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


def _evaluate_nt_pairs(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    generated_by_id: dict[str, GeneratedUnit],
) -> NtHoldoutMetrics:
    """Compute exact ``eval/benchmark.py`` NT metrics over a split."""
    non_empty = 0
    under_translated = 0
    cl_matched = cl_pred = cl_gold = cl_ord_matched = 0
    all_matched = all_pred = all_gold = 0
    surf_matched = surf_pred = surf_gold = surf_ord_matched = 0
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
        cl_matched += m_c
        cl_pred += p_c
        cl_gold += g_c
        cl_ord_matched += _lcs_len(p_content, g_content)
        if g_c >= 4 and p_c < int(0.75 * g_c):
            under_translated += 1

        p_all = [_norm_lemma(t.lemma) for t in gen.tokens if t.morph.pos != "X-"]
        g_all = [_norm_lemma(t.lemma) for t in g_unit.tokens if t.morph.pos != "X-"]
        m_a, p_a, g_a = _multiset_overlap(p_all, g_all)
        all_matched += m_a
        all_pred += p_a
        all_gold += g_a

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
        surf_matched += m_s
        surf_pred += p_s
        surf_gold += g_s
        surf_ord_matched += _lcs_len(p_surf, g_surf)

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

    cp, cr, cf1 = _prf(cl_matched, cl_pred, cl_gold)
    cl_ord_p, cl_ord_r, cl_ord_f1 = _prf(cl_ord_matched, cl_pred, cl_gold)
    _, _, af1 = _prf(all_matched, all_pred, all_gold)
    _, _, sf1 = _prf(surf_matched, surf_pred, surf_gold)
    _, _, s_ord_f1 = _prf(surf_ord_matched, surf_pred, surf_gold)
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
        content_length_ratio=round(cl_pred / max(cl_gold, 1), 4),
        under_translated_count=under_translated,
    )


def _eval_poxy_map(
    repo_root: Path,
    by_id: dict[str, GeneratedUnit],
) -> tuple[dict[str, Any], list[SpanEvalSummary]]:
    cv, ns, sy, dv, ov, spans = evaluate_poxy_fragments_detailed(
        repo_root=repo_root,
        decoder=_StaticUnitDecoder(by_id),
    )
    return (
        {
            "convergent": cv.model_dump(),
            "convergent_non_synoptic": ns.model_dump(),
            "convergent_synoptic": sy.model_dump(),
            "divergent": dv.model_dump(),
            "overall": ov.model_dump(),
        },
        spans,
    )


def _eval_blind_map(
    dataset: BlindCorpusDataset,
    by_id: dict[str, GeneratedUnit],
    *,
    analyzer: GreekInflector,
    critic: KoineAgreementCritic,
) -> dict[str, Any]:
    rows: list[tuple[BlindCorpusItem, GeneratedUnit]] = [
        (item, by_id[item.unit_id]) for item in dataset.items if item.unit_id in by_id
    ]
    overall: BlindEvalMetrics = _score_blind_subset(
        rows, analyzer=analyzer, critic=critic
    )
    by_tier_rows: dict[str, list[tuple[BlindCorpusItem, GeneratedUnit]]] = defaultdict(
        list
    )
    by_genre_rows: dict[str, list[tuple[BlindCorpusItem, GeneratedUnit]]] = defaultdict(
        list
    )
    for pair in rows:
        by_tier_rows[pair[0].tier].append(pair)
        by_genre_rows[pair[0].genre].append(pair)
    by_tier = {
        k: _score_blind_subset(v, analyzer=analyzer, critic=critic).model_dump()
        for k, v in sorted(by_tier_rows.items())
    }
    by_genre = {
        k: _score_blind_subset(v, analyzer=analyzer, critic=critic).model_dump()
        for k, v in sorted(by_genre_rows.items())
    }
    return {
        "overall": overall.model_dump(),
        "by_tier": by_tier,
        "by_genre": by_genre,
    }


def _decode_units_with_knn(
    decoder: KnnKoineDecoder,
    units: Sequence[CopticUnit],
    *,
    collect_traces: bool = True,
    progress_label: str | None = None,
) -> tuple[dict[str, GeneratedUnit], list[ChunkTrace], dict[str, float], float]:
    """Decode units with ``decoder``, returning units, traces, kNN stats & elapsed."""
    decoder.reset_stats()
    t0 = time.perf_counter()
    gen_by_id: dict[str, GeneratedUnit] = {}
    traces: list[ChunkTrace] = []
    n_tot = len(units)
    for idx, u in enumerate(units, start=1):
        ch_tr: list[ChunkTrace] | None = [] if collect_traces else None
        gen = decoder.decode_unit(u, trace_out=ch_tr)
        gen_by_id[u.unit_id] = gen
        if ch_tr is not None:
            traces.extend(ch_tr)
        if progress_label and (idx % 25 == 0 or idx == n_tot):
            dt_now = time.perf_counter() - t0
            print(
                f"[knn_mt]   {progress_label}: {idx}/{n_tot} ({dt_now:.1f}s)",
                flush=True,
            )
    elapsed = round(time.perf_counter() - t0, 2)
    return gen_by_id, traces, decoder.stats.summary_dict(), elapsed


def _save_generated_cache(by_id: dict[str, GeneratedUnit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.model_dump(mode="json") for k, v in sorted(by_id.items())}
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_generated_cache(path: Path) -> dict[str, GeneratedUnit] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: GeneratedUnit.model_validate(v) for k, v in raw.items()}


def _text_content_lemmas(text: str, inflector: GreekInflector) -> list[str]:
    norm = normalize_greek_target(text)
    out: list[str] = []
    for w in norm.split():
        lem, mf, _ = inflector.analyze_surface(w)[0]
        if mf.pos in CONTENT_POS:
            out.append(_norm_lemma(lem))
    return out


def _unit_content_lemma_ord_f1(
    pred_text: str, gold_lemmas: Sequence[str], inflector: GreekInflector
) -> float:
    p_lems = _text_content_lemmas(pred_text, inflector)
    _, _, f1 = _prf(_lcs_len(p_lems, gold_lemmas), len(p_lems), len(gold_lemmas))
    return f1


def _compute_complementary_nt(
    *,
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    v5_by_id: dict[str, GeneratedUnit],
    knn_by_id: dict[str, GeneratedUnit],
    v5_traces: Sequence[UnitTrace],
    knn_traces: Sequence[ChunkTrace],
    inflector: GreekInflector,
) -> dict[str, Any]:
    """Measure gold lemmas missed by model-v5 (top-1 & oracle pool) recovered by kNN."""
    v5_tr_by_uid = {tr.unit_id: tr for tr in v5_traces}
    knn_chunks_by_uid: dict[str, list[ChunkTrace]] = defaultdict(list)
    for ch in knn_traces:
        knn_chunks_by_uid[ch.unit_id].append(ch)

    gold_total = 0
    v5_top1_miss = 0
    rec_top1_by_knn_top1 = 0
    rec_top1_by_knn_pool = 0
    v5_pool_miss = 0
    rec_pool_by_knn_pool = 0
    verses_knn_top1_beats_v5 = 0
    verses_knn_top1_loses_v5 = 0
    verses_knn_pool_beats_v5_pool = 0

    # Union oracle ordered lemma F1 (v5_pool alone vs v5_pool U knn_pool)
    v5_ora_m = v5_ora_p = v5_ora_g = 0
    uni_ora_m = uni_ora_p = uni_ora_g = 0

    wins: list[dict[str, Any]] = []
    losses: list[dict[str, Any]] = []
    pool_recoveries: list[dict[str, Any]] = []

    for c_u, g_u in pairs:
        uid = g_u.unit_id
        g_lems = [
            _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
        ]
        g_cnt = Counter(g_lems)
        gold_total += len(g_lems)

        v5_gen = v5_by_id[uid]
        knn_gen = knn_by_id[uid]
        v5_top1_lems = [
            _norm_lemma(t.lemma) for t in v5_gen.tokens if t.morph.pos in CONTENT_POS
        ]
        knn_top1_lems = [
            _norm_lemma(t.lemma) for t in knn_gen.tokens if t.morph.pos in CONTENT_POS
        ]
        v5_top1_cnt = Counter(v5_top1_lems)
        knn_top1_cnt = Counter(knn_top1_lems)

        # Max lemma counts across all candidates in v5 oracle trace vs kNN chunk traces
        v5_pool_cnt: Counter[str] = Counter()
        v5_pool_texts: list[str] = []
        v5_ut = v5_tr_by_uid.get(uid)
        if v5_ut is not None:
            for ch in v5_ut.chunks:
                ch_max: Counter[str] = Counter()
                for cand in ch.candidates:
                    cl = _text_content_lemmas(cand.text, inflector)
                    for k, v in Counter(cl).items():
                        if v > ch_max[k]:
                            ch_max[k] = v
                v5_pool_cnt.update(ch_max)
            if len(v5_ut.chunks) == 1:
                v5_pool_texts = list(
                    dict.fromkeys(
                        normalize_greek_target(c.text)
                        for c in v5_ut.chunks[0].candidates
                        if c.text.strip()
                    )
                )
        if not v5_pool_texts:
            v5_pool_texts = [v5_gen.greek_text]
            if not v5_pool_cnt:
                v5_pool_cnt = Counter(v5_top1_cnt)

        knn_pool_cnt: Counter[str] = Counter()
        knn_pool_texts: list[str] = []
        k_chunks = knn_chunks_by_uid.get(uid, [])
        for ch in k_chunks:
            ch_max = Counter()
            for cand in ch.candidates:
                cl = _text_content_lemmas(cand.text, inflector)
                for k, v in Counter(cl).items():
                    if v > ch_max[k]:
                        ch_max[k] = v
            knn_pool_cnt.update(ch_max)
        if len(k_chunks) == 1:
            knn_pool_texts = list(
                dict.fromkeys(
                    normalize_greek_target(c.text)
                    for c in k_chunks[0].candidates
                    if c.text.strip()
                )
            )
        if not knn_pool_texts:
            knn_pool_texts = [knn_gen.greek_text]

        # Best oracle candidate in v5 pool vs union pool
        def _best_for_pool(
            texts: Sequence[str], gold_l: Sequence[str] = g_lems
        ) -> tuple[int, int, float]:
            best_f1 = -1.0
            best_m = 0
            best_p = 0
            for txt in texts:
                pl = _text_content_lemmas(txt, inflector)
                m = _lcs_len(pl, gold_l)
                _, _, f1 = _prf(m, len(pl), len(gold_l))
                if f1 > best_f1:
                    best_f1 = f1
                    best_m = m
                    best_p = len(pl)
            return best_m, best_p, best_f1

        b5_m, b5_p, b5_f1 = _best_for_pool(v5_pool_texts)
        bu_m, bu_p, bu_f1 = _best_for_pool([*v5_pool_texts, *knn_pool_texts])
        v5_ora_m += b5_m
        v5_ora_p += b5_p
        v5_ora_g += len(g_lems)
        uni_ora_m += bu_m
        uni_ora_p += bu_p
        uni_ora_g += len(g_lems)
        if bu_f1 > b5_f1 + 1e-6:
            verses_knn_pool_beats_v5_pool += 1

        # Top-1 win/loss tracking
        _, _, f1_v5 = _prf(
            _lcs_len(v5_top1_lems, g_lems), len(v5_top1_lems), len(g_lems)
        )
        _, _, f1_kn = _prf(
            _lcs_len(knn_top1_lems, g_lems), len(knn_top1_lems), len(g_lems)
        )
        if f1_kn > f1_v5 + 1e-6:
            verses_knn_top1_beats_v5 += 1
            wins.append(
                {
                    "unit_id": uid,
                    "delta_ord_f1": round(f1_kn - f1_v5, 4),
                    "v5_f1": round(f1_v5, 4),
                    "knn_f1": round(f1_kn, 4),
                    "coptic": c_u.normalized_text,
                    "gold": g_u.normalized_text,
                    "v5": v5_gen.greek_text,
                    "knn": knn_gen.greek_text,
                }
            )
        elif f1_kn < f1_v5 - 1e-6:
            verses_knn_top1_loses_v5 += 1
            losses.append(
                {
                    "unit_id": uid,
                    "delta_ord_f1": round(f1_kn - f1_v5, 4),
                    "v5_f1": round(f1_v5, 4),
                    "knn_f1": round(f1_kn, 4),
                    "coptic": c_u.normalized_text,
                    "gold": g_u.normalized_text,
                    "v5": v5_gen.greek_text,
                    "knn": knn_gen.greek_text,
                }
            )

        rec_here: list[str] = []
        for lem, gc in g_cnt.items():
            m_top1 = max(0, gc - v5_top1_cnt.get(lem, 0))
            if m_top1 > 0:
                v5_top1_miss += m_top1
                rec_top1_by_knn_top1 += min(m_top1, knn_top1_cnt.get(lem, 0))
                rec_top1_by_knn_pool += min(m_top1, knn_pool_cnt.get(lem, 0))
            m_pool = max(0, gc - v5_pool_cnt.get(lem, 0))
            if m_pool > 0:
                v5_pool_miss += m_pool
                r_p = min(m_pool, knn_pool_cnt.get(lem, 0))
                rec_pool_by_knn_pool += r_p
                if r_p > 0:
                    rec_here.append(lem)
        if rec_here:
            pool_recoveries.append(
                {
                    "unit_id": uid,
                    "lemmas_absent_from_v5_oracle_recovered_by_knn": rec_here,
                    "gold": g_u.normalized_text,
                    "v5": v5_gen.greek_text,
                    "knn": knn_gen.greek_text,
                }
            )

    wins.sort(key=lambda r: -r["delta_ord_f1"])
    losses.sort(key=lambda r: r["delta_ord_f1"])
    _, _, v5_ora_f1 = _prf(v5_ora_m, v5_ora_p, v5_ora_g)
    _, _, uni_ora_f1 = _prf(uni_ora_m, uni_ora_p, uni_ora_g)

    return {
        "gold_content_lemmas": gold_total,
        "v5_top1_missed": v5_top1_miss,
        "v5_top1_missed_recovered_knn_top1": rec_top1_by_knn_top1,
        "v5_top1_missed_recovered_knn_pool": rec_top1_by_knn_pool,
        "v5_top1_recovery_rate_knn_pool": round(
            rec_top1_by_knn_pool / max(v5_top1_miss, 1), 4
        ),
        "v5_full_oracle_pool_missed": v5_pool_miss,
        "v5_full_oracle_pool_missed_recovered_knn_pool": rec_pool_by_knn_pool,
        "v5_full_oracle_recovery_rate": round(
            rec_pool_by_knn_pool / max(v5_pool_miss, 1), 4
        ),
        "v5_pool_oracle_ord_f1": v5_ora_f1,
        "union_v5_plus_knn_oracle_ord_f1": uni_ora_f1,
        "union_oracle_gain": round(uni_ora_f1 - v5_ora_f1, 4),
        "verses_knn_pool_beats_v5_pool": verses_knn_pool_beats_v5_pool,
        "verses_knn_top1_wins": verses_knn_top1_beats_v5,
        "verses_knn_top1_losses": verses_knn_top1_loses_v5,
        "verses_knn_top1_ties": (
            len(pairs) - verses_knn_top1_beats_v5 - verses_knn_top1_loses_v5
        ),
        "top_wins": wins[:8],
        "top_losses": losses[:8],
        "new_oracle_pool_recoveries": pool_recoveries[:12],
    }


def _compute_complementary_poxy(
    *,
    repo_root: Path,
    v5_thomas: dict[str, GeneratedUnit],
    knn_thomas: dict[str, GeneratedUnit],
    v5_traces: Sequence[UnitTrace],
    knn_traces: Sequence[ChunkTrace],
    inflector: GreekInflector,
) -> dict[str, Any]:
    """Complementary recall on P.Oxy. convergent surviving-only ink (23 spans)."""
    clause_map = FragmentClauseMap.model_validate(
        json.loads(
            (repo_root / "data/evidence/fragment-clause-map.json").read_text(
                encoding="utf-8"
            )
        )
    )
    frags = load_fragment_corpus(resolve_fragments_corpus_path(repo_root))
    frag_by_id = {t.id: t for t in frags.transcriptions}
    split = load_nt_split(resolve_nt_split_path(repo_root))
    holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    downloads = repo_root / "data/downloads"
    lemmatiser = _AttestedGreekLemmatiser.from_morphgnt(
        downloads / "morphgnt-sblgnt",
        exclude_unit_ids=holdout_ids,
        swete_dir=downloads / "lxx-swete",
    )

    v5_tr_by_uid = {tr.unit_id: tr for tr in v5_traces}
    knn_chunks_by_uid: dict[str, list[ChunkTrace]] = defaultdict(list)
    for ch in knn_traces:
        knn_chunks_by_uid[ch.unit_id].append(ch)

    gold_total = 0
    v5_top1_miss = 0
    rec_top1_by_knn_top1 = 0
    rec_top1_by_knn_pool = 0
    v5_pool_miss = 0
    rec_pool_by_knn_pool = 0
    recovered_from_top1: list[tuple[str, str]] = []
    recovered_from_pool: list[tuple[str, str]] = []

    for sp in clause_map.spans:
        if sp.divergent_witness:
            continue
        tx = frag_by_id[sp.transcription_id]
        surv_words = tx.words[sp.frag_word_start : sp.frag_word_end]
        g_so: list[str] = []
        for w in surv_words:
            res = lemmatiser.resolve_word(w, surviving_only=True)
            if res is not None and res[1] in CONTENT_POS:
                g_so.append(_norm_lemma(res[0]))
        if not g_so:
            continue
        seq_set = set(range(sp.coptic_start, sp.coptic_end))
        gold_total += len(g_so)

        v5_top1_cnt = Counter(
            _norm_lemma(t.lemma)
            for t in v5_thomas[sp.unit_id].tokens
            if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
        )
        knn_top1_cnt = Counter(
            _norm_lemma(t.lemma)
            for t in knn_thomas[sp.unit_id].tokens
            if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
        )

        # Overlapping chunk candidate pools (union of content lemmas per chunk)
        v5_pool_cnt: Counter[str] = Counter()
        v5_ut = v5_tr_by_uid.get(sp.unit_id)
        if v5_ut is not None:
            for ch in v5_ut.chunks:
                if not (set(ch.coptic_seqs) & seq_set):
                    continue
                ch_max: Counter[str] = Counter()
                for cand in ch.candidates:
                    for k, v in Counter(
                        _text_content_lemmas(cand.text, inflector)
                    ).items():
                        if v > ch_max[k]:
                            ch_max[k] = v
                v5_pool_cnt.update(ch_max)

        knn_pool_cnt: Counter[str] = Counter()
        for ch in knn_chunks_by_uid.get(sp.unit_id, []):
            if not (set(ch.coptic_seqs) & seq_set):
                continue
            ch_max = Counter()
            for cand in ch.candidates:
                for k, v in Counter(_text_content_lemmas(cand.text, inflector)).items():
                    if v > ch_max[k]:
                        ch_max[k] = v
            knn_pool_cnt.update(ch_max)

        for lem, gc in Counter(g_so).items():
            m1 = max(0, gc - v5_top1_cnt.get(lem, 0))
            if m1 > 0:
                v5_top1_miss += m1
                r1 = min(m1, knn_top1_cnt.get(lem, 0))
                rp = min(m1, knn_pool_cnt.get(lem, 0))
                rec_top1_by_knn_top1 += r1
                rec_top1_by_knn_pool += rp
                if rp > 0:
                    recovered_from_top1.append((sp.span_id, lem))
            mp = max(0, gc - v5_pool_cnt.get(lem, 0))
            if mp > 0:
                v5_pool_miss += mp
                r_new = min(mp, knn_pool_cnt.get(lem, 0))
                rec_pool_by_knn_pool += r_new
                if r_new > 0:
                    recovered_from_pool.append((sp.span_id, lem))

    return {
        "convergent_surviving_only_gold_lemmas": gold_total,
        "v5_top1_missed": v5_top1_miss,
        "v5_top1_missed_recovered_knn_top1": rec_top1_by_knn_top1,
        "v5_top1_missed_recovered_knn_pool": rec_top1_by_knn_pool,
        "v5_top1_recovery_rate_knn_pool": round(
            rec_top1_by_knn_pool / max(v5_top1_miss, 1), 4
        ),
        "v5_full_oracle_pool_missed": v5_pool_miss,
        "v5_full_oracle_pool_missed_recovered_knn_pool": rec_pool_by_knn_pool,
        "v5_full_oracle_recovery_rate": round(
            rec_pool_by_knn_pool / max(v5_pool_miss, 1), 4
        ),
        "recovered_from_v5_top1_misses": recovered_from_top1[:20],
        "recovered_from_v5_pool_misses": recovered_from_pool[:20],
    }


def _compute_complementary_blind(
    *,
    dataset: BlindCorpusDataset,
    v5_by_id: dict[str, GeneratedUnit],
    knn_by_id: dict[str, GeneratedUnit],
    knn_traces: Sequence[ChunkTrace],
    analyzer: GreekInflector,
) -> dict[str, Any]:
    """Complementary recall + concrete wins/losses on Wave 1B Fresh Blind Corpus."""
    knn_chunks_by_uid: dict[str, list[ChunkTrace]] = defaultdict(list)
    for ch in knn_traces:
        knn_chunks_by_uid[ch.unit_id].append(ch)

    def _slice_stats(items: Sequence[BlindCorpusItem]) -> dict[str, Any]:
        gold_total = 0
        v5_miss = 0
        rec_top1 = 0
        rec_pool = 0
        n_wins = n_losses = 0
        wins: list[dict[str, Any]] = []
        losses: list[dict[str, Any]] = []
        for it in items:
            uid = it.unit_id
            g_lems = [
                strip_greek_diacritics(lem)
                for w in it.greek_reference.split()
                for lem, mf, _ in [analyzer.analyze_surface(w)[0]]
                if mf.pos in CONTENT_POS
            ]
            g_cnt = Counter(g_lems)
            gold_total += len(g_lems)

            v5_lems = [
                strip_greek_diacritics(t.lemma)
                for t in v5_by_id[uid].tokens
                if t.morph.pos in CONTENT_POS
            ]
            kn_lems = [
                strip_greek_diacritics(t.lemma)
                for t in knn_by_id[uid].tokens
                if t.morph.pos in CONTENT_POS
            ]
            v5_cnt = Counter(v5_lems)
            kn_cnt = Counter(kn_lems)

            pool_cnt: Counter[str] = Counter()
            for ch in knn_chunks_by_uid.get(uid, []):
                ch_max: Counter[str] = Counter()
                for cand in ch.candidates:
                    cl = [
                        strip_greek_diacritics(lem)
                        for w in normalize_greek_target(cand.text).split()
                        for lem, mf, _ in [analyzer.analyze_surface(w)[0]]
                        if mf.pos in CONTENT_POS
                    ]
                    for k, v in Counter(cl).items():
                        if v > ch_max[k]:
                            ch_max[k] = v
                pool_cnt.update(ch_max)

            for lem, gc in g_cnt.items():
                m = max(0, gc - v5_cnt.get(lem, 0))
                if m > 0:
                    v5_miss += m
                    rec_top1 += min(m, kn_cnt.get(lem, 0))
                    rec_pool += min(m, pool_cnt.get(lem, 0))

            _, _, f5 = _prf(_lcs_len(v5_lems, g_lems), len(v5_lems), len(g_lems))
            _, _, fk = _prf(_lcs_len(kn_lems, g_lems), len(kn_lems), len(g_lems))
            if fk > f5 + 1e-6:
                n_wins += 1
                wins.append(
                    {
                        "unit_id": uid,
                        "tier": it.tier,
                        "genre": it.genre,
                        "delta_ord_f1": round(fk - f5, 4),
                        "v5_f1": round(f5, 4),
                        "knn_f1": round(fk, 4),
                        "gold": it.greek_reference,
                        "v5": v5_by_id[uid].greek_text,
                        "knn": knn_by_id[uid].greek_text,
                    }
                )
            elif fk < f5 - 1e-6:
                n_losses += 1
                losses.append(
                    {
                        "unit_id": uid,
                        "tier": it.tier,
                        "genre": it.genre,
                        "delta_ord_f1": round(fk - f5, 4),
                        "v5_f1": round(f5, 4),
                        "knn_f1": round(fk, 4),
                        "gold": it.greek_reference,
                        "v5": v5_by_id[uid].greek_text,
                        "knn": knn_by_id[uid].greek_text,
                    }
                )
        wins.sort(key=lambda r: -r["delta_ord_f1"])
        losses.sort(key=lambda r: r["delta_ord_f1"])
        return {
            "unit_count": len(items),
            "gold_content_lemmas": gold_total,
            "v5_top1_missed": v5_miss,
            "v5_top1_missed_recovered_knn_top1": rec_top1,
            "v5_top1_missed_recovered_knn_pool": rec_pool,
            "v5_top1_recovery_rate_knn_pool": round(rec_pool / max(v5_miss, 1), 4),
            "wins": n_wins,
            "losses": n_losses,
            "ties": len(items) - n_wins - n_losses,
            "top_wins": wins[:6],
            "top_losses": losses[:6],
        }

    tier1_items = [it for it in dataset.items if it.tier == TIER_STRICT_BITEXT]
    return {
        "overall": _slice_stats(dataset.items),
        "tier1_strict_unseen_bitext": _slice_stats(tier1_items),
    }


def _dev_sweep_grid(beam_size: int | None) -> list[tuple[str, KnnDecodeConfig]]:
    """Curated NT-dev tuning grid informed by teacher-forced similarity diagnostics."""
    return [
        # 1. Domain scope comparison (NT-only vs NT+OT with domain bonus 0/0.03/0.06)
        (
            "nt_only_adapt_l35",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=True,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.0,
                lambda_max=0.35,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db00_adapt_l35",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.0,
                lambda_max=0.35,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db03_adapt_l35",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_max=0.35,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db06_adapt_l35",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.06,
                lambda_max=0.35,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        # 2. Fixed-lambda baselines (proposal only vs rerank)
        (
            "nt_ot_db03_fixed15",
            KnnDecodeConfig(
                mode="fixed",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_fixed=0.15,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db03_fixed25",
            KnnDecodeConfig(
                mode="fixed",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_fixed=0.25,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        # 3. Conservative high-threshold adaptive (low risk of hurting rare contexts)
        (
            "nt_ot_db03_adapt_k16_tau78",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=16,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_max=0.25,
                sim_threshold=0.78,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        # 4. kNN-aware noisy-channel reranking (kNN affects BOTH beam & fwd_n)
        (
            "nt_ot_db03_adapt_l35_rerank",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_max=0.35,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=True,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db06_adapt_l45_rerank",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.05,
                domain_bonus_nt=0.06,
                lambda_max=0.45,
                sim_threshold=0.70,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=True,
                beam_size=beam_size,
            ),
        ),
        # 5. Gentle / sharper adaptive proposal configs (rerank=False)
        (
            "nt_ot_db03_adapt_k16_l20_tau72",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=16,
                temperature=0.05,
                domain_bonus_nt=0.03,
                lambda_max=0.20,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_ot_db03_adapt_k32_t02_tau75",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=False,
                k=32,
                temperature=0.02,
                domain_bonus_nt=0.03,
                lambda_max=0.35,
                sim_threshold=0.75,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
        (
            "nt_only_adapt_k16_l20_tau72",
            KnnDecodeConfig(
                mode="adaptive",
                nt_only=True,
                k=16,
                temperature=0.05,
                domain_bonus_nt=0.0,
                lambda_max=0.20,
                sim_threshold=0.72,
                sim_scale=15.0,
                entropy_scale=1.5,
                use_knn_in_rerank=False,
                beam_size=beam_size,
            ),
        ),
    ]


def _dev_objective(m: dict[str, Any]) -> tuple[float, float, float, float]:
    """Primary NT-dev selection criterion (order-preserving lemma + surface F1)."""
    comb = 0.60 * float(m["ordered_content_lemma_f1"]) + 0.40 * float(
        m["ordered_inflected_surface_f1"]
    )
    return (
        round(comb, 6),
        float(m["chrf_pp"]),
        float(m["ordered_content_lemma_f1"]),
        float(m["content_lemma_f1"]),
    )


def _format_report_md(summary: dict[str, Any]) -> str:
    """Render concise, data-rich markdown report under ``data/experiments/knn_mt/``."""
    ds = summary["datastore"]
    best_name = summary["best_dev_config_name"]
    best_cfg = summary["best_dev_config"]
    nt_dev = summary["nt_dev"]
    nt_ho = summary["nt_holdout"]
    poxy = summary["poxy"]
    blind = summary["blind"]
    comp_ho = summary["complementary_nt_holdout"]
    comp_px = summary["complementary_poxy_default"]
    comp_px_ns = summary["complementary_poxy_nosyn"]
    comp_bl = summary["complementary_blind"]
    bl_t1 = comp_bl["tier1_strict_unseen_bitext"]

    def _nt_row(label: str, m: dict[str, Any]) -> str:
        return (
            f"| {label} | {m['ordered_content_lemma_f1']:.4f} | "
            f"{m['content_lemma_f1']:.4f} | "
            f"{m['ordered_inflected_surface_f1']:.4f} | "
            f"{m['morph_accuracy_on_matched_lemmas']:.4f} | "
            f"{m['chrf_pp']:.4f} | {m['bleu_4']:.4f} | "
            f"{m.get('content_length_ratio', 0.0):.3f} |"
        )

    def _px_row(label: str, d: dict[str, Any]) -> str:
        cv = d["convergent"]
        ns = d["convergent_non_synoptic"]
        sy = d["convergent_synoptic"]
        ov = d["overall"]
        return (
            f"| {label} | **{cv['surviving_only_ordered_content_lemma_f1']:.4f}** | "
            f"{cv['clear_surviving_char_f1_itacism']:.4f} | "
            f"{ns['surviving_only_ordered_content_lemma_f1']:.4f} | "
            f"{ns['clear_surviving_char_f1_itacism']:.4f} | "
            f"{sy['surviving_only_ordered_content_lemma_f1']:.4f} | "
            f"{ov['surviving_only_ordered_content_lemma_f1']:.4f} |"
        )

    def _bl_row(label: str, m: dict[str, Any]) -> str:
        return (
            f"| {label} | {m['unit_count']} | "
            f"**{m['ordered_content_lemma_f1']:.4f}** | "
            f"{m['ordered_inflected_surface_f1']:.4f} | "
            f"{m['morph_accuracy_on_matched_lemmas']:.4f} | "
            f"{m['chrf_pp']:.4f} | {m['bleu_4']:.4f} | "
            f"{m['content_length_ratio']:.3f} | "
            f"{m['agreement_violation_rate']:.1%} |"
        )

    lines: list[str] = [
        "# Wave 1D: Adaptive Domain-Weighted kNN-MT Prototype Report",
        "",
        "Zero-retrain exact fp16 kNN-MT over frozen `model-v5` "
        "(`forward-0.safetensors` decoder `dec_norm` hidden states, 5-seed ensemble "
        "KV-cached beam search, reusing `model-v5`'s exact constraints, coverage "
        "repair, polarity/agreement critics, and noisy-channel reranker).",
        "",
        "## 1. Datastore Statistics & Zero-Leakage Verification",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total fp16 keys (`d_model=384`) | {ds['metadata']['total_keys']:,} |",
        (
            f"| Clean NT train keys (`domain=0`) | {ds['metadata']['nt_keys']:,} "
            f"({ds['metadata']['nt_unit_count']:,} units; "
            f"`prov_match={ds['metadata']['v5_nt_provenance_match']}`) |"
        ),
        (
            f"| Synoptic-Thomas maskable NT keys | "
            f"{ds['metadata']['nt_synoptic_keys']:,} "
            f"({ds['metadata']['nt_synoptic_unit_count']} units) |"
        ),
        (
            f"| Clean OT × Swete keys (`domain=1`) | {ds['metadata']['ot_keys']:,} "
            f"({ds['metadata']['ot_unit_count']:,} units; "
            f"`prov_match={ds['metadata']['v5_ot_provenance_match']}`) |"
        ),
        f"| Datastore size on disk (`.npz`) | {ds['disk_size_mb']:.1f} MB |",
        f"| Build time (`device={ds['metadata']['device']}`) | "
        f"{ds['metadata']['build_seconds']:.1f} s |",
        (
            f"| Exact step search latency (`B=16`) | "
            f"NT+OT: {ds['latency_nt_ot_ms']:.2f} ms / "
            f"NT-only: {ds['latency_nt_only_ms']:.2f} ms |"
        ),
        (
            "| Zero-overlap verification | "
            f"dev={ds['metadata']['verified_zero_overlap_dev']}, "
            f"holdout={ds['metadata']['verified_zero_overlap_holdout']}, "
            f"thomas={ds['metadata']['verified_zero_overlap_thomas']}, "
            f"poxy={ds['metadata']['verified_zero_overlap_poxy']}, "
            f"blind={ds['metadata']['verified_zero_overlap_blind']} "
            f"({ds['metadata']['blind_excluded_count']} excluded) |"
        ),
        "",
        "## 2. NT Dev (51 verses) Hyperparameter Sweep",
        "",
        f"Selected config (strictly on NT Dev): **`{best_name}`** — "
        f"`{json.dumps(best_cfg)}`",
        "",
        "| Config | Mode | Scope | k / T | Rerank kNN | Ord Lemma F1 | Bag F1 | "
        "Ord Surf F1 | chrF++ | BLEU-4 | Mean λ | Top1 Δ% |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: |",
    ]
    for row in summary["dev_sweep"]:
        m = row["metrics"]
        c = row["config"]
        st = row["knn_stats"]
        scope = (
            "baseline"
            if row["name"].startswith("baseline")
            else (
                "NT-only" if c["nt_only"] else f"NT+OT (db={c['domain_bonus_nt']:.2f})"
            )
        )
        mode_s = (
            "—"
            if row["name"].startswith("baseline")
            else (
                f"fixed({c['lambda_fixed']:.2f})"
                if c["mode"] == "fixed"
                else f"adapt(l={c['lambda_max']:.2f},τ={c['sim_threshold']:.2f})"
            )
        )
        kt_s = (
            "—"
            if row["name"].startswith("baseline")
            else f"{c['k']}/{c['temperature']:.2f}"
        )
        rr_s = (
            "—"
            if row["name"].startswith("baseline")
            else ("yes" if c["use_knn_in_rerank"] else "no")
        )
        name_disp = f"**{row['name']}**" if row["name"] == best_name else row["name"]
        lines.append(
            f"| {name_disp} | {mode_s} | {scope} | {kt_s} | {rr_s} | "
            f"{m['ordered_content_lemma_f1']:.4f} | {m['content_lemma_f1']:.4f} | "
            f"{m['ordered_inflected_surface_f1']:.4f} | {m['chrf_pp']:.4f} | "
            f"{m['bleu_4']:.4f} | {st.get('mean_lambda', 0.0):.3f} | "
            f"{st.get('top1_change_rate', 0.0) * 100:.1f}% |"
        )

    if summary.get("unconstrained_dev_comparison"):
        unc = summary["unconstrained_dev_comparison"]
        lines.extend(
            [
                "",
                "### Unconstrained Beam Sanity Check on NT Dev (51) "
                "(no hard-loan tries / no Pass-2 repair)",
                "",
                "| System | Ord Lemma F1 | Bag Lemma F1 | Ord Surf F1 | "
                "Morph Acc | chrF++ | BLEU-4 | Len Ratio |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                _nt_row("model-v5 unconstrained (λ=0)", unc["baseline"]),
                _nt_row("kNN-MT unconstrained", unc["knn_mt"]),
            ]
        )

    nt_hdr = (
        "| System | Ord Lemma F1 | Bag Lemma F1 | Ord Surf F1 | "
        "Morph Acc | chrF++ | BLEU-4 | Len Ratio |"
    )
    lines.extend(
        [
            "",
            "## 3. Head-to-Head Evaluation Across All Four Splits",
            "",
            "### 3a. NT Dev (51 verses) & NT Holdout (41 verses)",
            "",
            nt_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _nt_row("NT Dev — `model-v5` baseline", nt_dev["model_v5"]),
            _nt_row(f"NT Dev — `kNN-MT` (`{best_name}`)", nt_dev["knn_mt"]),
            _nt_row("NT Holdout — `model-v5` baseline", nt_ho["model_v5"]),
            _nt_row(f"NT Holdout — `kNN-MT` (`{best_name}`)", nt_ho["knn_mt"]),
            "",
            "### 3b. P.Oxy. 1 / 654 / 655 "
            "(20 units / 29 spans — Default & Strict `exclude_synoptic=True`)",
            "",
            "| System | Conv Ord F1 | Conv Clear Char | Non-Syn Ord F1 | "
            "Non-Syn Clear Char | Syn Ord F1 | Overall Ord F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            _px_row("`model-v5` baseline (post-Wave-0)", poxy["model_v5"]),
            _px_row("`kNN-MT` (default datastore)", poxy["knn_mt_default"]),
            _px_row("`kNN-MT` (`exclude_synoptic=True`)", poxy["knn_mt_nosyn"]),
            "",
            "### 3c. Wave 1B Fresh Blind Corpus "
            "(`blind_corpus.json`, beam=8 apples-to-apples)",
            "",
            "| Slice / System | n | Ord Lemma F1 | Ord Surf F1 | Morph Acc | "
            "chrF++ | BLEU-4 | Len Ratio | Agree Viol |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _bl_row("Overall — `model-v5` baseline", blind["model_v5"]["overall"]),
            _bl_row("Overall — `kNN-MT`", blind["knn_mt"]["overall"]),
            _bl_row(
                "Tier 1 (`strict_unseen_bitext`) — `model-v5`",
                blind["model_v5"]["by_tier"][TIER_STRICT_BITEXT],
            ),
            _bl_row(
                "Tier 1 (`strict_unseen_bitext`) — `kNN-MT`",
                blind["knn_mt"]["by_tier"][TIER_STRICT_BITEXT],
            ),
            _bl_row(
                "Tier 2 (`unseen_v5_seq2seq_lm_bt`) — `model-v5`",
                blind["model_v5"]["by_tier"]["unseen_v5_seq2seq_lm_bt"],
            ),
            _bl_row(
                "Tier 2 (`unseen_v5_seq2seq_lm_bt`) — `kNN-MT`",
                blind["knn_mt"]["by_tier"]["unseen_v5_seq2seq_lm_bt"],
            ),
            "",
            "## 4. Complementary Oracle Recall (Wave 2 Candidate Pooling Value)",
            "",
            "### NT Holdout (41 verses vs `traces_nt_holdout.jsonl`)",
            f"- Gold content lemmas: **{comp_ho['gold_content_lemmas']}**",
            (
                f"- Missed by `model-v5` top-1: **{comp_ho['v5_top1_missed']}** -> "
                "recovered by kNN-MT top-1: "
                f"**{comp_ho['v5_top1_missed_recovered_knn_top1']}**, "
                f"by kNN-MT pool: **{comp_ho['v5_top1_missed_recovered_knn_pool']}** "
                f"({comp_ho['v5_top1_recovery_rate_knn_pool']:.1%})"
            ),
            (
                f"- Missed by `model-v5` **entire oracle pool (`all_stages`)**: "
                f"**{comp_ho['v5_full_oracle_pool_missed']}** -> newly recovered by "
                "kNN-MT pool: "
                f"**{comp_ho['v5_full_oracle_pool_missed_recovered_knn_pool']}** "
                f"({comp_ho['v5_full_oracle_recovery_rate']:.1%})"
            ),
            (
                "- **Union Oracle Ordered Lemma F1** "
                "(`v5_pool` alone -> `v5_pool ∪ knn_pool`): "
                f"**{comp_ho['v5_pool_oracle_ord_f1']:.4f} -> "
                f"{comp_ho['union_v5_plus_knn_oracle_ord_f1']:.4f}** "
                f"(`{comp_ho['union_oracle_gain']:+.4f}`, beats v5 pool on "
                f"{comp_ho['verses_knn_pool_beats_v5_pool']}/41 verses)"
            ),
            (
                f"- Top-1 verse win/tie/loss vs `model-v5`: "
                f"**{comp_ho['verses_knn_top1_wins']}W / "
                f"{comp_ho['verses_knn_top1_ties']}T / "
                f"{comp_ho['verses_knn_top1_losses']}L**"
            ),
            "",
            "### P.Oxy. Convergent Surviving-Only Ink "
            "(23 spans vs `traces_thomas.jsonl`)",
            (
                f"- Default datastore: `v5` top-1 misses "
                f"**{comp_px['v5_top1_missed']}** -> "
                f"recovered top-1: **{comp_px['v5_top1_missed_recovered_knn_top1']}**, "
                f"pool: **{comp_px['v5_top1_missed_recovered_knn_pool']}** "
                f"({comp_px['v5_top1_recovery_rate_knn_pool']:.1%}); "
                f"`v5` full pool misses **{comp_px['v5_full_oracle_pool_missed']}** -> "
                "newly recovered: "
                f"**{comp_px['v5_full_oracle_pool_missed_recovered_knn_pool']}** "
                f"({comp_px['v5_full_oracle_recovery_rate']:.1%})"
            ),
            (
                f"- Strict `exclude_synoptic=True`: `v5` top-1 misses "
                f"**{comp_px_ns['v5_top1_missed']}** -> "
                "recovered top-1: "
                f"**{comp_px_ns['v5_top1_missed_recovered_knn_top1']}**, "
                f"pool: **{comp_px_ns['v5_top1_missed_recovered_knn_pool']}** "
                f"({comp_px_ns['v5_top1_recovery_rate_knn_pool']:.1%}); "
                "`v5` full pool misses "
                f"**{comp_px_ns['v5_full_oracle_pool_missed']}** -> "
                "newly recovered: "
                f"**{comp_px_ns['v5_full_oracle_pool_missed_recovered_knn_pool']}** "
                f"({comp_px_ns['v5_full_oracle_recovery_rate']:.1%})"
            ),
            "",
            "### Fresh Blind Corpus (Overall n=115 & Tier 1 n=46)",
            (
                "- Overall (115): `v5` top-1 misses "
                f"**{comp_bl['overall']['v5_top1_missed']}** -> "
                "recovered top-1: "
                f"**{comp_bl['overall']['v5_top1_missed_recovered_knn_top1']}**, "
                f"pool: **{comp_bl['overall']['v5_top1_missed_recovered_knn_pool']}** "
                f"({comp_bl['overall']['v5_top1_recovery_rate_knn_pool']:.1%}); "
                f"Top-1 W/T/L = **{comp_bl['overall']['wins']}W / "
                f"{comp_bl['overall']['ties']}T / {comp_bl['overall']['losses']}L**"
            ),
            (
                "- Tier 1 (`strict_unseen_bitext`, 46): `v5` top-1 misses "
                f"**{bl_t1['v5_top1_missed']}** -> "
                f"recovered top-1: **{bl_t1['v5_top1_missed_recovered_knn_top1']}**, "
                f"pool: **{bl_t1['v5_top1_missed_recovered_knn_pool']}** "
                f"({bl_t1['v5_top1_recovery_rate_knn_pool']:.1%}); "
                f"Top-1 W/T/L = **{bl_t1['wins']}W / "
                f"{bl_t1['ties']}T / {bl_t1['losses']}L**"
            ),
            "",
            "## 5. Sample Concrete Wins & Losses",
            "",
            "### NT Holdout Top Wins",
            "",
        ]
    )
    for w in comp_ho.get("top_wins", [])[:5]:
        lines.append(
            f"- **`{w['unit_id']}`** (`{w['v5_f1']:.3f} -> {w['knn_f1']:.3f}`, "
            f"`{w['delta_ord_f1']:+.3f}`): gold=`{w['gold']}` | "
            f"v5=`{w['v5']}` | knn=`{w['knn']}`"
        )
    lines.extend(["", "### NT Holdout Top Losses", ""])
    for lo in comp_ho.get("top_losses", [])[:5]:
        lines.append(
            f"- **`{lo['unit_id']}`** (`{lo['v5_f1']:.3f} -> {lo['knn_f1']:.3f}`, "
            f"`{lo['delta_ord_f1']:+.3f}`): gold=`{lo['gold']}` | "
            f"v5=`{lo['v5']}` | knn=`{lo['knn']}`"
        )
    lines.extend(["", "### Fresh Blind Corpus Top Wins", ""])
    for w in comp_bl["overall"].get("top_wins", [])[:5]:
        lines.append(
            f"- **`{w['unit_id']}`** ({w['tier']}, "
            f"`{w['v5_f1']:.3f} -> {w['knn_f1']:.3f}`, "
            f"`{w['delta_ord_f1']:+.3f}`): gold=`{w['gold']}` | "
            f"v5=`{w['v5']}` | knn=`{w['knn']}`"
        )
    lines.extend(["", "### Fresh Blind Corpus Top Losses", ""])
    for lo in comp_bl["overall"].get("top_losses", [])[:5]:
        lines.append(
            f"- **`{lo['unit_id']}`** ({lo['tier']}, "
            f"`{lo['v5_f1']:.3f} -> {lo['knn_f1']:.3f}`, "
            f"`{lo['delta_ord_f1']:+.3f}`): gold=`{lo['gold']}` | "
            f"v5=`{lo['v5']}` | knn=`{lo['knn']}`"
        )
    lines.append("")
    return "\n".join(lines)


def run_knn_mt_experiment(
    *,
    repo_root: Path,
    out_dir: Path,
    device: str = "auto",
    rebuild_datastore: bool = False,
    beam_size: int | None = None,
) -> dict[str, Any]:
    """Run full Wave 1D datastore build, NT dev tuning, and 4-split evaluation."""
    t_total = time.perf_counter()
    root = repo_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v5_dir = root / MODEL_V5_REL
    v1_dir = root / "data/mappings/model-v1"
    oracle_dir = root / ORACLE_DIR_REL
    blind_path = root / DEFAULT_BLIND_CORPUS_REL
    dev = resolve_safe_torch_device(device)

    # 1. Load or build fp16 datastore + benchmark latency
    ds_path = out_dir / "datastore_v5_fp16.npz"
    if ds_path.is_file() and not rebuild_datastore:
        print(f"[knn_mt] Loading cached datastore from {ds_path}", flush=True)
        datastore = KnnDatastore.load(ds_path)
    else:
        datastore = build_v5_datastore(
            repo_root=root,
            model_dir=v5_dir,
            blind_corpus_path=blind_path,
            exclude_synoptic_thomas=False,
            include_ot=True,
            device=str(dev),
            verbose=True,
        )
        datastore.save(ds_path)
    datastore.prepare_search_device(dev)
    disk_mb = round(ds_path.stat().st_size / (1024 * 1024), 2)

    q_bench = torch.randn(16, datastore.d_model, device=dev)
    _ = datastore.search(q_bench, k=16, temperature=0.05, domain_bonus_nt=0.03)
    t_b0 = time.perf_counter()
    for _ in range(15):
        _ = datastore.search(q_bench, k=16, temperature=0.05, domain_bonus_nt=0.03)
    t_b1 = time.perf_counter()
    for _ in range(15):
        _ = datastore.search(q_bench, k=16, temperature=0.05, nt_only=True)
    t_b2 = time.perf_counter()
    lat_nt_ot_ms = round(((t_b1 - t_b0) / 15.0) * 1000.0, 2)
    lat_nt_only_ms = round(((t_b2 - t_b1) / 15.0) * 1000.0, 2)
    print(
        f"[knn_mt] Datastore ready: {len(datastore):,} keys ({disk_mb:.1f} MB), "
        f"B=16 search NT+OT={lat_nt_ot_ms:.2f}ms, NT-only={lat_nt_only_ms:.2f}ms",
        flush=True,
    )

    # 2. Load model-v5 base decoder & evaluation datasets
    base_decoder = NeuralKoineDecoder.from_model_dir(
        v5_dir,
        v1_model_dir=v1_dir if v1_dir.is_dir() else None,
        device=str(dev),
        enable_s4=False,
    )
    if beam_size is not None:
        base_decoder.weights = base_decoder.weights.model_copy(
            update={"beam_size": beam_size}
        )
    eff_beam = int(base_decoder.weights.beam_size)
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)

    nt_dev_pairs = _load_nt_split_pairs(root, coptic_analyzer, PassageRole.DEV)
    nt_holdout_pairs = _load_nt_split_pairs(root, coptic_analyzer, PassageRole.HOLDOUT)
    thomas_corpus = load_thomas_corpus(resolve_thomas_path(root))
    thomas_units = list(thomas_corpus.units)
    clause_map = FragmentClauseMap.model_validate(
        json.loads(
            (root / "data/evidence/fragment-clause-map.json").read_text(
                encoding="utf-8"
            )
        )
    )
    poxy_unit_ids = sorted({sp.unit_id for sp in clause_map.spans})
    poxy_units = [u for u in thomas_units if u.unit_id in set(poxy_unit_ids)]
    blind_dataset = BlindCorpusDataset.model_validate_json(
        blind_path.read_text(encoding="utf-8")
    )

    shared_critic = KoineAgreementCritic(
        base_decoder.inflector,
        base_decoder.paradigm_inflector,
        contract_participles=True,
        extended_predicates=True,
    )

    # 3. Compute (or load cached) exact post-Wave-0 model-v5 baselines at same beam
    def _get_or_compute_v5_split(
        cache_name: str, units: Sequence[CopticUnit]
    ) -> dict[str, GeneratedUnit]:
        cp = out_dir / f".cache_v5_{cache_name}_b{eff_beam}.json"
        loaded = _load_generated_cache(cp)
        if loaded is not None and len(loaded) == len(units):
            print(f"[knn_mt] Loaded cached model-v5 baseline: {cp.name}", flush=True)
            return loaded
        print(
            f"[knn_mt] Computing model-v5 baseline ({cache_name}, n={len(units)}, "
            f"beam={eff_beam})...",
            flush=True,
        )
        t0 = time.perf_counter()
        out = {u.unit_id: base_decoder.decode_unit(u) for u in units}
        _save_generated_cache(out, cp)
        print(
            f"[knn_mt]   done {cache_name} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        return out

    v5_dev_gen = _get_or_compute_v5_split("nt_dev", [c for c, _ in nt_dev_pairs])
    v5_dev_metrics = _evaluate_nt_pairs(nt_dev_pairs, v5_dev_gen).model_dump()
    print(
        f"[knn_mt] Baseline model-v5 NT dev (51): "
        f"ord_lem_f1={v5_dev_metrics['ordered_content_lemma_f1']:.4f}, "
        f"ord_surf_f1={v5_dev_metrics['ordered_inflected_surface_f1']:.4f}, "
        f"chrf++={v5_dev_metrics['chrf_pp']:.4f}",
        flush=True,
    )

    # 4. Hyperparameter sweep strictly on NT Dev (51 verses), cached incrementally
    sweep_cache_p = out_dir / f".cache_dev_sweep_b{eff_beam}.json"
    cached_sweep: dict[str, dict[str, Any]] = {}
    if sweep_cache_p.is_file():
        cached_sweep = json.loads(sweep_cache_p.read_text(encoding="utf-8"))

    sweep_rows: list[dict[str, Any]] = [
        {
            "name": "baseline_v5",
            "config": KnnDecodeConfig(mode="fixed", lambda_fixed=0.0).model_dump(),
            "metrics": v5_dev_metrics,
            "knn_stats": {},
            "elapsed_seconds": 0.0,
        }
    ]
    dev_units_only = [c for c, _ in nt_dev_pairs]
    for cfg_name, cfg in _dev_sweep_grid(eff_beam):
        if (
            cfg_name in cached_sweep
            and cached_sweep[cfg_name].get("config") == cfg.model_dump()
        ):
            row = cached_sweep[cfg_name]
            print(
                f"[knn_mt] [cached] {cfg_name}: "
                f"ord_lem_f1={row['metrics']['ordered_content_lemma_f1']:.4f}, "
                f"ord_surf_f1={row['metrics']['ordered_inflected_surface_f1']:.4f}, "
                f"chrf++={row['metrics']['chrf_pp']:.4f}",
                flush=True,
            )
            sweep_rows.append(row)
            continue

        dec_cand = KnnKoineDecoder(
            base_decoder=base_decoder,
            datastore=datastore,
            knn_config=cfg,
        )
        gen_map, _tr, st_dict, dt = _decode_units_with_knn(
            dec_cand, dev_units_only, collect_traces=False
        )
        m_dict = _evaluate_nt_pairs(nt_dev_pairs, gen_map).model_dump()
        row = {
            "name": cfg_name,
            "config": cfg.model_dump(),
            "metrics": m_dict,
            "knn_stats": st_dict,
            "elapsed_seconds": dt,
        }
        sweep_rows.append(row)
        cached_sweep[cfg_name] = row
        sweep_cache_p.write_text(
            json.dumps(cached_sweep, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[knn_mt] {cfg_name} ({dt:.1f}s): "
            f"ord_lem_f1={m_dict['ordered_content_lemma_f1']:.4f}, "
            f"ord_surf_f1={m_dict['ordered_inflected_surface_f1']:.4f}, "
            f"chrf++={m_dict['chrf_pp']:.4f}, "
            f"mean_lam={st_dict['mean_lambda']:.3f}, "
            f"top1_chg={st_dict['top1_change_rate'] * 100:.1f}%",
            flush=True,
        )

    # Select best kNN config strictly on NT Dev (excluding baseline_v5)
    knn_only_rows = [r for r in sweep_rows if r["name"] != "baseline_v5"]
    best_row = max(knn_only_rows, key=lambda r: _dev_objective(r["metrics"]))
    best_name = str(best_row["name"])
    best_cfg = KnnDecodeConfig.model_validate(best_row["config"])
    print(
        f"[knn_mt] Selected best NT-dev config: {best_name} "
        f"(ord_lem_f1={best_row['metrics']['ordered_content_lemma_f1']:.4f}, "
        f"ord_surf_f1={best_row['metrics']['ordered_inflected_surface_f1']:.4f})",
        flush=True,
    )

    # Unconstrained beam sanity check on NT dev (baseline vs best adaptive params)
    unc_cache_p = out_dir / f".cache_dev_unconstrained_b{eff_beam}.json"
    if unc_cache_p.is_file():
        unc_comp = json.loads(unc_cache_p.read_text(encoding="utf-8"))
    else:
        print("[knn_mt] Running unconstrained NT-dev sanity check...", flush=True)
        unc_base_cfg = KnnDecodeConfig(
            mode="fixed",
            lambda_fixed=0.0,
            use_constrained_beam=False,
            use_coverage_repair=False,
            beam_size=eff_beam,
        )
        unc_knn_cfg = best_cfg.model_copy(
            update={"use_constrained_beam": False, "use_coverage_repair": False}
        )
        dec_ub = KnnKoineDecoder(
            base_decoder=base_decoder, datastore=datastore, knn_config=unc_base_cfg
        )
        ub_gen, _, _, _ = _decode_units_with_knn(
            dec_ub, dev_units_only, collect_traces=False
        )
        dec_uk = KnnKoineDecoder(
            base_decoder=base_decoder, datastore=datastore, knn_config=unc_knn_cfg
        )
        uk_gen, _, uk_stats, _ = _decode_units_with_knn(
            dec_uk, dev_units_only, collect_traces=False
        )
        unc_comp = {
            "baseline": _evaluate_nt_pairs(nt_dev_pairs, ub_gen).model_dump(),
            "knn_mt": _evaluate_nt_pairs(nt_dev_pairs, uk_gen).model_dump(),
            "knn_stats": uk_stats,
        }
        unc_cache_p.write_text(
            json.dumps(unc_comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # 5. Evaluate best dev config + model-v5 baseline across ALL FOUR SPLITS
    best_decoder = KnnKoineDecoder(
        base_decoder=base_decoder,
        datastore=datastore,
        knn_config=best_cfg,
    )

    # 5a. NT Dev (51) with full traces exported
    print("[knn_mt] Exporting NT Dev (51) kNN-MT candidates...", flush=True)
    knn_dev_gen, knn_dev_traces, knn_dev_stats, _ = _decode_units_with_knn(
        best_decoder, dev_units_only, collect_traces=True
    )
    write_chunk_traces_jsonl(knn_dev_traces, out_dir / "candidates_nt_dev.jsonl")
    knn_dev_metrics = _evaluate_nt_pairs(nt_dev_pairs, knn_dev_gen).model_dump()

    # 5b. NT Holdout (41)
    v5_holdout_gen = _get_or_compute_v5_split(
        "nt_holdout", [c for c, _ in nt_holdout_pairs]
    )
    print("[knn_mt] Decoding NT Holdout (41) with best kNN-MT config...", flush=True)
    knn_ho_gen, knn_ho_traces, knn_ho_stats, _ = _decode_units_with_knn(
        best_decoder, [c for c, _ in nt_holdout_pairs], collect_traces=True
    )
    write_chunk_traces_jsonl(knn_ho_traces, out_dir / "candidates_nt_holdout.jsonl")
    v5_ho_metrics = _evaluate_nt_pairs(nt_holdout_pairs, v5_holdout_gen).model_dump()
    knn_ho_metrics = _evaluate_nt_pairs(nt_holdout_pairs, knn_ho_gen).model_dump()
    print(
        f"[knn_mt] NT Holdout (41): v5={v5_ho_metrics['ordered_content_lemma_f1']:.4f} "
        f"vs knn={knn_ho_metrics['ordered_content_lemma_f1']:.4f} "
        f"(surf {v5_ho_metrics['ordered_inflected_surface_f1']:.4f} -> "
        f"{knn_ho_metrics['ordered_inflected_surface_f1']:.4f})",
        flush=True,
    )

    # 5c. P.Oxy. (20 units / 29 spans) + all 115 Thomas sayings
    v5_poxy_gen = _get_or_compute_v5_split("poxy_20", poxy_units)
    print(
        "[knn_mt] Decoding Dilley Thomas (115 sayings) with default datastore...",
        flush=True,
    )
    knn_thomas_gen, knn_thomas_traces, knn_thomas_stats, _ = _decode_units_with_knn(
        best_decoder,
        thomas_units,
        collect_traces=True,
        progress_label="thomas_115",
    )
    write_chunk_traces_jsonl(knn_thomas_traces, out_dir / "candidates_thomas.jsonl")

    print(
        "[knn_mt] Decoding P.Oxy. (20 units) with strict exclude_synoptic=True...",
        flush=True,
    )
    nosyn_cfg = best_cfg.model_copy(update={"exclude_synoptic": True})
    nosyn_decoder = KnnKoineDecoder(
        base_decoder=base_decoder,
        datastore=datastore,
        knn_config=nosyn_cfg,
    )
    knn_poxy_nosyn_gen, knn_poxy_nosyn_traces, knn_nosyn_stats, _ = (
        _decode_units_with_knn(nosyn_decoder, poxy_units, collect_traces=True)
    )

    poxy_v5_metrics, _ = _eval_poxy_map(root, v5_poxy_gen)
    poxy_knn_def_metrics, _ = _eval_poxy_map(root, knn_thomas_gen)
    poxy_knn_nosyn_metrics, _ = _eval_poxy_map(root, knn_poxy_nosyn_gen)
    px_k = "surviving_only_ordered_content_lemma_f1"
    print(
        "[knn_mt] P.Oxy. Convergent Ord F1: "
        f"v5={poxy_v5_metrics['convergent'][px_k]:.4f}, "
        f"knn_def={poxy_knn_def_metrics['convergent'][px_k]:.4f}, "
        f"knn_nosyn={poxy_knn_nosyn_metrics['convergent'][px_k]:.4f}",
        flush=True,
    )

    # 5d. Wave 1B Fresh Blind Corpus (n=115, Tier 1 n=46 & Overall n=115)
    blind_coptic_units = [it.coptic_unit for it in blind_dataset.items]
    v5_blind_gen = _get_or_compute_v5_split("blind_115", blind_coptic_units)
    print(
        "[knn_mt] Decoding Fresh Blind Corpus (115 verses) with best kNN-MT config...",
        flush=True,
    )
    knn_blind_gen, knn_blind_traces, knn_blind_stats, _ = _decode_units_with_knn(
        best_decoder,
        blind_coptic_units,
        collect_traces=True,
        progress_label="blind_115",
    )
    write_chunk_traces_jsonl(knn_blind_traces, out_dir / "candidates_blind.jsonl")

    blind_v5_metrics = _eval_blind_map(
        blind_dataset,
        v5_blind_gen,
        analyzer=base_decoder.inflector,
        critic=shared_critic,
    )
    blind_knn_metrics = _eval_blind_map(
        blind_dataset,
        knn_blind_gen,
        analyzer=base_decoder.inflector,
        critic=shared_critic,
    )
    bl_v5_t1 = blind_v5_metrics["by_tier"][TIER_STRICT_BITEXT]
    bl_kn_t1 = blind_knn_metrics["by_tier"][TIER_STRICT_BITEXT]
    print(
        "[knn_mt] Fresh Blind Corpus Ord F1: "
        f"Overall v5={blind_v5_metrics['overall']['ordered_content_lemma_f1']:.4f} "
        f"vs knn={blind_knn_metrics['overall']['ordered_content_lemma_f1']:.4f} | "
        f"Tier 1 (n=46) v5={bl_v5_t1['ordered_content_lemma_f1']:.4f} "
        f"vs knn={bl_kn_t1['ordered_content_lemma_f1']:.4f}",
        flush=True,
    )

    # 6. Complementary Oracle Recall vs Wave 1A oracle traces
    v5_ho_oracle_traces = (
        load_unit_traces_jsonl(oracle_dir / "traces_nt_holdout.jsonl")
        if (oracle_dir / "traces_nt_holdout.jsonl").is_file()
        else []
    )
    v5_thomas_oracle_traces = (
        load_unit_traces_jsonl(oracle_dir / "traces_thomas.jsonl")
        if (oracle_dir / "traces_thomas.jsonl").is_file()
        else []
    )
    comp_ho = _compute_complementary_nt(
        pairs=nt_holdout_pairs,
        v5_by_id=v5_holdout_gen,
        knn_by_id=knn_ho_gen,
        v5_traces=v5_ho_oracle_traces,
        knn_traces=knn_ho_traces,
        inflector=base_decoder.inflector,
    )
    comp_px_def = _compute_complementary_poxy(
        repo_root=root,
        v5_thomas=v5_poxy_gen,
        knn_thomas=knn_thomas_gen,
        v5_traces=v5_thomas_oracle_traces,
        knn_traces=knn_thomas_traces,
        inflector=base_decoder.inflector,
    )
    comp_px_nosyn = _compute_complementary_poxy(
        repo_root=root,
        v5_thomas=v5_poxy_gen,
        knn_thomas=knn_poxy_nosyn_gen,
        v5_traces=v5_thomas_oracle_traces,
        knn_traces=knn_poxy_nosyn_traces,
        inflector=base_decoder.inflector,
    )
    comp_blind = _compute_complementary_blind(
        dataset=blind_dataset,
        v5_by_id=v5_blind_gen,
        knn_by_id=knn_blind_gen,
        knn_traces=knn_blind_traces,
        analyzer=base_decoder.inflector,
    )

    summary: dict[str, Any] = {
        "device": str(dev),
        "beam_size": eff_beam,
        "datastore": {
            "path": str(ds_path),
            "disk_size_mb": disk_mb,
            "latency_nt_ot_ms": lat_nt_ot_ms,
            "latency_nt_only_ms": lat_nt_only_ms,
            "metadata": datastore.metadata.model_dump(mode="json"),
        },
        "best_dev_config_name": best_name,
        "best_dev_config": best_cfg.model_dump(),
        "dev_sweep": sweep_rows,
        "unconstrained_dev_comparison": unc_comp,
        "nt_dev": {
            "model_v5": v5_dev_metrics,
            "knn_mt": knn_dev_metrics,
            "knn_stats": knn_dev_stats,
        },
        "nt_holdout": {
            "model_v5": v5_ho_metrics,
            "knn_mt": knn_ho_metrics,
            "knn_stats": knn_ho_stats,
        },
        "poxy": {
            "model_v5": poxy_v5_metrics,
            "knn_mt_default": poxy_knn_def_metrics,
            "knn_mt_nosyn": poxy_knn_nosyn_metrics,
            "knn_stats_default": knn_thomas_stats,
            "knn_stats_nosyn": knn_nosyn_stats,
        },
        "blind": {
            "model_v5": blind_v5_metrics,
            "knn_mt": blind_knn_metrics,
            "knn_stats": knn_blind_stats,
        },
        "complementary_nt_holdout": comp_ho,
        "complementary_poxy_default": comp_px_def,
        "complementary_poxy_nosyn": comp_px_nosyn,
        "complementary_blind": comp_blind,
        "elapsed_seconds": round(time.perf_counter() - t_total, 1),
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        _format_report_md(summary),
        encoding="utf-8",
    )
    print(
        f"[knn_mt] Complete! Wrote report & summary to {out_dir} "
        f"in {summary['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build kNN-MT datastore, tune on NT dev, and evaluate 4 splits."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR_REL,
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rebuild-datastore", action="store_true")
    parser.add_argument("--beam-size", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = (
        args.out_dir if args.out_dir.is_absolute() else args.repo_root / args.out_dir
    )
    run_knn_mt_experiment(
        repo_root=args.repo_root,
        out_dir=out_dir,
        device=args.device,
        rebuild_datastore=args.rebuild_datastore,
        beam_size=args.beam_size,
    )


if __name__ == "__main__":
    main()
