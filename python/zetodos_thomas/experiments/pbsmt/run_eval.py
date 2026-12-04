# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001
"""CLI evaluation & candidate export runner for the Factored PBSMT prototype.

Strictly separates evaluation (`eval.benchmark`, P.Oxy. fragments, Dilley Thomas)
from phrase extraction (`phrase_extractor.py`) and decoding (`decoder.py`).
All neural rescoring runs strictly on CPU (`device="cpu"`).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from zetodos_thomas.eval.benchmark import (
    CONTENT_POS,
    NtHoldoutMetrics,
    SpanEvalSummary,
    _AttestedGreekLemmatiser,
    _lcs_len,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    evaluate_poxy_fragments_detailed,
    normalize_polytonic_surface,
)
from zetodos_thomas.experiments.pbsmt.decoder import (
    CpuNeuralRescorer,
    FactoredPbsmtDecoder,
    PbsmtHypothesis,
    PbsmtWeights,
    RescoreWeights,
    write_chunk_traces_jsonl,
)
from zetodos_thomas.experiments.pbsmt.phrase_extractor import (
    FactoredPhraseTable,
    coptic_source_tokens,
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
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.corpus import (
    normalize_greek_target,
    split_coptic_unit_for_neural,
)
from zetodos_thomas.neural.decoder_v2 import (
    NeuralKoineDecoder,
    load_analyzer_inflector,
)
from zetodos_thomas.reconstruct.decoder import KoineBeamDecoder
from zetodos_thomas.schemas.candidate_trace import ChunkTrace, ScoredCandidate
from zetodos_thomas.schemas.evidence import FragmentClauseMap
from zetodos_thomas.schemas.generated import (
    GeneratedToken,
    GeneratedUnit,
)
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekMorphFeatures, GreekUnit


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


def _evaluate_nt_pairs(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    generated_by_id: dict[str, GeneratedUnit],
) -> NtHoldoutMetrics:
    """Compute benchmark.py NT metrics over any `(CopticUnit, GreekUnit)` split."""
    from zetodos_thomas.eval.benchmark import _morph_matches

    non_empty = 0
    under_translated = 0
    cl_matched = cl_pred = cl_gold = 0
    cl_ord_matched = 0
    all_matched = all_pred = all_gold = 0
    surf_matched = surf_pred = surf_gold = 0
    surf_ord_matched = 0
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


def _hyp_to_generated_unit(
    c_unit: CopticUnit,
    chunk_hyps: Sequence[PbsmtHypothesis],
    analyzer_inflector: GreekInflector,
) -> GeneratedUnit:
    """Convert selected chunk-level ``PbsmtHypothesis`` list to ``GeneratedUnit``."""
    tokens: list[GeneratedToken] = []
    for hyp in chunk_hyps:
        for tok in hyp.tokens:
            lem = tok.lemma
            mf = tok.morph
            if mf.pos == "UNK":
                parses = analyzer_inflector.analyze_surface(tok.surface)
                if parses and parses[0][1].pos != "UNK":
                    lem, mf = parses[0][0], parses[0][1]
            tokens.append(
                GeneratedToken(
                    seq=len(tokens),
                    surface=tok.surface,
                    lemma=lem,
                    morph=mf,
                    coptic_seqs=list(tok.coptic_seqs),
                    provenance=tok.provenance,
                    confidence=0.5,
                )
            )
    if not tokens:
        tokens = [
            GeneratedToken(
                seq=0,
                surface="καί",
                lemma="καί",
                morph=GreekMorphFeatures(pos="C-"),
                coptic_seqs=[0] if c_unit.morphemes else [],
                provenance="N",
                confidence=0.1,
            )
        ]
    g_txt = normalize_greek_target(" ".join(t.surface for t in tokens))
    return GeneratedUnit(
        unit_id=c_unit.unit_id,
        coptic_source_id=c_unit.source_id,
        coptic_text=c_unit.normalized_text,
        greek_text=g_txt,
        tokens=tokens,
    )


def _measure_phrase_coverage(
    phrase_table: FactoredPhraseTable,
    units: Sequence[CopticUnit],
) -> dict[str, float]:
    """Measure 1-gram and multi-gram (len>=2) phrase table hit rates on ``units``."""
    tok_total = 0
    tok_surf_hit = 0
    tok_any_hit = 0
    tok_multi_covered = 0
    multi_spans_matched = 0

    for u in units:
        stoks = coptic_source_tokens(u.morphemes)
        n = len(stoks)
        tok_total += n
        covered_by_multi = [False] * n
        for i in range(n):
            k1 = (stoks[i].key,)
            if phrase_table.lookup_surface(k1):
                tok_surf_hit += 1
                tok_any_hit += 1
            elif (
                stoks[i].key in phrase_table.word_lex_ef
                or stoks[i].key in phrase_table.ccl_seeds
                or phrase_table.null_logprob(stoks[i].key) is not None
            ):
                tok_any_hit += 1
            for plen in range(2, min(6, n - i + 1)):
                kp = tuple(stoks[j].key for j in range(i, i + plen))
                if phrase_table.lookup_surface(kp):
                    multi_spans_matched += 1
                    for j in range(i, i + plen):
                        covered_by_multi[j] = True
        tok_multi_covered += sum(1 for x in covered_by_multi if x)

    return {
        "total_tokens": float(tok_total),
        "unigram_surface_hit_rate": round(tok_surf_hit / max(tok_total, 1), 4),
        "unigram_any_hit_rate": round(tok_any_hit / max(tok_total, 1), 4),
        "tokens_covered_by_multigram_rate": round(
            tok_multi_covered / max(tok_total, 1), 4
        ),
        "avg_multigram_matches_per_unit": round(
            multi_spans_matched / max(len(units), 1), 2
        ),
    }


def _decode_split_cache(
    decoder: FactoredPbsmtDecoder,
    units: Sequence[CopticUnit],
) -> dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]]:
    """Decode each unit into chunks and cache top-20 raw PBSMT N-best hypotheses."""
    out: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]] = {}
    for u in units:
        chunks = split_coptic_unit_for_neural(
            u,
            max_morphemes=decoder.max_morphemes,
            min_tail_morphemes=decoder.min_tail_morphemes,
            legacy_clause_split=False,
        )
        ch_rows: list[tuple[list[Any], list[PbsmtHypothesis]]] = []
        for ch_ms in chunks:
            nbest = decoder.decode_chunk_nbest(ch_ms)
            ch_rows.append((ch_ms, nbest))
        out[u.unit_id] = ch_rows
    return out


def _rescore_cached_split(
    rescorer: CpuNeuralRescorer,
    cached_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]],
    units: Sequence[CopticUnit],
) -> tuple[
    dict[str, list[list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]]],
    list[ChunkTrace],
]:
    """Run batched CPU neural LM + reverse + critic scoring once over cached N-best."""
    scored_by_uid: dict[
        str, list[list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]]
    ] = {}
    traces: list[ChunkTrace] = []
    for u in units:
        ch_scored_list: list[
            list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]
        ] = []
        for ch_idx, (ch_ms, nbest) in enumerate(cached_nbest[u.unit_id]):
            scored = rescorer.score_candidates(ch_ms, nbest)
            ch_scored_list.append(scored)
            raw_win = nbest[0].text if nbest else ""
            res_win = scored[0][0].text if scored else ""
            cands: list[ScoredCandidate] = [
                ScoredCandidate(
                    text=hyp.text,
                    token_ids=tok_ids,
                    source_generator="pbsmt",
                    stage="pbsmt_rescored",
                    features=feats,
                    total_score=tot_sc,
                )
                for hyp, tok_ids, feats, tot_sc in scored
            ]
            traces.append(
                ChunkTrace(
                    unit_id=u.unit_id,
                    chunk_idx=ch_idx,
                    coptic_seqs=[m.seq for m in ch_ms],
                    coptic_text=" ".join(m.norm for m in ch_ms if m.norm),
                    selected_text=res_win,
                    selected_stage="pbsmt_rescored",
                    stage_winners={
                        "pbsmt_raw": raw_win,
                        "pbsmt_rescored": res_win,
                    },
                    candidates=cands,
                )
            )
        scored_by_uid[u.unit_id] = ch_scored_list
    return scored_by_uid, traces


def _tune_rescore_weights_on_dev(
    dev_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    dev_scored_by_uid: dict[
        str, list[list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]]
    ],
    analyzer_inflector: GreekInflector,
) -> RescoreWeights:
    """Grid-search ``RescoreWeights`` strictly on 51-verse NT DEV split."""
    # Precompute per-candidate LCS stats on NT dev (fast in-memory tuning!)
    # Only tune over single-chunk dev units (NT verses are <= 72 morphemes -> 1 chunk)
    precomp: list[
        tuple[list[tuple[dict[str, float], int, int, int, int]], int, int]
    ] = []
    for c_u, g_u in dev_pairs:
        chunks = dev_scored_by_uid[c_u.unit_id]
        if len(chunks) != 1 or not chunks[0]:
            continue
        g_lems = [
            _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
        ]
        g_surfs = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_u.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        rows: list[tuple[dict[str, float], int, int, int, int]] = []
        for hyp, _ids, feats, _sc in chunks[0]:
            p_lems = [
                _norm_lemma(t.lemma) for t in hyp.tokens if t.morph.pos in CONTENT_POS
            ]
            p_surfs = [
                normalize_polytonic_surface(t.surface)
                for t in hyp.tokens
                if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
            ]
            rows.append(
                (
                    feats,
                    _lcs_len(p_lems, g_lems),
                    len(p_lems),
                    _lcs_len(p_surfs, g_surfs),
                    len(p_surfs),
                )
            )
        precomp.append((rows, len(g_lems), len(g_surfs)))

    best_w = RescoreWeights()
    best_obj = -1.0

    for w_p in (0.20, 0.35, 0.55):
        for w_lm in (0.25, 0.45, 0.70):
            for w_rev in (0.60, 1.00, 1.40):
                for w_ag in (0.35, 0.65):
                    for w_bip in (0.50, 1.00):
                        lm_m = lm_p = lm_g = 0
                        sf_m = sf_p = sf_g = 0
                        for rows, n_gl, n_gs in precomp:
                            best_r = max(
                                rows,
                                key=lambda r: (
                                    w_p * r[0]["pbsmt_norm"]
                                    + w_lm * r[0]["neural_lm"]
                                    + w_rev * r[0]["neural_rev"]
                                    - w_ag * r[0]["agree_pen"]
                                    + 1.20 * r[0]["loan_cov"]
                                    + w_bip * r[0]["bipartite_cov"]
                                    - 0.80 * r[0]["under_len_pen"]
                                    - 1.00 * r[0].get("neg_pen", 0.0)
                                ),
                            )
                            lm_m += best_r[1]
                            lm_p += best_r[2]
                            lm_g += n_gl
                            sf_m += best_r[3]
                            sf_p += best_r[4]
                            sf_g += n_gs
                        lf1 = 2.0 * lm_m / max(lm_p + lm_g, 1)
                        sf1 = 2.0 * sf_m / max(sf_p + sf_g, 1)
                        obj = 0.55 * lf1 + 0.45 * sf1
                        if obj > best_obj:
                            best_obj = obj
                            best_w = RescoreWeights(
                                w_pbsmt=w_p,
                                w_neural_lm=w_lm,
                                w_neural_rev=w_rev,
                                w_agree=w_ag,
                                w_loan=1.20,
                                w_bipartite_cov=w_bip,
                                w_under_len=0.80,
                                w_neg_pen=1.00,
                                len_alpha=0.90,
                            )
    _ = analyzer_inflector
    return best_w


def _apply_weights_to_scored(
    scored_by_uid: dict[
        str, list[list[tuple[PbsmtHypothesis, list[int], dict[str, float], float]]]
    ],
    weights: RescoreWeights,
    units: Sequence[CopticUnit],
    analyzer_inflector: GreekInflector,
) -> tuple[dict[str, GeneratedUnit], list[ChunkTrace]]:
    """Re-sort scored candidates under ``weights`` and emit units + traces."""
    gen_by_id: dict[str, GeneratedUnit] = {}
    traces: list[ChunkTrace] = []
    for u in units:
        ch_winners: list[PbsmtHypothesis] = []
        chunks_orig = split_coptic_unit_for_neural(
            u, max_morphemes=72, min_tail_morphemes=10, legacy_clause_split=False
        )
        for ch_idx, (ch_ms, ch_rows) in enumerate(
            zip(chunks_orig, scored_by_uid[u.unit_id], strict=True)
        ):
            reranked: list[
                tuple[PbsmtHypothesis, list[int], dict[str, float], float]
            ] = []
            for hyp, ids, f, _old in ch_rows:
                sc = (
                    weights.w_pbsmt * f["pbsmt_norm"]
                    + weights.w_neural_lm * f["neural_lm"]
                    + weights.w_neural_rev * f["neural_rev"]
                    - weights.w_agree * f["agree_pen"]
                    + weights.w_loan * f["loan_cov"]
                    + weights.w_bipartite_cov * f["bipartite_cov"]
                    - weights.w_under_len * f["under_len_pen"]
                    - weights.w_neg_pen * f.get("neg_pen", 0.0)
                )
                reranked.append((hyp, ids, f, round(sc, 4)))
            reranked.sort(key=lambda r: (-r[3], -r[0].pbsmt_score, r[0].text))
            raw_best = (
                max(ch_rows, key=lambda r: r[0].pbsmt_score)[0].text if ch_rows else ""
            )
            res_best = reranked[0][0].text if reranked else ""
            if reranked:
                ch_winners.append(reranked[0][0])
            traces.append(
                ChunkTrace(
                    unit_id=u.unit_id,
                    chunk_idx=ch_idx,
                    coptic_seqs=[m.seq for m in ch_ms],
                    coptic_text=" ".join(m.norm for m in ch_ms if m.norm),
                    selected_text=res_best,
                    selected_stage="pbsmt_rescored",
                    stage_winners={
                        "pbsmt_raw": raw_best,
                        "pbsmt_rescored": res_best,
                    },
                    candidates=[
                        ScoredCandidate(
                            text=h.text,
                            token_ids=ids,
                            source_generator="pbsmt",
                            stage="pbsmt_rescored",
                            features=f,
                            total_score=sc,
                        )
                        for h, ids, f, sc in reranked
                    ],
                )
            )
        gen_by_id[u.unit_id] = _hyp_to_generated_unit(u, ch_winners, analyzer_inflector)
    return gen_by_id, traces


def _select_nt_oracle(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    cached_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]],
    analyzer_inflector: GreekInflector,
) -> dict[str, GeneratedUnit]:
    """Select the oracle-best PBSMT N-best candidate per chunk on NT pairs."""
    oracle_by_id: dict[str, GeneratedUnit] = {}
    for c_u, g_u in pairs:
        g_lems = [
            _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
        ]
        g_surfs = [
            normalize_polytonic_surface(t.normalized or t.surface)
            for t in g_u.tokens
            if t.morph.pos != "X-"
            and normalize_polytonic_surface(t.normalized or t.surface)
        ]
        winners: list[PbsmtHypothesis] = []
        for _ch_ms, nbest in cached_nbest[c_u.unit_id]:
            if not nbest:
                continue

            def _oracle_score(
                h: PbsmtHypothesis,
                gold_l: list[str] = g_lems,
                gold_s: list[str] = g_surfs,
            ) -> tuple[float, float, float]:
                p_l = [
                    _norm_lemma(t.lemma) for t in h.tokens if t.morph.pos in CONTENT_POS
                ]
                p_s = [
                    normalize_polytonic_surface(t.surface)
                    for t in h.tokens
                    if t.morph.pos != "X-" and normalize_polytonic_surface(t.surface)
                ]
                lf1 = 2.0 * _lcs_len(p_l, gold_l) / max(len(p_l) + len(gold_l), 1)
                sf1 = 2.0 * _lcs_len(p_s, gold_s) / max(len(p_s) + len(gold_s), 1)
                return (0.60 * lf1 + 0.40 * sf1, lf1, h.pbsmt_score)

            winners.append(max(nbest, key=_oracle_score))
        oracle_by_id[c_u.unit_id] = _hyp_to_generated_unit(
            c_u, winners, analyzer_inflector
        )
    return oracle_by_id


class _StaticUnitDecoder:
    """Thin DecoderProtocol wrapper over precomputed GeneratedUnit map."""

    def __init__(self, by_id: dict[str, GeneratedUnit]) -> None:
        self._by_id = by_id

    def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
        return self._by_id[unit.unit_id]


def _select_poxy_oracle_units(
    repo_root: Path,
    thomas_units: Sequence[CopticUnit],
    cached_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]],
    analyzer_inflector: GreekInflector,
) -> dict[str, GeneratedUnit]:
    """Select oracle-best PBSMT N-best chunk hypothesis against surviving P.Oxy. ink."""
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

    spans_by_uid: dict[str, list[Any]] = {}
    for sp in clause_map.spans:
        spans_by_uid.setdefault(sp.unit_id, []).append(sp)

    oracle_by_id: dict[str, GeneratedUnit] = {}
    for u in thomas_units:
        ch_rows = cached_nbest[u.unit_id]
        u_spans = spans_by_uid.get(u.unit_id, [])
        if not u_spans:
            winners = [nb[0] for _, nb in ch_rows if nb]
            oracle_by_id[u.unit_id] = _hyp_to_generated_unit(
                u, winners, analyzer_inflector
            )
            continue

        # Collect surviving-only gold content lemmas per span for this unit
        span_gold: list[tuple[set[int], list[str]]] = []
        for sp in u_spans:
            tx = frag_by_id[sp.transcription_id]
            surv_words = tx.words[sp.frag_word_start : sp.frag_word_end]
            g_so: list[str] = []
            for w in surv_words:
                res = lemmatiser.resolve_word(w, surviving_only=True)
                if res is not None and res[1] in CONTENT_POS:
                    g_so.append(_norm_lemma(res[0]))
            span_gold.append((set(range(sp.coptic_start, sp.coptic_end)), g_so))

        winners = []
        for ch_ms, nbest in ch_rows:
            if not nbest:
                continue
            ch_seqs = {m.seq for m in ch_ms}
            rel_spans = [(ss, gl) for ss, gl in span_gold if (ss & ch_seqs) and gl]
            if not rel_spans:
                winners.append(nbest[0])
                continue

            def _poxy_chunk_score(
                h: PbsmtHypothesis,
                spans_local: list[tuple[set[int], list[str]]] = rel_spans,
            ) -> tuple[float, float]:
                matched = pred_n = gold_n = 0
                for seq_set, g_so in spans_local:
                    p_l = [
                        _norm_lemma(t.lemma)
                        for t in h.tokens
                        if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
                    ]
                    matched += _lcs_len(p_l, g_so)
                    pred_n += len(p_l)
                    gold_n += len(g_so)
                f1 = 2.0 * matched / max(pred_n + gold_n, 1)
                return (f1, h.pbsmt_score)

            winners.append(max(nbest, key=_poxy_chunk_score))
        oracle_by_id[u.unit_id] = _hyp_to_generated_unit(u, winners, analyzer_inflector)
    return oracle_by_id


def _compute_complementary_recall_nt(
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
    v1_by_id: dict[str, GeneratedUnit],
    v5_by_id: dict[str, GeneratedUnit],
    pbsmt_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]],
) -> dict[str, Any]:
    """Count gold NT holdout content lemmas missed by v1/v5 recovered in PBSMT."""
    gold_total = 0
    v1_missed_total = 0
    v1_missed_recovered_top1 = 0
    v1_missed_recovered_nbest = 0
    v5_missed_total = 0
    v5_missed_recovered_top1 = 0
    v5_missed_recovered_nbest = 0
    verses_nbest_beats_v5 = 0
    recovered_examples: list[dict[str, Any]] = []

    for c_u, g_u in pairs:
        g_lems = [
            _norm_lemma(t.lemma) for t in g_u.tokens if t.morph.pos in CONTENT_POS
        ]
        g_cnt = Counter(g_lems)
        gold_total += len(g_lems)

        v1_cnt = Counter(
            _norm_lemma(t.lemma)
            for t in v1_by_id[g_u.unit_id].tokens
            if t.morph.pos in CONTENT_POS
        )
        v5_lems = [
            _norm_lemma(t.lemma)
            for t in v5_by_id[g_u.unit_id].tokens
            if t.morph.pos in CONTENT_POS
        ]
        v5_cnt = Counter(v5_lems)

        # Union of content lemmas appearing across all PBSMT N-best hypotheses
        pb_top1_cnt: Counter[str] = Counter()
        pb_nbest_max_cnt: Counter[str] = Counter()
        best_pb_ord_f1 = 0.0
        for _ch_ms, nbest in pbsmt_nbest[c_u.unit_id]:
            if nbest:
                pb_top1_cnt.update(
                    _norm_lemma(t.lemma)
                    for t in nbest[0].tokens
                    if t.morph.pos in CONTENT_POS
                )
            ch_max: Counter[str] = Counter()
            for h in nbest:
                hc = Counter(
                    _norm_lemma(t.lemma) for t in h.tokens if t.morph.pos in CONTENT_POS
                )
                for k, v in hc.items():
                    if v > ch_max[k]:
                        ch_max[k] = v
                p_l = [
                    _norm_lemma(t.lemma) for t in h.tokens if t.morph.pos in CONTENT_POS
                ]
                f1_h = 2.0 * _lcs_len(p_l, g_lems) / max(len(p_l) + len(g_lems), 1)
                if f1_h > best_pb_ord_f1:
                    best_pb_ord_f1 = f1_h
            pb_nbest_max_cnt.update(ch_max)

        v5_ord_f1 = 2.0 * _lcs_len(v5_lems, g_lems) / max(len(v5_lems) + len(g_lems), 1)
        if best_pb_ord_f1 > v5_ord_f1 + 1e-6:
            verses_nbest_beats_v5 += 1

        v5_rec_here: list[str] = []
        for lem, gc in g_cnt.items():
            miss_v1 = max(0, gc - v1_cnt.get(lem, 0))
            if miss_v1 > 0:
                v1_missed_total += miss_v1
                v1_missed_recovered_top1 += min(miss_v1, pb_top1_cnt.get(lem, 0))
                v1_missed_recovered_nbest += min(miss_v1, pb_nbest_max_cnt.get(lem, 0))

            miss_v5 = max(0, gc - v5_cnt.get(lem, 0))
            if miss_v5 > 0:
                v5_missed_total += miss_v5
                v5_missed_recovered_top1 += min(miss_v5, pb_top1_cnt.get(lem, 0))
                rec5 = min(miss_v5, pb_nbest_max_cnt.get(lem, 0))
                v5_missed_recovered_nbest += rec5
                if rec5 > 0:
                    v5_rec_here.append(lem)

        if v5_rec_here and len(recovered_examples) < 12:
            recovered_examples.append(
                {
                    "unit_id": g_u.unit_id,
                    "v5_missed_recovered_by_pbsmt": v5_rec_here,
                    "gold": g_u.normalized_text,
                    "v5": v5_by_id[g_u.unit_id].greek_text,
                    "pbsmt_top1": pbsmt_nbest[c_u.unit_id][0][1][0].text
                    if pbsmt_nbest[c_u.unit_id] and pbsmt_nbest[c_u.unit_id][0][1]
                    else "",
                }
            )

    return {
        "gold_content_lemmas": gold_total,
        "v1_missed_total": v1_missed_total,
        "v1_missed_recovered_pbsmt_top1": v1_missed_recovered_top1,
        "v1_missed_recovered_pbsmt_nbest": v1_missed_recovered_nbest,
        "v1_missed_recovery_rate_nbest": round(
            v1_missed_recovered_nbest / max(v1_missed_total, 1), 4
        ),
        "v5_missed_total": v5_missed_total,
        "v5_missed_recovered_pbsmt_top1": v5_missed_recovered_top1,
        "v5_missed_recovered_pbsmt_nbest": v5_missed_recovered_nbest,
        "v5_missed_recovery_rate_nbest": round(
            v5_missed_recovered_nbest / max(v5_missed_total, 1), 4
        ),
        "verses_where_pbsmt_nbest_beats_v5_ord_f1": verses_nbest_beats_v5,
        "total_verses": len(pairs),
        "sample_recoveries": recovered_examples,
    }


def _compute_complementary_recall_poxy(
    repo_root: Path,
    v1_thomas: dict[str, GeneratedUnit],
    v5_thomas: dict[str, GeneratedUnit],
    pbsmt_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]],
) -> dict[str, Any]:
    """Count surviving P.Oxy. convergent lemmas missed by v1/v5 recovered in PBSMT."""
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

    gold_total = 0
    v1_miss = v1_rec = 0
    v5_miss = v5_rec = 0
    v5_recovered_items: list[tuple[str, str]] = []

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

        v1_cnt = Counter(
            _norm_lemma(t.lemma)
            for t in v1_thomas[sp.unit_id].tokens
            if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
        )
        v5_cnt = Counter(
            _norm_lemma(t.lemma)
            for t in v5_thomas[sp.unit_id].tokens
            if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
        )

        pb_max: Counter[str] = Counter()
        for _ch_ms, nbest in pbsmt_nbest[sp.unit_id]:
            ch_max: Counter[str] = Counter()
            for h in nbest:
                hc = Counter(
                    _norm_lemma(t.lemma)
                    for t in h.tokens
                    if (set(t.coptic_seqs) & seq_set) and t.morph.pos in CONTENT_POS
                )
                for k, v in hc.items():
                    if v > ch_max[k]:
                        ch_max[k] = v
            pb_max.update(ch_max)

        for lem, gc in Counter(g_so).items():
            m1 = max(0, gc - v1_cnt.get(lem, 0))
            if m1 > 0:
                v1_miss += m1
                v1_rec += min(m1, pb_max.get(lem, 0))
            m5 = max(0, gc - v5_cnt.get(lem, 0))
            if m5 > 0:
                v5_miss += m5
                r5 = min(m5, pb_max.get(lem, 0))
                v5_rec += r5
                if r5 > 0:
                    v5_recovered_items.append((sp.span_id, lem))

    return {
        "convergent_surviving_only_gold_lemmas": gold_total,
        "v1_missed_total": v1_miss,
        "v1_missed_recovered_pbsmt_nbest": v1_rec,
        "v1_missed_recovery_rate": round(v1_rec / max(v1_miss, 1), 4),
        "v5_missed_total": v5_miss,
        "v5_missed_recovered_pbsmt_nbest": v5_rec,
        "v5_missed_recovery_rate": round(v5_rec / max(v5_miss, 1), 4),
        "v5_recovered_examples": v5_recovered_items[:20],
    }


def _format_report_md(summary: dict[str, Any]) -> str:
    """Render concise markdown report under ``data/experiments/pbsmt/report.md``."""
    st = summary["phrase_table_stats"]
    cov = summary["coverage"]
    nt_dev = summary["nt_dev"]
    nt_h = summary["nt_holdout"]
    poxy = summary["poxy"]
    comp_nt = summary["complementary_nt_holdout"]
    comp_px = summary["complementary_poxy_convergent"]

    def _nt_row(name: str, m: dict[str, Any]) -> str:
        lr = m.get("content_length_ratio")
        lr_s = f"{lr:.3f}" if lr is not None else "n/a"
        return (
            f"| {name} | {m['ordered_content_lemma_f1']:.4f} | "
            f"{m['content_lemma_f1']:.4f} | "
            f"{m['ordered_inflected_surface_f1']:.4f} | "
            f"{m['morph_accuracy_on_matched_lemmas']:.4f} | "
            f"{m['chrf_pp']:.4f} | {m['bleu_4']:.4f} | "
            f"{lr_s} |"
        )

    def _px_row(name: str, d: dict[str, Any]) -> str:
        cv = d["convergent"]
        ns = d["convergent_non_synoptic"]
        ov = d["overall"]
        lw_rate = (
            cv["loanword_exact_match_rate"]
            if cv["loanword_exact_match_rate"] is not None
            else 0.0
        )
        return (
            f"| {name} | {cv['surviving_only_ordered_content_lemma_f1']:.4f} | "
            f"{cv['surviving_only_ordered_content_lemma_recall']:.4f} | "
            f"{cv['surviving_char_f1_itacism']:.4f} | "
            f"{ns['surviving_only_ordered_content_lemma_f1']:.4f} | "
            f"{ov['surviving_only_ordered_content_lemma_f1']:.4f} | "
            f"{lw_rate:.4f} |"
        )

    nt_tbl_hdr = (
        "| System | Ord Lemma F1 | Bag Lemma F1 | Ord Surf F1 | "
        "Morph Acc | chrF++ | BLEU-4 | Len Ratio |"
    )
    px_tbl_hdr = (
        "| System | Conv Ord F1 | Conv Ord R | Conv Char F1 (Ita) | "
        "Non-Syn Ord F1 | Overall Ord F1 | Loanword Ret. |"
    )
    cov_tbl_hdr = (
        "| Split | Tokens | 1-gram Surface Hit | 1-gram Any Hit | "
        "Covered by ≥2-gram | Avg ≥2-gram Matches/Unit |"
    )

    lines: list[str] = [
        "# Wave 1E: Factored Phrase-Based SMT Prototype Report",
        "",
        "Zero-leakage factored PBSMT prototype built from local `eflomal` "
        "symmetrized alignments on clean NT train (`7,782` verses, 3× weight) "
        "+ clean Sahidic OT × Swete LXX + CCL/DDGLC loanword seeds. Stack "
        "decoding runs on CPU with `model-v1` `KoineNgramLM`, followed by "
        "zero-retrain CPU rescoring using frozen `model-v5` "
        "`koine-lm.safetensors`, `reverse.safetensors`, and "
        "`KoineAgreementCritic`.",
        "",
        "## 1. Factored Phrase Table Statistics & Coverage",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| NT train units (3× weight) | {st['nt_train_units']} |",
        f"| OT × Swete train units (1× weight) | {st['ot_train_units']} |",
        f"| Exclude Synoptic Thomas | {st.get('exclude_synoptic_thomas', False)} |",
        (
            f"| Surface phrase pairs (len 1–5) | {st['surface_phrase_pairs']:,} "
            f"({st['surface_source_phrases']:,} distinct src) |"
        ),
        (
            f"| Factored lemma+morph phrase pairs | {st['factored_phrase_pairs']:,} "
            f"({st['factored_source_phrases']:,} distinct src) |"
        ),
        (
            f"| Factored 1-slot morph templates | {st['morph_template_entries']:,} "
            f"({st['morph_template_patterns']:,} patterns) |"
        ),
        f"| Functional NULL-deletable tokens | {st['null_deletable_tokens']:,} |",
        f"| CCL loanword seed keys | {st['ccl_seed_keys']:,} |",
        "",
        "### Phrase Pairs by Source Length (1–5)",
        "",
        "| Src Len | Surface Pairs | Distinct Surface Src | Factored Pairs |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for k in ("1", "2", "3", "4", "5"):
        lines.append(
            f"| {k} | {st['surface_pairs_by_src_len'].get(k, 0):,} | "
            f"{st['surface_sources_by_src_len'].get(k, 0):,} | "
            f"{st['factored_pairs_by_src_len'].get(k, 0):,} |"
        )
    lines.extend(
        [
            "",
            "### Phrase Table Coverage",
            "",
            cov_tbl_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_name in ("nt_dev", "nt_holdout", "thomas"):
        c = cov[split_name]
        lines.append(
            f"| {split_name} | {int(c['total_tokens'])} | "
            f"{c['unigram_surface_hit_rate']:.4f} | "
            f"{c['unigram_any_hit_rate']:.4f} | "
            f"{c['tokens_covered_by_multigram_rate']:.4f} | "
            f"{c['avg_multigram_matches_per_unit']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. NT Dev (51 verses) & NT Holdout (41 verses) Evaluation",
            "",
            "Rescore weights tuned strictly on NT Dev (51): "
            f"`{json.dumps(summary['rescore_weights'])}`",
            "",
            "### 2a. NT Dev (51 verses)",
            "",
            nt_tbl_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _nt_row("PBSMT raw top-1", nt_dev["pbsmt_raw"]),
            _nt_row("PBSMT + CPU LM/Rev/Critic", nt_dev["pbsmt_rescored"]),
            _nt_row("PBSMT N-best Oracle (top-20)", nt_dev["pbsmt_oracle"]),
            "",
            "### 2b. NT Holdout (41 verses) vs `model-v1` & `model-v5`",
            "",
            nt_tbl_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _nt_row("model-v1 (baseline)", nt_h["model_v1"]),
            _nt_row("model-v5 (baseline)", nt_h["model_v5"]),
            _nt_row("PBSMT raw top-1", nt_h["pbsmt_raw"]),
            _nt_row("PBSMT + CPU LM/Rev/Critic", nt_h["pbsmt_rescored"]),
            _nt_row("PBSMT N-best Oracle (top-20)", nt_h["pbsmt_oracle"]),
            "",
            "## 3. P.Oxy. 1 / 654 / 655 (20 units / 29 spans, Surviving Ink)",
            "",
            px_tbl_hdr,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            _px_row("model-v1 (baseline)", poxy["model_v1"]),
            _px_row("model-v5 (baseline)", poxy["model_v5"]),
            _px_row("PBSMT raw top-1", poxy["pbsmt_raw"]),
            _px_row("PBSMT + CPU LM/Rev/Critic", poxy["pbsmt_rescored"]),
            _px_row("PBSMT N-best Oracle (top-20)", poxy["pbsmt_oracle"]),
            "",
            "## 4. Complementary Recall (Diversity for Wave 2 Candidate Pooling)",
            "",
            "### NT Holdout (41 verses)",
            f"- Gold content lemmas: **{comp_nt['gold_content_lemmas']}**",
            (
                f"- Missed by `model-v1`: **{comp_nt['v1_missed_total']}** -> "
                f"recovered in PBSMT top-1: "
                f"**{comp_nt['v1_missed_recovered_pbsmt_top1']}**, "
                f"in PBSMT top-20 N-best: "
                f"**{comp_nt['v1_missed_recovered_pbsmt_nbest']}** "
                f"({comp_nt['v1_missed_recovery_rate_nbest']:.1%})"
            ),
            (
                f"- Missed by `model-v5`: **{comp_nt['v5_missed_total']}** -> "
                f"recovered in PBSMT top-1: "
                f"**{comp_nt['v5_missed_recovered_pbsmt_top1']}**, "
                f"in PBSMT top-20 N-best: "
                f"**{comp_nt['v5_missed_recovered_pbsmt_nbest']}** "
                f"({comp_nt['v5_missed_recovery_rate_nbest']:.1%})"
            ),
            (
                "- NT Holdout verses where a PBSMT top-20 candidate beats "
                "`model-v5` ordered lemma F1: "
                f"**{comp_nt['verses_where_pbsmt_nbest_beats_v5_ord_f1']} / "
                f"{comp_nt['total_verses']}**"
            ),
            "",
            "### P.Oxy. Convergent Surviving-Only Ink (23 spans)",
            (
                "- Surviving-only gold content lemmas: "
                f"**{comp_px['convergent_surviving_only_gold_lemmas']}**"
            ),
            (
                f"- Missed by `model-v1`: **{comp_px['v1_missed_total']}** -> "
                f"recovered in PBSMT top-20 N-best: "
                f"**{comp_px['v1_missed_recovered_pbsmt_nbest']}** "
                f"({comp_px['v1_missed_recovery_rate']:.1%})"
            ),
            (
                f"- Missed by `model-v5`: **{comp_px['v5_missed_total']}** -> "
                f"recovered in PBSMT top-20 N-best: "
                f"**{comp_px['v5_missed_recovered_pbsmt_nbest']}** "
                f"({comp_px['v5_missed_recovery_rate']:.1%})"
            ),
            "",
            "## 5. Side-by-Side Translation Samples (NT Holdout & P.Oxy.)",
            "",
            (
                "| Unit | Gold / Surviving Ink | `model-v5` | "
                "PBSMT Raw | PBSMT + CPU Rescored |"
            ),
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary.get("samples", []):
        g = str(row["gold"]).replace("|", "/")
        v5 = str(row["v5"]).replace("|", "/")
        raw = str(row["pbsmt_raw"]).replace("|", "/")
        res = str(row["pbsmt_rescored"]).replace("|", "/")
        lines.append(f"| `{row['id']}` | {g} | {v5} | {raw} | {res} |")
    lines.append("")
    return "\n".join(lines)


def run_pbsmt_experiment(
    *,
    repo_root: Path,
    out_dir: Path,
    rebuild_table: bool = False,
    exclude_synoptic_thomas: bool = False,
    beam_size: int = 32,
    nbest_size: int = 20,
) -> dict[str, Any]:
    """Run PBSMT extraction, CPU decoding/rescoring, evaluation, and JSONL export."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_dir = repo_root / "data/mappings/model-v1"
    v5_dir = repo_root / "data/mappings/model-v5"
    downloads_dir = repo_root / "data/downloads"
    split_path = resolve_nt_split_path(repo_root)

    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    analyzer_inf = load_analyzer_inflector(v5_dir)
    paradigm_inf = GreekInflector.load_shards(v5_dir)
    analyzer_inf.engine_generation = "v5"
    paradigm_inf.engine_generation = "v5"
    ccl_lex = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")

    table_path = out_dir / (
        "phrase_table_nosyn.json.gz"
        if exclude_synoptic_thomas
        else "phrase_table.json.gz"
    )
    if table_path.is_file() and not rebuild_table:
        print(f"[pbsmt] Loading cached phrase table from {table_path}")
        phrase_table = FactoredPhraseTable.load(table_path)
    else:
        print(
            "[pbsmt] Extracting FactoredPhraseTable via local eflomal "
            f"(exclude_synoptic_thomas={exclude_synoptic_thomas})..."
        )
        t_ext = time.perf_counter()
        phrase_table = FactoredPhraseTable.build_full(
            downloads_dir=downloads_dir,
            split_path=split_path,
            coptic_analyzer=coptic_analyzer,
            analyzer_inflector=analyzer_inf,
            paradigm_inflector=paradigm_inf,
            ccl_lexicon=ccl_lex,
            nt_weight=3.0,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
            repo_root=repo_root,
        )
        phrase_table.save(table_path)
        elapsed_ext = time.perf_counter() - t_ext
        print(
            f"[pbsmt] Extracted & saved {table_path} in {elapsed_ext:.1f}s "
            f"(surface pairs={phrase_table.stats['surface_phrase_pairs']:,}, "
            f"factored pairs={phrase_table.stats['factored_phrase_pairs']:,}, "
            f"templates={phrase_table.stats['morph_template_entries']:,})"
        )

    # Load evaluation splits
    nt_dev_pairs = _load_nt_split_pairs(repo_root, coptic_analyzer, PassageRole.DEV)
    nt_holdout_pairs = _load_nt_split_pairs(
        repo_root, coptic_analyzer, PassageRole.HOLDOUT
    )
    thomas_corpus = load_thomas_corpus(resolve_thomas_path(repo_root))
    thomas_units = list(thomas_corpus.units)

    cov_stats = {
        "nt_dev": _measure_phrase_coverage(phrase_table, [c for c, _ in nt_dev_pairs]),
        "nt_holdout": _measure_phrase_coverage(
            phrase_table, [c for c, _ in nt_holdout_pairs]
        ),
        "thomas": _measure_phrase_coverage(phrase_table, thomas_units),
    }
    print(f"[pbsmt] Coverage: {json.dumps(cov_stats)}")

    # Build PBSMT decoder + CPU-only neural rescorer
    # Calibrate w_word strictly on NT dev (51) so length ratio & F1 stay balanced.
    pbsmt_w = PbsmtWeights(beam_size=beam_size, nbest_size=nbest_size)
    decoder = FactoredPbsmtDecoder.from_model_dirs(
        phrase_table=phrase_table,
        model_v1_dir=v1_dir,
        model_v5_dir=v5_dir,
        weights=pbsmt_w,
        load_neural_rescorer=True,
    )
    assert decoder.rescorer is not None

    print("[pbsmt] Calibrating PBSMT w_word strictly on NT dev (51)...")
    best_ww = pbsmt_w.w_word
    best_dev_obj = -1.0
    dev_nbest: dict[str, list[tuple[list[Any], list[PbsmtHypothesis]]]] = {}
    for cand_ww in (0.90, 1.30, 1.70):
        decoder.weights = PbsmtWeights(
            w_word=cand_ww,
            beam_size=beam_size,
            nbest_size=nbest_size,
        )
        cand_dev = _decode_split_cache(decoder, [c for c, _ in nt_dev_pairs])
        cand_raw = {
            c.unit_id: _hyp_to_generated_unit(
                c, [nb[0] for _, nb in cand_dev[c.unit_id] if nb], analyzer_inf
            )
            for c, _ in nt_dev_pairs
        }
        m_dev = _evaluate_nt_pairs(nt_dev_pairs, cand_raw)
        obj = (
            0.60 * m_dev.ordered_content_lemma_f1
            + 0.40 * m_dev.ordered_inflected_surface_f1
        )
        print(
            f"[pbsmt]   w_word={cand_ww:.2f} -> NT dev "
            f"ord_lem_f1={m_dev.ordered_content_lemma_f1:.4f}, "
            f"ord_surf_f1={m_dev.ordered_inflected_surface_f1:.4f}, "
            f"len_ratio={m_dev.content_length_ratio:.3f}"
        )
        if obj > best_dev_obj:
            best_dev_obj = obj
            best_ww = cand_ww
            dev_nbest = cand_dev
    pbsmt_w = PbsmtWeights(w_word=best_ww, beam_size=beam_size, nbest_size=nbest_size)
    decoder.weights = pbsmt_w

    # Decode NT holdout (41) and Thomas (115) -> top-20 N-best
    t_dec = time.perf_counter()
    print(f"[pbsmt] Stack-decoding NT holdout (41) with w_word={best_ww:.2f}...")
    holdout_nbest = _decode_split_cache(decoder, [c for c, _ in nt_holdout_pairs])
    print("[pbsmt] Stack-decoding Dilley Thomas (115 sayings)...")
    thomas_nbest = _decode_split_cache(decoder, thomas_units)
    elapsed_dec = time.perf_counter() - t_dec
    print(f"[pbsmt] Holdout+Thomas decoding finished in {elapsed_dec:.1f}s")

    # CPU neural LM + reverse + agreement scoring (batched on CPU)
    t_res = time.perf_counter()
    print("[pbsmt] Running CPU neural LM + reverse + critic scoring on NT dev...")
    dev_scored, _ = _rescore_cached_split(
        decoder.rescorer, dev_nbest, [c for c, _ in nt_dev_pairs]
    )
    print("[pbsmt] Tuning rescore weights strictly on NT dev (51)...")
    best_rw = _tune_rescore_weights_on_dev(nt_dev_pairs, dev_scored, analyzer_inf)
    decoder.rescorer.weights = best_rw
    print(f"[pbsmt] Tuned RescoreWeights: {best_rw.to_dict()}")

    print("[pbsmt] Running CPU neural LM + reverse + critic scoring on NT holdout...")
    holdout_scored, _ = _rescore_cached_split(
        decoder.rescorer, holdout_nbest, [c for c, _ in nt_holdout_pairs]
    )
    print("[pbsmt] Running CPU neural LM + reverse + critic scoring on Thomas (115)...")
    thomas_scored, _ = _rescore_cached_split(
        decoder.rescorer, thomas_nbest, thomas_units
    )
    print(
        f"[pbsmt] CPU neural rescoring finished in {time.perf_counter() - t_res:.1f}s"
    )

    # Apply tuned weights and export ChunkTrace JSONL files for Wave 2 pooling
    dev_res_gen, dev_traces = _apply_weights_to_scored(
        dev_scored, best_rw, [c for c, _ in nt_dev_pairs], analyzer_inf
    )
    holdout_res_gen, holdout_traces = _apply_weights_to_scored(
        holdout_scored, best_rw, [c for c, _ in nt_holdout_pairs], analyzer_inf
    )
    thomas_res_gen, thomas_traces = _apply_weights_to_scored(
        thomas_scored, best_rw, thomas_units, analyzer_inf
    )

    write_chunk_traces_jsonl(dev_traces, out_dir / "candidates_nt_dev.jsonl")
    write_chunk_traces_jsonl(holdout_traces, out_dir / "candidates_nt_holdout.jsonl")
    write_chunk_traces_jsonl(thomas_traces, out_dir / "candidates_thomas.jsonl")
    print(
        f"[pbsmt] Exported JSONL traces: dev={len(dev_traces)} chunks, "
        f"holdout={len(holdout_traces)} chunks, thomas={len(thomas_traces)} chunks"
    )

    # Build raw top-1 and oracle GeneratedUnit maps
    dev_raw_gen = {
        c.unit_id: _hyp_to_generated_unit(
            c, [nb[0] for _, nb in dev_nbest[c.unit_id] if nb], analyzer_inf
        )
        for c, _ in nt_dev_pairs
    }
    holdout_raw_gen = {
        c.unit_id: _hyp_to_generated_unit(
            c, [nb[0] for _, nb in holdout_nbest[c.unit_id] if nb], analyzer_inf
        )
        for c, _ in nt_holdout_pairs
    }
    thomas_raw_gen = {
        u.unit_id: _hyp_to_generated_unit(
            u, [nb[0] for _, nb in thomas_nbest[u.unit_id] if nb], analyzer_inf
        )
        for u in thomas_units
    }
    dev_oracle_gen = _select_nt_oracle(nt_dev_pairs, dev_nbest, analyzer_inf)
    holdout_oracle_gen = _select_nt_oracle(
        nt_holdout_pairs, holdout_nbest, analyzer_inf
    )
    thomas_oracle_gen = _select_poxy_oracle_units(
        repo_root, thomas_units, thomas_nbest, analyzer_inf
    )

    # Evaluate NT dev (51)
    nt_dev_metrics = {
        "pbsmt_raw": _evaluate_nt_pairs(nt_dev_pairs, dev_raw_gen).model_dump(),
        "pbsmt_rescored": _evaluate_nt_pairs(nt_dev_pairs, dev_res_gen).model_dump(),
        "pbsmt_oracle": _evaluate_nt_pairs(nt_dev_pairs, dev_oracle_gen).model_dump(),
    }

    # Evaluate NT holdout (41) + load v1 & v5 baselines for direct comparison
    v1_eval_report = json.loads(
        (repo_root / "data/generated/eval-report-v1.json").read_text(encoding="utf-8")
    )
    v5_eval_report = json.loads(
        (repo_root / "data/generated/eval-report-v5.json").read_text(encoding="utf-8")
    )

    # Decode NT holdout with model-v1 & model-v5 (CPU) for complementary recall check
    base_cache_p = out_dir / ".cache_baselines_nt_holdout.json"
    if base_cache_p.is_file():
        cached_b = json.loads(base_cache_p.read_text(encoding="utf-8"))
        v1_holdout_gen = {
            k: GeneratedUnit.model_validate(v) for k, v in cached_b["v1"].items()
        }
        v5_holdout_gen = {
            k: GeneratedUnit.model_validate(v) for k, v in cached_b["v5"].items()
        }
    else:
        print(
            "[pbsmt] Computing model-v1 & model-v5 NT holdout predictions "
            "on CPU for complementary recall..."
        )
        v1_dec = KoineBeamDecoder.from_model_dir(v1_dir)
        v1_analyzer = CopticAnalyzer.load_shards(v1_dir)
        v1_holdout_pairs = _load_nt_split_pairs(
            repo_root, v1_analyzer, PassageRole.HOLDOUT
        )
        v1_holdout_gen = {c.unit_id: v1_dec.decode_unit(c) for c, _ in v1_holdout_pairs}

        v5_dec = NeuralKoineDecoder.from_model_dir(
            v5_dir, v1_model_dir=v1_dir, device="cpu", enable_s4=False
        )
        v5_holdout_gen = {c.unit_id: v5_dec.decode_unit(c) for c, _ in nt_holdout_pairs}
        base_cache_p.write_text(
            json.dumps(
                {
                    "v1": {
                        k: v.model_dump(mode="json") for k, v in v1_holdout_gen.items()
                    },
                    "v5": {
                        k: v.model_dump(mode="json") for k, v in v5_holdout_gen.items()
                    },
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    nt_holdout_metrics = {
        "model_v1": v1_eval_report["nt_holdout"],
        "model_v5": v5_eval_report["nt_holdout"],
        "pbsmt_raw": _evaluate_nt_pairs(nt_holdout_pairs, holdout_raw_gen).model_dump(),
        "pbsmt_rescored": _evaluate_nt_pairs(
            nt_holdout_pairs, holdout_res_gen
        ).model_dump(),
        "pbsmt_oracle": _evaluate_nt_pairs(
            nt_holdout_pairs, holdout_oracle_gen
        ).model_dump(),
    }

    # Evaluate P.Oxy. 20 units / 29 spans using exact benchmark.py evaluator
    def _eval_poxy_map(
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

    poxy_raw, poxy_raw_spans = _eval_poxy_map(thomas_raw_gen)
    poxy_res, poxy_res_spans = _eval_poxy_map(thomas_res_gen)
    poxy_ora, _ = _eval_poxy_map(thomas_oracle_gen)

    poxy_metrics = {
        "model_v1": {
            "convergent": v1_eval_report["poxy_convergent"],
            "convergent_non_synoptic": v1_eval_report["poxy_convergent_non_synoptic"],
            "convergent_synoptic": v1_eval_report["poxy_convergent_synoptic"],
            "divergent": v1_eval_report["poxy_divergent"],
            "overall": v1_eval_report["poxy_overall"],
        },
        "model_v5": {
            "convergent": v5_eval_report["poxy_convergent"],
            "convergent_non_synoptic": v5_eval_report["poxy_convergent_non_synoptic"],
            "convergent_synoptic": v5_eval_report["poxy_convergent_synoptic"],
            "divergent": v5_eval_report["poxy_divergent"],
            "overall": v5_eval_report["poxy_overall"],
        },
        "pbsmt_raw": poxy_raw,
        "pbsmt_rescored": poxy_res,
        "pbsmt_oracle": poxy_ora,
    }

    # Complementary recall on NT holdout and P.Oxy. convergent
    comp_nt = _compute_complementary_recall_nt(
        nt_holdout_pairs, v1_holdout_gen, v5_holdout_gen, holdout_nbest
    )

    def _load_generated_units(path: Path) -> dict[str, GeneratedUnit]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: dict[str, GeneratedUnit] = {}
        for u in raw.get("units", []):
            u.setdefault("coptic_text", "")
            gu = GeneratedUnit.model_validate(u)
            out[gu.unit_id] = gu
        return out

    v1_thomas_by_id = _load_generated_units(
        repo_root / "data/generated/thomas-generated-v1.json"
    )
    v5_thomas_by_id = _load_generated_units(
        repo_root / "data/generated/thomas-generated-v5.json"
    )
    comp_px = _compute_complementary_recall_poxy(
        repo_root, v1_thomas_by_id, v5_thomas_by_id, thomas_nbest
    )

    # Collect side-by-side translation samples (NT holdout + P.Oxy. convergent)
    samples: list[dict[str, str]] = []
    for _c_u, g_u in nt_holdout_pairs[:8]:
        samples.append(
            {
                "id": g_u.unit_id,
                "gold": g_u.normalized_text,
                "v5": v5_holdout_gen[g_u.unit_id].greek_text,
                "pbsmt_raw": holdout_raw_gen[g_u.unit_id].greek_text,
                "pbsmt_rescored": holdout_res_gen[g_u.unit_id].greek_text,
            }
        )
    v5_span_by_id = {s["span_id"]: s for s in v5_eval_report.get("spans", [])}
    raw_span_by_id = {s.span_id: s for s in poxy_raw_spans}
    for sp in poxy_res_spans:
        if sp.divergent_witness:
            continue
        if sp.span_id in {
            "thomas.1.poxy654.a",
            "thomas.2.poxy654.a",
            "thomas.5.poxy654.a",
            "thomas.26.poxy1.a",
            "thomas.27.poxy1.a",
            "thomas.31.poxy1.a",
            "thomas.32.poxy1.a",
            "thomas.36.poxy655.a",
        }:
            samples.append(
                {
                    "id": sp.span_id,
                    "gold": sp.attested_surviving,
                    "v5": v5_span_by_id.get(sp.span_id, {}).get("predicted_greek", ""),
                    "pbsmt_raw": raw_span_by_id[sp.span_id].predicted_greek,
                    "pbsmt_rescored": sp.predicted_greek,
                }
            )

    summary: dict[str, Any] = {
        "phrase_table_stats": phrase_table.stats,
        "coverage": cov_stats,
        "pbsmt_weights": pbsmt_w.to_dict(),
        "rescore_weights": best_rw.to_dict(),
        "nt_dev": nt_dev_metrics,
        "nt_holdout": nt_holdout_metrics,
        "poxy": poxy_metrics,
        "complementary_nt_holdout": comp_nt,
        "complementary_poxy_convergent": comp_px,
        "samples": samples,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_md = _format_report_md(summary)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"[pbsmt] Wrote report to {out_dir / 'report.md'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Factored PBSMT phrase table and run CPU benchmark eval."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/experiments/pbsmt"),
    )
    parser.add_argument("--rebuild-table", action="store_true")
    parser.add_argument("--exclude-synoptic-thomas", action="store_true")
    parser.add_argument("--beam-size", type=int, default=32)
    parser.add_argument("--nbest-size", type=int, default=20)
    args = parser.parse_args()

    out_dir = (
        args.out_dir if args.out_dir.is_absolute() else args.repo_root / args.out_dir
    )
    run_pbsmt_experiment(
        repo_root=args.repo_root,
        out_dir=out_dir,
        rebuild_table=args.rebuild_table,
        exclude_synoptic_thomas=args.exclude_synoptic_thomas,
        beam_size=args.beam_size,
        nbest_size=args.nbest_size,
    )


if __name__ == "__main__":
    main()
