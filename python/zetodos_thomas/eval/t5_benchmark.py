# SPDX-License-Identifier: Apache-2.0
"""Unsealed official evaluator & NT-Dev MBR calibrator for model-v6 T5-Koine."""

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
    DecoderProtocol,
    EvalReport,
    NtHoldoutMetrics,
    _lcs_len,
    _morph_matches,
    _multiset_overlap,
    _norm_lemma,
    _prf,
    compute_bleu_4,
    compute_chrf_pp,
    evaluate_nt_holdouts,
    evaluate_poxy_fragments_detailed,
    normalize_polytonic_surface,
)
from zetodos_thomas.eval.challenge_suite import (
    _score_blind_subset,
    build_challenge_probes,
    load_locked_blind_v6_corpus,
    score_probe_output,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.paths import require_repo_root, resolve_thomas_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.corpus import split_coptic_unit_for_neural
from zetodos_thomas.neural.decoder_v2 import load_analyzer_inflector
from zetodos_thomas.neural.t5_koine.corpus_builder import (
    build_trilingual_philta_dataset,
)
from zetodos_thomas.neural.t5_koine.decoder import (
    V7_NOISY_CHANNEL_WEIGHTS,
    MultiModePhilTaMBRDecoder,
    PhilTaDecoderAdapter,
    RerankWeights,
    _strip_bare,
    load_v6_ensemble_decoder,
    load_v7_ensemble_decoder,
    resolve_default_v7_model_dirs,
)
from zetodos_thomas.schemas.generated import (
    GeneratedCorpus,
    GeneratedToken,
    GeneratedUnit,
)
from zetodos_thomas.schemas.linguistic import CopticUnit, GreekUnit


def evaluate_nt_pair_list(
    *,
    decoder: DecoderProtocol,
    pairs: Sequence[tuple[CopticUnit, GreekUnit]],
) -> NtHoldoutMetrics:
    """Evaluate a decoder on any ``(CopticUnit, GreekUnit)`` list (e.g. NT Dev 51)."""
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

    for c_unit, g_unit in pairs:
        gen = decoder.decode_unit(c_unit)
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


def calibrate_mbr_weights_on_nt_dev(
    decoder: MultiModePhilTaMBRDecoder,
    nt_dev_units: Sequence[tuple[CopticUnit, GreekUnit]],
    *,
    min_w_rev: float = 0.85,
    min_w_mbr: float = 0.15,
    min_w_ver: float = 0.25,
) -> RerankWeights:
    """Grid-calibrate 5 reranking weights STRICTLY on NT Dev (51)."""
    cached: list[
        tuple[
            list[list[tuple[str, float, float, float, float, float]]],
            list[str],
            list[str],
        ]
    ] = []
    for c_u, g_u in nt_dev_units:
        chunks = split_coptic_unit_for_neural(
            c_u, max_morphemes=decoder.max_morphemes, enhanced_unpunctuated_splits=True
        )
        ch_feats = [
            decoder._pool_and_score_features(ch, exclude_unit_id=c_u.unit_id)
            for ch in chunks
        ]
        g_lems = [
            _strip_bare(t.lemma)
            for t in g_u.tokens
            if t.morph.pos in {"N-", "V-", "A-", "D-"}
        ]
        g_surfs = [
            _strip_bare(t.normalized or t.surface)
            for t in g_u.tokens
            if t.morph.pos != "X-"
        ]
        cached.append((ch_feats, g_lems, g_surfs))

    best_obj = -1.0
    best_w = RerankWeights()
    rev_grid = [v for v in (0.0, 0.25, 0.45, 0.70, 0.90, 1.15) if v >= min_w_rev]
    mbr_grid = [v for v in (0.0, 0.15, 0.30, 0.55) if v >= min_w_mbr]
    ver_grid = [v for v in (0.0, 0.15, 0.30, 0.50) if v >= min_w_ver]
    for w_rev in rev_grid:
        for w_mbr in mbr_grid:
            for w_ver in ver_grid:
                for w_ag in (0.0, 0.10, 0.25):
                    lm_m = lm_p = lm_g = 0
                    sf_m = sf_p = sf_g = 0
                    for ch_feats, g_lems, g_surfs in cached:
                        words: list[str] = []
                        for feats in ch_feats:
                            if not feats:
                                continue
                            best_row = max(
                                feats,
                                key=lambda x: (
                                    x[1]
                                    + w_rev * x[2]
                                    + w_mbr * x[3]
                                    + w_ver * x[4]
                                    - w_ag * x[5]
                                ),
                            )
                            words.extend(best_row[0].split())
                        p_lems = [
                            _strip_bare(lem)
                            for w_s in words
                            for lem, mf, _ in [
                                decoder.inflector.analyze_surface(w_s)[0]
                            ]
                            if mf.pos in {"N-", "V-", "A-", "D-"}
                        ]
                        p_surfs = [_strip_bare(w_s) for w_s in words]
                        lm_m += _lcs_len(p_lems, g_lems)
                        lm_p += len(p_lems)
                        lm_g += len(g_lems)
                        sf_m += _lcs_len(p_surfs, g_surfs)
                        sf_p += len(p_surfs)
                        sf_g += len(g_surfs)
                    lf1 = 2.0 * lm_m / max(lm_p + lm_g, 1)
                    sf1 = 2.0 * sf_m / max(sf_p + sf_g, 1)
                    obj = 0.60 * lf1 + 0.40 * sf1
                    if obj > best_obj:
                        best_obj = obj
                        best_w = RerankWeights(
                            w_fwd=1.0,
                            w_rev=w_rev,
                            w_mbr=w_mbr,
                            w_ver=w_ver,
                            w_agree=w_ag,
                        )
    decoder.weights = best_w
    return best_w


def run_full_philta_benchmark(
    *,
    decoder: DecoderProtocol,
    repo_root: Path,
    coptic_analyzer: CopticAnalyzer,
    analyzer_inflector: GreekInflector,
    nt_dev_units: Sequence[tuple[CopticUnit, GreekUnit]] | None = None,
    eval_blind_ot: bool = True,
    max_blind_ot: int = 120,
    label: str = "model-v6",
) -> dict[str, Any]:
    """Run NT Dev, NT Holdout (41), P.Oxy. (20u/29s), Challenge (46), & Blind OT."""
    root = repo_root.resolve()
    t0 = time.perf_counter()

    conv, nonsyn, syn, div, overall, _summaries = evaluate_poxy_fragments_detailed(
        repo_root=root,
        decoder=decoder,
    )
    nt_ho = evaluate_nt_holdouts(
        repo_root=root,
        model_dir=root / "data/mappings/model-v5",
        coptic_analyzer=coptic_analyzer,
        decoder=decoder,
    )

    nt_dev_metrics: dict[str, float] | None = None
    if nt_dev_units:
        nt_dv = evaluate_nt_pair_list(decoder=decoder, pairs=nt_dev_units)
        nt_dev_metrics = {
            "ord_lem_f1": round(nt_dv.ordered_content_lemma_f1, 4),
            "bag_lem_f1": round(nt_dv.content_lemma_f1, 4),
            "ord_surf_f1": round(nt_dv.ordered_inflected_surface_f1, 4),
            "morph_acc": round(nt_dv.morph_accuracy_on_matched_lemmas, 4),
            "chrf_pp": round(nt_dv.chrf_pp, 4),
            "bleu_4": round(nt_dv.bleu_4, 4),
        }

    probes = build_challenge_probes()
    ch_passed = 0
    ch_scores: list[float] = []
    ch_failed_ids: list[str] = []
    critic = KoineAgreementCritic(analyzer_inflector, analyzer_inflector)
    for probe in probes:
        gen = decoder.decode_unit(probe.coptic_unit)
        res = score_probe_output(
            probe, gen.greek_text, analyzer=analyzer_inflector, critic=critic
        )
        ch_scores.append(res.score)
        if res.passed:
            ch_passed += 1
        else:
            ch_failed_ids.append(f"{probe.probe_id}({gen.greek_text})")

    blind_ot_metrics: dict[str, Any] | None = None
    if eval_blind_ot:
        blind_items = load_locked_blind_v6_corpus(root)
        if max_blind_ot and len(blind_items) > max_blind_ot:
            step = max(1, len(blind_items) // max_blind_ot)
            blind_items = blind_items[::step][:max_blind_ot]
        decoded_blind = [
            (it, decoder.decode_unit(it.coptic_unit)) for it in blind_items
        ]
        bo = _score_blind_subset(
            decoded_blind, analyzer=analyzer_inflector, critic=critic
        )
        genre_counts = Counter(it.genre for it in blind_items)
        blind_ot_metrics = {
            "unit_count": bo.unit_count,
            "genres": dict(sorted(genre_counts.items())),
            "ord_lem_f1": round(bo.ordered_content_lemma_f1, 4),
            "bag_lem_f1": round(bo.content_lemma_f1, 4),
            "ord_surf_f1": round(bo.ordered_inflected_surface_f1, 4),
            "morph_acc": round(bo.morph_accuracy_on_matched_lemmas, 4),
            "chrf_pp": round(bo.chrf_pp, 4),
            "bleu_4": round(bo.bleu_4, 4),
        }

    thomas = load_thomas_corpus(resolve_thomas_path(root))
    thomas_by_id = {u.unit_id: u for u in thomas.units}
    sample_sayings: dict[str, str] = {}
    for uid in (
        "thomas.0",
        "thomas.1",
        "thomas.2",
        "thomas.7",
        "thomas.17",
        "thomas.26",
        "thomas.30",
        "thomas.77",
        "thomas.96",
        "thomas.111",
    ):
        sample_sayings[uid] = decoder.decode_unit(thomas_by_id[uid]).greek_text

    elapsed = round(time.perf_counter() - t0, 1)
    lw_rate = overall.loanword_exact_match_rate
    lw_hits = (
        round(lw_rate * overall.loanword_total)
        if lw_rate is not None and overall.loanword_total > 0
        else 0
    )
    return {
        "label": label,
        "elapsed_s": elapsed,
        "poxy": {
            "convergent_ord_lem_f1": round(
                conv.surviving_only_ordered_content_lemma_f1, 4
            ),
            "non_synoptic_ord_lem_f1": round(
                nonsyn.surviving_only_ordered_content_lemma_f1, 4
            ),
            "synoptic_ord_lem_f1": round(
                syn.surviving_only_ordered_content_lemma_f1, 4
            ),
            "divergent_ord_lem_f1": round(
                div.surviving_only_ordered_content_lemma_f1, 4
            ),
            "overall_ord_lem_f1": round(
                overall.surviving_only_ordered_content_lemma_f1, 4
            ),
            "convergent_clear_char_f1": round(conv.clear_surviving_char_f1_itacism, 4),
            "loanword_retention": round(lw_rate or 0.0, 4),
            "loanword_hits": lw_hits,
            "loanword_total": overall.loanword_total,
        },
        "nt_holdout_41": {
            "ord_lem_f1": round(nt_ho.ordered_content_lemma_f1, 4),
            "bag_lem_f1": round(nt_ho.content_lemma_f1, 4),
            "ord_surf_f1": round(nt_ho.ordered_inflected_surface_f1, 4),
            "morph_acc": round(nt_ho.morph_accuracy_on_matched_lemmas, 4),
            "chrf_pp": round(nt_ho.chrf_pp, 4),
            "bleu_4": round(nt_ho.bleu_4, 4),
        },
        "nt_dev_51": nt_dev_metrics,
        "challenge_46": {
            "passed": ch_passed,
            "total": len(probes),
            "pass_rate": round(ch_passed / max(len(probes), 1), 4),
            "mean_score": round(sum(ch_scores) / max(len(ch_scores), 1), 4),
            "failed": ch_failed_ids,
        },
        "blind_ot_v6": blind_ot_metrics,
        "sample_sayings": sample_sayings,
    }


def _build_cached_t5_decoder(
    *,
    cache_path: Path,
    weights: RerankWeights,
    tok_helper: PhilTaDecoderAdapter,
    inflector: GreekInflector,
    max_morphemes: int = 72,
    min_tail_morphemes: int = 12,
) -> DecoderProtocol:
    """Wrap a verified per-unit candidate-pool cache with live token alignment."""
    raw_cache: dict[str, list[list[list[Any]]]] = json.loads(
        cache_path.read_text(encoding="utf-8")
    )

    class _CachedT5Decoder:
        def __init__(self) -> None:
            self._unit_cache: dict[str, GeneratedUnit] = {}

        def decode_unit(self, unit: CopticUnit) -> GeneratedUnit:
            if unit.unit_id in self._unit_cache:
                return self._unit_cache[unit.unit_id]
            chunks = split_coptic_unit_for_neural(
                unit,
                max_morphemes=max_morphemes,
                min_tail_morphemes=min_tail_morphemes,
                enhanced_unpunctuated_splits=True,
            )
            cached_chunks = raw_cache[unit.unit_id]
            all_tokens: list[GeneratedToken] = []
            all_alts: list[str] = []
            need_coptic_align = unit.unit_id.startswith("thomas.")
            for ch_ms, rows in zip(chunks, cached_chunks, strict=True):
                if not rows:
                    continue
                scored = [
                    (
                        weights.w_fwd * float(r[1])
                        + weights.w_rev * float(r[2])
                        + weights.w_mbr * float(r[3])
                        + weights.w_ver * float(r[4])
                        - weights.w_agree * float(r[5]),
                        str(r[0]),
                    )
                    for r in rows
                ]
                scored.sort(key=lambda kv: -kv[0])
                best_g = scored[0][1]
                all_alts.append(best_g)
                if need_coptic_align:
                    for tok in tok_helper._build_chunk_tokens(ch_ms, best_g):
                        all_tokens.append(
                            tok.model_copy(update={"seq": len(all_tokens)})
                        )
                else:
                    for wd in best_g.split():
                        lem, mf, _ = inflector.analyze_surface(wd)[0]
                        all_tokens.append(
                            GeneratedToken(
                                seq=len(all_tokens),
                                surface=wd,
                                lemma=lem,
                                morph=mf,
                                coptic_seqs=[],
                            )
                        )
            full_text = " ".join(t.surface for t in all_tokens)
            gu = GeneratedUnit(
                unit_id=unit.unit_id,
                coptic_source_id=unit.source_id,
                coptic_text=unit.normalized_text,
                greek_text=full_text,
                tokens=all_tokens,
                clause_alternatives=all_alts[:4],
            )
            self._unit_cache[unit.unit_id] = gu
            return gu

    return _CachedT5Decoder()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate, evaluate, and export official model-v6/v7 T5-Koine reports"
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--model-track", choices=("v6", "v7"), default="v6")
    parser.add_argument("--model-dirs", type=Path, nargs="*", default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--max-morphemes", type=int, default=72)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--min-w-rev", type=float, default=0.85)
    parser.add_argument("--min-w-mbr", type=float, default=0.15)
    parser.add_argument("--min-w-ver", type=float, default=0.25)
    parser.add_argument("--from-cache-json", type=Path, default=None)
    parser.add_argument("--eval-report-out", type=Path, default=None)
    parser.add_argument("--extended-out", type=Path, default=None)
    parser.add_argument("--generate-thomas-out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = require_repo_root(args.repo_root)
    is_v7 = args.model_track == "v7"
    model_id = "model-v7" if is_v7 else "model-v6"
    tag = "v7" if is_v7 else "v6"

    v5_dir = root / "data/mappings/model-v5"
    coptic_analyzer = CopticAnalyzer.load_shards(v5_dir)
    ccl_lexicon = CclLexicon.load_json(v5_dir / "ccl-loanwords.json")
    analyzer_inflector = load_analyzer_inflector(v5_dir)
    from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel

    lexical_model = LexicalTranslationModel.load_shards(v5_dir)
    ds = build_trilingual_philta_dataset(
        repo_root=root,
        coptic_analyzer=coptic_analyzer,
        ccl_lexicon=ccl_lexicon,
        analyzer_inflector=analyzer_inflector,
        lexical_model=lexical_model,
        use_blind_policy=True,
    )

    weights = V7_NOISY_CHANNEL_WEIGHTS if is_v7 else RerankWeights()
    live_decoder: MultiModePhilTaMBRDecoder | None = None
    if args.from_cache_json is not None:
        import torch

        from zetodos_thomas.neural.t5_koine.model import PhilTaT5Model
        from zetodos_thomas.neural.t5_koine.tokenizer import PhilTaTokenizer

        cache_p = (
            (root / args.from_cache_json).resolve()
            if not args.from_cache_json.is_absolute()
            else args.from_cache_json
        )
        dirs = (
            [Path(d).resolve() for d in args.model_dirs]
            if args.model_dirs
            else resolve_default_v7_model_dirs(root)
        )
        align_dir = dirs[0]
        if args.device == "auto":
            dev = torch.device(
                "mps"
                if torch.backends.mps.is_available()
                else "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            dev = torch.device(args.device)
        tok = PhilTaTokenizer.load_json(align_dir / "philta-tokenizer.json")
        mdl = PhilTaT5Model.from_pretrained_safetensors(
            align_dir, device=dev, dtype=torch.float32
        )
        mdl.eval()
        meta_p = align_dir / "philta-meta.json"
        meta_d = (
            json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        )
        tok_helper = PhilTaDecoderAdapter(
            model=mdl,
            tokenizer=tok,
            analyzer_inflector=analyzer_inflector,
            ccl_lexicon=ccl_lexicon,
            proper_bare_lemmas=ds.proper_bare_lemmas,
            lexical_model=lexical_model,
            device=dev,
            use_gram_sentinels=bool(meta_d.get("use_gram_sentinels", False)),
            unified_script=bool(meta_d.get("unified_script", False)),
            split_light_verbs=bool(meta_d.get("split_light_verbs", False)),
        )
        decoder: DecoderProtocol = _build_cached_t5_decoder(
            cache_path=cache_p,
            weights=weights,
            tok_helper=tok_helper,
            inflector=analyzer_inflector,
            max_morphemes=args.max_morphemes,
        )
    else:
        if is_v7:
            live_decoder = load_v7_ensemble_decoder(
                repo_root=root,
                model_dirs=args.model_dirs,
                device=args.device,
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
                max_morphemes=args.max_morphemes,
            )
        else:
            live_decoder = load_v6_ensemble_decoder(
                repo_root=root,
                model_dirs=args.model_dirs,
                device=args.device,
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
                max_morphemes=args.max_morphemes,
            )
        if args.calibrate:
            weights = calibrate_mbr_weights_on_nt_dev(
                live_decoder,
                ds.nt_dev_units,
                min_w_rev=args.min_w_rev,
                min_w_mbr=args.min_w_mbr,
                min_w_ver=args.min_w_ver,
            )
            print(f"[{tag}] Calibrated weights on NT Dev (51): {weights}", flush=True)
        else:
            weights = live_decoder.weights
        decoder = live_decoder

    if args.eval_report_out is not None:
        nt_ho = evaluate_nt_holdouts(
            repo_root=root,
            model_dir=v5_dir,
            coptic_analyzer=coptic_analyzer,
            decoder=decoder,
        )
        conv, nonsyn, syn, div, ov, spans = evaluate_poxy_fragments_detailed(
            repo_root=root,
            decoder=decoder,
        )
        report = EvalReport(
            id=f"eval-report-{tag}",
            model_id=model_id,
            synoptic_parallels_excluded=0,
            s4_runtime_status=None,
            nt_holdout=nt_ho,
            poxy_convergent=conv,
            poxy_convergent_non_synoptic=nonsyn,
            poxy_convergent_synoptic=syn,
            poxy_divergent=div,
            poxy_overall=ov,
            spans=spans,
        )
        out_p = (
            (root / args.eval_report_out).resolve()
            if not args.eval_report_out.is_absolute()
            else args.eval_report_out
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"[{tag}] Wrote official EvalReport -> {out_p}", flush=True)

    if args.extended_out is not None:
        ext = run_full_philta_benchmark(
            decoder=decoder,
            repo_root=root,
            coptic_analyzer=coptic_analyzer,
            analyzer_inflector=analyzer_inflector,
            nt_dev_units=ds.nt_dev_units,
            eval_blind_ot=True,
            max_blind_ot=120,
            label=(
                "model-v7-clean-6m-noisy-channel"
                if is_v7
                else "model-v6-noisy-channel-4m"
            ),
        )
        ext["calibrated_weights"] = {
            "w_fwd": weights.w_fwd,
            "w_rev": weights.w_rev,
            "w_mbr": weights.w_mbr,
            "w_ver": weights.w_ver,
            "w_agree": weights.w_agree,
        }
        ext_p = (
            (root / args.extended_out).resolve()
            if not args.extended_out.is_absolute()
            else args.extended_out
        )
        ext_p.parent.mkdir(parents=True, exist_ok=True)
        ext_p.write_text(
            json.dumps(ext, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[{tag}] Wrote extended benchmark -> {ext_p}", flush=True)

    if args.generate_thomas_out is not None:
        thomas = load_thomas_corpus(resolve_thomas_path(root))
        gen_units = [decoder.decode_unit(u) for u in thomas.units]
        corp = GeneratedCorpus(
            id=f"thomas-generated-{tag}",
            title=(
                "Generated Koine Greek for Gospel of Thomas "
                "(model-v7 clean 6-model PhilTa+GreTa Noisy-Channel, Cat C)"
                if is_v7
                else "Generated Koine Greek for Gospel of Thomas "
                "(model-v6 PhilTa+GreTa 4-model Noisy-Channel MBR, Cat C)"
            ),
            model_id=model_id,
            units=gen_units,
        )
        g_p = (
            (root / args.generate_thomas_out).resolve()
            if not args.generate_thomas_out.is_absolute()
            else args.generate_thomas_out
        )
        g_p.parent.mkdir(parents=True, exist_ok=True)
        payload = corp.model_dump(mode="json", exclude_defaults=True)
        serialized = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        if len(serialized.encode("utf-8")) >= 1024 * 1024:
            for u in payload.get("units", []):
                u.pop("clause_alternatives", None)
                u.pop("coptic_text", None)
            serialized = (
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        g_p.write_text(serialized, encoding="utf-8")
        print(
            f"[{tag}] Wrote {len(gen_units)} Thomas sayings "
            f"({g_p.stat().st_size} bytes) -> {g_p}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
