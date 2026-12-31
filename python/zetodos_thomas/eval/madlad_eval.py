# SPDX-License-Identifier: Apache-2.0
"""Full 10-benchmark & granular semantic faithfulness evaluation for MADLAD-3B."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from zetodos_thomas.eval.acts_pilate_eval import evaluate_acts_pilate
from zetodos_thomas.eval.benchmark import (
    evaluate_nt_holdouts,
    evaluate_poxy_fragments_detailed,
)
from zetodos_thomas.eval.challenge_suite import (
    _score_blind_subset,
    build_challenge_probes,
    evaluate_challenge_suite,
    load_locked_blind_v6_corpus,
)
from zetodos_thomas.eval.semantic_audit import (
    audit_corpus_semantics,
    summarize_semantic_audit_dict,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.holdouts import clean_nt_train_ids, load_nt_split
from zetodos_thomas.ingest.paths import resolve_nt_split_path, resolve_thomas_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon, build_canonical_greek_lemmas
from zetodos_thomas.morphology.agreement import KoineAgreementCritic
from zetodos_thomas.mt.madlad import MadladDecoder
from zetodos_thomas.schemas.linguistic import CopticUnit
from zetodos_thomas.schemas.source import TextUnit


def evaluate_madlad_full(
    *,
    decoder: MadladDecoder,
    repo_root: Path,
    horner_by_id: dict[str, CopticUnit],
    checkpoint_dir: Path,
    out_dir: Path,
    label: str = "madlad_step4a",
) -> dict[str, object]:
    """Run all 10 benchmarks + Thomas 115 granular semantic faithfulness audit."""
    dl = repo_root / "data" / "downloads"
    split = load_nt_split(resolve_nt_split_path(repo_root))
    nt_train_ids = clean_nt_train_ids(split)
    inf = decoder.inflector
    critic = KoineAgreementCritic(inf, inf)

    class _PreAnalyzedNTAdapter:
        def analyze_units(
            self, units: Sequence[CopticUnit | TextUnit]
        ) -> list[CopticUnit]:
            out_u: list[CopticUnit] = []
            for u in units:
                if u.unit_id in horner_by_id:
                    au = horner_by_id[u.unit_id]
                    out_u.append(
                        au.model_copy(update={"original_text": u.original_text})
                    )
                elif isinstance(u, CopticUnit):
                    out_u.append(u)
            return out_u

    # 1. NT41 Holdout (using exact re-segmented Horner NT units)
    nt_m = evaluate_nt_holdouts(
        repo_root=repo_root,
        model_dir=checkpoint_dir,
        coptic_analyzer=_PreAnalyzedNTAdapter(),
        decoder=decoder,
    )

    # 2. P.Oxy. 1/654/655 Convergent, Non-Synoptic & Divergent
    poxy_conv, poxy_ns, _poxy_syn, poxy_div, _poxy_ov, _poxy_sp = (
        evaluate_poxy_fragments_detailed(repo_root=repo_root, decoder=decoder)
    )

    # 3. Challenge 46
    c_res, _c_pass, _c_sc, _ = evaluate_challenge_suite(
        decoder=decoder,
        analyzer=inf,
        critic=critic,
        probes=build_challenge_probes(),
    )

    # 4. Locked Blind OT (483 total -> Blind 120 stratified + Sealed Blind 363)
    blind_items = load_locked_blind_v6_corpus(repo_root)
    decoded_blind = [(it, decoder.decode_unit(it.coptic_unit)) for it in blind_items]
    b_all = _score_blind_subset(decoded_blind, analyzer=inf, critic=critic)
    step_120 = max(1, len(decoded_blind) // 120)
    b_120_rows = decoded_blind[::step_120][:120]
    b_120_ids = {it.unit_id for it, _ in b_120_rows}
    b_363_rows = [row for row in decoded_blind if row[0].unit_id not in b_120_ids]
    b_120 = _score_blind_subset(b_120_rows, analyzer=inf, critic=critic)
    b_363 = _score_blind_subset(b_363_rows, analyzer=inf, critic=critic)

    b120_sem = audit_corpus_semantics(
        [it.coptic_unit for it, _ in b_120_rows],
        {it.unit_id: gu.greek_text for it, gu in b_120_rows},
        inflector=inf,
        references={it.unit_id: it.greek_reference for it, _ in b_120_rows},
    )

    # 5. Zero-exposure Acts of Pilate Ch. 9-11 (21 passages)
    ap_res = evaluate_acts_pilate(
        repo_root=repo_root, decoder=decoder, inflector=inf, critic=critic
    )
    ap_dict: dict[str, object] | None = None
    if ap_res is not None:
        actp_m, actp_sem = ap_res
        ap_dict = {
            "n": actp_m.unit_count,
            "ord": round(actp_m.ordered_content_lemma_f1, 4),
            "bag": round(actp_m.content_lemma_f1, 4),
            "surf": round(actp_m.ordered_inflected_surface_f1, 4),
            "chrf": round(actp_m.chrf_pp, 4),
            "bleu": round(actp_m.bleu_4, 4),
            "ref_pol_err": actp_sem.ref_polarity_mismatch_count,
            "verb_voice": actp_sem.ref_verb_voice_accuracy,
            "verb_pn": actp_sem.ref_verb_person_num_accuracy,
        }

    # 6. Thomas 115 Granular Semantic Audit + Per-Occurrence Loanwords
    thomas = load_thomas_corpus(resolve_thomas_path(repo_root))
    thomas_gen = [decoder.decode_unit(u) for u in thomas.units]
    canon_grc = build_canonical_greek_lemmas(dl / "morphgnt-sblgnt", nt_train_ids)
    ccl = CclLexicon.from_tei_xml(
        dl / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml",
        canonical_greek_lemmas=canon_grc,
        clean_abbrevs=True,
        canonicalize_euo_verbs=True,
        clean_short_stubs=True,
    )
    thomas_sem = audit_corpus_semantics(
        thomas.units,
        {u.coptic_source_id: u.greek_text for u in thomas_gen},
        inflector=inf,
        ccl=ccl,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"thomas_{label}.json").write_text(
        json.dumps(
            [
                {
                    "coptic_source_id": g.coptic_source_id,
                    "greek_text": g.greek_text,
                }
                for g in thomas_gen
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary: dict[str, object] = {
        "label": label,
        "nt41": {
            "ord": round(nt_m.ordered_content_lemma_f1, 4),
            "surf": round(nt_m.ordered_inflected_surface_f1, 4),
            "chrf": round(nt_m.chrf_pp, 4),
            "bleu": round(nt_m.bleu_4, 4),
            "morph": round(nt_m.morph_accuracy_on_matched_lemmas, 4),
        },
        "blind_120": {
            "ord": round(b_120.ordered_content_lemma_f1, 4),
            "bag": round(b_120.content_lemma_f1, 4),
            "surf": round(b_120.ordered_inflected_surface_f1, 4),
            "chrf": round(b_120.chrf_pp, 4),
            "bleu": round(b_120.bleu_4, 4),
            "ref_pol_err": b120_sem.ref_polarity_mismatch_count,
            "verb_voice": b120_sem.ref_verb_voice_accuracy,
            "verb_pn": b120_sem.ref_verb_person_num_accuracy,
        },
        "sealed_blind_363": {
            "ord": round(b_363.ordered_content_lemma_f1, 4),
            "bag": round(b_363.content_lemma_f1, 4),
            "surf": round(b_363.ordered_inflected_surface_f1, 4),
            "chrf": round(b_363.chrf_pp, 4),
            "bleu": round(b_363.bleu_4, 4),
        },
        "blind_all": {
            "n": b_all.unit_count,
            "ord": round(b_all.ordered_content_lemma_f1, 4),
            "surf": round(b_all.ordered_inflected_surface_f1, 4),
        },
        "acts_pilate_21": ap_dict,
        "poxy_conv": {
            "ord": round(poxy_conv.ordered_content_lemma_f1, 4),
            "cnt": round(poxy_conv.content_lemma_f1, 4),
            "chr": round(poxy_conv.clear_surviving_char_f1_itacism, 4),
        },
        "poxy_ns": (
            {
                "ord": round(poxy_ns.ordered_content_lemma_f1, 4),
                "cnt": round(poxy_ns.content_lemma_f1, 4),
                "chr": round(poxy_ns.clear_surviving_char_f1_itacism, 4),
            }
            if poxy_ns is not None
            else None
        ),
        "poxy_div_ord": round(poxy_div.ordered_content_lemma_f1, 4),
        "challenge": f"{sum(1 for r in c_res if r.passed)}/{len(c_res)}",
        "thomas_semantic": summarize_semantic_audit_dict(thomas_sem),
    }
    (out_dir / f"eval_{label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
