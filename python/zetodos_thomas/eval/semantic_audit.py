# SPDX-License-Identifier: Apache-2.0
"""Granular semantic faithfulness audit & hard regression gate (evaluation-only).

Complements surface/lemma overlap metrics (BLEU, chrF++, ordered lemma F1) with
explicit, deterministic checks for severe meaning-corrupting failures:
1. Polarity & negation inversions (missing or spurious negations, including
   Coptic negative existentials ``ⲙⲛ/ⲙⲙⲛ/ⲙⲛⲧ*`` and circumfix ``ⲛ ... ⲁⲛ``).
2. Grammatical person/number fidelity (1st/2nd-person subject/object/possessive
   preservation across finite verbs and Greek personal/possessive pronouns).
3. Propositional completeness (severe omissions & unsupported additions).
4. Autoregressive repetition loops & non-Greek/OCR-defective output leaks.
5. Contextual loanword recovery distinguishing inflected polytonic Koine forms
   from unaccented mechanical copies.
6. Reference-aligned verb voice/person/number & polarity agreement (when gold
   reference Greek is available, e.g. NT holdouts, Blind OT, or sealed tests).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from zetodos_thomas.coptic.representation import clean_coptic_token
from zetodos_thomas.eval.benchmark import CONTENT_POS, strip_greek_diacritics
from zetodos_thomas.eval.loanword_audit import (
    CONTENT_LOAN_POS,
    LoanwordAuditReport,
    _expected_greek_bare,
    _stem_variants,
    audit_loanwords_per_occurrence,
)
from zetodos_thomas.greek.text import (
    CONTENT_COPTIC_POS,
    count_greek_negations,
    count_spurious_adjacent_word_repeats,
    count_spurious_phrase_repeats,
    has_greek_ocr_defect,
    is_clean_greek_sentence,
    strip_greek_to_bare,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

_COPTIC_NEG_POS: frozenset[str] = frozenset(
    {"NEG", "ANEGPST", "ANEGJUS", "ANEGOPT", "ANEGAOR", "ANEGCOND"}
)
_COPTIC_CIRCUMFIX_PREFIX_NEG: frozenset[str] = frozenset({"ⲛ", "ⲙ"})
_COPTIC_NEG_CONJ_FORMS: frozenset[str] = frozenset(
    {"ⲟⲩⲇⲉ", "ⲟⲩⲧⲉ", "ⲉⲓⲙⲏⲧⲓ", "ⲉⲓⲙⲏⲧⲉⲓ", "ⲙⲏⲡⲱⲥ", "ⲙⲏⲡⲟⲧⲉ"}
)
_COP_LEMMA_PERSON_NUM: dict[str, tuple[str, str]] = {
    "ⲁⲛⲟⲕ": ("1", "S"),
    "ⲡⲁ": ("1", "S"),
    "ⲧⲁ": ("1", "S"),
    "ⲛⲁ": ("1", "S"),
    "ⲁⲛⲟⲛ": ("1", "P"),
    "ⲡⲉⲛ": ("1", "P"),
    "ⲧⲉⲛ": ("1", "P"),
    "ⲛⲉⲛ": ("1", "P"),
    "ⲛⲧⲟⲕ": ("2", "S"),
    "ⲛⲧⲟ": ("2", "S"),
    "ⲡⲉⲕ": ("2", "S"),
    "ⲧⲉⲕ": ("2", "S"),
    "ⲛⲉⲕ": ("2", "S"),
    "ⲡⲟⲩ": ("2", "S"),
    "ⲧⲟⲩ": ("2", "S"),
    "ⲛⲟⲩ": ("2", "S"),
    "ⲛⲧⲱⲧⲛ": ("2", "P"),
    "ⲡⲉⲧⲛ": ("2", "P"),
    "ⲧⲉⲧⲛ": ("2", "P"),
    "ⲛⲉⲧⲛ": ("2", "P"),
}

# Unambiguous Coptic explicit 1st/2nd-person pronoun/possessive forms.
# Intentionally excludes ambiguous `ⲛ` (PREP vs 1pl) unless POS is PPERS/PPERO.
_COP_1SG_FORMS: frozenset[str] = frozenset({"ⲁⲛⲟⲕ", "ⲡⲁ", "ⲧⲁ", "ⲛⲁ"})
_COP_1PL_FORMS: frozenset[str] = frozenset({"ⲁⲛⲟⲛ", "ⲡⲉⲛ", "ⲧⲉⲛ", "ⲛⲉⲛ", "ⲧⲛ"})
_COP_2SG_FORMS: frozenset[str] = frozenset(
    {"ⲛⲧⲟⲕ", "ⲛⲧⲟ", "ⲡⲉⲕ", "ⲧⲉⲕ", "ⲛⲉⲕ", "ⲡⲟⲩ", "ⲧⲟⲩ", "ⲛⲟⲩ"}
)
_COP_2PL_FORMS: frozenset[str] = frozenset(
    {"ⲛⲧⲱⲧⲛ", "ⲧⲏⲩⲧⲛ", "ⲧⲏⲛⲉ", "ⲡⲉⲧⲛ", "ⲧⲉⲧⲛ", "ⲛⲉⲧⲛ", "ⲉⲧⲉⲧⲛ", "ⲉⲧⲉⲧⲛϣⲁⲛ"}
)
_COP_PPERS_MAP: dict[str, tuple[str, str]] = {
    "ⲓ": ("1", "S"),
    "ϯ": ("1", "S"),
    "ⲕ": ("2", "S"),
    "ⲧⲉ": ("2", "S"),
    "ⲛ": ("1", "P"),
    "ⲧⲛ": ("1", "P"),
    "ⲧⲉⲧⲛ": ("2", "P"),
    "ⲉⲧⲛ": ("2", "P"),
    "ⲉⲧⲉⲧⲛ": ("2", "P"),
    "ⲉⲧⲙ": ("2", "P"),
    "ⲧⲙ": ("2", "P"),
}
_COP_PPERO_MAP: dict[str, tuple[str, str]] = {
    "ⲓ": ("1", "S"),
    "ⲧ": ("1", "S"),
    "ⲕ": ("2", "S"),
    "ⲛ": ("1", "P"),
    "ⲧⲛ": ("2", "P"),
    "ⲧⲏⲩⲧⲛ": ("2", "P"),
    "ⲧⲏⲛⲉ": ("2", "P"),
}

# Bare medial-sigma Greek 1st/2nd personal & possessive pronoun forms
_GRC_PRON_PERSON_NUM: dict[str, tuple[str, str]] = {
    # 1sg
    "εγω": ("1", "S"),
    "καγω": ("1", "S"),
    "εμου": ("1", "S"),
    "μου": ("1", "S"),
    "εμοι": ("1", "S"),
    "μοι": ("1", "S"),
    "εμε": ("1", "S"),
    "με": ("1", "S"),
    "εμοσ": ("1", "S"),
    "εμη": ("1", "S"),
    "εμον": ("1", "S"),
    "εμουσ": ("1", "S"),
    "εμασ": ("1", "S"),
    "εμων": ("1", "S"),
    "εμοισ": ("1", "S"),
    "εμαισ": ("1", "S"),
    "εμαυτου": ("1", "S"),
    "εμαυτω": ("1", "S"),
    "εμαυτον": ("1", "S"),
    # 1pl
    "ημεισ": ("1", "P"),
    "ημων": ("1", "P"),
    "ημιν": ("1", "P"),
    "ημασ": ("1", "P"),
    "ημετεροσ": ("1", "P"),
    "ημετερα": ("1", "P"),
    "ημετερον": ("1", "P"),
    # 2sg
    "συ": ("2", "S"),
    "σου": ("2", "S"),
    "σοι": ("2", "S"),
    "σε": ("2", "S"),
    "σοσ": ("2", "S"),
    "ση": ("2", "S"),
    "σον": ("2", "S"),
    "σω": ("2", "S"),
    "σην": ("2", "S"),
    "σεαυτου": ("2", "S"),
    "σεαυτω": ("2", "S"),
    "σεαυτον": ("2", "S"),
    # 2pl
    "υμεισ": ("2", "P"),
    "υμων": ("2", "P"),
    "υμιν": ("2", "P"),
    "υμασ": ("2", "P"),
    "υμετεροσ": ("2", "P"),
    "υμετερα": ("2", "P"),
    "υμετερον": ("2", "P"),
}


@dataclass(frozen=True, slots=True)
class UnitSemanticAudit:
    """Granular semantic faithfulness diagnostics for one translated unit."""

    unit_id: str
    coptic_negs: int
    greek_negs: int
    polarity_mismatch: bool
    missing_1st_2nd_persons: tuple[str, ...]
    spurious_1st_2nd_persons: tuple[str, ...]
    coptic_content_count: int
    greek_content_count: int
    content_coverage_ratio: float
    severe_omission: bool
    severe_addition: bool
    adjacent_word_repeats: int
    phrase_repeats: int
    has_non_greek_or_ocr_leak: bool
    uninflected_loan_copies: tuple[str, ...]
    # Optional reference-aligned fields (populated when reference Greek exists)
    ref_polarity_mismatch: bool | None = None
    ref_verb_matched: int = 0
    ref_verb_voice_ok: int = 0
    ref_verb_person_num_ok: int = 0


@dataclass(frozen=True, slots=True)
class CorpusSemanticAuditReport:
    """Aggregate semantic faithfulness report + hard regression gate counts."""

    unit_count: int
    polarity_mismatch_count: int
    polarity_mismatch_rate: float
    person_num_error_units: int
    person_num_error_rate: float
    severe_omission_count: int
    severe_addition_count: int
    repetition_loop_units: int
    non_greek_or_ocr_leak_units: int
    mean_content_coverage_ratio: float
    uninflected_loan_copy_count: int
    loanword_ccl_hits: int
    loanword_ccl_total: int
    loanword_dilley_hits: int
    loanword_dilley_total: int
    # Reference-aligned summary (None when evaluated without reference Greek)
    ref_polarity_mismatch_count: int | None = None
    ref_verb_voice_accuracy: float | None = None
    ref_verb_person_num_accuracy: float | None = None
    # Top offending unit IDs per category for rapid human triage
    polarity_flagged_ids: tuple[str, ...] = ()
    person_num_flagged_ids: tuple[str, ...] = ()
    omission_flagged_ids: tuple[str, ...] = ()
    addition_flagged_ids: tuple[str, ...] = ()
    repetition_flagged_ids: tuple[str, ...] = ()
    leak_flagged_ids: tuple[str, ...] = ()
    unit_audits: tuple[UnitSemanticAudit, ...] = ()


def count_coptic_negations(morphemes: Sequence[CopticMorpheme]) -> int:
    """Count semantic negation units in a Coptic morpheme sequence.

    Collapses bipartite circumfix ``ⲛ ... ⲁⲛ`` (within 8 morphemes) into 1
    semantic negation and counts negative existentials ``ⲙⲛ / ⲙⲙⲛ / ⲙⲛⲧ*``
    (POS == ``EXIST``) as 1 negation.
    """
    non_punct = [m for m in morphemes if m.pos != "PUNCT"]
    cnt = 0
    pending_pre_neg_idx: int | None = None

    for i, m in enumerate(non_punct):
        norm = clean_coptic_token(m.norm)
        lem = clean_coptic_token(m.lemma) or norm
        pos = m.pos

        if pos == "EXIST" and (norm.startswith(("ⲙⲛ", "ⲙⲙⲛ")) or lem == "ⲙⲛ"):
            cnt += 1
            pending_pre_neg_idx = None
            continue

        if pos == "NEG":
            if norm in _COPTIC_CIRCUMFIX_PREFIX_NEG:
                pending_pre_neg_idx = i
                continue
            if norm in {"ⲁⲛ"}:
                cnt += 1
                pending_pre_neg_idx = None
                continue
            # Standalone NEG (`ⲧⲙ`, `ⲙⲡⲣ`, `ⲙⲙⲟⲛ`, `ⲟⲩⲇⲉ`, `ⲟⲩⲧⲉ`, etc.)
            cnt += 1
            pending_pre_neg_idx = None
            continue

        if pos == "CONJ" and (
            norm in _COPTIC_NEG_CONJ_FORMS or lem in _COPTIC_NEG_CONJ_FORMS
        ):
            cnt += 1
            pending_pre_neg_idx = None
            continue

        if pos in _COPTIC_NEG_POS:
            # Negative conjugations (`ⲙⲡⲉ`, `ⲙⲡⲣ`, `ⲛⲛⲉ`, `ⲙⲉⲣⲉ`, `ⲙⲡⲁⲧⲉ`)
            # Skip `ⲧⲙ` if immediately preceded by another negative auxiliary?
            # No: e.g. `ⲉⲧⲉⲧⲛϣⲁⲛ ⲧⲙ` has POS=NEG, handled above.
            cnt += 1
            pending_pre_neg_idx = None
            continue

        if pending_pre_neg_idx is not None and (i - pending_pre_neg_idx) > 8:
            # Unpaired `ⲛ/NEG` without closing `ⲁⲛ` still counts as a negation
            cnt += 1
            pending_pre_neg_idx = None

    if pending_pre_neg_idx is not None:
        cnt += 1
    return cnt


def extract_coptic_1st_2nd_persons(morphemes: Sequence[CopticMorpheme]) -> set[str]:
    """Extract unambiguous explicit 1st/2nd-person tags (1S, 1P, 2S, 2P)."""
    found: set[str] = set()
    for m in morphemes:
        if m.pos == "PUNCT":
            continue
        pos = m.pos
        if pos not in {"PPERS", "PPERO", "PPERI", "PPOS"}:
            continue
        lem = clean_coptic_token(m.lemma)
        if lem in _COP_LEMMA_PERSON_NUM:
            p, n = _COP_LEMMA_PERSON_NUM[lem]
            found.add(f"{p}{n}")
            continue
        norm = clean_coptic_token(m.norm)
        if pos == "PPERS" and norm in _COP_PPERS_MAP:
            p, n = _COP_PPERS_MAP[norm]
            found.add(f"{p}{n}")
        elif pos == "PPERO" and norm in _COP_PPERO_MAP:
            p, n = _COP_PPERO_MAP[norm]
            found.add(f"{p}{n}")
        elif pos in {"PPERI", "PPOS"}:
            if norm in _COP_1SG_FORMS:
                found.add("1S")
            elif norm in _COP_1PL_FORMS:
                found.add("1P")
            elif norm in _COP_2SG_FORMS:
                found.add("2S")
            elif norm in _COP_2PL_FORMS:
                found.add("2P")
    return found


def extract_greek_1st_2nd_persons(
    greek_text: str, inflector: GreekInflector
) -> set[str]:
    """Extract 1st/2nd-person tags (1S, 1P, 2S, 2P) from Greek output."""
    found: set[str] = set()
    for tok in greek_text.split():
        bare = strip_greek_diacritics(tok)
        if not bare:
            continue
        if bare in _GRC_PRON_PERSON_NUM:
            p, n = _GRC_PRON_PERSON_NUM[bare]
            found.add(f"{p}{n}")
        parses = inflector.analyze_surface(tok)
        if parses:
            _lem, mf, _lp = parses[0]
            if mf.pos == "V-" and mf.person in {"1", "2"} and mf.number in {"S", "P"}:
                found.add(f"{mf.person}{mf.number}")
            elif (
                mf.pos in {"RP", "P-"}
                and mf.person in {"1", "2"}
                and mf.number in {"S", "P"}
            ):
                found.add(f"{mf.person}{mf.number}")
    return found


def _greek_content_word_count(greek_text: str, inflector: GreekInflector) -> int:
    cnt = 0
    for tok in greek_text.split():
        parses = inflector.analyze_surface(tok)
        if parses and parses[0][1].pos in CONTENT_POS:
            cnt += 1
        elif (not parses or parses[0][1].pos == "UNK") and len(
            strip_greek_to_bare(tok)
        ) >= 4:
            cnt += 1
    return cnt


def _find_uninflected_loan_copies(
    unit: CopticUnit,
    greek_text: str,
    *,
    ccl: CclLexicon | None,
    inflector: GreekInflector,
) -> tuple[str, ...]:
    """Detect Greek loanwords emitted as unaccented/uninflected mechanical copies."""
    if ccl is None or not greek_text.strip():
        return ()
    raw_words = greek_text.split()
    out_items: list[tuple[str, str, bool]] = []
    for w in raw_words:
        bare = strip_greek_to_bare(w)
        if not bare:
            continue
        parses = inflector.analyze_surface(w)
        known_koine = bool(parses and parses[0][1].pos != "UNK")
        defective = has_greek_ocr_defect(w) or (not known_koine and bare == w.lower())
        out_items.append((w, bare, defective))

    bad: list[str] = []
    for m in unit.morphemes:
        if m.lang != "Greek" or m.pos not in CONTENT_LOAN_POS:
            continue
        _hint, exp_bare = _expected_greek_bare(m, ccl)
        stems = _stem_variants(exp_bare)
        for raw_w, bare, defective in out_items:
            if not defective:
                continue
            if bare == exp_bare or any(
                len(st) >= 4 and bare.startswith(st) for st in stems
            ):
                bad.append(f"{m.norm}->{raw_w}")
                break
    return tuple(bad)


def _compare_reference_verbs(
    pred_greek: str,
    ref_greek: str,
    inflector: GreekInflector,
) -> tuple[int, int, int]:
    """Compare voice & person/number on finite verbs matching the same gold lemma."""

    def _verb_map(txt: str) -> dict[str, list[tuple[str, str, str]]]:
        res: dict[str, list[tuple[str, str, str]]] = {}
        for tok in txt.split():
            parses = inflector.analyze_surface(tok)
            if not parses:
                continue
            lem, mf, _lp = parses[0]
            if mf.pos != "V-":
                continue
            lb = strip_greek_diacritics(lem)
            if lb:
                res.setdefault(lb, []).append(
                    (mf.voice or "", mf.person or "", mf.number or "")
                )
        return res

    pred_v = _verb_map(pred_greek)
    ref_v = _verb_map(ref_greek)
    matched = voice_ok = pn_ok = 0
    for lem, ref_feats in ref_v.items():
        p_feats = pred_v.get(lem)
        if not p_feats:
            continue
        n_pair = min(len(ref_feats), len(p_feats))
        for i in range(n_pair):
            rv, rp, rn = ref_feats[i]
            pv, pp, pn = p_feats[i]
            matched += 1
            if rv and pv and rv == pv:
                voice_ok += 1
            elif not rv and not pv:
                voice_ok += 1
            if rp and rn and pp and pn and (rp, rn) == (pp, pn):
                pn_ok += 1
            elif (not rp and not pp) and (not rn and not pn):
                pn_ok += 1
    return matched, voice_ok, pn_ok


def audit_unit_semantics(
    unit: CopticUnit,
    greek_text: str,
    *,
    inflector: GreekInflector,
    ccl: CclLexicon | None = None,
    reference_greek: str | None = None,
) -> UnitSemanticAudit:
    """Run all deterministic semantic faithfulness checks on one unit."""
    words = [w for w in greek_text.split() if w.strip()]
    c_negs = count_coptic_negations(unit.morphemes)
    g_negs = count_greek_negations(words)
    pol_mismatch = c_negs != g_negs

    c_persons = extract_coptic_1st_2nd_persons(unit.morphemes)
    g_persons = extract_greek_1st_2nd_persons(greek_text, inflector)
    missing_p = tuple(sorted(c_persons - g_persons))
    spurious_p = tuple(sorted(g_persons - c_persons))

    c_content = sum(1 for m in unit.morphemes if m.pos in CONTENT_COPTIC_POS)
    g_content = _greek_content_word_count(greek_text, inflector)
    ratio = g_content / max(c_content, 1)
    sev_omission = c_content >= 6 and ratio < 0.65
    sev_addition = c_content >= 6 and ratio > 1.55

    adj_rep = count_spurious_adjacent_word_repeats(words, unit.morphemes)
    phr_rep = count_spurious_phrase_repeats(words, unit.morphemes)
    leak = bool(
        not greek_text.strip()
        or not is_clean_greek_sentence(greek_text, strict_v6=True)
        or has_greek_ocr_defect(greek_text)
    )
    uninf_loans = _find_uninflected_loan_copies(
        unit, greek_text, ccl=ccl, inflector=inflector
    )

    ref_pol: bool | None = None
    rv_m = rv_v = rv_pn = 0
    if reference_greek is not None:
        ref_words = [w for w in reference_greek.split() if w.strip()]
        ref_pol = count_greek_negations(ref_words) != g_negs
        rv_m, rv_v, rv_pn = _compare_reference_verbs(
            greek_text, reference_greek, inflector
        )

    return UnitSemanticAudit(
        unit_id=unit.unit_id,
        coptic_negs=c_negs,
        greek_negs=g_negs,
        polarity_mismatch=pol_mismatch,
        missing_1st_2nd_persons=missing_p,
        spurious_1st_2nd_persons=spurious_p,
        coptic_content_count=c_content,
        greek_content_count=g_content,
        content_coverage_ratio=round(ratio, 4),
        severe_omission=sev_omission,
        severe_addition=sev_addition,
        adjacent_word_repeats=adj_rep,
        phrase_repeats=phr_rep,
        has_non_greek_or_ocr_leak=leak,
        uninflected_loan_copies=uninf_loans,
        ref_polarity_mismatch=ref_pol,
        ref_verb_matched=rv_m,
        ref_verb_voice_ok=rv_v,
        ref_verb_person_num_ok=rv_pn,
    )


def audit_corpus_semantics(
    units: Sequence[CopticUnit],
    predictions: Mapping[str, str],
    *,
    inflector: GreekInflector,
    ccl: CclLexicon | None = None,
    references: Mapping[str, str] | None = None,
) -> CorpusSemanticAuditReport:
    """Aggregate semantic faithfulness diagnostics across a corpus of units."""
    audits: list[UnitSemanticAudit] = []
    for u in units:
        pred = predictions.get(u.unit_id, "")
        ref = references.get(u.unit_id) if references is not None else None
        audits.append(
            audit_unit_semantics(
                u, pred, inflector=inflector, ccl=ccl, reference_greek=ref
            )
        )

    n = max(len(audits), 1)
    pol_ids = tuple(a.unit_id for a in audits if a.polarity_mismatch)
    pn_ids = tuple(
        a.unit_id
        for a in audits
        if a.missing_1st_2nd_persons or a.spurious_1st_2nd_persons
    )
    om_ids = tuple(a.unit_id for a in audits if a.severe_omission)
    ad_ids = tuple(a.unit_id for a in audits if a.severe_addition)
    rep_ids = tuple(
        a.unit_id for a in audits if a.adjacent_word_repeats > 0 or a.phrase_repeats > 0
    )
    leak_ids = tuple(a.unit_id for a in audits if a.has_non_greek_or_ocr_leak)
    uninf_cnt = sum(len(a.uninflected_loan_copies) for a in audits)
    mean_cov = sum(a.content_coverage_ratio for a in audits) / n

    lw_report: LoanwordAuditReport | None = None
    if ccl is not None:
        lw_report = audit_loanwords_per_occurrence(
            list(units), predictions, ccl=ccl, inflector=inflector
        )

    ref_pol_cnt: int | None = None
    ref_voice_acc: float | None = None
    ref_pn_acc: float | None = None
    if references is not None:
        ref_pol_cnt = sum(1 for a in audits if a.ref_polarity_mismatch)
        tot_vm = sum(a.ref_verb_matched for a in audits)
        tot_vv = sum(a.ref_verb_voice_ok for a in audits)
        tot_vpn = sum(a.ref_verb_person_num_ok for a in audits)
        ref_voice_acc = round(tot_vv / tot_vm, 4) if tot_vm else None
        ref_pn_acc = round(tot_vpn / tot_vm, 4) if tot_vm else None

    return CorpusSemanticAuditReport(
        unit_count=len(audits),
        polarity_mismatch_count=len(pol_ids),
        polarity_mismatch_rate=round(len(pol_ids) / n, 4),
        person_num_error_units=len(pn_ids),
        person_num_error_rate=round(len(pn_ids) / n, 4),
        severe_omission_count=len(om_ids),
        severe_addition_count=len(ad_ids),
        repetition_loop_units=len(rep_ids),
        non_greek_or_ocr_leak_units=len(leak_ids),
        mean_content_coverage_ratio=round(mean_cov, 4),
        uninflected_loan_copy_count=uninf_cnt,
        loanword_ccl_hits=lw_report.ccl_content_hits if lw_report else 0,
        loanword_ccl_total=lw_report.ccl_content_total if lw_report else 0,
        loanword_dilley_hits=lw_report.dilley_all_hits if lw_report else 0,
        loanword_dilley_total=lw_report.dilley_all_total if lw_report else 0,
        ref_polarity_mismatch_count=ref_pol_cnt,
        ref_verb_voice_accuracy=ref_voice_acc,
        ref_verb_person_num_accuracy=ref_pn_acc,
        polarity_flagged_ids=pol_ids,
        person_num_flagged_ids=pn_ids,
        omission_flagged_ids=om_ids,
        addition_flagged_ids=ad_ids,
        repetition_flagged_ids=rep_ids,
        leak_flagged_ids=leak_ids,
        unit_audits=tuple(audits),
    )


def summarize_semantic_audit_dict(
    report: CorpusSemanticAuditReport,
) -> dict[str, object]:
    """Serialize compact summary metrics (excluding full per-unit audit list)."""
    counts = Counter(
        {
            "polarity_mismatches": report.polarity_mismatch_count,
            "person_num_errors": report.person_num_error_units,
            "severe_omissions": report.severe_omission_count,
            "severe_additions": report.severe_addition_count,
            "repetition_loops": report.repetition_loop_units,
            "non_greek_or_ocr_leaks": report.non_greek_or_ocr_leak_units,
            "uninflected_loan_copies": report.uninflected_loan_copy_count,
        }
    )
    out: dict[str, object] = {
        "unit_count": report.unit_count,
        "polarity_mismatch_count": report.polarity_mismatch_count,
        "polarity_mismatch_rate": report.polarity_mismatch_rate,
        "person_num_error_units": report.person_num_error_units,
        "person_num_error_rate": report.person_num_error_rate,
        "severe_omission_count": report.severe_omission_count,
        "severe_addition_count": report.severe_addition_count,
        "repetition_loop_units": report.repetition_loop_units,
        "non_greek_or_ocr_leak_units": report.non_greek_or_ocr_leak_units,
        "mean_content_coverage_ratio": report.mean_content_coverage_ratio,
        "uninflected_loan_copy_count": report.uninflected_loan_copy_count,
        "total_hard_semantic_flags": sum(counts.values()),
        "loanword_ccl_hits": report.loanword_ccl_hits,
        "loanword_ccl_total": report.loanword_ccl_total,
        "loanword_dilley_hits": report.loanword_dilley_hits,
        "loanword_dilley_total": report.loanword_dilley_total,
    }
    if report.ref_polarity_mismatch_count is not None:
        out["ref_polarity_mismatch_count"] = report.ref_polarity_mismatch_count
    if report.ref_verb_voice_accuracy is not None:
        out["ref_verb_voice_accuracy"] = report.ref_verb_voice_accuracy
    if report.ref_verb_person_num_accuracy is not None:
        out["ref_verb_person_num_accuracy"] = report.ref_verb_person_num_accuracy
    return out
