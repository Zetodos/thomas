# SPDX-License-Identifier: Apache-2.0
"""High-impact Sahidic Coptic analyzer evaluation gates and Horner NT audit.

Evaluates neural Coptic analyzers across:
1. Overall segmentation, normalization, lemmatization, POS, and full exact match
   plus character-conservation rate.
2. Six high-impact grammatical classes whose errors directly corrupt translation
   meaning: ``NEG`` (incl. ``ANEGOPT``/``ANEGPST``), ``EXIST``, ``PRON``,
   ``VERB``, ``NOUN``, and ``NUM``.
3. A manually verified Public-Domain Horner NT diagnostic suite covering all
   four systematic failure families observed in earlier analyzers.
4. A full-corpus Horner NT systematic error census across all 7,901 verses.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from zetodos_thomas.coptic.horner_norm import (
    extract_horner_bound_groups,
    normalize_horner_bound_group,
)
from zetodos_thomas.coptic.neural_analyzer import (
    NeuralCopticAnalyzer,
    is_known_greek_loan_morpheme,
    normalized_char_edit_distance,
)
from zetodos_thomas.ingest.dilley_thomas import load_thomas_corpus
from zetodos_thomas.ingest.scriptorium_lit import (
    BoundGroupRecord,
    ScriptoriumSentence,
)
from zetodos_thomas.schemas.linguistic import CopticUnit

HIGH_IMPACT_POS_CLASSES: dict[str, frozenset[str]] = {
    "NEG": frozenset({"NEG", "ANEGPST", "ANEGJUS", "ANEGOPT", "ANEGAOR", "ANEGCOND"}),
    "EXIST": frozenset({"EXIST"}),
    "PRON": frozenset({"PPERS", "PPERO", "PPOS", "PPERI", "PDEM", "PINT"}),
    "VERB": frozenset({"V", "VSTAT", "VIMP", "VBD"}),
    "NOUN": frozenset({"N", "NPROP"}),
    "NUM": frozenset({"NUM"}),
}

_ANEGOPT_PPOS_FORMS: frozenset[str] = frozenset({"ⲛⲉⲩ", "ⲛⲉⲧⲛ", "ⲛⲉⲛ", "ⲛⲉϥ", "ⲛⲉⲥ"})
_EXIST_OBJ_FORMS: frozenset[str] = frozenset({"ϭⲟⲙ", "ϣϭⲟⲙ", "ⲗⲁⲁⲩ"})
_UNNORM_HORNER_EI: frozenset[str] = frozenset({"ⲓⲙⲉ", "ⲓⲱⲣϩ", "ⲓⲣⲉ", "ⲓⲛⲉ"})
_DEMOTIC_NON_H_RE = re.compile(r"[ϣϥϧϫϭϯ]")


@dataclass(frozen=True, slots=True)
class ClassEvalMetrics:
    """Exact match accuracy on bound groups containing a specific POS class."""

    count: int
    exact_seg: float
    exact_norm_pos: float
    exact_full: float


@dataclass(frozen=True, slots=True)
class DetailedAnalyzerReport:
    """Comprehensive analyzer evaluation across general and high-impact dimensions."""

    bound_group_count: int
    exact_seg_match: float
    exact_norm_pos_match: float
    exact_lem_match: float
    exact_pos_match: float
    exact_full_match: float
    morpheme_f1: float
    char_conservation_rate: float
    class_metrics: dict[str, ClassEvalMetrics]

    @property
    def composite_gate_score(self) -> float:
        """Weighted gate balancing overall accuracy and high-impact grammar."""
        fallback = self.exact_norm_pos_match
        neg = (
            self.class_metrics["NEG"].exact_norm_pos
            if self.class_metrics.get("NEG", ClassEvalMetrics(0, 0, 0, 0)).count > 0
            else fallback
        )
        exist = (
            self.class_metrics["EXIST"].exact_norm_pos
            if self.class_metrics.get("EXIST", ClassEvalMetrics(0, 0, 0, 0)).count > 0
            else fallback
        )
        verb = (
            self.class_metrics["VERB"].exact_norm_pos
            if self.class_metrics.get("VERB", ClassEvalMetrics(0, 0, 0, 0)).count > 0
            else fallback
        )
        return round(
            0.25 * self.exact_seg_match
            + 0.35 * self.exact_full_match
            + 0.15 * neg
            + 0.15 * exist
            + 0.10 * verb,
            5,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "bound_group_count": self.bound_group_count,
            "exact_seg_match": self.exact_seg_match,
            "exact_norm_pos_match": self.exact_norm_pos_match,
            "exact_lem_match": self.exact_lem_match,
            "exact_pos_match": self.exact_pos_match,
            "exact_full_match": self.exact_full_match,
            "morpheme_f1": self.morpheme_f1,
            "char_conservation_rate": self.char_conservation_rate,
            "composite_gate_score": self.composite_gate_score,
            "class_metrics": {k: asdict(v) for k, v in self.class_metrics.items()},
        }


def evaluate_analyzer_detailed(
    analyzer: NeuralCopticAnalyzer,
    sentences: Sequence[ScriptoriumSentence],
    *,
    use_orig_group: bool = True,
    batch_size: int = 512,
    beam_size: int = 3,
    known_greek_bare_words: Collection[str] | None = None,
) -> DetailedAnalyzerReport:
    """Evaluate an analyzer across seg/norm/lem/pos/full and high-impact classes."""
    seqs = [
        [g.orig_group if use_orig_group else g.norm_group for g in s.groups]
        for s in sentences
    ]
    preds = analyzer.analyze_group_sequences(
        seqs,
        batch_size=batch_size,
        beam_size=beam_size,
        known_greek_bare_words=known_greek_bare_words,
    )

    tot_bg = 0
    seg_ok = 0
    np_ok = 0
    lem_ok = 0
    pos_ok = 0
    full_ok = 0
    char_ok = 0
    gold_m = 0
    pred_m = 0
    match_m = 0

    cls_tot: dict[str, int] = {k: 0 for k in HIGH_IMPACT_POS_CLASSES}
    cls_seg: dict[str, int] = {k: 0 for k in HIGH_IMPACT_POS_CLASSES}
    cls_np: dict[str, int] = {k: 0 for k in HIGH_IMPACT_POS_CLASSES}
    cls_full: dict[str, int] = {k: 0 for k in HIGH_IMPACT_POS_CLASSES}

    for sent, pred_sent in zip(sentences, preds, strict=True):
        for g_rec, p_morphs in zip(sent.groups, pred_sent, strict=True):
            tot_bg += 1
            raw_in = g_rec.orig_group if use_orig_group else g_rec.norm_group
            g_norms = [m[0] for m in g_rec.morphemes]
            g_lems = [m[1] for m in g_rec.morphemes]
            g_poss = [m[2] for m in g_rec.morphemes]
            g_np = [(m[0], m[2]) for m in g_rec.morphemes]
            g_full = [(m[0], m[1], m[2]) for m in g_rec.morphemes]

            p_norms = [m[0] for m in p_morphs]
            p_lems = [m[1] for m in p_morphs]
            p_poss = [m[2] for m in p_morphs]
            p_np = [(m[0], m[2]) for m in p_morphs]

            is_seg = p_norms == g_norms
            is_np = p_np == g_np
            is_full = p_morphs == g_full
            if is_seg:
                seg_ok += 1
            if is_np:
                np_ok += 1
            if p_lems == g_lems:
                lem_ok += 1
            if p_poss == g_poss:
                pos_ok += 1
            if is_full:
                full_ok += 1

            joined_pred = "".join(p_norms)
            if normalized_char_edit_distance(raw_in, joined_pred) <= 2:
                char_ok += 1

            gold_m += len(g_norms)
            pred_m += len(p_norms)
            rem = list(g_norms)
            for pn in p_norms:
                if pn in rem:
                    rem.remove(pn)
                    match_m += 1

            g_pos_set = set(g_poss)
            for cls_name, pos_tags in HIGH_IMPACT_POS_CLASSES.items():
                if g_pos_set & pos_tags:
                    cls_tot[cls_name] += 1
                    if is_seg:
                        cls_seg[cls_name] += 1
                    if is_np:
                        cls_np[cls_name] += 1
                    if is_full:
                        cls_full[cls_name] += 1

    denom = max(tot_bg, 1)
    f1 = (2.0 * match_m / (gold_m + pred_m)) if (gold_m + pred_m) else 0.0
    class_metrics = {
        k: ClassEvalMetrics(
            count=cls_tot[k],
            exact_seg=round(cls_seg[k] / max(cls_tot[k], 1), 5),
            exact_norm_pos=round(cls_np[k] / max(cls_tot[k], 1), 5),
            exact_full=round(cls_full[k] / max(cls_tot[k], 1), 5),
        )
        for k in HIGH_IMPACT_POS_CLASSES
    }
    return DetailedAnalyzerReport(
        bound_group_count=tot_bg,
        exact_seg_match=round(seg_ok / denom, 5),
        exact_norm_pos_match=round(np_ok / denom, 5),
        exact_lem_match=round(lem_ok / denom, 5),
        exact_pos_match=round(pos_ok / denom, 5),
        exact_full_match=round(full_ok / denom, 5),
        morpheme_f1=round(f1, 5),
        char_conservation_rate=round(char_ok / denom, 5),
        class_metrics=class_metrics,
    )


@dataclass(frozen=True, slots=True)
class HornerDiagnosticCase:
    """One manually verified Public-Domain Horner NT bound-group check."""

    case_id: str
    unit_id: str
    raw_text: str
    raw_group: str
    occurrence: int  # 0-based index among matching raw_group tokens in verse
    required_norm_pos: tuple[tuple[str, str], ...]  # exact or subset when partial
    exact_match: bool = True
    description: str = ""


# 17 manually verified Public-Domain Horner NT cases targeting every systematic
# analyzer failure class (ANEGOPT, single-ⲙ EXIST, double-ⲙ EXIST, Horner ⲉⲓ->ⲓ,
# fused APST+ART+N, and prefix-shifted Greek loanword boundaries).
HORNER_NT_DIAGNOSTIC_CASES: tuple[HornerDiagnosticCase, ...] = (
    HornerDiagnosticCase(
        case_id="luke_8_10_anegopt_iorh",
        unit_id="luke.8.10",
        raw_text=(
            "ⲛ̅ⲧⲟϥ ⲇⲉ ⲡⲉϫⲁϥ ⲛⲁⲩ ϫⲉ ⲛ̅ⲧⲁⲩⲧⲁⲁⲥ ⲛⲏⲧⲛ̅ ⲉⲉ͡ⲓⲙⲉ ⲉⲡⲙⲩⲥⲧⲏⲣⲓⲟⲛ "
            "ⲛ̅ⲧⲙⲛ̅ⲧⲉⲣⲟ ⲙ̅ⲡⲛⲟⲩⲧⲉ. ⲉⲓ̈ϣⲁϫⲉ ⲇⲉ ⲛⲙ̅ⲡⲕⲉⲥⲉⲉⲡⲉ ϩⲛ̅ϩⲉⲛⲡⲁⲣⲁⲃⲟⲗⲏ "
            "ϫⲉⲕⲁⲥ ⲉⲩⲉⲛⲁⲩ ⲛ̅ⲛⲉⲩⲓ̈ⲱⲣϩ̅ ⲁⲩⲱ ⲉⲩⲥⲱⲧⲙ̅ ⲛ̅ⲛⲉⲩⲓ̈ⲙⲉ."
        ),
        raw_group="ⲛⲛⲉⲩⲓⲱⲣϩ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲩ", "PPERS"), ("ⲉⲓⲱⲣϩ", "V")),
        description="ANEGOPT + Horner ⲓⲱⲣϩ -> ⲉⲓⲱⲣϩ (Luke 8:10)",
    ),
    HornerDiagnosticCase(
        case_id="luke_8_10_anegopt_ime",
        unit_id="luke.8.10",
        raw_text=(
            "ⲛ̅ⲧⲟϥ ⲇⲉ ⲡⲉϫⲁϥ ⲛⲁⲩ ϫⲉ ⲛ̅ⲧⲁⲩⲧⲁⲁⲥ ⲛⲏⲧⲛ̅ ⲉⲉ͡ⲓⲙⲉ ⲉⲡⲙⲩⲥⲧⲏⲣⲓⲟⲛ "
            "ⲛ̅ⲧⲙⲛ̅ⲧⲉⲣⲟ ⲙ̅ⲡⲛⲟⲩⲧⲉ. ⲉⲓ̈ϣⲁϫⲉ ⲇⲉ ⲛⲙ̅ⲡⲕⲉⲥⲉⲉⲡⲉ ϩⲛ̅ϩⲉⲛⲡⲁⲣⲁⲃⲟⲗⲏ "
            "ϫⲉⲕⲁⲥ ⲉⲩⲉⲛⲁⲩ ⲛ̅ⲛⲉⲩⲓ̈ⲱⲣϩ̅ ⲁⲩⲱ ⲉⲩⲥⲱⲧⲙ̅ ⲛ̅ⲛⲉⲩⲓ̈ⲙⲉ."
        ),
        raw_group="ⲛⲛⲉⲩⲓⲙⲉ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲩ", "PPERS"), ("ⲉⲓⲙⲉ", "V")),
        description="ANEGOPT + Horner ⲓⲙⲉ -> ⲉⲓⲙⲉ (Luke 8:10)",
    ),
    HornerDiagnosticCase(
        case_id="luke_22_67_anegopt_pisteue",
        unit_id="luke.22.67",
        raw_text=(
            "ⲉⲩϫⲱ ⲙ̅ⲙⲟⲥ ϫⲉ. ⲛ̅ⲧⲟⲕ ⲡⲉ ⲡⲉⲭ̅ⲥ̅ ⲁϫⲓⲥ ⲛⲁⲛ. "
            "ⲡⲉϫⲁϥ ⲇⲉ ⲛⲁⲩ ϫⲉ. ⲉⲓ̈ϣⲁⲛϫⲟⲟⲥ ⲛⲏⲧⲛ̅ ⲛ̅ⲛⲉⲧⲛⲡⲓⲥⲧⲉⲩⲉ."
        ),
        raw_group="ⲛⲛⲉⲧⲛⲡⲓⲥⲧⲉⲩⲉ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲧⲛ", "PPERS"), ("ⲡⲓⲥⲧⲉⲩⲉ", "V")),
        description="ANEGOPT + Greek loan verb ⲡⲓⲥⲧⲉⲩⲉ (Luke 22:67)",
    ),
    HornerDiagnosticCase(
        case_id="acts_13_41_anegopt_pisteue",
        unit_id="acts.13.41",
        raw_text=(
            "ϫⲉ ⲁⲛⲁⲩ ⲛ̅ⲕⲁⲧⲁⲫⲣⲟⲛⲓⲧⲏⲥ ⲛ̅ⲧⲉⲧⲛ̅ⲣ̅ϣⲡⲏⲣⲉ ⲛ̅ⲧⲉⲧⲛ̅ⲧⲁⲕⲟ. "
            "ϫⲉ ϯⲛⲁⲣ̅ⲟⲩϩⲱⲃ ⲁⲛⲟⲕ ϩⲛ̅ⲛⲉⲧⲛ̅ϩⲟⲟⲩ. "
            "ⲟⲩϩⲱⲃ ⲛ̅ⲛⲉⲧⲛ̅ⲡⲓⲥⲧⲉⲩⲉ ⲉⲣⲟϥ ⲉⲣϣⲁⲛⲟⲩⲁ ϫⲟⲟϥ ⲛⲏⲧⲛ̅."
        ),
        raw_group="ⲛⲛⲉⲧⲛⲡⲓⲥⲧⲉⲩⲉ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲧⲛ", "PPERS"), ("ⲡⲓⲥⲧⲉⲩⲉ", "V")),
        description="ANEGOPT + Greek loan verb ⲡⲓⲥⲧⲉⲩⲉ (Acts 13:41)",
    ),
    HornerDiagnosticCase(
        case_id="2john_1_8_anegopt_sorm",
        unit_id="2john.1.8",
        raw_text=(
            "ϯϩⲧⲏⲧⲛ̅ ⲉⲣⲱⲧⲛ̅ ϫⲉⲕⲁⲥ ⲛ̅ⲛⲉⲧⲛ̅ⲥⲱⲣⲙ̅ ⲛ̅ⲛⲉϩⲃⲏⲩⲉ ⲛ̅ⲧⲁⲛⲛⲁⲁⲩ. "
            "ⲁⲗⲗⲁ ϫⲉ ⲉⲧⲉⲧⲛⲉϫⲓ ⲙ̅ⲡⲃⲉⲕⲉ ⲉⲧϫⲏⲕ ⲉⲃⲟⲗ."
        ),
        raw_group="ⲛⲛⲉⲧⲛⲥⲱⲣⲙ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲧⲛ", "PPERS"), ("ⲥⲱⲣⲙ", "V")),
        description="ANEGOPT + native verb ⲥⲱⲣⲙ (2 John 1:8)",
    ),
    HornerDiagnosticCase(
        case_id="1cor_11_32_anegopt_tcaeion",
        unit_id="1corinthians.11.32",
        raw_text=(
            "ⲉⲩⲕⲣⲓⲛⲉ ⲇⲉ ⲙ̅ⲙⲟⲛ ⲉⲃⲟⲗ ϩⲓⲧⲙ̅ⲡϫⲟⲉⲓⲥ. ⲉⲩϯⲥⲃⲱ ⲛⲁⲛ ϫⲉ ⲛ̅ⲛⲉⲩⲧϭⲁⲉⲓⲟⲛ ⲙⲛ̅ⲡⲕⲟⲥⲙⲟⲥ"
        ),
        raw_group="ⲛⲛⲉⲩⲧϭⲁⲉⲓⲟⲛ",
        occurrence=0,
        required_norm_pos=(("ⲛⲛⲉ", "ANEGOPT"), ("ⲩ", "PPERS")),
        exact_match=False,
        description="ANEGOPT + native verb+suffix ⲧϭⲁⲉⲓⲟⲛ (1 Cor 11:32)",
    ),
    HornerDiagnosticCase(
        case_id="john_3_5_exist_single_m",
        unit_id="john.3.5",
        raw_text=(
            "ⲁϥⲟⲩⲱϣⲃ̅ ⲛ̅ϭⲓⲓ̅ⲥ̅. ϫⲉ ϩⲁⲙⲏⲛ ϩⲁⲙⲏⲛ ϯϫⲱ ⲙ̅ⲙⲟⲥ ⲛⲁⲕ ϫⲉ "
            "ⲉⲩⲧⲙ̅ϫⲡⲉⲟⲩⲁ ⲉⲃⲟⲗ ϩⲛ̅ⲟⲩⲙⲟⲟⲩ ⲛⲙ̅ⲟⲩⲡⲛ̅ⲁ. "
            "ⲙⲛ̅ϭⲟⲙ ⲙ̅ⲙⲟϥ ⲉⲉ͡ⲓ ⲉϩⲟⲩⲛ ⲉⲧⲙⲛ̅ⲧⲉⲣⲟ ⲙ̅ⲡⲛⲟⲩⲧⲉ."
        ),
        raw_group="ⲙⲛϭⲟⲙ",
        occurrence=0,
        required_norm_pos=(("ⲙⲛ", "EXIST"), ("ϭⲟⲙ", "N")),
        description="Single-ⲙ negative EXIST ⲙⲛϭⲟⲙ (John 3:5)",
    ),
    HornerDiagnosticCase(
        case_id="john_7_7_exist_sent_initial",
        unit_id="john.7.7",
        raw_text=(
            "ⲙⲛϣϭⲟⲙ ⲉⲧⲣⲉⲡⲕⲟⲥⲙⲟⲥ ⲙⲉⲥⲧⲉⲧⲏⲩⲧⲛ̅ ⲁⲛⲟⲕ ⲇⲉ ϥⲙⲟⲥⲧⲉ ⲙ̅ⲙⲟⲓ̈ "
            "ϫⲉ ϯⲣ̅ⲙⲛ̅ⲧⲣⲉ ⲁⲛⲟⲕ ⲉⲧⲃⲏⲏⲧϥ̅ ϫⲉ ⲛⲉϥϩⲃⲏⲩⲉ ⲥⲉϩⲟⲟⲩ."
        ),
        raw_group="ⲙⲛϣϭⲟⲙ",
        occurrence=0,
        required_norm_pos=(("ⲙⲛ", "EXIST"), ("ϣϭⲟⲙ", "N")),
        description="Sentence-initial single-ⲙ negative EXIST ⲙⲛϣϭⲟⲙ (John 7:7)",
    ),
    HornerDiagnosticCase(
        case_id="1cor_10_21_exist_sent_initial",
        unit_id="1corinthians.10.21",
        raw_text=(
            "ⲙⲛ̅ϣϭⲟⲙ ⲙ̅ⲙⲱⲧⲛ̅ ⲉⲥⲉⲡⲁⲡⲟⲧ ⲙ̅ⲡϫⲟⲉⲓⲥ. "
            "ⲁⲩⲱ ⲡⲁⲡⲟⲧ ⲛ̅ⲛ̅ⲇⲁⲓⲙⲟⲛⲓⲟⲛ. "
            "ⲙⲛ̅ϣϭⲟⲙ ⲙ̅ⲙⲱⲧⲛ̅ ⲉϫⲓ ⲛ̅ⲧⲉⲧⲣⲁⲡⲉⲍⲁ ⲙ̅ⲡϫⲟⲉⲓⲥ."
        ),
        raw_group="ⲙⲛϣϭⲟⲙ",
        occurrence=0,
        required_norm_pos=(("ⲙⲛ", "EXIST"), ("ϣϭⲟⲙ", "N")),
        description="Sentence-initial single-ⲙ EXIST ⲙⲛϣϭⲟⲙ (1 Cor 10:21)",
    ),
    HornerDiagnosticCase(
        case_id="james_4_2_exist_medial",
        unit_id="james.4.2",
        raw_text=(
            "ⲧⲉⲧⲛ̅ⲉⲡⲓⲑⲩⲙⲉⲓ ⲁⲩⲱ ⲙⲛ̅ⲧⲏⲧⲛ̅. ⲧⲉⲧⲛ̅ϩⲱⲧⲃ̅. ⲧⲉⲧⲛ̅ⲕⲱϩ. "
            "ⲙⲛ̅ϭⲟⲙ ⲙ̅ⲙⲱⲧⲛ̅ ⲙ̅ⲙⲁⲧⲉ. ⲧⲉⲧⲛ̅ⲙⲓϣⲉ ⲁⲩⲱ ⲧⲉⲧⲛ̅ⲣ̅ⲡⲟⲗⲉⲙⲟⲥ."
        ),
        raw_group="ⲙⲛϭⲟⲙ",
        occurrence=0,
        required_norm_pos=(("ⲙⲛ", "EXIST"), ("ϭⲟⲙ", "N")),
        description="Medial single-ⲙ negative EXIST ⲙⲛϭⲟⲙ (James 4:2)",
    ),
    HornerDiagnosticCase(
        case_id="luke_8_13_exist_fused_noun",
        unit_id="luke.8.13",
        raw_text=(
            "ⲛⲉⲧϩⲓϫⲛ̅ⲧⲡⲉⲧⲣⲁ ⲇⲉ <ⲛⲉ> ⲛⲁⲉⲓ ⲉϣⲁⲩⲥⲱⲧⲙ̅ ⲛⲥⲉϣⲉⲡⲡϣⲁϫⲉ ⲉⲣⲟⲟⲩ "
            "ϩⲛ̅ⲟⲩⲣⲁϣⲉ. ⲛⲁⲉⲓ ⲇⲉ ⲙ̅ⲙⲛ̅ⲧⲟⲩⲛⲟⲩⲛⲉ ⲙ̅ⲙⲁⲩ ⲉϣⲁⲩⲡⲓⲥⲧⲉⲩⲉ ⲡⲣⲟⲥⲟⲩⲟⲉⲓϣ."
        ),
        raw_group="ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ",
        occurrence=0,
        required_norm_pos=(("ⲙⲛⲧ", "EXIST"), ("ⲟⲩ", "PPERO"), ("ⲛⲟⲩⲛⲉ", "N")),
        description="Horner double-ⲙ fused possessive EXIST ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ (Luke 8:13)",
    ),
    HornerDiagnosticCase(
        case_id="john_8_34_horner_ire",
        unit_id="john.8.34",
        raw_text=(
            "ⲁϥⲟⲩⲱϣⲃ̅ ⲛ̅ϭⲓⲓ̅ⲥ̅. ϫⲉ ϩⲁⲙⲏⲛ ϩⲁⲙⲏⲛ ϯϫⲱ ⲙ̅ⲙⲟⲥ ⲛⲏⲧⲛ̅ ϫⲉ "
            "ⲡⲉⲧⲓⲣⲉ ⲙ̅ⲡⲛⲟⲃⲉ ϥⲟ ⲛ̅ϩⲙ̅ϩⲁⲗ ⲙ̅ⲡⲛⲟⲃⲉ."
        ),
        raw_group="ⲡⲉⲧⲓⲣⲉ",
        occurrence=0,
        required_norm_pos=(("ⲡ", "ART"), ("ⲉⲧ", "CREL"), ("ⲉⲓⲣⲉ", "V")),
        description="Horner ⲓⲣⲉ -> ⲉⲓⲣⲉ normalization (John 8:34)",
    ),
    HornerDiagnosticCase(
        case_id="luke_8_5_fused_apst_art_birds",
        unit_id="luke.8.5",
        raw_text=(
            "ϫⲉ ⲁϥⲉ͡ⲓ ⲉⲃⲟⲗ ⲛ̅ϭⲓⲡⲉⲧϫⲟ ⲉⲧϫⲉⲡⲉϥϭⲣⲟϭ. ⲁⲩⲱ ϩⲙ̅ⲡⲧⲣⲉϥϫⲟ. "
            "ⲁϩⲟⲓ̈ⲛⲉ ϩⲉ ϩⲁⲧⲛⲧⲉϩⲓⲏ ⲁⲩϩⲟⲙⲟⲩ ⲁⲛϩⲁⲗⲁⲧⲉ ⲛ̅ⲧⲡⲉ ⲟⲩⲟⲙⲟⲩ."
        ),
        raw_group="ⲁⲛϩⲁⲗⲁⲧⲉ",
        occurrence=0,
        required_norm_pos=(("ⲁ", "APST"), ("ⲛ", "ART"), ("ϩⲁⲗⲁⲧⲉ", "N")),
        description="Fused APST+ART+N ⲁⲛϩⲁⲗⲁⲧⲉ (Luke 8:5)",
    ),
    HornerDiagnosticCase(
        case_id="matt_13_41_loan_skandalon",
        unit_id="matthew.13.41",
        raw_text=(
            "ⲡϣⲏⲣⲉ ⲙⲡⲣⲱⲙⲉ ⲛⲁϫⲟⲟⲩ ⲛⲛⲉϥⲁⲅⲅⲉⲗⲟⲥ. ⲛⲥⲉⲥⲱⲟⲩϩ ⲉϩⲟⲩⲛ ⲉⲃⲟⲗ "
            "ϩⲛⲧⲉϥⲙⲛⲧⲣⲣⲟ ⲛⲛⲉⲥⲕⲁⲛⲇⲁⲗⲟⲛ ⲧⲏⲣⲟⲩ ⲙⲛⲛⲉⲧⲉⲓⲣⲉ ⲛⲧⲁⲛⲟⲙⲓⲁ."
        ),
        raw_group="ⲛⲛⲉⲥⲕⲁⲛⲇⲁⲗⲟⲛ",
        occurrence=0,
        required_norm_pos=(("ⲥⲕⲁⲛⲇⲁⲗⲟⲛ", "N"),),
        exact_match=False,
        description="Intact Greek loanword ⲥⲕⲁⲛⲇⲁⲗⲟⲛ (Matt 13:41)",
    ),
    HornerDiagnosticCase(
        case_id="1cor_14_7_loan_apsychon",
        unit_id="1corinthians.14.7",
        raw_text=("ⲉϣⲱⲡⲉ ⲣⲱ ⲛ̅ⲁⲯⲩⲭⲟⲛ ⲉⲩϯ ⲛ̅ⲧⲉⲩⲥⲙⲏ. ⲉⲓⲧⲉ ⲟⲩⲥⲏⲃⲉ ⲛ̅ϫⲱ. ⲉⲓⲧⲉ ⲟⲩⲕⲓⲑⲁⲣⲁ."),
        raw_group="ⲛⲁⲯⲩⲭⲟⲛ",
        occurrence=0,
        required_norm_pos=(("ⲛ", "ART"), ("ⲁⲯⲩⲭⲟⲛ", "N")),
        exact_match=False,
        description="Intact Greek loanword ⲁⲯⲩⲭⲟⲛ (1 Cor 14:7)",
    ),
    HornerDiagnosticCase(
        case_id="1cor_16_21_loan_aspasmos",
        unit_id="1corinthians.16.21",
        raw_text="ⲡⲁⲥⲡⲁⲥⲙⲟⲥ ⲉⲛⲧⲁⲓ̈ⲥϩⲁⲉⲓϥ ⲛ̅ⲧⲁϭⲓϫ ⲡⲁⲩⲗⲟⲥ.",
        raw_group="ⲡⲁⲥⲡⲁⲥⲙⲟⲥ",
        occurrence=0,
        required_norm_pos=(("ⲡ", "ART"), ("ⲁⲥⲡⲁⲥⲙⲟⲥ", "N")),
        description="Intact Greek loanword ⲁⲥⲡⲁⲥⲙⲟⲥ (1 Cor 16:21)",
    ),
    HornerDiagnosticCase(
        case_id="acts_15_35_loan_euaggelize",
        unit_id="acts.15.35",
        raw_text=(
            "ⲡⲁⲩⲗⲟⲥ ⲇⲉ ⲙⲛ̅ⲃⲁⲣⲛⲁⲃⲁⲥ ⲛⲉⲩϣⲟⲟⲡ ⲡⲉ ϩⲛⲧⲁⲛⲧⲓⲟⲭⲓⲁ. "
            "ⲉⲩϯⲥⲃⲱ ⲁⲩⲱ ⲉⲩⲉⲩⲁⲅⲅⲉⲗⲓⲍⲉ ⲙⲛ̅ϩⲉⲛⲕⲉⲙⲏⲏϣⲉ ⲙ̅ⲡϣⲁϫⲉ ⲙ̅ⲡⲛⲟⲩⲧⲉ."
        ),
        raw_group="ⲉⲩⲉⲩⲁⲅⲅⲉⲗⲓⲍⲉ",
        occurrence=0,
        required_norm_pos=(("ⲉⲩⲁⲅⲅⲉⲗⲓⲍⲉ", "V"),),
        exact_match=False,
        description="Intact Greek loan verb ⲉⲩⲁⲅⲅⲉⲗⲓⲍⲉ (Acts 15:35)",
    ),
    HornerDiagnosticCase(
        case_id="acts_18_21_loan_ephesos",
        unit_id="acts.18.21",
        raw_text=("ⲉϣⲱⲡⲉ ⲡⲟⲩⲱϣ ⲙ̅ⲡⲛⲟⲩⲧⲉ ⲡⲉ. ⲁϥⲃⲱⲕ ⲉⲃⲟⲗ ϩⲛ̅ⲧⲉⲫⲉⲥⲟⲥ"),
        raw_group="ϩⲛⲧⲉⲫⲉⲥⲟⲥ",
        occurrence=0,
        required_norm_pos=(("ⲉⲫⲉⲥⲟⲥ", "NPROP"),),
        exact_match=False,
        description="Intact Greek proper noun ⲉⲫⲉⲥⲟⲥ (Acts 18:21)",
    ),
)


@dataclass(frozen=True, slots=True)
class HornerDiagnosticResult:
    """Result of running the manually verified Horner NT diagnostic suite."""

    passed: int
    total: int
    pass_rate: float
    failures: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "total": self.total,
            "pass_rate": self.pass_rate,
            "failures": list(self.failures),
        }


def evaluate_horner_diagnostic(
    analyzer: NeuralCopticAnalyzer,
    *,
    cases: Sequence[HornerDiagnosticCase] = HORNER_NT_DIAGNOSTIC_CASES,
    beam_size: int = 5,
    known_greek_bare_words: Collection[str] | None = None,
) -> HornerDiagnosticResult:
    """Evaluate analyzer on the manually verified Horner NT diagnostic fixture."""
    seqs = [extract_horner_bound_groups(c.raw_text) for c in cases]
    preds = analyzer.analyze_group_sequences(
        seqs,
        batch_size=64,
        beam_size=beam_size,
        known_greek_bare_words=known_greek_bare_words,
    )
    passed = 0
    failures: list[dict[str, object]] = []
    for case, bgs, pred_sent in zip(cases, seqs, preds, strict=True):
        matches = [i for i, bg in enumerate(bgs) if bg == case.raw_group]
        if case.occurrence >= len(matches):
            failures.append(
                {
                    "case_id": case.case_id,
                    "error": f"target group {case.raw_group!r} not found in {bgs}",
                }
            )
            continue
        idx = matches[case.occurrence]
        p_morphs = pred_sent[idx]
        p_np = tuple((m[0], m[2]) for m in p_morphs)
        if case.exact_match:
            ok = p_np == case.required_norm_pos
        else:
            ok = all(req in p_np for req in case.required_norm_pos)
            # For Greek loanword checks, also accept N/NPROP/V equivalence on exact norm
            if not ok and len(case.required_norm_pos) == 1:
                req_norm, req_pos = case.required_norm_pos[0]
                if req_pos in {"N", "NPROP"}:
                    ok = any(pn == req_norm and pp in {"N", "NPROP"} for pn, pp in p_np)
        if ok:
            passed += 1
        else:
            failures.append(
                {
                    "case_id": case.case_id,
                    "unit_id": case.unit_id,
                    "raw_group": case.raw_group,
                    "expected": list(case.required_norm_pos),
                    "predicted": list(p_np),
                    "description": case.description,
                }
            )
    total = len(cases)
    return HornerDiagnosticResult(
        passed=passed,
        total=total,
        pass_rate=round(passed / max(total, 1), 5),
        failures=tuple(failures),
    )


@dataclass(frozen=True, slots=True)
class HornerNtCensusReport:
    """Systematic error census over all re-segmented Horner NT verses."""

    total_verses: int
    misparsed_anegopt: int
    mistagged_exist: int
    unnormalized_horner_ei: int
    broken_loanword_boundaries: int
    samples: dict[str, list[str]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_horner_nt_units(
    units: Sequence[CopticUnit],
    *,
    known_greek_bare_words: Collection[str],
) -> HornerNtCensusReport:
    """Measure the 4 systematic analyzer error families across Horner NT."""
    known = (
        known_greek_bare_words
        if isinstance(known_greek_bare_words, frozenset)
        else frozenset(known_greek_bare_words)
    )
    anegopt_s: list[str] = []
    exist_s: list[str] = []
    ei_s: list[str] = []
    loan_s: list[str] = []

    for u in units:
        ms = u.morphemes
        for i, m in enumerate(ms):
            # (a) Mis-parsed ANEGOPT: `ⲛ/PREP + ⲛⲉ*/PPOS + V` (or `ⲡⲓⲥⲧⲉⲩⲉ`/`ⲓⲙⲉ` as N)
            if (
                i + 2 < len(ms)
                and m.group_seq == ms[i + 1].group_seq == ms[i + 2].group_seq
                and m.norm == "ⲛ"
                and m.pos == "PREP"
                and ms[i + 1].norm in _ANEGOPT_PPOS_FORMS
                and ms[i + 1].pos == "PPOS"
                and (
                    ms[i + 2].pos == "V"
                    or ms[i + 2].norm in {"ⲡⲓⲥⲧⲉⲩⲉ", "ⲓⲙⲉ", "ⲉⲓⲙⲉ", "ⲓⲱⲣϩ", "ⲉⲓⲱⲣϩ"}
                )
            ):
                anegopt_s.append(
                    f"{u.unit_id}:{m.norm}/{m.pos}+{ms[i + 1].norm}/{ms[i + 1].pos}"
                    f"+{ms[i + 2].norm}/{ms[i + 2].pos}"
                )

            # (b) Mis-tagged EXIST: `ⲙⲛ/PREP + ϭⲟⲙ/ϣϭⲟⲙ/ⲗⲁⲁⲩ` in same bound group
            if (
                i + 1 < len(ms)
                and m.group_seq == ms[i + 1].group_seq
                and m.norm == "ⲙⲛ"
                and m.pos == "PREP"
                and ms[i + 1].norm in _EXIST_OBJ_FORMS
            ):
                exist_s.append(f"{u.unit_id}:{m.norm}/PREP+{ms[i + 1].norm}")

            # (c) Unnormalized Horner `ⲓⲙⲉ`/`ⲓⲱⲣϩ`/`ⲓⲣⲉ`/`ⲓⲛⲉ`
            if m.norm in _UNNORM_HORNER_EI and m.pos in {"V", "N"}:
                ei_s.append(f"{u.unit_id}:{m.norm}/{m.pos}")

            # (d) Boundary-shifted broken Greek loanword within a bound group
            if (
                i + 1 < len(ms)
                and m.group_seq == ms[i + 1].group_seq
                and len(m.norm) >= 2
                and len(ms[i + 1].norm) >= 5
                and not _DEMOTIC_NON_H_RE.search(ms[i + 1].norm)
                and not is_known_greek_loan_morpheme(ms[i + 1].norm, known, min_len=3)
            ):
                shifted = m.norm[-1] + ms[i + 1].norm
                if is_known_greek_loan_morpheme(shifted, known, min_len=6):
                    nxt_norm = ms[i + 1].norm
                    loan_s.append(
                        f"{u.unit_id}:{m.norm}+{nxt_norm}->{m.norm[:-1]}+{shifted}"
                    )

    return HornerNtCensusReport(
        total_verses=len(units),
        misparsed_anegopt=len(anegopt_s),
        mistagged_exist=len(exist_s),
        unnormalized_horner_ei=len(ei_s),
        broken_loanword_boundaries=len(loan_s),
        samples={
            "misparsed_anegopt": anegopt_s[:12],
            "mistagged_exist": exist_s[:12],
            "unnormalized_horner_ei": ei_s[:12],
            "broken_loanword_boundaries": loan_s[:12],
        },
    )


def load_thomas_eval_sentences(thomas_path: Path) -> list[ScriptoriumSentence]:
    """Build eval-only gold ScriptoriumSentence list from Dilley Thomas."""
    thomas = load_thomas_corpus(thomas_path)
    sents: list[ScriptoriumSentence] = []
    for unit in thomas.units:
        by_g: dict[int, list[tuple[str, str, str, str | None]]] = {}
        for m in unit.morphemes:
            if m.pos == "PUNCT":
                continue
            by_g.setdefault(m.group_seq, []).append((m.norm, m.lemma, m.pos, m.lang))
        groups: list[BoundGroupRecord] = []
        for g_seq in sorted(by_g):
            ms = by_g[g_seq]
            joined = normalize_horner_bound_group("".join(x[0] for x in ms))
            if joined:
                groups.append(
                    BoundGroupRecord(
                        orig_group=joined,
                        norm_group=joined,
                        morphemes=tuple(ms),
                    )
                )
        if groups:
            sents.append(
                ScriptoriumSentence(
                    doc_id=unit.unit_id,
                    corpus="dilley-thomas",
                    source_id=unit.source_id,
                    is_gold_seg=True,
                    is_gold_tag=True,
                    seg_quality="gold",
                    tag_quality="gold",
                    groups=tuple(groups),
                )
            )
    return sents
