# SPDX-License-Identifier: Apache-2.0
"""Per-occurrence Coptic->Greek loanword recall evaluator (evaluation-only).

Fixes two bugs in the legacy saying-level substring loanword metric:
1. Per-occurrence multiset consumption: if a loanword appears N times in a
   saying (e.g., ``ⲡⲁⲣⲁⲓⲧⲉⲓ`` 4x in ``thomas.64``), the output must contain N
   distinct matches — preventing a missed occurrence from hiding behind earlier
   occurrences in the same saying.
2. Accurate lemma + stem matching (using ``GreekInflector`` when available,
   plus clean Greek stem rules for vowel-grade verb inflections like
   ``τηρέω -> τηρήσεις`` and ``ἀρνέομαι -> ἀρνησάσθω``).
3. Tracks BOTH the 254 CCL content loanwords AND all 364 Dilley ``lang="Greek"``
   morphemes (broken down by content vs function/conjunction/particle).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from zetodos_thomas.coptic.representation import clean_coptic_token
from zetodos_thomas.greek.text import greekify_coptic, strip_greek_to_bare
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

CONTENT_LOAN_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VIMP", "ADV"}
)
FUNCTION_LOAN_POS: frozenset[str] = frozenset({"CONJ", "PTC", "PREP", "FM", "NEG"})


@dataclass(frozen=True, slots=True)
class LoanwordMiss:
    unit_id: str
    coptic_form: str
    coptic_pos: str
    expected_greek: str
    category: str  # "ccl_content" | "dilley_content" | "dilley_function"


@dataclass(frozen=True, slots=True)
class LoanwordAuditReport:
    ccl_content_hits: int
    ccl_content_total: int
    dilley_content_hits: int
    dilley_content_total: int
    dilley_function_hits: int
    dilley_function_total: int
    dilley_all_hits: int
    dilley_all_total: int
    misses: tuple[LoanwordMiss, ...]

    @property
    def ccl_content_recall(self) -> float:
        return (
            self.ccl_content_hits / self.ccl_content_total
            if self.ccl_content_total
            else 0.0
        )

    @property
    def dilley_all_recall(self) -> float:
        return (
            self.dilley_all_hits / self.dilley_all_total
            if self.dilley_all_total
            else 0.0
        )


def _expected_greek_bare(m: CopticMorpheme, ccl: CclLexicon) -> tuple[str | None, str]:
    """Return ``(ccl_greek_lemma_or_None, fallback_bare_greek)`` for a morpheme."""
    norm = clean_coptic_token(m.norm)
    lem = clean_coptic_token(m.lemma) or norm
    entries = ccl.resolve(norm=norm, lemma=lem, pos=m.pos, lang=m.lang)
    if entries:
        hint = entries[0].greek_lemma
        return hint, strip_greek_to_bare(hint)
    # Fallback bare Greek from Coptic form (stripping `ⲣ-` verb prefix & rough `ϩ-`)
    raw = norm
    if m.pos in {"V", "VIMP"} and raw.startswith("ⲣ") and len(raw) >= 4:
        raw = raw[1:]
    bare = greekify_coptic(raw).lstrip("ϩ")
    return None, bare


def _stem_variants(expected_bare: str) -> set[str]:
    """Return clean morphological stem prefixes for Greek inflection matching."""
    stems: set[str] = {expected_bare}
    # Strip standard Greek verb/noun inflectional endings to obtain the root stem
    for suf in (
        "εομαι",
        "αομαι",
        "οομαι",
        "ομαι",
        "ευω",
        "ιζω",
        "αζω",
        "εω",
        "αω",
        "οω",
        "ω",
        "ης",
        "ος",
        "ον",
        "ις",
        "μα",
        "α",
        "η",
    ):
        if len(expected_bare) > len(suf) + 2 and expected_bare.endswith(suf):
            root = expected_bare[: -len(suf)]
            if len(root) >= 3:
                stems.add(root)
                # Velar/labial aorist/oblique stem alternations (`διωκ`->`διωξ`,
                # `σαρξ`->`σαρκ`, `αρχ`->`αρξ`)
                if root.endswith(("κ", "γ", "χ")):
                    stems.add(root[:-1] + "ξ")
                elif root.endswith(("π", "β", "φ")):
                    stems.add(root[:-1] + "ψ")
    if expected_bare.endswith("ξ") and len(expected_bare) >= 4:
        stems.add(expected_bare[:-1] + "κ")
        stems.add(expected_bare[:-1] + "γ")
        stems.add(expected_bare[:-1] + "χ")
    if len(expected_bare) >= 5:
        stems.add(expected_bare[: max(3, len(expected_bare) - 2)])
    # Also include post-preverb core stem for augmented compound verbs
    # (`ἀναχωρέω`->`ἀνεχώρησεν`, `ἐπιθυμέω`->`ἐπεθύμησαν`)
    for pre in (
        "παρα",
        "κατα",
        "μετα",
        "ανα",
        "απο",
        "δια",
        "επι",
        "υπο",
        "συν",
        "προ",
    ):
        if expected_bare.startswith(pre) and len(expected_bare) >= len(pre) + 5:
            tail = expected_bare[len(pre) :]
            for suf in ("εομαι", "αομαι", "ομαι", "ευω", "ιζω", "εω", "αω", "ω"):
                if len(tail) > len(suf) + 2 and tail.endswith(suf):
                    core = tail[: -len(suf)]
                    if len(core) >= 3:
                        # Require preverb start + core stem checked together via prefix
                        stems.add(pre[:2] + core)
    return stems


def _build_output_token_pool(
    greek_text: str, inflector: GreekInflector | None
) -> list[tuple[str, set[str]]]:
    """Build per-token ``(bare_surface, analyzed_bare_lemmas)`` list for consumption."""
    pool: list[tuple[str, set[str]]] = []
    for raw_tok in greek_text.split():
        bare = strip_greek_to_bare(raw_tok)
        if not bare:
            continue
        lems: set[str] = {bare}
        if inflector is not None:
            for lem, _mf, _lp in inflector.analyze_surface(raw_tok):
                bl = strip_greek_to_bare(lem)
                if bl:
                    lems.add(bl)
        pool.append((bare, lems))
    return pool


def _consume_loan_match(
    expected_bare: str,
    pool: list[tuple[str, set[str]]],
    used: list[bool],
    *,
    is_function: bool = False,
) -> bool:
    """Consume ONE unused Greek output token matching ``expected_bare``."""
    stems = _stem_variants(expected_bare)
    # Pass 1: exact lemma/surface match
    for i, (surf, lems) in enumerate(pool):
        if used[i]:
            continue
        if expected_bare in lems or surf == expected_bare:
            used[i] = True
            return True
    if is_function:
        # Function words require exact or elided match (e.g. `αλλα` -> `αλλ`)
        elided = expected_bare[:-1] if len(expected_bare) >= 4 else expected_bare
        for i, (surf, _lems) in enumerate(pool):
            if used[i]:
                continue
            if surf == elided or surf.rstrip("’'") == elided:
                used[i] = True
                return True
        return False
    # Pass 2: stem-prefix match on surface or lemma (handles `τηρέω->τηρήσεις`,
    # `ἀρνέομαι->ἀρνησάσθω`, `παράγω->παράγοντες`)
    longest_stems = sorted(stems, key=len, reverse=True)
    for st in longest_stems:
        if len(st) < 3:
            continue
        for i, (surf, lems) in enumerate(pool):
            if used[i]:
                continue
            if surf.startswith(st) or any(lem.startswith(st) for lem in lems):
                used[i] = True
                return True
            # Handle syllabic/temporal augment on aorist/imperfect Greek verbs
            # (`ἐπεθύμησαν` for `επιθυμ`, `ἀνεχώρησεν` for `αναχωρ`, `παρῃτοῦντο`)
            if len(st) >= 4 and (st in surf or any(st in lem for lem in lems)):
                used[i] = True
                return True
    return False


def audit_loanwords_per_occurrence(
    units: list[CopticUnit],
    predictions: Mapping[str, str],
    *,
    ccl: CclLexicon,
    inflector: GreekInflector | None = None,
) -> LoanwordAuditReport:
    """Evaluate per-occurrence CCL content & Dilley Greek loanword recall."""
    ccl_hits = ccl_tot = 0
    dc_hits = dc_tot = 0
    df_hits = df_tot = 0
    misses: list[LoanwordMiss] = []

    for unit in units:
        hyp = predictions.get(unit.unit_id, "")
        # Separate consumption pools for CCL content vs full Dilley audit so each
        # metric enforces strict per-occurrence multiplicity independently.
        pool_ccl = _build_output_token_pool(hyp, inflector)
        used_ccl = [False] * len(pool_ccl)
        pool_dil = _build_output_token_pool(hyp, inflector)
        used_dil = [False] * len(pool_dil)

        for m in unit.morphemes:
            if m.pos == "PUNCT":
                continue
            ccl_hint, exp_bare = _expected_greek_bare(m, ccl)
            if ccl_hint is not None and m.lang == "Greek" and m.pos in CONTENT_LOAN_POS:
                ccl_tot += 1
                if _consume_loan_match(exp_bare, pool_ccl, used_ccl, is_function=False):
                    ccl_hits += 1
                else:
                    misses.append(
                        LoanwordMiss(
                            unit_id=unit.unit_id,
                            coptic_form=m.norm,
                            coptic_pos=m.pos,
                            expected_greek=ccl_hint,
                            category="ccl_content",
                        )
                    )
            if m.lang == "Greek":
                is_fn = m.pos in FUNCTION_LOAN_POS
                exp_disp = ccl_hint or exp_bare
                if is_fn:
                    df_tot += 1
                    if _consume_loan_match(
                        exp_bare, pool_dil, used_dil, is_function=True
                    ):
                        df_hits += 1
                    else:
                        misses.append(
                            LoanwordMiss(
                                unit_id=unit.unit_id,
                                coptic_form=m.norm,
                                coptic_pos=m.pos,
                                expected_greek=exp_disp,
                                category="dilley_function",
                            )
                        )
                else:
                    dc_tot += 1
                    if _consume_loan_match(
                        exp_bare, pool_dil, used_dil, is_function=False
                    ):
                        dc_hits += 1
                    else:
                        misses.append(
                            LoanwordMiss(
                                unit_id=unit.unit_id,
                                coptic_form=m.norm,
                                coptic_pos=m.pos,
                                expected_greek=exp_disp,
                                category="dilley_content",
                            )
                        )

    return LoanwordAuditReport(
        ccl_content_hits=ccl_hits,
        ccl_content_total=ccl_tot,
        dilley_content_hits=dc_hits,
        dilley_content_total=dc_tot,
        dilley_function_hits=df_hits,
        dilley_function_total=df_tot,
        dilley_all_hits=dc_hits + df_hits,
        dilley_all_total=dc_tot + df_tot,
        misses=tuple(misses),
    )


def summarize_loanword_misses(report: LoanwordAuditReport) -> dict[str, int]:
    """Count misses grouped by category."""
    return dict(Counter(m.category for m in report.misses))
