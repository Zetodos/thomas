# SPDX-License-Identifier: Apache-2.0
"""Alignment-consistent factored PBSMT phrase table extractor over local eflomal.

Strictly zero-leakage: trains ONLY on clean NT train (`clean_nt_train_ids`) +
clean Sahidic OT x Swete LXX + CCL/DDGLC loanword seeds. Every training unit
passes through `assert_clean_training_unit(...)`. Never imports `eval` or
`fragments`.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zetodos_thomas.align.lemma_aligner import coarse_coptic_pos, coarse_greek_pos
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    HoldoutValidationError,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import load_ot_swete_pairs
from zetodos_thomas.integrations.aligners.eflomal_adapter import align_eflomal
from zetodos_thomas.integrations.aligners.types import (
    AlignerConfig,
    BitextSentence,
)
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekUnit,
)

# MSD orientation indices (Moses msd-bidirectional-fe convention)
ORIENT_MONO = 0
ORIENT_SWAP = 1
ORIENT_DISC = 2

_ASCII_OCR_RE = re.compile(r"[A-Za-z0-9]")

# Coptic POS tags whose grammatical identity is preserved verbatim in source keys.
_EXPLICIT_CUE_POS: frozenset[str] = frozenset(
    {
        "APST",
        "FUT",
        "CPRET",
        "AAOR",
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "CREL",
        "CCIRC",
        "CFOC",
        "ACAUS",
        "ACOND",
        "ACOND_PPERS",
        "ACONJ",
        "ACONJ_PPERS",
        "AOPT",
        "AOPT_PPERS",
        "AJUS",
        "ALIM",
        "APREC",
        "AFUTCONJ",
        "VSTAT",
        "VIMP",
        "VBD",
        "V",
        "ART",
        "PPOS",
        "PDEM",
        "PPERS",
        "PPERO",
        "PPERI",
        "PINT",
        "PREP",
        "CONJ",
        "PTC",
        "EXIST",
        "COP",
        "NUM",
    }
)

# Content & polarity POS tags that must NEVER be silently deleted (no NULL target).
CONTENT_OR_NEG_COPTIC_POS: frozenset[str] = frozenset(
    {
        "N",
        "NPROP",
        "V",
        "VSTAT",
        "VIMP",
        "VBD",
        "ADV",
        "IMOD",
        "NUM",
        "EXIST",
        "NEG",
        "ANEGPST",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
    }
)

# Pure content POS tags eligible as a templated <SLOT> in factored morph templates.
_TEMPLATE_SLOT_COPTIC_TAGS: frozenset[str] = frozenset(
    {"N", "V", "VSTAT", "VIMP", "ADV"}
)
_TEMPLATE_SLOT_GREEK_POS: frozenset[str] = frozenset({"N-", "V-", "A-", "D-"})

_GREEK_ARTICLE_LEMMAS: frozenset[str] = frozenset({"ὁ"})

# Global prior smoothing strength (Dirichlet alpha) for MSD reordering probabilities.
_MSD_PRIOR_ALPHA = 0.5
_NULL_TOK = "<NULL>"


@dataclass(frozen=True)
class CopticFactoredToken:
    """One factored Coptic source token ready for alignment and PBSMT decoding."""

    orig_idx: int
    seq: int
    norm: str
    lemma: str
    pos: str
    cpos: str
    key: str  # canonical factored source token, e.g. `ϫⲱ|V`, `ⲡ_sg|ART`, `ⲁ|APST`
    lang: str | None = None


@dataclass(frozen=True)
class GreekPreparedToken:
    """One Greek target token with surface, alignment key, and full morph factor."""

    align_key: str  # lemma|gpos for eflomal alignment
    surface: str  # acute-normalized NFC Greek surface
    lemma: str
    morph: GreekMorphFeatures
    factor: str  # lemma|pos:slots


@dataclass(frozen=True)
class ExtractedPhraseOccurrence:
    """One Moses/Koehn alignment-consistent phrase span with MSD orientations."""

    f_start: int
    f_end: int  # inclusive
    e_start: int
    e_end: int  # inclusive
    internal_links: tuple[tuple[int, int], ...]
    lr_orient: int  # 0=M, 1=S, 2=D
    rl_orient: int  # 0=M, 1=S, 2=D


@dataclass(frozen=True)
class PhraseEntry:
    """One surface-target phrase pair with 4 Moses features + MSD reordering."""

    target_surfaces: tuple[str, ...]
    target_factors: tuple[str, ...]
    log_p_ef: float
    log_p_fe: float
    log_lex_ef: float
    log_lex_fe: float
    msd_lr: tuple[float, float, float]
    msd_rl: tuple[float, float, float]
    count_nt: float
    count_ot: float
    internal_links: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class FactoredPhraseEntry:
    """One factored lemma+morph target phrase pair realized via GreekInflector."""

    target_factors: tuple[str, ...]
    log_p_ef: float
    log_p_fe: float
    log_lex_ef: float
    log_lex_fe: float
    msd_lr: tuple[float, float, float]
    msd_rl: tuple[float, float, float]
    count_nt: float
    count_ot: float
    internal_links: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class MorphTemplateEntry:
    """Empirical factored morph template mapping a Coptic cue frame to Greek morph."""

    template_tokens: tuple[str, ...]
    slot_src_idx: int
    log_prob: float
    count_nt: float
    count_ot: float


def factored_coptic_token_key(m: CopticMorpheme) -> tuple[str, str, str, str]:
    """Return ``(norm, lemma, cpos, key)`` preserving key Coptic morph cues."""
    norm = normalize_coptic(m.norm).replace("\u2cff", "")
    lem = normalize_coptic(m.lemma).replace("\u2cff", "") or norm
    if not lem:
        return ("", "", "", "")

    pos = m.pos
    if pos == "ART":
        if lem == "ⲡ":
            tag_lem = "ⲡ_pl" if norm in {"ⲛ", "ⲛⲉ", "ⲙ"} else "ⲡ_sg"
        elif lem == "ⲟⲩ":
            tag_lem = "ⲟⲩ_pl" if norm == "ϩⲉⲛ" else "ⲟⲩ_sg"
        else:
            tag_lem = lem
        return (norm, lem, "ART", f"{tag_lem}|ART")

    if pos == "PPOS":
        num_sfx = "_pl" if norm.startswith("ⲛ") else "_sg"
        return (norm, lem, "PPOS", f"{lem}{num_sfx}|PPOS")

    if pos == "PDEM":
        num_sfx = "_pl" if norm.startswith("ⲛ") else "_sg"
        return (norm, lem, "PDEM", f"{lem}{num_sfx}|PDEM")

    if pos in {"N", "NPROP"}:
        return (norm, lem, "N", f"{lem}|N")

    if pos in {"ADV", "IMOD"}:
        return (norm, lem, "ADV", f"{lem}|ADV")

    if pos in _EXPLICIT_CUE_POS:
        return (norm, lem, pos, f"{lem}|{pos}")

    cpos = coarse_coptic_pos(pos)
    return (norm, lem, cpos, f"{lem}|{cpos}")


def coptic_source_tokens(
    morphemes: Sequence[CopticMorpheme],
) -> list[CopticFactoredToken]:
    """Convert Coptic morphemes to factored source tokens (dropping PUNCT only)."""
    out: list[CopticFactoredToken] = []
    for idx, m in enumerate(morphemes):
        if m.pos == "PUNCT":
            continue
        norm, lem, cpos, key = factored_coptic_token_key(m)
        if not key:
            continue
        seq_val = m.seq if m.seq >= 0 else idx
        out.append(
            CopticFactoredToken(
                orig_idx=idx,
                seq=seq_val,
                norm=norm,
                lemma=lem,
                pos=m.pos,
                cpos=cpos,
                key=key,
                lang=m.lang,
            )
        )
    return out


def prepare_greek_phrase_tokens(
    unit: GreekUnit,
    *,
    analyzer_inflector: GreekInflector | None = None,
    paradigm_inflector: GreekInflector | None = None,
) -> list[GreekPreparedToken]:
    """Prepare normalized Greek surface + lemma + morph tokens for phrase extraction."""
    out: list[GreekPreparedToken] = []
    for tok in unit.tokens:
        raw_surf = tok.normalized or tok.surface
        surf = normalize_greek_target(raw_surf)
        if not surf or _ASCII_OCR_RE.search(surf):
            continue
        # Reject Swete ALL-CAPS heading artifacts while lowercasing genuine words
        if len(surf) >= 3 and surf.isupper():
            surf = surf.lower()
        # normalize_greek_target may emit multi-word string if editorial brackets split
        parts = surf.split()
        if len(parts) != 1:
            surf = parts[0]

        lemma = unicodedata.normalize("NFC", tok.lemma) if tok.lemma else ""
        mf = tok.morph
        need_parse = mf.pos == "UNK" or not lemma or lemma == tok.normalized
        if need_parse:
            parsed: tuple[str, GreekMorphFeatures] | None = None
            for inf in (analyzer_inflector, paradigm_inflector):
                if inf is None:
                    continue
                parses = inf.analyze_surface(surf)
                if parses and parses[0][1].pos != "UNK":
                    parsed = (unicodedata.normalize("NFC", parses[0][0]), parses[0][1])
                    break
            if parsed is not None:
                lemma, mf = parsed
            elif not lemma:
                lemma = surf.lower()
        if not lemma:
            continue
        gpos = coarse_greek_pos(mf.pos)
        factor = f"{lemma}|{mf.signature()}"
        out.append(
            GreekPreparedToken(
                align_key=f"{lemma}|{gpos}",
                surface=surf,
                lemma=lemma,
                morph=mf,
                factor=factor,
            )
        )
    return out


def _compute_msd_orientations(
    f_start: int,
    f_end: int,
    e_start: int,
    e_end: int,
    align_set: set[tuple[int, int]],
    src_len: int,
    trg_len: int,
) -> tuple[int, int]:
    """Compute Moses lexicalized MSD orientations ``(lr_orient, rl_orient)``.

    Left-to-right (previous phrase relative to current phrase):
    - Monotone if ``(f_start - 1, e_start - 1)`` is aligned (or sentence start)
      and ``(f_start - 1, e_end + 1)`` is not aligned.
    - Swap if ``(f_start - 1, e_end + 1)`` is aligned and not monotone.
    - Otherwise Discontinuous.

    Right-to-left (next phrase relative to current phrase) is symmetric at
    ``f_end + 1``.
    """
    if f_start == 0 and e_start == 0:
        lr = ORIENT_MONO
    else:
        has_m = (f_start - 1, e_start - 1) in align_set
        has_s = (f_start - 1, e_end + 1) in align_set
        if has_m and not has_s:
            lr = ORIENT_MONO
        elif has_s and not has_m:
            lr = ORIENT_SWAP
        else:
            lr = ORIENT_DISC

    if f_end == src_len - 1 and e_end == trg_len - 1:
        rl = ORIENT_MONO
    else:
        has_m = (f_end + 1, e_end + 1) in align_set
        has_s = (f_end + 1, e_start - 1) in align_set
        if has_m and not has_s:
            rl = ORIENT_MONO
        elif has_s and not has_m:
            rl = ORIENT_SWAP
        else:
            rl = ORIENT_DISC

    return lr, rl


def extract_consistent_phrases(
    src_len: int,
    trg_len: int,
    alignment_pairs: Sequence[tuple[int, int]],
    *,
    max_src_len: int = 5,
    max_trg_len: int = 6,
    max_unaligned_boundary: int = 1,
) -> list[ExtractedPhraseOccurrence]:
    """Standard Moses/Koehn alignment-consistent phrase extraction.

    Extracts all phrase spans ``[f_start..f_end] x [e_start..e_end]`` consistent
    with ``alignment_pairs`` (no alignment point crosses the phrase boundary),
    bounded by ``max_src_len`` and ``max_trg_len``, allowing up to
    ``max_unaligned_boundary`` unaligned boundary words on either side.
    """
    if src_len <= 0 or trg_len <= 0 or not alignment_pairs:
        return []

    align_set: set[tuple[int, int]] = {
        (si, ti)
        for si, ti in alignment_pairs
        if 0 <= si < src_len and 0 <= ti < trg_len
    }
    if not align_set:
        return []

    src_to_trg: list[list[int]] = [[] for _ in range(src_len)]
    trg_to_src: list[list[int]] = [[] for _ in range(trg_len)]
    for si, ti in sorted(align_set):
        src_to_trg[si].append(ti)
        trg_to_src[ti].append(si)

    results: list[ExtractedPhraseOccurrence] = []

    for f_start in range(src_len):
        # Count leading unaligned source tokens starting at f_start
        lead_unaligned = 0
        max_f_end = min(src_len - 1, f_start + max_src_len - 1)
        e_min = trg_len
        e_max = -1
        trail_unaligned = 0

        for f_end in range(f_start, max_f_end + 1):
            t_links = src_to_trg[f_end]
            if not t_links:
                if e_max < 0:
                    lead_unaligned += 1
                    if lead_unaligned > max_unaligned_boundary:
                        break
                    continue
                trail_unaligned += 1
                if trail_unaligned > max_unaligned_boundary:
                    break
            else:
                trail_unaligned = 0
                for ti in t_links:
                    if ti < e_min:
                        e_min = ti
                    if ti > e_max:
                        e_max = ti

            if e_max < 0:
                continue
            if e_max - e_min + 1 > max_trg_len:
                continue

            # Consistency check: every aligned target token in [e_min, e_max]
            # must link strictly inside [f_start, f_end].
            consistent = True
            for tj in range(e_min, e_max + 1):
                for si in trg_to_src[tj]:
                    if si < f_start or si > f_end:
                        consistent = False
                        break
                if not consistent:
                    break
            if not consistent:
                continue

            # Expand to unaligned target boundary tokens up to max_unaligned_boundary
            es = e_min
            for left_pad in range(max_unaligned_boundary + 1):
                if left_pad > 0:
                    if es - 1 < 0 or trg_to_src[es - 1]:
                        break
                    es -= 1
                ee = e_max
                for right_pad in range(max_unaligned_boundary + 1):
                    if right_pad > 0:
                        if ee + 1 >= trg_len or trg_to_src[ee + 1]:
                            break
                        ee += 1
                    if ee - es + 1 > max_trg_len:
                        break

                    internal: list[tuple[int, int]] = []
                    for si in range(f_start, f_end + 1):
                        for ti in src_to_trg[si]:
                            if es <= ti <= ee:
                                internal.append((si - f_start, ti - es))
                    lr_o, rl_o = _compute_msd_orientations(
                        f_start, f_end, es, ee, align_set, src_len, trg_len
                    )
                    results.append(
                        ExtractedPhraseOccurrence(
                            f_start=f_start,
                            f_end=f_end,
                            e_start=es,
                            e_end=ee,
                            internal_links=tuple(internal),
                            lr_orient=lr_o,
                            rl_orient=rl_o,
                        )
                    )
    return results


def _lexical_weight(
    src_toks: Sequence[str],
    trg_toks: Sequence[str],
    internal_links: Sequence[tuple[int, int]],
    w_trg_given_src: dict[tuple[str, str], float],
    *,
    floor: float = 1e-6,
) -> float:
    """Koehn (2003) Eq. (2) log lexical weighting ``log lex(trg | src, a)``."""
    by_t: dict[int, list[int]] = defaultdict(list)
    for si, ti in internal_links:
        by_t[ti].append(si)

    log_lex = 0.0
    for ti, t_tok in enumerate(trg_toks):
        s_idxs = by_t.get(ti)
        if not s_idxs:
            p = w_trg_given_src.get((_NULL_TOK, t_tok), floor)
            log_lex += math.log(max(p, floor))
        else:
            avg_p = sum(
                w_trg_given_src.get((src_toks[si], t_tok), floor) for si in s_idxs
            ) / len(s_idxs)
            log_lex += math.log(max(avg_p, floor))
    return log_lex


def _inverse_lexical_weight(
    src_toks: Sequence[str],
    trg_toks: Sequence[str],
    internal_links: Sequence[tuple[int, int]],
    w_src_given_trg: dict[tuple[str, str], float],
    *,
    floor: float = 1e-6,
) -> float:
    """Symmetric inverse log lexical weighting ``log lex(src | trg, a)``."""
    by_s: dict[int, list[int]] = defaultdict(list)
    for si, ti in internal_links:
        by_s[si].append(ti)

    log_lex = 0.0
    for si, s_tok in enumerate(src_toks):
        t_idxs = by_s.get(si)
        if not t_idxs:
            p = w_src_given_trg.get((_NULL_TOK, s_tok), floor)
            log_lex += math.log(max(p, floor))
        else:
            avg_p = sum(
                w_src_given_trg.get((trg_toks[ti], s_tok), floor) for ti in t_idxs
            ) / len(t_idxs)
            log_lex += math.log(max(avg_p, floor))
    return log_lex


def _smooth_msd_logprobs(
    counts: tuple[float, float, float],
    prior: tuple[float, float, float],
    *,
    alpha: float = _MSD_PRIOR_ALPHA,
) -> tuple[float, float, float]:
    tot = counts[0] + counts[1] + counts[2] + alpha
    if tot <= 0.0:
        return (math.log(1.0 / 3.0), math.log(1.0 / 3.0), math.log(1.0 / 3.0))
    return (
        round(math.log(max((counts[0] + alpha * prior[0]) / tot, 1e-6)), 4),
        round(math.log(max((counts[1] + alpha * prior[1]) / tot, 1e-6)), 4),
        round(math.log(max((counts[2] + alpha * prior[2]) / tot, 1e-6)), 4),
    )


def _extract_single_slot_template(
    src_tokens: Sequence[CopticFactoredToken],
    trg_tokens: Sequence[GreekPreparedToken],
    occ: ExtractedPhraseOccurrence,
) -> tuple[tuple[str, ...], tuple[str, ...], int] | None:
    """Extract a factored 1-content-slot morph template when unambiguous.

    Requires length 1..4 on source, length 1..4 on target, and exactly one
    content source morpheme aligned 1-to-1 with a content Greek token.
    """
    f_len = occ.f_end - occ.f_start + 1
    e_len = occ.e_end - occ.e_start + 1
    if f_len > 4 or e_len > 4 or (f_len == 1 and e_len == 1):
        return None

    f_slice = src_tokens[occ.f_start : occ.f_end + 1]
    e_slice = trg_tokens[occ.e_start : occ.e_end + 1]

    content_s = [
        i for i, tok in enumerate(f_slice) if tok.cpos in _TEMPLATE_SLOT_COPTIC_TAGS
    ]
    if len(content_s) != 1:
        return None
    s_slot = content_s[0]

    # Find target tokens linked to s_slot
    linked_t = [ti for si, ti in occ.internal_links if si == s_slot]
    content_t = [
        ti for ti in linked_t if e_slice[ti].morph.pos in _TEMPLATE_SLOT_GREEK_POS
    ]
    if len(content_t) != 1:
        return None
    t_slot = content_t[0]
    t_head = e_slice[t_slot]

    # Ensure no other content Greek token sits outside the slot (keeps templates crisp)
    other_content_t = [
        j
        for j, gt in enumerate(e_slice)
        if j != t_slot and gt.morph.pos in _TEMPLATE_SLOT_GREEK_POS
    ]
    if other_content_t:
        return None

    src_pattern = tuple(
        f"<{tok.cpos}>" if i == s_slot else tok.key for i, tok in enumerate(f_slice)
    )

    trg_pattern: list[str] = []
    for j, gt in enumerate(e_slice):
        if j == t_slot:
            trg_pattern.append(f"<SLOT>|{gt.morph.signature()}")
        elif (
            gt.morph.pos == "RA"
            and gt.lemma in _GREEK_ARTICLE_LEMMAS
            and gt.morph.case
            and gt.morph.number
            and t_head.morph.pos in {"N-", "A-", "V-"}
        ):
            # Gender-abstracted article slot realized to agree with head noun gender!
            trg_pattern.append(f"<ART>|{gt.morph.case}|{gt.morph.number}")
        else:
            trg_pattern.append(f"{gt.surface}|{gt.lemma}|{gt.morph.signature()}")

    return (src_pattern, tuple(trg_pattern), s_slot)


@dataclass(slots=True)
class _PhraseAcc:
    """Mutable typed accumulator for phrase pair counts, MSD, and best alignment."""

    nt_w: float = 0.0
    ot_w: float = 0.0
    lr0: float = 0.0
    lr1: float = 0.0
    lr2: float = 0.0
    rl0: float = 0.0
    rl1: float = 0.0
    rl2: float = 0.0
    best_lex_ef: float = -1e9
    best_lex_fe: float = -1e9
    best_links: tuple[tuple[int, int], ...] = ()
    best_links_w: float = -1e9
    best_factors: tuple[str, ...] = ()

    def add_msd(self, lr_orient: int, rl_orient: int, w: float) -> None:
        if lr_orient == ORIENT_MONO:
            self.lr0 += w
        elif lr_orient == ORIENT_SWAP:
            self.lr1 += w
        else:
            self.lr2 += w
        if rl_orient == ORIENT_MONO:
            self.rl0 += w
        elif rl_orient == ORIENT_SWAP:
            self.rl1 += w
        else:
            self.rl2 += w


class FactoredPhraseTable:
    """Factored PBSMT translation, morph-template, and lexicalized MSD model."""

    def __init__(
        self,
        *,
        surface_phrases: dict[tuple[str, ...], list[PhraseEntry]],
        factored_phrases: dict[tuple[str, ...], list[FactoredPhraseEntry]],
        morph_templates: dict[tuple[str, ...], list[MorphTemplateEntry]],
        null_logprobs: dict[str, float],
        word_lex_ef: dict[str, list[tuple[str, str, float, float]]],
        ccl_seeds: dict[str, list[tuple[str, str]]],
        global_msd_lr: tuple[float, float, float],
        global_msd_rl: tuple[float, float, float],
        stats: dict[str, Any] | None = None,
    ) -> None:
        self.surface_phrases = surface_phrases
        self.factored_phrases = factored_phrases
        self.morph_templates = morph_templates
        self.null_logprobs = null_logprobs
        self.word_lex_ef = word_lex_ef
        self.ccl_seeds = ccl_seeds
        self.global_msd_lr = global_msd_lr
        self.global_msd_rl = global_msd_rl
        self.stats: dict[str, Any] = stats or {}

    def lookup_surface(self, src_keys: tuple[str, ...]) -> list[PhraseEntry]:
        return self.surface_phrases.get(src_keys, [])

    def lookup_factored(self, src_keys: tuple[str, ...]) -> list[FactoredPhraseEntry]:
        return self.factored_phrases.get(src_keys, [])

    def lookup_templates(self, pattern: tuple[str, ...]) -> list[MorphTemplateEntry]:
        return self.morph_templates.get(pattern, [])

    def null_logprob(self, src_key: str) -> float | None:
        return self.null_logprobs.get(src_key)

    @classmethod
    def build_from_bitext(
        cls,
        *,
        nt_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        ot_pairs: Sequence[tuple[CopticUnit, GreekUnit]],
        analyzer_inflector: GreekInflector | None = None,
        paradigm_inflector: GreekInflector | None = None,
        ccl_lexicon: CclLexicon | None = None,
        excluded_ids: Collection[str] | None = None,
        blind_policy: BlindExclusionPolicy | None = None,
        nt_weight: float = 3.0,
        max_src_len: int = 5,
        max_trg_len: int = 6,
        max_unaligned_boundary: int = 1,
        max_cands_per_src: int = 12,
        repo_root: Path | None = None,
        seed: int = 42,
        eflomal_n_samplers: int = 3,
        precomputed_alignments: Sequence[Sequence[tuple[int, int]]] | None = None,
    ) -> FactoredPhraseTable:
        """Build a zero-leakage FactoredPhraseTable from NT + OT bitext.

        Every unit in ``nt_pairs`` and ``ot_pairs`` is checked with
        ``assert_clean_training_unit`` before touching alignments.
        ``precomputed_alignments`` is supported for deterministic unit tests.
        """
        sentences: list[BitextSentence] = []
        sent_meta: list[
            tuple[str, float, list[CopticFactoredToken], list[GreekPreparedToken]]
        ] = []

        def _append_pair(
            c_unit: CopticUnit,
            g_unit: GreekUnit,
            *,
            tag: str,
            weight: float,
            repeats: int,
        ) -> None:
            assert_clean_training_unit(
                c_unit.unit_id,
                source_id=c_unit.source_id,
                excluded_ids=excluded_ids or (),
                blind_policy=blind_policy,
            )
            assert_clean_training_unit(
                g_unit.unit_id,
                source_id=g_unit.source_id,
                excluded_ids=excluded_ids or (),
                blind_policy=blind_policy,
            )
            if blind_policy is not None and (
                blind_policy.should_exclude_coptic_unit(c_unit)
                or blind_policy.should_exclude_greek_text(
                    g_unit.normalized_text, unit_id=g_unit.unit_id
                )
            ):
                msg = (
                    f"Refusing unit_id={c_unit.unit_id!r}: overlaps locked "
                    "blind evaluation exclusion policy"
                )
                raise HoldoutValidationError(msg)
            c_toks = coptic_source_tokens(c_unit.morphemes)
            g_toks = prepare_greek_phrase_tokens(
                g_unit,
                analyzer_inflector=analyzer_inflector,
                paradigm_inflector=paradigm_inflector,
            )
            if not c_toks or not g_toks:
                return
            src_align = tuple(t.key for t in c_toks)
            trg_align = tuple(t.align_key for t in g_toks)
            per_w = weight / repeats
            for r in range(repeats):
                uid = f"{c_unit.unit_id}#{tag}{r}"
                sentences.append(
                    BitextSentence(
                        unit_id=uid,
                        source_tokens=src_align,
                        target_tokens=trg_align,
                    )
                )
                sent_meta.append((tag, per_w, c_toks, g_toks))

        nt_repeats = (
            1 if precomputed_alignments is not None else max(1, round(nt_weight))
        )
        nt_used = 0
        for c_u, g_u in nt_pairs:
            before = len(sentences)
            _append_pair(c_u, g_u, tag="N", weight=nt_weight, repeats=nt_repeats)
            if len(sentences) > before:
                nt_used += 1

        ot_used = 0
        for c_u, g_u in ot_pairs:
            before = len(sentences)
            _append_pair(c_u, g_u, tag="P", weight=1.0, repeats=1)
            if len(sentences) > before:
                ot_used += 1

        # Collect CCL loanword 1-word seeds (used both as eflomal anchors and OOV seeds)
        ccl_seeds: dict[str, list[tuple[str, str]]] = {}
        if ccl_lexicon is not None:
            seed_idx = 0
            for _surf, entries in sorted(ccl_lexicon._loanwords.items()):
                for e in entries[:1]:
                    c_tag = (
                        "V"
                        if e.greek_pos == "V-"
                        else "N"
                        if e.greek_pos in {"N-", "A-", "NPROP"}
                        else "ADV"
                        if e.greek_pos == "D-"
                        else "CONJ"
                    )
                    c_key = f"{e.coptic_lemma}|{c_tag}"
                    g_lem = normalize_greek_target(e.greek_lemma)
                    if not g_lem or " " in g_lem:
                        continue
                    ccl_seeds.setdefault(c_key, [])
                    pair_entry = (g_lem, e.greek_pos)
                    if pair_entry not in ccl_seeds[c_key]:
                        ccl_seeds[c_key].append(pair_entry)
                    if precomputed_alignments is None:
                        g_cpos = coarse_greek_pos(e.greek_pos)
                        for r in range(2):
                            sentences.append(
                                BitextSentence(
                                    unit_id=f"seed.{seed_idx}.{r}",
                                    source_tokens=(c_key,),
                                    target_tokens=(f"{g_lem}|{g_cpos}",),
                                )
                            )
                            sent_meta.append(("L", 0.0, [], []))
                        seed_idx += 1

        if not sentences:
            msg = "FactoredPhraseTable requires at least one valid training bitext pair"
            raise ValueError(msg)

        if precomputed_alignments is not None:
            if len(precomputed_alignments) != len(sentences):
                msg = (
                    f"precomputed_alignments len {len(precomputed_alignments)} "
                    f"!= sentences len {len(sentences)}"
                )
                raise ValueError(msg)
            sym_alignments: list[tuple[tuple[int, int], ...]] = [
                tuple((int(a), int(b)) for a, b in pairs)
                for pairs in precomputed_alignments
            ]
        else:
            cfg = AlignerConfig(
                seed=seed,
                eflomal_model=3,
                eflomal_n_samplers=eflomal_n_samplers,
            )
            links = align_eflomal(sentences, config=cfg, repo_root=repo_root)
            sym_alignments = [sym.pairs for sym in links.symmetrized]

        # ------------------------------------------------------------------
        # Pass 1: Bidirectional word translation tables + NULL probabilities
        # ------------------------------------------------------------------
        ws_fe: dict[tuple[str, str], float] = defaultdict(float)  # (f, e_surf)
        ws_f: dict[str, float] = defaultdict(float)
        ws_e: dict[str, float] = defaultdict(float)

        wf_fe: dict[tuple[str, str], float] = defaultdict(float)  # (f, e_factor)
        wf_f: dict[str, float] = defaultdict(float)
        wf_e: dict[str, float] = defaultdict(float)

        # Lemma-level word translation counts for OOV / factored template generation
        wlem_fe: dict[tuple[str, str, str], float] = defaultdict(float)
        wlem_f: dict[str, float] = defaultdict(float)
        wlem_g: dict[tuple[str, str], float] = defaultdict(float)

        null_c: dict[str, float] = defaultdict(float)
        src_occ_c: dict[str, float] = defaultdict(float)

        for idx, pairs in enumerate(sym_alignments):
            tag, w, c_toks, g_toks = sent_meta[idx]
            if tag == "L" or w <= 0.0:
                continue
            s_len = len(c_toks)
            t_len = len(g_toks)
            aligned_s: set[int] = set()
            aligned_t: set[int] = set()
            for si, ti in pairs:
                if not (0 <= si < s_len and 0 <= ti < t_len):
                    continue
                aligned_s.add(si)
                aligned_t.add(ti)
                fk = c_toks[si].key
                gt = g_toks[ti]
                es = gt.surface
                ef = gt.factor
                ws_fe[(fk, es)] += w
                ws_f[fk] += w
                ws_e[es] += w
                wf_fe[(fk, ef)] += w
                wf_f[fk] += w
                wf_e[ef] += w
                wlem_fe[(fk, gt.lemma, gt.morph.pos)] += w
                wlem_f[fk] += w
                wlem_g[(gt.lemma, gt.morph.pos)] += w

            for si, ct in enumerate(c_toks):
                src_occ_c[ct.key] += w
                if si not in aligned_s:
                    null_c[ct.key] += w
                    ws_fe[(ct.key, _NULL_TOK)] += w
                    ws_f[ct.key] += w
                    ws_e[_NULL_TOK] += w
                    wf_fe[(ct.key, _NULL_TOK)] += w
                    wf_f[ct.key] += w
                    wf_e[_NULL_TOK] += w
            for ti, gt in enumerate(g_toks):
                if ti not in aligned_t:
                    ws_fe[(_NULL_TOK, gt.surface)] += w
                    ws_f[_NULL_TOK] += w
                    ws_e[gt.surface] += w
                    wf_fe[(_NULL_TOK, gt.factor)] += w
                    wf_f[_NULL_TOK] += w
                    wf_e[gt.factor] += w

        w_surf_ef: dict[tuple[str, str], float] = {
            (f, e): c / max(ws_f[f], 1e-9) for (f, e), c in ws_fe.items()
        }
        w_surf_fe: dict[tuple[str, str], float] = {
            (e, f): c / max(ws_e[e], 1e-9) for (f, e), c in ws_fe.items()
        }
        w_fact_ef: dict[tuple[str, str], float] = {
            (f, e): c / max(wf_f[f], 1e-9) for (f, e), c in wf_fe.items()
        }
        w_fact_fe: dict[tuple[str, str], float] = {
            (e, f): c / max(wf_e[e], 1e-9) for (f, e), c in wf_fe.items()
        }

        # Empirical NULL deletion probabilities (STRICTLY functional tokens only)
        null_logprobs: dict[str, float] = {}
        for fk, nc in null_c.items():
            cpos = fk.rsplit("|", 1)[-1]
            if cpos in CONTENT_OR_NEG_COPTIC_POS:
                continue
            tot = src_occ_c.get(fk, 0.0)
            if tot >= 3.0 and (nc / tot) >= 0.05:
                null_logprobs[fk] = round(math.log(max(nc / tot, 1e-6)), 4)

        # Compact per-token lexical translation table from eflomal (for OOV/templates)
        word_lex_grouped: dict[str, list[tuple[str, str, float, float]]] = defaultdict(
            list
        )
        for (fk, g_lem, g_pos), c in wlem_fe.items():
            if c < 1.5:
                continue
            p_ef = c / max(wlem_f[fk], 1e-9)
            if p_ef < 0.015:
                continue
            p_fe = c / max(wlem_g[(g_lem, g_pos)], 1e-9)
            word_lex_grouped[fk].append(
                (
                    g_lem,
                    g_pos,
                    round(math.log(max(p_ef, 1e-6)), 4),
                    round(math.log(max(p_fe, 1e-6)), 4),
                )
            )
        word_lex_ef: dict[str, list[tuple[str, str, float, float]]] = {
            fk: sorted(rows, key=lambda r: -(r[2] + 0.35 * r[3]))[:8]
            for fk, rows in word_lex_grouped.items()
        }

        # ------------------------------------------------------------------
        # Pass 2: Alignment-consistent phrase extraction + MSD + templates
        # ------------------------------------------------------------------
        surf_acc: dict[tuple[tuple[str, ...], tuple[str, ...]], _PhraseAcc] = {}
        surf_f_marg: dict[tuple[str, ...], float] = defaultdict(float)
        surf_e_marg: dict[tuple[str, ...], float] = defaultdict(float)

        fact_acc: dict[tuple[tuple[str, ...], tuple[str, ...]], _PhraseAcc] = {}
        fact_f_marg: dict[tuple[str, ...], float] = defaultdict(float)
        fact_e_marg: dict[tuple[str, ...], float] = defaultdict(float)

        # Templates: (src_pattern, trg_pattern, slot_idx) -> [nt_w, ot_w]
        tmpl_acc: dict[tuple[tuple[str, ...], tuple[str, ...], int], list[float]] = {}
        tmpl_src_marg: dict[tuple[str, ...], float] = defaultdict(float)

        glob_lr = [0.0, 0.0, 0.0]
        glob_rl = [0.0, 0.0, 0.0]

        for idx, pairs in enumerate(sym_alignments):
            tag, w, c_toks, g_toks = sent_meta[idx]
            if tag == "L" or w <= 0.0:
                continue
            occs = extract_consistent_phrases(
                len(c_toks),
                len(g_toks),
                pairs,
                max_src_len=max_src_len,
                max_trg_len=max_trg_len,
                max_unaligned_boundary=max_unaligned_boundary,
            )
            f_keys = [t.key for t in c_toks]
            e_surfs = [t.surface for t in g_toks]
            e_facts = [t.factor for t in g_toks]
            is_nt = tag == "N"

            for occ in occs:
                fk = tuple(f_keys[occ.f_start : occ.f_end + 1])
                es = tuple(e_surfs[occ.e_start : occ.e_end + 1])
                ef = tuple(e_facts[occ.e_start : occ.e_end + 1])

                glob_lr[occ.lr_orient] += w
                glob_rl[occ.rl_orient] += w

                # Surface phrase accumulation
                s_lex_ef = _lexical_weight(fk, es, occ.internal_links, w_surf_ef)
                s_lex_fe = _inverse_lexical_weight(
                    fk, es, occ.internal_links, w_surf_fe
                )
                s_pair = (fk, es)
                s_row = surf_acc.get(s_pair)
                if s_row is None:
                    s_row = _PhraseAcc(
                        best_lex_ef=s_lex_ef,
                        best_lex_fe=s_lex_fe,
                        best_links=occ.internal_links,
                        best_links_w=s_lex_ef + s_lex_fe,
                        best_factors=ef,
                    )
                    surf_acc[s_pair] = s_row
                else:
                    if s_lex_ef > s_row.best_lex_ef:
                        s_row.best_lex_ef = s_lex_ef
                    if s_lex_fe > s_row.best_lex_fe:
                        s_row.best_lex_fe = s_lex_fe
                    if s_lex_ef + s_lex_fe > s_row.best_links_w:
                        s_row.best_links = occ.internal_links
                        s_row.best_links_w = s_lex_ef + s_lex_fe
                        s_row.best_factors = ef
                if is_nt:
                    s_row.nt_w += w
                else:
                    s_row.ot_w += w
                s_row.add_msd(occ.lr_orient, occ.rl_orient, w)
                surf_f_marg[fk] += w
                surf_e_marg[es] += w

                # Factored lemma+morph phrase accumulation
                f_lex_ef = _lexical_weight(fk, ef, occ.internal_links, w_fact_ef)
                f_lex_fe = _inverse_lexical_weight(
                    fk, ef, occ.internal_links, w_fact_fe
                )
                f_pair = (fk, ef)
                f_row = fact_acc.get(f_pair)
                if f_row is None:
                    f_row = _PhraseAcc(
                        best_lex_ef=f_lex_ef,
                        best_lex_fe=f_lex_fe,
                        best_links=occ.internal_links,
                        best_links_w=f_lex_ef + f_lex_fe,
                    )
                    fact_acc[f_pair] = f_row
                else:
                    if f_lex_ef > f_row.best_lex_ef:
                        f_row.best_lex_ef = f_lex_ef
                    if f_lex_fe > f_row.best_lex_fe:
                        f_row.best_lex_fe = f_lex_fe
                    if f_lex_ef + f_lex_fe > f_row.best_links_w:
                        f_row.best_links = occ.internal_links
                        f_row.best_links_w = f_lex_ef + f_lex_fe
                if is_nt:
                    f_row.nt_w += w
                else:
                    f_row.ot_w += w
                f_row.add_msd(occ.lr_orient, occ.rl_orient, w)
                fact_f_marg[fk] += w
                fact_e_marg[ef] += w

                # Factored 1-slot morph template extraction
                tmpl = _extract_single_slot_template(c_toks, g_toks, occ)
                if tmpl is not None:
                    t_src, t_trg, t_slot = tmpl
                    t_key = (t_src, t_trg, t_slot)
                    t_row = tmpl_acc.get(t_key)
                    if t_row is None:
                        t_row = [0.0, 0.0]
                        tmpl_acc[t_key] = t_row
                    if is_nt:
                        t_row[0] += w
                    else:
                        t_row[1] += w
                    tmpl_src_marg[t_src] += w

        tot_lr = max(sum(glob_lr), 1e-9)
        tot_rl = max(sum(glob_rl), 1e-9)
        prior_lr = (glob_lr[0] / tot_lr, glob_lr[1] / tot_lr, glob_lr[2] / tot_lr)
        prior_rl = (glob_rl[0] / tot_rl, glob_rl[1] / tot_rl, glob_rl[2] / tot_rl)
        global_msd_lr = (
            round(math.log(max(prior_lr[0], 1e-6)), 4),
            round(math.log(max(prior_lr[1], 1e-6)), 4),
            round(math.log(max(prior_lr[2], 1e-6)), 4),
        )
        global_msd_rl = (
            round(math.log(max(prior_rl[0], 1e-6)), 4),
            round(math.log(max(prior_rl[1], 1e-6)), 4),
            round(math.log(max(prior_rl[2], 1e-6)), 4),
        )

        # Prune & finalize surface phrase table
        min_w_by_len = {1: 1.0, 2: 2.0, 3: 3.0, 4: 3.0, 5: 3.0}
        if len(nt_pairs) + len(ot_pairs) < 50:
            # Tiny synthetic unit-test corpora should retain count-1 phrases cleanly
            min_w_by_len = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5}

        surf_grouped: dict[tuple[str, ...], list[PhraseEntry]] = defaultdict(list)
        for (fk, es), row in surf_acc.items():
            nt_w, ot_w = row.nt_w, row.ot_w
            tot_w = nt_w + ot_w
            f_len = len(fk)
            if tot_w < min_w_by_len.get(f_len, 3.0):
                continue
            p_ef = tot_w / max(surf_f_marg[fk], 1e-9)
            if f_len == 1 and p_ef < 0.008 and tot_w < 3.0:
                continue
            p_fe = tot_w / max(surf_e_marg[es], 1e-9)
            entry = PhraseEntry(
                target_surfaces=es,
                target_factors=row.best_factors,
                log_p_ef=round(math.log(max(p_ef, 1e-9)), 4),
                log_p_fe=round(math.log(max(p_fe, 1e-9)), 4),
                log_lex_ef=round(row.best_lex_ef, 4),
                log_lex_fe=round(row.best_lex_fe, 4),
                msd_lr=_smooth_msd_logprobs((row.lr0, row.lr1, row.lr2), prior_lr),
                msd_rl=_smooth_msd_logprobs((row.rl0, row.rl1, row.rl2), prior_rl),
                count_nt=round(nt_w / max(nt_weight, 1e-9), 2),
                count_ot=round(ot_w, 2),
                internal_links=row.best_links,
            )
            surf_grouped[fk].append(entry)

        def _entry_rank(e: PhraseEntry | FactoredPhraseEntry) -> float:
            return (
                e.log_p_ef
                + 0.35 * e.log_p_fe
                + 0.25 * e.log_lex_ef
                + 0.15 * e.log_lex_fe
                + (0.15 if e.count_nt > 0.0 else 0.0)
            )

        surface_phrases: dict[tuple[str, ...], list[PhraseEntry]] = {}
        for fk, cands in surf_grouped.items():
            cap = max_cands_per_src if len(fk) <= 2 else max(6, max_cands_per_src - 4)
            cands.sort(key=lambda e: (-_entry_rank(e), e.target_surfaces))
            surface_phrases[fk] = cands[:cap]

        # Prune & finalize factored lemma+morph phrase table
        fact_grouped: dict[tuple[str, ...], list[FactoredPhraseEntry]] = defaultdict(
            list
        )
        for (fk, ef), row in fact_acc.items():
            nt_w, ot_w = row.nt_w, row.ot_w
            tot_w = nt_w + ot_w
            f_len = len(fk)
            if tot_w < min_w_by_len.get(f_len, 3.0):
                continue
            p_ef = tot_w / max(fact_f_marg[fk], 1e-9)
            if f_len == 1 and p_ef < 0.008 and tot_w < 3.0:
                continue
            p_fe = tot_w / max(fact_e_marg[ef], 1e-9)
            f_entry = FactoredPhraseEntry(
                target_factors=ef,
                log_p_ef=round(math.log(max(p_ef, 1e-9)), 4),
                log_p_fe=round(math.log(max(p_fe, 1e-9)), 4),
                log_lex_ef=round(row.best_lex_ef, 4),
                log_lex_fe=round(row.best_lex_fe, 4),
                msd_lr=_smooth_msd_logprobs((row.lr0, row.lr1, row.lr2), prior_lr),
                msd_rl=_smooth_msd_logprobs((row.rl0, row.rl1, row.rl2), prior_rl),
                count_nt=round(nt_w / max(nt_weight, 1e-9), 2),
                count_ot=round(ot_w, 2),
                internal_links=row.best_links,
            )
            fact_grouped[fk].append(f_entry)

        factored_phrases: dict[tuple[str, ...], list[FactoredPhraseEntry]] = {}
        for fk, cands in fact_grouped.items():
            cap = min(8, max_cands_per_src) if len(fk) <= 2 else 6
            cands.sort(key=lambda e: (-_entry_rank(e), e.target_factors))
            factored_phrases[fk] = cands[:cap]

        # Prune & finalize factored morph templates
        tmpl_min_w = 1.0 if len(nt_pairs) + len(ot_pairs) < 50 else 5.0
        tmpl_grouped: dict[tuple[str, ...], list[MorphTemplateEntry]] = defaultdict(
            list
        )
        for (t_src, t_trg, t_slot), row in tmpl_acc.items():
            tot_w = row[0] + row[1]
            if tot_w < tmpl_min_w:
                continue
            prob = tot_w / max(tmpl_src_marg[t_src], 1e-9)
            if prob < 0.03:
                continue
            tmpl_grouped[t_src].append(
                MorphTemplateEntry(
                    template_tokens=t_trg,
                    slot_src_idx=t_slot,
                    log_prob=round(math.log(max(prob, 1e-9)), 4),
                    count_nt=round(row[0] / max(nt_weight, 1e-9), 2),
                    count_ot=round(row[1], 2),
                )
            )
        morph_templates: dict[tuple[str, ...], list[MorphTemplateEntry]] = {
            k: sorted(v, key=lambda e: (-e.log_prob, e.template_tokens))[:6]
            for k, v in tmpl_grouped.items()
        }

        # Summary stats by phrase length
        surf_by_len: Counter[int] = Counter()
        surf_src_by_len: Counter[int] = Counter()
        for fk, cands in surface_phrases.items():
            surf_src_by_len[len(fk)] += 1
            surf_by_len[len(fk)] += len(cands)
        fact_by_len: Counter[int] = Counter()
        for fk, cands in factored_phrases.items():
            fact_by_len[len(fk)] += len(cands)

        stats: dict[str, Any] = {
            "nt_train_units": nt_used,
            "ot_train_units": ot_used,
            "nt_weight": nt_weight,
            "max_src_len": max_src_len,
            "max_trg_len": max_trg_len,
            "max_unaligned_boundary": max_unaligned_boundary,
            "surface_source_phrases": len(surface_phrases),
            "surface_phrase_pairs": sum(surf_by_len.values()),
            "surface_pairs_by_src_len": {
                str(k): surf_by_len.get(k, 0) for k in range(1, max_src_len + 1)
            },
            "surface_sources_by_src_len": {
                str(k): surf_src_by_len.get(k, 0) for k in range(1, max_src_len + 1)
            },
            "factored_source_phrases": len(factored_phrases),
            "factored_phrase_pairs": sum(fact_by_len.values()),
            "factored_pairs_by_src_len": {
                str(k): fact_by_len.get(k, 0) for k in range(1, max_src_len + 1)
            },
            "morph_template_patterns": len(morph_templates),
            "morph_template_entries": sum(len(v) for v in morph_templates.values()),
            "null_deletable_tokens": len(null_logprobs),
            "word_lex_keys": len(word_lex_ef),
            "ccl_seed_keys": len(ccl_seeds),
        }

        return cls(
            surface_phrases=surface_phrases,
            factored_phrases=factored_phrases,
            morph_templates=morph_templates,
            null_logprobs=null_logprobs,
            word_lex_ef=word_lex_ef,
            ccl_seeds=ccl_seeds,
            global_msd_lr=global_msd_lr,
            global_msd_rl=global_msd_rl,
            stats=stats,
        )

    @classmethod
    def build_full(
        cls,
        *,
        downloads_dir: Path,
        split_path: Path,
        coptic_analyzer: CopticAnalyzer,
        analyzer_inflector: GreekInflector,
        paradigm_inflector: GreekInflector,
        ccl_lexicon: CclLexicon,
        nt_weight: float = 3.0,
        exclude_synoptic_thomas: bool = False,
        blind_policy: BlindExclusionPolicy | None = None,
        v6_hygiene: bool = False,
        repo_root: Path | None = None,
        seed: int = 42,
    ) -> FactoredPhraseTable:
        """Build full leak-free factored phrase table on clean NT train + OT x Swete."""
        split = load_nt_split(split_path)
        train_ids = clean_nt_train_ids(
            split, exclude_synoptic_thomas=exclude_synoptic_thomas
        )
        raw_nt = pair_horner_morphgnt(
            sword_root=downloads_dir / "sword",
            morphgnt_dir=downloads_dir / "morphgnt-sblgnt",
        )
        all_nt_ids = {g.unit_id for _c, g in raw_nt}
        excluded_ids = all_nt_ids - train_ids

        train_raw_c = []
        greek_by_id: dict[str, GreekUnit] = {}
        for c_u, g_u in raw_nt:
            if g_u.unit_id not in train_ids:
                continue
            if blind_policy is not None and (
                blind_policy.should_exclude_coptic_unit(c_u)
                or blind_policy.should_exclude_greek_text(
                    g_u.normalized_text, unit_id=g_u.unit_id
                )
            ):
                continue
            train_raw_c.append(c_u)
            greek_by_id[g_u.unit_id] = g_u
        analyzed_nt_c = coptic_analyzer.analyze_units(train_raw_c)
        nt_pairs = [
            (c_u, greek_by_id[c_u.unit_id])
            for c_u in analyzed_nt_c
            if c_u.unit_id in greek_by_id
            and (
                blind_policy is None or not blind_policy.should_exclude_coptic_unit(c_u)
            )
        ]
        ot_pairs = load_ot_swete_pairs(
            tt_zip=downloads_dir / "sahidic-ot" / "sahidic.ot_TT.zip",
            swete_dir=downloads_dir / "lxx-swete",
            recover_versification=v6_hygiene,
            v6_hygiene=v6_hygiene,
            blind_policy=blind_policy,
        )

        table = cls.build_from_bitext(
            nt_pairs=nt_pairs,
            ot_pairs=ot_pairs,
            analyzer_inflector=analyzer_inflector,
            paradigm_inflector=paradigm_inflector,
            ccl_lexicon=ccl_lexicon,
            excluded_ids=excluded_ids,
            blind_policy=blind_policy,
            nt_weight=nt_weight,
            repo_root=repo_root,
            seed=seed,
        )
        table.stats["exclude_synoptic_thomas"] = exclude_synoptic_thomas
        table.stats["excluded_nt_ids"] = len(excluded_ids)
        return table

    def to_dict(self) -> dict[str, Any]:
        """Serialize phrase table compactly for JSON / gzip persistence."""
        return {
            "version": 1,
            "stats": self.stats,
            "global_msd_lr": list(self.global_msd_lr),
            "global_msd_rl": list(self.global_msd_rl),
            "null_logprobs": dict(sorted(self.null_logprobs.items())),
            "ccl_seeds": {
                k: [[gl, gp] for gl, gp in v] for k, v in sorted(self.ccl_seeds.items())
            },
            "word_lex_ef": {
                k: [[gl, gp, pef, pfe] for gl, gp, pef, pfe in v]
                for k, v in sorted(self.word_lex_ef.items())
            },
            "surface_phrases": {
                " ".join(fk): [
                    [
                        list(e.target_surfaces),
                        list(e.target_factors),
                        e.log_p_ef,
                        e.log_p_fe,
                        e.log_lex_ef,
                        e.log_lex_fe,
                        list(e.msd_lr),
                        list(e.msd_rl),
                        e.count_nt,
                        e.count_ot,
                        [[a, b] for a, b in e.internal_links],
                    ]
                    for e in entries
                ]
                for fk, entries in sorted(self.surface_phrases.items())
            },
            "factored_phrases": {
                " ".join(fk): [
                    [
                        list(e.target_factors),
                        e.log_p_ef,
                        e.log_p_fe,
                        e.log_lex_ef,
                        e.log_lex_fe,
                        list(e.msd_lr),
                        list(e.msd_rl),
                        e.count_nt,
                        e.count_ot,
                        [[a, b] for a, b in e.internal_links],
                    ]
                    for e in entries
                ]
                for fk, entries in sorted(self.factored_phrases.items())
            },
            "morph_templates": {
                " ".join(pk): [
                    [
                        list(t.template_tokens),
                        t.slot_src_idx,
                        t.log_prob,
                        t.count_nt,
                        t.count_ot,
                    ]
                    for t in entries
                ]
                for pk, entries in sorted(self.morph_templates.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactoredPhraseTable:
        """Deserialize a ``FactoredPhraseTable`` from dictionary payload."""
        surface_phrases: dict[tuple[str, ...], list[PhraseEntry]] = {}
        for f_str, rows in data.get("surface_phrases", {}).items():
            fk = tuple(f_str.split(" "))
            surface_phrases[fk] = [
                PhraseEntry(
                    target_surfaces=tuple(str(x) for x in r[0]),
                    target_factors=tuple(str(x) for x in r[1]),
                    log_p_ef=float(r[2]),
                    log_p_fe=float(r[3]),
                    log_lex_ef=float(r[4]),
                    log_lex_fe=float(r[5]),
                    msd_lr=(float(r[6][0]), float(r[6][1]), float(r[6][2])),
                    msd_rl=(float(r[7][0]), float(r[7][1]), float(r[7][2])),
                    count_nt=float(r[8]),
                    count_ot=float(r[9]),
                    internal_links=tuple((int(a), int(b)) for a, b in r[10]),
                )
                for r in rows
            ]

        factored_phrases: dict[tuple[str, ...], list[FactoredPhraseEntry]] = {}
        for f_str, rows in data.get("factored_phrases", {}).items():
            fk = tuple(f_str.split(" "))
            factored_phrases[fk] = [
                FactoredPhraseEntry(
                    target_factors=tuple(str(x) for x in r[0]),
                    log_p_ef=float(r[1]),
                    log_p_fe=float(r[2]),
                    log_lex_ef=float(r[3]),
                    log_lex_fe=float(r[4]),
                    msd_lr=(float(r[5][0]), float(r[5][1]), float(r[5][2])),
                    msd_rl=(float(r[6][0]), float(r[6][1]), float(r[6][2])),
                    count_nt=float(r[7]),
                    count_ot=float(r[8]),
                    internal_links=tuple((int(a), int(b)) for a, b in r[9]),
                )
                for r in rows
            ]

        morph_templates: dict[tuple[str, ...], list[MorphTemplateEntry]] = {}
        for p_str, rows in data.get("morph_templates", {}).items():
            pk = tuple(p_str.split(" "))
            morph_templates[pk] = [
                MorphTemplateEntry(
                    template_tokens=tuple(str(x) for x in r[0]),
                    slot_src_idx=int(r[1]),
                    log_prob=float(r[2]),
                    count_nt=float(r[3]),
                    count_ot=float(r[4]),
                )
                for r in rows
            ]

        word_lex_ef: dict[str, list[tuple[str, str, float, float]]] = {
            str(k): [(str(r[0]), str(r[1]), float(r[2]), float(r[3])) for r in rows]
            for k, rows in data.get("word_lex_ef", {}).items()
        }
        ccl_seeds: dict[str, list[tuple[str, str]]] = {
            str(k): [(str(r[0]), str(r[1])) for r in rows]
            for k, rows in data.get("ccl_seeds", {}).items()
        }
        null_logprobs: dict[str, float] = {
            str(k): float(v) for k, v in data.get("null_logprobs", {}).items()
        }
        g_lr = data.get("global_msd_lr", [-0.5, -2.0, -1.5])
        g_rl = data.get("global_msd_rl", [-0.5, -2.0, -1.5])
        return cls(
            surface_phrases=surface_phrases,
            factored_phrases=factored_phrases,
            morph_templates=morph_templates,
            null_logprobs=null_logprobs,
            word_lex_ef=word_lex_ef,
            ccl_seeds=ccl_seeds,
            global_msd_lr=(float(g_lr[0]), float(g_lr[1]), float(g_lr[2])),
            global_msd_rl=(float(g_rl[0]), float(g_rl[1]), float(g_rl[2])),
            stats=dict(data.get("stats", {})),
        )

    def save(self, path: Path) -> Path:
        """Persist phrase table to ``.json`` or ``.json.gz``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if path.suffix == ".gz":
            with gzip.open(path, "wb", compresslevel=6) as fh:
                fh.write(payload)
        else:
            path.write_bytes(payload)
        return path

    @classmethod
    def load(cls, path: Path) -> FactoredPhraseTable:
        """Load phrase table from ``.json`` or ``.json.gz``."""
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                data = json.loads(fh.read().decode("utf-8"))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
