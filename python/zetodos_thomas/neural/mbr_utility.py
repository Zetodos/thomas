# SPDX-License-Identifier: Apache-2.0
"""Sealed Koine Greek candidate-vs-candidate MBR utility primitives.

Provides order-preserving content-lemma LCS F1, sentence-level chrF++,
morphological tag LCS F1, and composite Koine MBR utility for offline
candidate selection inside ``neural/`` without importing ``eval/`` or
``fragments/``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.morphology.greek_tagger import KoineMorphTagger
from zetodos_thomas.neural.corpus import normalize_greek_target
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures

CONTENT_POS: frozenset[str] = frozenset({"N-", "V-", "A-", "D-"})
_PUNCT_RE = re.compile(r"[\s·.,;;:!?()\[\]\"'«»—\-]+")


def _strip_greek_diacritics(text: str) -> str:
    """Strip combining marks & punctuation and normalize final sigma."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    cleaned = _PUNCT_RE.sub("", stripped).lower().replace("ς", "σ")
    return unicodedata.normalize("NFC", cleaned)


def _normalize_polytonic_surface(text: str) -> str:
    """Normalize NFC lowercase Greek surface preserving polytonic accents."""
    clean = _PUNCT_RE.sub("", unicodedata.normalize("NFC", text)).lower()
    if clean.endswith("σ") and len(clean) > 1:
        clean = clean[:-1] + "ς"
    return clean


def _lcs_len(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact order-preserving Longest Common Subsequence length."""
    m = len(seq_a)
    n = len(seq_b)
    if m == 0 or n == 0:
        return 0
    if m < n:
        seq_a, seq_b = seq_b, seq_a
        m, n = n, m
    prev = [0] * (n + 1)
    for x in seq_a:
        cur = [0] * (n + 1)
        for j, y in enumerate(seq_b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                a = prev[j]
                b = cur[j - 1]
                cur[j] = a if a >= b else b
        prev = cur
    return prev[n]


def _extract_char_ngrams(chars: str, n: int) -> Counter[str]:
    if len(chars) < n:
        return Counter()
    return Counter(chars[i : i + n] for i in range(len(chars) - n + 1))


def _extract_word_ngrams(words: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(words) < n:
        return Counter()
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def _morph_tag_signature(mf: GreekMorphFeatures) -> str:
    """Compact Koine morph tag capturing POS + Case/Num or Mood/Tense/Pers/Num."""
    pos = mf.pos or "UNK"
    if pos == "V-":
        if mf.mood == "P":
            return f"V-P:{mf.tense or '-'}{mf.case or '-'}{mf.number or '-'}"
        if mf.mood == "N":
            return f"V-N:{mf.tense or '-'}{mf.voice or '-'}"
        return (
            f"V-:{mf.mood or '-'}{mf.tense or '-'}{mf.person or '-'}{mf.number or '-'}"
        )
    if mf.case is not None or pos in {"N-", "A-", "RA", "RD", "RI", "RP", "RR"}:
        return f"{pos}:{mf.case or '-'}{mf.number or '-'}"
    return pos


@dataclass(frozen=True, slots=True)
class CandidateAnalysis:
    """Precomputed linguistic & n-gram representation for fast pairwise MBR utility."""

    text: str
    norm_text: str
    words: tuple[str, ...]
    content_lemmas: tuple[str, ...]
    morph_tags: tuple[str, ...]
    char_ngrams: tuple[Counter[str], ...]
    word_ngrams: tuple[Counter[tuple[str, ...]], ...]
    char_totals: tuple[int, ...]
    word_totals: tuple[int, ...]


def analyze_greek_candidate(
    text: str,
    *,
    tagger: KoineMorphTagger | None = None,
    inflector: GreekInflector | None = None,
) -> CandidateAnalysis:
    """Extract Koine lemmas, morph tags, and chrF++ n-gram multisets once."""
    norm_text = normalize_greek_target(text)
    raw_words = norm_text.split()
    poly_words = tuple(
        w for raw in raw_words if (w := _normalize_polytonic_surface(raw))
    )

    content_lemmas: list[str] = []
    morph_tags: list[str] = []

    if raw_words:
        if tagger is not None:
            tagged = tagger.tag_sentence(raw_words)
            for lem, mf in tagged:
                if mf.pos == "X-":
                    continue
                morph_tags.append(_morph_tag_signature(mf))
                if mf.pos in CONTENT_POS:
                    norm_lem = _strip_greek_diacritics(lem)
                    if norm_lem:
                        content_lemmas.append(norm_lem)
        elif inflector is not None:
            for w in raw_words:
                lem, mf, _lp = inflector.analyze_surface(w)[0]
                if mf.pos == "X-":
                    continue
                morph_tags.append(_morph_tag_signature(mf))
                if mf.pos in CONTENT_POS:
                    norm_lem = _strip_greek_diacritics(lem)
                    if norm_lem:
                        content_lemmas.append(norm_lem)
        else:
            for w in poly_words:
                bare = _strip_greek_diacritics(w)
                if bare:
                    morph_tags.append("TOK")
                    if len(bare) >= 3:
                        content_lemmas.append(bare)

    compact_chars = "".join(poly_words)
    char_ngrams = tuple(_extract_char_ngrams(compact_chars, n) for n in range(1, 7))
    word_ngrams = tuple(_extract_word_ngrams(poly_words, n) for n in (1, 2))
    char_totals = tuple(sum(c.values()) for c in char_ngrams)
    word_totals = tuple(sum(c.values()) for c in word_ngrams)

    return CandidateAnalysis(
        text=text,
        norm_text=norm_text,
        words=poly_words,
        content_lemmas=tuple(content_lemmas),
        morph_tags=tuple(morph_tags),
        char_ngrams=char_ngrams,
        word_ngrams=word_ngrams,
        char_totals=char_totals,
        word_totals=word_totals,
    )


def ordered_content_lemma_lcs_f1(a: CandidateAnalysis, b: CandidateAnalysis) -> float:
    """Symmetric ordered LCS F1 over normalized Koine content lemmas in ``[0, 1]``."""
    la = a.content_lemmas
    lb = b.content_lemmas
    if not la and not lb:
        return 1.0
    if not la or not lb:
        return 0.0
    lcs = _lcs_len(la, lb)
    return (2.0 * lcs) / (len(la) + len(lb))


def morph_tag_lcs_f1(a: CandidateAnalysis, b: CandidateAnalysis) -> float:
    """Symmetric ordered LCS F1 over Koine morphological tag sequences in ``[0, 1]``."""
    ta = a.morph_tags
    tb = b.morph_tags
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    lcs = _lcs_len(ta, tb)
    return (2.0 * lcs) / (len(ta) + len(tb))


def _directed_chrf_pp(
    hyp: CandidateAnalysis, ref: CandidateAnalysis, *, beta: float = 2.0
) -> float:
    """Directed sentence-level chrF++ (char 1..6 + word 1..2, F_beta)."""
    if not hyp.words and not ref.words:
        return 1.0
    if not hyp.words or not ref.words:
        return 0.0
    b2 = beta * beta
    scores: list[float] = []

    for idx in range(6):
        h_tot = hyp.char_totals[idx]
        r_tot = ref.char_totals[idx]
        if h_tot == 0 and r_tot == 0:
            continue
        if h_tot == 0 or r_tot == 0:
            scores.append(0.0)
            continue
        hg = hyp.char_ngrams[idx]
        rg = ref.char_ngrams[idx]
        matched = sum((hg & rg).values())
        if matched == 0:
            scores.append(0.0)
            continue
        prec = matched / h_tot
        rec = matched / r_tot
        scores.append((1.0 + b2) * prec * rec / (b2 * prec + rec))

    for idx in range(2):
        h_tot = hyp.word_totals[idx]
        r_tot = ref.word_totals[idx]
        if h_tot == 0 and r_tot == 0:
            continue
        if h_tot == 0 or r_tot == 0:
            scores.append(0.0)
            continue
        hg = hyp.word_ngrams[idx]
        rg = ref.word_ngrams[idx]
        matched = sum((hg & rg).values())
        if matched == 0:
            scores.append(0.0)
            continue
        prec = matched / h_tot
        rec = matched / r_tot
        scores.append((1.0 + b2) * prec * rec / (b2 * prec + rec))

    if not scores:
        return 1.0 if hyp.norm_text == ref.norm_text else 0.0
    return sum(scores) / len(scores)


def sentence_chrf_pp(
    hyp: CandidateAnalysis,
    ref: CandidateAnalysis,
    *,
    beta: float = 2.0,
    symmetric: bool = True,
) -> float:
    """Sentence-level chrF++ (char 1..6 + word 1..2, beta=2; optionally symmetrized)."""
    if not symmetric or abs(beta - 1.0) < 1e-9:
        return _directed_chrf_pp(hyp, ref, beta=beta)
    return 0.5 * (
        _directed_chrf_pp(hyp, ref, beta=beta) + _directed_chrf_pp(ref, hyp, beta=beta)
    )


def koine_mbr_utility_breakdown(
    h: str | CandidateAnalysis,
    y: str | CandidateAnalysis,
    *,
    w_lem_lcs: float = 0.45,
    w_chrf: float = 0.40,
    w_morph_f1: float = 0.15,
    chrf_beta: float = 2.0,
    symmetric_chrf: bool = True,
    tagger: KoineMorphTagger | None = None,
    inflector: GreekInflector | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(composite, lem_lcs, chrf_pp, morph_f1)`` in ``[0, 1]``."""
    ah = (
        h
        if isinstance(h, CandidateAnalysis)
        else analyze_greek_candidate(h, tagger=tagger, inflector=inflector)
    )
    ay = (
        y
        if isinstance(y, CandidateAnalysis)
        else analyze_greek_candidate(y, tagger=tagger, inflector=inflector)
    )
    lem_lcs = ordered_content_lemma_lcs_f1(ah, ay)
    chrf = sentence_chrf_pp(ah, ay, beta=chrf_beta, symmetric=symmetric_chrf)
    morph = morph_tag_lcs_f1(ah, ay)
    denom = w_lem_lcs + w_chrf + w_morph_f1
    if denom <= 0.0:
        comp = 0.0
    else:
        comp = (w_lem_lcs * lem_lcs + w_chrf * chrf + w_morph_f1 * morph) / denom
    comp = min(1.0, max(0.0, comp))
    return comp, lem_lcs, chrf, morph


def koine_mbr_utility(
    h: str | CandidateAnalysis,
    y: str | CandidateAnalysis,
    *,
    w_lem_lcs: float = 0.45,
    w_chrf: float = 0.40,
    w_morph_f1: float = 0.15,
    chrf_beta: float = 2.0,
    symmetric_chrf: bool = True,
    tagger: KoineMorphTagger | None = None,
    inflector: GreekInflector | None = None,
) -> float:
    """Composite Koine-specific MBR utility ``a*lem_lcs + b*chrf + c*morph_f1``."""
    comp, _, _, _ = koine_mbr_utility_breakdown(
        h,
        y,
        w_lem_lcs=w_lem_lcs,
        w_chrf=w_chrf,
        w_morph_f1=w_morph_f1,
        chrf_beta=chrf_beta,
        symmetric_chrf=symmetric_chrf,
        tagger=tagger,
        inflector=inflector,
    )
    return comp
