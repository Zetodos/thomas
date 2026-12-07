# SPDX-License-Identifier: Apache-2.0
"""Offline contextual Koine Greek morphological disambiguator (MorphGNT train).

Implements a fast, deterministic Averaged Structured Perceptron with linear-chain
Viterbi decoding over multi-parse candidates from ``GreekInflector`` plus
principled Koine syncretism expansion and rare-word suffix fallback.

Trained strictly on clean MorphGNT SBLGNT ``train`` split units (validated via
``assert_clean_training_unit``) with K-fold jackknifing so OOV and syncretism
features generalize cleanly without memorizing in-domain lexical priors.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    all_excluded_nt_ids,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.morphology.greek_inflector import (
    GreekInflector,
    _apply_recessive_with_breathing,
    _bare_greek_key,
    _ends_with_iota_sub,
    _has_polytonic_marks,
    _nfc,
    _normalize_polytonic_for_match,
)
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures, GreekUnit

_STRIP_PUNCT = ".,;·:!?;()[]«»\"'“”‘’—–-"

# Complete Koine definite article table: normalized acute lowercase -> (case, num, gen)
_ARTICLE_CNGS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "ὁ": (("N", "S", "M"),),
    "ἡ": (("N", "S", "F"),),
    "τό": (("N", "S", "N"), ("A", "S", "N")),
    "τοῦ": (("G", "S", "M"), ("G", "S", "N")),
    "τῆς": (("G", "S", "F"),),
    "τῷ": (("D", "S", "M"), ("D", "S", "N")),
    "τῇ": (("D", "S", "F"),),
    "τόν": (("A", "S", "M"),),
    "τήν": (("A", "S", "F"),),
    "οἱ": (("N", "P", "M"),),
    "αἱ": (("N", "P", "F"),),
    "τά": (("N", "P", "N"), ("A", "P", "N")),
    "τῶν": (("G", "P", "M"), ("G", "P", "F"), ("G", "P", "N")),
    "τοῖς": (("D", "P", "M"), ("D", "P", "N")),
    "ταῖς": (("D", "P", "F"),),
    "τούς": (("A", "P", "M"),),
    "τάς": (("A", "P", "F"),),
}

# Koine prepositions (bare keys) for government window features
_PREPOSITIONS_BARE: frozenset[str] = frozenset(
    {
        "εν",
        "εις",
        "εκ",
        "εξ",
        "απο",
        "απ’",
        "αφ’",
        "δια",
        "δι’",
        "επι",
        "επ’",
        "εφ’",
        "κατα",
        "κατ’",
        "καθ’",
        "μετα",
        "μετ’",
        "μεθ’",
        "παρα",
        "παρ’",
        "περι",
        "προ",
        "προς",
        "συν",
        "υπερ",
        "υπο",
        "υπ’",
        "υφ’",
        "ανα",
        "αντι",
        "αντ’",
        "ανθ’",
        "χωρις",
        "ανευ",
        "ενωπιον",
        "εμπροσθεν",
        "οπισω",
        "μεχρι",
        "αχρι",
        "εως",
        "πλην",
        "ενεκεν",
        "ενεκα",
        "υπερανω",
        "εξω",
        "εσω",
        "εγγυς",
    }
)

# Clause-level mood triggers (normalized polytonic lowercase)
_MOOD_TRIGGERS: dict[str, str] = {
    "ἵνα": "hina",
    "ἐάν": "ean",
    "κἄν": "ean",
    "ἐάνπερ": "ean",
    "ὅταν": "hotan",
    "μή": "me",
    "μήπως": "mepos",
    "μήποτε": "mepote",
    "ὅπως": "hopos",
    "ἄν": "an",
    "ἕως": "heos",
    "εἰ": "ei",
    "ὅτι": "hoti",
    "οὐ": "ou",
    "οὐκ": "ou",
    "οὐχ": "ou",
    "οὐχί": "ou",
    "οὐδέ": "oude",
    "μηδέ": "mede",
    "οὔτε": "oute",
    "μήτε": "mete",
    "γάρ": "gar",
}

# Postpositive (Wackernagel 2nd-position) particles: clause starts at i - 1!
_POSTPOSITIVE_CLAUSE_BREAKS: frozenset[str] = frozenset(
    {"δέ", "δ’", "γάρ", "οὖν", "μέν", "μέντοι", "ἄρα"}
)

# Hard clause-initial boundaries (clause starts at i)
_HARD_CLAUSE_BREAKS: frozenset[str] = frozenset(
    {
        "ὅτι",
        "ἵνα",
        "ἐάν",
        "ὅταν",
        "εἰ",
        "ἀλλά",
        "ἀλλ’",
        "ὥστε",
        "ὅτε",
        "ὅπου",
        "ἐπεί",
        "ἐπειδή",
        "διότι",
        "καθώς",
        "ὡς",
        "μήποτε",
        "μήπως",
        "ὅπως",
        "ἕως",
        "εἴτε",
        "διό",
        "πλήν",
        "ὅς",
        "ἥ",
        "ὅ",
        "οἵ",
        "αἵ",
        "ἅ",
        "ὅστις",
        "ἥτις",
        "ὅτις",
        "ὅσος",
        "ὅση",
        "ὅσον",
        "ὅσοι",
        "ὅσα",
    }
)

_COORD_CONJS: frozenset[str] = frozenset(
    {"καί", "ἤ", "οὐδέ", "μηδέ", "οὔτε", "μήτε", "τε"}
)

# Copular and core intransitive verbs (take Nominative subject/predicate)
_COPULA_LEMMAS: frozenset[str] = frozenset(
    {"εἰμί", "γίνομαι", "ὑπάρχω", "φαίνομαι", "δοκέω"}
)
_INTRANS_LEMMAS: frozenset[str] = frozenset(
    {
        "ἔρχομαι",
        "εἰσέρχομαι",
        "ἐξέρχομαι",
        "ἀπέρχομαι",
        "προσέρχομαι",
        "διέρχομαι",
        "πορεύομαι",
        "μένω",
        "ζάω",
        "ἀποθνῄσκω",
        "πίπτω",
        "ἀνίστημι",
        "ἵστημι",
        "κάθημαι",
        "καθίζω",
        "κοιμάομαι",
        "τρέχω",
        "περιπατέω",
        "ὑπάγω",
        "ἀναβαίνω",
        "καταβαίνω",
    }
)

_FINITE_MOODS: frozenset[str] = frozenset({"I", "S", "D", "O"})
_SYNCRETIC_GENDERS_MN_SUFS = (
    "ου",
    "ω",
    "οις",
    "οντος",
    "οντι",
    "αντος",
    "αντι",
    "εντος",
    "εντι",
    "οτος",
    "οτι",
    "οντων",
    "αντων",
    "εντων",
    "οτων",
)


@dataclass(frozen=True, slots=True)
class MorphCandidate:
    """One candidate morphological analysis for a single Greek token."""

    lemma: str
    sig: str
    morph: GreekMorphFeatures
    log_prob: float
    source: str  # "exact" | "bare" | "known_suf" | "syncretic" | "oov_suf" | "unk"


@dataclass(slots=True)
class _TokenInfo:
    raw: str
    clean: str
    norm: str
    bare: str
    is_cap: bool
    accent_shape: str  # "acute" | "grave" | "circ" | "none"
    ends_isub1: bool
    ends_isub2: bool
    is_punct: bool
    has_punct_before: bool
    has_punct_after: bool


@dataclass(slots=True)
class _ClauseInfo:
    start: int
    end: int
    finite_verbs: list[tuple[int, str, str, str, str, bool, bool]]
    unambig_nom_idxs: list[int]
    unambig_acc_idxs: list[int]


def _clean_token(raw: str) -> tuple[str, bool, bool]:
    """Strip surrounding punctuation while preserving apostrophes in elisions."""
    if not raw:
        return "", False, False
    # Check if purely punctuation/non-letter
    if not any(ch.isalpha() for ch in raw):
        return "", True, True
    start = 0
    end = len(raw)
    has_before = False
    has_after = False
    while start < end and raw[start] in _STRIP_PUNCT:
        start += 1
        has_before = True
    # Keep trailing apostrophe if elided Greek particle/preposition (e.g. δ’, ἀπ’, ἀλλ’)
    while end > start and raw[end - 1] in _STRIP_PUNCT:
        if raw[end - 1] in {"\u2019", "'", "\u02bc", "\u1fbf"} and end - start >= 2:
            break
        end -= 1
        has_after = True
    return raw[start:end], has_before, has_after


def _accent_shape(word: str) -> str:
    """Classify the final accent mark on ``word`` before grave->acute folding."""
    nfd = unicodedata.normalize("NFD", word)
    last_acc = "none"
    for ch in nfd:
        if ch == "\u0301":
            last_acc = "acute"
        elif ch == "\u0300":
            last_acc = "grave"
        elif ch == "\u0342":
            last_acc = "circ"
    return last_acc


def _build_inflector_from_units(
    units: Sequence[GreekUnit],
    *,
    excluded_ids: Collection[str] = (),
    max_parses: int = 12,
) -> GreekInflector:
    """Build a multi-parse ``GreekInflector`` directly from in-memory ``GreekUnit``s."""
    excl = set(excluded_ids)
    exact_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    coarse_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    gender_counts: dict[str, Counter[str]] = defaultdict(Counter)
    surf_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    lemma_freq: Counter[tuple[str, str]] = Counter()

    for unit in units:
        assert_clean_training_unit(
            unit.unit_id, source_id=unit.source_id, excluded_ids=excl
        )
        for tok in unit.tokens:
            surf = _normalize_polytonic_for_match(tok.surface)
            lemma = _nfc(tok.lemma)
            sig = tok.morph.signature()
            exact_counts[(lemma, sig)][surf] += 1
            lemma_freq[(lemma, tok.morph.pos)] += 1
            c_sig = "|".join(
                [
                    tok.morph.pos,
                    tok.morph.person or "-",
                    tok.morph.tense or "-",
                    tok.morph.voice or "-",
                    tok.morph.mood or "-",
                    tok.morph.case or "-",
                    tok.morph.number or "-",
                    tok.morph.gender or "-" if tok.morph.pos != "V-" else "-",
                ]
            )
            coarse_counts[(lemma, c_sig)][surf] += 1
            if tok.morph.pos == "N-" and tok.morph.gender:
                gender_counts[lemma][tok.morph.gender] += 1
            surf_counts[surf][(lemma, sig)] += 1

    known_lemmas: dict[str, tuple[str, str]] = {}
    for (lem, pos), _ in lemma_freq.most_common():
        bk = _bare_greek_key(lem)
        if bk and bk not in known_lemmas:
            known_lemmas[bk] = (lem, pos)

    paradigms = {k: cnt.most_common(1)[0][0] for k, cnt in exact_counts.items()}
    coarse_paradigms = {k: cnt.most_common(1)[0][0] for k, cnt in coarse_counts.items()}
    lemma_genders = {
        lemma: cnt.most_common(1)[0][0] for lemma, cnt in gender_counts.items()
    }

    surface_analyses: dict[str, list[tuple[str, str, float]]] = {}
    bare_acc: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    for surf, cnt in surf_counts.items():
        tot = max(sum(cnt.values()), 1)
        surface_analyses[surf] = [
            (lem, sig, round(math.log((c + 0.1) / (tot + 0.5)), 4))
            for (lem, sig), c in cnt.most_common(max_parses)
        ]
        bk = _bare_greek_key(surf)
        for pair, c in cnt.items():
            bare_acc[bk][pair] += c

    bare_surface_analyses: dict[str, list[tuple[str, str, float]]] = {}
    for bk, cnt in bare_acc.items():
        tot = max(sum(cnt.values()), 1)
        bare_surface_analyses[bk] = [
            (lem, sig, round(math.log((c + 0.1) / (tot + 0.5)), 4))
            for (lem, sig), c in cnt.most_common(max_parses)
        ]

    return GreekInflector(
        paradigms=paradigms,
        coarse_paradigms=coarse_paradigms,
        lemma_genders=lemma_genders,
        surface_analyses=surface_analyses,
        bare_surface_analyses=bare_surface_analyses,
        known_lemmas=known_lemmas,
    )


class _SuffixPriorTable:
    """Empirical rare-word suffix -> MorphGNT signature table from clean train data."""

    def __init__(
        self,
        *,
        poly: dict[str, list[tuple[str, float]]],
        bare: dict[str, list[tuple[str, float]]],
        cap: dict[str, list[tuple[str, float]]],
        open_fallback: list[tuple[str, float]],
    ) -> None:
        self.poly = poly
        self.bare = bare
        self.cap = cap
        self.open_fallback = open_fallback

    @classmethod
    def build(
        cls,
        units: Sequence[GreekUnit],
        *,
        max_freq: int = 5,
        top_k: int = 8,
    ) -> _SuffixPriorTable:
        surf_freq: Counter[str] = Counter()
        for u in units:
            for t in u.tokens:
                surf_freq[_normalize_polytonic_for_match(t.surface)] += 1

        poly_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        bare_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        cap_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        open_cnt: Counter[str] = Counter()

        for u in units:
            for idx, t in enumerate(u.tokens):
                norm = _normalize_polytonic_for_match(t.surface)
                if surf_freq[norm] > max_freq:
                    continue
                sig = t.morph.signature()
                if t.morph.pos not in {"N-", "A-", "V-", "D-"}:
                    continue
                open_cnt[sig] += 1
                bare = _bare_greek_key(norm)
                is_mid_cap = idx > 0 and bool(t.surface) and t.surface[0].isupper()
                for slen in (4, 3, 2):
                    if len(norm) > slen:
                        poly_cnt[f"{slen}:{norm[-slen:]}"][sig] += 1
                    if len(bare) > slen:
                        bare_cnt[f"{slen}:{bare[-slen:]}"][sig] += 1
                        if is_mid_cap:
                            cap_cnt[f"{slen}:{bare[-slen:]}"][sig] += 1

        def _finalize(
            table: dict[str, Counter[str]], min_total: int, k: int
        ) -> dict[str, list[tuple[str, float]]]:
            out: dict[str, list[tuple[str, float]]] = {}
            for key, cnt in table.items():
                tot = sum(cnt.values())
                if tot < min_total:
                    continue
                out[key] = [
                    (sig, round(math.log((c + 0.15) / (tot + 0.6)), 4))
                    for sig, c in cnt.most_common(k)
                ]
            return out

        tot_open = max(sum(open_cnt.values()), 1)
        open_fb = [
            (sig, round(math.log((c + 0.15) / (tot_open + 0.6)), 4))
            for sig, c in open_cnt.most_common(top_k)
        ]
        return cls(
            poly=_finalize(poly_cnt, min_total=2, k=top_k),
            bare=_finalize(bare_cnt, min_total=2, k=top_k),
            cap=_finalize(cap_cnt, min_total=2, k=6),
            open_fallback=open_fb or [("N-:----NSM-", -2.5), ("V-:3AAI-S--", -2.8)],
        )

    def lookup(
        self, norm: str, bare: str, *, is_mid_cap: bool
    ) -> list[tuple[str, float]]:
        """Return candidate (sig, log_prob) pairs for an unseen-lemma OOV token."""
        merged: dict[str, float] = {}

        def _add(rows: list[tuple[str, float]], offset: float) -> None:
            for sig, lp in rows:
                sc = lp + offset
                prev = merged.get(sig)
                if prev is None or sc > prev:
                    merged[sig] = sc

        if is_mid_cap:
            for slen in (4, 3, 2):
                if len(bare) > slen:
                    rows = self.cap.get(f"{slen}:{bare[-slen:]}")
                    if rows:
                        _add(rows, -2.9)
                        break

        for slen in (4, 3, 2):
            if len(norm) > slen:
                rows = self.poly.get(f"{slen}:{norm[-slen:]}")
                if rows:
                    _add(rows, -3.1)
                    break

        for slen in (4, 3, 2):
            if len(bare) > slen:
                rows = self.bare.get(f"{slen}:{bare[-slen:]}")
                if rows:
                    _add(rows, -3.35)
                    break

        if not merged:
            _add(self.open_fallback, -3.8)

        ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
        return [(sig, round(lp, 4)) for sig, lp in ranked[:8]]

    def to_dict(self) -> dict[str, object]:
        return {
            "poly": {k: [[s, lp] for s, lp in v] for k, v in sorted(self.poly.items())},
            "bare": {k: [[s, lp] for s, lp in v] for k, v in sorted(self.bare.items())},
            "cap": {k: [[s, lp] for s, lp in v] for k, v in sorted(self.cap.items())},
            "open_fallback": [[s, lp] for s, lp in self.open_fallback],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> _SuffixPriorTable:
        def _parse(
            raw_map: object,
        ) -> dict[str, list[tuple[str, float]]]:
            if not isinstance(raw_map, dict):
                return {}
            return {
                str(k): [(str(r[0]), float(r[1])) for r in v]
                for k, v in raw_map.items()
            }

        raw_fb = data.get("open_fallback", [])
        fb = (
            [(str(r[0]), float(r[1])) for r in raw_fb]
            if isinstance(raw_fb, list)
            else []
        )
        return cls(
            poly=_parse(data.get("poly")),
            bare=_parse(data.get("bare")),
            cap=_parse(data.get("cap")),
            open_fallback=fb or [("N-:----NSM-", -2.5)],
        )


def _guess_oov_lemma(
    clean_surface: str, norm: str, bare: str, mf: GreekMorphFeatures
) -> str:
    """Synthesize a clean citation lemma for an unseen-lemma OOV token."""
    is_cap = bool(clean_surface) and clean_surface[0].isupper()

    def _finish(cand: str) -> str:
        out = _nfc(cand)
        if is_cap and out and out[0].isalpha():
            out = _nfc(out[0].upper() + out[1:])
        return out

    # Preserve acute form of surface itself when already Nom Sg (or Voc Sg / Adverb)
    if mf.pos in {"N-", "A-"} and mf.case in {"N", "V"} and mf.number == "S":
        return _finish(norm)
    if mf.pos == "D-":
        return _finish(norm)
    if mf.pos in {"N-", "A-"} and len(bare) >= 4:
        case = mf.case or "N"
        num = mf.number or "S"
        gnd = mf.gender or "M"
        if bare.endswith("ματων"):
            return _finish(_apply_recessive_with_breathing(bare[:-5] + "μα", norm))
        if bare.endswith("ματος"):
            return _finish(_apply_recessive_with_breathing(bare[:-5] + "μα", norm))
        if bare.endswith("ματι"):
            return _finish(_apply_recessive_with_breathing(bare[:-4] + "μα", norm))
        if bare.endswith("ματα"):
            return _finish(_apply_recessive_with_breathing(bare[:-4] + "μα", norm))
        if bare.endswith("εως"):
            return _finish(_apply_recessive_with_breathing(bare[:-3] + "ις", norm))
        if bare.endswith("εων"):
            return _finish(_apply_recessive_with_breathing(bare[:-3] + "ις", norm))
        if bare.endswith("ιν") and case == "A" and num == "S":
            return _finish(_apply_recessive_with_breathing(bare[:-2] + "ις", norm))
        if bare.endswith(("ου", "ον", "οι", "ων")) and gnd in {"M", "N"}:
            end = "ον" if (gnd == "N" and mf.pos == "N-") else "ος"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith(("ους", "οις")):
            end = "ον" if (gnd == "N" and mf.pos == "N-") else "ος"
            return _finish(_apply_recessive_with_breathing(bare[:-3] + end, norm))
        if bare.endswith("ω") and case == "D" and num == "S":
            end = "ον" if (gnd == "N" and mf.pos == "N-") else "ος"
            return _finish(_apply_recessive_with_breathing(bare[:-1] + end, norm))
        if bare.endswith("αν") and gnd == "F":
            end = "ος" if mf.pos == "A-" else "α"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith("ην") and gnd == "F":
            end = "ος" if mf.pos == "A-" else "η"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith("ην") and gnd == "M":
            return _finish(_apply_recessive_with_breathing(bare[:-2] + "ης", norm))
        if bare.endswith("ας") and gnd == "F":
            end = "ος" if mf.pos == "A-" else "α"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith("ας") and gnd == "M":
            return _finish(_apply_recessive_with_breathing(bare[:-2] + "ης", norm))
        if bare.endswith("ης") and gnd == "F":
            end = "ος" if mf.pos == "A-" else "η"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith(("αις",)):
            end = "ος" if mf.pos == "A-" else "α"
            return _finish(_apply_recessive_with_breathing(bare[:-3] + end, norm))
        if bare.endswith("αι") and gnd == "F":
            end = "ος" if mf.pos == "A-" else "α"
            return _finish(_apply_recessive_with_breathing(bare[:-2] + end, norm))
        if bare.endswith("αι") and gnd == "M":
            return _finish(_apply_recessive_with_breathing(bare[:-2] + "ης", norm))
        if bare.endswith(("α", "η")) and case == "D" and num == "S":
            end = "ος" if mf.pos == "A-" else bare[-1]
            return _finish(_apply_recessive_with_breathing(bare[:-1] + end, norm))
        if bare.endswith("α") and gnd == "N" and num == "P":
            end = "ος" if mf.pos == "A-" else "ον"
            return _finish(_apply_recessive_with_breathing(bare[:-1] + end, norm))
    if mf.pos == "V-" and len(bare) >= 4:
        for vsuf, vend in (
            ("θησονται", "ω"),
            ("θησεται", "ω"),
            ("θησαν", "ω"),
            ("θηναι", "ω"),
            ("μενος", "ομαι"),
            ("μενον", "ομαι"),
            ("μενοι", "ομαι"),
            ("μενη", "ομαι"),
            ("ουσιν", "ω"),
            ("ονται", "ομαι"),
            ("οντες", "ω"),
            ("οντας", "ω"),
            ("εσθαι", "ομαι"),
            ("ασθαι", "ομαι"),
            ("εται", "ομαι"),
            ("ειν", "ω"),
            ("σεν", "ω"),
            ("σαν", "ω"),
            ("ων", "ω"),
        ):
            if bare.endswith(vsuf) and len(bare) > len(vsuf) + 2:
                st = bare[: -len(vsuf)]
                if mf.tense in {"A", "I"} and mf.mood == "I" and st.startswith("ε"):
                    st = st[1:]
                return _finish(_apply_recessive_with_breathing(st + vend, norm))
    return _finish(norm)


def _expand_koine_syncretisms(
    inflector: GreekInflector,
    tok: _TokenInfo,
    base_cands: list[MorphCandidate],
    *,
    max_candidates: int = 14,
) -> list[MorphCandidate]:
    """Expand attested/suffix parses with principled Koine morphological syncretisms."""
    out: list[MorphCandidate] = list(base_cands)
    seen: set[tuple[str, str]] = {(c.lemma, c.sig) for c in base_cands}
    bare = tok.bare

    def _add(lem: str, mf: GreekMorphFeatures, lp: float) -> None:
        sig = mf.signature()
        key = (lem, sig)
        if key not in seen:
            seen.add(key)
            out.append(
                MorphCandidate(
                    lemma=lem,
                    sig=sig,
                    morph=mf,
                    log_prob=round(lp, 4),
                    source="syncretic",
                )
            )

    for c in list(base_cands):
        mf = c.morph
        lem = c.lemma
        lp = c.log_prob
        if mf.pos == "UNK":
            continue

        # 1. Neuter Nominative <-> Accusative syncretism across ALL POS
        if mf.gender == "N" and mf.case in {"N", "A"}:
            other_case = "A" if mf.case == "N" else "N"
            _add(lem, mf.model_copy(update={"case": other_case}), lp - 0.55)

        # 2. Verbal syncretisms
        if mf.pos == "V-":
            # 2sg contract -εω Present Indicative 3sg -εῖ <-> 2sg Imperative -ει
            if (
                mf.tense == "P"
                and mf.voice == "A"
                and bare.endswith("ει")
                and _bare_greek_key(lem).endswith("εω")
            ):
                if mf.mood == "I" and mf.person == "3" and mf.number == "S":
                    _add(
                        lem,
                        mf.model_copy(update={"person": "2", "mood": "D"}),
                        lp - 0.7,
                    )
                elif mf.mood == "D" and mf.person == "2" and mf.number == "S":
                    _add(
                        lem,
                        mf.model_copy(update={"person": "3", "mood": "I"}),
                        lp - 0.7,
                    )
            # 2pl Present (and unaugmented Aorist) Indicative <-> Imperative
            if (
                mf.person == "2"
                and mf.number == "P"
                and mf.mood in {"I", "D"}
                and (
                    mf.tense == "P"
                    or (mf.tense == "A" and bare.endswith(("σατε", "ξατε", "ψατε")))
                )
            ):
                alt_m = "D" if mf.mood == "I" else "I"
                _add(lem, mf.model_copy(update={"mood": alt_m}), lp - 0.65)
            # 1sg -ω Present Indicative <-> Subjunctive
            if (
                mf.person == "1"
                and mf.number == "S"
                and mf.tense == "P"
                and mf.voice == "A"
                and mf.mood in {"I", "S"}
                and bare.endswith("ω")
            ):
                alt_m = "S" if mf.mood == "I" else "I"
                _add(lem, mf.model_copy(update={"mood": alt_m}), lp - 0.65)
            # 1sg -σω/-ξω/-ψω Future Indicative <-> Aorist Subjunctive
            if (
                mf.person == "1"
                and mf.number == "S"
                and mf.voice == "A"
                and bare.endswith(("σω", "ξω", "ψω"))
            ):
                if mf.tense == "F" and mf.mood == "I":
                    _add(
                        lem, mf.model_copy(update={"tense": "A", "mood": "S"}), lp - 0.6
                    )
                elif mf.tense == "A" and mf.mood == "S":
                    _add(
                        lem, mf.model_copy(update={"tense": "F", "mood": "I"}), lp - 0.6
                    )
            # Present / Imperfect / Perfect Middle <-> Passive
            if mf.tense in {"P", "I", "X"} and mf.voice in {"M", "P"}:
                alt_v = "P" if mf.voice == "M" else "M"
                _add(lem, mf.model_copy(update={"voice": alt_v}), lp - 0.55)
            # 1sg <-> 3pl Imperfect / 2nd Aorist Active in -ον / -ουν
            if (
                mf.tense in {"I", "A"}
                and mf.voice == "A"
                and mf.mood == "I"
                and bare.endswith(("ον", "ουν"))
            ):
                if mf.person == "1" and mf.number == "S":
                    _add(
                        lem,
                        mf.model_copy(update={"person": "3", "number": "P"}),
                        lp - 0.6,
                    )
                elif mf.person == "3" and mf.number == "P":
                    _add(
                        lem,
                        mf.model_copy(update={"person": "1", "number": "S"}),
                        lp - 0.6,
                    )
            # 3pl Present Active -ουσι(ν) <-> Active Participle Dat Pl -ουσι(ν)
            if mf.tense == "P" and mf.voice == "A" and bare.endswith(("ουσιν", "ουσι")):
                if mf.mood == "I" and mf.person == "3" and mf.number == "P":
                    _add(
                        lem,
                        GreekMorphFeatures(
                            pos="V-",
                            tense="P",
                            voice="A",
                            mood="P",
                            case="D",
                            number="P",
                            gender="M",
                        ),
                        lp - 0.85,
                    )
                elif mf.mood == "P" and mf.case == "D" and mf.number == "P":
                    _add(
                        lem,
                        GreekMorphFeatures(
                            pos="V-",
                            person="3",
                            tense="P",
                            voice="A",
                            mood="I",
                            number="P",
                        ),
                        lp - 0.75,
                    )

        # 3. Adjective / Participle / Pronoun gender & case syncretisms
        if mf.pos in {"A-", "V-", "RD", "RI", "RR", "RP"} and mf.case is not None:
            if bare.endswith(_SYNCRETIC_GENDERS_MN_SUFS) and mf.gender in {"M", "N"}:
                alt_g = "N" if mf.gender == "M" else "M"
                _add(lem, mf.model_copy(update={"gender": alt_g}), lp - 0.6)
            if bare.endswith("ων") and mf.case == "G" and mf.number == "P":
                for alt_g in ("M", "F", "N"):
                    if alt_g != mf.gender:
                        _add(lem, mf.model_copy(update={"gender": alt_g}), lp - 0.65)
            if bare.endswith("ον") and mf.number == "S" and mf.case in {"N", "A"}:
                for alt_c, alt_g in (("A", "M"), ("N", "N"), ("A", "N")):
                    _add(
                        lem,
                        mf.model_copy(update={"case": alt_c, "gender": alt_g}),
                        lp - 0.6,
                    )
                if mf.pos == "A-":
                    _add(
                        lem,
                        mf.model_copy(update={"case": "A", "gender": "F"}),
                        lp - 0.9,
                    )
            if (
                bare.endswith(("εις", "ες"))
                and mf.number == "P"
                and mf.gender in {"M", "F"}
            ):
                alt_g = "F" if mf.gender == "M" else "M"
                _add(lem, mf.model_copy(update={"gender": alt_g}), lp - 0.65)
                if bare.endswith("εις") and mf.case in {"N", "A"}:
                    alt_c = "A" if mf.case == "N" else "N"
                    _add(lem, mf.model_copy(update={"case": alt_c}), lp - 0.65)
            if mf.pos == "A-" and bare.endswith(("ος", "ω", "οις", "ους", "ου")):
                if mf.gender == "M":
                    _add(lem, mf.model_copy(update={"gender": "F"}), lp - 0.95)
                elif mf.gender == "F":
                    _add(lem, mf.model_copy(update={"gender": "M"}), lp - 0.75)

        # 4. 1st-declension feminine -ας: Gen Sg <-> Acc Pl
        if (
            mf.pos in {"N-", "A-"}
            and mf.gender == "F"
            and bare.endswith("ας")
            and (mf.case, mf.number) in {("G", "S"), ("A", "P")}
        ):
            if mf.case == "G":
                _add(lem, mf.model_copy(update={"case": "A", "number": "P"}), lp - 0.75)
            else:
                _add(lem, mf.model_copy(update={"case": "G", "number": "S"}), lp - 0.75)

        # 5. Nominative <-> Vocative syncretism
        if mf.pos in {"N-", "A-", "V-"} and mf.case in {"N", "V"}:
            if mf.number == "P" or (
                mf.number == "S"
                and (mf.gender in {"F", "N"} or not bare.endswith("ος"))
            ):
                alt_c = "V" if mf.case == "N" else "N"
                _add(lem, mf.model_copy(update={"case": alt_c}), lp - 1.1)

        # 6. Interrogative τίς <-> Indefinite τις twin lemma
        if mf.pos == "RI" and lem in {"τίς", "τις"}:
            twin = "τις" if lem == "τίς" else "τίς"
            _add(twin, mf, lp - 0.5)

    # Keep attested candidates first, then syncretic expansions up to max_candidates
    if len(out) > max_candidates:
        out = out[:max_candidates]
    return out


class KoineMorphTagger:
    """Contextual Koine Greek morphological tagger (Averaged Structured Perceptron)."""

    def __init__(
        self,
        *,
        inflector: GreekInflector,
        suffix_priors: _SuffixPriorTable,
        weights: dict[str, float],
        metadata: dict[str, object] | None = None,
    ) -> None:
        self._inflector = inflector
        self._suffix_priors = suffix_priors
        self._weights = weights
        self.metadata: dict[str, object] = dict(metadata or {})

    @property
    def inflector(self) -> GreekInflector:
        return self._inflector

    def _tokenize(self, words: Sequence[str]) -> list[_TokenInfo]:
        infos: list[_TokenInfo] = []
        for raw in words:
            clean, hb, ha = _clean_token(raw)
            if not clean:
                infos.append(
                    _TokenInfo(
                        raw=raw,
                        clean="",
                        norm="",
                        bare="",
                        is_cap=False,
                        accent_shape="none",
                        ends_isub1=False,
                        ends_isub2=False,
                        is_punct=True,
                        has_punct_before=True,
                        has_punct_after=True,
                    )
                )
                continue
            norm = _normalize_polytonic_for_match(clean)
            bare = _bare_greek_key(norm)
            is_poly = _has_polytonic_marks(norm)
            infos.append(
                _TokenInfo(
                    raw=raw,
                    clean=clean,
                    norm=norm,
                    bare=bare,
                    is_cap=clean[0].isupper(),
                    accent_shape=_accent_shape(clean),
                    ends_isub1=_ends_with_iota_sub(norm, 1) if is_poly else False,
                    ends_isub2=_ends_with_iota_sub(norm, 2) if is_poly else False,
                    is_punct=False,
                    has_punct_before=hb,
                    has_punct_after=ha,
                )
            )
        return infos

    @staticmethod
    def _candidates_for_token(
        inflector: GreekInflector,
        suffix_priors: _SuffixPriorTable,
        tok: _TokenInfo,
        idx: int,
    ) -> list[MorphCandidate]:
        if tok.is_punct:
            mf = GreekMorphFeatures(pos="UNK")
            return [MorphCandidate(tok.raw, mf.signature(), mf, 0.0, "exact")]

        raw_parses = inflector.analyze_surface(tok.clean)

        # Classify source tier from inflector lookup state
        norm = tok.norm
        in_exact = (
            norm in inflector._surface_analyses
            or (
                norm.endswith(("σιν", "εν"))
                and len(norm) > 3
                and norm[:-1] in inflector._surface_analyses
            )
            or (
                norm.endswith(("σι", "ε"))
                and len(norm) > 2
                and (norm + "ν") in inflector._surface_analyses
            )
        )
        in_bare = tok.bare in inflector._bare_analyses

        base: list[MorphCandidate] = []
        has_strong_parse = False
        for lem, mf, lp in raw_parses:
            if mf.pos == "UNK":
                continue
            if in_exact:
                src = "exact"
                has_strong_parse = True
            elif in_bare and lp > -2.0:
                src = "bare"
                has_strong_parse = True
            elif lp > -3.5:
                src = "known_suf"
                has_strong_parse = True
            else:
                src = "oov_suf"
            base.append(MorphCandidate(lem, mf.signature(), mf, lp, src))

        if has_strong_parse:
            return _expand_koine_syncretisms(inflector, tok, base)

        # Tier C: unseen-lemma OOV -> empirical rare-word suffix prior candidates
        is_mid_cap = idx > 0 and tok.is_cap
        suf_cands = suffix_priors.lookup(norm, tok.bare, is_mid_cap=is_mid_cap)
        seen: set[tuple[str, str]] = {(c.lemma, c.sig) for c in base}
        for sig, lp in suf_cands:
            mf = GreekInflector.parse_signature(sig)
            lem = _guess_oov_lemma(tok.clean, norm, tok.bare, mf)
            key = (lem, sig)
            if key not in seen:
                seen.add(key)
                base.append(MorphCandidate(lem, sig, mf, lp, "oov_suf"))

        if not base:
            mf = GreekMorphFeatures(pos="UNK")
            return [
                MorphCandidate(tok.bare or tok.clean, mf.signature(), mf, -5.0, "unk")
            ]
        return _expand_koine_syncretisms(inflector, tok, base)

    @staticmethod
    def _build_clause_infos(
        tokens: list[_TokenInfo],
        candidates: list[list[MorphCandidate]],
    ) -> tuple[list[_ClauseInfo], list[int]]:
        """Segment sentence into clauses and extract clause-level syntax cues."""
        n = len(tokens)
        # First detect which indices hold finite verbs (from top-1 non-syncretic parse)
        is_fin_verb: list[bool] = [False] * n
        verb_meta: list[tuple[str, str, str, str, bool, bool] | None] = [None] * n
        for i in range(n):
            if tokens[i].is_punct or not candidates[i]:
                continue
            top = candidates[i][0]
            mf = top.morph
            if mf.pos == "V-" and mf.mood in _FINITE_MOODS:
                is_fin_verb[i] = True
                verb_meta[i] = (
                    top.lemma,
                    mf.person or "-",
                    mf.number or "-",
                    mf.voice or "-",
                    top.lemma in _COPULA_LEMMAS,
                    top.lemma in _INTRANS_LEMMAS,
                )

        # Identify clause boundaries (respecting Wackernagel postpositives)
        break_set: set[int] = {0, n}
        for i in range(1, n):
            tok = tokens[i]
            if tok.is_punct or tokens[i - 1].has_punct_after or tok.has_punct_before:
                break_set.add(i)
                continue
            if tok.norm in _HARD_CLAUSE_BREAKS:
                break_set.add(i)
                continue
            if tok.norm in _POSTPOSITIVE_CLAUSE_BREAKS:
                # Postpositives sit in 2nd position -> clause starts at i - 1.
                if i - 1 > 0:
                    break_set.add(i - 1)
                continue
            # Split at καί if there is a finite verb both before (since last break)
            # and after (before next hard/postpositive break)
            if tok.norm == "καί":
                prev_b = max(b for b in break_set if b < i)
                has_v_left = any(is_fin_verb[k] for k in range(prev_b, i))
                has_v_right = False
                for k in range(i + 1, n):
                    if tokens[k].is_punct or tokens[k].norm in _HARD_CLAUSE_BREAKS:
                        break
                    if k > i + 1 and tokens[k].norm in _POSTPOSITIVE_CLAUSE_BREAKS:
                        break
                    if is_fin_verb[k]:
                        has_v_right = True
                        break
                if has_v_left and has_v_right:
                    break_set.add(i)
        breaks = sorted(break_set)

        clauses: list[_ClauseInfo] = []
        tok_to_clause: list[int] = [0] * n
        for c_idx in range(len(breaks) - 1):
            st, en = breaks[c_idx], breaks[c_idx + 1]
            fverbs: list[tuple[int, str, str, str, str, bool, bool]] = []
            unambig_nom: list[int] = []
            unambig_acc: list[int] = []
            for i in range(st, en):
                tok_to_clause[i] = c_idx
                vm = verb_meta[i]
                if vm is not None:
                    fverbs.append((i, *vm))
                if tokens[i].is_punct or not candidates[i]:
                    continue
                # Collect cases from non-syncretic candidates (high confidence)
                strong_cases = {
                    c.morph.case
                    for c in candidates[i]
                    if c.source in {"exact", "bare", "known_suf"}
                    and c.morph.case is not None
                }
                if not strong_cases:
                    strong_cases = {
                        c.morph.case
                        for c in candidates[i][:2]
                        if c.morph.case is not None
                    }
                # Definite articles like ὁ/ἡ/οἱ/αἱ and τόν/τήν/τούς/τάς are unambiguous
                art = _ARTICLE_CNGS.get(tokens[i].norm)
                if art is not None:
                    strong_cases = {cng[0] for cng in art}
                if strong_cases == {"N"}:
                    unambig_nom.append(i)
                elif strong_cases == {"A"}:
                    unambig_acc.append(i)
            clauses.append(
                _ClauseInfo(
                    start=st,
                    end=en,
                    finite_verbs=fverbs,
                    unambig_nom_idxs=unambig_nom,
                    unambig_acc_idxs=unambig_acc,
                )
            )
        return clauses, tok_to_clause

    @staticmethod
    def _extract_unary_features(
        tokens: list[_TokenInfo],
        candidates: list[list[MorphCandidate]],
        clauses: list[_ClauseInfo],
        tok_to_clause: list[int],
        i: int,
        cand_idx: int,
    ) -> list[str]:
        """Extract local and clause-level binary features for candidate ``cand_idx``."""
        tok = tokens[i]
        c = candidates[i][cand_idx]
        mf = c.morph
        n = len(tokens)
        if tok.is_punct:
            return ["PUNCT"]

        w = tok.norm
        bare = tok.bare
        sig = c.sig
        pos = mf.pos
        case = mf.case or "-"
        num = mf.number or "-"
        gnd = mf.gender or "-"
        cng = f"{case}{num}{gnd}"
        vmood = f"{mf.tense or '-'}{mf.voice or '-'}{mf.mood or '-'}"

        feats: list[str] = [
            f"src:{c.source}",
            f"src_pos:{c.source}|{pos}",
            f"top1:{int(cand_idx == 0)}|{c.source}",
            f"w_sig:{w}|{sig}",
            f"w_pos:{w}|{pos}",
            f"w_lem:{w}|{c.lemma}",
            f"pos:{pos}",
            f"sig:{sig}",
            f"acc:{tok.accent_shape}|{pos}|{case}|{mf.mood or '-'}",
            f"acc_lem:{tok.accent_shape}|{bare}|{c.lemma}",
        ]
        if case != "-":
            feats.append(f"w_cng:{w}|{cng}")
            feats.append(f"cng:{pos}|{cng}")
        if pos == "V-":
            feats.append(f"w_vm:{w}|{vmood}")
            feats.append(f"vm:{vmood}|{mf.person or '-'}{num}")
            if mf.mood == "P":
                feats.append(f"vp_cng:{vmood}|{cng}")

        # Orthographic / suffix features (vital for OOV and rare words)
        if tok.is_cap:
            feats.append(f"cap:{int(i > 0)}|{pos}|{case}")
        if tok.ends_isub1:
            feats.append(f"isub1:{pos}|{case}|{mf.mood or '-'}")
        if tok.ends_isub2:
            feats.append(f"isub2:{pos}|{mf.mood or '-'}")
        for slen in (2, 3, 4):
            if len(bare) >= slen:
                suf = bare[-slen:]
                feats.append(f"s{slen}_pos:{suf}|{pos}")
                if case != "-":
                    feats.append(f"s{slen}_cng:{suf}|{cng}")
                if pos == "V-":
                    feats.append(f"s{slen}_vm:{suf}|{vmood}")

        # Local lexical window (-2, -1, +1, +2)
        w_m1 = tokens[i - 1].norm if i > 0 and not tokens[i - 1].is_punct else "<BOS>"
        w_m2 = tokens[i - 2].norm if i > 1 and not tokens[i - 2].is_punct else "<BOS2>"
        w_p1 = (
            tokens[i + 1].norm if i + 1 < n and not tokens[i + 1].is_punct else "<EOS>"
        )
        w_p2 = (
            tokens[i + 2].norm if i + 2 < n and not tokens[i + 2].is_punct else "<EOS2>"
        )

        feats.append(f"wm1_pos:{w_m1}|{pos}")
        feats.append(f"wp1_pos:{w_p1}|{pos}")
        feats.append(f"wm1_lem:{w_m1}|{c.lemma}")
        feats.append(f"wp1_lem:{w_p1}|{c.lemma}")
        if case != "-":
            feats.append(f"wm1_c:{w_m1}|{case}")
            feats.append(f"wm1_cng:{w_m1}|{cng}")
            feats.append(f"wm2_c:{w_m2}|{case}")
            feats.append(f"wp1_c:{w_p1}|{case}")
            feats.append(f"wp1_cng:{w_p1}|{cng}")
            feats.append(f"wp2_c:{w_p2}|{case}")
        if pos == "V-":
            feats.append(f"wm1_vm:{w_m1}|{vmood}")
            feats.append(f"wm2_vm:{w_m2}|{vmood}")
            feats.append(f"wp1_vm:{w_p1}|{vmood}")

        # Definite article left-context agreement (dist 1 or 2)
        if case != "-":
            for d in (1, 2):
                if i - d >= 0 and not tokens[i - d].is_punct:
                    art_cngs = _ARTICLE_CNGS.get(tokens[i - d].norm)
                    if art_cngs is not None:
                        exact_match = (case, num, gnd) in art_cngs
                        case_match = any(a[0] == case for a in art_cngs)
                        feats.append(f"art_d{d}_eq:{int(exact_match)}|{pos}")
                        feats.append(f"art_d{d}_ceq:{int(case_match)}|{pos}")
                        feats.append(f"art_d{d}_w:{tokens[i - d].norm}|{cng}")
                        break

        # Lookahead compatibility for articles / determiners / adjectives
        # (including skipping a Wackernagel 2nd-position postpositive like γάρ/δέ)
        if (
            pos in {"RA", "RD", "A-", "RI", "RR"}
            and i + 1 < n
            and not tokens[i + 1].is_punct
        ):
            nxt_idx = (
                i + 2
                if (
                    tokens[i + 1].norm in _POSTPOSITIVE_CLAUSE_BREAKS
                    and i + 2 < n
                    and not tokens[i + 2].is_punct
                )
                else i + 1
            )
            nxt_cands = candidates[nxt_idx]
            if nxt_cands:
                nxt_top = nxt_cands[0].morph
                if nxt_top.case is not None:
                    nxt_cngs = {
                        (nc.morph.case, nc.morph.number, nc.morph.gender)
                        for nc in nxt_cands
                        if nc.morph.case is not None
                    }
                    cng_in_nxt = int((mf.case, mf.number, mf.gender) in nxt_cngs)
                    feats.append(f"nxt_cng_ok:{pos}|{cng_in_nxt}")
                    feats.append(f"nxt_pos_c:{pos}|{nxt_top.pos}|{case}")
                    if nxt_idx == i + 2:
                        feats.append(f"postp_nxt_cng:{pos}|{cng_in_nxt}")
                        g_eq = int(mf.gender == nxt_top.gender)
                        feats.append(f"postp_nxt_g:{pos}|{g_eq}|{gnd}")

        clause = clauses[tok_to_clause[i]]

        # Preposition government window (up to 3 tokens left within clause)
        if case != "-":
            for d in (1, 2, 3):
                j = i - d
                if j < clause.start:
                    break
                if tokens[j].is_punct:
                    break
                if (
                    candidates[j]
                    and candidates[j][0].morph.pos == "V-"
                    and candidates[j][0].morph.mood in _FINITE_MOODS
                ):
                    break
                if tokens[j].bare in _PREPOSITIONS_BARE:
                    pb = tokens[j].bare
                    feats.append(f"prep_c:{pb}|{case}")
                    feats.append(f"prep_d{d}_c:{pb}|{case}")
                    if gnd == "N" and case in {"N", "A"}:
                        feats.append(f"prep_na:{pb}|{case}")
                    break

        # Mood trigger window + sentence-level verb mood continuity
        if pos == "V-" and mf.mood is not None:
            has_other_fverb = any(fv[0] != i for fv in clause.finite_verbs)
            feats.append(f"cl_othfv:{int(has_other_fverb)}|{mf.mood}")
            # Nearest finite verb mood earlier/later in the sentence
            for k in range(i - 1, -1, -1):
                if candidates[k]:
                    km = candidates[k][0].morph
                    if km.pos == "V-" and km.mood in _FINITE_MOODS:
                        feats.append(f"pv_mood:{km.mood}|{mf.mood}")
                        if mf.person == "2":
                            feats.append(f"pv_mood2:{km.mood}|{mf.mood}")
                        break
            for k in range(i + 1, n):
                if candidates[k]:
                    km = candidates[k][0].morph
                    if km.pos == "V-" and km.mood in _FINITE_MOODS:
                        feats.append(f"nv_mood:{km.mood}|{mf.mood}")
                        if mf.person == "2":
                            feats.append(f"nv_mood2:{km.mood}|{mf.mood}")
                        break
            found_trig = False
            for d in range(1, 6):
                j = i - d
                if j < clause.start:
                    break
                trig = _MOOD_TRIGGERS.get(tokens[j].norm)
                if trig is not None:
                    # Detect emphatic double negative οὐ μή
                    if (
                        trig == "me"
                        and j - 1 >= clause.start
                        and _MOOD_TRIGGERS.get(tokens[j - 1].norm) == "ou"
                    ):
                        trig = "ou_me"
                    feats.append(f"mtrig:{trig}|{mf.mood}")
                    feats.append(f"mtrig_tm:{trig}|{mf.tense or '-'}{mf.mood}")
                    feats.append(f"mtrig_pos:{trig}|{vmood}")
                    found_trig = True
                    break
            if not found_trig:
                feats.append(f"mtrig_none:{int(i == clause.start)}|{mf.mood}")

        # Clause-level subject/object/verb context (key for Neuter N vs A)
        if case in {"N", "A", "G", "D", "V"}:
            other_nom = any(idx != i for idx in clause.unambig_nom_idxs)
            other_nom_left = any(idx < i for idx in clause.unambig_nom_idxs)
            other_nom_right = any(idx > i for idx in clause.unambig_nom_idxs)
            other_acc = any(idx != i for idx in clause.unambig_acc_idxs)
            # Exclude our own article if i-1 is our article (e.g. ὁ λόγος)
            if i - 1 in clause.unambig_nom_idxs and tokens[i - 1].norm in _ARTICLE_CNGS:
                other_nom = any(
                    idx not in {i, i - 1} for idx in clause.unambig_nom_idxs
                )
                other_nom_left = any(idx < i - 1 for idx in clause.unambig_nom_idxs)
            if i - 1 in clause.unambig_acc_idxs and tokens[i - 1].norm in _ARTICLE_CNGS:
                other_acc = any(
                    idx not in {i, i - 1} for idx in clause.unambig_acc_idxs
                )

            is_neut_na = gnd == "N" and case in {"N", "A"}
            feats.append(f"cl_onom:{int(other_nom)}|{case}")
            feats.append(f"cl_oacc:{int(other_acc)}|{case}")
            if is_neut_na:
                feats.append(
                    f"na_onom:{int(other_nom)}|{int(other_nom_left)}|{int(other_nom_right)}|{case}"
                )
                feats.append(f"na_oacc:{int(other_acc)}|{case}")

            # Nearest finite verb in the same clause (preferring left, else right)
            nearest_v: tuple[int, str, str, str, str, bool, bool] | None = None
            best_dist = 999
            for fv in clause.finite_verbs:
                v_idx = fv[0]
                if v_idx == i:
                    continue
                dist = abs(i - v_idx)
                if dist < best_dist or (dist == best_dist and v_idx < i):
                    best_dist = dist
                    nearest_v = fv

            if nearest_v is not None:
                v_idx, v_lem, v_per, v_num, v_voi, is_cop, is_intr = nearest_v
                rel = "after" if i > v_idx else "before"
                feats.append(f"cv_cop:{int(is_cop)}|{case}")
                feats.append(f"cv_intr:{int(is_intr)}|{case}")
                feats.append(f"cv_pvn:{v_per}{v_num}{v_voi}|{rel}|{case}")
                feats.append(f"cv_lem:{v_lem}|{rel}|{case}")
                if is_neut_na:
                    feats.append(f"na_cop:{int(is_cop)}|{rel}|{case}")
                    feats.append(f"na_intr:{int(is_intr)}|{rel}|{case}")
                    feats.append(
                        f"na_vper:{v_per}|{v_voi}|{rel}|{int(other_nom)}|{case}"
                    )
                    feats.append(f"na_vnum:{v_per}{v_num}|{num}|{case}")
                    feats.append(f"na_vlem:{v_lem}|{case}")
                    feats.append(f"na_vlem_rel:{v_lem}|{rel}|{case}")
            else:
                feats.append(f"cv_none:{case}")
                if is_neut_na:
                    feats.append(f"na_vnone:{int(other_nom)}|{case}")

            # Adjacent participle / infinitive governor (within 2 tokens)
            for d, direction in ((-1, "L1"), (-2, "L2"), (1, "R1"), (2, "R2")):
                j = i + d
                if clause.start <= j < clause.end and candidates[j]:
                    jm = candidates[j][0].morph
                    if jm.pos == "V-" and jm.mood in {"P", "N"}:
                        jlem = candidates[j][0].lemma
                        jcop = int(jlem in _COPULA_LEMMAS or jlem in _INTRANS_LEMMAS)
                        feats.append(
                            f"adj_vn:{direction}|{jm.mood}{jm.voice or '-'}|{case}"
                        )
                        if is_neut_na:
                            jmv = f"{jm.mood}{jm.voice or '-'}"
                            feats.append(f"na_adj_vn:{direction}|{jlem}|{jmv}|{case}")
                            feats.append(
                                f"na_adj_vncop:{direction}|{jm.mood}|{jcop}|{case}"
                            )
                        break

            # Coordination case parallelism (καί / ἤ / οὐδέ)
            if i - 1 >= 0 and tokens[i - 1].norm in _COORD_CONJS:
                for back in (2, 3):
                    if i - back >= 0 and candidates[i - back]:
                        bc = candidates[i - back][0].morph.case
                        if bc is not None:
                            feats.append(f"coord_l:{bc}|{case}|{int(bc == case)}")
                            break
            elif (
                i - 2 >= 0
                and tokens[i - 1].norm in _ARTICLE_CNGS
                and tokens[i - 2].norm in _COORD_CONJS
            ):
                for back in (3, 4):
                    if i - back >= 0 and candidates[i - back]:
                        bc = candidates[i - back][0].morph.case
                        if bc is not None:
                            feats.append(f"coord_la:{bc}|{case}|{int(bc == case)}")
                            break
            if i + 1 < n and tokens[i + 1].norm in _COORD_CONJS:
                for fwd in (2, 3):
                    if i + fwd < n and candidates[i + fwd]:
                        fc = candidates[i + fwd][0].morph.case
                        if fc is not None:
                            feats.append(f"coord_r:{fc}|{case}|{int(fc == case)}")
                            break

        return feats

    @staticmethod
    def _extract_edge_features(
        prev_tok: _TokenInfo,
        prev_c: MorphCandidate,
        cur_c: MorphCandidate,
    ) -> list[str]:
        """Extract transition features between adjacent candidate analyses."""
        pm = prev_c.morph
        cm = cur_c.morph
        ppos = pm.pos
        cpos = cm.pos
        feats: list[str] = [
            f"tp:{ppos}|{cpos}",
            f"ts:{prev_c.sig}|{cur_c.sig}",
        ]
        pc = pm.case
        cc = cm.case
        if pc is not None and cc is not None:
            pn = pm.number
            cn = cm.number
            pg = pm.gender
            cg = cm.gender
            ceq = int(pc == cc)
            neq = int(pn == cn)
            geq = int(pg == cg)
            feats.append(f"tc:{pc}|{cc}")
            feats.append(f"tcng_eq:{ceq}{neq}{geq}")
            feats.append(f"tgnd:{pg or '-'}|{cg or '-'}")
            feats.append(f"tnum:{pn or '-'}|{cn or '-'}")
            feats.append(f"tag:{ppos}|{cpos}|{ceq}{neq}{geq}")
            feats.append(f"tagc:{ppos}|{cpos}|{ceq}")
            if ppos == "RA":
                feats.append(
                    f"t_ra:{pc}{pn or '-'}{pg or '-'}|{cpos}|{cc}{cn or '-'}{cg or '-'}"
                )
        elif pc is not None:
            feats.append(f"tcp:{pc}|{cpos}")
            if pc == "N" and cpos == "V-" and cm.mood in _FINITE_MOODS:
                png = f"{pm.number or '-'}{pm.gender or '-'}"
                cpn = f"{cm.person or '-'}{cm.number or '-'}"
                feats.append(f"tnv:{png}|{cpn}")
        elif cc is not None:
            feats.append(f"tpc:{ppos}|{cc}")
            if ppos == "P-":
                feats.append(f"tprep:{prev_tok.bare}|{cc}")
            elif ppos == "V-" and pm.mood in _FINITE_MOODS:
                pvn = f"{pm.person or '-'}{pm.number or '-'}{pm.voice or '-'}"
                ccng = f"{cc}{cm.number or '-'}{cm.gender or '-'}"
                feats.append(f"tvn:{pvn}|{ccng}")
        if cpos == "V-" and cm.mood is not None:
            feats.append(f"tpm:{ppos}|{cm.mood}")
            feats.append(f"twm:{prev_tok.norm}|{cm.mood}")
        return feats

    @staticmethod
    def _extract_bos_features(cur_c: MorphCandidate) -> list[str]:
        cm = cur_c.morph
        return [
            f"bos_p:{cm.pos}",
            f"bos_cm:{cm.pos}|{cm.case or '-'}|{cm.mood or '-'}",
        ]

    @staticmethod
    def _extract_eos_features(cur_c: MorphCandidate) -> list[str]:
        cm = cur_c.morph
        return [
            f"eos_p:{cm.pos}",
            f"eos_cm:{cm.pos}|{cm.case or '-'}|{cm.mood or '-'}",
        ]

    @staticmethod
    def _score_edge(
        prev_tok_norm: str,
        prev_tok_bare: str,
        prev_c: MorphCandidate,
        cur_c: MorphCandidate,
        get: Callable[[str, float], float],
    ) -> float:
        """Compute transition score inline without allocating a feature list."""
        pm = prev_c.morph
        cm = cur_c.morph
        ppos = pm.pos
        cpos = cm.pos
        sc: float = get(f"tp:{ppos}|{cpos}", 0.0) + get(
            f"ts:{prev_c.sig}|{cur_c.sig}", 0.0
        )
        pc = pm.case
        cc = cm.case
        if pc is not None and cc is not None:
            pn = pm.number
            cn = cm.number
            pg = pm.gender
            cg = cm.gender
            ceq = 1 if pc == cc else 0
            neq = 1 if pn == cn else 0
            geq = 1 if pg == cg else 0
            sc += (
                get(f"tc:{pc}|{cc}", 0.0)
                + get(f"tcng_eq:{ceq}{neq}{geq}", 0.0)
                + get(f"tgnd:{pg or '-'}|{cg or '-'}", 0.0)
                + get(f"tnum:{pn or '-'}|{cn or '-'}", 0.0)
                + get(f"tag:{ppos}|{cpos}|{ceq}{neq}{geq}", 0.0)
                + get(f"tagc:{ppos}|{cpos}|{ceq}", 0.0)
            )
            if ppos == "RA":
                pcng = f"{pc}{pn or '-'}{pg or '-'}"
                ccng = f"{cc}{cn or '-'}{cg or '-'}"
                sc += get(f"t_ra:{pcng}|{cpos}|{ccng}", 0.0)
        elif pc is not None:
            sc += get(f"tcp:{pc}|{cpos}", 0.0)
            if pc == "N" and cpos == "V-" and cm.mood in _FINITE_MOODS:
                png = f"{pm.number or '-'}{pm.gender or '-'}"
                cpn = f"{cm.person or '-'}{cm.number or '-'}"
                sc += get(f"tnv:{png}|{cpn}", 0.0)
        elif cc is not None:
            sc += get(f"tpc:{ppos}|{cc}", 0.0)
            if ppos == "P-":
                sc += get(f"tprep:{prev_tok_bare}|{cc}", 0.0)
            elif ppos == "V-" and pm.mood in _FINITE_MOODS:
                pvn = f"{pm.person or '-'}{pm.number or '-'}{pm.voice or '-'}"
                ccng = f"{cc}{cm.number or '-'}{cm.gender or '-'}"
                sc += get(f"tvn:{pvn}|{ccng}", 0.0)
        if cpos == "V-" and cm.mood is not None:
            sc += get(f"tpm:{ppos}|{cm.mood}", 0.0) + get(
                f"twm:{prev_tok_norm}|{cm.mood}", 0.0
            )
        return sc

    def _viterbi_decode(
        self,
        tokens: list[_TokenInfo],
        candidates: list[list[MorphCandidate]],
        clauses: list[_ClauseInfo],
        tok_to_clause: list[int],
        weights: dict[str, float],
    ) -> list[int]:
        """Run exact linear-chain Viterbi decoding over candidate lattices."""
        n = len(tokens)
        if n == 0:
            return []
        w_get = weights.get
        w_prior = w_get("prior_lp", 1.0)
        score_edge = self._score_edge

        # Precompute unary scores per token/candidate
        unary_scores: list[list[float]] = []
        for i in range(n):
            cands_i = candidates[i]
            scores_i: list[float] = []
            for c_idx, c in enumerate(cands_i):
                feats = self._extract_unary_features(
                    tokens, candidates, clauses, tok_to_clause, i, c_idx
                )
                sc = w_prior * (c.log_prob * 0.5)
                for f in feats:
                    sc += w_get(f, 0.0)
                if i == 0:
                    for f in self._extract_bos_features(c):
                        sc += w_get(f, 0.0)
                if i == n - 1:
                    for f in self._extract_eos_features(c):
                        sc += w_get(f, 0.0)
                scores_i.append(sc)
            unary_scores.append(scores_i)

        dp: list[list[float]] = [unary_scores[0]]
        back: list[list[int]] = [[-1] * len(candidates[0])]

        for i in range(1, n):
            prev_cands = candidates[i - 1]
            cur_cands = candidates[i]
            prev_dp = dp[i - 1]
            prev_tok = tokens[i - 1]
            p_norm = prev_tok.norm
            p_bare = prev_tok.bare
            cur_dp: list[float] = []
            cur_back: list[int] = []
            for cur_idx, cur_c in enumerate(cur_cands):
                u_sc = unary_scores[i][cur_idx]
                best_sc = -1e30
                best_p = 0
                for p_idx, prev_c in enumerate(prev_cands):
                    cand_sc = (
                        prev_dp[p_idx]
                        + score_edge(p_norm, p_bare, prev_c, cur_c, w_get)
                        + u_sc
                    )
                    if cand_sc > best_sc:
                        best_sc = cand_sc
                        best_p = p_idx
                cur_dp.append(best_sc)
                cur_back.append(best_p)
            dp.append(cur_dp)
            back.append(cur_back)

        # Backtrack
        last_scores = dp[-1]
        best_last = 0
        best_val = last_scores[0]
        for idx in range(1, len(last_scores)):
            if last_scores[idx] > best_val:
                best_val = last_scores[idx]
                best_last = idx

        path = [0] * n
        cur = best_last
        for i in range(n - 1, -1, -1):
            path[i] = cur
            cur = back[i][cur]
        return path

    def tag_sentence(
        self, words: Sequence[str]
    ) -> list[tuple[str, GreekMorphFeatures]]:
        """Predict contextually disambiguated ``(lemma, morph)`` per token."""
        if not words:
            return []
        tokens = self._tokenize(words)
        candidates = [
            self._candidates_for_token(self._inflector, self._suffix_priors, tok, idx)
            for idx, tok in enumerate(tokens)
        ]
        clauses, tok_to_clause = self._build_clause_infos(tokens, candidates)
        path = self._viterbi_decode(
            tokens, candidates, clauses, tok_to_clause, self._weights
        )
        return [
            (candidates[i][path[i]].lemma, candidates[i][path[i]].morph)
            for i in range(len(tokens))
        ]

    @staticmethod
    def _best_gold_candidate_idx(
        cands: list[MorphCandidate], gold_lemma: str, gold_morph: GreekMorphFeatures
    ) -> int:
        """Select the highest-overlap candidate index matching the gold annotation."""
        gold_sig = gold_morph.signature()
        gold_lem = _nfc(gold_lemma)
        best_idx = 0
        best_score = -1
        for idx, c in enumerate(cands):
            sc = 0
            if c.sig == gold_sig:
                sc += 100
            if c.lemma == gold_lem:
                sc += 40
            if c.morph.pos == gold_morph.pos:
                sc += 20
            if gold_morph.case is not None and c.morph.case == gold_morph.case:
                sc += 12
            if gold_morph.number is not None and c.morph.number == gold_morph.number:
                sc += 4
            if gold_morph.gender is not None and c.morph.gender == gold_morph.gender:
                sc += 4
            if gold_morph.mood is not None and c.morph.mood == gold_morph.mood:
                sc += 8
            if gold_morph.tense is not None and c.morph.tense == gold_morph.tense:
                sc += 4
            if gold_morph.voice is not None and c.morph.voice == gold_morph.voice:
                sc += 4
            if gold_morph.person is not None and c.morph.person == gold_morph.person:
                sc += 4
            if sc > best_score:
                best_score = sc
                best_idx = idx
        return best_idx

    @classmethod
    def train(
        cls,
        train_units: Sequence[GreekUnit],
        *,
        excluded_ids: Collection[str] = (),
        blind_policy: BlindExclusionPolicy | None = None,
        epochs: int = 8,
        jackknife_folds: int = 5,
        seed: int = 42,
        min_weight: float = 0.01,
    ) -> KoineMorphTagger:
        """Train an Averaged Structured Perceptron strictly on clean ``train_units``.

        Refuses any unit matching ``excluded_ids`` or forbidden witness IDs via
        ``assert_clean_training_unit``. Uses deterministic K-fold jackknifing
        inside ``train_units`` so candidate generation reflects realistic OOV
        and syncretism behavior during training.
        """
        excl = set(excluded_ids)
        clean_units = list(train_units)
        for u in clean_units:
            assert_clean_training_unit(
                u.unit_id,
                source_id=u.source_id,
                excluded_ids=excl,
                blind_policy=blind_policy,
            )
            if blind_policy is not None:
                blind_policy.assert_clean(
                    u.unit_id,
                    source_id=u.source_id,
                    greek_text=u.normalized_text,
                )
        if not clean_units:
            msg = "train_units must be non-empty"
            raise ValueError(msg)

        # Build final full-train analyzer & suffix table
        full_inflector = _build_inflector_from_units(clean_units, excluded_ids=excl)
        full_suffix_priors = _SuffixPriorTable.build(clean_units)

        # Precompute training lattices with K-fold jackknifing (when enough units exist)
        n_units = len(clean_units)
        effective_folds = (
            min(jackknife_folds, n_units)
            if n_units >= 20 and jackknife_folds >= 2
            else 1
        )
        fold_analyzers: list[tuple[GreekInflector, _SuffixPriorTable]] = []
        if effective_folds > 1:
            for f in range(effective_folds):
                fold_train = [
                    u for idx, u in enumerate(clean_units) if idx % effective_folds != f
                ]
                f_inf = _build_inflector_from_units(fold_train, excluded_ids=excl)
                f_suf = _SuffixPriorTable.build(fold_train)
                fold_analyzers.append((f_inf, f_suf))
        else:
            fold_analyzers.append((full_inflector, full_suffix_priors))

        # Precompute per-sentence tokens, candidates, unary features, and gold indices
        prepared: list[
            tuple[
                list[_TokenInfo],
                list[list[MorphCandidate]],
                list[list[list[str]]],
                list[int],
            ]
        ] = []
        dummy_tagger = cls(
            inflector=full_inflector,
            suffix_priors=full_suffix_priors,
            weights={},
        )
        total_tokens = 0
        for u_idx, unit in enumerate(clean_units):
            if not unit.tokens:
                continue
            f_inf, f_suf = fold_analyzers[u_idx % effective_folds]
            words = [t.surface for t in unit.tokens]
            tokens = dummy_tagger._tokenize(words)
            cands = [
                cls._candidates_for_token(f_inf, f_suf, tok, idx)
                for idx, tok in enumerate(tokens)
            ]
            clauses, tok_to_clause = cls._build_clause_infos(tokens, cands)
            unary_feats: list[list[list[str]]] = []
            gold_path: list[int] = []
            n_tok = len(tokens)
            for i in range(n_tok):
                feats_i: list[list[str]] = []
                for c_idx, cand in enumerate(cands[i]):
                    uf = cls._extract_unary_features(
                        tokens, cands, clauses, tok_to_clause, i, c_idx
                    )
                    if i == 0:
                        uf.extend(cls._extract_bos_features(cand))
                    if i == n_tok - 1:
                        uf.extend(cls._extract_eos_features(cand))
                    feats_i.append(uf)
                unary_feats.append(feats_i)
                gold_path.append(
                    cls._best_gold_candidate_idx(
                        cands[i], unit.tokens[i].lemma, unit.tokens[i].morph
                    )
                )
            prepared.append((tokens, cands, unary_feats, gold_path))
            total_tokens += n_tok

        # Averaged Structured Perceptron training with lazy timestamp accumulation
        weights: dict[str, float] = {"prior_lp": 1.0}
        totals: dict[str, float] = defaultdict(float)
        timestamps: dict[str, int] = defaultdict(int)
        step = 0

        def _update(feat: str, delta: float) -> None:
            w = weights.get(feat, 0.0)
            totals[feat] += w * (step - timestamps[feat])
            weights[feat] = w + delta
            timestamps[feat] = step

        order = list(range(len(prepared)))
        for ep in range(epochs):
            rng = random.Random(seed + ep)
            rng.shuffle(order)
            for s_idx in order:
                step += 1
                tokens, cands, unary_feats, gold_path = prepared[s_idx]
                n_tok = len(tokens)

                # Fast Viterbi using cached unary features
                w_get = weights.get
                w_prior = w_get("prior_lp", 1.0)
                dp: list[list[float]] = []
                back: list[list[int]] = []

                u0 = [
                    w_prior * (cands[0][ci].log_prob * 0.5)
                    + sum(w_get(f, 0.0) for f in unary_feats[0][ci])
                    for ci in range(len(cands[0]))
                ]
                dp.append(u0)
                back.append([-1] * len(cands[0]))

                score_edge = cls._score_edge
                for i in range(1, n_tok):
                    prev_dp = dp[i - 1]
                    prev_cands = cands[i - 1]
                    prev_tok = tokens[i - 1]
                    p_norm = prev_tok.norm
                    p_bare = prev_tok.bare
                    cur_cands = cands[i]
                    cur_uf = unary_feats[i]
                    cur_dp: list[float] = []
                    cur_back: list[int] = []
                    for ci, cur_c in enumerate(cur_cands):
                        u_sc = w_prior * (cur_c.log_prob * 0.5) + sum(
                            w_get(f, 0.0) for f in cur_uf[ci]
                        )
                        best_sc = -1e30
                        best_p = 0
                        for pi, prev_c in enumerate(prev_cands):
                            sc = (
                                prev_dp[pi]
                                + score_edge(p_norm, p_bare, prev_c, cur_c, w_get)
                                + u_sc
                            )
                            if sc > best_sc:
                                best_sc = sc
                                best_p = pi
                        cur_dp.append(best_sc)
                        cur_back.append(best_p)
                    dp.append(cur_dp)
                    back.append(cur_back)

                # Backtrack predicted path
                last_dp = dp[-1]
                best_last = 0
                best_val = last_dp[0]
                for idx in range(1, len(last_dp)):
                    if last_dp[idx] > best_val:
                        best_val = last_dp[idx]
                        best_last = idx
                pred_path = [0] * n_tok
                cur = best_last
                for i in range(n_tok - 1, -1, -1):
                    pred_path[i] = cur
                    cur = back[i][cur]

                if pred_path == gold_path:
                    continue

                # Structured perceptron update on gold minus predicted
                for i in range(n_tok):
                    gi = gold_path[i]
                    pi = pred_path[i]
                    if gi != pi:
                        lp_diff = (cands[i][gi].log_prob - cands[i][pi].log_prob) * 0.5
                        if lp_diff != 0.0:
                            _update("prior_lp", lp_diff)
                        for f in unary_feats[i][gi]:
                            _update(f, 1.0)
                        for f in unary_feats[i][pi]:
                            _update(f, -1.0)
                    if i > 0 and (gi != pi or gold_path[i - 1] != pred_path[i - 1]):
                        ptok = tokens[i - 1]
                        for f in cls._extract_edge_features(
                            ptok, cands[i - 1][gold_path[i - 1]], cands[i][gi]
                        ):
                            _update(f, 1.0)
                        for f in cls._extract_edge_features(
                            ptok, cands[i - 1][pred_path[i - 1]], cands[i][pi]
                        ):
                            _update(f, -1.0)

        # Finalize averaged weights and prune tiny noise weights
        step = max(step, 1)
        avg_weights: dict[str, float] = {}
        for feat, w in weights.items():
            total = totals[feat] + w * (step - timestamps[feat])
            avg = total / step
            if feat == "prior_lp" or abs(avg) >= min_weight:
                avg_weights[feat] = round(avg, 4)

        return cls(
            inflector=full_inflector,
            suffix_priors=full_suffix_priors,
            weights=avg_weights,
            metadata={
                "schema_version": "1",
                "epochs": epochs,
                "jackknife_folds": effective_folds,
                "seed": seed,
                "min_weight": min_weight,
                "train_unit_count": len(clean_units),
                "train_token_count": total_tokens,
                "weight_count": len(avg_weights),
            },
        )

    @classmethod
    def train_from_morphgnt(
        cls,
        *,
        morphgnt_dir: Path,
        split_path: Path,
        exclude_synoptic_thomas: bool = False,
        blind_policy: BlindExclusionPolicy | None = None,
        epochs: int = 8,
        jackknife_folds: int = 5,
        seed: int = 42,
        min_weight: float = 0.01,
    ) -> KoineMorphTagger:
        """Train strictly on MorphGNT SBLGNT ``train`` split (zero dev/holdout)."""
        split = load_nt_split(split_path)
        train_ids = clean_nt_train_ids(
            split, exclude_synoptic_thomas=exclude_synoptic_thomas
        )
        excluded_ids = all_excluded_nt_ids(
            split,
            include_dev=True,
            exclude_synoptic_thomas=exclude_synoptic_thomas,
        )
        units = load_morphgnt_nt(morphgnt_dir)
        train_units: list[GreekUnit] = []
        for uid in sorted(train_ids):
            unit = units.get(uid)
            if unit is None:
                continue
            if blind_policy is not None and blind_policy.should_exclude_greek_text(
                unit.normalized_text, unit_id=uid
            ):
                continue
            train_units.append(unit)
        return cls.train(
            train_units,
            excluded_ids=excluded_ids,
            blind_policy=blind_policy,
            epochs=epochs,
            jackknife_folds=jackknife_folds,
            seed=seed,
            min_weight=min_weight,
        )

    def save_json(self, path: Path) -> Path:
        """Serialize tagger weights, suffix priors, and multi-parse analyzer to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "schema_version": "1",
            "metadata": dict(self.metadata),
            "weights": dict(sorted(self._weights.items())),
            "suffix_priors": self._suffix_priors.to_dict(),
            "analyzer": {
                "surface_analyses": {
                    surf: [[lem, sig, round(lp, 4)] for lem, sig, lp in entries]
                    for surf, entries in sorted(
                        self._inflector._surface_analyses.items()
                    )
                    if entries
                },
                "known_lemmas": {
                    bk: [lem, pos]
                    for bk, (lem, pos) in sorted(self._inflector._known_lemmas.items())
                },
                "genders": dict(sorted(self._inflector._genders.items())),
            },
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(
        cls,
        path: Path,
        *,
        inflector: GreekInflector | None = None,
    ) -> KoineMorphTagger:
        """Load a serialized ``KoineMorphTagger`` from JSON."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        weights = {str(k): float(v) for k, v in raw.get("weights", {}).items()}
        suffix_priors = _SuffixPriorTable.from_dict(raw.get("suffix_priors", {}))
        meta = raw.get("metadata", {})
        if inflector is None:
            an = raw.get("analyzer", {})
            surface_analyses: dict[str, list[tuple[str, str, float]]] = {
                str(surf): [(str(r[0]), str(r[1]), float(r[2])) for r in rows]
                for surf, rows in an.get("surface_analyses", {}).items()
            }
            known_lemmas: dict[str, tuple[str, str]] = {
                str(bk): (str(pair[0]), str(pair[1]))
                for bk, pair in an.get("known_lemmas", {}).items()
            }
            genders: dict[str, str] = {
                str(k): str(v) for k, v in an.get("genders", {}).items()
            }
            inflector = GreekInflector(
                paradigms={},
                coarse_paradigms={},
                lemma_genders=genders,
                surface_analyses=surface_analyses,
                known_lemmas=known_lemmas,
            )
        return cls(
            inflector=inflector,
            suffix_priors=suffix_priors,
            weights=weights,
            metadata=meta if isinstance(meta, dict) else {},
        )

    def save_shards(
        self,
        out_dir: Path,
        *,
        prefix: str = "morph-tagger",
        max_bytes: int = 600_000,
    ) -> list[Path]:
        """Serialize tagger losslessly into ``<max_bytes`` gzipped JSON shards."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob(f"{prefix}-*.json.gz"):
            old.unlink()
        data_files: list[Path] = []

        # Split perceptron weights deterministically so every gzipped shard < max_bytes
        sorted_weights = sorted(self._weights.items())
        n_total = len(sorted_weights)
        if n_total == 0:
            w_path = out_dir / f"{prefix}-w-0.json.gz"
            w_path.write_bytes(gzip.compress(b"{}", compresslevel=6, mtime=0))
            data_files.append(w_path)
        else:
            full_gz = gzip.compress(
                json.dumps(
                    dict(sorted_weights), ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8"),
                compresslevel=6,
                mtime=0,
            )
            n_shards = max(1, (len(full_gz) // max(max_bytes - 40_000, 100_000)) + 1)
            while True:
                chunk_sz = (n_total + n_shards - 1) // n_shards
                blobs: list[bytes] = []
                oversized = False
                for idx in range(n_shards):
                    part = dict(sorted_weights[idx * chunk_sz : (idx + 1) * chunk_sz])
                    if not part:
                        continue
                    gz_bytes = gzip.compress(
                        json.dumps(
                            part, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8"),
                        compresslevel=6,
                        mtime=0,
                    )
                    if len(gz_bytes) > max_bytes:
                        oversized = True
                        break
                    blobs.append(gz_bytes)
                if not oversized or n_shards >= n_total:
                    for idx, gz_bytes in enumerate(blobs):
                        w_path = out_dir / f"{prefix}-w-{idx}.json.gz"
                        w_path.write_bytes(gz_bytes)
                        data_files.append(w_path)
                    break
                n_shards += 1

        shard_manifest = [
            {
                "filename": p.name,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "size_bytes": p.stat().st_size,
            }
            for p in data_files
        ]
        meta_payload: dict[str, object] = {
            "schema_version": "1",
            "metadata": dict(self.metadata),
            "shard_files": shard_manifest,
            "suffix_priors": self._suffix_priors.to_dict(),
            "analyzer": {
                "surface_analyses": {
                    surf: [[lem, sig, round(lp, 4)] for lem, sig, lp in entries]
                    for surf, entries in sorted(
                        self._inflector._surface_analyses.items()
                    )
                    if entries
                },
                "known_lemmas": {
                    bk: [lem, pos]
                    for bk, (lem, pos) in sorted(self._inflector._known_lemmas.items())
                },
                "genders": dict(sorted(self._inflector._genders.items())),
            },
        }
        meta_path = out_dir / f"{prefix}-meta.json.gz"
        meta_path.write_bytes(
            gzip.compress(
                json.dumps(
                    meta_payload, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8"),
                compresslevel=6,
                mtime=0,
            )
        )
        return [meta_path, *data_files]

    @classmethod
    def load_shards(
        cls,
        model_dir: Path,
        *,
        prefix: str = "morph-tagger",
        inflector: GreekInflector | None = None,
        expected_shards: Mapping[str, str] | None = None,
        verify_hashes: bool = True,
    ) -> KoineMorphTagger:
        """Load a sharded ``KoineMorphTagger`` with completeness & hash checks."""
        meta_path = model_dir / f"{prefix}-meta.json.gz"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing morph tagger metadata shard: {meta_path}")
        meta_bytes = meta_path.read_bytes()
        if (
            verify_hashes
            and expected_shards is not None
            and meta_path.name in expected_shards
        ):
            got = hashlib.sha256(meta_bytes).hexdigest()
            exp = expected_shards[meta_path.name]
            if got != exp:
                raise ValueError(
                    f"SHA-256 mismatch for {meta_path}: expected {exp}, got {got}"
                )
        raw_meta = json.loads(gzip.decompress(meta_bytes).decode("utf-8"))

        required_weights: list[tuple[Path, str | None]] = []
        if expected_shards is not None:
            for fname, exp_sha in sorted(expected_shards.items()):
                if fname == meta_path.name:
                    continue
                if not fname.startswith(f"{prefix}-w-"):
                    continue
                required_weights.append((model_dir / fname, exp_sha))
            if not required_weights:
                raise ValueError(f"expected_shards for {prefix} lists no weight shards")
        elif isinstance(raw_meta.get("shard_files"), list) and raw_meta["shard_files"]:
            for entry in raw_meta["shard_files"]:
                fname = str(entry["filename"])
                exp_sha = str(entry.get("sha256", "")) or None
                required_weights.append((model_dir / fname, exp_sha))
        else:
            found = sorted(model_dir.glob(f"{prefix}-w-*.json.gz"))
            if not found:
                raise FileNotFoundError(
                    f"No morph tagger weight shards matching {prefix}-w-*.json.gz "
                    f"in {model_dir}"
                )
            required_weights = [(wp, None) for wp in found]

        weights: dict[str, float] = {}
        for wp, exp_sha in required_weights:
            if not wp.is_file():
                raise FileNotFoundError(f"Missing morph tagger shard: {wp}")
            raw_b = wp.read_bytes()
            if verify_hashes and exp_sha is not None:
                got = hashlib.sha256(raw_b).hexdigest()
                if got != exp_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {wp}: expected {exp_sha}, got {got}"
                    )
            chunk = json.loads(gzip.decompress(raw_b).decode("utf-8"))
            for k, v in chunk.items():
                weights[str(k)] = float(v)

        suffix_priors = _SuffixPriorTable.from_dict(raw_meta.get("suffix_priors", {}))
        meta = raw_meta.get("metadata", {})
        if inflector is None:
            an = raw_meta.get("analyzer", {})
            surface_analyses: dict[str, list[tuple[str, str, float]]] = {
                str(surf): [(str(r[0]), str(r[1]), float(r[2])) for r in rows]
                for surf, rows in an.get("surface_analyses", {}).items()
            }
            known_lemmas: dict[str, tuple[str, str]] = {
                str(bk): (str(pair[0]), str(pair[1]))
                for bk, pair in an.get("known_lemmas", {}).items()
            }
            genders: dict[str, str] = {
                str(k): str(v) for k, v in an.get("genders", {}).items()
            }
            inflector = GreekInflector(
                paradigms={},
                coarse_paradigms={},
                lemma_genders=genders,
                surface_analyses=surface_analyses,
                known_lemmas=known_lemmas,
            )
        return cls(
            inflector=inflector,
            suffix_priors=suffix_priors,
            weights=weights,
            metadata=meta if isinstance(meta, dict) else {},
        )
