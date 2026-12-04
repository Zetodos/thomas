# SPDX-License-Identifier: Apache-2.0
"""Empirical + rule-based Koine Greek analyzer, inflector, and sandhi realizer.

Trained on MorphGNT/SBLGNT (with optional ``exclude_unit_ids`` so NT holdout
verses never leak into paradigm selection) plus optional CCL/LXX vocabulary.
Falls back to pure-Python regular Koine nominal, adjectival, participial, and
verbal paradigms + MIT ``greek-accentuation`` accent/breathing placement.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from greek_accentuation import accentuation, characters, syllabify

from zetodos_thomas.ingest.holdouts import assert_clean_training_unit
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt
from zetodos_thomas.ingest.ot_swete import parse_swete_file
from zetodos_thomas.schemas.linguistic import GreekMorphFeatures

if TYPE_CHECKING:
    from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon

_SMOOTH_APOSTROPHE = "\u2019"
_PUNCT_CLOSE = {".", ",", ";", "·", ":", "!", "?", ";", ")", "]", "»"}
_PUNCT_OPEN = {"(", "[", "«"}

_PREVERBS: tuple[str, ...] = (
    "περι",
    "προσ",
    "ἀπο",
    "ἀνα",
    "δια",
    "εἰσ",
    "ἐπι",
    "κατα",
    "μετα",
    "παρα",
    "ὑπερ",
    "ὑπο",
    "συν",
    "ἐξ",
    "ἐκ",
    "ἐν",
    "προ",
)
# Elided preverb -> full vowel restoration if augmented
_TEMPORAL_AUGMENT: dict[str, str] = {
    "αι": "ῃ",
    "αυ": "ηυ",
    "ει": "ῃ",
    "ευ": "ηυ",
    "οι": "ῳ",
    "α": "η",
    "ε": "η",
    "ο": "ω",
    "ι": "ι",
    "υ": "υ",
}

_ELIDABLE_PARTICLES = {
    "δέ": "δ’",
    "ἀλλά": "ἀλλ’",
    "ἀπό": "ἀπ’",
    "διά": "δι’",
    "ἐπί": "ἐπ’",
    "κατά": "κατ’",
    "μετά": "μετ’",
    "παρά": "παρ’",
    "ὑπό": "ὑπ’",
}

_ENCLITIC_LOWER = frozenset(
    {
        "τε",
        "γε",
        "τοι",
        "περ",
        "πως",
        "που",
        "ποθέν",
        "ποτε",
        "τις",
        "τι",
        "τινος",
        "τινι",
        "τινα",
        "τινες",
        "τινων",
        "τισι",
        "τισιν",
        "τινας",
        "μου",
        "μοι",
        "με",
        "σου",
        "σοι",
        "σε",
        "εἰμι",
        "εἶ",
        "ἐστι",
        "ἐστιν",
        "ἐσμεν",
        "ἐστε",
        "εἰσι",
        "εἰσιν",
        "φημί",
        "φησί",
        "φησίν",
    }
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_diacritics_keep_base(word: str) -> str:
    return characters.strip_accents(characters.strip_breathing(word)).lower()


def _bare_greek_key(word: str) -> str:
    """Fold apostrophes, lowercase, and strip all combining diacritics + final sigma."""
    normalized = (
        word.replace("\u02bc", _SMOOTH_APOSTROPHE)
        .replace("\u02bd", _SMOOTH_APOSTROPHE)
        .replace("'", _SMOOTH_APOSTROPHE)
        .replace("\u1fbf", _SMOOTH_APOSTROPHE)
    )
    nfd = unicodedata.normalize("NFD", normalized)
    bare = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    if len(bare) > 1 and bare.endswith("σ"):
        bare = bare[:-1] + "ς"
    return bare


def _normalize_polytonic_for_match(word: str) -> str:
    """Normalize apostrophes, grave -> acute, and lowercase keeping final sigma."""
    normalized = (
        word.replace("\u02bc", _SMOOTH_APOSTROPHE)
        .replace("\u02bd", _SMOOTH_APOSTROPHE)
        .replace("'", _SMOOTH_APOSTROPHE)
        .replace("\u1fbf", _SMOOTH_APOSTROPHE)
    )
    nfd = unicodedata.normalize("NFD", normalized)
    replaced = nfd.replace("\u0300", "\u0301")  # VARIA -> OXIA
    low = unicodedata.normalize("NFC", replaced).lower()
    if len(low) > 1 and low.endswith("σ"):
        low = low[:-1] + "ς"
    return low


def _has_polytonic_marks(word: str) -> bool:
    """Return True if ``word`` carries any combining Greek diacritic."""
    return any(
        unicodedata.category(ch) == "Mn" for ch in unicodedata.normalize("NFD", word)
    )


def _ends_with_iota_sub(word: str, tail_chars: int = 1) -> bool:
    """Return True if the last ``tail_chars`` base letters carry iota subscript."""
    nfd = unicodedata.normalize("NFD", word)
    bases = 0
    for ch in reversed(nfd):
        if ch == "\u0345":
            return True
        if unicodedata.category(ch) != "Mn":
            bases += 1
            if bases >= tail_chars:
                break
    return False


def _starts_with_iota_sub(word: str) -> bool:
    """Return True if the first base letter carries iota subscript."""
    nfd = unicodedata.normalize("NFD", word)
    seen_base = False
    for ch in nfd:
        if unicodedata.category(ch) != "Mn":
            if seen_base:
                break
            seen_base = True
        elif ch == "\u0345" and seen_base:
            return True
    return False


def _slice_polytonic_after_bare_prefix(word: str, bare_prefix_len: int) -> str:
    """Return the polytonic tail of ``word`` after ``bare_prefix_len`` base letters."""
    nfd = unicodedata.normalize("NFD", word)
    seen = 0
    for idx, ch in enumerate(nfd):
        if unicodedata.category(ch) != "Mn":
            if seen == bare_prefix_len:
                return _nfc(nfd[idx:])
            seen += 1
    return ""


_ELIDED_SURFACE_PARSE: dict[str, tuple[str, str]] = {
    "δ’": ("δέ", "C-:--------"),
    "μηδ’": ("μηδέ", "C-:--------"),
    "οὐδ’": ("οὐδέ", "C-:--------"),
    "ἀλλ’": ("ἀλλά", "C-:--------"),
    "ἀπ’": ("ἀπό", "P-:--------"),
    "ἀφ’": ("ἀπό", "P-:--------"),
    "δι’": ("διά", "P-:--------"),
    "ἐπ’": ("ἐπί", "P-:--------"),
    "ἐφ’": ("ἐπί", "P-:--------"),
    "κατ’": ("κατά", "P-:--------"),
    "καθ’": ("κατά", "P-:--------"),
    "μετ’": ("μετά", "P-:--------"),
    "μεθ’": ("μετά", "P-:--------"),
    "παρ’": ("παρά", "P-:--------"),
    "ὑπ’": ("ὑπό", "P-:--------"),
    "ὑφ’": ("ὑπό", "P-:--------"),
}
_ELIDED_BARE_PARSE: dict[str, tuple[str, str]] = {
    **{_bare_greek_key(k): v for k, v in _ELIDED_SURFACE_PARSE.items()},
    "θειη": ("τίθημι", "V-:3AAO-S--"),
}

# (bare_prefix, canonical_preverb_with_breathing, may_carry_syllabic_augment)
_PREVERB_ANALYSIS_RULES: tuple[tuple[str, str, bool], ...] = tuple(
    sorted(
        (
            ("προσε", "προσ", True),
            ("περιε", "περι", True),
            ("υπερε", "ὑπερ", True),
            ("προσ", "προσ", False),
            ("περι", "περι", False),
            ("υπερ", "ὑπερ", False),
            ("συνε", "συν", True),
            ("εισε", "εἰσ", True),
            ("κατε", "κατα", True),
            ("παρε", "παρα", True),
            ("μετε", "μετα", True),
            ("επι", "ἐπι", False),
            ("επε", "ἐπι", True),
            ("απο", "ἀπο", False),
            ("απε", "ἀπο", True),
            ("ανα", "ἀνα", False),
            ("ανε", "ἀνα", True),
            ("κατα", "κατα", False),
            ("δια", "δια", False),
            ("διε", "δια", True),
            ("παρα", "παρα", False),
            ("μετα", "μετα", False),
            ("υπο", "ὑπο", False),
            ("υπε", "ὑπο", True),
            ("εξε", "ἐκ", True),
            ("προε", "προ", True),
            ("συν", "συν", False),
            ("συμ", "συν", False),
            ("συγ", "συν", False),
            ("συλ", "συν", False),
            ("εισ", "εἰσ", False),
            ("καθ", "κατα", True),
            ("μεθ", "μετα", True),
            ("κατ", "κατα", True),
            ("παρ", "παρα", True),
            ("μετ", "μετα", True),
            ("ενε", "ἐν", True),
            ("προ", "προ", False),
            ("εφ", "ἐπι", True),
            ("αφ", "ἀπο", True),
            ("υφ", "ὑπο", True),
            ("επ", "ἐπι", True),
            ("απ", "ἀπο", True),
            ("υπ", "ὑπο", True),
            ("αν", "ἀνα", True),
            ("δι", "δια", True),
            ("εξ", "ἐκ", True),
            ("εκ", "ἐκ", False),
            ("εν", "ἐν", False),
            ("εμ", "ἐν", False),
            ("εγ", "ἐν", False),
            ("ελ", "ἐν", False),
        ),
        key=lambda item: -len(item[0]),
    )
)

# Suffix stripping tables sorted longest-first within each group:
# (bare_suffix, candidate_nom_endings, morphgnt_sig, allow_oov_synthesis)
# MorphGNT 8-slot layout: [0]person [1]tense [2]voice [3]mood
#                         [4]case   [5]num   [6]gen   [7]degree
_VERB_SUFFIX_RULES: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    # Future passive (contract / -αίνω / regular)
    ("ανθησονται", ("αινω",), "V-:3FPI-P--", False),
    ("ανθησεται", ("αινω",), "V-:3FPI-S--", False),
    ("ηθησονται", ("εω", "αω"), "V-:3FPI-P--", False),
    ("ωθησονται", ("οω",), "V-:3FPI-P--", False),
    ("ηθησεσθε", ("εω", "αω"), "V-:2FPI-P--", False),
    ("ηθησομαι", ("εω", "αω"), "V-:1FPI-S--", False),
    ("ηθησεται", ("εω", "αω"), "V-:3FPI-S--", False),
    ("ωθησεται", ("οω",), "V-:3FPI-S--", False),
    ("θησομεθα", ("ω", "ζω", "θω"), "V-:1FPI-P--", False),
    ("θησονται", ("ω", "ζω", "θω"), "V-:3FPI-P--", False),
    ("θησεσθε", ("ω", "ζω", "θω"), "V-:2FPI-P--", False),
    ("θησομαι", ("ω", "ζω", "θω"), "V-:1FPI-S--", False),
    ("θησεται", ("ω", "ζω", "θω"), "V-:3FPI-S--", False),
    ("θηση", ("ω", "ζω", "θω"), "V-:2FPI-S--", False),
    # Aorist passive indicative, subjunctive, infinitive, and participles
    ("ανθησαν", ("αινω",), "V-:3API-P--", False),
    ("ανθηναι", ("αινω",), "V-:-APN----", False),
    ("ηθησαν", ("εω", "αω"), "V-:3API-P--", False),
    ("ωθησαν", ("οω",), "V-:3API-P--", False),
    ("ηθημεν", ("εω", "αω"), "V-:1API-P--", False),
    ("ηθηναι", ("εω", "αω"), "V-:-APN----", False),
    ("ωθηναι", ("οω",), "V-:-APN----", False),
    ("ηθωσιν", ("εω", "αω"), "V-:3APS-P--", False),
    ("ηθωμεν", ("εω", "αω"), "V-:1APS-P--", False),
    ("ηθεντες", ("εω", "αω"), "V-:-APPNPM-", False),
    ("ηθεντος", ("εω", "αω"), "V-:-APPGSM-", False),
    ("ηθεντων", ("εω", "αω"), "V-:-APPGPM-", False),
    ("ηθεντας", ("εω", "αω"), "V-:-APPAPM-", False),
    ("ηθεντα", ("εω", "αω"), "V-:-APPASM-", False),
    ("ηθεισα", ("εω", "αω"), "V-:-APPNSF-", False),
    ("ηθεισαι", ("εω", "αω"), "V-:-APPNPF-", False),
    ("ηθητε", ("εω", "αω"), "V-:2API-P--", False),
    ("ηθητε", ("εω", "αω"), "V-:2APS-P--", False),
    ("ηθωσι", ("εω", "αω"), "V-:3APS-P--", False),
    ("ηθεις", ("εω", "αω"), "V-:-APPNSM-", False),
    ("ηθην", ("εω", "αω"), "V-:1API-S--", False),
    ("ηθης", ("εω", "αω"), "V-:2API-S--", False),
    ("ηθης", ("εω", "αω"), "V-:2APS-S--", False),
    ("ηθη", ("εω", "αω"), "V-:3API-S--", False),
    ("ηθη", ("εω", "αω"), "V-:3APS-S--", False),
    ("ηθω", ("εω", "αω"), "V-:1APS-S--", False),
    ("ωθην", ("οω",), "V-:1API-S--", False),
    ("ωθης", ("οω",), "V-:2API-S--", False),
    ("ωθη", ("οω",), "V-:3API-S--", False),
    ("ωθη", ("οω",), "V-:3APS-S--", False),
    ("θησαν", ("ω", "ζω", "θω"), "V-:3API-P--", False),
    ("θημεν", ("ω", "ζω", "θω"), "V-:1API-P--", False),
    ("θηναι", ("ω", "ζω", "θω"), "V-:-APN----", False),
    ("θωσιν", ("ω", "ζω", "θω"), "V-:3APS-P--", False),
    ("θωμεν", ("ω", "ζω", "θω"), "V-:1APS-P--", False),
    ("θεντες", ("ω", "ζω", "θω"), "V-:-APPNPM-", False),
    ("θεντος", ("ω", "ζω", "θω"), "V-:-APPGSM-", False),
    ("θεντων", ("ω", "ζω", "θω"), "V-:-APPGPM-", False),
    ("θεντας", ("ω", "ζω", "θω"), "V-:-APPAPM-", False),
    ("θεντι", ("ω", "ζω", "θω"), "V-:-APPDSM-", False),
    ("θεντα", ("ω", "ζω", "θω"), "V-:-APPASM-", False),
    ("θεισης", ("ω", "ζω", "θω"), "V-:-APPGSF-", False),
    ("θεισαν", ("ω", "ζω", "θω"), "V-:-APPASF-", False),
    ("θεισαι", ("ω", "ζω", "θω"), "V-:-APPNPF-", False),
    ("θεισα", ("ω", "ζω", "θω"), "V-:-APPNSF-", False),
    ("θητε", ("ω", "ζω", "θω"), "V-:2API-P--", False),
    ("θητε", ("ω", "ζω", "θω"), "V-:2APS-P--", False),
    ("θητε", ("ω", "ζω", "θω"), "V-:2APD-P--", False),
    ("θωσι", ("ω", "ζω", "θω"), "V-:3APS-P--", False),
    ("θεις", ("ω", "ζω", "θω"), "V-:-APPNSM-", False),
    ("θεν", ("ω", "ζω", "θω"), "V-:-APPNSN-", False),
    ("θεν", ("ω", "ζω", "θω"), "V-:-APPASN-", False),
    ("θην", ("ω", "ζω", "θω"), "V-:1API-S--", False),
    ("θης", ("ω", "ζω", "θω"), "V-:2API-S--", False),
    ("θης", ("ω", "ζω", "θω"), "V-:2APS-S--", False),
    ("θη", ("ω", "ζω", "θω"), "V-:3API-S--", False),
    ("θη", ("ω", "ζω", "θω"), "V-:3APS-S--", False),
    ("θω", ("ω", "ζω", "θω"), "V-:1APS-S--", False),
    # Perfect active indicative, infinitive, and participles
    ("ηκασιν", ("εω", "αω"), "V-:3XAI-P--", False),
    ("ηκαμεν", ("εω", "αω"), "V-:1XAI-P--", False),
    ("ηκοτες", ("εω", "αω"), "V-:-XAPNPM-", False),
    ("ηκοτος", ("εω", "αω"), "V-:-XAPGSM-", False),
    ("ηκοτων", ("εω", "αω"), "V-:-XAPGPM-", False),
    ("ηκοτας", ("εω", "αω"), "V-:-XAPAPM-", False),
    ("ηκοτα", ("εω", "αω"), "V-:-XAPASM-", False),
    ("ηκεναι", ("εω", "αω"), "V-:-XAN----", False),
    ("ηκασι", ("εω", "αω"), "V-:3XAI-P--", False),
    ("ηκατε", ("εω", "αω"), "V-:2XAI-P--", False),
    ("ηκεν", ("εω", "αω"), "V-:3XAI-S--", False),
    ("ηκας", ("εω", "αω"), "V-:2XAI-S--", False),
    ("ηκως", ("εω", "αω"), "V-:-XAPNSM-", False),
    ("ηκα", ("εω", "αω"), "V-:1XAI-S--", False),
    ("ηκε", ("εω", "αω"), "V-:3XAI-S--", False),
    ("ωκασιν", ("οω",), "V-:3XAI-P--", False),
    ("ωκαμεν", ("οω",), "V-:1XAI-P--", False),
    ("ωκεν", ("οω",), "V-:3XAI-S--", False),
    ("ωκα", ("οω",), "V-:1XAI-S--", False),
    ("κασιν", ("ω", "ζω"), "V-:3XAI-P--", False),
    ("καμεν", ("ω", "ζω"), "V-:1XAI-P--", False),
    ("κεναι", ("ω", "ζω"), "V-:-XAN----", False),
    ("κοτες", ("ω", "ζω"), "V-:-XAPNPM-", False),
    ("κοτος", ("ω", "ζω"), "V-:-XAPGSM-", False),
    ("κοτων", ("ω", "ζω"), "V-:-XAPGPM-", False),
    ("κοτας", ("ω", "ζω"), "V-:-XAPAPM-", False),
    ("κοτι", ("ω", "ζω"), "V-:-XAPDSM-", False),
    ("κοτα", ("ω", "ζω"), "V-:-XAPASM-", False),
    ("κυια", ("ω", "ζω"), "V-:-XAPNSF-", False),
    ("κασι", ("ω", "ζω"), "V-:3XAI-P--", False),
    ("κατε", ("ω", "ζω"), "V-:2XAI-P--", False),
    ("κεν", ("ω", "ζω"), "V-:3XAI-S--", False),
    ("κας", ("ω", "ζω"), "V-:2XAI-S--", False),
    ("κως", ("ω", "ζω"), "V-:-XAPNSM-", False),
    ("κος", ("ω", "ζω"), "V-:-XAPNSN-", False),
    ("κα", ("ω", "ζω"), "V-:1XAI-S--", False),
    ("κε", ("ω", "ζω"), "V-:3XAI-S--", False),
    # Aorist active indicative/subjunctive/imperative/infinitive/participles
    ("ησαντες", ("εω", "αω"), "V-:-AAPNPM-", False),
    ("ησαντος", ("εω", "αω"), "V-:-AAPGSM-", False),
    ("ησαντων", ("εω", "αω"), "V-:-AAPGPM-", False),
    ("ησαντας", ("εω", "αω"), "V-:-AAPAPM-", False),
    ("ησαντα", ("εω", "αω"), "V-:-AAPASM-", False),
    ("ησασαν", ("εω", "αω"), "V-:-AAPASF-", False),
    ("ησασης", ("εω", "αω"), "V-:-AAPGSF-", False),
    ("ησασα", ("εω", "αω"), "V-:-AAPNSF-", False),
    ("ησασαι", ("εω", "αω"), "V-:-AAPNPF-", False),
    ("ησωσιν", ("εω", "αω"), "V-:3AAS-P--", False),
    ("ησωμεν", ("εω", "αω"), "V-:1AAS-P--", False),
    ("ησαμεν", ("εω", "αω"), "V-:1AAI-P--", False),
    ("ησουσιν", ("εω", "αω"), "V-:3FAI-P--", False),
    ("ησονται", ("εω", "αω", "ω"), "V-:3FMI-P--", False),
    ("ησεται", ("εω", "αω", "ω"), "V-:3FMI-S--", False),
    ("ησομεν", ("εω", "αω", "ω"), "V-:1FAI-P--", False),
    ("ησωσι", ("εω", "αω"), "V-:3AAS-P--", False),
    ("ησατε", ("εω", "αω"), "V-:2AAI-P--", False),
    ("ησατε", ("εω", "αω"), "V-:2AAD-P--", False),
    ("ησητε", ("εω", "αω"), "V-:2AAS-P--", False),
    ("ησουσι", ("εω", "αω"), "V-:3FAI-P--", False),
    ("ησετε", ("εω", "αω"), "V-:2FAI-P--", False),
    ("ησεις", ("εω", "αω"), "V-:2FAI-S--", False),
    ("ησεν", ("εω", "αω"), "V-:3AAI-S--", False),
    ("ησαν", ("εω", "αω"), "V-:3AAI-P--", False),
    ("ησας", ("εω", "αω"), "V-:2AAI-S--", False),
    ("ησας", ("εω", "αω"), "V-:-AAPNSM-", False),
    ("ησης", ("εω", "αω"), "V-:2AAS-S--", False),
    ("ησαι", ("εω", "αω"), "V-:-AAN----", False),
    ("ησει", ("εω", "αω"), "V-:3FAI-S--", False),
    ("ησον", ("εω", "αω"), "V-:2AAD-S--", False),
    ("ησω", ("εω", "αω"), "V-:1FAI-S--", False),
    ("ησω", ("εω", "αω"), "V-:1AAS-S--", False),
    ("ησα", ("εω", "αω"), "V-:1AAI-S--", False),
    ("ησε", ("εω", "αω"), "V-:3AAI-S--", False),
    ("ηση", ("εω", "αω"), "V-:3AAS-S--", False),
    ("ωσωσιν", ("οω",), "V-:3AAS-P--", False),
    ("ωσωμεν", ("οω",), "V-:1AAS-P--", False),
    ("ωσαμεν", ("οω",), "V-:1AAI-P--", False),
    ("ωσατε", ("οω",), "V-:2AAI-P--", False),
    ("ωσατε", ("οω",), "V-:2AAD-P--", False),
    ("ωσητε", ("οω",), "V-:2AAS-P--", False),
    ("ωσεν", ("οω",), "V-:3AAI-S--", False),
    ("ωσαν", ("οω",), "V-:3AAI-P--", False),
    ("ωσας", ("οω",), "V-:2AAI-S--", False),
    ("ωσας", ("οω",), "V-:-AAPNSM-", False),
    ("ωσαι", ("οω",), "V-:-AAN----", False),
    ("ωσει", ("οω",), "V-:3FAI-S--", False),
    ("ωσω", ("οω",), "V-:1FAI-S--", False),
    ("ωσω", ("οω",), "V-:1AAS-S--", False),
    ("ωσα", ("οω",), "V-:1AAI-S--", False),
    ("ωσε", ("οω",), "V-:3AAI-S--", False),
    ("ωση", ("οω",), "V-:3AAS-S--", False),
    # Aorist/future -αω verbs with alpha stem (γελάσετε, πεινάσετε, ...)
    ("ασετε", ("αω",), "V-:2FAI-P--", False),
    ("ασεις", ("αω",), "V-:2FAI-S--", False),
    ("ασει", ("αω",), "V-:3FAI-S--", False),
    ("ασουσιν", ("αω",), "V-:3FAI-P--", False),
    ("ασουσι", ("αω",), "V-:3FAI-P--", False),
    ("ασωσιν", ("αω",), "V-:3AAS-P--", False),
    ("ασωσι", ("αω",), "V-:3AAS-P--", False),
    ("ασητε", ("αω",), "V-:2AAS-P--", False),
    ("ασατε", ("αω",), "V-:2AAI-P--", False),
    ("ασατε", ("αω",), "V-:2AAD-P--", False),
    ("ασαν", ("αω",), "V-:3AAI-P--", False),
    ("ασεν", ("αω",), "V-:3AAI-S--", False),
    # Regular sigmatic aorist/future active & participles
    ("σαντες", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPNPM-", False),
    ("σαντος", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPGSM-", False),
    ("σαντων", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPGPM-", False),
    ("σαντας", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPAPM-", False),
    ("σαντι", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPDSM-", False),
    ("σαντα", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPASM-", False),
    ("σασιν", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPDPM-", False),
    ("σασαν", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPASF-", False),
    ("σασης", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPGSF-", False),
    ("σασαι", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPNPF-", False),
    ("σασα", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPNSF-", False),
    ("σωσιν", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAS-P--", False),
    ("σωμεν", ("ω", "ζω", "δω", "τω", "θω"), "V-:1AAS-P--", False),
    ("σαμεν", ("ω", "ζω", "δω", "τω", "θω"), "V-:1AAI-P--", False),
    ("σουσιν", ("ω", "ζω", "δω", "τω", "θω"), "V-:3FAI-P--", False),
    ("σονται", ("ω", "ζω", "δω", "τω", "θω"), "V-:3FMI-P--", False),
    ("σωσι", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAS-P--", False),
    ("σατε", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAI-P--", False),
    ("σατε", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAD-P--", False),
    ("σητε", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAS-P--", False),
    ("σουσι", ("ω", "ζω", "δω", "τω", "θω"), "V-:3FAI-P--", False),
    ("σεται", ("ω", "ζω", "δω", "τω", "θω"), "V-:3FMI-S--", False),
    ("σομεν", ("ω", "ζω", "δω", "τω", "θω"), "V-:1FAI-P--", False),
    ("σετε", ("ω", "ζω", "δω", "τω", "θω"), "V-:2FAI-P--", False),
    ("σεις", ("ω", "ζω", "δω", "τω", "θω"), "V-:2FAI-S--", False),
    ("σας", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAI-S--", False),
    ("σας", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAPNSM-", False),
    ("σαν", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAI-P--", False),
    ("σης", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAS-S--", False),
    ("σαι", ("ω", "ζω", "δω", "τω", "θω"), "V-:-AAN----", False),
    ("σει", ("ω", "ζω", "δω", "τω", "θω"), "V-:3FAI-S--", False),
    ("εσεν", ("εω",), "V-:3AAI-S--", False),
    ("σεν", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAI-S--", False),
    ("σον", ("ω", "ζω", "δω", "τω", "θω"), "V-:2AAD-S--", False),
    ("σω", ("ω", "ζω", "δω", "τω", "θω"), "V-:1FAI-S--", False),
    ("σω", ("ω", "ζω", "δω", "τω", "θω"), "V-:1AAS-S--", False),
    ("σα", ("ω", "ζω", "δω", "τω", "θω"), "V-:1AAI-S--", False),
    ("σε", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAI-S--", False),
    ("ση", ("ω", "ζω", "δω", "τω", "θω"), "V-:3AAS-S--", False),
    # Velar (-ξ-) and labial (-ψ-) sigmatic aorist/future
    ("ξαντες", ("γω", "κω", "χω", "σσω", "ζω"), "V-:-AAPNPM-", False),
    ("ξαντος", ("γω", "κω", "χω", "σσω", "ζω"), "V-:-AAPGSM-", False),
    ("ξαντα", ("γω", "κω", "χω", "σσω", "ζω"), "V-:-AAPASM-", False),
    ("ξωσιν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3AAS-P--", False),
    ("ξωμεν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:1AAS-P--", False),
    ("ξαμεν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:1AAI-P--", False),
    ("ξουσιν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3FAI-P--", False),
    ("ξατε", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2AAI-P--", False),
    ("ξατε", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2AAD-P--", False),
    ("ξητε", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2AAS-P--", False),
    ("ξεις", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2FAI-S--", False),
    ("ξεν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3AAI-S--", False),
    ("ξαν", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3AAI-P--", False),
    ("ξας", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2AAI-S--", False),
    ("ξας", ("γω", "κω", "χω", "σσω", "ζω"), "V-:-AAPNSM-", False),
    ("ξης", ("γω", "κω", "χω", "σσω", "ζω"), "V-:2AAS-S--", False),
    ("ξαι", ("γω", "κω", "χω", "σσω", "ζω"), "V-:-AAN----", False),
    ("ξει", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3FAI-S--", False),
    ("ξω", ("γω", "κω", "χω", "σσω", "ζω"), "V-:1FAI-S--", False),
    ("ξω", ("γω", "κω", "χω", "σσω", "ζω"), "V-:1AAS-S--", False),
    ("ξα", ("γω", "κω", "χω", "σσω", "ζω"), "V-:1AAI-S--", False),
    ("ξε", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3AAI-S--", False),
    ("ξη", ("γω", "κω", "χω", "σσω", "ζω"), "V-:3AAS-S--", False),
    ("ψαντες", ("πω", "βω", "φω", "πτω"), "V-:-AAPNPM-", False),
    ("ψαντος", ("πω", "βω", "φω", "πτω"), "V-:-AAPGSM-", False),
    ("ψαντα", ("πω", "βω", "φω", "πτω"), "V-:-AAPASM-", False),
    ("ψωσιν", ("πω", "βω", "φω", "πτω"), "V-:3AAS-P--", False),
    ("ψωμεν", ("πω", "βω", "φω", "πτω"), "V-:1AAS-P--", False),
    ("ψαμεν", ("πω", "βω", "φω", "πτω"), "V-:1AAI-P--", False),
    ("ψουσιν", ("πω", "βω", "φω", "πτω"), "V-:3FAI-P--", False),
    ("ψατε", ("πω", "βω", "φω", "πτω"), "V-:2AAI-P--", False),
    ("ψατε", ("πω", "βω", "φω", "πτω"), "V-:2AAD-P--", False),
    ("ψητε", ("πω", "βω", "φω", "πτω"), "V-:2AAS-P--", False),
    ("ψεις", ("πω", "βω", "φω", "πτω"), "V-:2FAI-S--", False),
    ("ψεν", ("πω", "βω", "φω", "πτω"), "V-:3AAI-S--", False),
    ("ψαν", ("πω", "βω", "φω", "πτω"), "V-:3AAI-P--", False),
    ("ψας", ("πω", "βω", "φω", "πτω"), "V-:2AAI-S--", False),
    ("ψας", ("πω", "βω", "φω", "πτω"), "V-:-AAPNSM-", False),
    ("ψης", ("πω", "βω", "φω", "πτω"), "V-:2AAS-S--", False),
    ("ψαι", ("πω", "βω", "φω", "πτω"), "V-:-AAN----", False),
    ("ψει", ("πω", "βω", "φω", "πτω"), "V-:3FAI-S--", False),
    ("ψω", ("πω", "βω", "φω", "πτω"), "V-:1FAI-S--", False),
    ("ψω", ("πω", "βω", "φω", "πτω"), "V-:1AAS-S--", False),
    ("ψα", ("πω", "βω", "φω", "πτω"), "V-:1AAI-S--", False),
    ("ψε", ("πω", "βω", "φω", "πτω"), "V-:3AAI-S--", False),
    ("ψη", ("πω", "βω", "φω", "πτω"), "V-:3AAS-S--", False),
    # Middle/passive participles (contract / perfect / aorist / present)
    ("ωμενους", ("αομαι", "αω", "οω"), "V-:-PMPAPM-", False),
    ("ωμενος", ("αομαι", "αω", "οω"), "V-:-PMPNSM-", False),
    ("ωμενον", ("αομαι", "αω", "οω"), "V-:-PMPASM-", False),
    ("ωμενοι", ("αομαι", "αω", "οω"), "V-:-PMPNPM-", False),
    ("ωμενη", ("αομαι", "αω", "οω"), "V-:-PMPNSF-", False),
    ("ημενους", ("εω", "αω"), "V-:-XPPAPM-", False),
    ("ημενος", ("εω", "αω"), "V-:-XPPNSM-", False),
    ("ημενον", ("εω", "αω"), "V-:-XPPNSN-", False),
    ("ημενον", ("εω", "αω"), "V-:-XPPASN-", False),
    ("ημενον", ("εω", "αω"), "V-:-XPPASM-", False),
    ("ημενοι", ("εω", "αω"), "V-:-XPPNPM-", False),
    ("ημενην", ("εω", "αω"), "V-:-XPPASF-", False),
    ("ημενης", ("εω", "αω"), "V-:-XPPGSF-", False),
    ("ημενη", ("εω", "αω"), "V-:-XPPNSF-", False),
    ("ημενα", ("εω", "αω"), "V-:-XPPNPN-", False),
    ("ημενα", ("εω", "αω"), "V-:-XPPAPN-", False),
    ("σαμενος", ("ομαι", "ω", "ζομαι", "ζω"), "V-:-AMPNSM-", False),
    ("σαμενον", ("ομαι", "ω", "ζομαι", "ζω"), "V-:-AMPASM-", False),
    ("σαμενοι", ("ομαι", "ω", "ζομαι", "ζω"), "V-:-AMPNPM-", False),
    ("σαμενους", ("ομαι", "ω", "ζομαι", "ζω"), "V-:-AMPAPM-", False),
    ("σαμενη", ("ομαι", "ω", "ζομαι", "ζω"), "V-:-AMPNSF-", False),
    ("ομενος", ("ομαι", "ω"), "V-:-PMPNSM-", False),
    ("ομενον", ("ομαι", "ω"), "V-:-PMPASM-", False),
    ("ομενον", ("ομαι", "ω"), "V-:-PMPNSN-", False),
    ("ομενον", ("ομαι", "ω"), "V-:-PMPASN-", False),
    ("ομενοι", ("ομαι", "ω"), "V-:-PMPNPM-", False),
    ("ομενων", ("ομαι", "ω"), "V-:-PMPGPM-", False),
    ("ομενους", ("ομαι", "ω"), "V-:-PMPAPM-", False),
    ("ομενη", ("ομαι", "ω"), "V-:-PMPNSF-", False),
    ("ομεναι", ("ομαι", "ω"), "V-:-PMPNPF-", False),
    ("ομενα", ("ομαι", "ω"), "V-:-PMPNPN-", False),
    ("ουμενους", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPAPM-", False),
    ("ουμενοις", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPDPM-", False),
    ("ουμενος", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNSM-", False),
    ("ουμενον", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPASM-", False),
    ("ουμενον", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNSN-", False),
    ("ουμενον", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPASN-", False),
    ("ουμενοι", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNPM-", False),
    ("ουμενων", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPGPM-", False),
    ("ουμενην", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPASF-", False),
    ("ουμενης", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPGSF-", False),
    ("ουμεναι", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNPF-", False),
    ("ουμενη", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNSF-", False),
    ("ουμενα", ("εομαι", "εω", "οομαι", "οω"), "V-:-PMPNPN-", False),
    ("μενοις", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPDPM-", False),
    ("μενους", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPAPM-", False),
    ("μενος", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSM-", False),
    ("μενον", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSN-", False),
    ("μενον", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPASN-", False),
    ("μενον", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPASM-", False),
    ("μενοι", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNPM-", False),
    ("μεναι", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNPF-", False),
    ("μενων", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGPM-", False),
    ("μενου", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGSM-", False),
    ("μενην", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPASF-", False),
    ("μενης", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGSF-", False),
    ("μενω", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPDSM-", False),
    ("μενη", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSF-", False),
    ("μενα", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNPN-", False),
    ("μενα", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPAPN-", False),
    # Infinitives & finite middle/passive + imperatives
    ("ετωσαν", ("ω",), "V-:3PAD-P--", False),
    ("ειτωσαν", ("εω",), "V-:3PAD-P--", False),
    ("ατωσαν", ("αω",), "V-:3PAD-P--", False),
    ("εσθωσαν", ("ομαι", "ω"), "V-:3PMD-P--", False),
    ("εισθω", ("εω", "εομαι"), "V-:3PPD-S--", False),
    ("εισθω", ("εω", "εομαι"), "V-:3PMD-S--", False),
    ("εσθω", ("ομαι", "ω"), "V-:3PMD-S--", False),
    ("εσθω", ("ομαι", "ω"), "V-:3PPD-S--", False),
    ("ειτω", ("εω",), "V-:3PAD-S--", False),
    ("ετω", ("ω",), "V-:3PAD-S--", False),
    ("ατω", ("αω",), "V-:3PAD-S--", False),
    ("εσθαι", ("ομαι", "ω"), "V-:-PMN----", False),
    ("εσθαι", ("ω",), "V-:-PPN----", False),
    ("εισθαι", ("εομαι", "εω"), "V-:-PMN----", False),
    ("εισθαι", ("εω",), "V-:-PPN----", False),
    ("ασθαι", ("ω", "ομαι"), "V-:-AMN----", False),
    ("σασθω", ("ω", "ομαι"), "V-:3AMD-S--", False),
    ("ασθω", ("ω", "ομαι"), "V-:3AMD-S--", False),
    ("εισθε", ("εω", "εομαι"), "V-:2PMI-P--", False),
    ("εισθε", ("εω",), "V-:2PPI-P--", False),
    ("ουσθε", ("οω", "οομαι"), "V-:2PPI-P--", False),
    ("εσθε", ("ομαι", "ω"), "V-:2PMI-P--", False),
    ("εσθε", ("ω",), "V-:2PPI-P--", False),
    ("εσθε", ("ομαι", "ω"), "V-:2PMD-P--", False),
    ("ομεθα", ("ομαι", "ω"), "V-:1PMI-P--", False),
    ("ωμαι", ("ομαι", "ω"), "V-:1PMS-S--", False),
    ("ονται", ("ομαι", "ω"), "V-:3PMI-P--", False),
    ("ονται", ("ω",), "V-:3PPI-P--", False),
    ("ουνται", ("εομαι", "εω", "οομαι", "οω"), "V-:3PMI-P--", False),
    ("ουνται", ("εω", "οω"), "V-:3PPI-P--", False),
    ("οντο", ("ομαι", "ω"), "V-:3IMI-P--", False),
    ("ειται", ("εω", "εομαι", "ω"), "V-:3PMI-S--", False),
    ("ειται", ("εω",), "V-:3PPI-S--", False),
    ("εται", ("ομαι", "ω"), "V-:3PMI-S--", False),
    ("εται", ("ω",), "V-:3PPI-S--", False),
    ("ετο", ("ω", "ομαι"), "V-:3IMI-S--", False),
    # Present active & contract present participles & finite forms
    ("ουντες", ("εω", "οω"), "V-:-PAPNPM-", False),
    ("ουντας", ("εω", "οω"), "V-:-PAPAPM-", False),
    ("ουντος", ("εω", "οω"), "V-:-PAPGSM-", False),
    ("ουντων", ("εω", "οω"), "V-:-PAPGPM-", False),
    ("ουντι", ("εω", "οω"), "V-:-PAPDSM-", False),
    ("ουντα", ("εω", "οω"), "V-:-PAPASM-", False),
    ("ωντες", ("αω",), "V-:-PAPNPM-", False),
    ("ωντας", ("αω",), "V-:-PAPAPM-", False),
    ("ωντος", ("αω",), "V-:-PAPGSM-", False),
    ("ωντων", ("αω",), "V-:-PAPGPM-", False),
    ("ωντα", ("αω",), "V-:-PAPASM-", False),
    ("οντας", ("ω",), "V-:-PAPAPM-", False),
    ("οντες", ("ω",), "V-:-PAPNPM-", False),
    ("οντος", ("ω",), "V-:-PAPGSM-", False),
    ("οντων", ("ω",), "V-:-PAPGPM-", False),
    ("οντι", ("ω",), "V-:-PAPDSM-", False),
    ("οντα", ("ω",), "V-:-PAPASM-", False),
    ("ουσης", ("ω", "εω"), "V-:-PAPGSF-", False),
    ("ουσαν", ("ω", "εω"), "V-:-PAPASF-", False),
    ("ουσαι", ("ω", "εω"), "V-:-PAPNPF-", False),
    ("ουση", ("ω", "εω"), "V-:-PAPDSF-", False),
    ("ουσα", ("ω", "εω"), "V-:-PAPNSF-", False),
    ("ουν", ("εω", "οω"), "V-:-PAPNSN-", False),
    ("ουν", ("εω", "οω"), "V-:-PAPASN-", False),
    # Present active finite & subjunctive
    ("ωσιν", ("αω",), "V-:3PAI-P--", False),
    ("ωσιν", ("εω", "οω", "ω"), "V-:3PAS-P--", False),
    ("ωσι", ("αω",), "V-:3PAI-P--", False),
    ("ωσι", ("εω", "οω", "ω"), "V-:3PAS-P--", False),
    ("ουσιν", ("ω", "εω"), "V-:3PAI-P--", False),
    ("ουσι", ("ω", "εω"), "V-:3PAI-P--", False),
    ("ουμεν", ("εω", "ω"), "V-:1PAI-P--", False),
    ("ωμεν", ("ω", "εω", "αω", "οω"), "V-:1PAS-P--", False),
    ("ομεν", ("ω",), "V-:1PAI-P--", False),
    ("ητε", ("ω", "εω", "αω"), "V-:2PAS-P--", False),
    ("ετε", ("ω",), "V-:2PAI-P--", False),
    ("ετε", ("ω",), "V-:2PAD-P--", False),
    ("ειτε", ("εω",), "V-:2PAI-P--", False),
    ("ειτε", ("εω",), "V-:2PAD-P--", False),
    ("εις", ("ω", "εω"), "V-:2PAI-S--", False),
    ("ειν", ("ω", "εω"), "V-:-PAN----", False),
    ("ευων", ("ευω",), "V-:-PAPNSM-", True),
    ("αζων", ("αζω",), "V-:-PAPNSM-", True),
    ("ων", ("ω", "εω", "αω", "οω"), "V-:-PAPNSM-", False),
    ("ον", ("ω",), "V-:1IAI-S--", False),
    ("ον", ("ω",), "V-:3IAI-P--", False),
    ("ον", ("ω",), "V-:-PAPNSN-", False),
    ("ον", ("ω",), "V-:-PAPASN-", False),
    ("ει", ("εω", "ω"), "V-:3PAI-S--", False),
    ("ει", ("εω",), "V-:2PAD-S--", False),
    ("ε", ("ω",), "V-:2PAD-S--", False),
    ("ε", ("ω",), "V-:3IAI-S--", False),
    ("ης", ("ω", "εω"), "V-:2PAS-S--", False),
    ("η", ("ω", "εω"), "V-:3PAS-S--", False),
    ("ω", ("ω", "εω", "αω", "οω"), "V-:1PAI-S--", False),
    ("ω", ("ω", "εω", "αω", "οω"), "V-:1PAS-S--", False),
)

# Pre-v5 suffix table. Legacy tracks (model-v1 through model-v4) keep this
# analyzer behavior. Weight files do not freeze inference; the engine does.
_VERB_SUFFIX_RULES_LEGACY: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    ("θησονται", ("ω",), "V-:3PFI-P-", True),
    ("ησονται", ("ω",), "V-:3PFI-M-", True),
    ("θησεται", ("ω",), "V-:3SFI-P-", True),
    ("ησεται", ("ω",), "V-:3SFI-M-", True),
    ("σουσιν", ("ω",), "V-:3PFI-A-", False),
    ("εσθαι", ("ομαι", "ω"), "V-:--PMN--", True),
    ("ασθαι", ("ω", "ομαι"), "V-:--AMN--", True),
    ("ουσιν", ("ω",), "V-:3PPI-A-", True),
    ("ονται", ("ομαι", "ω"), "V-:3PPI-M-", True),
    ("ησομεν", ("εω", "αω", "ω"), "V-:1FAI-P--", False),
    ("ημενος", ("εω", "αω"), "V-:-XPPNSM-", False),
    ("ημενον", ("εω", "αω"), "V-:-XPPNSN-", False),
    ("σουσι", ("ω",), "V-:3PFI-A-", False),
    ("θησαν", ("ω",), "V-:3PAI-P-", True),
    ("ουμεν", ("εω", "ω"), "V-:1PPI-A-", True),
    ("ουσι", ("ω",), "V-:3PPI-A-", True),
    ("οντο", ("ομαι", "ω"), "V-:3PII-M-", True),
    ("ειται", ("εω", "ω"), "V-:3SPI-M-", False),
    ("σομεν", ("ω",), "V-:1FAI-P--", False),
    ("οντας", ("ω",), "V-:-PAPAPM-", False),
    ("οντες", ("ω",), "V-:-PAPNPM-", False),
    ("οντος", ("ω",), "V-:-PAPGSM-", False),
    ("ουσης", ("ω",), "V-:-PAPGSF-", False),
    ("ουσαν", ("ω",), "V-:-PAPASF-", False),
    ("ουση", ("ω",), "V-:-PAPDSF-", False),
    ("ημενη", ("εω", "αω"), "V-:-XPPNSF-", False),
    ("μενος", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSM-", False),
    ("μενον", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSN-", False),
    ("μενοι", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNPM-", False),
    ("μενοις", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPDPM-", False),
    ("μενους", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPAPM-", False),
    ("μενων", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGPM-", False),
    ("μενου", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGSM-", False),
    ("μενην", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPASF-", False),
    ("μενης", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPGSF-", False),
    ("μενω", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPDSM-", False),
    ("σασθω", ("ω", "ομαι"), "V-:3AMD-S--", False),
    ("εται", ("ομαι", "ω"), "V-:3SPI-M-", True),
    ("οντα", ("ω",), "V-:-PAPASM-", False),
    ("ουσα", ("ω",), "V-:-PAPNSF-", False),
    ("σητε", ("ω",), "V-:2AAS-P--", False),
    ("ασθω", ("ω", "ομαι"), "V-:3AMD-S--", False),
    ("μενη", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNSF-", False),
    ("μενα", ("ω", "ομαι", "νυμι", "ννυμι"), "V-:-PPPNPN-", False),
    ("ετο", ("ω", "ομαι"), "V-:3SII-M-", True),
    ("ετε", ("ω",), "V-:2PPI-A-", False),
    ("ειν", ("ω",), "V-:--PAN--", False),
    ("σον", ("ω", "ζω", "δω", "τω"), "V-:2AAD-S--", False),
    ("σω", ("ω", "ζω", "δω", "τω"), "V-:1FAI-S--", False),
    ("ευων", ("ευω",), "V-:-PAPNSM-", True),
    ("αζων", ("αζω",), "V-:-PAPNSM-", True),
    ("ων", ("ω",), "V-:-PAPNSM-", False),
    ("ον", ("ω",), "V-:2PAD-S--", False),
    ("ει", ("εω",), "V-:3PAI-S--", False),
)

_NOUN_SUFFIX_RULES_LEGACY: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    ("ματων", ("μα",), "N-:----GPN-", True),
    ("ματος", ("μα",), "N-:----GSN-", True),
    ("μασιν", ("μα",), "N-:----DPN-", True),
    ("ματι", ("μα",), "N-:----DSN-", True),
    ("ματα", ("μα",), "N-:----APN-", True),
    ("μασι", ("μα",), "N-:----DPN-", True),
    ("σεως", ("σις",), "N-:----GSF-", True),
    ("σεων", ("σις",), "N-:----GPF-", True),
    ("σεις", ("σις",), "N-:----APF-", True),
    ("σεσι", ("σις",), "N-:----DPF-", True),
    ("ψεως", ("ψις",), "N-:----GSF-", False),
    ("ξεως", ("ξις",), "N-:----GSF-", False),
    ("σει", ("σις",), "N-:----DSF-", False),
    ("ους", ("ος",), "N-:----APM-", True),
    ("ευς", ("ευς",), "N-:----NSM-", False),
    ("ενι", ("ην",), "N-:----DSM-", False),
    ("ενος", ("ην",), "N-:----GSM-", False),
    ("ατι", ("αρ",), "N-:----DSN-", False),
    ("οις", ("ος", "ον"), "N-:----DPM-", True),
    ("αις", ("α", "η", "ης"), "N-:----DPF-", True),
    ("ων", ("ος", "η", "α", "ον"), "N-:----GPM-", True),
    ("ας", ("α", "η"), "N-:----APF-", False),
    ("ης", ("η",), "N-:----GSF-", False),
    ("ην", ("η",), "N-:----ASF-", False),
    ("ος", ("ος",), "N-:----NSM-", False),
    ("ου", ("ος", "ον"), "N-:----GSM-", False),
    ("ον", ("ος", "ον"), "N-:----ASM-", False),
    ("οι", ("ος",), "N-:----NPM-", False),
    ("αι", ("α", "η"), "N-:----NPF-", False),
    ("ω", ("ος", "ον"), "N-:----DSM-", False),
)

_NOUN_SUFFIX_RULES: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    # Neuter -μα / -ματος 3rd declension
    ("ματων", ("μα",), "N-:----GPN-", True),
    ("ματος", ("μα",), "N-:----GSN-", True),
    ("μασιν", ("μα",), "N-:----DPN-", True),
    ("ματι", ("μα",), "N-:----DSN-", True),
    ("ματα", ("μα",), "N-:----APN-", True),
    ("ματα", ("μα",), "N-:----NPN-", False),
    ("μασι", ("μα",), "N-:----DPN-", True),
    # 3rd-declension -σις/-ις/-εύς/-ής/-ύς/-ος(neut)
    ("σεως", ("σις",), "N-:----GSF-", True),
    ("σεων", ("σις",), "N-:----GPF-", True),
    ("σεις", ("σις",), "N-:----APF-", True),
    ("σεις", ("σις",), "N-:----NPF-", False),
    ("σεσιν", ("σις",), "N-:----DPF-", False),
    ("σεσι", ("σις",), "N-:----DPF-", True),
    ("ψεως", ("ψις",), "N-:----GSF-", False),
    ("ξεως", ("ξις",), "N-:----GSF-", False),
    ("σει", ("σις",), "N-:----DSF-", False),
    ("εως", ("ις", "ευς", "υς"), "N-:----GSF-", False),
    ("εων", ("ις", "ευς", "υς"), "N-:----GPF-", False),
    ("εις", ("ις", "ευς", "ης", "υς"), "N-:----NPM-", False),
    ("εις", ("ις", "ευς", "ης", "υς"), "N-:----APM-", False),
    ("εις", ("ις", "ης", "υς"), "N-:----NPF-", False),
    ("εις", ("ις", "ης", "υς"), "N-:----APF-", False),
    ("εσιν", ("ις", "ευς", "ης", "ος"), "N-:----DPM-", False),
    ("εσι", ("ις", "ευς", "ης", "ος"), "N-:----DPM-", False),
    ("ους", ("ος",), "N-:----APM-", True),
    ("ους", ("ος",), "N-:----GSN-", False),
    ("ευς", ("ευς",), "N-:----NSM-", False),
    ("ενι", ("ην",), "N-:----DSM-", False),
    ("ενος", ("ην",), "N-:----GSM-", False),
    ("ατι", ("αρ", "α", "ας"), "N-:----DSN-", False),
    ("ατος", ("αρ", "α", "ας"), "N-:----GSN-", False),
    # 1st/2nd-declension plurals & singulars (nouns + adjectives)
    ("οις", ("ος", "ον"), "N-:----DPM-", True),
    ("αις", ("α", "η", "ης", "ος"), "N-:----DPF-", True),
    ("σιν", ("", "ς", "ν", "ρ", "ις", "ης"), "N-:----DPM-", False),
    ("σι", ("", "ς", "ν", "ρ", "ις", "ης"), "N-:----DPM-", False),
    ("ξιν", ("ξ",), "N-:----DPM-", False),
    ("ξι", ("ξ",), "N-:----DPM-", False),
    ("ψιν", ("ψ",), "N-:----DPM-", False),
    ("ψι", ("ψ",), "N-:----DPM-", False),
    ("ων", ("ος", "η", "α", "ον", "ης", "ας", "ις"), "N-:----GPM-", True),
    ("ας", ("α", "η", "ος"), "N-:----GSF-", False),
    ("ας", ("α", "η", "ος"), "N-:----APF-", False),
    ("ας", ("ης", "ας"), "N-:----APM-", False),
    ("ης", ("η", "α", "ος"), "N-:----GSF-", False),
    ("ην", ("η", "ος", "ης"), "N-:----ASF-", False),
    ("αν", ("α", "ος", "ας"), "N-:----ASF-", False),
    ("ιν", ("ις",), "N-:----ASF-", False),
    ("ος", ("ος",), "N-:----NSM-", False),
    ("ου", ("ος", "ον", "ης", "ας"), "N-:----GSM-", False),
    ("ον", ("ος",), "N-:----ASM-", False),
    ("ον", ("ον", "ος"), "N-:----NSN-", False),
    ("ον", ("ον", "ος"), "N-:----ASN-", False),
    ("οι", ("ος",), "N-:----NPM-", False),
    ("αι", ("α", "η", "ος", "ης"), "N-:----NPF-", False),
    ("ει", ("ις", "ευς", "ης", "ος"), "N-:----DSF-", False),
    ("ες", ("", "ς", "ης", "ων", "ην", "ηρ", "ωρ"), "N-:----NPM-", False),
    ("ω", ("ος", "ον"), "N-:----DSM-", False),
    # Feminine dative singular (-ᾳ/-ῃ, gated by iota subscript when polytonic)
    ("α", ("α", "ος"), "N-:----DSF-", False),
    ("η", ("η", "α", "ος"), "N-:----DSF-", False),
    # Feminine nominative (-α/-η), 3rd-decl -ής acc (-η), & neuter plural (-α)
    ("α", ("α", "ος"), "N-:----NSF-", False),
    ("η", ("η", "ος"), "N-:----NSF-", False),
    ("η", ("ης",), "N-:----ASM-", False),
    ("η", ("ης",), "N-:----ASF-", False),
    ("η", ("ος",), "N-:----NPN-", False),
    ("η", ("ος",), "N-:----APN-", False),
    ("α", ("ον", "ος"), "N-:----NPN-", False),
    ("α", ("ον", "ος"), "N-:----APN-", False),
    # 3rd-declension singular oblique (-ος Gen, -ι Dat, -α Acc)
    ("ος", ("", "ς", "ων", "ην", "ηρ", "ωρ", "ις", "υς"), "N-:----GSM-", False),
    ("ι", ("", "ς", "ων", "ην", "ηρ", "ωρ", "ις", "υς"), "N-:----DSM-", False),
    ("α", ("", "ς", "ων", "ην", "ηρ", "ωρ", "ις", "υς"), "N-:----ASM-", False),
)


def _strip_initial_breathing(word: str) -> str:
    """Remove smooth/rough breathing from leading vowel/diphthong, keeping accents."""
    if not word:
        return word
    head_len = min(len(word), 2)
    head_nfd = unicodedata.normalize("NFD", word[:head_len])
    cleaned = "".join(ch for ch in head_nfd if ch not in {"\u0313", "\u0314"})
    return _nfc(cleaned + word[head_len:])


def _compose_preverb_lemma(canon_prev: str, simplex_lemma: str) -> str:
    """Join a Koine preverb (e.g. ``ἐπι``) onto ``simplex_lemma`` cleanly."""
    if not simplex_lemma:
        return simplex_lemma
    bare_prev = _bare_greek_key(canon_prev).replace("ς", "σ")
    simplex_nfd = unicodedata.normalize("NFD", _nfc(simplex_lemma))
    first_alpha = ""
    for ch in simplex_nfd[:3]:
        if ch.isalpha():
            first_alpha = ch.lower()
            break
    starts_vowel = first_alpha in {"α", "ε", "η", "ι", "ο", "υ", "ω"}
    has_rough = syllabify.debreath(simplex_lemma).startswith("h")
    prev_out = bare_prev
    if starts_vowel:
        if prev_out == "εκ":
            prev_out = "εξ"
        elif prev_out not in {"περι", "προ", "προσ", "εισ", "συν", "εν", "υπερ"} and (
            prev_out.endswith(("α", "ε", "ι", "ο"))
        ):
            prev_out = prev_out[:-1]
            if has_rough and prev_out.endswith(("π", "τ", "κ")):
                asp = {"π": "φ", "τ": "θ", "κ": "χ"}
                prev_out = prev_out[:-1] + asp[prev_out[-1]]
    elif prev_out in {"συν", "εν"}:
        if first_alpha in {"π", "β", "φ", "ψ", "μ"}:
            prev_out = prev_out[:-1] + "μ"
        elif first_alpha in {"κ", "γ", "χ", "ξ"}:
            prev_out = prev_out[:-1] + "γ"
        elif first_alpha == "λ":
            prev_out = prev_out[:-1] + "λ"
    body = _strip_initial_breathing(simplex_lemma)
    return _preserve_initial_breathing(prev_out + body, canon_prev)


def _apply_recessive_with_breathing(bare: str, orig_lemma: str) -> str:
    """Apply recessive accent while preserving initial vowel/diphthong breathing."""
    cleaned = characters.strip_accents(characters.strip_breathing(bare))
    try:
        accented = accentuation.recessive(cleaned)
    except Exception:
        return _nfc(cleaned)
    if not accented:
        return accented
    return _preserve_initial_breathing(accented, orig_lemma)


def _preserve_initial_breathing(accented: str, orig_lemma: str) -> str:
    """Attach original lemma's smooth/rough breathing onto an already-accented form."""
    if not accented:
        return accented
    debr = syllabify.debreath(orig_lemma)
    has_rough = debr.startswith("h")
    first_two = characters.strip_accents(
        characters.strip_breathing(accented[:2])
    ).lower()
    starts_vowel = first_two[:1] in {"α", "ε", "η", "ι", "ο", "υ", "ω"}
    if not starts_vowel and not accented.startswith(("ρ", "ῥ")):
        return _nfc(accented)
    if has_rough:
        target = "h" + characters.strip_accents(characters.strip_breathing(accented))
        rebr = syllabify.rebreath(target)
        acc_list = list(accented)
        re_list = list(rebr)
        for idx, ch in enumerate(acc_list):
            if characters.accent(ch):
                acc_mark = characters.accent(ch)
                if idx < len(re_list) and acc_mark:
                    return _nfc(
                        "".join(
                            [
                                *re_list[:idx],
                                characters.add_diacritic(re_list[idx], acc_mark),
                                *re_list[idx + 1 :],
                            ]
                        )
                    )
        return _nfc(rebr)
    is_diph = first_two in {"αι", "αυ", "ει", "ευ", "οι", "ου", "υι", "ηυ"}
    b_idx = 1 if is_diph and len(accented) > 1 else 0
    chars = list(accented)
    if (
        first_two[:1] in {"α", "ε", "η", "ο", "ω"}
        or is_diph
        or first_two[:1] in {"ι", "υ"}
    ):
        target_i = (
            b_idx if (first_two[:1] in {"α", "ε", "η", "ο", "ω"} or is_diph) else 0
        )
        ch = chars[target_i]
        acc = characters.accent(ch)
        base_ch = characters.strip_accents(characters.strip_breathing(ch))
        upd = characters.add_diacritic(base_ch, characters.SMOOTH)
        chars[target_i] = characters.add_diacritic(upd, acc) if acc else upd
    return _nfc("".join(chars))


def _apply_persistent_with_breathing(bare: str, orig_lemma: str) -> str:
    """Place persistent accent using lemma accent type and preserve breathing."""
    cleaned = characters.strip_accents(characters.strip_breathing(bare))
    norm_lem = _nfc(orig_lemma)
    debr = syllabify.debreath(norm_lem)
    has_rough = debr.startswith("h")
    try:
        accented = accentuation.persistent(cleaned, norm_lem)
    except Exception:
        accented = accentuation.recessive(cleaned)
    first_two = characters.strip_accents(
        characters.strip_breathing(cleaned[:2])
    ).lower()
    if first_two[:1] not in {"α", "ε", "η", "ι", "ο", "υ", "ω"}:
        return _nfc(accented)
    is_diph = first_two in {"αι", "αυ", "ει", "ευ", "οι", "ου", "υι", "ηυ"}
    b_idx = 1 if is_diph and len(accented) > 1 else 0
    chars = list(accented)
    b_mark = characters.ROUGH if has_rough else characters.SMOOTH
    chars[b_idx] = characters.add_diacritic(chars[b_idx], b_mark)
    return _nfc("".join(chars))


def _augment_verb_stem(lemma: str) -> str:
    """Apply Koine syllabic or temporal augment (respecting preverbs)."""
    plain = characters.strip_accents(characters.strip_breathing(lemma)).lower()
    base_stem = plain
    if base_stem.endswith("εω"):
        base_stem = base_stem[:-2]
    elif base_stem.endswith("αω"):
        base_stem = base_stem[:-2]
    elif base_stem.endswith("οω"):
        base_stem = base_stem[:-2]
    elif base_stem.endswith("ω"):
        base_stem = base_stem[:-1]
    elif base_stem.endswith("ομαι"):
        base_stem = base_stem[:-4]

    # Check preverb prefix in the original lemma (compare breathing-stripped keys
    # since _PREVERBS carries polytonic breathings like ἀπο/ἐπι/εἰσ/ὑπο/ἐκ).
    plain_nfd = _strip_diacritics_keep_base(lemma)
    for pre in _PREVERBS:
        pre_plain = _strip_diacritics_keep_base(pre)
        if plain_nfd.startswith(pre_plain) and len(base_stem) > len(pre_plain) + 1:
            rest = base_stem[len(pre_plain) :]
            aug_pre = pre_plain
            if pre_plain == "εκ" and rest[0] in {"α", "ε", "η", "ι", "ο", "υ", "ω"}:
                aug_pre = "εξ"
            elif pre_plain in {"απο", "επι", "κατα", "μετα", "παρα", "υπο", "δια"}:
                aug_pre = pre_plain[:-1]
            aug_rest = _aug_simple(rest)
            return aug_pre + aug_rest
    return _aug_simple(base_stem)


def _aug_simple(stem: str) -> str:
    if not stem:
        return stem
    for src, dst in _TEMPORAL_AUGMENT.items():
        if stem.startswith(src):
            return dst + stem[len(src) :]
    return "ε" + stem


_INDECLINABLE_LEMMAS = frozenset(
    {
        "πέντε",
        "ἕξ",
        "ἑπτά",
        "ὀκτώ",
        "ἐννέα",
        "δέκα",
        "ἕνδεκα",
        "δώδεκα",
        "ἑκατόν",
    }
)

_IRREGULAR_NOUN_PARADIGMS: dict[str, dict[tuple[str, str], str]] = {
    "οὖς": {
        ("S", "N"): "οὖς",
        ("S", "G"): "ὠτός",
        ("S", "D"): "ὠτί",
        ("S", "A"): "οὖς",
        ("S", "V"): "οὖς",
        ("P", "N"): "ὦτα",
        ("P", "G"): "ὤτων",
        ("P", "D"): "ὠσί",
        ("P", "A"): "ὦτα",
        ("P", "V"): "ὦτα",
    },
    "ὕδωρ": {
        ("S", "N"): "ὕδωρ",
        ("S", "G"): "ὕδατος",
        ("S", "D"): "ὕδατι",
        ("S", "A"): "ὕδωρ",
        ("S", "V"): "ὕδωρ",
        ("P", "N"): "ὕδατα",
        ("P", "G"): "ὑδάτων",
        ("P", "D"): "ὕδασι",
        ("P", "A"): "ὕδατα",
        ("P", "V"): "ὕδατα",
    },
    "πῦρ": {
        ("S", "N"): "πῦρ",
        ("S", "G"): "πυρός",
        ("S", "D"): "πυρί",
        ("S", "A"): "πῦρ",
        ("S", "V"): "πῦρ",
    },
    "γυνή": {
        ("S", "N"): "γυνή",
        ("S", "G"): "γυναικός",
        ("S", "D"): "γυναικί",
        ("S", "A"): "γυναῖκα",
        ("S", "V"): "γύναι",
        ("P", "N"): "γυναῖκες",
        ("P", "G"): "γυναικῶν",
        ("P", "D"): "γυναιξί",
        ("P", "A"): "γυναῖκας",
        ("P", "V"): "γυναῖκες",
    },
    "χείρ": {
        ("S", "N"): "χείρ",
        ("S", "G"): "χειρός",
        ("S", "D"): "χειρί",
        ("S", "A"): "χεῖρα",
        ("S", "V"): "χείρ",
        ("P", "N"): "χεῖρες",
        ("P", "G"): "χειρῶν",
        ("P", "D"): "χερσί",
        ("P", "A"): "χεῖρας",
        ("P", "V"): "χεῖρες",
    },
    "πούς": {
        ("S", "N"): "πούς",
        ("S", "G"): "ποδός",
        ("S", "D"): "ποδί",
        ("S", "A"): "πόδα",
        ("S", "V"): "πούς",
        ("P", "N"): "πόδες",
        ("P", "G"): "ποδῶν",
        ("P", "D"): "ποσί",
        ("P", "A"): "πόδας",
        ("P", "V"): "πόδες",
    },
}

_IRREGULAR_GENDERS: dict[str, str] = {
    "οὖς": "N",
    "ὕδωρ": "N",
    "πῦρ": "N",
    "γυνή": "F",
    "χείρ": "F",
    "πούς": "M",
}


def _regular_noun_inflect(
    lemma: str,
    *,
    case: str,
    number: str,
    gender: str | None,
) -> str | None:
    """Pure-Python regular 1st/2nd/3rd declension Koine nominal inflection."""
    norm_lem = _nfc(lemma).lower()
    if norm_lem in _INDECLINABLE_LEMMAS:
        return _nfc(lemma)
    n = number or "S"
    c = case or "N"
    if norm_lem in _IRREGULAR_NOUN_PARADIGMS:
        return _IRREGULAR_NOUN_PARADIGMS[norm_lem].get((n, c), _nfc(lemma))
    bare = characters.strip_accents(characters.strip_breathing(lemma)).lower()
    if len(bare) < 3:
        return None
    if bare.endswith("ος"):
        stem = bare[:-2]
        if gender == "N":
            if n == "S":
                end_map = {"N": "ον", "G": "ου", "D": "ῳ", "A": "ον", "V": "ον"}
            else:
                end_map = {"N": "α", "G": "ων", "D": "οις", "A": "α", "V": "α"}
        elif n == "S":
            end_map = {"N": "ος", "G": "ου", "D": "ῳ", "A": "ον", "V": "ε"}
        else:
            end_map = {"N": "οι", "G": "ων", "D": "οις", "A": "ους", "V": "οι"}
        return _apply_persistent_with_breathing(stem + end_map.get(c, "ος"), lemma)

    if bare.endswith("ον"):
        stem = bare[:-2]
        if n == "S":
            end_map = {"N": "ον", "G": "ου", "D": "ῳ", "A": "ον", "V": "ον"}
        else:
            end_map = {"N": "α", "G": "ων", "D": "οις", "A": "α", "V": "α"}
        return _apply_persistent_with_breathing(stem + end_map.get(c, "ον"), lemma)

    if bare.endswith("μα"):
        stem = bare[:-2] + "ματ"
        if n == "S":
            end_map = {
                "N": bare,
                "G": f"{stem}ος",
                "D": f"{stem}ι",
                "A": bare,
                "V": bare,
            }
        else:
            end_map = {
                "N": f"{stem}α",
                "G": f"{stem}ων",
                "D": f"{bare[:-2]}μασι",
                "A": f"{stem}α",
                "V": f"{stem}α",
            }
        return _apply_recessive_with_breathing(end_map.get(c, bare), lemma)

    if bare.endswith(("α", "η")):
        stem = bare[:-1]
        is_iota_rho_e = bare.endswith("α") and (
            len(stem) >= 1 and stem[-1] in {"ε", "ι", "ρ"}
        )
        v_s = "α" if is_iota_rho_e else "η"
        if n == "S":
            end_map = {
                "N": bare[-1],
                "G": f"{v_s}ς",
                "D": "ᾳ" if v_s == "α" else "ῃ",
                "A": f"{bare[-1]}ν",
                "V": bare[-1],
            }
        else:
            end_map = {"N": "αι", "G": "ων", "D": "αις", "A": "ας", "V": "αι"}
        return _apply_persistent_with_breathing(stem + end_map.get(c, bare[-1]), lemma)

    if bare.endswith(("ης", "ας")):
        stem = bare[:-2]
        v_s = bare[-2]
        if n == "S":
            end_map = {
                "N": bare[-2:],
                "G": "ου",
                "D": "ῃ" if v_s == "η" else "ᾳ",
                "A": f"{v_s}ν",
                "V": v_s,
            }
        else:
            end_map = {"N": "αι", "G": "ων", "D": "αις", "A": "ας", "V": "αι"}
        return _apply_persistent_with_breathing(stem + end_map.get(c, bare[-2:]), lemma)

    if bare.endswith("ις"):
        stem = bare[:-2]
        if n == "S":
            end_map = {
                "N": bare,
                "G": f"{stem}εως",
                "D": f"{stem}ει",
                "A": f"{stem}ιν",
                "V": f"{stem}ι",
            }
        else:
            end_map = {
                "N": f"{stem}εις",
                "G": f"{stem}εων",
                "D": f"{stem}εσι",
                "A": f"{stem}εις",
                "V": f"{stem}εις",
            }
        return _apply_recessive_with_breathing(end_map.get(c, bare), lemma)

    return None


# Principal parts for irregular/suppletive core Koine verbs:
# bare_lemma -> {tag: stem_without_ending}
# Tags:
#   "FA": fut act stem (-ω/-εις/-ει, suffix 'ῶ' if starts/ends liquid),
#   "FM": fut mid stem (-ομαι/-εται),
#   "AA": 1st aor act stem (-α/-ας/-ε),
#   "A2A": 2nd aor act stem (-ον/-ες/-ε, inf -εῖν),
#   "AP": aor pass stem (-θην/-θῶ),
#   "IMPV_2SA": special 2S aor act imperative form
_SUPPLETIVE_VERBS: dict[str, dict[str, str]] = {
    "ὁράω": {
        "FM": "ὀψ",
        "A2A": "εἰδ",
        "A2_STEM": "ἰδ",
        "AP": "ὠφθ",
        "AP_UNAWG": "ὀφθ",
    },
    "ἐσθίω": {"FM": "φαγ", "A2A": "ἐφαγ", "A2_STEM": "φαγ"},
    "γινώσκω": {
        "FM": "γνωσ",
        "AA": "ἐγνω",
        "AP": "ἐγνωσθ",
        "AP_UNAWG": "γνωσθ",
        "A2_IMP_S": "γνῶθι",
    },
    "λέγω": {
        "FA": "ἐρ",
        "A2A": "εἰπ",
        "A2_STEM": "εἰπ",
        "AP": "ἐρρηθ",
        "AP_UNAWG": "ῥηθ",
    },
    "ἔρχομαι": {"FM": "ἐλευσ", "A2A": "ἠλθ", "A2_STEM": "ἐλθ"},
    "εἰσέρχομαι": {"FM": "εἰσελευσ", "A2A": "εἰσηλθ", "A2_STEM": "εἰσελθ"},
    "ἐξέρχομαι": {"FM": "ἐξελευσ", "A2A": "ἐξηλθ", "A2_STEM": "ἐξελθ"},
    "ἀπέρχομαι": {"FM": "ἀπελευσ", "A2A": "ἀπηλθ", "A2_STEM": "ἀπελθ"},
    "βάλλω": {
        "FA": "βαλ",
        "A2A": "ἐβαλ",
        "A2_STEM": "βαλ",
        "AP": "ἐβληθ",
        "AP_UNAWG": "βληθ",
    },
    "ἐκβάλλω": {
        "FA": "ἐκβαλ",
        "A2A": "ἐξεβαλ",
        "A2_STEM": "ἐκβαλ",
        "AP": "ἐξεβληθ",
        "AP_UNAWG": "ἐκβληθ",
    },
    "πίπτω": {"FM": "πεσ", "A2A": "ἐπεσ", "A2_STEM": "πεσ"},
    "λαμβάνω": {
        "FM": "λημψ",
        "A2A": "ἐλαβ",
        "A2_STEM": "λαβ",
        "AP": "ἐλημφθ",
        "AP_UNAWG": "λημφθ",
    },
    "φέρω": {"FA": "οἰσ", "AA": "ἠνεγκ", "AP": "ἠνεχθ", "AP_UNAWG": "ἐνεχθ"},
    "πίνω": {"FM": "πι", "A2A": "ἐπι", "A2_STEM": "πι"},
    "ἔχω": {"FA": "ἑξ", "A2A": "ἐσχ", "A2_STEM": "σχ"},
    "εὑρίσκω": {
        "FA": "εὑρησ",
        "A2A": "εὑρ",
        "A2_STEM": "εὑρ",
        "AP": "εὑρεθ",
        "AP_UNAWG": "εὑρεθ",
    },
    "ἀποθνῄσκω": {"FM": "ἀποθαν", "A2A": "ἀπεθαν", "A2_STEM": "ἀποθαν"},
    "γίνομαι": {"FM": "γενησ", "A2A": "ἐγεν", "AP": "ἐγενηθ", "AP_UNAWG": "γενηθ"},
    "αἴρω": {
        "FA": "ἀρ",
        "AA": "ἠρ",
        "A_STEM": "ἀρ",
        "AP": "ἠρθ",
        "AP_UNAWG": "ἀρθ",
    },
    "ἐγείρω": {
        "FA": "ἐγερ",
        "AA": "ἠγειρ",
        "A_STEM": "ἐγειρ",
        "AP": "ἠγερθ",
        "AP_UNAWG": "ἐγερθ",
    },
    "σχίζω": {"FA": "σχισ", "AA": "ἐσχισ", "A_STEM": "σχισ"},
    "κρύπτω": {
        "FA": "κρυψ",
        "AA": "ἐκρυψ",
        "A_STEM": "κρυψ",
        "AP": "ἐκρυβ",
        "AP_UNAWG": "κρυβ",
    },
    "ἀποκαλύπτω": {"AP": "ἀπεκαλυφθ", "AP_UNAWG": "ἀποκαλυφθ"},
    "φανερόω": {"AP": "ἐφανερωθ", "AP_UNAWG": "φανερωθ"},
    "ταράσσω": {"AP": "ἐταραχθ", "AP_UNAWG": "ταραχθ"},
    "αἰσχύνω": {"AP": "ᾐσχυνθ", "AP_UNAWG": "αἰσχυνθ"},
    "παύω": {"FM": "παυσ", "AA": "ἐπαυσ", "A_STEM": "παυσ"},
    "ἀκούω": {
        "FA": "ἀκουσ",
        "AA": "ἠκουσ",
        "A_STEM": "ἀκουσ",
        "AP": "ἠκουσθ",
        "AP_UNAWG": "ἀκουσθ",
    },
    "βλέπω": {"FA": "βλεψ", "AA": "ἐβλεψ", "A_STEM": "βλεψ"},
    "διαβλέπω": {"FA": "διαβλεψ", "AA": "διεβλεψ", "A_STEM": "διαβλεψ"},
    "ζητέω": {"FA": "ζητησ", "AA": "ἐζητησ", "A_STEM": "ζητησ"},
    "ποιέω": {
        "FA": "ποιησ",
        "AA": "ἐποιησ",
        "A_STEM": "ποιησ",
        "AP": "ἐποιηθ",
        "AP_UNAWG": "ποιηθ",
    },
    "γράφω": {
        "FA": "γραψ",
        "AA": "ἐγραψ",
        "A_STEM": "γραψ",
        "AP": "ἐγραφ",
        "AP_UNAWG": "γραφ",
    },
    "φεύγω": {"FM": "φευξ", "A2A": "ἐφυγ", "A2_STEM": "φυγ"},
}


def _regular_verb_inflect(
    lemma: str,
    target: GreekMorphFeatures,
    *,
    v5_ain: bool = False,
) -> str | None:
    """Pure-Python regular + suppletive Koine verb inflection."""
    bare = characters.strip_accents(characters.strip_breathing(lemma)).lower()
    if len(bare) < 3 or not (bare.endswith("ω") or bare.endswith("ομαι")):
        return None
    norm_lem = _nfc(lemma).lower()
    supp = _SUPPLETIVE_VERBS.get(norm_lem, {})
    is_contract_e = bare.endswith(("έω", "εω", "έομαι", "εομαι"))
    is_contract_a = bare.endswith(("άω", "αω", "άομαι", "αομαι"))
    if bare.endswith("ω"):
        stem = bare[:-2] if (is_contract_e or is_contract_a) else bare[:-1]
    else:
        stem = bare[:-5] if (is_contract_e or is_contract_a) else bare[:-4]

    tense = target.tense or "P"
    voice = target.voice or ("M" if bare.endswith("ομαι") else "A")
    mood = target.mood or "I"
    person = target.person or "3"
    number = target.number or "S"

    def _sigmatic_stem(st: str, *, for_aug: bool = False) -> str:
        # Handle suppletive/liquid stems first (never generate *βάλλσω)
        if not for_aug and "A_STEM" in supp:
            return supp["A_STEM"]
        if for_aug and "AA" in supp:
            return supp["AA"]
        if is_contract_e or is_contract_a:
            return st + "ησ"
        if st.endswith("σκ"):
            return st[:-2] + "σ"
        if st.endswith("λλ"):
            return st[:-1]
        if st.endswith(("λ", "ρ", "μ", "ν")):
            return st
        if st.endswith(("ζ", "δ", "τ", "θ")):
            return st[:-1] + "σ"
        if st.endswith(("π", "β", "φ")):
            return st[:-1] + "ψ"
        if st.endswith(("κ", "γ", "χ")):
            return st[:-1] + "ξ"
        return st + "σ"

    def _aor_pass_stem(*, with_augment: bool) -> str:
        if with_augment and "AP" in supp:
            return characters.strip_accents(characters.strip_breathing(supp["AP"]))
        if not with_augment and "AP_UNAWG" in supp:
            return characters.strip_accents(
                characters.strip_breathing(supp["AP_UNAWG"])
            )
        base = _augment_verb_stem(lemma) if with_augment else stem
        # -αίνω drops ι before θη (ξηραίνω -> ξηρανθήσεται, not ξηραινθήσεται).
        if v5_ain and bare.endswith("αινω") and base.endswith("αιν"):
            base = base[:-3] + "αν"
        if is_contract_e or is_contract_a:
            return base + "ηθ"
        if bare.endswith(("όω", "οω")):
            return (
                base[:-1] if (not with_augment and base.endswith("ο")) else base
            ) + "ωθ"
        if base.endswith(("π", "β", "φ")):
            return base[:-1] + "φθ"
        if base.endswith(("σσ", "ττ")):
            return base[:-2] + "χθ"
        if base.endswith(("κ", "γ", "χ")):
            return base[:-1] + "χθ"
        if base.endswith(("ζ", "δ", "τ", "θ")):
            return base[:-1] + "σθ"
        return base + "θ"

    if mood == "P":
        case = target.case or "N"
        gnd = target.gender or "M"
        if tense == "A" and voice == "A":
            if "A2_STEM" in supp:
                a2 = supp["A2_STEM"]
                if gnd == "F":
                    f_end = {
                        ("S", "N"): "οῦσα",
                        ("S", "G"): "ούσης",
                        ("S", "D"): "ούσῃ",
                        ("S", "A"): "οῦσαν",
                        ("P", "N"): "οῦσαι",
                        ("P", "G"): "ουσῶν",
                        ("P", "D"): "ούσαις",
                        ("P", "A"): "ούσας",
                    }.get((number, case), "οῦσα")
                    return _preserve_initial_breathing(a2 + f_end, lemma)
                a2_map = {
                    ("S", "M", "N"): "ών",
                    ("S", "M", "G"): "όντος",
                    ("S", "M", "D"): "όντι",
                    ("S", "M", "A"): "όντα",
                    ("S", "M", "V"): "ών",
                    ("S", "N", "N"): "όν",
                    ("S", "N", "G"): "όντος",
                    ("S", "N", "D"): "όντι",
                    ("S", "N", "A"): "όν",
                    ("S", "N", "V"): "όν",
                    ("P", "M", "N"): "όντες",
                    ("P", "M", "G"): "όντων",
                    ("P", "M", "D"): "οῦσι",
                    ("P", "M", "A"): "όντας",
                    ("P", "M", "V"): "όντες",
                    ("P", "N", "N"): "όντα",
                    ("P", "N", "G"): "όντων",
                    ("P", "N", "D"): "οῦσι",
                    ("P", "N", "A"): "όντα",
                    ("P", "N", "V"): "όντα",
                }
                return _preserve_initial_breathing(
                    a2 + a2_map.get((number, gnd, case), "ών"), lemma
                )
            astem = _sigmatic_stem(stem)
            if gnd == "F":
                f_map = {
                    ("S", "N"): "ασα",
                    ("S", "G"): "ασης",
                    ("S", "D"): "ασῃ",
                    ("S", "A"): "ασαν",
                    ("S", "V"): "ασα",
                    ("P", "N"): "ασαι",
                    ("P", "G"): "ασων",
                    ("P", "D"): "ασαις",
                    ("P", "A"): "ασας",
                    ("P", "V"): "ασαι",
                }
                end = f_map.get((number, case), "ασα")
                return _apply_recessive_with_breathing(f"{astem}{end}", lemma)
            mn_map = {
                ("S", "M", "N"): "ας",
                ("S", "M", "G"): "αντος",
                ("S", "M", "D"): "αντι",
                ("S", "M", "A"): "αντα",
                ("S", "M", "V"): "ας",
                ("S", "N", "N"): "αν",
                ("S", "N", "G"): "αντος",
                ("S", "N", "D"): "αντι",
                ("S", "N", "A"): "αν",
                ("S", "N", "V"): "αν",
                ("P", "M", "N"): "αντες",
                ("P", "M", "G"): "αντων",
                ("P", "M", "D"): "ασι",
                ("P", "M", "A"): "αντας",
                ("P", "M", "V"): "αντες",
                ("P", "N", "N"): "αντα",
                ("P", "N", "G"): "αντων",
                ("P", "N", "D"): "ασι",
                ("P", "N", "A"): "αντα",
                ("P", "N", "V"): "αντα",
            }
            end = mn_map.get((number, gnd, case), "αν" if gnd == "N" else "ας")
            return _apply_recessive_with_breathing(f"{astem}{end}", lemma)
        if voice in {"M", "P"}:
            vow = "η" if (is_contract_e and tense != "P") else "ο"
            part_stem = (
                f"{_sigmatic_stem(stem)}αμεν"
                if tense == "A"
                else f"{stem}{'ουμεν' if is_contract_e else vow + 'μεν'}"
            )
            adj = _regular_noun_inflect(
                f"{part_stem}ος"
                if gnd == "M"
                else f"{part_stem}ον"
                if gnd == "N"
                else f"{part_stem}η",
                case=case,
                number=number,
                gender=gnd,
            )
            return adj
        if gnd == "F":
            fem_raw = (
                f"{stem}οῦσα"
                if is_contract_e
                else f"{stem}ῶσα"
                if is_contract_a
                else f"{stem}ουσα"
            )
            fem_nom = (
                _preserve_initial_breathing(fem_raw, lemma)
                if (is_contract_e or is_contract_a)
                else _apply_recessive_with_breathing(fem_raw, lemma)
            )
            return (
                _regular_noun_inflect(fem_nom, case=case, number=number, gender="F")
                or fem_nom
            )
        if is_contract_e:
            ce_map = {
                ("S", "M", "N"): "ῶν",
                ("S", "M", "G"): "οῦντος",
                ("S", "M", "D"): "οῦντι",
                ("S", "M", "A"): "οῦντα",
                ("S", "M", "V"): "ῶν",
                ("S", "N", "N"): "οῦν",
                ("S", "N", "G"): "οῦντος",
                ("S", "N", "D"): "οῦντι",
                ("S", "N", "A"): "οῦν",
                ("S", "N", "V"): "οῦν",
                ("P", "M", "N"): "οῦντες",
                ("P", "M", "G"): "ούντων",
                ("P", "M", "D"): "οῦσι",
                ("P", "M", "A"): "οῦντας",
                ("P", "M", "V"): "οῦντες",
                ("P", "N", "N"): "οῦντα",
                ("P", "N", "G"): "ούντων",
                ("P", "N", "D"): "οῦσι",
                ("P", "N", "A"): "οῦντα",
                ("P", "N", "V"): "οῦντα",
            }
            return _preserve_initial_breathing(
                stem + ce_map.get((number, gnd, case), "ῶν"), lemma
            )
        if is_contract_a:
            ca_map = {
                ("S", "M", "N"): "ῶν",
                ("S", "M", "G"): "ῶντος",
                ("S", "M", "D"): "ῶντι",
                ("S", "M", "A"): "ῶντα",
                ("S", "M", "V"): "ῶν",
                ("S", "N", "N"): "ῶν",
                ("S", "N", "G"): "ῶντος",
                ("S", "N", "D"): "ῶντι",
                ("S", "N", "A"): "ῶν",
                ("S", "N", "V"): "ῶν",
                ("P", "M", "N"): "ῶντες",
                ("P", "M", "G"): "ώντων",
                ("P", "M", "D"): "ῶσι",
                ("P", "M", "A"): "ῶντας",
                ("P", "M", "V"): "ῶντες",
                ("P", "N", "N"): "ῶντα",
                ("P", "N", "G"): "ώντων",
                ("P", "N", "D"): "ῶσι",
                ("P", "N", "A"): "ῶντα",
                ("P", "N", "V"): "ῶντα",
            }
            return _preserve_initial_breathing(
                stem + ca_map.get((number, gnd, case), "ῶν"), lemma
            )
        reg_act_map = {
            ("S", "M", "N"): "ων",
            ("S", "M", "G"): "οντος",
            ("S", "M", "D"): "οντι",
            ("S", "M", "A"): "οντα",
            ("S", "M", "V"): "ων",
            ("S", "N", "N"): "ον",
            ("S", "N", "G"): "οντος",
            ("S", "N", "D"): "οντι",
            ("S", "N", "A"): "ον",
            ("S", "N", "V"): "ον",
            ("P", "M", "N"): "οντες",
            ("P", "M", "G"): "οντων",
            ("P", "M", "D"): "ουσι",
            ("P", "M", "A"): "οντας",
            ("P", "M", "V"): "οντες",
            ("P", "N", "N"): "οντα",
            ("P", "N", "G"): "οντων",
            ("P", "N", "D"): "ουσι",
            ("P", "N", "A"): "οντα",
            ("P", "N", "V"): "οντα",
        }
        return _apply_recessive_with_breathing(
            stem + reg_act_map.get((number, gnd, case), "ων"), lemma
        )

    if mood == "N":
        if tense == "A" and voice == "P":
            return _preserve_initial_breathing(
                _aor_pass_stem(with_augment=False) + "ῆναι",
                supp.get("AP_UNAWG", lemma),
            )
        if tense == "A" and voice in {"A", "M"} and "A2_STEM" in supp:
            return _nfc(supp["A2_STEM"] + "εῖν")
        if tense == "P" and voice == "A":
            end_inf = "ᾶν" if is_contract_a else "εῖν" if is_contract_e else "ειν"
            if is_contract_e or is_contract_a:
                return _preserve_initial_breathing(stem + end_inf, lemma)
            return _apply_recessive_with_breathing(stem + end_inf, lemma)
        if tense == "A" and voice == "A":
            return _apply_recessive_with_breathing(_sigmatic_stem(stem) + "αι", lemma)
        if voice in {"M", "P"}:
            if tense == "P" and is_contract_e:
                return _preserve_initial_breathing(f"{stem}εῖσθαι", lemma)
            if tense == "P" and is_contract_a:
                return _preserve_initial_breathing(f"{stem}ᾶσθαι", lemma)
            return _apply_recessive_with_breathing(
                f"{_sigmatic_stem(stem)}ασθαι" if tense == "A" else f"{stem}εσθαι",
                lemma,
            )

    if mood == "D":
        if voice == "A":
            if tense == "A":
                if number == "S" and "A2_IMP_S" in supp:
                    return supp["A2_IMP_S"]
                if "A2_STEM" in supp:
                    a2 = supp["A2_STEM"]
                    return _apply_recessive_with_breathing(
                        f"{a2}{'ε' if number == 'S' else 'ετε'}", lemma
                    )
                ast = _sigmatic_stem(stem)
                return _apply_recessive_with_breathing(
                    f"{ast}{'ον' if number == 'S' else 'ατε'}", lemma
                )
            if is_contract_a:
                end_d = "α" if number == "S" else "ᾶτε"
                return _preserve_initial_breathing(stem + end_d, lemma)
            if is_contract_e:
                end_d = "ει" if number == "S" else "εῖτε"
                return _preserve_initial_breathing(stem + end_d, lemma)
            return _apply_recessive_with_breathing(
                f"{stem}{'ε' if number == 'S' else 'ετε'}",
                lemma,
            )
        if is_contract_a:
            return _preserve_initial_breathing(
                stem + ("ῶ" if number == "S" else "ᾶσθε"), lemma
            )
        if is_contract_e:
            return _preserve_initial_breathing(
                stem + ("οῦ" if number == "S" else "εῖσθε"), lemma
            )
        return _apply_recessive_with_breathing(
            f"{stem}{'ου' if number == 'S' else 'εσθε'}", lemma
        )

    if mood == "S":
        if voice == "P":
            pas_subj = {
                ("1", "S"): "ῶ",
                ("2", "S"): "ῇς",
                ("3", "S"): "ῇ",
                ("1", "P"): "ῶμεν",
                ("2", "P"): "ῆτε",
                ("3", "P"): "ῶσι",
            }
            return _preserve_initial_breathing(
                _aor_pass_stem(with_augment=False) + pas_subj[(person, number)],
                supp.get("AP_UNAWG", lemma),
            )
        endings = {
            ("1", "S"): "ω",
            ("2", "S"): "ῃς",
            ("3", "S"): "ῃ",
            ("1", "P"): "ωμεν",
            ("2", "P"): "ητε",
            ("3", "P"): "ωσι",
        }
        mid_end = {
            ("1", "S"): "ωμαι",
            ("2", "S"): "ῃ",
            ("3", "S"): "ηται",
            ("1", "P"): "ωμεθα",
            ("2", "P"): "ησθε",
            ("3", "P"): "ωνται",
        }
        vstem = (
            supp["A2_STEM"]
            if (tense == "A" and "A2_STEM" in supp)
            else _sigmatic_stem(stem)
            if tense == "A"
            else stem
        )
        table = endings if voice == "A" else mid_end
        return _apply_recessive_with_breathing(vstem + table[(person, number)], lemma)

    # Indicative (P, I, F, A, X)
    if tense == "P" and voice == "A":
        pres = {
            ("1", "S"): "ῶ" if (is_contract_e or is_contract_a) else "ω",
            ("2", "S"): "ᾷς" if is_contract_a else "εῖς" if is_contract_e else "εις",
            ("3", "S"): "ᾷ" if is_contract_a else "εῖ" if is_contract_e else "ει",
            ("1", "P"): "ῶμεν"
            if is_contract_a
            else "οῦμεν"
            if is_contract_e
            else "ομεν",
            ("2", "P"): "ᾶτε" if is_contract_a else "εῖτε" if is_contract_e else "ετε",
            ("3", "P"): "ῶσι" if is_contract_a else "οῦσι" if is_contract_e else "ουσι",
        }
        if is_contract_e or is_contract_a:
            return _preserve_initial_breathing(stem + pres[(person, number)], lemma)
        return _apply_recessive_with_breathing(stem + pres[(person, number)], lemma)

    if tense == "F" and voice == "A":
        if "FM" in supp and "FA" not in supp:
            # Deponent future (e.g. ὄψομαι, φάγομαι, γνώσομαι)
            mid_f = {
                ("1", "S"): "ομαι",
                ("2", "S"): "ῃ",
                ("3", "S"): "εται",
                ("1", "P"): "ομεθα",
                ("2", "P"): "εσθε",
                ("3", "P"): "ονται",
            }
            return _apply_recessive_with_breathing(
                supp["FM"] + mid_f[(person, number)], lemma
            )
        fst = supp.get("FA") or _sigmatic_stem(stem)
        is_liq = fst.endswith(("λ", "ρ", "μ", "ν"))
        if is_liq:
            fut_l = {
                ("1", "S"): "ῶ",
                ("2", "S"): "εῖς",
                ("3", "S"): "εῖ",
                ("1", "P"): "οῦμεν",
                ("2", "P"): "εῖτε",
                ("3", "P"): "οῦσι",
            }
            return _preserve_initial_breathing(fst + fut_l[(person, number)], lemma)
        fut = {
            ("1", "S"): "ω",
            ("2", "S"): "εις",
            ("3", "S"): "ει",
            ("1", "P"): "ομεν",
            ("2", "P"): "ετε",
            ("3", "P"): "ουσι",
        }
        return _apply_recessive_with_breathing(fst + fut[(person, number)], lemma)

    if voice == "P" and tense in {"F", "A"}:
        if tense == "F":
            fp_end = {
                ("1", "S"): "ήσομαι",
                ("2", "S"): "ήσῃ",
                ("3", "S"): "ήσεται",
                ("1", "P"): "ησόμεθα",
                ("2", "P"): "ήσεσθε",
                ("3", "P"): "ήσονται",
            }
            return _preserve_initial_breathing(
                _aor_pass_stem(with_augment=False) + fp_end[(person, number)],
                supp.get("AP_UNAWG", lemma),
            )
        ap_end = {
            ("1", "S"): "ην",
            ("2", "S"): "ης",
            ("3", "S"): "η",
            ("1", "P"): "ημεν",
            ("2", "P"): "ητε",
            ("3", "P"): "ησαν",
        }
        return _apply_recessive_with_breathing(
            _aor_pass_stem(with_augment=True) + ap_end[(person, number)],
            supp.get("AP", lemma),
        )

    if tense == "F" and voice in {"M", "P"}:
        fst_m = supp.get("FM") or _sigmatic_stem(stem)
        mid_f = {
            ("1", "S"): "ομαι",
            ("2", "S"): "ῃ",
            ("3", "S"): "εται",
            ("1", "P"): "ομεθα",
            ("2", "P"): "εσθε",
            ("3", "P"): "ονται",
        }
        return _apply_recessive_with_breathing(fst_m + mid_f[(person, number)], lemma)

    if tense in {"A", "I"} and voice == "A":
        if tense == "A" and "A2A" in supp:
            impf2 = {
                ("1", "S"): "ον",
                ("2", "S"): "ες",
                ("3", "S"): "ε",
                ("1", "P"): "ομεν",
                ("2", "P"): "ετε",
                ("3", "P"): "ον",
            }
            return _apply_recessive_with_breathing(
                supp["A2A"] + impf2[(person, number)], lemma
            )
        aug = _augment_verb_stem(lemma)
        if tense == "A":
            ast = supp.get("AA") or _sigmatic_stem(aug, for_aug=True)
            aor = {
                ("1", "S"): "α",
                ("2", "S"): "ας",
                ("3", "S"): "ε",
                ("1", "P"): "αμεν",
                ("2", "P"): "ατε",
                ("3", "P"): "αν",
            }
            return _apply_recessive_with_breathing(ast + aor[(person, number)], lemma)
        impf = {
            ("1", "S"): "ον",
            ("2", "S"): "ες",
            ("3", "S"): "ε",
            ("1", "P"): "ομεν",
            ("2", "P"): "ετε",
            ("3", "P"): "ον",
        }
        return _apply_recessive_with_breathing(aug + impf[(person, number)], lemma)

    if voice in {"M", "P"} and tense == "P":
        if is_contract_e:
            mp_e = {
                ("1", "S"): "οῦμαι",
                ("2", "S"): "ῇ",
                ("3", "S"): "εῖται",
                ("1", "P"): "ούμεθα",
                ("2", "P"): "εῖσθε",
                ("3", "P"): "οῦνται",
            }
            return _preserve_initial_breathing(stem + mp_e[(person, number)], lemma)
        if is_contract_a:
            mp_a = {
                ("1", "S"): "ῶμαι",
                ("2", "S"): "ᾷ",
                ("3", "S"): "ᾶται",
                ("1", "P"): "ώμεθα",
                ("2", "P"): "ᾶσθε",
                ("3", "P"): "ῶνται",
            }
            return _preserve_initial_breathing(stem + mp_a[(person, number)], lemma)
        mp = {
            ("1", "S"): "ομαι",
            ("2", "S"): "ῃ",
            ("3", "S"): "εται",
            ("1", "P"): "ομεθα",
            ("2", "P"): "εσθε",
            ("3", "P"): "ονται",
        }
        return _apply_recessive_with_breathing(stem + mp[(person, number)], lemma)

    return None


def realize_greek_tokens(surfaces: list[str]) -> str:
    """Apply Koine phonological sandhi and punctuation spacing to token list."""
    if not surfaces:
        return ""
    raw_tokens = [s for s in surfaces if s]
    out: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        nxt = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else ""
        low = _nfc(tok).lower()
        nxt_low = _nfc(nxt).lower() if nxt else ""

        # Check next token initial breathing if vowel
        nxt_debr = (
            syllabify.debreath(characters.strip_accents(nxt_low)) if nxt_low else ""
        )
        nxt_starts_rough = nxt_debr.startswith("h")
        nxt_bare0 = (
            characters.strip_accents(characters.strip_breathing(nxt_low[:1]))
            if nxt_low
            else ""
        )
        nxt_is_vowel = nxt_bare0 in {"α", "ε", "η", "ι", "ο", "υ", "ω"}

        cur = tok
        if low in {"οὐ", "οὐκ", "οὐχ"}:
            if not nxt or nxt in _PUNCT_CLOSE:
                cur = "οὔ" if tok[0].islower() else "Οὔ"
            elif nxt_is_vowel:
                cur = (
                    ("οὐχ" if nxt_starts_rough else "οὐκ")
                    if tok[0].islower()
                    else ("Οὐχ" if nxt_starts_rough else "Οὐκ")
                )
            else:
                cur = "οὐ" if tok[0].islower() else "Οὐ"
        elif low in {"ἐκ", "ἐξ"} and nxt_is_vowel:
            cur = "ἐξ" if tok[0].islower() else "Ἐξ"
        elif low == "ἐξ" and nxt and not nxt_is_vowel and nxt not in _PUNCT_CLOSE:
            cur = "ἐκ" if tok[0].islower() else "Ἐκ"
        elif _strip_diacritics_keep_base(tok).endswith(
            ("ουσι", "ασι", "ωσι", "ειπε", "ελεγε", "εστι", "εσι")
        ) and (not nxt or nxt in _PUNCT_CLOSE or nxt_is_vowel):
            cur = tok + "ν"

        # Oxytone acute -> grave before non-enclitic word (matches SBLGNT orthography)
        if nxt and nxt not in _PUNCT_CLOSE and nxt_low not in _ENCLITIC_LOWER:
            try:
                if accentuation.get_accent_type(cur) == accentuation.OXYTONE:
                    nfd = unicodedata.normalize("NFD", cur)
                    idx_a = nfd.rfind("\u0301")
                    if idx_a >= 0:
                        cur = _nfc(nfd[:idx_a] + "\u0300" + nfd[idx_a + 1 :])
            except Exception:
                pass

        out.append(cur)

    # Render with punctuation attachment (no space before closing punct / after opening)
    rendered: list[str] = []
    for tok in out:
        if not rendered:
            rendered.append(tok)
        elif (
            tok in _PUNCT_CLOSE
            or rendered[-1] in _PUNCT_OPEN
            or rendered[-1].endswith(_SMOOTH_APOSTROPHE)
        ):
            rendered[-1] = rendered[-1] + tok
        else:
            rendered.append(" " + tok)
    return "".join(rendered)


def _guess_gender_from_suffix(lemma: str) -> str | None:
    norm_lem = _nfc(lemma).lower()
    if norm_lem in _IRREGULAR_GENDERS:
        return _IRREGULAR_GENDERS[norm_lem]
    bare = characters.strip_accents(characters.strip_breathing(lemma)).lower()
    if bare.endswith(("ια", "εια", "σις", "τις", "της", "οτης", "υτης", "η")):
        return "F"
    if bare.endswith(("ον", "μα", "ιον", "ειον")):
        return "N"
    if bare.endswith(("ος", "ης", "ας", "ευς", "τηρ", "τωρ")):
        return "M"
    return None


class GreekInflector:
    """Empirical + rule-based Koine Greek paradigm generator and surface analyzer."""

    def __init__(
        self,
        *,
        paradigms: dict[tuple[str, str], str],
        coarse_paradigms: dict[tuple[str, str], str],
        lemma_genders: dict[str, str],
        surface_analyses: dict[str, list[tuple[str, str, float]]],
        bare_surface_analyses: dict[str, list[tuple[str, str, float]]] | None = None,
        known_lemmas: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self._paradigms = paradigms
        self._coarse = coarse_paradigms
        self._genders = lemma_genders
        self._surface_analyses = surface_analyses
        if bare_surface_analyses is not None:
            self._bare_analyses = bare_surface_analyses
        else:
            bare_acc: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
            for surf, entries in surface_analyses.items():
                bk = _bare_greek_key(surf)
                for lem, sig, lp in entries:
                    prev = bare_acc[bk].get((lem, sig))
                    if prev is None or lp > prev:
                        bare_acc[bk][(lem, sig)] = lp
            self._bare_analyses = {
                bk: sorted(
                    ((lem, sig, lp) for (lem, sig), lp in pairs.items()),
                    key=lambda item: (-item[2], item[0]),
                )[:12]
                for bk, pairs in bare_acc.items()
            }
        kl: dict[str, tuple[str, str]] = {}
        for entries in surface_analyses.values():
            for lem, sig, _ in entries:
                pos = sig.split(":")[0] if ":" in sig else sig.split("|")[0]
                bk = _bare_greek_key(lem)
                if bk and bk not in kl:
                    kl[bk] = (_nfc(lem), pos)
        if known_lemmas:
            kl.update(known_lemmas)
        self._known_lemmas = kl
        self._oblique_stems: dict[str, tuple[str, str]] = self._build_oblique_stem_map()
        # "v5" uses the corrected suffix table. "legacy" freezes v1–v4 parses.
        self.engine_generation = "v5"

    def _build_oblique_stem_map(self) -> dict[str, tuple[str, str]]:
        """Extract empirical 3rd-declension oblique stems from attested forms."""
        stems: dict[str, tuple[str, str]] = {}

        def _maybe_add(surf: str, lem: str, sig: str) -> None:
            pos = sig[:2]
            if pos not in {"N-", "A-"} or len(sig) < 10:
                return
            case = sig[7]
            num = sig[8]
            bare_s = _bare_greek_key(surf)
            stem = ""
            if (
                case == "G"
                and num == "S"
                and bare_s.endswith("ος")
                and len(bare_s) >= 4
            ):
                stem = bare_s[:-2]
            elif (
                case == "D"
                and num == "S"
                and bare_s.endswith("ι")
                and not bare_s.endswith(("οι", "αι", "ει"))
                and len(bare_s) >= 3
            ):
                stem = bare_s[:-1]
            elif (
                case == "N"
                and num == "P"
                and bare_s.endswith("ες")
                and len(bare_s) >= 4
            ):
                stem = bare_s[:-2]
            if stem and len(stem) >= 2 and stem not in stems:
                # Only store oblique stems that differ from 1st/2nd-decl stem+ος/α/η
                bare_lem = _bare_greek_key(lem)
                if not bare_lem.endswith(("ος", "ον", "α", "η")):
                    stems[stem] = (_nfc(lem), pos)

        for (lem, sig), surf in self._paradigms.items():
            _maybe_add(surf, lem, sig)
        for surf, entries in self._surface_analyses.items():
            for lem, sig, _lp in entries:
                _maybe_add(surf, lem, sig)
        return stems

    @classmethod
    def build(
        cls,
        *,
        morphgnt_dir: Path,
        exclude_unit_ids: set[str] | None = None,
        ccl_lexicon: CclLexicon | None = None,
        swete_dir: Path | None = None,
        max_parses: int = 12,
    ) -> GreekInflector:
        """Build paradigm and analyzer tables from MorphGNT (+ CCL/Swete LXX)."""
        excluded = set(exclude_unit_ids or ())
        units = load_morphgnt_nt(morphgnt_dir)

        exact_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        coarse_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        gender_counts: dict[str, Counter[str]] = defaultdict(Counter)
        surf_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        known_lemmas: dict[str, tuple[str, str]] = {}
        lemma_freq: Counter[tuple[str, str]] = Counter()

        for unit_id, unit in sorted(units.items()):
            if unit_id in excluded:
                continue
            assert_clean_training_unit(
                unit_id, source_id=unit.source_id, excluded_ids=excluded
            )
            for tok in unit.tokens:
                surf = _normalize_polytonic_for_match(tok.surface)
                lemma = _nfc(tok.lemma)
                sig = tok.morph.signature()
                exact_counts[(lemma, sig)][surf] += 1
                lemma_freq[(lemma, tok.morph.pos)] += 1

                # Relaxed signature dropping degree (and gender if V/RA/RP)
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

        for (lem, pos), _ in lemma_freq.most_common():
            bk = _bare_greek_key(lem)
            if bk and bk not in known_lemmas:
                known_lemmas[bk] = (lem, pos)

        paradigms = {k: cnt.most_common(1)[0][0] for k, cnt in exact_counts.items()}
        coarse_paradigms = {
            k: cnt.most_common(1)[0][0] for k, cnt in coarse_counts.items()
        }
        lemma_genders = {
            lemma: cnt.most_common(1)[0][0] for lemma, cnt in gender_counts.items()
        }

        if ccl_lexicon is not None:
            for entries in ccl_lexicon._loanwords.values():
                for e in entries:
                    lem = _nfc(e.greek_lemma)
                    bk = _bare_greek_key(lem)
                    if bk and bk not in known_lemmas:
                        known_lemmas[bk] = (lem, e.greek_pos)
            for lem, gnd in ccl_lexicon._greek_genders.items():
                nlem = _nfc(lem)
                if nlem not in lemma_genders:
                    lemma_genders[nlem] = gnd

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

        if swete_dir is not None and swete_dir.is_dir():
            data_dir = (
                swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
            )
            swete_word_counts: Counter[str] = Counter()
            for p in sorted(data_dir.glob("*.txt")):
                parsed = parse_swete_file(p.read_text(encoding="utf-8"))
                for words in parsed.values():
                    for w in words:
                        if w and not w.isupper() and any(ch.isalpha() for ch in w):
                            swete_word_counts[w] += 1

            base_inf = cls(
                paradigms=paradigms,
                coarse_paradigms=coarse_paradigms,
                lemma_genders=lemma_genders,
                surface_analyses=surface_analyses,
                bare_surface_analyses=bare_surface_analyses,
                known_lemmas=known_lemmas,
            )
            sw_exact: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            sw_coarse: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            for word, cnt in swete_word_counts.items():
                if cnt < 3 or any(ch.isascii() and ch.isalnum() for ch in word):
                    continue
                parses = base_inf.analyze_surface(word)
                lem, mf, lp = parses[0]
                # Require attested/known-lemma parses (reject OOV synthesis at <= -3.5)
                if mf.pos not in {"N-", "A-", "V-"} or lp <= -3.5:
                    continue
                surf = _normalize_polytonic_for_match(word)
                sig = mf.signature()
                c_sig = "|".join(
                    [
                        mf.pos,
                        mf.person or "-",
                        mf.tense or "-",
                        mf.voice or "-",
                        mf.mood or "-",
                        mf.case or "-",
                        mf.number or "-",
                        mf.gender or "-" if mf.pos != "V-" else "-",
                    ]
                )
                if mf.case != "D" and lp >= -2.6:
                    sw_exact[(lem, sig)][surf] += cnt
                    sw_coarse[(lem, c_sig)][surf] += cnt
                if surf not in surface_analyses:
                    surf_counts[surf][(lem, sig)] += cnt

            for k, cnt in sw_exact.items():
                if k not in paradigms and sum(cnt.values()) >= 3:
                    paradigms[k] = cnt.most_common(1)[0][0]
            for k, cnt in sw_coarse.items():
                if k not in coarse_paradigms and sum(cnt.values()) >= 3:
                    coarse_paradigms[k] = cnt.most_common(1)[0][0]
            for surf, cnt in surf_counts.items():
                if surf not in surface_analyses:
                    tot = max(sum(cnt.values()), 1)
                    surface_analyses[surf] = [
                        (lem, sig, round(math.log((c + 0.1) / (tot + 0.5)), 4))
                        for (lem, sig), c in cnt.most_common(max_parses)
                    ]
                    bk = _bare_greek_key(surf)
                    if bk not in bare_surface_analyses:
                        bare_surface_analyses[bk] = surface_analyses[surf]

        return cls(
            paradigms=paradigms,
            coarse_paradigms=coarse_paradigms,
            lemma_genders=lemma_genders,
            surface_analyses=surface_analyses,
            bare_surface_analyses=bare_surface_analyses,
            known_lemmas=known_lemmas,
        )

    @classmethod
    def build_multi_parse_index_from_morphgnt(
        cls,
        *,
        morphgnt_dir: Path,
        include_unit_ids: Collection[str] | None = None,
        exclude_unit_ids: Collection[str] | None = None,
        max_parses: int = 12,
        ccl_lexicon: CclLexicon | None = None,
    ) -> GreekInflector:
        """Build a multi-parse surface analyzer strictly from clean MorphGNT units.

        Validates every included unit through ``assert_clean_training_unit`` so
        excluded split or witness IDs can never leak into the index.
        """
        excluded = set(exclude_unit_ids or ())
        included = set(include_unit_ids) if include_unit_ids is not None else None
        if included is not None:
            for uid in sorted(included):
                assert_clean_training_unit(uid, excluded_ids=excluded)
        units = load_morphgnt_nt(morphgnt_dir)
        effective_excluded = set(excluded)
        if included is not None:
            effective_excluded |= set(units.keys()) - included
        return cls.build(
            morphgnt_dir=morphgnt_dir,
            exclude_unit_ids=effective_excluded,
            ccl_lexicon=ccl_lexicon,
            max_parses=max_parses,
        )

    def save_multi_analyzer_json(self, path: Path) -> Path:
        """Serialize full multi-parse analyzer tables to a compact JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "schema_version": "1",
            "engine_generation": self.engine_generation,
            "surface_analyses": {
                surf: [[lem, sig, round(lp, 4)] for lem, sig, lp in entries]
                for surf, entries in sorted(self._surface_analyses.items())
                if entries
            },
            "known_lemmas": {
                bk: [lem, pos] for bk, (lem, pos) in sorted(self._known_lemmas.items())
            },
            "genders": dict(sorted(self._genders.items())),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_multi_analyzer_json(cls, path: Path) -> GreekInflector:
        """Load multi-parse analyzer tables saved by ``save_multi_analyzer_json``."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        surface_analyses: dict[str, list[tuple[str, str, float]]] = {}
        for surf, rows in raw.get("surface_analyses", {}).items():
            surface_analyses[str(surf)] = [
                (str(r[0]), str(r[1]), float(r[2])) for r in rows
            ]
        known_lemmas: dict[str, tuple[str, str]] = {
            str(bk): (str(pair[0]), str(pair[1]))
            for bk, pair in raw.get("known_lemmas", {}).items()
        }
        genders: dict[str, str] = {
            str(k): str(v) for k, v in raw.get("genders", {}).items()
        }
        inf = cls(
            paradigms={},
            coarse_paradigms={},
            lemma_genders=genders,
            surface_analyses=surface_analyses,
            known_lemmas=known_lemmas,
        )
        gen = raw.get("engine_generation")
        if gen in {"legacy", "v5"}:
            inf.engine_generation = str(gen)
        return inf

    def lemma_gender(self, lemma: str) -> str | None:
        """Return attested grammatical gender ('M'/'F'/'N') or morphological guess."""
        norm = _nfc(lemma)
        if norm in self._genders:
            return self._genders[norm]
        return _guess_gender_from_suffix(norm)

    def _known_contract_osin_parses(
        self, cand_stems: list[str]
    ) -> list[tuple[str, str, float]]:
        """Known-lemma readings of ambiguous third-plural omega-si verb forms.

        Alpha-contract present is both indicative and subjunctive. Epsilon-,
        omicron-contract, and thematic -ω forms are subjunctive only. Every
        matching known lemma is kept.
        """
        out: list[tuple[str, str, float]] = []
        seen: set[tuple[str, str]] = set()
        for cs in cand_stems:
            for ending, moods in (
                ("αω", ("I", "S")),
                ("εω", ("S",)),
                ("οω", ("S",)),
                ("ω", ("S",)),
            ):
                hit = self._known_lemmas.get(cs + ending)
                if hit is None or hit[1] != "V-":
                    continue
                for mood in moods:
                    sig = f"V-:3PA{mood}-P--"
                    key = (hit[0], sig)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append((hit[0], sig, -2.5 if mood == "I" else -2.58))
        return out

    def _expand_alpha_contract_osin(
        self,
        surface: str,
        parses: list[tuple[str, GreekMorphFeatures, float]],
    ) -> list[tuple[str, GreekMorphFeatures, float]]:
        """Add the other present mood for attested alpha-contract omega-si forms."""
        if self.engine_generation == "legacy":
            return parses
        bare = _bare_greek_key(surface)
        if not bare.endswith(("ωσιν", "ωσι")) or bare.endswith(("ουσιν", "ουσι")):
            return parses
        extra: list[tuple[str, GreekMorphFeatures, float]] = []
        seen = {(lem, mf.signature()) for lem, mf, _lp in parses}
        for lem, mf, lp in parses:
            if (
                mf.pos != "V-"
                or mf.tense != "P"
                or mf.voice != "A"
                or mf.person != "3"
                or mf.number != "P"
                or mf.mood not in {"I", "S"}
                or not _bare_greek_key(lem).endswith("αω")
            ):
                continue
            other = "S" if mf.mood == "I" else "I"
            alt = mf.model_copy(update={"mood": other})
            key = (lem, alt.signature())
            if key in seen:
                continue
            seen.add(key)
            extra.append((lem, alt, round(lp - 0.2, 4)))
        return [*parses, *extra]

    def _third_decl_nom_candidates(self, stem: str) -> list[str]:
        """Generate candidate bare nominative stems for 3rd-declension obliqua."""
        cands: list[str] = []
        if len(stem) < 2:
            return cands
        if stem.endswith("εν"):
            cands.append(stem[:-2] + "ην")
        if stem.endswith("ον"):
            cands.append(stem[:-2] + "ων")
        if stem.endswith("ερ"):
            cands.append(stem[:-2] + "ηρ")
        if stem.endswith("ορ"):
            cands.append(stem[:-2] + "ωρ")
        if stem.endswith("ρ"):
            cands.append(stem[:-1] + "ηρ")
        if stem.endswith("ατ"):
            base = stem[:-2]
            cands.extend((base + "α", base + "αρ", base + "ας", base + "ωρ"))
        if stem.endswith("οντ"):
            cands.append(stem[:-3] + "ων")
        if stem.endswith("αντ"):
            cands.append(stem[:-3] + "ας")
        if stem.endswith("εντ"):
            cands.append(stem[:-3] + "εις")
        if stem.endswith("υντ"):
            cands.append(stem[:-3] + "υς")
        if stem.endswith(("τ", "δ", "θ")):
            cands.append(stem[:-1] + "ς")
        if stem.endswith("κτ"):
            cands.append(stem[:-2] + "ξ")
        if stem.endswith(("κ", "γ", "χ")):
            cands.append(stem[:-1] + "ξ")
        if stem.endswith(("π", "β", "φ")):
            cands.append(stem[:-1] + "ψ")
        return cands

    def _stem_suffix_parse_legacy(
        self, bare: str, orig_norm: str, *, verb_only: bool = False
    ) -> list[tuple[str, str, float]]:
        """Frozen legacy (v1-v4) first-match suffix analyzer."""
        for suf, nom_ends, sig, allow_oov in _VERB_SUFFIX_RULES_LEGACY:
            if not bare.endswith(suf):
                continue
            stem = bare[: -len(suf)]
            if len(stem) < 2:
                continue
            cand_stems = [stem]
            if len(stem) >= 4 and stem.startswith("ε"):
                cand_stems.append(stem[1:])
            if suf.startswith(("μεν", "ημεν")):
                extra_stems: list[str] = []
                for base_s in list(cand_stems):
                    if (
                        len(base_s) >= 5
                        and base_s[1] == "ε"
                        and (
                            base_s[0] == base_s[2]
                            or (base_s[0], base_s[2])
                            in {("τ", "θ"), ("θ", "θ"), ("π", "φ"), ("κ", "χ")}
                        )
                    ):
                        extra_stems.append(base_s[2:])
                for bs in extra_stems:
                    if bs not in cand_stems:
                        cand_stems.append(bs)
                deassim: list[str] = []
                for bs in cand_stems:
                    if bs.endswith("μ"):
                        for repl in ("πτ", "π", "β", "φ"):
                            deassim.append(bs[:-1] + repl)
                    elif bs.endswith("γ"):
                        for repl in ("ζ", "γ", "κ", "χ"):
                            deassim.append(bs[:-1] + repl)
                    elif bs.endswith("σ"):
                        for repl in ("ζ", "δ", "τ", "θ"):
                            deassim.append(bs[:-1] + repl)
                for ds in deassim:
                    if ds not in cand_stems:
                        cand_stems.append(ds)
            for cs in cand_stems:
                for ne in nom_ends:
                    hit = self._known_lemmas.get(cs + ne)
                    if hit is not None and hit[1] == "V-":
                        return [(hit[0], sig, -2.2 if allow_oov else -2.7)]
            if allow_oov and len(stem) >= 3:
                base_stem = (
                    stem[1:] if (len(stem) >= 4 and stem.startswith("ε")) else stem
                )
                synth = _apply_recessive_with_breathing(
                    base_stem + nom_ends[0], orig_norm
                )
                return [(synth, sig, -3.6)]

        if verb_only:
            return []

        for suf, nom_ends, sig, allow_oov in _NOUN_SUFFIX_RULES_LEGACY:
            if not bare.endswith(suf):
                continue
            stem = bare[: -len(suf)]
            if len(stem) < (1 if not allow_oov else 2):
                continue
            for ne in nom_ends:
                hit = self._known_lemmas.get(stem + ne)
                if hit is not None and hit[1] in {"N-", "A-"}:
                    adj_sig = hit[1] + sig[2:] if ":" in sig else sig
                    if hit[1] == "N-":
                        gnd = self._genders.get(hit[0]) or _guess_gender_from_suffix(
                            hit[0]
                        )
                        if gnd:
                            adj_sig = (
                                self.parse_signature(adj_sig)
                                .model_copy(update={"gender": gnd})
                                .signature()
                            )
                    return [(hit[0], adj_sig, -2.1 if allow_oov else -2.7)]
            if allow_oov and len(stem) >= 3:
                synth = _apply_recessive_with_breathing(stem + nom_ends[0], orig_norm)
                return [(synth, sig, -3.6)]
        return []

    def _stem_suffix_parse(
        self, bare: str, orig_norm: str, *, verb_only: bool = False
    ) -> list[tuple[str, str, float]]:
        """Analyze an OOV surface by stripping regular Koine inflectional suffixes."""
        if self.engine_generation == "legacy":
            return self._stem_suffix_parse_legacy(bare, orig_norm, verb_only=verb_only)

        is_poly = _has_polytonic_marks(orig_norm)
        ends_isub1 = _ends_with_iota_sub(orig_norm, 1) if is_poly else False
        ends_isub2 = _ends_with_iota_sub(orig_norm, 2) if is_poly else False
        starts_isub = _starts_with_iota_sub(orig_norm) if is_poly else False

        known_hits: dict[tuple[str, str], float] = {}
        oov_synth: list[tuple[str, str, float]] = []

        def _record(lem: str, sig: str, score: float) -> None:
            key = (lem, sig)
            prev = known_hits.get(key)
            if prev is None or score > prev:
                known_hits[key] = score

        # 1. Collect all matching known-lemma verb suffix parses
        for suf, nom_ends, sig, allow_oov in _VERB_SUFFIX_RULES:
            if not bare.endswith(suf):
                continue
            stem = bare[: -len(suf)]
            if len(stem) < 2:
                continue
            # Greek verbs in -αιω/-ειω/-οιω never form passive -αιθησεται
            # (e.g. καίω -> καυθήσεται, never καιθήσεται).
            if suf.startswith(("θη", "θω", "θε")) and stem.endswith(("αι", "ει", "οι")):
                continue

            person = sig[3]
            tense = sig[4]
            voice = sig[5]
            mood = sig[6]
            number = sig[8]

            # Polytonic iota-subscript guards disambiguate subjunctive vs indicative
            if is_poly:
                if (
                    mood == "S"
                    and number == "S"
                    and person in {"2", "3"}
                    and suf.endswith(("η", "ης"))
                ):
                    need_isub = ends_isub1 if suf.endswith("η") else ends_isub2
                    if not need_isub:
                        continue
                elif suf == "θηση" and not ends_isub1:
                    continue
                elif (
                    tense == "A"
                    and voice == "P"
                    and mood == "I"
                    and number == "S"
                    and person in {"2", "3"}
                    and suf.endswith(("θη", "θης"))
                ):
                    has_isub = ends_isub1 if suf.endswith("η") else ends_isub2
                    if has_isub:
                        continue
                elif suf == "ω" and ends_isub1:
                    continue

            may_aug = tense in {"A", "I"} and mood == "I"
            may_redup = tense == "X" or suf.startswith(("μεν", "ημεν"))

            # Build (candidate_stem, penalty, was_augmented_or_redup)
            cand_stems: list[tuple[str, float, bool]] = [(stem, 0.0, False)]
            seen_stems: set[str] = {stem}

            def _add_stem(
                s: str,
                pen: float,
                transformed: bool,
                *,
                _seen: set[str] = seen_stems,
                _cands: list[tuple[str, float, bool]] = cand_stems,
            ) -> None:
                if len(s) >= 2 and s not in _seen:
                    _seen.add(s)
                    _cands.append((s, pen, transformed))

            if may_aug or may_redup:
                if stem.startswith("ε") and len(stem) >= 3:
                    _add_stem(stem[1:], 0.02 if may_aug else 0.04, True)
                elif stem.startswith("ε") and len(stem) == 2:
                    _add_stem(stem[1:], 0.03, True)
                # Internal preverb + syllabic augment (μετεσχημάτισα -> μετασχηματίζω)
                for aug_p, base_p in (
                    ("προσε", "προσ"),
                    ("περιε", "περι"),
                    ("υπερε", "υπερ"),
                    ("συνε", "συν"),
                    ("εισε", "εισ"),
                    ("κατε", "κατα"),
                    ("παρε", "παρα"),
                    ("μετε", "μετα"),
                    ("επε", "επι"),
                    ("απε", "απο"),
                    ("ανε", "ανα"),
                    ("διε", "δια"),
                    ("υπε", "υπο"),
                    ("εξε", "εκ"),
                    ("ενε", "εν"),
                    ("προε", "προ"),
                ):
                    if stem.startswith(aug_p) and len(stem) > len(aug_p) + 1:
                        _add_stem(base_p + stem[len(aug_p) :], 0.02, True)
                        break
                # Temporal augment de-augmentation (η->α/ε/αι/ει, ω->ο/οι, ει->ε)
                if stem.startswith("ηυ") and len(stem) >= 3:
                    _add_stem("αυ" + stem[2:], 0.04, True)
                    _add_stem("ευ" + stem[2:], 0.04, True)
                elif stem.startswith("η") and len(stem) >= 2:
                    if starts_isub:
                        _add_stem("αι" + stem[1:], 0.02, True)
                        _add_stem("ει" + stem[1:], 0.02, True)
                        _add_stem("α" + stem[1:], 0.06, True)
                        _add_stem("ε" + stem[1:], 0.06, True)
                    else:
                        _add_stem("α" + stem[1:], 0.03, True)
                        _add_stem("ε" + stem[1:], 0.03, True)
                        _add_stem("αι" + stem[1:], 0.06, True)
                        _add_stem("ει" + stem[1:], 0.06, True)
                elif stem.startswith("ω") and len(stem) >= 2:
                    if starts_isub:
                        _add_stem("οι" + stem[1:], 0.02, True)
                        _add_stem("ο" + stem[1:], 0.06, True)
                    else:
                        _add_stem("ο" + stem[1:], 0.03, True)
                        _add_stem("οι" + stem[1:], 0.06, True)
                elif stem.startswith("ει") and len(stem) >= 3:
                    _add_stem("ε" + stem[2:], 0.05, True)

            if may_redup:
                for base_s, pen, _tr in list(cand_stems):
                    if (
                        len(base_s) >= 4
                        and base_s[1] == "ε"
                        and (
                            base_s[0] == base_s[2]
                            or (base_s[0], base_s[2])
                            in {("τ", "θ"), ("θ", "θ"), ("π", "φ"), ("κ", "χ")}
                        )
                    ):
                        _add_stem(base_s[2:], pen + 0.02, True)

            # Passive stem de-assimilation before θ
            if suf.startswith(("θη", "θω", "θε")):
                for bs, pen, tr in list(cand_stems):
                    if bs.endswith("σ") and len(bs) >= 4:
                        for repl in ("θ", "ζ", "δ", "τ", "σσ", ""):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                        if bs.endswith("πλησ"):
                            _add_stem(bs[:-4] + "πιμπλημ", pen + 0.02, tr)
                    elif bs.endswith("χ") and len(bs) >= 3:
                        for repl in ("κ", "γ", "σσ", "ττ"):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                    elif bs.endswith("φ") and len(bs) >= 3:
                        for repl in ("π", "β", "πτ"):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                    elif bs.endswith("αν") and len(bs) >= 4:
                        _add_stem(bs[:-2] + "αιν", pen + 0.04, tr)

            # Perfect active stem de-assimilation before κ
            if suf.startswith(("κα", "κε", "κω", "κο", "κυ")):
                for bs, pen, tr in list(cand_stems):
                    if bs.endswith(("ι", "υ")) and len(bs) >= 3:
                        _add_stem(bs + "ν", pen + 0.04, tr)
                    if bs.endswith(("α", "ι")) and len(bs) >= 3:
                        _add_stem(bs + "ζ", pen + 0.05, tr)

            # Middle/passive participle stem de-assimilation before μ
            if suf.startswith(("μεν", "ημεν")):
                for bs, pen, tr in list(cand_stems):
                    if bs.endswith("μ"):
                        for repl in ("πτ", "π", "β", "φ"):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                    elif bs.endswith("γ"):
                        for repl in ("ζ", "γ", "κ", "χ"):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                    elif bs.endswith("σ"):
                        for repl in ("ζ", "δ", "τ", "θ", ""):
                            _add_stem(bs[:-1] + repl, pen + 0.04, tr)
                        if bs.endswith("πλησ"):
                            _add_stem(bs[:-4] + "πιμπλημ", pen + 0.02, tr)

            if suf in {"ωσιν", "ωσι"} and not bare.endswith(
                ("ουσιν", "ουσι", "ασιν", "ασι")
            ):
                for lem, msig, mlp in self._known_contract_osin_parses(
                    [s for s, _p, _tr in cand_stems]
                ):
                    _record(lem, msig, mlp)
                continue

            base_score = -2.85 + min(len(suf), 8) * 0.08
            for cs, pen, tr in cand_stems:
                # Imperfect indicative -ον / -ε requires an augment so unaugmented
                # nouns/adjectives/imperatives are not misparsed as past verbs.
                if suf in {"ον", "ε"} and tense == "I" and not tr:
                    continue
                for ne in nom_ends:
                    hit = self._known_lemmas.get(cs + ne)
                    if hit is not None and hit[1] == "V-":
                        eff_sig = sig
                        if suf.startswith("μεν") and tr and sig[4] == "P":
                            # Reduplicated -μενος stem -> perfect passive/middle
                            _record(
                                hit[0],
                                f"{sig[:4]}X{sig[5:]}",
                                base_score - pen + 0.02,
                            )
                        _record(hit[0], eff_sig, base_score - pen)
                if cs.endswith("πιμπλημ"):
                    hit_mi = self._known_lemmas.get(cs + "ι")
                    if hit_mi is not None and hit_mi[1] == "V-":
                        if suf.startswith("μεν") and tr and sig[4] == "P":
                            _record(
                                hit_mi[0],
                                f"{sig[:4]}X{sig[5:]}",
                                base_score - pen + 0.06,
                            )
                        _record(hit_mi[0], sig, base_score - pen + 0.04)

            if allow_oov and len(stem) >= 3 and not oov_synth:
                base_stem = (
                    stem[1:] if (len(stem) >= 4 and stem.startswith("ε")) else stem
                )
                synth = _apply_recessive_with_breathing(
                    base_stem + nom_ends[0], orig_norm
                )
                oov_synth.append((synth, sig, -3.6))

        # 2. Collect all matching known-lemma noun & adjective suffix parses
        if not verb_only:
            third_decl_sufs = {
                "ος",
                "ι",
                "α",
                "ες",
                "ων",
                "ας",
                "σι",
                "σιν",
                "ει",
                "εως",
                "εων",
                "εις",
            }
            for suf, nom_ends, sig, allow_oov in _NOUN_SUFFIX_RULES:
                if not bare.endswith(suf):
                    continue
                stem = bare[: -len(suf)]
                if len(stem) < (1 if not allow_oov else 2):
                    continue

                case = sig[7]
                num = sig[8]
                rule_gnd = sig[9]

                # Polytonic iota-subscript guards for -ᾳ / -ῃ / -ῳ vs -α / -η / -ω
                if is_poly:
                    if suf in {"α", "η"} and case == "D" and num == "S":
                        if not ends_isub1:
                            continue
                    elif suf in {"α", "η"} and not (case == "D" and num == "S"):
                        if ends_isub1:
                            continue
                    elif suf == "ω" and case == "D" and num == "S":
                        if not ends_isub1:
                            continue

                base_score = -2.80 + min(len(suf), 6) * 0.08
                if is_poly and ends_isub1 and case == "D" and num == "S":
                    base_score += 0.12

                def _emit_nominal(
                    lem: str,
                    pos: str,
                    ne_tag: str,
                    score: float,
                    *,
                    _suf: str = suf,
                    _sig: str = sig,
                    _case: str = case,
                    _num: str = num,
                    _rule_gnd: str = rule_gnd,
                ) -> None:
                    adj_sig = pos + _sig[2:] if ":" in _sig else _sig
                    if pos == "N-":
                        gnd = self._genders.get(lem) or _guess_gender_from_suffix(lem)
                        if gnd:
                            # Reject impossible gender/ending pairings for nouns
                            if (
                                _suf == "α"
                                and _case == "N"
                                and _num == "S"
                                and gnd == "N"
                            ):
                                return
                            if (
                                _suf == "α"
                                and _num == "P"
                                and _case in {"N", "A"}
                                and gnd != "N"
                            ):
                                return
                            if (
                                _suf == "ον"
                                and _case == "A"
                                and _rule_gnd == "M"
                                and gnd == "N"
                            ):
                                return
                            if _suf == "ον" and _rule_gnd == "N" and gnd != "N":
                                return
                            if (
                                _suf == "ας"
                                and _rule_gnd == "F"
                                and gnd == "M"
                                and ne_tag not in {"ης", "ας"}
                            ):
                                return
                            adj_sig = f"{pos}:{adj_sig[3:9]}{gnd}{adj_sig[10:]}"
                        _record(lem, adj_sig, score)
                        # Neuter nouns in -μα/-α/-ον are always Nom/Acc syncretic
                        if gnd == "N" and _case in {"N", "A"}:
                            alt_c = "A" if _case == "N" else "N"
                            _record(
                                lem,
                                f"{pos}:{adj_sig[3:7]}{alt_c}{adj_sig[8:]}",
                                score - 0.02,
                            )
                    else:
                        # Adjective: keep rule gender plus standard syncretic genders
                        _record(lem, adj_sig, score)
                        if _suf in {"ου", "ω", "οις"} and _rule_gnd == "M":
                            _record(
                                lem,
                                f"{pos}:{adj_sig[3:9]}N{adj_sig[10:]}",
                                score - 0.02,
                            )
                        elif _suf == "ει" and _case == "D" and _num == "S":
                            for alt_g in ("M", "N"):
                                _record(
                                    lem,
                                    f"{pos}:{adj_sig[3:9]}{alt_g}{adj_sig[10:]}",
                                    score - 0.01,
                                )
                        elif _suf == "ων" and _case == "G" and _num == "P":
                            for alt_g in ("F", "N"):
                                _record(
                                    lem,
                                    f"{pos}:{adj_sig[3:9]}{alt_g}{adj_sig[10:]}",
                                    score - 0.02,
                                )

                for ne in nom_ends:
                    hit = self._known_lemmas.get(stem + ne)
                    if hit is not None and hit[1] in {"N-", "A-"}:
                        _emit_nominal(hit[0], hit[1], ne, base_score + 0.04)

                # Empirical & regular 3rd-declension oblique-stem lookup
                if suf in third_decl_sufs and len(stem) >= 2:
                    obl_hit = self._oblique_stems.get(stem)
                    if obl_hit is not None:
                        _emit_nominal(obl_hit[0], obl_hit[1], "3rd", base_score + 0.03)
                    for cand_nom in self._third_decl_nom_candidates(stem):
                        thit = self._known_lemmas.get(cand_nom)
                        if thit is not None and thit[1] in {"N-", "A-"}:
                            _emit_nominal(thit[0], thit[1], "3rd", base_score)

                if allow_oov and len(stem) >= 3 and not oov_synth:
                    synth = _apply_recessive_with_breathing(
                        stem + nom_ends[0], orig_norm
                    )
                    oov_synth.append((synth, sig, -3.6))

        if known_hits:
            ranked = sorted(
                known_hits.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
            )
            return [(lem, sig, round(sc, 4)) for (lem, sig), sc in ranked[:12]]
        if oov_synth:
            return [oov_synth[0]]
        return []

    def _preverb_decompose(
        self, bare: str, orig_norm: str
    ) -> list[tuple[str, str, float]]:
        """Decompose compound Koine verbs across preverb + augment boundaries."""
        known_out: list[tuple[str, str, float]] = []
        synth_out: list[tuple[str, str, float]] = []
        for pref, canon_prev, may_aug in _PREVERB_ANALYSIS_RULES:
            if not bare.startswith(pref):
                continue
            rest = bare[len(pref) :]
            if len(rest) < 3:
                continue
            rest_cands = [f"ε{rest}", rest] if may_aug else [rest]
            matched = False
            for rc in rest_cands:
                for rc_var in (rc, rc[:-1] if rc.endswith(("σιν", "εν")) else ""):
                    if not rc_var:
                        continue
                    hits = self._bare_analyses.get(rc_var)
                    if not hits and rc_var in _ELIDED_BARE_PARSE:
                        eb_lem, eb_sig = _ELIDED_BARE_PARSE[rc_var]
                        hits = [(eb_lem, eb_sig, -2.8)]
                    if not hits:
                        continue
                    for s_lem, s_sig, lp in hits:
                        if not s_sig.startswith("V-:"):
                            continue
                        comp = _compose_preverb_lemma(canon_prev, s_lem)
                        known = self._known_lemmas.get(_bare_greek_key(comp))
                        if known is not None and known[1] == "V-":
                            known_out.append((known[0], s_sig, max(lp - 1.0, -3.5)))
                        else:
                            synth_out.append((comp, s_sig, max(lp - 1.5, -4.0)))
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                rest_orig = (
                    _slice_polytonic_after_bare_prefix(orig_norm, len(pref))
                    if self.engine_generation != "legacy"
                    else rest
                ) or rest
                for s_lem, s_sig, lp in self._stem_suffix_parse(
                    rest, rest_orig, verb_only=True
                ):
                    comp = _compose_preverb_lemma(canon_prev, s_lem)
                    known = self._known_lemmas.get(_bare_greek_key(comp))
                    if known is not None and known[1] == "V-":
                        known_out.append((known[0], s_sig, -2.5))
                    else:
                        synth_out.append((comp, s_sig, max(lp - 0.4, -4.1)))
        if known_out:
            known_out.sort(key=lambda item: -item[2])
            return known_out[:4]
        if synth_out:
            synth_out.sort(key=lambda item: -item[2])
            return synth_out[:2]
        return []

    def analyze_surface(
        self, surface: str
    ) -> list[tuple[str, GreekMorphFeatures, float]]:
        """Return candidate (lemma, GreekMorphFeatures, log_prob) parses."""
        norm = _normalize_polytonic_for_match(surface)
        variants = [norm]
        if norm.endswith(("ν", "νς")) and len(norm) > 3:
            if norm.endswith("σιν") or norm.endswith("εν"):
                variants.append(norm[:-1])
        else:
            if norm.endswith(("σι", "ε")) and len(norm) > 2:
                variants.append(norm + "ν")

        # 1. Exact polytonic surface match
        for cand in variants:
            hits = self._surface_analyses.get(cand)
            if hits:
                return self._expand_alpha_contract_osin(
                    norm,
                    [(lem, self.parse_signature(sig), lp) for lem, sig, lp in hits],
                )

        # 2. Elided prepositions/conjunctions (ἐπ’, δ’, ἀπ’, ...)
        bare = _bare_greek_key(norm)
        if norm in _ELIDED_SURFACE_PARSE:
            lem, sig = _ELIDED_SURFACE_PARSE[norm]
            return [(lem, self.parse_signature(sig), -0.5)]
        if bare in _ELIDED_BARE_PARSE:
            lem, sig = _ELIDED_BARE_PARSE[bare]
            return [(lem, self.parse_signature(sig), -0.8)]

        # 3. Diacritic-stripped exact/all-caps/iota-subscript/diaeresis match
        # When polytonic surface carries a final iota subscript (e.g. καλῇ, κρίνῃ,
        # ἐλεγχθῇ) and missed exact polytonic lookup, prefer polytonic suffix
        # analysis first so a non-iota-subscript bare homograph (καλή) does not
        # shadow the dative/subjunctive reading.
        is_poly = _has_polytonic_marks(norm)
        has_tail_isub = (
            self.engine_generation != "legacy"
            and is_poly
            and (_ends_with_iota_sub(norm, 1) or _ends_with_iota_sub(norm, 2))
        )
        if has_tail_isub and bare.isalpha():
            isub_hits = self._stem_suffix_parse(bare, norm, verb_only=False)
            if isub_hits and isub_hits[0][2] > -3.5:
                return self._expand_alpha_contract_osin(
                    norm,
                    [
                        (lem, self.parse_signature(sig), lp)
                        for lem, sig, lp in isub_hits
                    ],
                )

        bare_vars = [bare]
        if bare.endswith(("σιν", "εν")) and len(bare) > 3:
            bare_vars.append(bare[:-1])
        elif bare.endswith(("σι", "ε")) and len(bare) > 2:
            bare_vars.append(bare + "ν")
        for bc in bare_vars:
            bhits = self._bare_analyses.get(bc)
            if bhits:
                # If the polytonic surface has NO final iota subscript (e.g. ὑμετέρα,
                # καλή, λύω), filter out bare-key homographs whose signature requires
                # a final iota subscript (DSF/DSM/DSN in -ᾳ/-ῃ/-ῳ or 2/3sg subj -ῃ/-ῃς)
                # so regular suffix analysis handles the non-iota-subscript form.
                if (
                    self.engine_generation != "legacy"
                    and is_poly
                    and not has_tail_isub
                    and bare.endswith(("α", "η", "ω", "ης"))
                ):
                    filtered_bhits = []
                    for lem, sig, lp in bhits:
                        mf_b = self.parse_signature(sig)
                        if (
                            mf_b.pos in {"N-", "A-", "RD", "RR", "RI", "RP"}
                            and mf_b.case == "D"
                            and mf_b.number == "S"
                            and bare.endswith(("α", "η", "ω"))
                        ):
                            continue
                        if (
                            mf_b.pos == "V-"
                            and mf_b.mood == "S"
                            and mf_b.number == "S"
                            and mf_b.person in {"2", "3"}
                            and bare.endswith(("η", "ης"))
                        ):
                            continue
                        filtered_bhits.append((lem, sig, lp))
                    if not filtered_bhits:
                        continue
                    bhits = filtered_bhits
                return self._expand_alpha_contract_osin(
                    norm,
                    [
                        (lem, self.parse_signature(sig), round(lp - 0.15, 4))
                        for lem, sig, lp in bhits
                    ],
                )

        # 3b. Exact known dictionary lemma (e.g. `σπείρω`, `τρυγών`) before
        # OOV suffix synthesis so real citation forms are never UNK or misparsed.
        kl_exact = self._known_lemmas.get(bare)
        if kl_exact is not None:
            kl_lem, kl_pos = kl_exact
            if kl_pos == "V-" and bare.endswith("ω"):
                exact_parses = [
                    (
                        kl_lem,
                        GreekMorphFeatures(
                            pos="V-",
                            person="1",
                            tense="P",
                            voice="A",
                            mood="I",
                            number="S",
                        ),
                        -2.0,
                    )
                ]
                if self.engine_generation != "legacy":
                    exact_parses.append(
                        (
                            kl_lem,
                            GreekMorphFeatures(
                                pos="V-",
                                person="1",
                                tense="P",
                                voice="A",
                                mood="S",
                                number="S",
                            ),
                            -2.3,
                        )
                    )
                return exact_parses
            if kl_pos == "V-" and bare.endswith("ομαι"):
                return [
                    (
                        kl_lem,
                        GreekMorphFeatures(
                            pos="V-",
                            person="1",
                            tense="P",
                            voice="M",
                            mood="I",
                            number="S",
                        ),
                        -2.0,
                    )
                ]
            if kl_pos in {"N-", "A-"}:
                kl_gnd = self.lemma_gender(kl_lem) or ("M" if kl_pos == "A-" else None)
                exact_nom = [
                    (
                        kl_lem,
                        GreekMorphFeatures(
                            pos=kl_pos, case="N", number="S", gender=kl_gnd
                        ),
                        -2.0,
                    )
                ]
                if self.engine_generation != "legacy" and kl_gnd == "N":
                    exact_nom.append(
                        (
                            kl_lem,
                            GreekMorphFeatures(
                                pos=kl_pos, case="A", number="S", gender="N"
                            ),
                            -2.1,
                        )
                    )
                return exact_nom

        # 4 & 5. Preverb + augment decomposition and regular Koine suffix stripping
        if self.engine_generation == "legacy":
            if bare.isalpha() and len(bare) >= 6:
                pv_hits = self._preverb_decompose(bare, norm)
                if pv_hits:
                    return [
                        (lem, self.parse_signature(sig), lp) for lem, sig, lp in pv_hits
                    ]
            if bare.isalpha():
                suf_hits = self._stem_suffix_parse(bare, norm, verb_only=False)
                if suf_hits:
                    return self._expand_alpha_contract_osin(
                        norm,
                        [
                            (lem, self.parse_signature(sig), lp)
                            for lem, sig, lp in suf_hits
                        ],
                    )
        elif bare.isalpha():
            suf_hits = self._stem_suffix_parse(bare, norm, verb_only=False)
            pv_hits = self._preverb_decompose(bare, norm) if len(bare) >= 6 else []
            merged: dict[tuple[str, str], float] = {}
            for lem, sig, lp in (*pv_hits, *suf_hits):
                key = (lem, sig)
                prev = merged.get(key)
                if prev is None or lp > prev:
                    merged[key] = lp
            if merged:
                # Prefer known-lemma parses (> -3.5) over OOV synthesis (<= -3.5)
                strong = {k: v for k, v in merged.items() if v > -3.5}
                chosen = strong if strong else merged
                ranked = sorted(
                    chosen.items(),
                    key=lambda item: (-item[1], item[0][0], item[0][1]),
                )[:12]
                return self._expand_alpha_contract_osin(
                    norm,
                    [(lem, self.parse_signature(sig), lp) for (lem, sig), lp in ranked],
                )

        return [(bare, GreekMorphFeatures(pos="UNK"), -5.0)]

    @staticmethod
    def parse_signature(sig: str) -> GreekMorphFeatures:
        """Reconstruct ``GreekMorphFeatures`` from canonical signature string."""
        sep = ":" if ":" in sig else "|"
        parts = sig.split(sep)
        pos = parts[0] if parts else "UNK"
        rest = parts[1] if len(parts) > 1 else "--------"
        return GreekMorphFeatures.from_morphgnt(pos, rest)

    def _lookup_paradigm(self, norm_lem: str, feat: GreekMorphFeatures) -> str | None:
        sig = feat.signature()
        exact = self._paradigms.get((norm_lem, sig))
        if exact is not None:
            return exact
        c_sig = "|".join(
            [
                feat.pos,
                feat.person or "-",
                feat.tense or "-",
                feat.voice or "-",
                feat.mood or "-",
                feat.case or "-",
                feat.number or "-",
                feat.gender or "-" if feat.pos != "V-" else "-",
            ]
        )
        return self._coarse.get((norm_lem, c_sig))

    def inflect(self, lemma: str, target: GreekMorphFeatures) -> str:
        """Inflect ``lemma`` to match ``target`` morphology (empirical -> rules)."""
        norm_lem = _nfc(lemma)

        def _cap(surf: str) -> str:
            if lemma and lemma[0].isupper() and surf and surf[0].isalpha():
                return unicodedata.normalize("NFC", surf[0].upper() + surf[1:])
            return surf

        # Normalize pronoun slots to match MorphGNT (person='-', 1st/2nd gender='-')
        eff_target = target
        if target.pos in {"RP", "RD", "RI", "RR", "RA"}:
            updates: dict[str, str | None] = {}
            if target.person is not None:
                updates["person"] = None
            if norm_lem in {"ἐγώ", "σύ"} and target.gender is not None:
                updates["gender"] = None
            elif norm_lem == "αὐτός" and target.gender is None:
                updates["gender"] = "M"
            if updates:
                eff_target = target.model_copy(update=updates)

        hit = self._lookup_paradigm(norm_lem, eff_target)
        if hit is not None:
            return _cap(hit)

        # Defective οἶδα (MorphGNT Perfect tense='X') and suppletive γινώσκω delegation
        if eff_target.pos == "V-" and norm_lem == "οἶδα":
            if eff_target.tense == "P" and eff_target.mood in {"I", "S", "N", "P"}:
                oid_hit = self._lookup_paradigm(
                    "οἶδα",
                    eff_target.model_copy(update={"tense": "X", "voice": "A"}),
                )
                if oid_hit is not None:
                    return _cap(oid_hit)
            return _cap(self.inflect("γινώσκω", eff_target))

        # Deponent / semi-deponent empirical voice fallback (e.g. ὄψεσθε, εἰσῆλθον)
        if eff_target.pos == "V-":
            alt_voices: tuple[str, ...] = ()
            if eff_target.voice == "A":
                alt_voices = ("M",)
            elif eff_target.voice == "M":
                alt_voices = ("A", "P")
            elif eff_target.voice == "P" and eff_target.mood == "P":
                alt_voices = ("A",)
            for v_alt in alt_voices:
                v_hit = self._lookup_paradigm(
                    norm_lem, eff_target.model_copy(update={"voice": v_alt})
                )
                if v_hit is not None:
                    return _cap(v_hit)

        # Non-indicative aspect fallback (swap Aorist <-> Present across valid voices)
        if eff_target.pos == "V-" and eff_target.mood in {"N", "D", "S"}:
            t_alt = "A" if eff_target.tense == "P" else "P"
            v_orig = eff_target.voice or "A"
            for v_try in (v_orig, "M" if v_orig == "A" else "A", "P"):
                asp_hit = self._lookup_paradigm(
                    norm_lem,
                    eff_target.model_copy(update={"tense": t_alt, "voice": v_try}),
                )
                if asp_hit is not None:
                    return _cap(asp_hit)

        # Fallback for active-only participles (e.g. ζάω, μένω, ἔρχομαι)
        if eff_target.pos == "V-" and eff_target.mood == "P":
            for t_alt, v_alt in (("P", "A"), ("X", "A"), ("A", "A")):
                alt_p = self._lookup_paradigm(
                    norm_lem,
                    eff_target.model_copy(update={"tense": t_alt, "voice": v_alt}),
                )
                if alt_p is not None:
                    return _cap(alt_p)

        # Neuter Nom <-> Acc syncretism
        if eff_target.gender == "N" and eff_target.case in {"N", "A"}:
            alt_case = "A" if eff_target.case == "N" else "N"
            alt_hit = self._lookup_paradigm(
                norm_lem, eff_target.model_copy(update={"case": alt_case})
            )
            if alt_hit is not None:
                return _cap(alt_hit)

        # Rule-based nominal/adjectival/participial/verbal inflection
        if eff_target.pos in {"N-", "A-"}:
            reg = _regular_noun_inflect(
                norm_lem,
                case=eff_target.case or "N",
                number=eff_target.number or "S",
                gender=eff_target.gender or self.lemma_gender(norm_lem),
            )
            if reg is not None:
                return _cap(reg)
            if eff_target.pos == "N-":
                third = self._inflect_third_decl_from_paradigm(
                    norm_lem,
                    case=eff_target.case or "N",
                    number=eff_target.number or "S",
                    gender=eff_target.gender or self.lemma_gender(norm_lem),
                )
                if third is not None:
                    return _cap(third)
        elif eff_target.pos == "V-":
            reg = _regular_verb_inflect(
                norm_lem,
                eff_target,
                v5_ain=self.engine_generation != "legacy",
            )
            if reg is not None:
                return _cap(reg)

        return _cap(norm_lem)

    def _inflect_third_decl_from_paradigm(
        self,
        norm_lem: str,
        *,
        case: str,
        number: str,
        gender: str | None,
    ) -> str | None:
        """Synthesize missing 3rd-declension case from an attested oblique stem."""
        if number == "S" and case == "N":
            return None
        obl_stem: str | None = None
        obl_ref: str | None = None
        for (p_lem, sig), surf in self._paradigms.items():
            if p_lem != norm_lem or not sig.startswith("N-:"):
                continue
            bare_s = _bare_greek_key(surf)
            if sig.endswith("GS" + (gender or "") + "-") or (
                len(sig) >= 9 and sig[7:9] == "GS"
            ):
                if bare_s.endswith("ος") and len(bare_s) >= 4:
                    obl_stem = bare_s[:-2]
                    obl_ref = surf
                    break
            elif len(sig) >= 9 and sig[7:9] == "AS" and bare_s.endswith("α"):
                if len(bare_s) >= 4:
                    obl_stem = bare_s[:-1]
                    obl_ref = surf
            elif (
                obl_stem is None
                and len(sig) >= 9
                and sig[7:9] == "NP"
                and bare_s.endswith("ες")
                and len(bare_s) >= 5
            ):
                obl_stem = bare_s[:-2]
                obl_ref = surf
        if not obl_stem or not obl_ref:
            return None
        is_neut = gender == "N"
        endings: dict[tuple[str, str], str] = {
            ("S", "G"): "ος",
            ("S", "D"): "ι",
            ("P", "G"): "ων",
        }
        if not is_neut:
            endings[("S", "A")] = "α"
            endings[("P", "N")] = "ες"
            endings[("P", "A")] = "ας"
        else:
            endings[("P", "N")] = "α"
            endings[("P", "A")] = "α"
        end = endings.get((number, case))
        if not end:
            return None
        return _apply_persistent_with_breathing(obl_stem + end, obl_ref)

    def all_inflected_forms(
        self,
        lemma: str,
        pos: str | None = None,
        *,
        max_forms: int = 48,
    ) -> list[str]:
        """Return deterministic acute-only NFC inflected surface forms of ``lemma``.

        Combines attested MorphGNT/Swete paradigm forms with regular Koine
        declension/conjugation rules so lexically-constrained decoding can choose
        the contextually right case/number/tense/voice/mood for rare loanwords
        and proper nouns.
        """
        norm_lem = _nfc(lemma).strip()
        if not norm_lem:
            return []
        bare_target = _bare_greek_key(norm_lem)
        is_cap = bool(norm_lem and norm_lem[0].isupper())

        def _norm_acute(w: str) -> str:
            w = w.strip()
            if not w:
                return ""
            nfd = unicodedata.normalize("NFD", w).replace("\u0300", "\u0301")
            out = _nfc(nfd)
            if len(out) > 1 and out.endswith("σ"):
                out = out[:-1] + "ς"
            if is_cap and out and out[0].isalpha():
                out = _nfc(out[0].upper() + out[1:])
            return out

        forms: list[str] = []
        seen: set[str] = set()

        def _add(raw: str) -> None:
            s = _norm_acute(raw)
            if s and s not in seen:
                seen.add(s)
                forms.append(s)
            # Also allow movable-nu variant on 3pl/dat-pl/3sg forms
            bare_s = _bare_greek_key(s)
            if bare_s.endswith(("ουσι", "ασι", "ωσι", "ειπε", "ελεγε", "εστι", "εσι")):
                sn = s + "ν"
                if sn not in seen:
                    seen.add(sn)
                    forms.append(sn)
            elif bare_s.endswith(("ουσιν", "ασιν", "ωσιν", "εσιν")) and len(s) > 4:
                s0 = s[:-1]
                if s0 not in seen:
                    seen.add(s0)
                    forms.append(s0)

        _add(norm_lem)

        # Determine effective coarse Greek POS before scanning empirical tables
        # so proper-noun (NPROP) lookups can filter out plural paradigm forms.
        eff_pos = pos
        if not eff_pos:
            kl = self._known_lemmas.get(bare_target)
            if kl is not None:
                eff_pos = kl[1]
            elif bare_target.endswith(("ω", "ομαι", "μι")):
                eff_pos = "V-"
            else:
                eff_pos = "N-"

        # 1. All attested empirical paradigm forms matching this lemma
        for (p_lem, sig), surf in self._paradigms.items():
            if _bare_greek_key(p_lem) == bare_target:
                if eff_pos == "NPROP" and self.parse_signature(sig).number == "P":
                    continue
                _add(surf)
        for surf, parses in self._surface_analyses.items():
            for p_lem, sig, _lp in parses[:1]:
                if _bare_greek_key(p_lem) == bare_target:
                    if eff_pos == "NPROP" and self.parse_signature(sig).number == "P":
                        continue
                    _add(surf)

        # 2. Synthesize regular Koine paradigm forms
        if eff_pos in {"N-", "A-", "NPROP"}:
            gnd = self.lemma_gender(norm_lem)
            genders = (
                ("M", "F", "N")
                if eff_pos == "A-"
                else (gnd,)
                if gnd
                else ("M", "F", "N")
                if bare_target.endswith("ος")
                else ("M",)
            )
            numbers = ("S",) if eff_pos == "NPROP" else ("S", "P")
            for num in numbers:
                for g in genders:
                    for case in ("N", "G", "D", "A", "V"):
                        inf = self.inflect(
                            norm_lem,
                            GreekMorphFeatures(
                                pos="A-" if eff_pos == "A-" else "N-",
                                case=case,
                                number=num,
                                gender=g,
                            ),
                        )
                        _add(inf)
                        if len(forms) >= max_forms:
                            return forms[:max_forms]
        elif eff_pos == "V-":
            # High-utility Koine verbal forms ordered so finite Indicative +
            # Subjunctive (P/A/F) + Infinitive + Imperative are NEVER truncated
            # by max_forms before participles.
            voices = ("M", "P") if bare_target.endswith("ομαι") else ("A", "M", "P")
            # 1. Infinitives & imperatives (very frequent in sayings)
            for t in ("P", "A"):
                for v in voices:
                    _add(
                        self.inflect(
                            norm_lem,
                            GreekMorphFeatures(pos="V-", tense=t, voice=v, mood="N"),
                        )
                    )
                    for num in ("S", "P"):
                        _add(
                            self.inflect(
                                norm_lem,
                                GreekMorphFeatures(
                                    pos="V-",
                                    person="2",
                                    tense=t,
                                    voice=v,
                                    mood="D",
                                    number=num,
                                ),
                            )
                        )
            # 2. Finite Indicative & Subjunctive (primary voice first, then secondary)
            for v in voices:
                for mood in ("I", "S"):
                    tenses = ("P", "A", "F") if mood == "I" else ("A", "P")
                    for t in tenses:
                        if v == "P" and t == "P" and mood == "S":
                            continue
                        for num in ("S", "P"):
                            for per in ("3", "2", "1"):
                                _add(
                                    self.inflect(
                                        norm_lem,
                                        GreekMorphFeatures(
                                            pos="V-",
                                            person=per,
                                            tense=t,
                                            voice=v,
                                            mood=mood,
                                            number=num,
                                        ),
                                    )
                                )
                                if len(forms) >= max_forms:
                                    return forms[:max_forms]
            # 3. Participles (Masc Nom/Acc/Gen Sg/Pl)
            for t in ("P", "A"):
                for v in voices[:2]:
                    for num in ("S", "P"):
                        for case in ("N", "A", "G"):
                            _add(
                                self.inflect(
                                    norm_lem,
                                    GreekMorphFeatures(
                                        pos="V-",
                                        tense=t,
                                        voice=v,
                                        mood="P",
                                        case=case,
                                        number=num,
                                        gender="M",
                                    ),
                                )
                            )
                            if len(forms) >= max_forms:
                                return forms[:max_forms]
        return forms[:max_forms]

    def save_shards(self, out_dir: Path, *, max_bytes: int = 680_000) -> list[Path]:
        """Serialize compact model tables under ``out_dir``, each file < 1024 KiB."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("greek-paradigms-*.json"):
            old.unlink()
        files: list[Path] = []

        # Shard paradigms cleanly so every JSON stays strictly < max_bytes (< 1024 KiB)
        items = sorted(self._paradigms.items())
        shard: dict[str, dict[str, str]] = defaultdict(dict)
        shard_idx = 0
        est_size = 2
        for (lem, sig), surf in items:
            key_overhead = 0 if lem in shard else len(lem.encode("utf-8")) + 8
            entry_len = (
                key_overhead + len(sig.encode("utf-8")) + len(surf.encode("utf-8")) + 8
            )
            if est_size + entry_len > max_bytes and shard:
                p = out_dir / f"greek-paradigms-{shard_idx}.json"
                p.write_text(
                    json.dumps(shard, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                files.append(p)
                shard = defaultdict(dict)
                shard_idx += 1
                est_size = 2
                entry_len = (
                    len(lem.encode("utf-8"))
                    + len(sig.encode("utf-8"))
                    + len(surf.encode("utf-8"))
                    + 16
                )
            shard[lem][sig] = surf
            est_size += entry_len
        if shard:
            p = out_dir / f"greek-paradigms-{shard_idx}.json"
            p.write_text(
                json.dumps(shard, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            files.append(p)

        meta = {
            "genders": dict(sorted(self._genders.items())),
            "coarse_size": len(self._coarse),
        }
        meta_p = out_dir / "greek-meta.json"
        meta_p.write_text(
            json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        files.append(meta_p)
        return files

    @classmethod
    def load_shards(cls, out_dir: Path) -> GreekInflector:
        """Load empirical paradigm shards without needing MorphGNT downloads."""
        paradigms: dict[tuple[str, str], str] = {}
        coarse: dict[tuple[str, str], str] = {}
        for p in sorted(out_dir.glob("greek-paradigms-*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            for lem, sig_map in data.items():
                for sig, surf in sig_map.items():
                    paradigms[(lem, sig)] = surf
                    pos, _, feat_str = (
                        sig.partition(":") if ":" in sig else sig.partition("|")
                    )
                    if len(feat_str) >= 8:
                        g_ch = feat_str[6] if pos != "V-" else "-"
                        c_sig = f"{pos}|{'|'.join(feat_str[:6])}|{g_ch}"
                        coarse.setdefault((lem, c_sig), surf)
        meta_p = out_dir / "greek-meta.json"
        genders = (
            json.loads(meta_p.read_text(encoding="utf-8")).get("genders", {})
            if meta_p.is_file()
            else {}
        )
        return cls(
            paradigms=paradigms,
            coarse_paradigms=coarse,
            lemma_genders=genders,
            surface_analyses={},
        )
