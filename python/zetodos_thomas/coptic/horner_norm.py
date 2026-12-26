# SPDX-License-Identifier: Apache-2.0
"""Deterministic Horner Sahidic NT pre-normalizer and contextual training noise.

1. Expands overlined early-Christian nomina sacra BEFORE stripping supralinear
   strokes (so ``ⲓ̅ⲥ̅`` -> ``ⲓⲏⲥⲟⲩⲥ`` with zero false positives on words like
   ``ⲡϫⲟⲉⲓⲥ`` or ``ⲁϫⲓⲥ``).
2. Strips combining strokes, punctuation, and editorial marks cleanly into
   bound-group tokens ready for ``NeuralCopticAnalyzer``.
3. Provides general Horner orthographic noise augmentation for neural analyzer
   training so the analyzer resolves ambiguous Horner spellings (``ⲛⲁⲉⲓ``,
   ``ⲛⲙ``, ``ⲛⲏⲟⲩ``, ``ⲙⲛⲧⲉⲣⲟ``, ``ⲧⲏⲃⲧ``, ``ⲃⲃⲣⲣⲉ``) from sentence context.
"""

from __future__ import annotations

import random
import re
import unicodedata

from zetodos_thomas.ingest.normalize import normalize_coptic

# Strictly supralinear overlines/macrons (NEVER diaeresis \u0308 on `ⲓ̈` like `ⲡⲟⲗⲓ̈ⲥ`!).
_STROKE = r"[\u0304\u0305\ufe24-\ufe26]"
# Order longest-first so compound nomina sacra expand cleanly before shorter ones.
_OVERLINED_NOMINA_SACRA: tuple[tuple[re.Pattern[str], str], ...] = (
    # Jerusalem: ⲑⲓ̅ⲗ̅ⲏ̅ⲙ̅ / ϩⲓ̅ⲗ̅ⲏ̅ⲙ̅ / ⲓ̅ⲗ̅ⲏ̅ⲙ̅
    (
        re.compile(rf"ⲑⲓ{_STROKE}*ⲗ{_STROKE}+ⲏ{_STROKE}*ⲙ{_STROKE}*"),
        "ⲑⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ",
    ),
    (
        re.compile(rf"ϩⲓ{_STROKE}*ⲗ{_STROKE}+ⲏ{_STROKE}*ⲙ{_STROKE}*"),
        "ϩⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ",
    ),
    (
        re.compile(rf"ⲓ{_STROKE}+ⲗ{_STROKE}*ⲏ{_STROKE}*ⲙ{_STROKE}*"),
        "ⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ",
    ),
    # Israel: ⲓ̅ⲏ̅ⲗ̅ / ⲓⲏ̅ⲗ̅
    (
        re.compile(rf"ⲓ{_STROKE}*ⲏ{_STROKE}+ⲗ{_STROKE}*"),
        "ⲓⲥⲣⲁⲏⲗ",
    ),
    (
        re.compile(rf"ⲓ{_STROKE}+ⲏ{_STROKE}*ⲗ{_STROKE}*"),
        "ⲓⲥⲣⲁⲏⲗ",
    ),
    # Cross: ⲥ̅ⲧ̅ⲣ̅ⲟ̅ⲥ̅ / ⲥ̅ⲧ̅ⲟ̅ⲥ̅ / ⲥ̅ⲫ̅ⲟ̅ⲥ̅
    (
        re.compile(rf"ⲥ{_STROKE}+ⲧ{_STROKE}+ⲣ{_STROKE}*ⲟ{_STROKE}*ⲥ{_STROKE}*"),
        "ⲥⲧⲁⲩⲣⲟⲥ",
    ),
    (
        re.compile(rf"ⲥ{_STROKE}+ⲧ{_STROKE}+ⲟ{_STROKE}*ⲥ{_STROKE}*"),
        "ⲥⲧⲁⲩⲣⲟⲥ",
    ),
    # Spirit: ⲡ̅ⲛ̅ⲁ̅ / ⲡⲛ̅ⲁ̅ / ⲡⲛⲁ̅
    (
        re.compile(rf"ⲡ{_STROKE}*ⲛ{_STROKE}+ⲁ{_STROKE}*"),
        "ⲡⲛⲉⲩⲙⲁ",
    ),
    (
        re.compile(rf"ⲡ{_STROKE}+ⲛ{_STROKE}*ⲁ{_STROKE}*"),
        "ⲡⲛⲉⲩⲙⲁ",
    ),
    (
        re.compile(rf"ⲡⲛⲁ{_STROKE}+"),
        "ⲡⲛⲉⲩⲙⲁ",
    ),
    # David: ⲇ̅ⲁ̅ⲇ̅ / ⲇⲁ̅ⲇ̅
    (
        re.compile(rf"ⲇ{_STROKE}*ⲁ{_STROKE}+ⲇ{_STROKE}*"),
        "ⲇⲁⲩⲉⲓⲇ",
    ),
    (
        re.compile(rf"ⲇ{_STROKE}+ⲁ{_STROKE}*ⲇ{_STROKE}+"),
        "ⲇⲁⲩⲉⲓⲇ",
    ),
    # Christ: ⲭ̅ⲥ̅ / ⲭⲥ̅
    (
        re.compile(rf"ⲭ{_STROKE}+ⲥ{_STROKE}*"),
        "ⲭⲣⲓⲥⲧⲟⲥ",
    ),
    (
        re.compile(rf"ⲭⲥ{_STROKE}+"),
        "ⲭⲣⲓⲥⲧⲟⲥ",
    ),
    # Jesus: ⲓ̅ⲥ̅ / ⲓⲥ̅
    (
        re.compile(rf"ⲓ{_STROKE}+ⲥ{_STROKE}*"),
        "ⲓⲏⲥⲟⲩⲥ",
    ),
    (
        re.compile(rf"ⲓⲥ{_STROKE}+"),
        "ⲓⲏⲥⲟⲩⲥ",
    ),
)

_COMBINING_RE = re.compile(r"[\u0300-\u036f\ufe20-\ufe2f\u2cef-\u2cf1\u02be\u02bf]")
_PUNCT_STRIP_RE = re.compile(r"[.,;;·:!?()\[\]«»\"'—\-·•·⳿]+")
_ASCII_LOOKALIKES = str.maketrans(
    {"o": "ⲟ", "O": "ⲟ", "a": "ⲁ", "e": "ⲉ", "c": "ⲥ", "p": "ⲣ", "x": "ⲭ"}
)
_COPTIC_CHAR_RE = re.compile(r"[\u2c80-\u2cff\u03e2-\u03ef]")


def expand_overlined_nomina_sacra(text: str) -> str:
    """Expand overlined Sahidic nomina sacra BEFORE stripping supralinear strokes."""
    low = unicodedata.normalize("NFC", text).lower()
    # Decompose any precomposed diacritics while keeping Coptic base letters intact
    out = low
    for pat, repl in _OVERLINED_NOMINA_SACRA:
        out = pat.sub(repl, out)
    return out


def normalize_horner_bound_group(raw_group: str) -> str:
    """Clean one raw Horner bound group (expanding overlined nomina sacra first)."""
    expanded = expand_overlined_nomina_sacra(raw_group)
    if _COPTIC_CHAR_RE.search(expanded):
        expanded = expanded.translate(_ASCII_LOOKALIKES)
    nfd = unicodedata.normalize("NFD", expanded)
    no_marks = _COMBINING_RE.sub("", nfd)
    nfc = unicodedata.normalize("NFC", no_marks)
    norm = normalize_coptic(nfc)
    norm = _PUNCT_STRIP_RE.sub("", norm).strip()
    # Unambiguous standalone nomina sacra even if a particular Horner witness omitted
    # the overline on `ⲭⲥ` / `ⲡⲉⲭⲥ` / `ⲡⲛⲁ` / `ⲓⲏⲗ` / `ϩⲓⲗⲏⲙ`
    if norm == "ⲭⲥ":
        return "ⲭⲣⲓⲥⲧⲟⲥ"
    if norm == "ⲡⲉⲭⲥ":
        return "ⲡⲉⲭⲣⲓⲥⲧⲟⲥ"
    if norm == "ⲙⲡⲉⲭⲥ":
        return "ⲙⲡⲉⲭⲣⲓⲥⲧⲟⲥ"
    if norm == "ϩⲙⲡⲉⲭⲥ":
        return "ϩⲙⲡⲉⲭⲣⲓⲥⲧⲟⲥ"
    if norm == "ⲉⲡⲉⲭⲥ":
        return "ⲉⲡⲉⲭⲣⲓⲥⲧⲟⲥ"
    if norm == "ⲡⲛⲁ":
        return "ⲡⲛⲉⲩⲙⲁ"
    if norm == "ⲡⲉⲡⲛⲁ":
        return "ⲡⲉⲡⲛⲉⲩⲙⲁ"
    if norm == "ⲓⲏⲗ":
        return "ⲓⲥⲣⲁⲏⲗ"
    if norm.endswith("ⲑⲓⲗⲏⲙ"):
        return norm[:-5] + "ⲑⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ"
    if norm.endswith("ϩⲓⲗⲏⲙ"):
        return norm[:-5] + "ϩⲓⲉⲣⲟⲩⲥⲁⲗⲏⲙ"
    return norm


def extract_horner_bound_groups(original_text: str) -> list[str]:
    """Split a raw Horner verse into cleaned Coptic bound-group strings."""
    groups: list[str] = []
    # Split on whitespace and explicit mid-dots/periods that glue two bound groups
    for raw_tok in re.split(r"[\s·.,;;:!?()\[\]«»\"'—\-]+", original_text.strip()):
        if not raw_tok:
            continue
        cleaned = normalize_horner_bound_group(raw_tok)
        if cleaned and _COPTIC_CHAR_RE.search(cleaned):
            groups.append(cleaned)
    return groups


# General Sahidic -> Horner orthographic surface variations applied stochastically
# ONLY during neural analyzer training so the model learns to normalize Horner
# spelling variations from surrounding sentence context.
_HORNER_SURFACE_NOISE_RULES: tuple[tuple[str, str, float], ...] = (
    ("ⲙⲛⲧⲣⲣⲟ", "ⲙⲛⲧⲉⲣⲟ", 0.50),
    ("ⲙⲛⲧⲣⲣⲱⲟⲩ", "ⲙⲛⲧⲉⲣⲱⲟⲩ", 0.50),
    ("ⲛⲏⲩ", "ⲛⲏⲟⲩ", 0.45),
    ("ⲛⲁⲓ", "ⲛⲁⲉⲓ", 0.35),
    ("ⲡⲁⲓ", "ⲡⲁⲉⲓ", 0.25),
    ("ⲧⲁⲓ", "ⲧⲁⲉⲓ", 0.25),
    ("ⲧⲃⲧ", "ⲧⲏⲃⲧ", 0.50),
    ("ⲛⲙⲙⲁ", "ⲛⲙⲙⲁ", 0.0),
    ("ⲙⲛ", "ⲛⲙ", 0.30),
    ("ⲛⲃⲣⲣⲉ", "ⲃⲃⲣⲣⲉ", 0.50),
    ("ⲡⲁⲣⲁⲓⲧⲉⲓ", "ⲡⲁⲣⲁⲓⲧⲓ", 0.50),
    ("ⲁⲣⲭⲉⲓ", "ⲁⲣⲭⲓ", 0.40),
    ("ⲇⲓⲁⲕⲟⲛⲉⲓ", "ⲇⲓⲁⲕⲟⲛⲓ", 0.40),
    ("ⲉⲡⲓⲑⲩⲙⲉⲓ", "ⲉⲡⲓⲑⲩⲙⲓ", 0.40),
    ("ⲕⲓⲃⲉ", "ⲉⲕⲓⲃⲉ", 0.35),
    ("ⲉⲕⲓⲃⲉ", "ⲕⲓⲃⲉ", 0.35),
    ("ⲣϣⲟⲣⲡ", "ⲉⲣϣⲟⲣⲡ", 0.25),
    ("ⲣϩⲱⲃ", "ⲉⲣϩⲱⲃ", 0.25),
    ("ⲧⲁⲗⲟ", "ⲧⲉⲗⲟ", 0.30),
    ("ⲧⲥⲁⲃⲟ", "ⲧⲥⲉⲃⲟ", 0.30),
    ("ϩⲟⲙⲛⲧ", "ϩⲟⲙⲧ", 0.35),
    ("ⲉⲓⲱ", "ⲉⲓⲱⲉ", 0.25),
)


def apply_horner_noise_to_group(group: str, rng: random.Random) -> str:
    """Apply general Horner/Subakhmimic orthographic noise to one bound group."""
    out = group
    for src, dst, prob in _HORNER_SURFACE_NOISE_RULES:
        if prob > 0.0 and src in out and rng.random() < prob:
            out = out.replace(src, dst)
    # Occasional bare standalone `ⲛ ⲃⲣⲣⲉ` -> `ⲃⲃⲣⲣⲉ`
    if out == "ⲛⲃⲣⲣⲉ" and rng.random() < 0.5:
        out = "ⲃⲃⲣⲣⲉ"
    return out
