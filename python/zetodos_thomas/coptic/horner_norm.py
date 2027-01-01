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
from collections.abc import Sequence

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
    # Cross: ⲥ̅ⲧ̅ⲣ̅ⲟ̅ⲥ̅ / ⲥ̅ⲧ̅ⲟ̅ⲥ̅ / ⲥ̅ⲫ̅ⲟ̅ⲥ̅ / staurogram ⲥⳁⲟⲥ
    (
        re.compile(rf"ⲥ{_STROKE}*ⳁ{_STROKE}*ⲟ{_STROKE}*ⲥ{_STROKE}*"),
        "ⲥⲧⲁⲩⲣⲟⲥ",
    ),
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
_PUNCT_STRIP_RE = re.compile(r"[.,;;·:!?()\[\]<>`«»\"'—\-·•·⳿\u2e00-\u2e7f]+")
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


_INTRA_WORD_WRAPPER_RE = re.compile(r"[\[\]<>⟨⟩()]")


def extract_horner_bound_groups(original_text: str) -> list[str]:
    """Split a raw Coptic passage into cleaned Coptic bound-group strings.

    Strips intra-word diplomatic restoration/abbreviation wrappers (``<...>``,
    ``[...]``, ``⟨...⟩``, ``(...)``) BEFORE token splitting so restored letters
    such as ``ϩⲙⲡⲉⲓⲟⲣⲇⲁⲛ<ⲛ>ⲏⲥ`` or ``ϯⲛⲁⲧ<ⲛ>ⲛⲟⲟⲩ`` stay intact inside their
    bound group rather than shattering into orphan pieces.
    """
    unwrapped = _INTRA_WORD_WRAPPER_RE.sub("", original_text.strip())
    groups: list[str] = []
    # Split on whitespace and explicit mid-dots/periods/editorial delimiters
    for raw_tok in re.split(r"[\s·.,;;:!?`«»\"'—–\-]+", unwrapped):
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
    ("ⲙⲛ", "ⲛⲙ", 0.25),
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
    # Authentic Horner Sahidic `ⲉⲓ -> ⲓ` spelling across common verbal/nominal stems
    ("ⲉⲓⲙⲉ", "ⲓⲙⲉ", 0.35),
    ("ⲉⲓⲣⲉ", "ⲓⲣⲉ", 0.30),
    ("ⲉⲓⲱⲣϩ", "ⲓⲱⲣϩ", 0.40),
    ("ⲉⲓⲛⲉ", "ⲓⲛⲉ", 0.30),
    ("ⲉⲓⲱⲧ", "ⲓⲱⲧ", 0.25),
    ("ⲉⲓⲉⲣⲟ", "ⲓⲉⲣⲟ", 0.30),
)

_HIGH_FUSION_LEADING_POS: frozenset[str] = frozenset(
    {
        "ANEGOPT",
        "ANEGPST",
        "ANEGJUS",
        "ANEGAOR",
        "ANEGCOND",
        "APST",
        "AOPT",
        "ACONJ",
        "ACOND",
        "EXIST",
        "PREP",
        "ART",
        "CREL",
        "CCIRC",
        "CFOC",
        "ACAUS",
    }
)
_PREVERBAL_NEG_FORMS: frozenset[str] = frozenset({"ⲛ", "ⲧⲙ", "ⲙⲡⲣ"})
_MID_CLITIC_POS: frozenset[str] = frozenset({"ART", "PPERS", "PPERO", "EXIST", "FUT"})
_NO_FORWARD_FUSE_LAST_FORMS: frozenset[str] = frozenset(
    {"ⲁⲛ", "ⲁⲩⲱ", "ⲇⲉ", "ⲅⲁⲣ", "ⲙⲉⲛ"}
)
_DEMOTIC_NON_H_RE = re.compile(r"[ϣϥϧϫϭϯ]")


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


def apply_horner_noise_to_sentence(
    groups: list[str],
    morphemes_list: list[tuple[tuple[str, str, str, str | None], ...]],
    rng: random.Random,
    *,
    fuse_prob: float = 0.25,
) -> tuple[list[str], list[tuple[tuple[str, str, str, str | None], ...]]]:
    """Apply Horner surface noise + sentence-level adjacent bound-group fusion.

    Simulates Horner NT's characteristic typography across BOTH target and
    neighboring context groups:
    1. Double-``ⲙ`` negative existential (``ⲙⲛ``/``ⲙⲛⲧ`` -> ``ⲙⲙⲛ``/``ⲙⲙⲛⲧ``).
    2. Sentence-wide fusion of adjacent short bound groups (e.g. ``ϩⲙ`` + ``ⲡⲉⲩϩⲏⲧ``
       -> ``ϩⲙⲡⲉⲩϩⲏⲧ``, ``ⲁ`` + ``ⲛϩⲁⲗⲁⲧⲉ`` -> ``ⲁⲛϩⲁⲗⲁⲧⲉ``, ``ⲛⲛⲉⲩ`` +
       ``ⲡⲓⲥⲧⲉⲩⲉ`` -> ``ⲛⲛⲉⲩⲡⲓⲥⲧⲉⲩⲉ``, ``ⲙⲙⲛⲧⲟⲩ`` + ``ⲛⲟⲩⲛⲉ`` -> ``ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ``)
       with exact concatenated gold morpheme targets.
    """
    noisy_g: list[str] = []
    for g, ms in zip(groups, morphemes_list, strict=True):
        ng = apply_horner_noise_to_group(g, rng)
        # Horner sometimes doubles leading `ⲙ` on negative EXIST (`ⲙⲙⲛ`/`ⲙⲙⲛⲧ*`),
        # while authentic Sahidic (and Thomas/AP/Horner) frequently keeps single `ⲙ`.
        # Keep probability modest (0.20 on `ⲙⲛ*`, 0.35 on possessive `ⲙⲛⲧ*`) so both
        # single-`ⲙ` (`ⲙⲛϭⲟⲙ`) and double-`ⲙ` (`ⲙⲙⲛⲧⲟⲩⲛⲟⲩⲛⲉ`) stay well-covered.
        if (
            ms
            and ms[0][2] == "EXIST"
            and ng.startswith("ⲙⲛ")
            and not ng.startswith("ⲙⲙⲛ")
        ):
            dbl_p = 0.35 if ng.startswith("ⲙⲛⲧ") else 0.20
            if rng.random() < dbl_p:
                ng = "ⲙ" + ng
        noisy_g.append(ng)

    if fuse_prob <= 0.0 or len(noisy_g) < 2:
        return noisy_g, list(morphemes_list)

    fused_g: list[str] = []
    fused_m: list[tuple[tuple[str, str, str, str | None], ...]] = []
    i = 0
    n = len(noisy_g)
    while i < n:
        ms_i = morphemes_list[i]
        leading_pos = ms_i[0][2] if ms_i else ""
        leading_norm = ms_i[0][0] if ms_i else ""
        last_norm = ms_i[-1][0] if ms_i else ""
        last_pos = ms_i[-1][2] if ms_i else ""

        # Clause-final post-verbal `ⲁⲛ/NEG` and discourse conjunctions/particles NEVER
        # forward-fuse onto the next bound group in Sahidic/Horner orthography.
        can_fuse_forward = not (
            (last_pos == "NEG" and last_norm == "ⲁⲛ")
            or last_norm in _NO_FORWARD_FUSE_LAST_FORMS
        )
        is_high_fusion = leading_pos in _HIGH_FUSION_LEADING_POS or (
            leading_pos == "NEG" and leading_norm in _PREVERBAL_NEG_FORMS
        )
        eff_fuse_p = min(0.65, fuse_prob * 2.0) if is_high_fusion else fuse_prob

        # 3-way proclitic fusion (e.g. `ⲙⲙⲛⲧ`+`ⲟⲩ`+`ⲛⲟⲩⲛⲉ`, `ⲁ`+`ⲛ`+`ϩⲁⲗⲁⲧⲉ`,
        # `ϩⲛ`+`ⲧ`+`ⲉⲫⲉⲥⲟⲥ`, `ⲛⲛⲉ`+`ⲧⲛ`+`ⲡⲓⲥⲧⲉⲩⲉ`)
        if (
            can_fuse_forward
            and is_high_fusion
            and i + 2 < n
            and len(noisy_g[i]) <= 6
            and len(noisy_g[i + 1]) <= 5
            and morphemes_list[i + 1]
            and morphemes_list[i + 1][0][2] in _MID_CLITIC_POS
            and len(noisy_g[i]) + len(noisy_g[i + 1]) + len(noisy_g[i + 2]) <= 22
            and rng.random() < min(0.40, fuse_prob * 1.4)
        ):
            fused_g.append(noisy_g[i] + noisy_g[i + 1] + noisy_g[i + 2])
            fused_m.append(
                morphemes_list[i] + morphemes_list[i + 1] + morphemes_list[i + 2]
            )
            i += 3
        elif (
            can_fuse_forward
            and i + 1 < n
            and len(noisy_g[i]) <= 8
            and len(noisy_g[i]) + len(noisy_g[i + 1]) <= 22
            and rng.random() < eff_fuse_p
        ):
            fused_g.append(noisy_g[i] + noisy_g[i + 1])
            fused_m.append(morphemes_list[i] + morphemes_list[i + 1])
            i += 2
        else:
            fused_g.append(noisy_g[i])
            fused_m.append(morphemes_list[i])
            i += 1
    return fused_g, fused_m


def apply_greek_loan_slot_augmentation(
    groups: list[str],
    morphemes_list: list[tuple[tuple[str, str, str, str | None], ...]],
    rng: random.Random,
    *,
    greek_nouns: Sequence[str] = (),
    greek_verbs: Sequence[str] = (),
    greek_nprops: Sequence[str] = (),
    sub_prob: float = 0.25,
) -> tuple[list[str], list[tuple[tuple[str, str, str, str | None], ...]]]:
    """Substitute attested Greek loan slots with clean Koine inventory stems.

    Preserves authentic Coptic morphosyntactic frames (``ⲡ-``, ``ⲧ-``, ``ⲛ-``,
    ``ⲛⲉ-``, ``ϩⲛⲧ-``, ``ⲉⲧ-``, ``ⲉⲩ-``, ``ⲛⲛⲉⲧⲛ-``) while exposing the
    character-level analyzer to the full Koine Greek lexicon (especially
    vowel- and cluster-initial Greek loans and Greek-script proper nouns).
    """
    if sub_prob <= 0.0 or not (greek_nouns or greek_verbs or greek_nprops):
        return list(groups), list(morphemes_list)

    out_g: list[str] = []
    out_m: list[tuple[tuple[str, str, str, str | None], ...]] = []
    for g, ms in zip(groups, morphemes_list, strict=True):
        cur_g = g
        new_ms = list(ms)
        for m_idx, (norm, lem, pos, lang) in enumerate(ms):
            if len(norm) < 4 or norm != lem:
                continue
            # Scriptorium often omits <lang lang="Greek"> on Greek/biblical NPROPs;
            # allow NPROP slots containing strictly Greek-Coptic alphabet characters.
            is_greek_nprop = (
                pos == "NPROP"
                and (lang == "Greek" or lang is None)
                and not _DEMOTIC_NON_H_RE.search(norm)
            )
            if lang != "Greek" and not is_greek_nprop:
                continue
            pool: Sequence[str]
            if pos == "N":
                pool = greek_nouns
            elif pos == "V":
                pool = greek_verbs
            elif pos == "NPROP":
                pool = greek_nprops
            else:
                continue
            if not pool or cur_g.count(norm) != 1 or rng.random() >= sub_prob:
                continue
            repl = pool[rng.randrange(len(pool))]
            if len(cur_g) - len(norm) + len(repl) > 26:
                continue
            cur_g = cur_g.replace(norm, repl, 1)
            new_ms[m_idx] = (repl, repl, pos, "Greek")
        out_g.append(cur_g)
        out_m.append(tuple(new_ms))
    return out_g, out_m
