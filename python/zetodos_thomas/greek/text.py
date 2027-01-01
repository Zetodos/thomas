# SPDX-License-Identifier: Apache-2.0
"""Pure Koine Greek and Coptic-script normalization utilities (zero model deps)."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence

from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.schemas.linguistic import CopticMorpheme, GreekUnit

CONTENT_COPTIC_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VBD", "VIMP", "ADV", "NUM"}
)

ASCII_OCR_RE = re.compile(r"[A-Za-z0-9]")
_V6_OCR_GARBAGE_RE = re.compile(
    r"[\u00b2\u00b3\u00b9\u2070\u2074-\u2079•|/\\\x8d\u0080-\u009f]"
)
_GREEK_ELISION_CHARS: frozenset[str] = frozenset({"᾿", "ʼ", "᾽"})
_GREEK_STRIP_RE = re.compile(r'[\[\]<>«»"“”„†‡*]+')
_SMOOTH_APOSTROPHE = "’"
_GREEK_PUNCT_RE = re.compile(r"[.,;;·:!?—\-]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_COPTIC_TO_GREEK_SCRIPT: dict[int, int] = str.maketrans(
    "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱ",
    "αβγδεζηθικλμνξοπρστυφχψω",
)
_GREEK_TO_COPTIC_SCRIPT: dict[int, int] = str.maketrans(
    "αβγδεζηθικλμνξοπρσςτυφχψω",
    "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲥⲧⲩⲫⲭⲯⲱ",
)

_GREEK_NEG_BARE: frozenset[str] = frozenset(
    {
        "μη",
        "μηδε",
        "μηδεισ",
        "μηδεν",
        "μηδενα",
        "μηκετι",
        "μηποτε",
        "μηπω",
        "μηπωσ",
        "μητε",
        "μητι",
        "ου",
        "ουδαμωσ",
        "ουδε",
        "ουδεισ",
        "ουδεμια",
        "ουδεν",
        "ουδενα",
        "ουδενι",
        "ουδενοσ",
        "ουδεποτε",
        "ουκ",
        "ουκετι",
        "ουπω",
        "ουτε",
        "ουχ",
        "ουχι",
    }
)
_ARTICLE_BARE: frozenset[str] = frozenset(
    {
        "αι",
        "η",
        "ο",
        "οι",
        "τα",
        "ταισ",
        "τασ",
        "τη",
        "την",
        "τησ",
        "το",
        "τοισ",
        "τον",
        "του",
        "τουσ",
        "τω",
        "των",
    }
)
_GREEK_UNACCENTED_CLITICS: frozenset[str] = frozenset(
    {
        "ο",
        "η",
        "οι",
        "αι",
        "ει",
        "εν",
        "εισ",
        "εκ",
        "εξ",
        "ωσ",
        "ου",
        "ουκ",
        "ουχ",
        "με",
        "μου",
        "μοι",
        "σε",
        "σου",
        "σοι",
        "τι",
        "τισ",
        "τιν",
        "τινα",
        "τινεσ",
        "τινοσ",
        "τινι",
        "τινων",
        "τισι",
        "τισιν",
        "τινασ",
        "τε",
        "γε",
        "που",
        "πωσ",
        "ποθεν",
        "ποτε",
        "εστι",
        "εστιν",
        "εισι",
        "εισιν",
        "εστε",
        "εσμεν",
        "ειμι",
        "φημι",
        "φησι",
        "φησιν",
        "φασι",
        "φασιν",
        "ποθ",
        "ποτ",
        "αλλ",
    }
)
_GREEK_VOWELS: frozenset[str] = frozenset("αεηιουω")
_GREEK_DIPHTHONGS: frozenset[str] = frozenset(
    {"αι", "ει", "οι", "υι", "αυ", "ευ", "ηυ", "ου"}
)
_OCR_PUNCT_STRIP = '.,;;·:!?()[]«»"—-'
_OCR_DOUBLE_PATTERNS: tuple[str, ...] = ("ιιο", "ιιρ", "ιιτ", "ιιη", "υυ")


def has_greek_ocr_defect(text: str) -> bool:
    """Return True if polytonic Greek contains OCR artifacts (Swete LXX hygiene).

    Flags internal final sigma / glued words, OCR ``ιι``/``υυ`` substitutions,
    missing initial breathing marks on vowels/diphthongs, and missing accents
    on non-clitic words of length >= 5.
    """
    for raw in text.split():
        w = raw.strip(_OCR_PUNCT_STRIP)
        if not w:
            continue
        if "ς" in w[:-1]:
            return True
        nfd = unicodedata.normalize("NFD", w.lower())
        base = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        bare_med = base.replace("ς", "σ").rstrip(_SMOOTH_APOSTROPHE)
        if not bare_med or not bare_med[0].isalpha():
            continue
        if bare_med.startswith("ιι") or any(
            pat in bare_med for pat in _OCR_DOUBLE_PATTERNS
        ):
            return True
        if not w.startswith(_SMOOTH_APOSTROPHE) and bare_med[0] in _GREEK_VOWELS:
            limit = 2 if len(bare_med) >= 2 and bare_med[:2] in _GREEK_DIPHTHONGS else 1
            b_cnt = 0
            has_br = False
            for ch in nfd:
                if unicodedata.category(ch) == "Mn":
                    if ch in ("\u0313", "\u0314") and b_cnt <= limit:
                        has_br = True
                elif ch.isalpha():
                    b_cnt += 1
                    if b_cnt > limit:
                        break
            if not has_br:
                return True
        if (
            len(bare_med) >= 5
            and not w.endswith(_SMOOTH_APOSTROPHE)
            and bare_med not in _GREEK_UNACCENTED_CLITICS
            and not any(ch in ("\u0301", "\u0300", "\u0342") for ch in nfd)
        ):
            return True
    return False


def _is_greek_alpha_char(ch: str) -> bool:
    o = ord(ch)
    return (0x0370 <= o <= 0x03E1) or (0x03F0 <= o <= 0x03FF) or (0x1F00 <= o <= 0x1FFF)


def _strip_bare_medial(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    bare = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    return bare.replace("ς", "σ").strip(".,;;·:!?()[]«»'’\"—-")


def strip_greek_to_bare(text: str) -> str:
    """Strip polytonic diacritics, lowercase, and normalize word-final sigma."""
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    words: list[str] = []
    for raw in stripped.split():
        if len(raw) > 1 and raw.endswith("σ"):
            raw = raw[:-1] + "ς"
        if raw:
            words.append(raw)
    return " ".join(words)


def is_clean_greek_sentence(text: str, *, strict_v6: bool = False) -> bool:
    """Reject OCR lines containing ASCII/digits, ALL-CAPS words, or stray artifacts."""
    if not text or ASCII_OCR_RE.search(text):
        return False
    for w in text.split():
        if len(w) >= 3 and w.isupper():
            return False
    if strict_v6:
        if _V6_OCR_GARBAGE_RE.search(text):
            return False
        for ch in text:
            if (
                ch.isalpha()
                and not _is_greek_alpha_char(ch)
                and ch not in _GREEK_ELISION_CHARS
            ):
                return False
    return True


def normalize_greek_target(text: str) -> str:
    """Normalize Koine Greek to acute-only NFC without editorial brackets."""
    cleaned = text.replace("(", "").replace(")", "")
    cleaned = _GREEK_STRIP_RE.sub(" ", cleaned)
    cleaned = (
        cleaned.replace("\u02bc", _SMOOTH_APOSTROPHE)
        .replace("\u02bd", _SMOOTH_APOSTROPHE)
        .replace("'", _SMOOTH_APOSTROPHE)
        .replace("\u1fbf", _SMOOTH_APOSTROPHE)
    )
    cleaned = _GREEK_PUNCT_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("ῤῥ", "ρρ").replace("ῤ", "ρ")
    nfd = unicodedata.normalize("NFD", cleaned).replace("\u0300", "\u0301")
    nfc = unicodedata.normalize("NFC", nfd)
    tokens: list[str] = []
    for raw in _MULTI_SPACE_RE.split(nfc.strip()):
        if not raw:
            continue
        if len(raw) > 1 and raw.endswith("σ"):
            raw = raw[:-1] + "ς"
        tokens.append(raw)
    return " ".join(tokens)


def normalize_greek_unit_target(unit: GreekUnit) -> str:
    """Extract normalized space-separated Koine Greek surface string from a unit."""
    words: list[str] = []
    for tok in unit.tokens:
        if tok.morph.pos == "X-":
            continue
        raw = tok.normalized or tok.surface
        if not raw:
            continue
        norm = normalize_greek_target(raw)
        if norm:
            words.append(norm)
    return " ".join(words)


def format_greek_natural_text(raw: str) -> str:
    """Format lowercase polytonic Koine Greek preserving graves (NFKC, PhilTa-exact)."""
    cleaned = raw.replace("(", "").replace(")", "")
    cleaned = _GREEK_STRIP_RE.sub(" ", cleaned)
    cleaned = (
        cleaned.replace("\u02bc", _SMOOTH_APOSTROPHE)
        .replace("\u02bd", _SMOOTH_APOSTROPHE)
        .replace("'", _SMOOTH_APOSTROPHE)
        .replace("\u1fbf", _SMOOTH_APOSTROPHE)
        .replace("\u1fbd", _SMOOTH_APOSTROPHE)
    )
    cleaned = _GREEK_PUNCT_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("ῤῥ", "ρρ").replace("ῤ", "ρ")
    nfkc = unicodedata.normalize("NFKC", cleaned).lower()
    words: list[str] = []
    for part in _MULTI_SPACE_RE.split(nfkc.strip()):
        if not part:
            continue
        if len(part) > 1 and part.endswith("σ"):
            part = part[:-1] + "ς"
        words.append(part)
    return " ".join(words)


def format_greek_natural_lower(unit: GreekUnit) -> str:
    """Extract lowercase polytonic Koine Greek preserving graves and elision."""
    words: list[str] = []
    for tok in unit.tokens:
        if tok.morph.pos == "X-":
            continue
        raw = (tok.surface or tok.normalized or "").strip()
        if not raw:
            continue
        part = format_greek_natural_text(raw)
        if part:
            words.append(part)
    return " ".join(words)


def greekify_coptic(text: str) -> str:
    """Map the 24 Greek-derived Coptic letters to bare lowercase Greek (final ς)."""
    translated = text.translate(_COPTIC_TO_GREEK_SCRIPT)
    if " " not in translated:
        if len(translated) > 1 and translated.endswith("σ"):
            return translated[:-1] + "ς"
        return translated
    words: list[str] = []
    for tok in translated.split():
        if len(tok) > 1 and tok.endswith("σ") and not tok.startswith("<"):
            tok = tok[:-1] + "ς"
        words.append(tok)
    return " ".join(words)


def degreekify_coptic(text: str) -> str:
    """Invert ``greekify_coptic`` to Coptic Unicode (preserving Demotic letters)."""
    return text.translate(_GREEK_TO_COPTIC_SCRIPT)


def _is_counted_greek_negation(word: str) -> bool:
    """Return True if ``word`` is a negation, not accented relative ``οὗ``."""
    bare = _strip_bare_medial(word)
    if bare not in _GREEK_NEG_BARE:
        return False
    if bare == "ου" and "\u0342" in unicodedata.normalize("NFD", word):
        return False
    return True


def count_greek_negations(greek_words: Sequence[str]) -> int:
    """Count distinct Greek negation units (collapsing emphatic ``οὐ μή`` to 1)."""
    bare = [_strip_bare_medial(w) for w in greek_words]
    cnt = 0
    i = 0
    while i < len(bare):
        if _is_counted_greek_negation(greek_words[i]):
            cnt += 1
            if (
                bare[i] in {"ου", "ουκ", "ουχ"}
                and i + 1 < len(bare)
                and bare[i + 1] == "μη"
            ):
                i += 2
                continue
        i += 1
    return cnt


def count_spurious_adjacent_word_repeats(
    greek_words: Sequence[str],
    morphemes: Sequence[CopticMorpheme],
) -> int:
    """Count consecutive identical Greek words unsupported by source repeats."""
    if len(greek_words) < 2:
        return 0
    src_has_adj_repeat = False
    non_punct = [
        normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
        for m in morphemes
        if m.pos in CONTENT_COPTIC_POS
    ]
    for i, lem in enumerate(non_punct):
        if len(lem) >= 3 and i + 1 < len(non_punct) and non_punct[i + 1] == lem:
            src_has_adj_repeat = True
            break
    if src_has_adj_repeat:
        return 0
    dup = 0
    for i in range(1, len(greek_words)):
        w_cur = _strip_bare_medial(greek_words[i])
        w_prev = _strip_bare_medial(greek_words[i - 1])
        if len(w_cur) >= 3 and w_cur == w_prev:
            dup += 1
    return dup


def count_spurious_phrase_repeats(
    greek_words: Sequence[str],
    morphemes: Sequence[CopticMorpheme],
) -> int:
    """Count repeated 3-word/4-word phrases exceeding Coptic content multiplicity."""
    if len(greek_words) < 6:
        return 0
    c_counts: dict[str, int] = defaultdict(int)
    c_seq: list[str] = []
    for m in morphemes:
        if m.pos in CONTENT_COPTIC_POS:
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if lem:
                c_counts[lem] += 1
                c_seq.append(lem)
    max_cop_mult = max(c_counts.values(), default=1)
    bare_w = [_strip_bare_medial(w) for w in greek_words]
    tri_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for i in range(len(bare_w) - 2):
        tri = (bare_w[i], bare_w[i + 1], bare_w[i + 2])
        if any(len(tok) >= 4 for tok in tri):
            tri_counts[tri] += 1
    cap = max(max_cop_mult, 1)
    excess = 0
    for cnt in tri_counts.values():
        if cnt > cap and cnt >= 2:
            excess += cnt - cap
    if len(bare_w) >= 8:
        bi_counts: dict[tuple[str, str], int] = defaultdict(int)
        for i in range(len(c_seq) - 1):
            bi_counts[(c_seq[i], c_seq[i + 1])] += 1
        quad_cap = max(max(bi_counts.values(), default=1), 1)
        quad_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
        for i in range(len(bare_w) - 3):
            quad = (bare_w[i], bare_w[i + 1], bare_w[i + 2], bare_w[i + 3])
            if (
                sum(1 for tok in quad if len(tok) >= 4 and tok not in _ARTICLE_BARE)
                >= 2
            ):
                quad_counts[quad] += 1
        for cnt in quad_counts.values():
            if cnt > quad_cap and cnt >= 2:
                excess += cnt - quad_cap
    return excess
