# SPDX-License-Identifier: Apache-2.0
"""Lightweight original→normalized surface forms for pilot ingest."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
# Diplomatic editorial wrappers: keep letters, drop brackets/angles.
_EDITORIAL_WRAP_RE = re.compile(r"[\[\]⟨⟩<>]")
_COPTIC_MODIFIER_RE = re.compile(r"[\u02be\u02bf\u2cbb\u2cfd\u2013\ufffd]")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace and strip ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def strip_editorial_marks(text: str) -> str:
    """Remove diplomatic uncertainty/restoration wrappers; keep letters.

    Used so normalized matching is not polluted by ``[η]``, ``⟨…⟩``, or
    Horner ``<…>`` restoration notation. Original text keeps the marks.
    """
    return _EDITORIAL_WRAP_RE.sub("", text)


def normalize_coptic(text: str) -> str:
    """NFC + whitespace collapse; strip combining marks/overlines for matching.

    Original display text (with overlines / binders / diaereses) is preserved
    separately. Normalized form is for machine-oriented token comparison only.
    """
    nfd = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    nfc = unicodedata.normalize("NFC", no_marks)
    stripped = strip_editorial_marks(_COPTIC_MODIFIER_RE.sub("", nfc))
    return normalize_whitespace(stripped)


def normalize_greek(text: str) -> str:
    """NFC + whitespace collapse; strip editorial wrappers for matching."""
    nfc = unicodedata.normalize("NFC", text)
    stripped = strip_editorial_marks(nfc)
    return normalize_whitespace(stripped)
