# SPDX-License-Identifier: Apache-2.0
"""Pure Koine Greek and Coptic-script text normalization utilities."""

from zetodos_thomas.greek.text import (
    ASCII_OCR_RE,
    CONTENT_COPTIC_POS,
    count_greek_negations,
    count_spurious_adjacent_word_repeats,
    count_spurious_phrase_repeats,
    degreekify_coptic,
    format_greek_natural_lower,
    format_greek_natural_text,
    greekify_coptic,
    is_clean_greek_sentence,
    normalize_greek_sentence_casing,
    normalize_greek_target,
    normalize_greek_unit_target,
    strip_greek_to_bare,
)

__all__ = [
    "ASCII_OCR_RE",
    "CONTENT_COPTIC_POS",
    "count_greek_negations",
    "count_spurious_adjacent_word_repeats",
    "count_spurious_phrase_repeats",
    "degreekify_coptic",
    "format_greek_natural_lower",
    "format_greek_natural_text",
    "greekify_coptic",
    "is_clean_greek_sentence",
    "normalize_greek_sentence_casing",
    "normalize_greek_target",
    "normalize_greek_unit_target",
    "strip_greek_to_bare",
]
