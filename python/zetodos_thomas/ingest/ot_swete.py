# SPDX-License-Identifier: Apache-2.0
"""Ingest SCRIPTORIUM Sahidic OT (.tt with full lemma/POS/morph) and Swete LXX."""

from __future__ import annotations

import html
import math
import re
import unicodedata
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.ingest.holdouts import BlindExclusionPolicy
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.schemas.ids import token_id
from zetodos_thomas.schemas.linguistic import (
    CopticMorpheme,
    CopticUnit,
    GreekMorphFeatures,
    GreekToken,
    GreekUnit,
)
from zetodos_thomas.schemas.source import UnitKind

OT_SOURCE_ID = "scriptorium-sahidic-ot"
SWETE_SOURCE_ID = "swete-lxx"
MAX_TOKEN_RATIO = 4.0

BOOK_TO_SWETE: dict[str, str | tuple[str, ...]] = {
    "Genesis": "01.Genesis.txt",
    "Exodus": "02.Exodus.txt",
    "Leviticus": "03.Leviticus.txt",
    "Numbers": "04.Numeri.txt",
    "Deuteronomy": "05.Deuteronomium.txt",
    "Joshua": "06.Josue.txt",
    "Judges": "08.Judices.txt",
    "Ruth": "10.Ruth.txt",
    "I_Samuel": "11.Regnorum_I.txt",
    "II_Samuel": "12.Regnorum_II.txt",
    "I_Kings": "13.Regnorum_III.txt",
    "II_Kings": "14.Regnorum_IV.txt",
    "I_Chronicles": "15.Paralipomenon_I.txt",
    "II_Chronicles": "16.Paralipomenon_II.txt",
    "Esther": "19.Esther.txt",
    "Job": "32.Job.txt",
    "Psalms": "27.Psalmi.txt",
    "Proverbs": "29.Proverbia.txt",
    "Song_of_Solomon": "31.Canticum.txt",
    "Isaiah": "48.Isaias.txt",
    "Jeremiah": "49.Jeremias.txt",
    "Lamentations": "51.Threni_seu_Lamentationes.txt",
    "Ezekiel": "53.Ezechiel.txt",
    "Daniel": (
        "56.Daniel_translatio_Graeca.txt",
        "57.Daniel_Theodotionis_versio.txt",
    ),
    "Hosea": "36.Osee.txt",
    "Joel": "39.Joel.txt",
    "Amos": "37.Amos.txt",
    "Obadiah": "40.Abdias.txt",
    "Jonah": "41.Jonas.txt",
    "Micah": "38.Michaeas.txt",
    "Nahum": "42.Nahum.txt",
    "Habakkuk": "43.Habacuc.txt",
    "Zephaniah": "44.Sophonias.txt",
    "Haggai": "45.Aggaeus.txt",
    "Zechariah": "46.Zacharias.txt",
    "Tobit": "21.Tobias.txt",
    "Judith": "20.Judith.txt",
    "Wisdom": "33.Sapientia_Salomonis.txt",
    "Sirach": "34.Ecclesiasticus.txt",
    "Baruch": "50.Baruch.txt",
    "Epistle_of_Jeremiah": "52.Epistula_Jeremiae.txt",
    "Susanna": (
        "54.Susanna_translatio_Graeca.txt",
        "55.Susanna_Theodotionis_versio.txt",
    ),
    "Bel_and_the_Dragon": (
        "58.Bel_et_Draco_translatio_Graeca.txt",
        "59.Bel_et_Draco_Theodotionis_versio.txt",
    ),
    "II_Maccabees": "24.Machabaeorum_ii.txt",
}

# Extended v6 mapping adding Prayer of Manasses (1-to-1 with Swete 28.Odae.txt ch. 8)
# while keeping BOOK_TO_SWETE backward-compatible for model-v1..model-v5 provenance.
BOOK_TO_SWETE_V6: dict[str, str | tuple[str, ...]] = {
    **BOOK_TO_SWETE,
    "Prayer_of_Manasses": "28.Odae.txt",
}

_TT_NAME_RE = re.compile(r"^(\d+)_(.+)_(\d+)\.tt$")
_ATTR_RE = re.compile(r'([A-Za-z_:][A-Za-z0-9_:\-]*)="([^"]*)"')
_ORIG_RE = re.compile(r'<orig\s+orig="([^"]*)">')
_OT_TAG_RE = re.compile(
    r"<verse_n\b[^>]*>"
    r"|</verse_n>"
    r"|<orig_group\b[^>]*>"
    r"|</orig_group>"
    r"|<norm_group\b[^>]*>"
    r"|</norm_group>"
    r"|<multiword\b[^>]*>"
    r"|</multiword>"
    r"|<orig\b[^>]*>"
    r"|<norm\b[^>]*>"
    r"|</norm>"
    r"|<morph\b[^>]*>"
    r"|<lang\b[^>]*>"
)

# Latin lookalikes that Swete's OCR/digitization leaves inside Greek words.
_LATIN_LOOKALIKES = str.maketrans(
    {
        "A": "Α",
        "B": "Β",
        "E": "Ε",
        "H": "Η",
        "I": "Ι",
        "K": "Κ",
        "M": "Μ",
        "N": "Ν",
        "O": "Ο",
        "P": "Ρ",
        "T": "Τ",
        "X": "Χ",
        "Y": "Υ",
        "Z": "Ζ",
        "a": "α",
        "e": "ε",
        "i": "ι",
        "k": "κ",
        "m": "μ",
        "n": "ν",
        "o": "ο",
        "p": "ρ",
        "t": "τ",
        "x": "χ",
        "y": "υ",
        "z": "ζ",
    }
)
_GREEK_PUNCT_STRIP = re.compile(
    r"^[\s·.,;;:!?()\[\]\"'«»—\-]+|[\s·.,;;:!?()\[\]\"'«»—\-]+$"
)
_GREEK_PUNCT_STRIP_V6 = re.compile(
    r"^[\s·.,;;:!?()\[\]\"'«»—\-<>*]+|[\s·.,;;:!?()\[\]\"'«»—\-<>*]+$"
)
_TRAILING_QUOTE_AFTER_PUNCT_RE = re.compile(r"[·.,;;:!?]+[’'»”*]+$")
_LEADING_APOSTROPHE_IOTA_OCR_RE = re.compile(
    r"^[’‘ʼ'][l1](?=[\u0370-\u03ff\u1f00-\u1fff])"
)
_UNDERDOT_CTRL_RE = re.compile(r"[\u0323\x81\x8d]+")
_UPPER_LATIN_GREEK_LOOKALIKES = frozenset("ABEHIKMNOPTXYZ")
_SWETE_SUBVERSE_RE = re.compile(r"^(\d+)[a-ds]$")
_COPTIC_ASCII_O_RE = re.compile(
    r"(?<=[\u2c80-\u2cff\u03e2-\u03ef])[oO]|[oO](?=[\u2c80-\u2cff\u03e2-\u03ef])"
)
_SUPERSCRIPT_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_STANDALONE_APPARATUS_NUM_RE = re.compile(
    r"^[\)\(\[\{⁽]*[0-9⁰¹²³⁴⁵⁶⁷⁸⁹]+[abᵃᵇª]?[\)\]\}\.,;·:]*$"
)
_LEADING_PAREN_APPARATUS_RE = re.compile(
    r"^[\)\(\[\{⁽]*[1-9¹²³⁴⁵⁶⁷⁸⁹][0-9⁰¹²³⁴⁵⁶⁷⁸⁹]*[abᵃᵇª]?[\)\]⁾]+"
    r"(?=[\u0370-\u03ff\u1f00-\u1fff])"
)
_LEADING_SUP_APPARATUS_RE = re.compile(
    r"^[⁰¹²³⁴⁵⁶⁷⁸⁹]+[abᵃᵇª]?(?=[\u0370-\u03ff\u1f00-\u1fff])"
)
_LEADING_DIG_APPARATUS_RE = re.compile(
    r"^[1-9¹²³⁴⁵⁶⁷⁸⁹][0-9⁰¹²³⁴⁵⁶⁷⁸⁹]*(?=[\u0370-\u03ff\u1f00-\u1fff])"
)
_MID_SUP_SPLIT_RE = re.compile(
    r"(?<=[.,;·:])[⁰¹²³⁴⁵⁶⁷⁸⁹]+(?=[\u0370-\u03ff\u1f00-\u1fff])"
)
_ROMAN_PREFIX_GREEK_RE = re.compile(r"^([IVXLCDM]+)(?=[\u0370-\u03ff\u1f00-\u1fff])")
_GREEK_ALPHA_RE = re.compile(r"[\u0370-\u03e1\u03f0-\u03ff\u1f00-\u1fff]")
_ASCII_LATIN_RE = re.compile(r"[A-Za-z]")
_VALID_GREEK_V6_CHAR_RE = re.compile(
    r"^[\u0370-\u03e1\u03f0-\u03ff\u1f00-\u1fff\s·.,;;:!?\"'«»—\-’‘ʼ]+$"
)
_ROMAN_NUMERAL_VALUES: dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}
_ROMAN_LOOKALIKE_FOLD = str.maketrans({"Ι": "I", "Χ": "X", "Μ": "M"})
_ESTHER_CANON_CH10_REFS = frozenset({"1a", "2a", "3a"})
_DEFAULT_MAX_CHAPTER_VERSES = 176


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _parse_attrs(blob: str) -> dict[str, str]:
    return {k: v for k, v in _ATTR_RE.findall(blob)}


def clean_swete_word(raw_word: str) -> str:
    """Repair Latin lookalikes in Swete digitization while keeping polytonic accents."""
    word = _nfc(raw_word.translate(_LATIN_LOOKALIKES))
    return _GREEK_PUNCT_STRIP.sub("", word)


def _greek_lower(word: str) -> str:
    low = word.lower()
    if len(low) > 1 and low.endswith("σ"):
        low = low[:-1] + "ς"
    return low


def _parse_roman_numeral(token: str) -> int | None:
    folded = token.translate(_ROMAN_LOOKALIKE_FOLD)
    if not folded or any(ch not in _ROMAN_NUMERAL_VALUES for ch in folded):
        return None
    total = 0
    prev = 0
    for ch in reversed(folded):
        val = _ROMAN_NUMERAL_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 else None


def _normalize_swete_token_v6(word: str) -> str:
    """Clean punctuation/brackets/superscripts while preserving proper-noun casing."""
    cleaned = _SUPERSCRIPT_RE.sub("", _nfc(word))
    cleaned = _TRAILING_QUOTE_AFTER_PUNCT_RE.sub("", cleaned)
    cleaned = _GREEK_PUNCT_STRIP_V6.sub("", cleaned)
    if not cleaned:
        return ""
    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    if (
        alpha_count >= 2
        and cleaned.isupper()
        and _GREEK_ALPHA_RE.search(cleaned)
        and not _ASCII_LATIN_RE.search(cleaned)
    ):
        return _greek_lower(cleaned)
    if len(cleaned) > 1 and cleaned.endswith("σ"):
        cleaned = cleaned[:-1] + "ς"
    return cleaned


def _clean_swete_tokens_v6(raw_word: str, *, chapter: int, verse: int) -> list[str]:
    """Clean one Swete token under v6 hygiene rules (apparatus/Roman/ALLCAPS)."""
    tok = raw_word.strip()
    if not tok:
        return []
    # Drop standalone Roman "XVII" (or Greek-folded equivalent) chapter markers.
    bare = tok.strip(".,;·:()[]")
    if bare in {"XVII", "ΧVΙΙ"}:
        return []
    rom_val = _parse_roman_numeral(bare)
    if (
        rom_val is not None
        and rom_val in {chapter, chapter + 1}
        and (len(bare) >= 2 or bare == "V")
    ):
        return []
    # Drop standalone 1-char ASCII uppercase Swete manuscript sigla (B, D, F, L...).
    if len(bare) == 1 and bare.isascii() and bare.isupper():
        return []
    # Drop standalone apparatus verse/stichos numbers (plain or superscript).
    if _STANDALONE_APPARATUS_NUM_RE.match(tok):
        return []
    # Strip Roman chapter marker fused onto verse 1 opening word (e.g. XXXIIεἰς).
    if verse == 1:
        m_rom = _ROMAN_PREFIX_GREEK_RE.match(tok)
        if m_rom is not None and _parse_roman_numeral(m_rom.group(1)) == chapter:
            tok = tok[m_rom.end() :]
    # Split rare words fused across an inline superscript apparatus marker.
    pieces = _MID_SUP_SPLIT_RE.split(tok)
    out: list[str] = []
    for piece in pieces:
        p = piece.strip()
        if not p:
            continue
        p = _LEADING_PAREN_APPARATUS_RE.sub("", p)
        p = _LEADING_SUP_APPARATUS_RE.sub("", p)
        p = _LEADING_DIG_APPARATUS_RE.sub("", p)
        p = _SUPERSCRIPT_RE.sub("", p)
        p = _TRAILING_QUOTE_AFTER_PUNCT_RE.sub("", p)
        p = _LEADING_APOSTROPHE_IOTA_OCR_RE.sub("Ἰ", p)
        if not p:
            continue
        if _GREEK_ALPHA_RE.search(p):
            p = _UNDERDOT_CTRL_RE.sub("", p)
            p = _nfc(p.translate(_LATIN_LOOKALIKES))
            p = _GREEK_PUNCT_STRIP_V6.sub("", p)
        elif (
            len(p) >= 2
            and p.isupper()
            and p.isascii()
            and all(ch in _UPPER_LATIN_GREEK_LOOKALIKES for ch in p)
        ):
            p = _nfc(p.translate(_LATIN_LOOKALIKES))
            p = _GREEK_PUNCT_STRIP_V6.sub("", p)
        elif not _ASCII_LATIN_RE.search(p) and not _GREEK_PUNCT_STRIP_V6.sub("", p):
            continue
        if not p or all(ch in "’‘ʼ'" for ch in p):
            continue
        alpha_count = sum(1 for ch in p if ch.isalpha())
        if (
            alpha_count >= 2
            and p.isupper()
            and _GREEK_ALPHA_RE.search(p)
            and not _ASCII_LATIN_RE.search(p)
        ):
            p = _greek_lower(p)
        elif len(p) > 1 and p.endswith("σ"):
            p = p[:-1] + "ς"
        out.append(p)
    return out


def _is_valid_swete_verse_v6(words: Sequence[str]) -> bool:
    """Reject verses still containing non-Greek OCR garbage or corrupt Unicode."""
    if not words:
        return False
    for w in words:
        if not _VALID_GREEK_V6_CHAR_RE.match(w):
            return False
        if not _GREEK_ALPHA_RE.search(w):
            return False
    return True


@dataclass
class _RawOtToken:
    group_seq: int
    xml_id: str
    head_ref: str
    dep_rel: str | None
    orig: str
    norm: str
    lemma: str
    pos: str
    morph: tuple[str, ...]
    lang: str | None
    multiword: str | None


def parse_ot_chapter_tt(
    text: str,
    *,
    book: str,
    chapter: int,
) -> dict[int, CopticUnit]:
    """Parse one Sahidic OT chapter ``*.tt`` preserving all morpheme annotations."""
    verses: dict[int, CopticUnit] = {}
    current_verse: int | None = None
    orig_buf: list[str] = []
    norm_buf: list[str] = []
    group_seq = -1
    in_orig_group = False
    active_multiword: str | None = None
    pending_orig: str | None = None
    in_norm = False
    cur_attrs: dict[str, str] = {}
    cur_orig = ""
    cur_morph: list[str] = []
    cur_lang: str | None = None
    cur_multiword: str | None = None
    cur_group_seq = 0
    raw_tokens: list[_RawOtToken] = []

    def flush_norm() -> None:
        nonlocal in_norm, cur_attrs, cur_orig, cur_morph, cur_lang, cur_multiword
        if not in_norm or current_verse is None:
            in_norm = False
            return
        norm_raw = html.unescape(cur_attrs.get("norm", cur_orig))
        lemma_raw = html.unescape(cur_attrs.get("lemma", norm_raw))
        norm_val = _nfc(_COPTIC_ASCII_O_RE.sub("ⲟ", norm_raw))
        lemma_val = _nfc(_COPTIC_ASCII_O_RE.sub("ⲟ", lemma_raw))
        pos_val = cur_attrs.get("pos", "UNK")
        raw_tokens.append(
            _RawOtToken(
                group_seq=cur_group_seq,
                xml_id=cur_attrs.get("xml:id", ""),
                head_ref=cur_attrs.get("head", ""),
                dep_rel=cur_attrs.get("func") or None,
                orig=cur_orig,
                norm=norm_val,
                lemma=lemma_val,
                pos=pos_val,
                morph=tuple(_nfc(m) for m in cur_morph if m),
                lang=cur_lang,
                multiword=cur_multiword,
            )
        )
        norm_buf.append(norm_val)
        in_norm = False
        cur_attrs = {}
        cur_orig = ""
        cur_morph = []
        cur_lang = None
        cur_multiword = None

    def flush_verse() -> None:
        nonlocal current_verse, orig_buf, norm_buf, group_seq
        nonlocal in_orig_group, active_multiword, pending_orig, raw_tokens
        flush_norm()
        if current_verse is None or not raw_tokens:
            current_verse = None
            orig_buf = []
            norm_buf = []
            group_seq = -1
            in_orig_group = False
            active_multiword = None
            pending_orig = None
            raw_tokens = []
            return
        unit_id = f"ot.{book}.{chapter}.{current_verse}"
        xml_to_seq: dict[str, int] = {
            item.xml_id: seq for seq, item in enumerate(raw_tokens) if item.xml_id
        }
        morphemes: list[CopticMorpheme] = []
        for seq, item in enumerate(raw_tokens):
            head_ref = item.head_ref.lstrip("#")
            head_seq = xml_to_seq.get(head_ref) if head_ref else None
            morphemes.append(
                CopticMorpheme(
                    id=token_id(OT_SOURCE_ID, unit_id, seq),
                    unit_id=unit_id,
                    seq=seq,
                    group_seq=item.group_seq,
                    orig=item.orig,
                    norm=item.norm,
                    lemma=item.lemma,
                    pos=item.pos,
                    morph=item.morph,
                    lang=item.lang,
                    multiword=item.multiword,
                    head_seq=head_seq,
                    dep_rel=item.dep_rel,
                )
            )
        verses[current_verse] = CopticUnit(
            unit_id=unit_id,
            source_id=OT_SOURCE_ID,
            book=f"ot.{book.lower()}",
            chapter=chapter,
            verse=current_verse,
            kind=UnitKind.VERSE,
            original_text=_nfc(" ".join(orig_buf)),
            normalized_text=_nfc(" ".join(norm_buf)),
            morphemes=morphemes,
        )
        current_verse = None
        orig_buf = []
        norm_buf = []
        group_seq = -1
        in_orig_group = False
        active_multiword = None
        pending_orig = None
        raw_tokens = []

    for match in _OT_TAG_RE.finditer(text):
        tag = match.group(0)
        if tag.startswith("<verse_n"):
            flush_verse()
            attrs = _parse_attrs(tag[8:-1])
            v_str = attrs.get("verse_n", "")
            current_verse = int(v_str) if v_str.isdigit() else None
            continue
        if tag.startswith("</verse_n"):
            flush_verse()
            continue
        if current_verse is None:
            continue
        if tag.startswith("<orig_group"):
            group_seq += 1
            in_orig_group = True
            attrs = _parse_attrs(tag[11:-1])
            grp = _nfc(attrs.get("orig_group", "") or attrs.get("norm_group", ""))
            if grp:
                orig_buf.append(grp)
            continue
        if tag.startswith("<norm_group"):
            if not in_orig_group:
                group_seq += 1
                in_orig_group = True
                attrs = _parse_attrs(tag[11:-1])
                grp = _nfc(attrs.get("orig_group", "") or attrs.get("norm_group", ""))
                if grp:
                    orig_buf.append(grp)
            continue
        if tag.startswith(("</orig_group", "</norm_group")):
            in_orig_group = False
            continue
        if tag.startswith("<multiword"):
            attrs = _parse_attrs(tag[10:-1])
            active_multiword = _nfc(attrs.get("multiword", "")) or None
            continue
        if tag.startswith("</multiword"):
            active_multiword = None
            continue
        if tag.startswith("<orig"):
            m_orig = _ORIG_RE.match(tag)
            if m_orig is not None:
                orig_val = m_orig.group(1)
                pending_orig = orig_val
                if not in_orig_group:
                    group_seq += 1
                    orig_buf.append(_nfc(orig_val))
            continue
        if tag.startswith("<norm"):
            cur_attrs = _parse_attrs(tag[5:-1])
            orig_attr = cur_attrs.get("orig") or cur_attrs.get("norm")
            if pending_orig is None and orig_attr is None:
                continue
            flush_norm()
            cur_attrs = _parse_attrs(tag[5:-1])
            in_norm = True
            cur_orig = _nfc(
                pending_orig
                if pending_orig is not None
                else cur_attrs.get("orig", cur_attrs.get("norm", ""))
            )
            if not in_orig_group:
                group_seq += 1
                orig_buf.append(cur_orig)
            cur_morph = [m for m in cur_attrs.get("morph", "").split(";") if m]
            cur_lang = cur_attrs.get("lang", "").strip() or None
            cur_multiword = active_multiword
            cur_group_seq = max(group_seq, 0)
            pending_orig = None
            continue
        if tag.startswith("</norm"):
            flush_norm()
            continue
        if tag.startswith("<morph") and in_norm:
            attrs = _parse_attrs(tag[6:-1])
            piece = attrs.get("morph", "")
            if piece:
                cur_morph.append(piece)
            continue
        if tag.startswith("<lang") and in_norm:
            attrs = _parse_attrs(tag[5:-1])
            lang_val = attrs.get("lang", "").strip()
            if lang_val:
                cur_lang = lang_val
            continue

    flush_verse()
    return verses


def load_sahidic_ot_chapters(
    tt_zip: Path,
    *,
    include_unmapped: bool = False,
    blind_policy: BlindExclusionPolicy | None = None,
) -> dict[str, dict[tuple[int, int], CopticUnit]]:
    """Load annotated Sahidic OT units keyed by ``book -> (chapter, verse)``.

    When ``include_unmapped=True``, loads all books present in ``tt_zip``
    (including ``Ecclesiastes`` and ``Prayer_of_Manasses``), skipping only
    non-chapter colophons such as ``Subscriptio``. When ``blind_policy`` is
    provided, excludes blocked books, chapters, unit IDs, and n-gram overlaps.
    """
    if not tt_zip.is_file():
        msg = f"missing Sahidic OT zip: {tt_zip}"
        raise FileNotFoundError(msg)
    by_book: dict[str, dict[tuple[int, int], CopticUnit]] = defaultdict(dict)
    with zipfile.ZipFile(tt_zip) as archive:
        for info in archive.infolist():
            fname = Path(info.filename).name
            if "subscriptio" in fname.lower():
                continue
            match = _TT_NAME_RE.match(fname)
            if match is None:
                continue
            book = match.group(2)
            chapter = int(match.group(3))
            if not include_unmapped and book not in BOOK_TO_SWETE:
                continue
            if blind_policy is not None and (
                blind_policy.is_excluded_ot_book(book)
                or blind_policy.is_excluded_ot_chapter(book, chapter)
            ):
                continue
            text = archive.read(info).decode("utf-8", errors="replace")
            for verse, unit in parse_ot_chapter_tt(
                text, book=book, chapter=chapter
            ).items():
                if blind_policy is not None and blind_policy.should_exclude_coptic_unit(
                    unit
                ):
                    continue
                by_book[book][(chapter, verse)] = unit
    return dict(by_book)


def parse_swete_file(
    text: str | Path,
    *,
    swete_filename: str | None = None,
    v6_hygiene: bool = False,
    blind_policy: BlindExclusionPolicy | None = None,
) -> dict[tuple[int, int], list[str]]:
    """Parse one Swete LXX file (or raw text) into Greek tokens by ``(ch, vs)``.

    Accepts either a ``Path`` to a Swete ``*.txt`` file or raw file contents
    ``str`` (preserving full backward compatibility for ``model-v1``..``model-v5``).
    When ``v6_hygiene=True``, cleans apparatus/superscript/Roman markers,
    normalizes ALLCAPS opening words while preserving proper-noun titlecase,
    handles ``19.Esther.txt`` canonical ``10:1a..3a`` vs Addition F ``10:4..14``,
    and drops verses with non-Greek OCR garbage. When ``blind_policy`` is set,
    enforces file-, raw-ref-, and Greek 5-gram exclusions.
    """
    if isinstance(text, Path):
        fname = swete_filename or text.name
        if blind_policy is not None and blind_policy.is_excluded_swete_file(fname):
            return {}
        raw_text = text.read_text(encoding="utf-8")
    else:
        fname = swete_filename or ""
        if (
            blind_policy is not None
            and fname
            and blind_policy.is_excluded_swete_file(fname)
        ):
            return {}
        raw_text = text

    verses: dict[tuple[int, int], list[str]] = defaultdict(list)
    esther_canon_ch10: dict[tuple[int, int], list[str]] = defaultdict(list)
    is_esther = fname == "19.Esther.txt"
    saw_esther_canon_ch10 = False

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        ref, _, word = stripped.partition(" ")
        parts = ref.split(".")
        if len(parts) != 3 or not word:
            continue
        if parts[0] == "19":
            is_esther = True

        if (
            v6_hygiene
            and is_esther
            and parts[1] == "10"
            and parts[2] in _ESTHER_CANON_CH10_REFS
        ):
            saw_esther_canon_ch10 = True
            chapter = 10
            verse = int(parts[2][:-1])
            if (
                blind_policy is not None
                and fname
                and blind_policy.is_excluded_swete_ref(fname, chapter, verse)
            ):
                continue
            toks = _clean_swete_tokens_v6(word, chapter=chapter, verse=verse)
            if toks:
                esther_canon_ch10[(chapter, verse)].extend(toks)
            continue

        try:
            chapter = int(parts[1])
            verse = int(parts[2])
        except ValueError:
            if v6_hygiene and not is_esther and parts[1].isdigit():
                m_sub = _SWETE_SUBVERSE_RE.match(parts[2])
                if m_sub is not None:
                    chapter = int(parts[1])
                    verse = int(m_sub.group(1))
                else:
                    continue
            else:
                continue

        if (
            blind_policy is not None
            and fname
            and blind_policy.is_excluded_swete_ref(fname, chapter, verse)
        ):
            continue

        if v6_hygiene:
            toks = _clean_swete_tokens_v6(word, chapter=chapter, verse=verse)
            if toks:
                verses[(chapter, verse)].extend(toks)
        else:
            cleaned = clean_swete_word(word)
            if cleaned:
                verses[(chapter, verse)].append(cleaned)

    if v6_hygiene and is_esther and saw_esther_canon_ch10:
        # Move Addition F (raw 19.10.1..11) to (10, 4..14) and place canonical
        # Esther 10:1a..3a at (10, 1..3).
        remapped: dict[tuple[int, int], list[str]] = {}
        for (ch, vs), ws in verses.items():
            if ch == 10 and 1 <= vs <= 11:
                remapped[(10, vs + 3)] = ws
            else:
                remapped[(ch, vs)] = ws
        for key, ws in esther_canon_ch10.items():
            remapped[key] = ws
        verses = remapped

    out: dict[tuple[int, int], list[str]] = {}
    for key, ws in verses.items():
        if v6_hygiene and not _is_valid_swete_verse_v6(ws):
            continue
        if blind_policy is not None and blind_policy.has_blocked_greek_overlap(
            " ".join(ws)
        ):
            continue
        out[key] = ws
    return out


def _choose_swete_text_with_name(
    coptic: dict[tuple[int, int], CopticUnit],
    candidates: dict[str, dict[tuple[int, int], list[str]]],
) -> tuple[str, dict[tuple[int, int], list[str]]]:
    best_name = ""
    best_key: tuple[int, float] = (-1, 1e9)
    best: dict[tuple[int, int], list[str]] = {}
    for name, greek in candidates.items():
        shared = [key for key in coptic if greek.get(key)]
        if not shared:
            continue
        ratios = sorted(
            max(len(coptic[k].morphemes), len(greek[k]))
            / max(min(len(coptic[k].morphemes), len(greek[k])), 1)
            for k in shared
        )
        median = ratios[len(ratios) // 2]
        rank = (len(shared), abs(median - 1.0))
        if rank[0] > best_key[0] or (rank[0] == best_key[0] and rank[1] < best_key[1]):
            best_key = rank
            best_name = name
            best = greek
    return (best_name, best) if best_name else ("", {})


def _choose_swete_text(
    coptic: dict[tuple[int, int], CopticUnit],
    candidates: dict[str, dict[tuple[int, int], list[str]]],
) -> dict[tuple[int, int], list[str]]:
    _, best = _choose_swete_text_with_name(coptic, candidates)
    return best


_COPTIC_TO_GREEK_FOLD: dict[str, str] = {
    "ⲁ": "α",
    "ⲃ": "β",
    "ⲅ": "γ",
    "ⲇ": "δ",
    "ⲉ": "ε",
    "ⲍ": "ζ",
    "ⲏ": "η",
    "ⲑ": "θ",
    "ⲓ": "ι",
    "ⲕ": "κ",
    "ⲗ": "λ",
    "ⲙ": "μ",
    "ⲛ": "ν",
    "ⲝ": "ξ",
    "ⲟ": "ο",
    "ⲡ": "π",
    "ⲣ": "ρ",
    "ⲥ": "σ",
    "ⲧ": "τ",
    "ⲩ": "υ",
    "ⲫ": "φ",
    "ⲭ": "χ",
    "ⲯ": "ψ",
    "ⲱ": "ω",
}


def _strip_greek_bare(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    return (
        "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        .lower()
        .replace("ς", "σ")
    )


_ANCHOR_COPTIC_POS = frozenset({"N", "NPROP", "V", "VSTAT", "A"})


def _coptic_greek_stems(c_unit: CopticUnit) -> tuple[set[str], set[str]]:
    """Extract content Greek-loanword / proper-noun stems (4-char and 5-char)."""
    stems4: set[str] = set()
    stems5: set[str] = set()
    for m in c_unit.morphemes:
        if m.pos not in _ANCHOR_COPTIC_POS:
            continue
        if m.lang == "Greek" or m.pos == "NPROP":
            raw = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "")
            if raw.startswith(("ⲣ", "ϯ")) and len(raw) >= 5:
                raw = raw[1:]
            folded = "".join(_COPTIC_TO_GREEK_FOLD.get(ch, "") for ch in raw)
            if len(folded) >= 4:
                stems4.add(folded[:4])
            if len(folded) >= 5:
                stems5.add(folded[:5])
    return stems4, stems5


def _greek_word_stems(words: list[str]) -> tuple[set[str], set[str]]:
    stems4: set[str] = set()
    stems5: set[str] = set()
    for w in words:
        b = _strip_greek_bare(w)
        if len(b) >= 4:
            stems4.add(b[:4])
        if len(b) >= 5:
            stems5.add(b[:5])
    return stems4, stems5


def _normalize_book_keys(
    book: str,
    coptic: dict[tuple[int, int], CopticUnit],
    *,
    v6_hygiene: bool = False,
) -> dict[tuple[int, int], CopticUnit]:
    """Normalize known CoptOT vs Swete LXX chapter-numbering divergences."""
    if book == "Epistle_of_Jeremiah":
        # Swete 52.Epistula_Jeremiae uses ch. 0 (0:0 = superscription, 0:1..72 = vv);
        # CoptOT labels superscription as (0, 1) and verses as ch. 1 (or 6).
        out: dict[tuple[int, int], CopticUnit] = {}
        if v6_hygiene:
            for (ch, vs), u in coptic.items():
                if ch == 0 and vs == 1:
                    out[(0, 0)] = u
                elif ch in {1, 6}:
                    out[(0, vs)] = u
                else:
                    out[(ch, vs)] = u
            return out
        for (ch, vs), u in coptic.items():
            key = (0, vs) if ch in {1, 6} else (ch, vs)
            out.setdefault(key, u)
        return out
    if book == "Joel":
        # LXX Joel merges ch. 3 (5 vv) onto end of ch. 2 (2:28-32) and shifts ch. 4 -> 3
        out = {}
        for (ch, vs), u in coptic.items():
            if ch == 3:
                out[(2, vs + 27)] = u
            elif ch == 4:
                out[(3, vs)] = u
            else:
                out[(ch, vs)] = u
        return out
    return coptic


# Exact raw Swete verse bounds for chapters involved in v6 versification remappings,
# used for deterministic offline holdout resolution when ``swete_dir`` is omitted.
_SHIFTED_SWETE_RAW_BOUNDS: dict[str, dict[int, tuple[int, int]]] = {
    "01.Genesis.txt": {31: (1, 55), 32: (1, 32)},
    "02.Exodus.txt": {7: (1, 25), 8: (1, 32), 21: (1, 36), 22: (1, 31)},
    "03.Leviticus.txt": {5: (1, 19), 6: (1, 40), 7: (1, 28)},
    "04.Numeri.txt": {12: (1, 15), 13: (1, 34), 16: (1, 50), 17: (1, 13)},
    "05.Deuteronomium.txt": {
        12: (1, 32),
        13: (1, 18),
        14: (1, 28),
        22: (1, 30),
        23: (1, 25),
        28: (1, 68),
        29: (1, 29),
    },
    "11.Regnorum_I.txt": {20: (1, 43), 21: (1, 15)},
    "12.Regnorum_II.txt": {18: (1, 33), 19: (1, 42)},
    "19.Esther.txt": {10: (1, 11)},
    "28.Odae.txt": {8: (1, 15)},
    "29.Proverbia.txt": {
        3: (1, 35),
        15: (1, 29),
        16: (1, 33),
        18: (1, 23),
        19: (1, 26),
        20: (1, 24),
        24: (1, 77),
        29: (1, 49),
    },
    "31.Canticum.txt": {5: (1, 17), 6: (1, 12), 7: (1, 13)},
    "33.Sapientia_Salomonis.txt": {
        3: (1, 19),
        5: (1, 23),
        6: (1, 25),
        11: (1, 26),
        16: (1, 19),
        17: (1, 29),
        18: (1, 21),
        19: (1, 25),
        20: (1, 22),
    },
    "34.Ecclesiasticus.txt": {
        30: (1, 24),
        31: (1, 31),
        32: (1, 24),
        33: (1, 40),
        34: (1, 31),
        35: (1, 26),
        36: (1, 31),
    },
    "36.Osee.txt": {1: (1, 11), 2: (1, 23)},
    "38.Michaeas.txt": {4: (1, 13), 5: (1, 15)},
    "39.Joel.txt": {2: (1, 32), 3: (1, 21)},
    "46.Zacharias.txt": {1: (1, 21), 2: (1, 13)},
    "48.Isaias.txt": {64: (1, 12)},
    "49.Jeremias.txt": {
        8: (1, 22),
        9: (1, 26),
        29: (1, 23),
        30: (1, 16),
        32: (1, 24),
    },
    "52.Epistula_Jeremiae.txt": {0: (0, 72)},
    "53.Ezechiel.txt": {20: (1, 49), 21: (1, 32)},
}

# Canonical OT chapter numbers that do not exist as raw chapters in Swete LXX
# because their verses were transposed or renumbered into other raw chapters.
_ABSENT_RAW_SWETE_CHAPTERS: dict[str, frozenset[int]] = {
    "29.Proverbia.txt": frozenset({30, 31}),
    "33.Sapientia_Salomonis.txt": frozenset({15}),
    "39.Joel.txt": frozenset({4}),
    "52.Epistula_Jeremiae.txt": frozenset({1, 6}),
}

# Raw Swete chapters that can contribute to a given canonical Sahidic OT chapter.
_PROVERBS_CH16_POINT_MAP: dict[int, tuple[int, int]] = {
    2: (15, 30),
    3: (15, 32),
    4: (15, 33),
    5: (16, 2),
    6: (16, 5),
}


def _map_swete_key_v6(swete_fname: str, ch: int, vs: int) -> tuple[int, int] | None:
    """Map one raw Swete ``(ch, vs)`` key to canonical Sahidic OT ``(ch, vs)``.

    Returns ``None`` when the raw Swete verse should be dropped (corrupted splice
    or non-Prayer-of-Manasses Ode). Covers all 17 shifted books / 34 chapter-blocks.
    """
    if swete_fname == "33.Sapientia_Salomonis.txt":
        if ch == 3 and vs == 4:
            return None
        if ch == 5 and 14 <= vs <= 23:
            return (5, vs + 1)
        if ch == 6:
            if 4 <= vs <= 21:
                return (6, vs + 1)
            if 22 <= vs <= 25:
                return (6, vs + 2)
            return (6, vs)
        if ch == 11 and 6 <= vs <= 26:
            return (11, vs + 1)
        if ch == 16:
            return (15, vs)
        if ch == 17:
            return (16, vs)
        if ch == 18:
            if vs == 10:
                return None
            if 11 <= vs <= 21:
                return (17, vs - 1)
            return (17, vs)
        if ch == 19:
            return (18, vs)
        if ch == 20:
            if vs == 13:
                return None
            if 14 <= vs <= 22:
                return (19, vs - 1)
            return (19, vs)
        return (ch, vs)

    if swete_fname == "34.Ecclesiasticus.txt":
        if ch == 33 and vs >= 25:
            return (30, vs)
        if ch == 34:
            return (31, vs)
        if ch == 35:
            return (32, vs)
        if ch == 36 and 1 <= vs <= 13:
            return (33, vs)
        if ch == 31:
            return (34, vs)
        if ch == 32:
            return (35, vs)
        if ch == 33 and 1 <= vs <= 16:
            return (36, vs)
        return (ch, vs)

    if swete_fname == "29.Proverbia.txt":
        if ch == 3:
            if vs == 19:
                return None
            if 20 <= vs <= 35:
                return (3, vs - 1)
            return (3, vs)
        if ch == 16:
            return _PROVERBS_CH16_POINT_MAP.get(vs, (16, vs))
        if ch == 18 and vs == 23:
            return (19, 3)
        if ch == 19 and 1 <= vs <= 26:
            return (19, vs + 3)
        if ch == 20:
            if 10 <= vs <= 12:
                return (20, vs + 10)
            if 13 <= vs <= 16:
                return (20, vs - 3)
            if 17 <= vs <= 24:
                return (20, vs + 6)
            return (20, vs)
        if ch == 24:
            if 24 <= vs <= 37:
                return (30, vs - 23)
            if 38 <= vs <= 49:
                return (24, vs - 15)
            if 50 <= vs <= 68:
                return (30, vs - 35)
            if 69 <= vs <= 77:
                return (31, vs - 68)
            return (24, vs)
        if ch == 29 and 28 <= vs <= 49:
            return (31, vs - 18)
        return (ch, vs)

    if swete_fname == "28.Odae.txt":
        if ch == 8 and 1 <= vs <= 15:
            return (1, vs)
        return None

    if swete_fname == "01.Genesis.txt":
        if ch == 31 and vs == 55:
            return (32, 1)
        if ch == 32 and 1 <= vs <= 32:
            return (32, vs + 1)
        return (ch, vs)

    if swete_fname == "02.Exodus.txt":
        if ch == 8:
            if 1 <= vs <= 4:
                return (7, vs + 25)
            if 5 <= vs <= 32:
                return (8, vs - 4)
        if ch == 22:
            if vs == 1:
                return (21, 37)
            if 2 <= vs <= 31:
                return (22, vs - 1)
        return (ch, vs)

    if swete_fname == "03.Leviticus.txt":
        if ch == 6:
            if 1 <= vs <= 7:
                return (5, vs + 19)
            if 8 <= vs <= 30:
                return (6, vs - 7)
            if 31 <= vs <= 40:
                return (7, vs - 30)
        if ch == 7 and 1 <= vs <= 28:
            return (7, vs + 10)
        return (ch, vs)

    if swete_fname == "04.Numeri.txt":
        if ch == 13:
            if vs == 1:
                return (12, 16)
            if 2 <= vs <= 34:
                return (13, vs - 1)
        if ch == 16 and 36 <= vs <= 50:
            return (17, vs - 35)
        if ch == 17 and 1 <= vs <= 13:
            return (17, vs + 15)
        return (ch, vs)

    if swete_fname == "05.Deuteronomium.txt":
        if ch == 12 and vs == 32:
            return (13, 1)
        if ch == 13 and 1 <= vs <= 18:
            return (13, vs + 1)
        if ch == 14 and 14 <= vs <= 28:
            return (14, vs + 1)
        if ch == 22 and vs == 30:
            return (23, 1)
        if ch == 23 and 1 <= vs <= 25:
            return (23, vs + 1)
        if ch == 29:
            if vs == 1:
                return (28, 69)
            if 2 <= vs <= 29:
                return (29, vs - 1)
        return (ch, vs)

    if swete_fname == "11.Regnorum_I.txt":
        if ch == 20 and vs == 43:
            return (21, 1)
        if ch == 21 and 1 <= vs <= 15:
            return (21, vs + 1)
        return (ch, vs)

    if swete_fname == "12.Regnorum_II.txt":
        if ch == 18 and vs == 33:
            return (19, 1)
        if ch == 19 and 1 <= vs <= 42:
            return (19, vs + 1)
        return (ch, vs)

    if swete_fname == "48.Isaias.txt":
        if ch == 64:
            if vs == 2:
                return None
            if 3 <= vs <= 12:
                return (64, vs - 1)
        return (ch, vs)

    if swete_fname == "49.Jeremias.txt":
        if ch == 9:
            if vs == 1:
                return (8, 23)
            if 2 <= vs <= 26:
                return (9, vs - 1)
        if ch == 29 and 8 <= vs <= 23:
            return (30, vs - 7)
        if ch == 30:
            if 1 <= vs <= 6:
                return (30, vs + 16)
            if 7 <= vs <= 16:
                return (30, vs + 17)
        if ch == 32 and 1 <= vs <= 24:
            return (32, vs + 14)
        return (ch, vs)

    if swete_fname == "53.Ezechiel.txt":
        if ch == 20 and 45 <= vs <= 49:
            return (21, vs - 44)
        if ch == 21 and 1 <= vs <= 32:
            return (21, vs + 5)
        return (ch, vs)

    if swete_fname == "36.Osee.txt":
        if ch == 1 and 10 <= vs <= 11:
            return (2, vs - 9)
        if ch == 2 and 1 <= vs <= 23:
            return (2, vs + 2)
        return (ch, vs)

    if swete_fname == "38.Michaeas.txt":
        if ch == 5:
            if vs == 1:
                return (4, 14)
            if 2 <= vs <= 15:
                return (5, vs - 1)
        return (ch, vs)

    if swete_fname == "46.Zacharias.txt":
        if ch == 1 and 18 <= vs <= 21:
            return (2, vs - 17)
        if ch == 2 and 1 <= vs <= 13:
            return (2, vs + 4)
        return (ch, vs)

    if swete_fname == "31.Canticum.txt":
        if ch == 5 and vs == 17:
            return (6, 1)
        if ch == 6:
            if 1 <= vs <= 11:
                return (6, vs + 1)
            if vs == 12:
                return (7, 1)
        if ch == 7 and 1 <= vs <= 13:
            return (7, vs + 1)
        return (ch, vs)

    return (ch, vs)


def _normalize_swete_keys_with_raw_v6(
    swete_fname: str,
    raw_parsed: Mapping[tuple[int, int], list[str]],
) -> tuple[dict[tuple[int, int], list[str]], dict[tuple[int, int], tuple[int, int]]]:
    """Remap raw Swete keys to canonical OT keys and retain ``norm -> raw`` refs."""
    normalized: dict[tuple[int, int], list[str]] = {}
    raw_by_norm: dict[tuple[int, int], tuple[int, int]] = {}
    for (raw_ch, raw_vs), words in raw_parsed.items():
        mapped = _map_swete_key_v6(swete_fname, raw_ch, raw_vs)
        if mapped is None:
            continue
        normalized[mapped] = words
        raw_by_norm[mapped] = (raw_ch, raw_vs)
    return normalized, raw_by_norm


def _normalize_swete_keys_v6(
    swete_fname: str,
    raw_parsed: Mapping[tuple[int, int], list[str]],
) -> dict[tuple[int, int], list[str]]:
    """Remap raw Swete LXX keys to canonical Sahidic OT ``(ch, vs)`` coordinates."""
    normalized, _ = _normalize_swete_keys_with_raw_v6(swete_fname, raw_parsed)
    return normalized


def _canonical_ot_chapter_for_holdout(
    book: str, swete_fname: str, raw_ch: int, raw_vs: int
) -> int | None:
    """Return canonical Sahidic OT chapter owning raw Swete ``(raw_ch, raw_vs)``."""
    if book == "Joel":
        if raw_ch == 2 and raw_vs >= 28:
            return 3
        if raw_ch == 3:
            return 4
        return raw_ch
    if book == "Epistle_of_Jeremiah":
        if raw_ch == 0:
            return 0 if raw_vs == 0 else 1
        return raw_ch
    if book == "Prayer_of_Manasses":
        if raw_ch == 8 and (1 <= raw_vs <= 15 or raw_vs == 20):
            return 1
        return None
    if book == "Esther" and raw_ch == 10:
        return 10
    mapped = _map_swete_key_v6(swete_fname, raw_ch, raw_vs)
    if mapped is not None:
        return mapped[0]
    # Conservatively attribute dropped splice/orphan verses to their parent chapter
    # so holding out that chapter excludes them from monolingual Swete Greek pools.
    if swete_fname == "33.Sapientia_Salomonis.txt":
        if raw_ch == 3 and raw_vs == 4:
            return 3
        if raw_ch == 18 and raw_vs == 10:
            return 17
        if raw_ch == 20 and raw_vs == 13:
            return 19
    if swete_fname == "29.Proverbia.txt" and raw_ch == 3 and raw_vs == 19:
        return 3
    if swete_fname == "48.Isaias.txt" and raw_ch == 64 and raw_vs == 2:
        return 64
    return None


def _read_raw_swete_keys(path: Path) -> set[tuple[int, int]]:
    """Extract all raw integer ``(ch, vs)`` keys (including Esther ``10:1a..3a``)."""
    keys: set[tuple[int, int]] = set()
    is_esther = path.name == "19.Esther.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        ref, _, word = stripped.partition(" ")
        parts = ref.split(".")
        if len(parts) != 3 or not word:
            continue
        if parts[0] == "19":
            is_esther = True
        if is_esther and parts[1] == "10" and parts[2] in _ESTHER_CANON_CH10_REFS:
            keys.add((10, int(parts[2][:-1])))
            continue
        try:
            keys.add((int(parts[1]), int(parts[2])))
        except ValueError:
            continue
    return keys


def swete_raw_refs_for_ot_chapters(
    book: str,
    ch_start: int,
    ch_end: int,
    *,
    swete_dir: Path | None = None,
) -> list[tuple[str, int, int]]:
    """Compute exact raw Swete ``(file, raw_ch, raw_vs)`` refs for OT chapters.

    Accounts for all v6 transpositions and shifts (including Proverbs 30-31 ->
    Swete ch. 24 & 29, Wisdom 15-19 -> Swete ch. 16-20, Sirach 30-36 leaf-swap,
    Prayer of Manasses -> ``28.Odae.txt`` ch. 8, Joel 3-4, Epistle of Jeremiah,
    and all 15 MT/LXX chapter-boundary shifts) across every mapped recension.
    """
    if ch_end < ch_start:
        msg = f"ch_end ({ch_end}) must be >= ch_start ({ch_start})"
        raise ValueError(msg)
    spec = BOOK_TO_SWETE_V6.get(book)
    if spec is None:
        return []
    fnames = (spec,) if isinstance(spec, str) else spec
    swete_data_dir: Path | None = None
    if swete_dir is not None:
        swete_data_dir = (
            swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
        )

    refs: set[tuple[str, int, int]] = set()
    for fname in fnames:
        file_path = swete_data_dir / fname if swete_data_dir is not None else None
        if file_path is not None and file_path.is_file():
            for raw_ch, raw_vs in _read_raw_swete_keys(file_path):
                canon_ch = _canonical_ot_chapter_for_holdout(
                    book, fname, raw_ch, raw_vs
                )
                if canon_ch is not None and ch_start <= canon_ch <= ch_end:
                    refs.add((fname, raw_ch, raw_vs))
            continue

        # Offline deterministic resolution using exact shifted chapter bounds.
        bounds = _SHIFTED_SWETE_RAW_BOUNDS.get(fname, {})
        absent_raw = _ABSENT_RAW_SWETE_CHAPTERS.get(fname, frozenset())
        candidate_raw_chs: set[int] = set(bounds)
        if book != "Prayer_of_Manasses":
            candidate_raw_chs.update(range(max(0, ch_start), ch_end + 1))
        for raw_ch in sorted(candidate_raw_chs - absent_raw):
            if raw_ch in bounds:
                v_lo, v_hi = bounds[raw_ch]
            else:
                v_lo, v_hi = 1, _DEFAULT_MAX_CHAPTER_VERSES
            for raw_vs in range(v_lo, v_hi + 1):
                if fname == "29.Proverbia.txt" and raw_ch == 24 and raw_vs == 23:
                    continue
                if (
                    fname == "34.Ecclesiasticus.txt"
                    and raw_ch == 33
                    and 17 <= raw_vs <= 24
                ):
                    continue
                if (
                    fname == "34.Ecclesiasticus.txt"
                    and raw_ch == 36
                    and 14 <= raw_vs <= 16
                ):
                    continue
                canon_ch = _canonical_ot_chapter_for_holdout(
                    book, fname, raw_ch, raw_vs
                )
                if canon_ch is not None and ch_start <= canon_ch <= ch_end:
                    refs.add((fname, raw_ch, raw_vs))
    return sorted(refs)


def swete_raw_chapter_ranges_for_ot_chapters(
    book: str,
    ch_start: int,
    ch_end: int,
    *,
    swete_dir: Path | None = None,
) -> list[tuple[str, int, int, int]]:
    """Collapse ``swete_raw_refs_for_ot_chapters`` into ``(file, ch, v_lo, v_hi)``."""
    refs = swete_raw_refs_for_ot_chapters(book, ch_start, ch_end, swete_dir=swete_dir)
    by_file_ch: dict[tuple[str, int], list[int]] = defaultdict(list)
    for fname, raw_ch, raw_vs in refs:
        by_file_ch[(fname, raw_ch)].append(raw_vs)
    ranges: list[tuple[str, int, int, int]] = []
    for (fname, raw_ch), vs_list in sorted(by_file_ch.items()):
        sorted_vs = sorted(set(vs_list))
        run_start = sorted_vs[0]
        run_prev = sorted_vs[0]
        for v in sorted_vs[1:]:
            if v == run_prev + 1:
                run_prev = v
            else:
                ranges.append((fname, raw_ch, run_start, run_prev))
                run_start = v
                run_prev = v
        ranges.append((fname, raw_ch, run_start, run_prev))
    return ranges


map_ot_holdout_to_swete_refs = swete_raw_refs_for_ot_chapters


def _recover_chapter_pairs_dp(
    c_unmatched: list[tuple[int, CopticUnit]],
    g_unmatched: list[tuple[int, list[str]]],
    *,
    max_verse_drift: int = 3,
    min_pair_score: float = 0.65,
) -> list[tuple[int, CopticUnit, int, list[str]]]:
    """Monotone chapter-level DP recovering lexically-anchored OT x Swete pairs.

    Strictly forbids unanchored matching (``shared_stems == 0`` is always rejected):
    - ``drift <= 1`` requires ``>= 2`` shared 4-char content/proper-noun stems OR
      ``>= 1`` shared 5-char stem with closely matching length (``len_sim >= 0.78``).
    - ``drift in (2, 3)`` strictly requires ``>= 2`` shared 4-char content/proper-noun
      stems and ``len_sim >= 0.50``.
    """
    if not c_unmatched or not g_unmatched:
        return []
    m = len(c_unmatched)
    n = len(g_unmatched)
    c_stems = [_coptic_greek_stems(u) for _, u in c_unmatched]
    g_stems = [_greek_word_stems(ws) for _, ws in g_unmatched]

    def _pair_score(i: int, j: int) -> float:
        cv, cu = c_unmatched[i]
        gv, gw = g_unmatched[j]
        drift = abs(cv - gv)
        if drift > max_verse_drift:
            return -1.0
        n_c = len(cu.morphemes)
        n_g = len(gw)
        if n_c == 0 or n_g == 0:
            return -1.0
        tok_ratio = max(n_c, n_g) / min(n_c, n_g)
        if tok_ratio > MAX_TOKEN_RATIO:
            return -1.0
        # Target ratio of Greek words / Coptic morphemes is ~0.58
        g_over_c = n_g / n_c
        len_sim = math.exp(-0.5 * ((math.log(g_over_c / 0.58)) / 0.35) ** 2)
        # Verse proximity prior
        prox = math.exp(-0.35 * drift)
        # Content Greek-loanword / proper-noun lexical anchors (zero unanchored pairs)
        shared4 = len(c_stems[i][0] & g_stems[j][0])
        shared5 = len(c_stems[i][1] & g_stems[j][1])
        if shared4 == 0:
            return -1.0
        if shared4 < 2:
            if drift > 1 or shared5 == 0 or len_sim < 0.78:
                return -1.0
        elif len_sim < 0.50:
            return -1.0
        anchor_bonus = min(0.60, 0.25 * shared4 + 0.10 * shared5)
        return 0.55 * len_sim + 0.45 * prox + anchor_bonus

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]  # 1=skip_i, 2=skip_j, 3=match
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            best = dp[i - 1][j]
            ch = 1
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                ch = 2
            sc = _pair_score(i - 1, j - 1)
            if sc >= min_pair_score:
                cand = dp[i - 1][j - 1] + sc
                if cand > best:
                    best = cand
                    ch = 3
            dp[i][j] = best
            back[i][j] = ch

    recovered: list[tuple[int, CopticUnit, int, list[str]]] = []
    i, j = m, n
    while i > 0 and j > 0:
        ch = back[i][j]
        if ch == 3:
            cv, cu = c_unmatched[i - 1]
            gv, gw = g_unmatched[j - 1]
            recovered.append((cv, cu, gv, gw))
            i -= 1
            j -= 1
        elif ch == 1:
            i -= 1
        else:
            j -= 1
    recovered.reverse()
    return recovered


def _make_swete_greek_unit(
    c_unit: CopticUnit,
    chapter: int,
    verse: int,
    g_words: list[str],
    *,
    v6_hygiene: bool = False,
) -> GreekUnit:
    unit_id = c_unit.unit_id
    g_tokens: list[GreekToken] = []
    for seq, word in enumerate(g_words):
        if v6_hygiene:
            norm_word = _normalize_swete_token_v6(word) or word
            lem_word = _greek_lower(norm_word)
        else:
            norm_word = _greek_lower(word)
            lem_word = norm_word
        g_tokens.append(
            GreekToken(
                id=token_id(SWETE_SOURCE_ID, unit_id, seq),
                unit_id=unit_id,
                seq=seq,
                surface=word,
                normalized=norm_word,
                lemma=lem_word,
                morph=GreekMorphFeatures(pos="UNK"),
            )
        )
    return GreekUnit(
        unit_id=unit_id,
        source_id=SWETE_SOURCE_ID,
        book=c_unit.book,
        chapter=chapter,
        verse=verse,
        original_text=" ".join(g_words),
        normalized_text=" ".join(t.normalized for t in g_tokens),
        tokens=g_tokens,
    )


def _pair_allowed_by_blind_policy(
    *,
    book: str,
    c_unit: CopticUnit,
    g_unit: GreekUnit,
    swete_fname: str,
    raw_g_key: tuple[int, int],
    blind_policy: BlindExclusionPolicy | None,
) -> bool:
    if blind_policy is None:
        return True
    if blind_policy.is_excluded_ot_book(book):
        return False
    if blind_policy.is_excluded_ot_chapter(book, c_unit.chapter):
        return False
    if blind_policy.should_exclude_coptic_unit(c_unit):
        return False
    if blind_policy.is_excluded_swete_ref(swete_fname, raw_g_key[0], raw_g_key[1]):
        return False
    if blind_policy.has_blocked_greek_overlap(
        g_unit.normalized_text
    ) or blind_policy.has_blocked_greek_overlap(g_unit.original_text):
        return False
    return True


def load_ot_swete_pairs(
    tt_zip: Path,
    swete_dir: Path,
    *,
    recover_versification: bool = False,
    v6_hygiene: bool = False,
    blind_policy: BlindExclusionPolicy | None = None,
) -> list[tuple[CopticUnit, GreekUnit]]:
    """Pair Sahidic OT annotated verses with Swete LXX Greek verses.

    When ``recover_versification=True`` (used by ``model-v3``..``model-v5``),
    normalizes Epistle of Jeremiah and Joel and runs monotone chapter-level DP
    recovery over unmatched verses. When ``v6_hygiene=True`` (``model-v6``),
    additionally applies full Swete text cleaning, proper-noun casing preservation,
    ``Prayer_of_Manasses`` -> ``28.Odae.txt`` ch. 8 pairing, and all 17-book /
    34-chapter-block versification fixes. When ``blind_policy`` is provided,
    enforces zero-exposure exclusions on raw Swete refs, Coptic books/chapters/
    units, and blocked Greek/Coptic n-grams before emitting any pair.
    """
    if not swete_dir.is_dir():
        msg = f"missing Swete LXX directory: {swete_dir}"
        raise FileNotFoundError(msg)
    swete_data_dir = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
    book_map = BOOK_TO_SWETE_V6 if v6_hygiene else BOOK_TO_SWETE
    coptic_by_book = load_sahidic_ot_chapters(
        tt_zip,
        include_unmapped=v6_hygiene,
        blind_policy=blind_policy,
    )
    swete_cache: dict[
        str,
        tuple[dict[tuple[int, int], list[str]], dict[tuple[int, int], tuple[int, int]]],
    ] = {}
    pairs: list[tuple[CopticUnit, GreekUnit]] = []

    for book, raw_coptic in sorted(coptic_by_book.items()):
        if book not in book_map:
            continue
        if blind_policy is not None and blind_policy.is_excluded_ot_book(book):
            continue
        coptic = (
            _normalize_book_keys(book, raw_coptic, v6_hygiene=v6_hygiene)
            if (recover_versification or v6_hygiene)
            else raw_coptic
        )
        spec = book_map[book]
        names = (spec,) if isinstance(spec, str) else spec
        loaded: dict[str, dict[tuple[int, int], list[str]]] = {}
        loaded_raw_keys: dict[str, dict[tuple[int, int], tuple[int, int]]] = {}

        for name in names:
            if blind_policy is not None and blind_policy.is_excluded_swete_file(name):
                continue
            if name not in swete_cache:
                path = swete_data_dir / name
                if path.is_file():
                    raw_parsed = parse_swete_file(
                        path,
                        v6_hygiene=v6_hygiene,
                        blind_policy=blind_policy,
                    )
                    if v6_hygiene:
                        norm_g, raw_map = _normalize_swete_keys_with_raw_v6(
                            name, raw_parsed
                        )
                    else:
                        norm_g = raw_parsed
                        raw_map = {k: k for k in raw_parsed}
                    swete_cache[name] = (norm_g, raw_map)
            if name in swete_cache:
                loaded[name], loaded_raw_keys[name] = swete_cache[name]

        if len(loaded) > 1:
            chosen_name, greek = _choose_swete_text_with_name(coptic, loaded)
        elif len(loaded) == 1:
            chosen_name, greek = next(iter(loaded.items()))
        else:
            chosen_name, greek = "", {}
        if not greek or not chosen_name:
            continue
        raw_key_map = loaded_raw_keys[chosen_name]

        matched_c_keys: set[tuple[int, int]] = set()
        matched_g_keys: set[tuple[int, int]] = set()
        for key in sorted(set(coptic) & set(greek)):
            c_unit = coptic[key]
            g_words = greek[key]
            if not c_unit.morphemes or not g_words:
                continue
            ratio = max(len(c_unit.morphemes), len(g_words)) / min(
                len(c_unit.morphemes), len(g_words)
            )
            if ratio > MAX_TOKEN_RATIO:
                continue
            chapter, verse = key
            g_unit = _make_swete_greek_unit(
                c_unit, chapter, verse, g_words, v6_hygiene=v6_hygiene
            )
            raw_g_key = raw_key_map.get(key, key)
            if not _pair_allowed_by_blind_policy(
                book=book,
                c_unit=c_unit,
                g_unit=g_unit,
                swete_fname=chosen_name,
                raw_g_key=raw_g_key,
                blind_policy=blind_policy,
            ):
                continue
            matched_c_keys.add(key)
            matched_g_keys.add(key)
            pairs.append((c_unit, g_unit))

        if v6_hygiene:
            # Recover Swete merged chapter-tail verses (e.g. Exod 17:12-16) where Swete
            # concatenates the remaining verses of a chapter under the last key.
            max_g_vs_by_ch: dict[int, int] = {}
            for ch, vs in greek:
                if ch not in max_g_vs_by_ch or vs > max_g_vs_by_ch[ch]:
                    max_g_vs_by_ch[ch] = vs
            for ch, v_last in sorted(max_g_vs_by_ch.items()):
                g_key = (ch, v_last)
                if g_key in matched_g_keys:
                    continue
                g_words = greek[g_key]
                if len(g_words) < 30:
                    continue
                tail_c_keys: list[tuple[int, int]] = []
                vs_cur = v_last
                while (ch, vs_cur) in coptic and (ch, vs_cur) not in matched_c_keys:
                    tail_c_keys.append((ch, vs_cur))
                    vs_cur += 1
                if len(tail_c_keys) < 2:
                    continue
                tail_units = [coptic[k] for k in tail_c_keys]
                if blind_policy is not None and any(
                    blind_policy.should_exclude_coptic_unit(u) for u in tail_units
                ):
                    continue
                merged_ms: list[CopticMorpheme] = []
                for u in tail_units:
                    for m in u.morphemes:
                        merged_ms.append(m.model_copy(update={"seq": len(merged_ms)}))
                if not merged_ms:
                    continue
                ratio = max(len(merged_ms), len(g_words)) / min(
                    len(merged_ms), len(g_words)
                )
                if ratio > MAX_TOKEN_RATIO:
                    continue
                first_u = tail_units[0]
                merged_u = first_u.model_copy(
                    update={
                        "original_text": " ".join(
                            u.original_text for u in tail_units if u.original_text
                        ),
                        "normalized_text": " ".join(
                            u.normalized_text for u in tail_units if u.normalized_text
                        ),
                        "morphemes": merged_ms,
                    }
                )
                g_unit = _make_swete_greek_unit(
                    merged_u, ch, v_last, g_words, v6_hygiene=True
                )
                raw_g_key = raw_key_map.get(g_key, g_key)
                if not _pair_allowed_by_blind_policy(
                    book=book,
                    c_unit=merged_u,
                    g_unit=g_unit,
                    swete_fname=chosen_name,
                    raw_g_key=raw_g_key,
                    blind_policy=blind_policy,
                ):
                    continue
                for k in tail_c_keys:
                    matched_c_keys.add(k)
                matched_g_keys.add(g_key)
                pairs.append((merged_u, g_unit))

        if recover_versification:
            c_by_ch: dict[int, list[tuple[int, CopticUnit]]] = defaultdict(list)
            g_by_ch: dict[int, list[tuple[int, list[str]]]] = defaultdict(list)
            for (ch, vs), u in sorted(coptic.items()):
                if (ch, vs) not in matched_c_keys and u.morphemes:
                    c_by_ch[ch].append((vs, u))
            for (ch, vs), ws in sorted(greek.items()):
                if (ch, vs) not in matched_g_keys and ws:
                    g_by_ch[ch].append((vs, ws))
            for ch, c_rem in sorted(c_by_ch.items()):
                g_rem = g_by_ch.get(ch, [])
                if not g_rem:
                    continue
                for _cv, cu, gv, gw in _recover_chapter_pairs_dp(c_rem, g_rem):
                    g_unit = _make_swete_greek_unit(
                        cu, ch, gv, gw, v6_hygiene=v6_hygiene
                    )
                    raw_g_key = raw_key_map.get((ch, gv), (ch, gv))
                    if not _pair_allowed_by_blind_policy(
                        book=book,
                        c_unit=cu,
                        g_unit=g_unit,
                        swete_fname=chosen_name,
                        raw_g_key=raw_g_key,
                        blind_policy=blind_policy,
                    ):
                        continue
                    pairs.append((cu, g_unit))
    return pairs


@dataclass(frozen=True)
class ChapterAlignmentAudit:
    """Per-chapter length-correlation and lexical-anchor alignment diagnostics."""

    book: str
    chapter: int
    pair_count: int
    length_correlation: float | None
    anchored_count: int
    anchor_eligible_count: int
    anchor_match_rate: float | None
    median_coptic_to_greek_ratio: float
    flagged_misaligned: bool


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(
        vx * vy
    )


def _book_title_for_unit(c_unit: CopticUnit) -> str:
    parts = c_unit.unit_id.split(".")
    if len(parts) >= 4 and parts[0] == "ot":
        return parts[1]
    return c_unit.book.removeprefix("ot.")


def audit_ot_swete_alignment(
    pairs: Iterable[tuple[CopticUnit, GreekUnit]],
) -> dict[tuple[str, int], ChapterAlignmentAudit]:
    """Compute per-chapter length correlation and Greek-loanword/NPROP anchor rates."""
    by_chapter: dict[tuple[str, int], list[tuple[CopticUnit, GreekUnit]]] = defaultdict(
        list
    )
    for c_unit, g_unit in pairs:
        book = _book_title_for_unit(c_unit)
        by_chapter[(book, c_unit.chapter)].append((c_unit, g_unit))

    report: dict[tuple[str, int], ChapterAlignmentAudit] = {}
    for (book, chapter), ch_pairs in sorted(by_chapter.items()):
        c_lens = [float(len(cu.morphemes)) for cu, _ in ch_pairs]
        g_lens = [float(len(gu.tokens)) for _, gu in ch_pairs]
        corr = _pearson_r(c_lens, g_lens)
        ratios = sorted(
            len(cu.morphemes) / max(len(gu.tokens), 1) for cu, gu in ch_pairs
        )
        med_ratio = ratios[len(ratios) // 2]

        anchored = 0
        eligible = 0
        for cu, gu in ch_pairs:
            c4, _ = _coptic_greek_stems(cu)
            if not c4:
                continue
            eligible += 1
            g4, _ = _greek_word_stems([t.surface for t in gu.tokens])
            if c4 & g4:
                anchored += 1

        anchor_rate = anchored / eligible if eligible > 0 else None
        flagged = False
        if len(ch_pairs) >= 6:
            if (
                corr is not None
                and corr < 0.35
                and eligible >= 5
                and anchor_rate is not None
                and anchor_rate < 0.45
            ):
                flagged = True
            elif (
                corr is not None
                and corr < 0.0
                and eligible >= 3
                and anchor_rate is not None
                and anchor_rate < 0.45
            ):
                flagged = True
            elif (
                eligible >= 8
                and anchor_rate is not None
                and anchor_rate < 0.25
                and (corr is None or corr < 0.65)
            ):
                flagged = True

        report[(book, chapter)] = ChapterAlignmentAudit(
            book=book,
            chapter=chapter,
            pair_count=len(ch_pairs),
            length_correlation=corr,
            anchored_count=anchored,
            anchor_eligible_count=eligible,
            anchor_match_rate=anchor_rate,
            median_coptic_to_greek_ratio=med_ratio,
            flagged_misaligned=flagged,
        )
    return report
