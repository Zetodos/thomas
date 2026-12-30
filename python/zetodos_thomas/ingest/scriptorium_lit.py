# SPDX-License-Identifier: Apache-2.0
"""Ingest open-licensed Coptic SCRIPTORIUM literary Sahidic TreeTagger (.tt) files.

Enforces strict license & zero-leakage boundaries:
- Requires explicit CC-BY / CC-BY-SA / CC0 license metadata in ``<meta>``.
- Refuses any file with NC, ND, missing license, Thomas, or gated biblical markers.
- Extracts bound-group-aligned ``(orig_group, norm_group, morphemes)`` records
  for scratch neural Sahidic analyzer training and optional Coptic-English pairs.
"""

from __future__ import annotations

import html
import re
import unicodedata
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.greek.text import degreekify_coptic
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
)
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit

SCRIPTORIUM_LIT_SOURCE_ID = "scriptorium-sahidic-lit"

_META_RE = re.compile(r"<meta\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z0-9_:\-]+)="([^"]*)"')
_TAG_ANY_RE = re.compile(r"<(/?)([A-Za-z0-9_:\-]+)(?:\s+([^>]*))?>")
_COMBINING_MARK_RE = re.compile(
    r"[\u0300-\u036f\ufe20-\ufe2f\u2cef-\u2cf1\u02be\u02bf]"
)
_EDITORIAL_PUNCT_RE = re.compile(
    r"[.`'\"·‐–—\-□…*:;;!?⁖⁘◈⁛⁞()‹›{}\[\]<>⟦⟧⁽⁾←✠²÷\\_⳿0-9\s]+"
)
_COPTIC_CHAR_RE = re.compile(r"[\u2c80-\u2cff\u03e2-\u03ef]")
_NON_COPTIC_RE = re.compile(r"[^\u2c80-\u2cff\u03e2-\u03ef]")
_GREEK_LOOKALIKE_RE = re.compile(r"[\u0370-\u03e1]")
_ASCII_LOOKALIKES = str.maketrans(
    {"o": "ⲟ", "O": "ⲟ", "a": "ⲁ", "e": "ⲉ", "c": "ⲥ", "p": "ⲣ", "x": "ⲭ"}
)

_FORBIDDEN_DOC_TOKENS = (
    "thomas",
    "sahidica",
    "bohairica",
    "ntaeg",
    "ud_coptic",
)


@dataclass(frozen=True, slots=True)
class BoundGroupRecord:
    """One Scriptorium bound group paired with its gold/checked morphemes."""

    orig_group: str
    norm_group: str
    morphemes: tuple[tuple[str, str, str, str | None], ...]  # (norm, lemma, pos, lang)


_QUALITY_RANK: dict[str, int] = {
    "gold": 4,
    "gold_checked": 3,
    "checked": 2,
    "checked_auto": 1,
    "automatic": 0,
}


def _normalize_quality(raw: str, *, fallback_human: bool = False) -> str:
    low = raw.strip().lower()
    if low == "gold":
        return "gold"
    if low == "checked":
        return "checked"
    if low == "automatic":
        return "automatic"
    return "gold" if fallback_human else "automatic"


@dataclass(frozen=True, slots=True)
class ScriptoriumSentence:
    """A sequence of bound groups from one open Scriptorium Sahidic document."""

    doc_id: str
    corpus: str
    source_id: str
    is_gold_seg: bool
    is_gold_tag: bool
    groups: tuple[BoundGroupRecord, ...]
    english_translation: str | None = None
    seg_quality: str = "automatic"
    tag_quality: str = "automatic"

    @property
    def is_strict_gold(self) -> bool:
        """True iff both segmentation and tagging are strictly ``gold``."""
        return self.seg_quality == "gold" and self.tag_quality == "gold"

    @property
    def is_human_verified(self) -> bool:
        """True iff both segmentation and tagging are ``gold`` or ``checked``."""
        return self.seg_quality in {"gold", "checked"} and self.tag_quality in {
            "gold",
            "checked",
        }

    @property
    def quality_tier(self) -> str:
        """Return canonical 5-level quality tier for stratified training/eval."""
        if self.seg_quality == "gold" and self.tag_quality == "gold":
            return "gold"
        if self.is_human_verified:
            if "gold" in {self.seg_quality, self.tag_quality}:
                return "gold_checked"
            return "checked"
        if self.seg_quality in {"gold", "checked"} or self.tag_quality in {
            "gold",
            "checked",
        }:
            return "checked_auto"
        return "automatic"


def deduplicate_parallel_sentences(
    sentences: Sequence[ScriptoriumSentence],
) -> list[ScriptoriumSentence]:
    """Deduplicate identical bound-group sequences across parallel witnesses.

    Retains the highest-quality witness (``gold > gold_checked > checked >
    checked_auto > automatic``) and preserves original order of retained items.
    """
    best_by_sig: dict[tuple[str, ...], tuple[int, int]] = {}
    for idx, sent in enumerate(sentences):
        sig = tuple(g.norm_group for g in sent.groups)
        rank = _QUALITY_RANK.get(sent.quality_tier, 0)
        prev = best_by_sig.get(sig)
        if prev is None or rank > prev[0]:
            best_by_sig[sig] = (rank, idx)
    keep_idxs = sorted(idx for _, idx in best_by_sig.values())
    return [sentences[i] for i in keep_idxs]


def _clean_coptic_field(raw: str) -> str:
    txt = html.unescape(raw).strip()
    if not txt:
        return ""
    if _COPTIC_CHAR_RE.search(txt):
        txt = txt.translate(_ASCII_LOOKALIKES)
    txt = unicodedata.normalize("NFD", txt)
    txt = _COMBINING_MARK_RE.sub("", txt)
    txt = unicodedata.normalize("NFC", txt).lower()
    if _GREEK_LOOKALIKE_RE.search(txt):
        txt = degreekify_coptic(txt)
    txt = normalize_coptic(txt).lower()
    txt = _EDITORIAL_PUNCT_RE.sub("", txt)
    if _COPTIC_CHAR_RE.search(txt):
        txt = _NON_COPTIC_RE.sub("", txt)
    return txt.strip()


def _parse_attrs(attr_str: str) -> dict[str, str]:
    return {m.group(1): html.unescape(m.group(2)) for m in _ATTR_RE.finditer(attr_str)}


def is_open_commercial_license(license_str: str) -> bool:
    """Return True iff metadata explicitly grants CC-BY, CC-BY-SA, or CC0 (no NC/ND)."""
    low = html.unescape(license_str).lower()
    if not low or low == "none":
        return False
    if "nc" in low or "-nd" in low or "by-nd" in low or "noncommercial" in low:
        return False
    return (
        "creativecommons.org/licenses/by/" in low
        or "creativecommons.org/licenses/by-sa/" in low
        or "creativecommons.org/publicdomain/zero/" in low
        or "cc-by" in low
        or "cc by" in low
        or "cc0" in low
    )


def parse_tt_bound_group_sentences(
    tt_text: str,
    *,
    doc_id: str,
    corpus: str,
    source_id: str,
    is_gold_seg: bool,
    is_gold_tag: bool,
    seg_quality: str | None = None,
    tag_quality: str | None = None,
    max_groups_per_sent: int = 24,
) -> list[ScriptoriumSentence]:
    """Parse a Scriptorium ``.tt`` file into bound-group sequences."""
    eff_seg_q = _normalize_quality(seg_quality or "", fallback_human=is_gold_seg)
    eff_tag_q = _normalize_quality(tag_quality or "", fallback_human=is_gold_tag)
    sentences: list[ScriptoriumSentence] = []
    cur_groups: list[BoundGroupRecord] = []
    cur_translation: str | None = None

    in_group = False
    in_norm = False
    outer_lang: str | None = None
    cur_orig_group = ""
    cur_norm_group = ""
    cur_morphs: list[tuple[str, str, str, str | None]] = []

    def _flush_group() -> None:
        nonlocal in_group, cur_orig_group, cur_norm_group, cur_morphs
        if cur_morphs:
            og = cur_orig_group or cur_norm_group
            ng = cur_norm_group or cur_orig_group
            if og and ng:
                cur_groups.append(
                    BoundGroupRecord(
                        orig_group=og,
                        norm_group=ng,
                        morphemes=tuple(cur_morphs),
                    )
                )
        in_group = False
        cur_orig_group = ""
        cur_norm_group = ""
        cur_morphs = []

    def _flush_sentence() -> None:
        nonlocal cur_groups, cur_translation
        _flush_group()
        if not cur_groups:
            cur_translation = None
            return
        # Split overly long sentences cleanly into clause-sized windows
        for start in range(0, len(cur_groups), max_groups_per_sent):
            chunk = cur_groups[start : start + max_groups_per_sent]
            if chunk:
                sentences.append(
                    ScriptoriumSentence(
                        doc_id=doc_id,
                        corpus=corpus,
                        source_id=source_id,
                        is_gold_seg=is_gold_seg,
                        is_gold_tag=is_gold_tag,
                        groups=tuple(chunk),
                        english_translation=cur_translation if start == 0 else None,
                        seg_quality=eff_seg_q,
                        tag_quality=eff_tag_q,
                    )
                )
        cur_groups = []
        cur_translation = None

    for raw_line in tt_text.splitlines():
        line = raw_line.strip()
        if not line or "<" not in line:
            continue
        for m in _TAG_ANY_RE.finditer(line):
            is_close, tag, attr_s = m.group(1) == "/", m.group(2), m.group(3) or ""
            if not is_close:
                if tag in {"translation", "verse_n"}:
                    attrs = _parse_attrs(attr_s)
                    tr = attrs.get("translation", "").strip()
                    if cur_groups:
                        _flush_sentence()
                    if tr and tr != "...":
                        cur_translation = tr
                elif tag == "orig_group":
                    _flush_group()
                    attrs = _parse_attrs(attr_s)
                    cur_orig_group = _clean_coptic_field(attrs.get("orig_group", ""))
                    in_group = True
                elif tag == "norm_group":
                    attrs = _parse_attrs(attr_s)
                    ng = _clean_coptic_field(attrs.get("norm_group", ""))
                    og_attr = _clean_coptic_field(attrs.get("orig_group", ""))
                    if not in_group:
                        _flush_group()
                        cur_orig_group = og_attr or ng
                        cur_norm_group = ng
                        in_group = True
                    else:
                        cur_norm_group = ng
                        if not cur_orig_group and og_attr:
                            cur_orig_group = og_attr
                elif tag == "lang":
                    attrs = _parse_attrs(attr_s)
                    lv = attrs.get("lang", "").strip() or None
                    if in_norm and cur_morphs and lv:
                        n0, l0, p0, _ = cur_morphs[-1]
                        cur_morphs[-1] = (n0, l0, p0, lv)
                    elif not in_norm:
                        outer_lang = lv
                elif tag == "norm":
                    attrs = _parse_attrs(attr_s)
                    if (
                        attrs.get("new_sent") == "true"
                        and cur_groups
                        and not cur_morphs
                    ):
                        _flush_sentence()
                    pos = attrs.get("pos", "UNKNOWN").strip() or "UNKNOWN"
                    norm_val = _clean_coptic_field(attrs.get("norm", ""))
                    raw_lem = attrs.get("lemma", "").strip()
                    lem_val = (
                        norm_val
                        if not raw_lem or raw_lem.upper() == "UNKNOWN"
                        else (_clean_coptic_field(raw_lem) or norm_val)
                    )
                    lang_val = attrs.get("lang", "").strip() or outer_lang
                    if norm_val and pos != "PUNCT" and _COPTIC_CHAR_RE.search(norm_val):
                        cur_morphs.append((norm_val, lem_val, pos, lang_val))
                        in_norm = True
                        if not in_group:
                            cur_orig_group = norm_val
                            cur_norm_group = norm_val
                            in_group = True
            else:
                if tag == "norm":
                    in_norm = False
                elif tag == "lang":
                    if not in_norm:
                        outer_lang = None
                elif tag == "orig_group":
                    in_norm = False
                    _flush_group()
                elif tag == "norm_group" and in_group and cur_morphs:
                    in_norm = False
                    _flush_group()
                elif tag in {"translation", "verse_n"}:
                    in_norm = False
                    _flush_sentence()

    _flush_sentence()
    return sentences


def load_scriptorium_lit_sentences(
    lit_dir: Path,
    *,
    blind_policy: BlindExclusionPolicy | None = None,
    require_open_license: bool = True,
) -> list[ScriptoriumSentence]:
    """Load open-licensed non-biblical Sahidic Scriptorium ``.tt`` files."""
    if not lit_dir.is_dir():
        msg = f"missing scriptorium-sahidic-lit directory: {lit_dir}"
        raise FileNotFoundError(msg)

    out: list[ScriptoriumSentence] = []
    for tt_path in sorted(lit_dir.rglob("*.tt")):
        rel = str(tt_path.relative_to(lit_dir)).lower()
        if any(bad in rel for bad in _FORBIDDEN_DOC_TOKENS):
            continue
        txt = tt_path.read_text(encoding="utf-8", errors="ignore")
        mm = _META_RE.search(txt[:8000])
        meta = _parse_attrs(mm.group(1)) if mm else {}
        if require_open_license and not is_open_commercial_license(
            meta.get("license", "")
        ):
            continue
        corpus = meta.get("corpus", tt_path.parent.name).strip()
        if any(bad in corpus.lower() for bad in _FORBIDDEN_DOC_TOKENS):
            continue
        doc_id = f"lit.{corpus}.{tt_path.stem}"
        assert_clean_training_unit(
            doc_id,
            source_id=SCRIPTORIUM_LIT_SOURCE_ID,
            blind_policy=blind_policy,
        )
        seg_q = _normalize_quality(meta.get("segmentation", ""))
        tag_q = _normalize_quality(meta.get("tagging", ""))
        is_gold_seg = seg_q in {"gold", "checked"}
        is_gold_tag = tag_q in {"gold", "checked"}
        sents = parse_tt_bound_group_sentences(
            txt,
            doc_id=doc_id,
            corpus=corpus,
            source_id=SCRIPTORIUM_LIT_SOURCE_ID,
            is_gold_seg=is_gold_seg,
            is_gold_tag=is_gold_tag,
            seg_quality=seg_q,
            tag_quality=tag_q,
        )
        if blind_policy is not None:
            for sent in sents:
                unit = _sentence_to_dummy_unit(sent)
                if not blind_policy.should_exclude_coptic_unit(unit):
                    out.append(sent)
        else:
            out.extend(sents)
    return out


def load_apophthegmata_tt_sentences(
    ap_dir: Path,
    *,
    blind_policy: BlindExclusionPolicy | None = None,
) -> list[ScriptoriumSentence]:
    """Load Apophthegmata Patrum Sahidic ``.tt`` files (respecting blind policy)."""
    if not ap_dir.is_dir():
        msg = f"missing apophthegmata directory: {ap_dir}"
        raise FileNotFoundError(msg)

    out: list[ScriptoriumSentence] = []
    for tt_path in sorted(ap_dir.rglob("*.tt")):
        stem = tt_path.stem
        if blind_policy is not None and stem in blind_policy.excluded_apop_doc_ids:
            continue
        doc_id = f"ap.{stem}"
        assert_clean_training_unit(
            doc_id,
            source_id="scriptorium-apophthegmata",
            blind_policy=blind_policy,
        )
        txt = tt_path.read_text(encoding="utf-8", errors="ignore")
        mm = _META_RE.search(txt[:8000])
        meta = _parse_attrs(mm.group(1)) if mm else {}
        seg_q = _normalize_quality(meta.get("segmentation", ""))
        tag_q = _normalize_quality(meta.get("tagging", ""))
        sents = parse_tt_bound_group_sentences(
            txt,
            doc_id=doc_id,
            corpus="apophthegmata",
            source_id="scriptorium-apophthegmata",
            is_gold_seg=seg_q in {"gold", "checked"},
            is_gold_tag=tag_q in {"gold", "checked"},
            seg_quality=seg_q,
            tag_quality=tag_q,
        )
        if blind_policy is not None:
            for sent in sents:
                if not blind_policy.should_exclude_coptic_unit(
                    _sentence_to_dummy_unit(sent)
                ):
                    out.append(sent)
        else:
            out.extend(sents)
    return out


def load_blind_apophthegmata_tt_sentences(
    ap_dir: Path,
    *,
    blind_policy: BlindExclusionPolicy,
) -> list[ScriptoriumSentence]:
    """Load strictly held-out blind Apophthegmata ``.tt`` files for EVAL ONLY.

    Never pass the returned sentences to any training routine.
    """
    if not ap_dir.is_dir():
        msg = f"missing apophthegmata directory: {ap_dir}"
        raise FileNotFoundError(msg)

    out: list[ScriptoriumSentence] = []
    for tt_path in sorted(ap_dir.rglob("*.tt")):
        stem = tt_path.stem
        if stem not in blind_policy.excluded_apop_doc_ids:
            continue
        txt = tt_path.read_text(encoding="utf-8", errors="ignore")
        mm = _META_RE.search(txt[:8000])
        meta = _parse_attrs(mm.group(1)) if mm else {}
        seg_q = _normalize_quality(meta.get("segmentation", ""))
        tag_q = _normalize_quality(meta.get("tagging", ""))
        out.extend(
            parse_tt_bound_group_sentences(
                txt,
                doc_id=f"blind_ap.{stem}",
                corpus="blind_apophthegmata",
                source_id="scriptorium-apophthegmata-blind-eval",
                is_gold_seg=seg_q in {"gold", "checked"},
                is_gold_tag=tag_q in {"gold", "checked"},
                seg_quality=seg_q,
                tag_quality=tag_q,
            )
        )
    return out


def load_sahidic_ot_tt_sentences(
    ot_zip: Path,
    *,
    blind_policy: BlindExclusionPolicy,
) -> list[ScriptoriumSentence]:
    """Load non-held-out Sahidic OT ``.tt`` chapters (strictly excluding blind OT)."""
    if not ot_zip.is_file():
        msg = f"missing sahidic OT zip: {ot_zip}"
        raise FileNotFoundError(msg)

    from zetodos_thomas.ingest.ot_swete import _TT_NAME_RE

    out: list[ScriptoriumSentence] = []
    with zipfile.ZipFile(ot_zip) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".tt"):
                continue
            base = Path(name).name
            m = _TT_NAME_RE.match(base)
            if not m:
                continue
            book, ch_s = m.group(2), m.group(3)
            chapter = int(ch_s)
            if blind_policy.is_excluded_ot_chapter(book, chapter):
                continue
            doc_id = f"ot.{book}.{chapter}"
            assert_clean_training_unit(
                doc_id,
                source_id="scriptorium-sahidic-ot",
                blind_policy=blind_policy,
            )
            txt = zf.read(name).decode("utf-8", errors="ignore")
            sents = parse_tt_bound_group_sentences(
                txt,
                doc_id=doc_id,
                corpus=f"ot.{book}",
                source_id="scriptorium-sahidic-ot",
                is_gold_seg=False,
                is_gold_tag=False,
                seg_quality="automatic",
                tag_quality="automatic",
            )
            for sent in sents:
                if not blind_policy.should_exclude_coptic_unit(
                    _sentence_to_dummy_unit(sent)
                ):
                    out.append(sent)
    return out


def _sentence_to_dummy_unit(sent: ScriptoriumSentence) -> CopticUnit:
    morphs: list[CopticMorpheme] = []
    for g_idx, grp in enumerate(sent.groups):
        for norm, lem, pos, lang in grp.morphemes:
            morphs.append(
                CopticMorpheme(
                    group_seq=g_idx,
                    norm=norm,
                    lemma=lem,
                    pos=pos,
                    lang=lang,
                )
            )
    text = " ".join(g.orig_group for g in sent.groups)
    return CopticUnit(
        unit_id=sent.doc_id,
        source_id=sent.source_id,
        book=sent.corpus,
        chapter=0,
        verse=0,
        original_text=text,
        normalized_text=text,
        morphemes=morphs,
    )
