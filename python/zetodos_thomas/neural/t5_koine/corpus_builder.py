# SPDX-License-Identifier: Apache-2.0
"""Zero-leakage trilingual + RAG corpus builder and semantic Coptic init for T5-Koine.

Strictly excludes:
- Gospel of Thomas (Dilley) & P.Oxy. witness transcriptions
- All gated default-excluded corpora (``GATED_DEFAULT_SOURCE_IDS``)
- Non-commercial (CC-BY-NC) or unknown-license literary files
- NT Holdout (41), NT Dev (51), and John 8:1-11 omission fixtures
- Locked ``blind-eval-v6-v1.json`` OT books/chapters/Swete refs/AP docs/5-grams
"""

from __future__ import annotations

import heapq
import html
import math
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from torch import Tensor

from zetodos_thomas.align.lemma_aligner import LexicalTranslationModel
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import (
    _TT_NAME_RE,
    load_ot_swete_pairs,
    parse_ot_chapter_tt,
)
from zetodos_thomas.ingest.paths import BLIND_SPLIT_V6_REL, resolve_nt_split_path
from zetodos_thomas.lexicon.ccl_lexicon import CclLexicon
from zetodos_thomas.morphology.coptic_analyzer import CopticAnalyzer
from zetodos_thomas.morphology.greek_inflector import GreekInflector
from zetodos_thomas.neural.accent_restorer import strip_greek_to_bare
from zetodos_thomas.neural.corpus import (
    _ASCII_OCR_RE,
    _extract_clause_subpairs,
    _is_clean_greek_sentence,
    normalize_greek_target,
    resolve_morpheme_loan_hint,
)
from zetodos_thomas.neural.t5_koine.tokenizer import (
    GRAM_CREL,
    GRAM_NEG,
    GRAM_NEG_EXIST,
    GRAM_NOM_HOMO,
    GRAM_NPROP,
    GRAM_VSTAT,
    LOAN_MARKER,
    RAG_ARROW,
    RAG_EXAMPLE_SEP,
    RAG_QUERY_SEP,
    TASK_COP_TO_ENG,
    TASK_COP_TO_GRC,
    TASK_ENG_TO_GRC,
    TASK_GRC_TO_COP,
    PhilTaTokenizer,
)
from zetodos_thomas.schemas.holdout import PassageRole
from zetodos_thomas.schemas.linguistic import CopticMorpheme, CopticUnit, GreekUnit
from zetodos_thomas.schemas.source import GATED_DEFAULT_SOURCE_IDS

_TEI_NS = "{http://www.tei-c.org/ns/1.0}"
_ATTR_RE = re.compile(r'([A-Za-z_:][A-Za-z0-9_:\-]*)="([^"]*)"')
_META_TAG_RE = re.compile(r"<meta\b([^>]*)>")
_VERSE_N_TAG_RE = re.compile(r"<verse_n\b([^>]*)>")
_LIT_TAG_RE = re.compile(r"<translation\b[^>]*>|</translation>|<norm\b[^>]*>")
_EDITORIAL_NOISE_RE = re.compile(
    r"\b(?:lacuna|folio|folios|missing|continues here|broken away|untranslated)\b",
    re.IGNORECASE,
)
_PIPE_BAR_RE = re.compile(r"\s*\|\s*")
_BRACKET_RE = re.compile(r"[\[\]<>]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_GREEK_CLEAN_TOKEN_RE = re.compile(r"[^\u0370-\u03ff\u1f00-\u1fff]")
_COPTIC_CHAR_RE = re.compile(r"[\u2c80-\u2cff\u03e2-\u03ef]")

_FORBIDDEN_LIT_DIRS: frozenset[str] = frozenset(
    {
        "thomas-gospel",
        "bible",
        "ap",
        "coptic-treebank",
    }
)
_FORBIDDEN_LIT_PREFIXES: tuple[str, ...] = (
    *sorted(GATED_DEFAULT_SOURCE_IDS),
    "sahidic.",
    "thomas",
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _clean_english(raw: str) -> str:
    txt = html.unescape(raw)
    if _EDITORIAL_NOISE_RE.search(txt):
        return ""
    txt = _PIPE_BAR_RE.sub(" ", txt)
    txt = _BRACKET_RE.sub("", txt)
    txt = txt.replace("…", " ").replace("...", " ")
    txt = _MULTI_SPACE_RE.sub(" ", txt).strip()
    if len(txt.split()) < 3 or len(txt) > 420:
        return ""
    return txt


def _is_open_license(meta_blob: str) -> bool:
    """Allow ONLY verified open CC-BY / CC-BY-SA / CC0 / Public Domain texts."""
    m = _META_TAG_RE.search(meta_blob[:6000])
    if m is None:
        return False
    attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(m.group(1))}
    lic = attrs.get("license", "").strip().lower()
    if not lic or "nc" in lic or "nd" in lic or "noncommercial" in lic:
        return False
    return (
        "creativecommons.org/licenses/by/" in lic
        or "creativecommons.org/licenses/by-sa/" in lic
        or "cc-by" in lic
        or "cc by" in lic
        or "public domain" in lic
        or "cc0" in lic
    )


_NEG_EXIST_FORMS = frozenset({"ⲙⲛ", "ⲙⲛⲧ", "ⲙⲛⲧⲉ", "ⲙⲙⲛ"})
_NEG_POS_SET = frozenset({"NEG", "ANEGAOR", "ANEGJUS", "ANEGOPT", "ACOND"})
_NOM_HOMO_FORMS = frozenset({"ⲡⲉ", "ϣⲉ", "ϩⲏⲧ", "ϣⲱⲧⲉ", "ϩⲉ", "ϫⲓ", "ⲣⲟ"})


def _append_gram_disambiguated(
    parts: list[str], norm: str, pos: str, *, use_gram_sentinels: bool
) -> None:
    """Append Coptic morpheme with surgical POS sentinels for key ambiguities."""
    if not use_gram_sentinels:
        parts.append(norm)
        return
    if pos == "EXIST" and norm in _NEG_EXIST_FORMS:
        parts.append(GRAM_NEG_EXIST)
        parts.append(norm)
    elif pos in _NEG_POS_SET:
        parts.append(GRAM_NEG)
        parts.append(norm)
    elif pos == "NPROP":
        parts.append(GRAM_NPROP)
        parts.append(norm)
    elif pos == "CREL":
        parts.append(GRAM_CREL)
        parts.append(norm)
    elif pos == "VSTAT":
        parts.append(norm)
        parts.append(GRAM_VSTAT)
    elif pos == "N" and norm in _NOM_HOMO_FORMS:
        parts.append(norm)
        parts.append(GRAM_NOM_HOMO)
    else:
        parts.append(norm)


def format_coptic_for_philta(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None = None,
    drop_punct: bool = False,
    drop_loans: bool = False,
    loan_drop_rng: random.Random | None = None,
    loan_drop_p: float = 0.0,
    use_gram_sentinels: bool = False,
) -> str:
    """Format clean morpheme-segmented native Sahidic Coptic (+ optional loans/POS).

    Keeps native Sahidic Coptic clean in native Unicode (zero Greekification
    false friends, zero static native ``<GLOSS>`` hints). Optionally attaches
    ``<extra_id_7> greek_lemma`` ONLY for unambiguous CCL Greek loanwords, and
    surgical grammatical sentinels ``<extra_id_8..13>`` for high-ambiguity POS.
    """
    parts: list[str] = []
    for m in morphemes:
        if m.pos == "PUNCT":
            if not drop_punct and m.norm.strip():
                parts.append(m.norm.strip())
            continue
        norm = normalize_coptic(m.norm).replace("\u2cff", "").strip()
        if not norm:
            continue
        _append_gram_disambiguated(
            parts, norm, m.pos, use_gram_sentinels=use_gram_sentinels
        )
        if ccl_lexicon is not None and not drop_loans:
            loan_g = resolve_morpheme_loan_hint(m, ccl_lexicon, v6_compound_rules=True)
            if loan_g:
                keep = True
                if loan_drop_rng is not None and loan_drop_p > 0.0:
                    if loan_drop_rng.random() < loan_drop_p:
                        keep = False
                if keep:
                    parts.append(LOAN_MARKER)
                    parts.append(loan_g.lower())
    return " ".join(parts)


def format_greek_natural_lower(g_unit: GreekUnit) -> str:
    """Format natural polytonic lowercase Greek matching PhilTa's 61.8M pretraining."""
    words: list[str] = []
    for tok in g_unit.tokens:
        raw = tok.surface or tok.normalized
        w = unicodedata.normalize("NFC", raw).strip()
        if not w:
            continue
        # Strip MorphGNT/Swete editorial punctuation noise while keeping clean polytonic
        w = w.strip("()[]{}<>«»\"'·.;;,!?—–-")
        if w:
            words.append(w.lower())
    return " ".join(words)


def restore_greek_casing_and_acute(
    greek_text: str,
    *,
    proper_bare_lemmas: set[str],
    normalize_acute: bool = True,
) -> str:
    """Restore canonical Koine proper-noun casing (and optional acute accent)."""
    if not greek_text:
        return ""
    text = normalize_greek_target(greek_text) if normalize_acute else greek_text
    out: list[str] = []
    for tok in text.split():
        bare = strip_greek_to_bare(tok)
        bare_s = bare.replace("ς", "σ")
        if bare and (bare in proper_bare_lemmas or bare_s in proper_bare_lemmas):
            tok = unicodedata.normalize("NFC", tok[0].upper() + tok[1:])
        out.append(tok)
    return " ".join(out)


def build_proper_bare_lemmas(
    *,
    morphgnt_all: Mapping[str, GreekUnit],
    nt_train_ids: set[str],
    inflector: GreekInflector | None = None,
    ccl_lexicon: CclLexicon | None = None,
) -> set[str]:
    """Build strictly train-derived set of bare lowercase Greek proper-noun forms."""
    proper: set[str] = set()
    common_lower: set[str] = set()
    for uid, gu in morphgnt_all.items():
        if uid not in nt_train_ids:
            continue
        for tok in gu.tokens:
            if tok.lemma and tok.lemma[0].islower():
                for form in (tok.lemma, tok.normalized, tok.surface):
                    if form:
                        b = strip_greek_to_bare(form)
                        if b:
                            common_lower.add(b)
                            common_lower.add(b.replace("ς", "σ"))
            elif tok.morph.pos == "N-" and tok.lemma and tok.lemma[0].isupper():
                for form in (tok.lemma, tok.normalized, tok.surface):
                    if form:
                        b = strip_greek_to_bare(form)
                        if len(b) >= 3:
                            proper.add(b)
                            proper.add(b.replace("ς", "σ"))
    if inflector is not None:
        for bk, (lem, pos) in inflector._known_lemmas.items():
            if pos in {"N-", "NPROP"} and lem and lem[0].isupper():
                if len(bk) >= 3:
                    proper.add(bk)
                b = strip_greek_to_bare(lem)
                if len(b) >= 3:
                    proper.add(b)
                    proper.add(b.replace("ς", "σ"))
        for surf, parses in inflector._surface_analyses.items():
            if parses and parses[0][0] and parses[0][0][0].isupper():
                b = strip_greek_to_bare(surf)
                if len(b) >= 3:
                    proper.add(b)
                    proper.add(b.replace("ς", "σ"))
    if ccl_lexicon is not None:
        for entries in ccl_lexicon._loanwords.values():
            for e in entries:
                if e.greek_lemma and e.greek_lemma[0].isupper():
                    b = strip_greek_to_bare(e.greek_lemma)
                    if len(b) >= 3:
                        proper.add(b)
                        proper.add(b.replace("ς", "σ"))
    # Never capitalize words that appear as lowercase common nouns/pronouns in NT
    proper -= common_lower
    return proper


@dataclass(frozen=True)
class BitextRecord:
    """One validated Coptic <-> Koine Greek parallel record."""

    unit_id: str
    domain: str  # "nt", "ot", "clause", "window"
    morphemes: tuple[CopticMorpheme, ...]
    coptic_clean: str
    greek_natural: str
    greek_ref_acute: str
    content_lemmas: frozenset[str] = frozenset()


@dataclass
class TrilingualPhilTaDataset:
    """Complete zero-leakage trilingual + RAG dataset bundle for PhilTa."""

    nt_train: list[BitextRecord]
    nt_dev: list[BitextRecord]
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]]
    ot_train: list[BitextRecord]
    clause_aug: list[BitextRecord]
    window_aug: list[BitextRecord]
    ccl_lex_cop_grc: list[tuple[str, str]]
    native_lex_cop_grc: list[tuple[str, str]]
    lit_cop_eng_pairs: list[tuple[str, str]]
    cop_eng_pairs: list[tuple[str, str]]
    eng_grc_pairs: list[tuple[str, str]]
    coptic_vocab_texts: list[str]
    proper_bare_lemmas: set[str]
    stats: dict[str, int] = field(default_factory=dict)


class CopticLemmaRetriever:
    """Fast offline content-lemma TF-IDF retriever over clean NT+OT records."""

    _CONTENT_POS = frozenset(
        {"N", "NPROP", "V", "VSTAT", "VIMP", "VBD", "ADV", "IMOD", "NUM"}
    )

    def __init__(
        self,
        records: Sequence[BitextRecord],
        *,
        max_df_frac: float = 0.08,
    ) -> None:
        self._records: list[BitextRecord] = list(records)
        self._is_nt: list[bool] = [r.domain == "nt" for r in records]
        n_docs = max(len(records), 1)
        max_df = max(25, int(max_df_frac * n_docs))
        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        for rec in records:
            tf = self._extract_terms(rec.morphemes)
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1
        self._idf: dict[str, float] = {
            t: math.log((n_docs + 1.0) / (c + 1.0)) + 1.0
            for t, c in df.items()
            if c <= max_df
        }
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, tf in enumerate(doc_tfs):
            sq = 0.0
            weights: list[tuple[str, float]] = []
            for term, cnt in tf.items():
                idf = self._idf.get(term)
                if idf is None:
                    continue
                w = (1.0 + math.log(cnt)) * idf
                weights.append((term, w))
                sq += w * w
            if sq <= 0.0:
                continue
            inv_norm = 1.0 / math.sqrt(sq)
            for term, w in weights:
                self._postings[term].append((idx, w * inv_norm))

    @classmethod
    def _extract_terms(cls, morphemes: Sequence[CopticMorpheme]) -> Counter[str]:
        terms: Counter[str] = Counter()
        prev_lem = ""
        for m in morphemes:
            pos_tag = m.pos
            if pos_tag not in cls._CONTENT_POS:
                continue
            lem = normalize_coptic(m.lemma or m.norm).replace("\u2cff", "").strip()
            if not lem:
                continue
            terms[f"C:{lem}"] += 1
            if prev_lem:
                terms[f"B:{prev_lem}_{lem}"] += 1
            prev_lem = lem
        return terms

    def retrieve(
        self,
        morphemes: Sequence[CopticMorpheme],
        *,
        top_k: int = 2,
        exclude_unit_id: str | None = None,
        min_score: float = 0.14,
    ) -> list[BitextRecord]:
        """Retrieve up to ``top_k`` closest parallel examples (excluding self)."""
        q_tf = self._extract_terms(morphemes)
        if not q_tf:
            return []
        q_weights: list[tuple[str, float]] = []
        q_sq = 0.0
        idf_map = self._idf
        for term, cnt in q_tf.items():
            idf = idf_map.get(term)
            if idf is None:
                continue
            w = (1.0 + math.log(cnt)) * idf
            q_weights.append((term, w))
            q_sq += w * w
        if q_sq <= 0.0:
            return []
        inv_norm = 1.0 / math.sqrt(q_sq)

        scores: dict[int, float] = {}
        postings = self._postings
        for term, qw in q_weights:
            qn = qw * inv_norm
            plist = postings.get(term)
            if not plist:
                continue
            for doc_idx, dw in plist:
                scores[doc_idx] = scores.get(doc_idx, 0.0) + qn * dw

        if not scores:
            return []
        is_nt = self._is_nt
        top_candidates = heapq.nlargest(
            top_k + 8,
            scores.items(),
            key=lambda kv: (kv[1] * (1.08 if is_nt[kv[0]] else 1.0), -kv[0]),
        )
        out: list[BitextRecord] = []
        seen_grc: set[str] = set()
        records = self._records
        for doc_idx, sc in top_candidates:
            if sc < min_score:
                break
            rec = records[doc_idx]
            if exclude_unit_id and rec.unit_id == exclude_unit_id:
                continue
            if rec.greek_natural in seen_grc:
                continue
            seen_grc.add(rec.greek_natural)
            out.append(rec)
            if len(out) >= top_k:
                break
        return out


def format_rag_source(
    query_coptic: str,
    demos: Sequence[BitextRecord],
) -> str:
    """Format in-context RAG prompt: ``<extra_id_0> [demos] <extra_id_6> query``."""
    if not demos:
        return f"{TASK_COP_TO_GRC} {query_coptic}"
    parts: list[str] = [TASK_COP_TO_GRC]
    for demo in demos:
        parts.append(RAG_EXAMPLE_SEP)
        parts.append(demo.coptic_clean)
        parts.append(RAG_ARROW)
        parts.append(demo.greek_natural)
    parts.append(RAG_QUERY_SEP)
    parts.append(query_coptic)
    return " ".join(parts)


def load_ot_brenton_english_map(
    ot_zip: Path,
    *,
    blind_policy: BlindExclusionPolicy | None = None,
) -> dict[str, str]:
    """Extract verse-level Brenton Public Domain English from ``sahidic.ot_TT.zip``."""
    out: dict[str, str] = {}
    with zipfile.ZipFile(ot_zip) as archive:
        for info in archive.infolist():
            m = _TT_NAME_RE.match(Path(info.filename).name)
            if m is None:
                continue
            book, chapter = m.group(2), int(m.group(3))
            if blind_policy is not None and blind_policy.is_excluded_ot_chapter(
                book, chapter
            ):
                continue
            txt = archive.read(info).decode("utf-8", errors="replace")
            for vm in _VERSE_N_TAG_RE.finditer(txt):
                attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(vm.group(1))}
                vs_s = attrs.get("verse_n", "").strip()
                tr_raw = attrs.get("translation", "").strip()
                if not vs_s.isdigit() or not tr_raw:
                    continue
                uid = f"ot.{book}.{chapter}.{int(vs_s)}"
                if blind_policy is not None and blind_policy.is_excluded_unit_id(uid):
                    continue
                eng = _clean_english(tr_raw)
                if eng:
                    out[uid] = eng
    return out


def load_open_scriptorium_literary_pairs(
    lit_root: Path,
    *,
    blind_policy: BlindExclusionPolicy | None = None,
    use_gram_sentinels: bool = False,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Load strictly CC-BY / CC-BY-SA non-biblical Sahidic Coptic <-> English pairs."""
    if not lit_root.is_dir():
        return [], []
    pairs: list[tuple[str, str]] = []
    coptic_texts: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for tt_path in sorted(lit_root.rglob("*.tt")):
        rel_parts = tt_path.relative_to(lit_root).parts
        top_dir = rel_parts[0].lower() if rel_parts else ""
        if top_dir in _FORBIDDEN_LIT_DIRS or top_dir.startswith(
            _FORBIDDEN_LIT_PREFIXES
        ):
            continue
        if "thomas" in "/".join(rel_parts).lower():
            continue
        text = tt_path.read_text(encoding="utf-8", errors="replace")
        if not _is_open_license(text):
            continue

        cur_eng: str | None = None
        cur_norms: list[str] = []
        cur_tagged: list[str] = []
        for match in _LIT_TAG_RE.finditer(text):
            tag = match.group(0)
            if tag.startswith("<translation"):
                attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(tag[12:-1])}
                cur_eng = _clean_english(attrs.get("translation", ""))
                cur_norms = []
                cur_tagged = []
            elif tag.startswith("</translation"):
                if cur_eng and len(cur_norms) >= 3:
                    cop_plain = " ".join(cur_norms)
                    cop_src = " ".join(cur_tagged)
                    if len(cur_norms) <= 95 and (
                        blind_policy is None
                        or not blind_policy.has_blocked_coptic_overlap(cop_plain)
                    ):
                        coptic_texts.append(cop_plain)
                        key = (cop_src, cur_eng.lower())
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            pairs.append(key)
                cur_eng = None
                cur_norms = []
                cur_tagged = []
            elif tag.startswith("<norm") and cur_eng is not None:
                attrs = {k: html.unescape(v) for k, v in _ATTR_RE.findall(tag[5:-1])}
                pos = attrs.get("pos", "")
                if pos == "PUNCT":
                    continue
                norm = (
                    normalize_coptic(attrs.get("norm", ""))
                    .replace("\u2cff", "")
                    .strip()
                )
                if norm and not _ASCII_OCR_RE.search(norm) and "..." not in norm:
                    cur_norms.append(norm)
                    _append_gram_disambiguated(
                        cur_tagged, norm, pos, use_gram_sentinels=use_gram_sentinels
                    )
    return pairs, coptic_texts


def load_ccl_coptic_english_pairs(ccl_xml: Path) -> list[tuple[str, str]]:
    """Extract clean ``(coptic_lemma, english_gloss)`` lexical entries from CCL XML."""
    if not ccl_xml.is_file():
        return []
    tree = ET.parse(ccl_xml)
    root = tree.getroot()
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in root.iter(f"{_TEI_NS}entry"):
        orths: list[str] = []
        for orth in entry.iter(f"{_TEI_NS}orth"):
            if orth.text:
                cleaned = normalize_coptic(orth.text).strip(" -⸗()[]·.,;")
                if cleaned and _COPTIC_CHAR_RE.search(cleaned):
                    orths.append(cleaned)
                    break
        if not orths:
            continue
        c_lem = orths[0]
        for quote in entry.iter(f"{_TEI_NS}quote"):
            lang = quote.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "")
            if lang != "en" or not quote.text:
                continue
            gloss = _MULTI_SPACE_RE.sub(" ", quote.text).strip().lower()
            if not gloss or len(gloss) > 120 or len(gloss.split()) > 16:
                continue
            key = (c_lem, gloss)
            if key not in seen:
                seen.add(key)
                out.append(key)
                break
    return out


def load_strongs_english_greek_pairs(strongs_xml: Path) -> list[tuple[str, str]]:
    """Extract clean ``(english_def, polytonic_greek_lemma)`` from Strong's XML."""
    if not strongs_xml.is_file():
        return []
    tree = ET.parse(strongs_xml)
    root = tree.getroot()
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in root.iter("entry"):
        greek_el = entry.find("greek")
        if greek_el is None:
            continue
        g_uni = unicodedata.normalize("NFC", greek_el.attrib.get("unicode", "")).strip()
        if not g_uni or " " in g_uni:
            continue
        def_el = entry.find("strongs_def")
        kjv_el = entry.find("kjv_def")
        raw_en = ""
        if def_el is not None and "".join(def_el.itertext()).strip():
            raw_en = "".join(def_el.itertext()).strip()
        elif kjv_el is not None and "".join(kjv_el.itertext()).strip():
            raw_en = "".join(kjv_el.itertext()).strip()
        en = _MULTI_SPACE_RE.sub(" ", raw_en).strip(" :-;.,").lower()
        if not en or len(en) > 140:
            continue
        key = (en, g_uni.lower())
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def build_trilingual_philta_dataset(
    *,
    repo_root: Path,
    coptic_analyzer: CopticAnalyzer,
    ccl_lexicon: CclLexicon,
    analyzer_inflector: GreekInflector | None = None,
    lexical_model: LexicalTranslationModel | None = None,
    use_blind_policy: bool = True,
    exclude_synoptic_thomas: bool = False,
    use_gram_sentinels: bool = False,
) -> TrilingualPhilTaDataset:
    """Build complete zero-leakage trilingual + RAG dataset for PhilTa."""
    root = repo_root.resolve()
    downloads = root / "data" / "downloads"
    split_path = resolve_nt_split_path(root)
    split = load_nt_split(split_path)

    blind_policy: BlindExclusionPolicy | None = None
    blind_split_path = root / BLIND_SPLIT_V6_REL
    if use_blind_policy and blind_split_path.is_file():
        blind_policy = resolve_blind_exclusion_policy(
            blind_split_path, downloads_dir=downloads, verify_integrity=True
        )

    nt_train_ids = clean_nt_train_ids(
        split, exclude_synoptic_thomas=exclude_synoptic_thomas
    )
    nt_dev_ids = {
        uid for p in split.passages if p.role is PassageRole.DEV for uid in p.unit_ids
    }
    nt_holdout_ids = {
        uid
        for p in split.passages
        if p.role is PassageRole.HOLDOUT
        for uid in p.unit_ids
    }
    excluded_nt = nt_dev_ids | nt_holdout_ids

    morphgnt_all = load_morphgnt_nt(downloads / "morphgnt-sblgnt")
    proper_bare = build_proper_bare_lemmas(
        morphgnt_all=morphgnt_all,
        nt_train_ids=nt_train_ids,
        inflector=analyzer_inflector,
        ccl_lexicon=ccl_lexicon,
    )

    # 1. Clean NT train & NT dev
    raw_nt = pair_horner_morphgnt(
        sword_root=downloads / "sword",
        morphgnt_dir=downloads / "morphgnt-sblgnt",
    )
    train_raw = [
        (c, g)
        for c, g in raw_nt
        if g.unit_id in nt_train_ids
        and (
            blind_policy is None
            or not (
                blind_policy.should_exclude_coptic_unit(c)
                or blind_policy.should_exclude_greek_text(
                    g.normalized_text, unit_id=g.unit_id
                )
            )
        )
    ]
    dev_raw = [(c, g) for c, g in raw_nt if g.unit_id in nt_dev_ids]

    analyzed_train_c = coptic_analyzer.analyze_units([c for c, _ in train_raw])
    analyzed_dev_c = coptic_analyzer.analyze_units([c for c, _ in dev_raw])

    nt_train: list[BitextRecord] = []
    clause_aug: list[BitextRecord] = []
    coptic_vocab_texts: list[str] = []

    for c_u, (_, g_u) in zip(analyzed_train_c, train_raw, strict=True):
        if blind_policy is not None and blind_policy.should_exclude_coptic_unit(c_u):
            continue
        assert_clean_training_unit(
            c_u.unit_id,
            source_id=c_u.source_id,
            excluded_ids=excluded_nt,
            blind_policy=blind_policy,
        )
        g_nat = format_greek_natural_lower(g_u)
        g_ref = normalize_greek_target(g_nat)
        c_plain = format_coptic_for_philta(c_u.morphemes, ccl_lexicon=None)
        c_str = format_coptic_for_philta(
            c_u.morphemes, ccl_lexicon=None, use_gram_sentinels=use_gram_sentinels
        )
        if not c_str or not g_nat:
            continue
        if len(c_u.morphemes) <= 3 and len(g_nat.split()) >= 10:
            continue
        nt_train.append(
            BitextRecord(
                unit_id=g_u.unit_id,
                domain="nt",
                morphemes=tuple(c_u.morphemes),
                coptic_clean=c_str,
                greek_natural=g_nat,
                greek_ref_acute=g_ref,
            )
        )
        coptic_vocab_texts.append(c_plain)
        for sub in _extract_clause_subpairs(c_u, g_u, "<DOM_NT>", unaccented=False):
            sub_c = format_coptic_for_philta(
                sub.coptic_morphemes,
                ccl_lexicon=None,
                use_gram_sentinels=use_gram_sentinels,
            )
            sub_g = sub.greek_target.lower()
            if sub_c and sub_g:
                clause_aug.append(
                    BitextRecord(
                        unit_id=sub.unit_id,
                        domain="clause",
                        morphemes=sub.coptic_morphemes,
                        coptic_clean=sub_c,
                        greek_natural=sub_g,
                        greek_ref_acute=normalize_greek_target(sub_g),
                    )
                )

    nt_dev: list[BitextRecord] = []
    nt_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    for c_u, (_, g_u) in zip(analyzed_dev_c, dev_raw, strict=True):
        g_nat = format_greek_natural_lower(g_u)
        c_str = format_coptic_for_philta(c_u.morphemes, ccl_lexicon=None)
        if c_str and g_nat:
            nt_dev.append(
                BitextRecord(
                    unit_id=g_u.unit_id,
                    domain="nt_dev",
                    morphemes=tuple(c_u.morphemes),
                    coptic_clean=c_str,
                    greek_natural=g_nat,
                    greek_ref_acute=normalize_greek_target(g_nat),
                )
            )
            nt_dev_units.append((c_u, g_u))

    # 2. Clean v6 Sahidic OT x Swete LXX + Brenton English triplets
    ot_zip = downloads / "sahidic-ot" / "sahidic.ot_TT.zip"
    swete_dir = downloads / "lxx-swete"
    ot_brenton = load_ot_brenton_english_map(ot_zip, blind_policy=blind_policy)
    raw_ot_pairs = load_ot_swete_pairs(
        tt_zip=ot_zip,
        swete_dir=swete_dir,
        recover_versification=True,
        v6_hygiene=True,
        blind_policy=blind_policy,
    )

    ot_train: list[BitextRecord] = []
    cop_eng_pairs: list[tuple[str, str]] = []
    eng_grc_pairs: list[tuple[str, str]] = []
    ot_seen_eng_uids: set[str] = set()

    for c_u, g_u in raw_ot_pairs:
        if any(
            "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
            for m in c_u.morphemes
            if m.pos != "PUNCT"
        ):
            continue
        g_nat = format_greek_natural_lower(g_u)
        if not g_nat or not _is_clean_greek_sentence(g_nat, strict_v6=True):
            continue
        if blind_policy is not None and (
            blind_policy.should_exclude_coptic_unit(c_u)
            or blind_policy.should_exclude_greek_text(g_nat, unit_id=g_u.unit_id)
        ):
            continue
        n_gw = len(g_nat.split())
        n_cm = sum(1 for m in c_u.morphemes if m.pos != "PUNCT")
        if n_gw >= 6 and (n_cm / max(n_gw, 1) < 0.45 or n_cm / max(n_gw, 1) > 4.5):
            continue
        c_plain = format_coptic_for_philta(c_u.morphemes, ccl_lexicon=None)
        c_str = format_coptic_for_philta(
            c_u.morphemes, ccl_lexicon=None, use_gram_sentinels=use_gram_sentinels
        )
        if not c_str:
            continue
        ot_train.append(
            BitextRecord(
                unit_id=g_u.unit_id,
                domain="ot",
                morphemes=tuple(c_u.morphemes),
                coptic_clean=c_str,
                greek_natural=g_nat,
                greek_ref_acute=normalize_greek_target(g_nat),
            )
        )
        coptic_vocab_texts.append(c_plain)
        eng = ot_brenton.get(c_u.unit_id)
        if eng:
            ot_seen_eng_uids.add(c_u.unit_id)
            cop_eng_pairs.append((c_str, eng.lower()))
            eng_grc_pairs.append((eng.lower(), g_nat))

    # Also add remaining clean Sahidic OT verses with Brenton English (e.g. Eccl)
    with zipfile.ZipFile(ot_zip) as archive:
        for info in archive.infolist():
            m = _TT_NAME_RE.match(Path(info.filename).name)
            if m is None:
                continue
            book, chapter = m.group(2), int(m.group(3))
            if blind_policy is not None and blind_policy.is_excluded_ot_chapter(
                book, chapter
            ):
                continue
            txt = archive.read(info).decode("utf-8", errors="replace")
            for _vs, cu in parse_ot_chapter_tt(txt, book=book, chapter=chapter).items():
                if cu.unit_id in ot_seen_eng_uids:
                    continue
                eng = ot_brenton.get(cu.unit_id)
                if not eng:
                    continue
                if blind_policy is not None and blind_policy.should_exclude_coptic_unit(
                    cu
                ):
                    continue
                c_plain = format_coptic_for_philta(cu.morphemes, ccl_lexicon=None)
                c_str = format_coptic_for_philta(
                    cu.morphemes,
                    ccl_lexicon=None,
                    use_gram_sentinels=use_gram_sentinels,
                )
                if c_plain and len(c_plain.split()) >= 3:
                    coptic_vocab_texts.append(c_plain)
                    cop_eng_pairs.append((c_str, eng.lower()))

    # Build consecutive 2-verse NT+OT windows for long-saying fluency (35..80 morphemes)
    window_aug: list[BitextRecord] = []
    for dom_name, seq in (("nt", nt_train), ("ot", ot_train)):
        by_ch: dict[tuple[str, int], list[tuple[int, BitextRecord]]] = defaultdict(list)
        for rec in seq:
            parts = rec.unit_id.split(".")
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                by_ch[(parts[0], int(parts[1]))].append((int(parts[2]), rec))
            elif (
                len(parts) == 4
                and parts[0] == "ot"
                and parts[2].isdigit()
                and parts[3].isdigit()
            ):
                by_ch[(parts[1], int(parts[2]))].append((int(parts[3]), rec))
        for _key, rows in sorted(by_ch.items()):
            rows.sort(key=lambda x: x[0])
            for i in range(0, len(rows) - 1, 2):
                v1, r1 = rows[i]
                v2, r2 = rows[i + 1]
                if v2 != v1 + 1:
                    continue
                comb_ms = (*r1.morphemes, *r2.morphemes)
                if not (28 <= len(comb_ms) <= 85):
                    continue
                window_aug.append(
                    BitextRecord(
                        unit_id=f"win.{r1.unit_id}+{v2}",
                        domain=f"win_{dom_name}",
                        morphemes=comb_ms,
                        coptic_clean=f"{r1.coptic_clean} {r2.coptic_clean}",
                        greek_natural=f"{r1.greek_natural} {r2.greek_natural}",
                        greek_ref_acute=f"{r1.greek_ref_acute} {r2.greek_ref_acute}",
                    )
                )

    # 3. Clean non-biblical CopticScriptorium literary corpora (CC-BY / CC-BY-SA only!)
    lit_pairs, lit_coptic = load_open_scriptorium_literary_pairs(
        downloads / "scriptorium-sahidic-lit",
        blind_policy=blind_policy,
        use_gram_sentinels=use_gram_sentinels,
    )
    lit_cop_eng_pairs: list[tuple[str, str]] = list(lit_pairs)
    cop_eng_pairs.extend(lit_pairs)
    coptic_vocab_texts.extend(lit_coptic)

    # 4. Non-reserved Apophthegmata Patrum Coptic <-> English
    ap_root = downloads / "apophthegmata-patrum"
    apop_eng_count = 0
    if ap_root.is_dir():
        for ap_u in load_apophthegmata_corpus(ap_root, blind_policy=blind_policy):
            c_plain = format_coptic_for_philta(ap_u.coptic.morphemes, ccl_lexicon=None)
            c_str = format_coptic_for_philta(
                ap_u.coptic.morphemes,
                ccl_lexicon=None,
                use_gram_sentinels=use_gram_sentinels,
            )
            if c_plain:
                coptic_vocab_texts.append(c_plain)
                if ap_u.english:
                    eng = _clean_english(ap_u.english)
                    if eng:
                        lit_cop_eng_pairs.append((c_str, eng.lower()))
                        cop_eng_pairs.append((c_str, eng.lower()))
                        apop_eng_count += 1

    # 5. CCL loanwords (cop -> grc), CCL Coptic -> English, Strong's English -> Greek
    ccl_lex_cop_grc: list[tuple[str, str]] = []
    seen_lex: set[tuple[str, str]] = set()
    for c_key, entries in sorted(ccl_lexicon._loanwords.items()):
        if not entries:
            continue
        c_norm = normalize_coptic(c_key).replace("\u2cff", "").strip()
        g_lem = entries[0].greek_lemma.strip().lower()
        if c_norm and g_lem and (c_norm, g_lem) not in seen_lex:
            seen_lex.add((c_norm, g_lem))
            ccl_lex_cop_grc.append((c_norm, g_lem))

    # 5b. High-precision empirical native Coptic -> Greek lexicon anchors
    native_lex_cop_grc: list[tuple[str, str]] = []
    if lexical_model is not None:
        seen_nat: set[tuple[str, str]] = set(seen_lex)
        for c_lem, cands in sorted(lexical_model._by_lemma.items()):
            c_norm = normalize_coptic(c_lem).replace("\u2cff", "").strip()
            if len(c_norm) < 2 or not cands:
                continue
            top = cands[0]
            if (
                top.prob_g_given_c >= 0.35
                and (top.count_nt + top.count_ot) >= 2
                and top.greek_pos in {"N-", "V-", "A-", "D-"}
                and top.greek_lemma
            ):
                g_l = top.greek_lemma.strip().lower()
                if g_l and (c_norm, g_l) not in seen_nat:
                    seen_nat.add((c_norm, g_l))
                    native_lex_cop_grc.append((c_norm, g_l))

    ccl_xml = downloads / "ccl-ddglc" / "Comprehensive_Coptic_Lexicon-v1.2-2020.xml"
    ccl_cop_eng = load_ccl_coptic_english_pairs(ccl_xml)
    cop_eng_pairs.extend(ccl_cop_eng)

    strongs_xml = downloads / "strongs-greek" / "strongsgreek.xml"
    strongs_eng_grc = load_strongs_english_greek_pairs(strongs_xml)
    eng_grc_pairs.extend(strongs_eng_grc)

    stats = {
        "nt_train": len(nt_train),
        "nt_dev": len(nt_dev),
        "ot_train": len(ot_train),
        "clause_aug": len(clause_aug),
        "window_aug": len(window_aug),
        "ccl_lex_cop_grc": len(ccl_lex_cop_grc),
        "native_lex_cop_grc": len(native_lex_cop_grc),
        "ot_brenton_eng": len(ot_brenton),
        "scriptorium_lit_cop_eng": len(lit_pairs),
        "apop_cop_eng": apop_eng_count,
        "ccl_cop_eng": len(ccl_cop_eng),
        "strongs_eng_grc": len(strongs_eng_grc),
        "total_cop_eng": len(cop_eng_pairs),
        "total_eng_grc": len(eng_grc_pairs),
        "coptic_vocab_texts": len(coptic_vocab_texts),
    }

    return TrilingualPhilTaDataset(
        nt_train=nt_train,
        nt_dev=nt_dev,
        nt_dev_units=nt_dev_units,
        ot_train=ot_train,
        clause_aug=clause_aug,
        window_aug=window_aug,
        ccl_lex_cop_grc=ccl_lex_cop_grc,
        native_lex_cop_grc=native_lex_cop_grc,
        lit_cop_eng_pairs=lit_cop_eng_pairs,
        cop_eng_pairs=cop_eng_pairs,
        eng_grc_pairs=eng_grc_pairs,
        coptic_vocab_texts=coptic_vocab_texts,
        proper_bare_lemmas=proper_bare,
        stats=stats,
    )


def build_semantic_coptic_inits(
    *,
    added_pieces: Sequence[tuple[int, str]],
    base_tokenizer: PhilTaTokenizer,
    base_embeddings: Tensor,
    ccl_lexicon: CclLexicon,
    lexical_model: LexicalTranslationModel | None = None,
    ccl_cop_eng: Sequence[tuple[str, str]] = (),
) -> tuple[dict[int, Tensor], int]:
    """Semantically initialize newly added Coptic token embeddings from PhilTa.

    Maps each Coptic subword (stripping leading ``▁``) to the weighted mean of
    its pretrained Greek & English PhilTa embeddings via:
      1. CCL Greek loanword lemma (highest weight)
      2. Empirical NT+OT ``LexicalTranslationModel`` top-3 Greek lemmas
      3. CCL Coptic -> English dictionary gloss words
    """
    emb_cpu = base_embeddings.detach().float().cpu()
    ccl_eng_map: dict[str, str] = {}
    for c_lem, en_gloss in ccl_cop_eng:
        ccl_eng_map.setdefault(c_lem, en_gloss)

    def _mean_philta_vec(text: str) -> Tensor | None:
        tids = [
            tid
            for tid in base_tokenizer.encode(text, add_eos=False)
            if 3 <= tid < base_tokenizer.base_vocab_size
        ]
        if not tids:
            return None
        return emb_cpu[tids].mean(dim=0)

    inits: dict[int, Tensor] = {}
    for new_id, piece in added_pieces:
        bare = normalize_coptic(piece.lstrip("\u2581")).strip()
        if len(bare) < 2:
            continue
        vecs: list[tuple[Tensor, float]] = []

        # 1. CCL Greek loanword
        entries = ccl_lexicon._loanwords.get(bare)
        if entries:
            v = _mean_philta_vec(entries[0].greek_lemma)
            if v is not None:
                vecs.append((v, 3.0))

        # 2. LexicalTranslationModel top aligned Greek lemmas
        if lexical_model is not None:
            cands = lexical_model._by_lemma.get(bare)
            if cands:
                for cand in cands[:3]:
                    if cand.prob_g_given_c >= 0.08 and cand.greek_lemma:
                        v = _mean_philta_vec(cand.greek_lemma)
                        if v is not None:
                            vecs.append((v, float(cand.prob_g_given_c) * 2.5))

        # 3. CCL English gloss
        en = ccl_eng_map.get(bare)
        if en:
            # Take first 4 content words of gloss
            short_en = " ".join(en.split()[:4])
            v = _mean_philta_vec(short_en)
            if v is not None:
                vecs.append((v, 1.0))

        if vecs:
            tot_w = sum(w for _, w in vecs)
            acc = sum(v * (w / tot_w) for v, w in vecs)
            assert isinstance(acc, Tensor)
            inits[new_id] = acc

    return inits, len(inits)


def make_task_pair(task_tok: str, src: str, tgt: str) -> tuple[str, str]:
    """Prefix ``src`` with a task sentinel token."""
    return f"{task_tok} {src}", tgt


__all__ = [
    "TASK_COP_TO_ENG",
    "TASK_COP_TO_GRC",
    "TASK_ENG_TO_GRC",
    "TASK_GRC_TO_COP",
    "BitextRecord",
    "CopticLemmaRetriever",
    "TrilingualPhilTaDataset",
    "build_proper_bare_lemmas",
    "build_semantic_coptic_inits",
    "build_trilingual_philta_dataset",
    "format_coptic_for_philta",
    "format_greek_natural_lower",
    "format_rag_source",
    "make_task_pair",
    "restore_greek_casing_and_acute",
]
