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
import json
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

from zetodos_thomas.align.lemma_aligner import (
    LexicalCandidate,
    LexicalTranslationModel,
)
from zetodos_thomas.ingest.apophthegmata import load_apophthegmata_corpus
from zetodos_thomas.ingest.blind_split import resolve_blind_exclusion_policy
from zetodos_thomas.ingest.bohairic_bible import (
    load_bohairic_nt_pairs,
    load_bohairic_ot_pairs,
)
from zetodos_thomas.ingest.holdouts import (
    BlindExclusionPolicy,
    assert_clean_training_unit,
    clean_nt_train_ids,
    load_nt_split,
)
from zetodos_thomas.ingest.koine_patristics import load_all_patristic_koine_sentences
from zetodos_thomas.ingest.morphgnt import load_morphgnt_nt, pair_horner_morphgnt
from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.ingest.ot_swete import (
    _TT_NAME_RE,
    load_ot_swete_pairs,
    parse_ot_chapter_tt,
    parse_swete_file,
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
    degreekify_coptic,
    greekify_coptic,
    normalize_greek_for_model,
    normalize_greek_target,
    resolve_morpheme_loan_hint,
    select_patristic_training_sentences,
    strip_swete_superscripts,
)
from zetodos_thomas.neural.t5_koine.tokenizer import (
    BOH_FALSE_FRIEND_PREFIX,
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
    TASK_UNACC_TO_GRC,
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
_DEMOTIC_ONLY_RE = re.compile(r"[ϣϥϧϩϫϭϯ]")
_GREEK_INFL_ENDINGS: tuple[str, ...] = (
    "ος",
    "ον",
    "ης",
    "ην",
    "ας",
    "αν",
    "οι",
    "αι",
    "ων",
    "ους",
)
_XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"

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


_COPTIC_STRIP_MARKS_RE = re.compile(r"[\u0304\u0305\ufe24-\ufe26\u2cff]")
_ROUGH_BREATHING_MARK = "\u0314"
_DEMOTIC_LETTERS = frozenset("ϣϥϧϩϫϭϯ")
_LV_EXCLUDED_SHORT = frozenset(
    {
        "των",
        "ανα",
        "οτε",
        "ατε",
        "ναι",
        "ωτε",
        "ητε",
        "αστε",
        "ανη",
        "οη",
        "παι",
        "επι",
        "αμα",
        "ωνε",
        "πνα",
        "κμμε",
    }
)


def build_greek_light_verb_stems(
    analyzer_inflector: GreekInflector | None,
    ccl_lexicon: CclLexicon | None,
) -> frozenset[str]:
    """Build pure Greek content stem set for Coptic rho-/ti- decompounding."""
    stems: set[str] = set()
    if analyzer_inflector is not None:
        for lem in analyzer_inflector._known_lemmas:
            b = strip_greek_to_bare(lem)
            if len(b) < 4:
                continue
            stems.add(b)
            if b.endswith(("αω", "εω", "οω")) and len(b) >= 5:
                root = b[:-2]
                stems.update((root, root + "α", root + "ε", root + "ει", root + "ω"))
            elif b.endswith("ομαι") and len(b) >= 6:
                root = b[:-4]
                stems.update((root, root + "ε", root + "ει"))
            elif b.endswith("ω"):
                root = b[:-1]
                stems.update((root, root + "ε", root + "ει"))
    if ccl_lexicon is not None:
        for c_k, entries in ccl_lexicon._loanwords.items():
            ck = _clean_coptic_norm(c_k, unified_script=True)
            if len(ck) >= 3 and not any(ch in _DEMOTIC_LETTERS for ch in ck):
                stems.add(ck)
            for e in entries:
                b = strip_greek_to_bare(e.greek_lemma)
                if len(b) < 3:
                    continue
                stems.add(b)
                if b.endswith(("αω", "εω", "οω")) and len(b) >= 4:
                    root = b[:-2]
                    stems.update((root + "α", root + "ε", root + "ει", root + "ω"))
                elif b.endswith("ω") and len(b) >= 4:
                    root = b[:-1]
                    stems.update((root + "ε", root + "ει"))
    stems.difference_update(_LV_EXCLUDED_SHORT)
    return frozenset(stems)


def split_coptic_light_verb(
    word: str,
    pos: str,
    greek_lv_stems: frozenset[str] | None,
) -> list[str]:
    """Decompound Coptic rho-/ti- + Greek stem into ``[prefix, stem]``.

    Implements the standard Coptic Scriptorium ``<morph>`` morphological split
    uniformly across NT, OT, literary, and Nag Hammadi texts so Greek stems
    always receive word-initial SentencePiece ``▁`` subwords without affecting
    native Coptic words like ``ραστε``, ``ϯτων``, or ``ρϩοτε``.
    """
    if (
        not greek_lv_stems
        or pos not in {"V", "VIMP", "VSTAT", "N"}
        or len(word) < 4
        or word[0] not in {"ρ", "ϯ"}
    ):
        return [word]
    stem = word[1:]
    stem_no_h = stem[1:] if stem.startswith("ϩ") and len(stem) >= 4 else stem
    if len(stem_no_h) < 3 or stem_no_h in _LV_EXCLUDED_SHORT:
        return [word]
    if any(ch in _DEMOTIC_LETTERS for ch in stem_no_h):
        return [word]
    cands = [stem_no_h]
    if stem_no_h.endswith("ι"):
        cands.append(stem_no_h[:-1] + "ει")
    if stem_no_h.endswith("ει"):
        cands.append(stem_no_h[:-2] + "εω")
        cands.append(stem_no_h[:-2] + "ε")
    if stem_no_h.endswith("ε"):
        cands.append(stem_no_h[:-1] + "ω")
        cands.append(stem_no_h[:-1] + "ομαι")
    if stem_no_h.endswith("α"):
        cands.append(stem_no_h + "ω")
    if any(c in greek_lv_stems for c in cands):
        return [word[0], stem]
    return [word]


def _greek_word_to_coptic_bare(word: str) -> str:
    """Convert polytonic Greek word to bare lowercase with rough breathing as hori.

    Implements the textbook Greek -> Coptic phonological correspondence where
    Greek initial rough breathing (e.g. ``ἑρμηνεία``, ``ὅλως``, ``ἡμέρα``,
    ``ὑβρίζω``) is spelled with Demotic hori (``ϩερμηνεια``, ``ϩολως``,
    ``ϩημερα``, ``ϩυβριζω``).
    """
    nfd = unicodedata.normalize("NFD", word.lower())
    base_seen = 0
    has_rough = False
    for ch in nfd:
        if unicodedata.combining(ch):
            if ch == _ROUGH_BREATHING_MARK and base_seen <= 2:
                has_rough = True
        else:
            base_seen += 1
            if base_seen > 2:
                break
    bare = strip_greek_to_bare(word)
    if not bare:
        return ""
    if has_rough and bare[0] in {"α", "ε", "η", "ι", "ο", "υ", "ω"}:
        return f"ϩ{bare}"
    return bare


def greek_sentence_to_coptic_bare(text: str) -> str:
    """Map polytonic Greek sentence to unaccented Greek with rough breathing -> hori."""
    return " ".join(w for tok in text.split() if (w := _greek_word_to_coptic_bare(tok)))


def _clean_coptic_norm(raw: str, *, unified_script: bool = False) -> str:
    """Normalize a Coptic morpheme and optionally unify its 24 Greek letters."""
    norm = _COPTIC_STRIP_MARKS_RE.sub("", normalize_coptic(raw)).strip()
    if not norm:
        return ""
    return greekify_coptic(norm) if unified_script else norm


def _levenshtein_bounded(a: str, b: str, max_d: int = 3) -> int:
    """Exact edit distance, early-exiting above ``max_d``."""
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        row_min = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            val = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            dp[j] = val
            prev = cur
            if val < row_min:
                row_min = val
        if row_min > max_d:
            return max_d + 1
    return dp[-1]


_NEG_EXIST_POSS: frozenset[str] = frozenset(
    {"ⲙⲛⲧ", "ⲙⲛⲧⲉ", "ⲙⲛⲧⲁ", "ⲙⲛⲧⲏ", "ⲙⲙⲛⲧ", "ⲙⲙⲛⲧⲉ", "ⲙⲙⲛⲧⲁ", "ⲙⲙⲛⲧⲏ"}
)
_POS_EXIST_POSS: frozenset[str] = frozenset(
    {"ⲟⲩⲛⲧ", "ⲟⲩⲛⲧⲉ", "ⲟⲩⲛⲧⲁ", "ⲟⲩⲛⲧⲏ", "ⲩⲛⲧ", "ⲩⲛⲧⲉ", "ⲩⲛⲧⲁ", "ⲩⲛⲧⲏ"}
)


@dataclass
class SahidicCanonicalizer:
    """Zero-Thomas general Sahidic / Subakhmimic orthographic & existential normalizer.

    Built strictly from clean NT+OT training frequencies, CCL v1.2 direct headword
    variants, and the train-derived bare Greek vocabulary:
      1. Separates negative existential ``ⲙⲛ`` (``POS=EXIST``) as authentic Sahidic
         ``ⲙⲙⲛ`` (eliminating the ``EXIST`` vs. ``PREP`` polarity homograph).
      2. Reverses regular labial assimilation (``ϩⲉⲙ`` -> ``ϩⲉⲛ``, ``ⲟⲩⲙ`` -> ``ⲟⲩⲛ``).
      3. Maps strictly OOV/rare manuscript spellings (e.g. Subakhmimic a/o vowel
         alternation, ``ⲉⲉⲓ -> ⲁⲓ``, geminated ``ⲙⲙⲛ- -> ⲙⲛ-``, itacism, direct
         CCL orth variants, and rare non-stative construct states) onto their
         well-attested canonical Sahidic form without ever touching valid Greek words.
    """

    corpus_freq: dict[str, int]
    corpus_pos: dict[str, dict[str, int]]
    ccl_var_to_head: dict[str, str]
    ccl_heads: frozenset[str]
    greek_bare_vocab: frozenset[str]

    def _is_valid_greek_word(self, coptic_word: str) -> bool:
        g = greekify_coptic(coptic_word)
        if not g:
            return False
        if g in self.greek_bare_vocab or g.lstrip("ϩ") in self.greek_bare_vocab:
            return True
        if len(g) >= 5 and g[0] in {"ρ", "ϯ"}:
            rest = g[1:]
            if (
                rest in self.greek_bare_vocab
                or rest.lstrip("ϩ") in self.greek_bare_vocab
            ):
                return True
        return False

    @staticmethod
    def _looks_greek_inflected(coptic_word: str) -> bool:
        g = greekify_coptic(coptic_word)
        return (
            len(g) >= 5
            and _DEMOTIC_ONLY_RE.search(g) is None
            and g.endswith(_GREEK_INFL_ENDINGS)
        )

    @classmethod
    def build(
        cls,
        *,
        train_records: Sequence[BitextRecord],
        ccl_xml: Path,
        greek_bare_vocab: set[str] | frozenset[str],
    ) -> SahidicCanonicalizer:
        """Construct canonicalizer strictly from clean training bitext + CCL XML."""
        freq: Counter[str] = Counter()
        pos_map: dict[str, Counter[str]] = defaultdict(Counter)
        for rec in train_records:
            for m in rec.morphemes:
                if m.pos == "PUNCT":
                    continue
                n = _clean_coptic_norm(m.norm, unified_script=False)
                if n:
                    freq[n] += 1
                    pos_map[n][m.pos] += 1

        gbv = frozenset(greek_bare_vocab)
        tmp = cls(
            corpus_freq=dict(freq),
            corpus_pos={k: dict(v) for k, v in pos_map.items()},
            ccl_var_to_head={},
            ccl_heads=frozenset(),
            greek_bare_vocab=gbv,
        )

        var_to_head: dict[str, str] = {}
        heads: set[str] = set()
        if ccl_xml.is_file():
            tree = ET.parse(ccl_xml)
            for ent in tree.getroot().iter(f"{_TEI_NS}entry"):
                forms: list[str] = []
                for fm in ent.findall(f"{_TEI_NS}form"):
                    if fm.attrib.get("type", "") in {"compound", "idiom"}:
                        continue
                    for orth in fm.findall(f"{_TEI_NS}orth"):
                        if not orth.text:
                            continue
                        raw = orth.text.strip()
                        if not raw or " " in raw:
                            continue
                        fc = _clean_coptic_norm(
                            raw.replace("-", "").replace("=", "").replace("⸗", ""),
                            unified_script=False,
                        )
                        if fc and _COPTIC_CHAR_RE.search(fc):
                            forms.append(fc)
                if not forms:
                    continue
                best_f = max(forms, key=lambda x: (freq[x], x == forms[0]))
                heads.add(best_f)
                for f in forms:
                    if (
                        f != best_f
                        and freq[f] == 0
                        and freq[best_f] >= 2
                        and _levenshtein_bounded(f, best_f, max_d=2) <= 2
                    ):
                        if tmp._looks_greek_inflected(f) and (
                            greekify_coptic(f).replace("ει", "ι")
                            != greekify_coptic(best_f).replace("ει", "ι")
                        ):
                            continue
                        if tmp._is_valid_greek_word(f):
                            gf = greekify_coptic(f).lstrip("ϩ")
                            gb = greekify_coptic(best_f).lstrip("ϩ")
                            if (
                                gf.replace("ει", "ι") != gb.replace("ει", "ι")
                                or freq[best_f] < 10
                            ):
                                continue
                        var_to_head.setdefault(f, best_f)

        return cls(
            corpus_freq=dict(freq),
            corpus_pos={k: dict(v) for k, v in pos_map.items()},
            ccl_var_to_head=var_to_head,
            ccl_heads=frozenset(heads),
            greek_bare_vocab=gbv,
        )

    def canonicalize(self, norm: str, lemma: str, pos: str) -> str:
        """Canonicalize one Coptic morpheme surface form in Coptic script."""
        if pos == "EXIST":
            if norm in {"ⲙⲛ", "ⲙⲙⲛ"}:
                return "ⲙⲙⲛ"
            if norm in _NEG_EXIST_POSS:
                return "ⲙⲙⲛⲧ"
            if norm in {"ⲟⲩⲛ", "ⲩⲛ", "ⲟⲩⲙ"}:
                return "ⲟⲩⲛ"
            if norm in _POS_EXIST_POSS:
                return "ⲟⲩⲛⲧ"
            if norm.startswith("ⲙⲛ"):
                return f"ⲙ{norm}"
            if norm.startswith("ⲩⲛ"):
                return f"ⲟ{norm}"
            if norm.startswith(("ⲙⲙⲛ", "ⲟⲩⲛ")):
                return norm
        if norm == "ϩⲉⲙ" and pos == "ART":
            return "ϩⲉⲛ"
        if len(norm) < 3:
            return norm

        cf_norm = self.corpus_freq.get(norm, 0)
        if pos == "PPERO" and lemma == "ⲛⲧⲱⲧⲛ" and len(norm) >= 4 and cf_norm <= 2:
            return "ⲧⲏⲩⲧⲛ"
        is_grk = self._is_valid_greek_word(norm)

        # Rare non-stative construct/pronominal verb or aphaeretic noun -> lemma
        if (
            lemma
            and lemma != norm
            and pos not in {"VSTAT", "NPROP", "PUNCT"}
            and not is_grk
        ):
            cf_lem = self.corpus_freq.get(lemma, 0)
            ed = _levenshtein_bounded(norm, lemma, max_d=3)
            if (
                (
                    cf_norm <= 1
                    and ed <= 2
                    and (cf_lem >= 10 or (cf_norm == 0 and lemma in self.ccl_heads))
                )
                or (
                    pos == "V"
                    and cf_norm <= 5
                    and (
                        (ed <= 2 and cf_lem >= 15 * max(cf_norm, 1))
                        or (
                            ed <= 3
                            and len(lemma) >= 6
                            and cf_lem >= 20 * max(cf_norm, 1)
                        )
                    )
                )
                or (pos == "N" and cf_norm <= 4 and lemma == f"ⲉ{norm}" and cf_lem >= 8)
            ):
                return lemma

        if cf_norm >= 2:
            return norm

        # Direct CCL orthographic variant (never override a known distinct lemma)
        if norm in self.ccl_var_to_head:
            cand = self.ccl_var_to_head[norm]
            if not lemma or lemma == norm or lemma == cand:
                return cand

        # General OOV Sahidic / Subakhmimic phonological resolution
        cands: list[tuple[int, str]] = []
        if norm.startswith("ⲙⲙⲛ") and len(norm) >= 5:
            c = norm[1:]
            if self.corpus_freq.get(c, 0) >= 5:
                cands.append((self.corpus_freq[c], c))
        if "ⲉⲉⲓ" in norm:
            for rep in ("ⲁⲓ", "ⲉⲓ"):
                c = norm.replace("ⲉⲉⲓ", rep)
                if self.corpus_freq.get(c, 0) >= 5:
                    cands.append((self.corpus_freq[c], c))

        min_itac_freq = 10 if is_grk else 5
        for m_it in re.finditer("ⲉⲓ", norm):
            c = norm[: m_it.start()] + "ⲓ" + norm[m_it.end() :]
            if (
                self.corpus_freq.get(c, 0) >= min_itac_freq
                and self.corpus_pos.get(c, {}).get(pos, 0) >= 2
            ):
                cands.append((self.corpus_freq[c], c))
        for m_it in re.finditer("ⲓ", norm):
            if m_it.start() > 0 and norm[m_it.start() - 1] == "ⲉ":
                continue
            c = norm[: m_it.start()] + "ⲉⲓ" + norm[m_it.end() :]
            if (
                self.corpus_freq.get(c, 0) >= min_itac_freq
                and self.corpus_pos.get(c, {}).get(pos, 0) >= 2
            ):
                cands.append((self.corpus_freq[c], c))

        if (
            pos != "VSTAT"
            and not is_grk
            and not self._looks_greek_inflected(norm)
            and len(norm) >= 4
        ):
            for i, ch in enumerate(norm):
                if ch in {"ⲁ", "ⲟ"}:
                    alt = "ⲟ" if ch == "ⲁ" else "ⲁ"
                    c1 = norm[:i] + alt + norm[i + 1 :]
                    for c in (c1, c1.replace("ⲓ", "ⲉⲓ"), c1.replace("ⲉⲓ", "ⲓ")):
                        if (
                            c != norm
                            and self.corpus_freq.get(c, 0) >= 5
                            and self.corpus_pos.get(c, {}).get(pos, 0) >= 2
                        ):
                            cands.append((self.corpus_freq[c], c))

        if cands:
            cands.sort(key=lambda kv: (-kv[0], kv[1]))
            return cands[0][1]
        return norm

    def save_json(self, path: Path) -> Path:
        """Persist canonicalizer state inside a checkpoint directory."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1",
            "corpus_freq": self.corpus_freq,
            "corpus_pos": self.corpus_pos,
            "ccl_var_to_head": self.ccl_var_to_head,
            "ccl_heads": sorted(self.ccl_heads),
            "greek_bare_vocab": sorted(self.greek_bare_vocab),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: Path) -> SahidicCanonicalizer:
        """Load persisted canonicalizer from a checkpoint directory."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            corpus_freq={str(k): int(v) for k, v in raw["corpus_freq"].items()},
            corpus_pos={
                str(k): {str(pk): int(pv) for pk, pv in pv_map.items()}
                for k, pv_map in raw["corpus_pos"].items()
            },
            ccl_var_to_head={str(k): str(v) for k, v in raw["ccl_var_to_head"].items()},
            ccl_heads=frozenset(str(x) for x in raw["ccl_heads"]),
            greek_bare_vocab=frozenset(str(x) for x in raw["greek_bare_vocab"]),
        )


def split_oov_derivational_prefix(
    raw_coptic: str,
    pos: str,
    canonicalizer: SahidicCanonicalizer | None,
    *,
    max_compound_freq: int = 2,
    depth: int = 0,
) -> list[str]:
    """Decompound OOV/rare productive Sahidic ``ⲣⲉϥ-``, ``ⲙⲛⲧ-``, ``ⲁⲧ-`` nouns.

    Implements textbook Sahidic derivational morphology (Layton §118-121) uniformly:
      - ``ⲣⲉϥ-`` (agentive nominalizer, e.g. ``ⲣⲉϥⲡⲱϣ`` -> ``ⲣⲉϥ ⲡⲱϣ``)
      - ``ⲙⲛⲧ-`` (abstract nominalizer, e.g. ``ⲙⲛⲧⲥϩⲓⲙⲉ`` -> ``ⲙⲛⲧ ⲥϩⲓⲙⲉ``; never
        splits ``NUM`` numerals like ``ⲙⲛⲧⲥⲛⲟⲟⲩⲥ`` or short stems like ``ⲙⲛⲧⲣⲉ``)
      - ``ⲁⲧ-`` (privative prefix, e.g. ``ⲁⲧⲛⲟⲃⲉ`` -> ``ⲁⲧ ⲛⲟⲃⲉ``; never splits
        valid Greek words like ``ⲁⲧⲟⲡⲟⲥ``)

    By default (``max_compound_freq=2``), attested frequent compounds keep their
    whole-word embeddings at inference while OOV/rare compounds split cleanly
    into ``[prefix, attested_stem]``. Passing a high ``max_compound_freq`` during
    training augmentation exposes attested compositional compounds in split form
    so the encoder learns productive composition for all three prefixes.
    """
    if (
        canonicalizer is None
        or pos in {"NPROP", "NUM", "EXIST", "PUNCT"}
        or canonicalizer.corpus_freq.get(raw_coptic, 0) > max_compound_freq
    ):
        return [raw_coptic]

    def _resolve_stem(raw_stem: str, min_cf: int, pos_hint: str) -> str | None:
        if canonicalizer.corpus_freq.get(raw_stem, 0) >= min_cf:
            return raw_stem
        cand = canonicalizer.canonicalize(raw_stem, "", pos_hint)
        if cand != raw_stem and canonicalizer.corpus_freq.get(cand, 0) >= min_cf:
            return cand
        if raw_stem.endswith("ⲉ") and len(raw_stem) >= 4:
            trimmed = raw_stem[:-1]
            if canonicalizer.corpus_freq.get(trimmed, 0) >= max(min_cf, 5):
                return trimmed
        return None

    # 1. Agentive ⲣⲉϥ- + attested stem (len >= 2)
    if pos in {"N", "A", "V"} and raw_coptic.startswith("ⲣⲉϥ") and len(raw_coptic) >= 5:
        stem = _resolve_stem(raw_coptic[3:], min_cf=3, pos_hint="V")
        if stem is not None:
            return ["ⲣⲉϥ", stem]

    # 2. Abstract ⲙⲛⲧ- + attested stem (len >= 3; excludes ⲙⲛⲧⲣⲉ and NUM compounds)
    if pos in {"N", "A"} and raw_coptic.startswith("ⲙⲛⲧ") and len(raw_coptic) >= 6:
        raw_stem = raw_coptic[3:]
        stem = _resolve_stem(raw_stem, min_cf=3, pos_hint="N")
        if stem is not None:
            if (
                depth == 0
                and stem.startswith(("ⲁⲧ", "ⲣⲉϥ"))
                and canonicalizer.corpus_freq.get(stem, 0) <= max_compound_freq
            ):
                sub = split_oov_derivational_prefix(
                    stem,
                    pos,
                    canonicalizer,
                    max_compound_freq=max_compound_freq,
                    depth=1,
                )
                return ["ⲙⲛⲧ", *sub]
            return ["ⲙⲛⲧ", stem]
        if depth == 0 and raw_stem.startswith(("ⲁⲧ", "ⲣⲉϥ")):
            sub = split_oov_derivational_prefix(
                raw_stem,
                pos,
                canonicalizer,
                max_compound_freq=max_compound_freq,
                depth=1,
            )
            if len(sub) >= 2:
                return ["ⲙⲛⲧ", *sub]

    # 3. Privative ⲁⲧ- + attested native lexical stem (len >= 3; skips Greek loans)
    if (
        pos in {"N", "A", "V", "VSTAT"}
        and raw_coptic.startswith("ⲁⲧ")
        and len(raw_coptic) >= 5
        and not canonicalizer._is_valid_greek_word(raw_coptic)
        and not canonicalizer._looks_greek_inflected(raw_coptic)
    ):
        stem = _resolve_stem(raw_coptic[2:], min_cf=5, pos_hint="N")
        if stem is not None:
            pos_c = canonicalizer.corpus_pos.get(stem, {})
            lex_hits = sum(pos_c.get(p, 0) for p in ("N", "V", "VSTAT", "A"))
            if lex_hits >= 3:
                return ["ⲁⲧ", stem]

    return [raw_coptic]


def split_oov_ji_light_verb(
    raw_coptic: str,
    pos: str,
    canonicalizer: SahidicCanonicalizer | None,
) -> list[str]:
    """Decompound OOV/hapax Sahidic ``ϫⲓ`` ("take") + attested noun compounds.

    Mirrors ``split_coptic_light_verb`` (rho-/ti- + Greek stems) for productive
    native ``ϫⲓ + N`` compounds (e.g. ``ϫⲓⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ`` -> ``ϫⲓ ⲕⲗⲏⲣⲟⲛⲟⲙⲓⲁ``,
    ``ϫⲓⲛⲟⲩⲛⲉ`` -> ``ϫⲓ ⲛⲟⲩⲛⲉ``, ``ϫⲓⲉⲣⲱⲧⲉ`` -> ``ϫⲓ ⲉⲣⲱⲧⲉ``) that would
    otherwise shatter into unrelated Greek subwords. Attested ``ϫⲓ*`` lemmas
    (``cf >= 2``) and proper nouns are untouched.
    """
    if (
        canonicalizer is None
        or pos not in {"V", "VIMP", "VSTAT", "N"}
        or not raw_coptic.startswith("ϫⲓ")
        or len(raw_coptic) < 6
        or canonicalizer.corpus_freq.get(raw_coptic, 0) > 1
    ):
        return [raw_coptic]
    stem = raw_coptic[2:]
    if (
        canonicalizer.corpus_freq.get(stem, 0) >= 5
        and canonicalizer.corpus_pos.get(stem, {}).get("N", 0) >= 3
    ):
        return ["ϫⲓ", stem]
    return [raw_coptic]


def format_coptic_for_philta(
    morphemes: Sequence[CopticMorpheme],
    *,
    ccl_lexicon: CclLexicon | None = None,
    drop_punct: bool = False,
    drop_loans: bool = False,
    loan_drop_rng: random.Random | None = None,
    loan_drop_p: float = 0.0,
    use_gram_sentinels: bool = False,
    unified_script: bool = False,
    greek_lv_stems: frozenset[str] | None = None,
    canonicalizer: SahidicCanonicalizer | None = None,
    split_oov_derivational: bool = False,
) -> str:
    """Format clean morpheme-segmented Sahidic Coptic (+ optional unified script).

    When ``unified_script=True``, maps the 24 Greek-derived Coptic letters to
    bare lowercase Greek (preserving the 7 Demotic letters ``ϣ ϥ ϧ ϩ ϫ ϭ ϯ``),
    drops punctuation uniformly, and emits zero ``<extra_id_7>`` loanword or
    ``<extra_id_8..13>`` POS sentinels so native and loanword tokens share one
    consistent learning representation. When ``canonicalizer`` is provided,
    applies zero-Thomas Sahidic/Subakhmimic orthographic & existential
    canonicalization before script unification. When ``greek_lv_stems`` is also
    provided, uniformly decompounds Coptic rho-/ti- + Greek stem compounds so
    every Greek stem receives word-initial SentencePiece ``▁`` subwords.
    """
    eff_drop_punct = True if unified_script else drop_punct
    eff_drop_loans = True if unified_script else drop_loans
    eff_gram = False if unified_script else use_gram_sentinels
    parts: list[str] = []
    for m in morphemes:
        if m.pos == "PUNCT":
            if not eff_drop_punct and m.norm.strip():
                parts.append(m.norm.strip())
            continue
        raw_c = _clean_coptic_norm(m.norm, unified_script=False)
        if not raw_c:
            continue
        if canonicalizer is not None:
            raw_lem = _clean_coptic_norm(m.lemma, unified_script=False)
            raw_c = canonicalizer.canonicalize(raw_c, raw_lem, m.pos)
        deriv_pieces = (
            split_oov_derivational_prefix(raw_c, m.pos, canonicalizer)
            if (unified_script and split_oov_derivational)
            else [raw_c]
        )
        raw_pieces: list[str] = []
        for dp in deriv_pieces:
            if unified_script:
                raw_pieces.extend(split_oov_ji_light_verb(dp, m.pos, canonicalizer))
            else:
                raw_pieces.append(dp)
        for rp in raw_pieces:
            norm = greekify_coptic(rp) if unified_script else rp
            if not norm:
                continue
            if unified_script and greek_lv_stems is not None:
                parts.extend(split_coptic_light_verb(norm, m.pos, greek_lv_stems))
            else:
                _append_gram_disambiguated(
                    parts, norm, m.pos, use_gram_sentinels=eff_gram
                )
        if ccl_lexicon is not None and not eff_drop_loans:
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


_GREEK_ELISION_NORM = str.maketrans(
    {"\u02bc": "\u2019", "\u1fbd": "\u2019", "\u1fbf": "\u2019"}
)


def format_greek_natural_lower(g_unit: GreekUnit) -> str:
    """Format natural polytonic lowercase Greek matching PhilTa's 61.8M pretraining."""
    words: list[str] = []
    for tok in g_unit.tokens:
        raw = tok.surface or tok.normalized
        w = unicodedata.normalize("NFC", raw).translate(_GREEK_ELISION_NORM).strip()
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
    ot_dev: list[BitextRecord] = field(default_factory=list)
    ot_dev_units: list[tuple[CopticUnit, GreekUnit]] = field(default_factory=list)
    unacc_grc_pairs: list[tuple[str, str]] = field(default_factory=list)
    greek_bare_vocab: set[str] = field(default_factory=set)
    greek_lv_stems: frozenset[str] = frozenset()
    ccl_cop_eng_pairs: list[tuple[str, str]] = field(default_factory=list)
    ot_cop_eng_pairs: list[tuple[str, str]] = field(default_factory=list)
    ccl_bridged_cop_grc: list[tuple[str, str]] = field(default_factory=list)
    ccl_native_lemmas: list[str] = field(default_factory=list)
    ccl_native_words: frozenset[str] = field(default_factory=frozenset)
    norm_to_dominant_lemma: dict[str, str] = field(default_factory=dict)
    sahidic_canonicalizer: SahidicCanonicalizer | None = None
    boh_nt_train: list[BitextRecord] = field(default_factory=list)
    boh_ot_train: list[BitextRecord] = field(default_factory=list)
    boh_false_friends: dict[str, list[str]] = field(default_factory=dict)
    skip_extra_deriv_words: frozenset[str] = field(default_factory=frozenset)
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
    unified_script: bool = False,
    greek_lv_stems: frozenset[str] | None = None,
    canonicalizer: SahidicCanonicalizer | None = None,
    split_oov_derivational: bool = False,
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
                raw_cop = _clean_coptic_norm(
                    attrs.get("norm", ""), unified_script=False
                )
                if canonicalizer is not None and raw_cop:
                    raw_lem = _clean_coptic_norm(
                        attrs.get("lemma", ""), unified_script=False
                    )
                    raw_cop = canonicalizer.canonicalize(raw_cop, raw_lem, pos)
                deriv_pieces = (
                    split_oov_derivational_prefix(raw_cop, pos, canonicalizer)
                    if (unified_script and split_oov_derivational and raw_cop)
                    else ([raw_cop] if raw_cop else [])
                )
                raw_pieces: list[str] = []
                for dp in deriv_pieces:
                    if unified_script:
                        raw_pieces.extend(
                            split_oov_ji_light_verb(dp, pos, canonicalizer)
                        )
                    else:
                        raw_pieces.append(dp)
                for rp in raw_pieces:
                    norm = greekify_coptic(rp) if unified_script else rp
                    if norm and not _ASCII_OCR_RE.search(norm) and "..." not in norm:
                        if unified_script and greek_lv_stems is not None:
                            split_toks = split_coptic_light_verb(
                                norm, pos, greek_lv_stems
                            )
                            cur_norms.extend(split_toks)
                            cur_tagged.extend(split_toks)
                        else:
                            cur_norms.append(norm)
                            _append_gram_disambiguated(
                                cur_tagged,
                                norm,
                                pos,
                                use_gram_sentinels=(
                                    False if unified_script else use_gram_sentinels
                                ),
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
        sahidic_orths: list[str] = []
        fallback_orths: list[str] = []
        for fm in entry.findall(f"{_TEI_NS}form"):
            if fm.attrib.get("type", "") in {"compound", "idiom"}:
                continue
            geos = {
                u.text.strip()
                for u in fm.findall(f"{_TEI_NS}usg")
                if u.attrib.get("type") == "geo" and u.text
            }
            for orth in fm.findall(f"{_TEI_NS}orth"):
                if orth.text:
                    cleaned = normalize_coptic(orth.text).strip(" -⸗()[]·.,;")
                    if cleaned and _COPTIC_CHAR_RE.search(cleaned):
                        if not geos or "S" in geos:
                            sahidic_orths.append(cleaned)
                        elif not geos or (geos & {"L", "A"}):
                            fallback_orths.append(cleaned)
                        break
        orths = sahidic_orths or fallback_orths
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


_CCL_ENG_META_RE = re.compile(
    r"\b(?:prefix|suffix|pronoun|copula|particle|article|preposition|conjunction|"
    r"interjection|auxiliary|conjugation|morpheme|plur\.|sing\.|sg\.|pl\.|masc\.|"
    r"fem\.|pers\.|meaning unknown|unknown meaning)\b|\[\?\]|^\d+$|^\d+\s*\(",
    re.IGNORECASE,
)
_COPTIC_CONTENT_POS: frozenset[str] = frozenset(
    {"N", "NPROP", "V", "VSTAT", "VIMP", "VBD", "ADV"}
)
_COPTIC_LEXICAL_POS: frozenset[str] = _COPTIC_CONTENT_POS | {"NUM", "IMOD"}
_COPTIC_FUNC_POS: frozenset[str] = frozenset(
    {
        "ART",
        "PREP",
        "PPERS",
        "PPERO",
        "PPOS",
        "PPERI",
        "PDEM",
        "PINT",
        "PIND",
        "CONJ",
        "CCIRC",
        "CREL",
        "CFOC",
        "APST",
        "AFUT",
        "FUT",
        "AOPT",
        "AAOR",
        "APREC",
        "ACOND",
        "ACAUS",
        "ANEGAOR",
        "ANEGJUS",
        "ANEGOPT",
        "NEG",
        "COP",
        "PTC",
        "EXIST",
        "IMOD",
        "PRON",
    }
)


def is_clean_ccl_english_gloss(
    raw_coptic: str,
    gloss: str,
    *,
    corpus_freq: Mapping[str, int],
    max_corpus_freq: int = 15,
) -> bool:
    """Return True iff ``(raw_coptic, gloss)`` is a clean rare-word lexical gloss.

    Excludes short particles (``len < 3``), high-frequency corpus words already
    richly supervised by contextual NT+OT bitext (``corpus_freq >= 15``),
    grammar meta-descriptions, pure numeral digits, and uncertain ``[?]`` tags.
    """
    if len(raw_coptic) < 3 or corpus_freq.get(raw_coptic, 0) >= max_corpus_freq:
        return False
    return _CCL_ENG_META_RE.search(gloss) is None


def is_content_dominant_coptic(
    raw_coptic: str,
    corpus_pos: Mapping[str, Mapping[str, int]],
) -> bool:
    """Return True iff ``raw_coptic`` is lexical-dominant (content/NUM/IMOD)."""
    pos_c = corpus_pos.get(raw_coptic)
    if not pos_c:
        return True
    tot = sum(pos_c.values())
    if tot < 5:
        return True
    lex_ratio = sum(pos_c.get(p, 0) for p in _COPTIC_LEXICAL_POS) / float(tot)
    return lex_ratio >= 0.65


def is_clean_native_lex_pair(
    raw_coptic: str,
    top_cand: LexicalCandidate,
    *,
    corpus_freq: Mapping[str, int],
    corpus_pos: Mapping[str, Mapping[str, int]],
) -> bool:
    """Return True iff ``(raw_coptic, top_cand)`` is safe as a single-sense anchor.

    Blocks noisy one-way alignments (``prob_c_given_g < 0.08`` or ``count < 3``),
    negated-prefix polarity mismatches (``ⲧⲙ*`` -> affirmative verb), and
    polysemous high-frequency corpus words (``cf >= 25``) whose secondary senses
    must be learned from contextual bitext rather than collapsed to one gloss.
    Allows multi-char lexicalized prepositions/particles (e.g. ``ϩⲓⲱⲧ -> ἐνδύω``,
    ``ϩⲓⲧⲟⲩⲛ -> πλησίον``) when bidirectionally well-supported.
    """
    if (
        len(raw_coptic) < 2
        or not top_cand.greek_lemma
        or top_cand.greek_pos not in {"N-", "V-", "A-", "D-"}
        or top_cand.prob_g_given_c < 0.35
    ):
        return False
    tot_aln = float(top_cand.count_nt + top_cand.count_ot)
    if top_cand.prob_c_given_g < 0.08 or tot_aln < 3.0:
        return False
    cf = corpus_freq.get(raw_coptic, 0)
    if raw_coptic.startswith("ⲧⲙ") and cf <= 10:
        return False
    ok_pos = is_content_dominant_coptic(raw_coptic, corpus_pos) or (
        len(raw_coptic) >= 4
        and top_cand.prob_g_given_c >= 0.45
        and top_cand.prob_c_given_g >= 0.08
        and tot_aln >= 5.0
    )
    if not ok_pos:
        return False
    if cf >= 25:
        return (
            top_cand.prob_g_given_c >= 0.70
            and top_cand.prob_c_given_g >= 0.15
            and (tot_aln / float(max(cf, 1))) >= 0.25
        )
    return True


def load_ccl_native_words(
    ccl_xml: Path,
    *,
    ccl_loan_cops: set[str] | frozenset[str] = frozenset(),
    unified_script: bool = True,
) -> frozenset[str]:
    """Return attested non-loanword native Coptic forms from CCL v1.2 XML.

    Used during unified tokenizer construction so native Coptic words whose
    spellings end in Greek-like suffixes (e.g. ``ⲙⲉⲉⲩⲉ``, ``ⲧⲟⲩⲛⲟⲥ``,
    ``ⲣⲟⲉⲓⲥ``, ``ⲟⲩⲟⲉⲓ``, ``ⲧⲟⲉⲓⲥ``) are never falsely skipped as Greek loans.
    """
    if not ccl_xml.is_file():
        return frozenset()
    tree = ET.parse(ccl_xml)
    out: set[str] = set()
    for ent in tree.getroot().iter(f"{_TEI_NS}entry"):
        is_loan = False
        for el in ent.iter(f"{_TEI_NS}lang"):
            if el.text and "greek" in el.text.lower():
                is_loan = True
                break
        if not is_loan:
            for et in ent.iter(f"{_TEI_NS}etym"):
                if "grc" in "".join(et.itertext()).lower():
                    is_loan = True
                    break
        if is_loan:
            continue
        for fm in ent.findall(f"{_TEI_NS}form"):
            for orth in fm.findall(f"{_TEI_NS}orth"):
                if not orth.text:
                    continue
                fc = _clean_coptic_norm(
                    orth.text.replace("-", "").replace("=", "").replace("⸗", ""),
                    unified_script=False,
                )
                if fc and _COPTIC_CHAR_RE.search(fc) and fc not in ccl_loan_cops:
                    out.add(greekify_coptic(fc) if unified_script else fc)
    return frozenset(out)


def is_clean_ccl_loanword_pair(
    raw_coptic: str,
    greek_lemma: str,
    *,
    corpus_freq: Mapping[str, int],
    corpus_pos: Mapping[str, Mapping[str, int]],
    lexical_model: LexicalTranslationModel | None,
) -> bool:
    """Exclude short/function-word/empirically contradicted CCL loanword homographs."""
    if len(raw_coptic) < 3:
        return False
    cf = corpus_freq.get(raw_coptic, 0)
    pos_c = corpus_pos.get(raw_coptic, {})
    tot_pos = sum(pos_c.values())
    func_ratio = sum(pos_c.get(p, 0) for p in _COPTIC_FUNC_POS) / float(max(tot_pos, 1))
    emp = (
        lexical_model._by_lemma.get(raw_coptic, []) if lexical_model is not None else []
    )
    g_bare = strip_greek_to_bare(greek_lemma)
    emp_match = any(strip_greek_to_bare(e.greek_lemma) == g_bare for e in emp[:5])
    if tot_pos >= 10 and func_ratio >= 0.50 and not emp_match:
        return False
    if cf >= 15 and emp and not emp_match:
        return False
    return True


def load_ccl_native_greek_bridge(
    *,
    ccl_xml: Path,
    strongs_pairs: Sequence[tuple[str, str]],
    analyzer_inflector: GreekInflector | None,
    ccl_loan_cops: set[str],
    existing_native_cops: set[str],
    corpus_freq: Mapping[str, int],
    greek_bare_vocab: set[str],
    greek_lemma_freq: Mapping[str, int] | None = None,
    unified_script: bool = True,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Build a POS-verified rare native Coptic -> Greek bridge from CCL x Strong's.

    Also returns clean native CCL headwords (unified script) for unshattered
    rare-word tokenization. Strictly excludes Greek loanwords and high-frequency
    biblical words (``corpus_freq >= 15``) so empirical NT+OT senses are untouched.
    """
    if not ccl_xml.is_file():
        return [], []

    def _grc_pos(g: str) -> str:
        if analyzer_inflector is None:
            return ""
        _, mf, _ = analyzer_inflector.analyze_surface(g)[0]
        p = mf.pos or ""
        return p[0] if p and p[0] in {"N", "V", "A"} else ""

    eng_pos_to_grc: dict[tuple[str, str], list[str]] = defaultdict(list)
    for en, grc in strongs_pairs:
        if " " in grc or len(grc) < 3:
            continue
        gp = _grc_pos(grc)
        if not gp:
            continue
        low = en.lower()
        # Extract literal primary gloss before "i.e." plus non-figurative clarification
        # after "i.e." (e.g. "a fox, i.e. (figuratively)..." -> "fox";
        # "an earthenware vessel, i.e. jar" -> "jar").
        segs = [re.split(r"\bi\.e\.|[;:]|\bfig\.", low)[0]]
        if "i.e." in low:
            after_ie = re.split(r"[;:]|\bfig\.", low.split("i.e.", 1)[1])[0]
            if not any(
                tag in after_ie for tag in ("figurativ", "metaphor", "implication")
            ):
                segs.append(after_ie)
        for seg in segs:
            for chunk in seg.split(","):
                w = re.sub(r"\(.*?\)", "", chunk).strip()
                w = (
                    re.sub(r"^to\s+", "", w).strip()
                    if gp == "V"
                    else re.sub(r"^(?:a|an|the)\s+", "", w).strip()
                )
                w = w.strip(" \"'.,;:-")
                if w and " " not in w and len(w) >= 3 and re.fullmatch(r"[a-z]+", w):
                    if grc not in eng_pos_to_grc[(w, gp)]:
                        eng_pos_to_grc[(w, gp)].append(grc)

    def _grc_rank(g: str) -> int:
        if not greek_lemma_freq:
            return 0
        return greek_lemma_freq.get(strip_greek_to_bare(g), 0)

    clean_eng = {
        k: sorted(list(dict.fromkeys(v)), key=lambda g: -_grc_rank(g))
        for k, v in eng_pos_to_grc.items()
        if len(set(v)) <= 2
    }

    def _ccl_pos(raw_pos: str) -> str:
        pl = raw_pos.lower()
        if "subst" in pl or "nomen" in pl:
            return "N"
        if "vb" in pl or "verb" in pl:
            return "V"
        if "adj" in pl:
            return "A"
        return ""

    tree = ET.parse(ccl_xml)
    best_by_lem: dict[str, tuple[int, int, str]] = {}
    order_idx = 0
    native_lemmas: list[str] = []
    seen_lems: set[str] = set()

    for ent in tree.getroot().iter(f"{_TEI_NS}entry"):
        forms: list[tuple[str, int]] = []
        for fm in ent.findall(f"{_TEI_NS}form"):
            if fm.attrib.get("type", "") in {"compound", "idiom"}:
                continue
            geos = {
                u.text.strip()
                for u in fm.findall(f"{_TEI_NS}usg")
                if u.attrib.get("type") == "geo" and u.text
            }
            if geos and not (geos & {"S", "L", "A"}):
                continue
            is_sah = 1 if (not geos or "S" in geos) else 0
            for orth in fm.findall(f"{_TEI_NS}orth"):
                if not orth.text:
                    continue
                raw = orth.text.strip()
                if not raw or " " in raw:
                    continue
                fc = _clean_coptic_norm(
                    raw.replace("-", "").replace("=", "").replace("⸗", ""),
                    unified_script=False,
                )
                if fc and len(fc) >= 2 and "ϧ" not in fc and _COPTIC_CHAR_RE.search(fc):
                    forms.append((fc, is_sah))
        if not forms:
            continue
        lem = max(
            forms,
            key=lambda x: (corpus_freq.get(x[0], 0), x[1], x == forms[0]),
        )[0]
        g_lem_check = greekify_coptic(lem)
        is_grk = (
            lem in ccl_loan_cops
            or g_lem_check in greek_bare_vocab
            or g_lem_check.lstrip("ϩ") in greek_bare_vocab
        )
        if is_grk:
            continue

        lem_out = greekify_coptic(lem) if unified_script else lem

        if lem in existing_native_cops or corpus_freq.get(lem, 0) >= 15:
            if lem_out and lem_out not in seen_lems:
                seen_lems.add(lem_out)
                native_lemmas.append(lem_out)
            continue

        pos_el = ent.find(f".//{_TEI_NS}pos")
        cp = _ccl_pos(pos_el.text.strip() if pos_el is not None and pos_el.text else "")
        if not cp:
            continue
        engs = [
            el.text.strip()
            for el in ent.iter()
            if el.attrib.get(_XML_LANG_ATTR) == "en"
            and el.text
            and el.text.strip()
            and _CCL_ENG_META_RE.search(el.text.strip()) is None
        ]
        hits: list[str] = []
        for eg in engs[:2]:
            prim = re.split(r"[;:]", eg.lower())[0]
            for chunk in prim.split(","):
                w = re.sub(r"\(.*?\)", "", chunk).strip()
                w = (
                    re.sub(r"^to\s+", "", w).strip()
                    if cp == "V"
                    else re.sub(r"^(?:a|an|the)\s+", "", w).strip()
                )
                if (w, cp) in clean_eng:
                    hits.extend(clean_eng[(w, cp)][:1])
        if hits and lem_out:
            cand_g = hits[0].lower()
            cand_rank = _grc_rank(cand_g)
            prev = best_by_lem.get(lem_out)
            if prev is None or cand_rank > prev[0]:
                best_by_lem[lem_out] = (cand_rank, order_idx, cand_g)
                order_idx += 1
        if engs and lem_out and lem_out not in seen_lems:
            seen_lems.add(lem_out)
            native_lemmas.append(lem_out)

    bridged: list[tuple[str, str]] = [
        (lem_out, g_lem)
        for lem_out, (_, _, g_lem) in sorted(
            best_by_lem.items(), key=lambda kv: kv[1][1]
        )
    ]

    # Prioritize bridged rare lemmas first, then remaining glossed native lemmas
    bridged_lemmas = list(dict.fromkeys(c for c, _ in bridged))
    bridged_set = set(bridged_lemmas)
    ordered_lemmas = [
        *bridged_lemmas,
        *[lem for lem in native_lemmas if lem not in bridged_set],
    ]
    return bridged, ordered_lemmas


_BOH_FF_STOP_GREEK: frozenset[str] = frozenset(
    {
        "ο",
        "η",
        "το",
        "και",
        "δε",
        "εν",
        "εις",
        "αυτος",
        "οτι",
        "μη",
        "ου",
        "γαρ",
        "εκ",
        "απο",
        "προς",
        "επι",
        "δια",
        "μετα",
        "κατα",
        "υπο",
        "παρα",
        "περι",
        "εγω",
        "συ",
        "ος",
        "ειμι",
        "αλλα",
        "ουν",
        "ινα",
        "ως",
        "τε",
        "μεν",
    }
)


def detect_bohairic_false_friends(
    *,
    sahidic_records: Sequence[BitextRecord],
    bohairic_records: Sequence[BitextRecord],
    greek_bare_vocab: set[str] | frozenset[str],
    analyzer_inflector: GreekInflector | None = None,
    min_sah_count: int = 2,
    min_boh_count: int = 5,
    max_sem_cosine: float = 0.25,
    min_skew_boh_count: int = 40,
    min_skew_ratio: float = 4.5,
    max_skew_cosine: float = 0.70,
) -> dict[str, list[str]]:
    """Detect Sahidic<->Bohairic false friends strictly from clean train bitext.

    Computes lemmatized Greek co-occurrence PMI vectors for every non-Greek
    word shared between Sahidic and Bohairic training sets and isolates:
      1. Semantic false friends whose aligned Greek lemma distributions are
         divergent (e.g. ``ϫο`` "sow" vs "say", ``βωκ`` "go" vs "servant",
         ``ϩωου`` "rain" vs "evil", ``ϫωμ`` "generation" vs "book", ``ις``
         "Jesus" vs "behold", ``ϩοτε`` "fear" vs "when", ``των`` "where" vs
         "arise", ``ϯπι`` "kiss" vs "loins", ``ωμς`` "bury" vs "baptize").
      2. High-frequency Bohairic dialect replacements that heavily outnumber a
         specialized/polysemous Sahidic homograph (e.g. ``εϩοου``: Bohairic
         "day" 1,000x vs Sahidic "cattle/day" 53x, 24x per-verse skew).

    Returns ``{word: [top_bohairic_greek_lemmas...]}`` for isolated words so
    Bohairic occurrences can be prefixed with ``BOH_FALSE_FRIEND_PREFIX`` while
    all verified true cognates and Greek loanwords remain shared.
    """
    if not sahidic_records or not bohairic_records:
        return {}

    lem_cache: dict[str, str] = {}

    def _get_greek_lemmas(text: str) -> set[str]:
        out: set[str] = set()
        for tok in text.split():
            cached = lem_cache.get(tok)
            if cached is None:
                if analyzer_inflector is not None:
                    lem, _, _ = analyzer_inflector.analyze_surface(tok)[0]
                    b = strip_greek_to_bare(lem) if lem else strip_greek_to_bare(tok)
                else:
                    b = strip_greek_to_bare(tok)
                cached = b if (len(b) >= 2 and b not in _BOH_FF_STOP_GREEK) else ""
                lem_cache[tok] = cached
            if cached:
                out.add(cached)
        return out

    def _count_cooc(
        records: Sequence[BitextRecord],
    ) -> tuple[int, Counter[str], Counter[str], dict[str, Counter[str]]]:
        w_cnt: Counter[str] = Counter()
        g_cnt: Counter[str] = Counter()
        wg_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        for rec in records:
            ws = set(rec.coptic_clean.split())
            gs = _get_greek_lemmas(rec.greek_natural)
            for g in gs:
                g_cnt[g] += 1
            for w in ws:
                w_cnt[w] += 1
                for g in gs:
                    wg_cnt[w][g] += 1
        return len(records), w_cnt, g_cnt, wg_cnt

    sn, sw, sg, swg = _count_cooc(sahidic_records)
    bn, bw, bg, bwg = _count_cooc(bohairic_records)

    def _pmi_vec(
        w: str,
        n_docs: int,
        w_cnt: Counter[str],
        g_cnt: Counter[str],
        wg_cnt: dict[str, Counter[str]],
    ) -> dict[str, float]:
        wc = w_cnt[w]
        vec: dict[str, float] = {}
        for g, c in wg_cnt[w].items():
            if c < 2:
                continue
            p = c / float(wc)
            if p < 0.06:
                continue
            lift = (c * float(n_docs)) / float(wc * max(g_cnt[g], 1))
            if lift < 1.8:
                continue
            vec[g] = math.log(lift) * p
        return vec

    def _vec_cos(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / max(na * nb, 1e-9)

    isolated: dict[str, list[str]] = {}
    for w in sorted(set(sw) & set(bw)):
        if len(w) < 2:
            continue
        has_demotic = any(ch in _DEMOTIC_LETTERS for ch in w)
        # Keep true multi-char Greek loanwords shared across both dialects
        if not has_demotic and len(w) >= 4 and w in greek_bare_vocab:
            continue
        sc, bc = sw[w], bw[w]
        if sc < min_sah_count or bc < min_boh_count:
            continue
        sv = _pmi_vec(w, sn, sw, sg, swg)
        bv = _pmi_vec(w, bn, bw, bg, bwg)
        cos = _vec_cos(sv, bv)
        freq_skew = (bc / float(max(bn, 1))) / max(sc / float(max(sn, 1)), 1e-9)
        s_top = sorted(sv.items(), key=lambda kv: (-kv[1], kv[0]))
        b_top = sorted(bv.items(), key=lambda kv: (-kv[1], kv[0]))

        is_sem_ff = (
            bool(s_top)
            and bool(b_top)
            and cos < max_sem_cosine
            and b_top[0][1] >= 0.35
            and s_top[0][1] >= 0.25
        )
        is_skew_ff = (
            bc >= min_skew_boh_count
            and freq_skew >= min_skew_ratio
            and cos < max_skew_cosine
        )
        if is_sem_ff or is_skew_ff:
            isolated[w] = [g for g, _ in b_top[:2]]
    return isolated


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
    unified_script: bool = False,
    split_light_verbs: bool = False,
    use_sahidic_canon: bool = False,
    ot_dev_size: int = 0,
    include_unacc_greek: bool = False,
    include_bohairic: bool = False,
    split_oov_derivational: bool = False,
    isolate_bohairic_false_friends: bool = False,
) -> TrilingualPhilTaDataset:
    """Build complete zero-leakage trilingual + RAG dataset for PhilTa."""
    root = repo_root.resolve()
    downloads = root / "data" / "downloads"
    split_path = resolve_nt_split_path(root)
    split = load_nt_split(split_path)
    lv_stems: frozenset[str] | None = (
        build_greek_light_verb_stems(analyzer_inflector, ccl_lexicon)
        if (unified_script and split_light_verbs)
        else None
    )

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
        c_plain = format_coptic_for_philta(
            c_u.morphemes,
            ccl_lexicon=None,
            unified_script=unified_script,
            greek_lv_stems=lv_stems,
        )
        c_str = format_coptic_for_philta(
            c_u.morphemes,
            ccl_lexicon=None,
            use_gram_sentinels=use_gram_sentinels,
            unified_script=unified_script,
            greek_lv_stems=lv_stems,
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
                unified_script=unified_script,
                greek_lv_stems=lv_stems,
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
        c_str = format_coptic_for_philta(
            c_u.morphemes,
            ccl_lexicon=None,
            unified_script=unified_script,
            greek_lv_stems=lv_stems,
        )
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

    ot_candidates: list[tuple[CopticUnit, GreekUnit, BitextRecord, str]] = []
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
        c_plain = format_coptic_for_philta(
            c_u.morphemes,
            ccl_lexicon=None,
            unified_script=unified_script,
            greek_lv_stems=lv_stems,
        )
        c_str = format_coptic_for_philta(
            c_u.morphemes,
            ccl_lexicon=None,
            use_gram_sentinels=use_gram_sentinels,
            unified_script=unified_script,
            greek_lv_stems=lv_stems,
        )
        if not c_str:
            continue
        rec = BitextRecord(
            unit_id=g_u.unit_id,
            domain="ot",
            morphemes=tuple(c_u.morphemes),
            coptic_clean=c_str,
            greek_natural=g_nat,
            greek_ref_acute=normalize_greek_target(g_nat),
        )
        ot_candidates.append((c_u, g_u, rec, c_plain))

    # Optional stratified held-out OT dev split carved strictly out of ot_train
    # (disjoint from locked blind-eval-v6-v1.json) for unbiased multi-domain selection.
    ot_dev_uid_set: set[str] = set()
    if ot_dev_size > 0 and ot_candidates:
        by_book: dict[str, list[int]] = defaultdict(list)
        for idx, (_cu, gu, _rec, _cp) in enumerate(ot_candidates):
            parts = gu.unit_id.split(".")
            bk = parts[1] if len(parts) >= 2 else gu.unit_id
            # Prefer clean medium-length verses (8..40 words) for reliable eval
            if 6 <= len(_rec.greek_natural.split()) <= 36:
                by_book[bk].append(idx)
        books_sorted = sorted(by_book.keys())
        per_book = max(1, math.ceil(ot_dev_size / max(len(books_sorted), 1)))
        picked_idxs: list[int] = []
        for bk in books_sorted:
            idxs = by_book[bk]
            if not idxs:
                continue
            step = max(1, len(idxs) // per_book)
            picked_idxs.extend(idxs[::step][:per_book])
        picked_idxs = sorted(set(picked_idxs))
        if len(picked_idxs) > ot_dev_size:
            stride = len(picked_idxs) / float(ot_dev_size)
            picked_idxs = [picked_idxs[int(i * stride)] for i in range(ot_dev_size)]
        for idx in picked_idxs:
            ot_dev_uid_set.add(ot_candidates[idx][1].unit_id)

    ot_train: list[BitextRecord] = []
    ot_dev: list[BitextRecord] = []
    ot_dev_units: list[tuple[CopticUnit, GreekUnit]] = []
    cop_eng_pairs: list[tuple[str, str]] = []
    eng_grc_pairs: list[tuple[str, str]] = []
    ot_seen_eng_uids: set[str] = set(ot_dev_uid_set)

    for c_u, g_u, rec, c_plain in ot_candidates:
        if g_u.unit_id in ot_dev_uid_set:
            ot_dev.append(
                BitextRecord(
                    unit_id=rec.unit_id,
                    domain="ot_dev",
                    morphemes=rec.morphemes,
                    coptic_clean=rec.coptic_clean,
                    greek_natural=rec.greek_natural,
                    greek_ref_acute=rec.greek_ref_acute,
                )
            )
            ot_dev_units.append((c_u, g_u))
            continue
        ot_train.append(rec)
        coptic_vocab_texts.append(c_plain)
        eng = ot_brenton.get(c_u.unit_id)
        if eng:
            ot_seen_eng_uids.add(c_u.unit_id)
            cop_eng_pairs.append((rec.coptic_clean, eng.lower()))
            eng_grc_pairs.append((eng.lower(), rec.greek_natural))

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
                c_plain = format_coptic_for_philta(
                    cu.morphemes,
                    ccl_lexicon=None,
                    unified_script=unified_script,
                    greek_lv_stems=lv_stems,
                )
                c_str = format_coptic_for_philta(
                    cu.morphemes,
                    ccl_lexicon=None,
                    use_gram_sentinels=use_gram_sentinels,
                    unified_script=unified_script,
                    greek_lv_stems=lv_stems,
                )
                if c_plain and len(c_plain.split()) >= 3:
                    coptic_vocab_texts.append(c_plain)
                    cop_eng_pairs.append((c_str, eng.lower()))

    # 2b. Optional zero-leakage CC-BY-SA Bohairic NT & OT (aligned to MorphGNT/Swete)
    boh_nt_train: list[BitextRecord] = []
    boh_ot_train: list[BitextRecord] = []
    if include_bohairic:
        boh_dir = downloads / "bohairic-bible"
        ot_dev_keys: set[tuple[str, int, int]] = set()
        for r in ot_dev:
            parts = r.unit_id.split(".")
            if (
                len(parts) >= 4
                and parts[0] == "ot"
                and parts[2].isdigit()
                and parts[3].isdigit()
            ):
                ot_dev_keys.add((parts[1], int(parts[2]), int(parts[3])))

        boh_nt_raw = load_bohairic_nt_pairs(
            boh_dir / "bohairic.nt_TT.zip",
            morphgnt_all,
            allowed_nt_ids=nt_train_ids,
            blind_policy=blind_policy,
        )
        for c_u, g_u in boh_nt_raw:
            base_uid = c_u.unit_id.removeprefix("boh.nt.")
            assert_clean_training_unit(
                base_uid,
                source_id=c_u.source_id,
                excluded_ids=excluded_nt,
                blind_policy=blind_policy,
            )
            if any(
                "..." in m.norm or _ASCII_OCR_RE.search(m.norm)
                for m in c_u.morphemes
                if m.pos != "PUNCT"
            ):
                continue
            g_nat = format_greek_natural_lower(g_u)
            if not g_nat or not _is_clean_greek_sentence(g_nat, strict_v6=True):
                continue
            c_str = format_coptic_for_philta(
                c_u.morphemes,
                ccl_lexicon=None,
                drop_punct=True,
                use_gram_sentinels=False,
                unified_script=unified_script,
                greek_lv_stems=lv_stems,
                canonicalizer=None,
            )
            if not c_str or "..." in c_str:
                continue
            boh_nt_train.append(
                BitextRecord(
                    unit_id=c_u.unit_id,
                    domain="boh_nt",
                    morphemes=tuple(c_u.morphemes),
                    coptic_clean=c_str,
                    greek_natural=g_nat,
                    greek_ref_acute=normalize_greek_target(g_nat),
                )
            )

        boh_ot_raw = load_bohairic_ot_pairs(
            boh_dir / "bohairic.ot_TT.zip",
            swete_dir,
            blind_policy=blind_policy,
            excluded_ot_keys=ot_dev_keys,
            drop_misaligned_chapters=True,
        )
        for c_u, g_u in boh_ot_raw:
            parts = c_u.unit_id.split(".")
            if len(parts) >= 5 and parts[3].isdigit() and parts[4].isdigit():
                if (parts[2], int(parts[3]), int(parts[4])) in ot_dev_keys:
                    continue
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
            c_str = format_coptic_for_philta(
                c_u.morphemes,
                ccl_lexicon=None,
                drop_punct=True,
                use_gram_sentinels=False,
                unified_script=unified_script,
                greek_lv_stems=lv_stems,
                canonicalizer=None,
            )
            if not c_str or "..." in c_str:
                continue
            boh_ot_train.append(
                BitextRecord(
                    unit_id=c_u.unit_id,
                    domain="boh_ot",
                    morphemes=tuple(c_u.morphemes),
                    coptic_clean=c_str,
                    greek_natural=g_nat,
                    greek_ref_acute=normalize_greek_target(g_nat),
                )
            )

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
        unified_script=unified_script,
        greek_lv_stems=lv_stems,
    )
    lit_cop_eng_pairs: list[tuple[str, str]] = list(lit_pairs)
    cop_eng_pairs.extend(lit_pairs)
    coptic_vocab_texts.extend(lit_coptic)

    # 4. Non-reserved Apophthegmata Patrum Coptic <-> English
    ap_root = downloads / "apophthegmata-patrum"
    apop_eng_count = 0
    if ap_root.is_dir():
        for ap_u in load_apophthegmata_corpus(ap_root, blind_policy=blind_policy):
            c_plain = format_coptic_for_philta(
                ap_u.coptic.morphemes,
                ccl_lexicon=None,
                unified_script=unified_script,
                greek_lv_stems=lv_stems,
            )
            c_str = format_coptic_for_philta(
                ap_u.coptic.morphemes,
                ccl_lexicon=None,
                use_gram_sentinels=use_gram_sentinels,
                unified_script=unified_script,
                greek_lv_stems=lv_stems,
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
        c_norm = _clean_coptic_norm(c_key, unified_script=unified_script)
        g_lem = entries[0].greek_lemma.strip().lower()
        if c_norm and g_lem and (c_norm, g_lem) not in seen_lex:
            seen_lex.add((c_norm, g_lem))
            ccl_lex_cop_grc.append((c_norm, g_lem))

    # 5b. High-precision empirical native Coptic -> Greek lexicon anchors
    native_lex_cop_grc: list[tuple[str, str]] = []
    if lexical_model is not None:
        seen_nat: set[tuple[str, str]] = set(seen_lex)
        for c_lem, cands in sorted(lexical_model._by_lemma.items()):
            c_norm = _clean_coptic_norm(c_lem, unified_script=unified_script)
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
    ccl_cop_eng_raw = load_ccl_coptic_english_pairs(ccl_xml)
    ccl_cop_eng = [
        (_clean_coptic_norm(c_l, unified_script=unified_script), en)
        for c_l, en in ccl_cop_eng_raw
        if _clean_coptic_norm(c_l, unified_script=unified_script)
    ]
    cop_eng_pairs.extend(ccl_cop_eng)

    strongs_xml = downloads / "strongs-greek" / "strongsgreek.xml"
    strongs_eng_grc = load_strongs_english_greek_pairs(strongs_xml)
    eng_grc_pairs.extend(strongs_eng_grc)

    # 6. Optional clean blind-screened unaccented -> polytonic Koine prose pairs
    #    (Apostolic Fathers + Epictetus + Philo + unaligned Swete LXX).
    #    Aligns unaccented Greek subwords with polytonic Koine through pure
    #    general Greek diacritic restoration (zero special casing, zero leakage).
    unacc_grc_pairs: list[tuple[str, str]] = []
    if include_unacc_greek:
        seen_bare: set[str] = {
            strip_greek_to_bare(r.greek_natural)
            for r in (*nt_train, *nt_dev, *ot_train, *ot_dev)
        }
        blocked_verses = [
            normalize_greek_for_model(
                " ".join(t.surface for t in u.tokens), unaccented=False
            )
            for uid, u in sorted(morphgnt_all.items())
            if uid in excluded_nt
        ]
        raw_pat = load_all_patristic_koine_sentences(
            downloads, apostolic_fathers_only=False
        )
        pat_selected = select_patristic_training_sentences(
            raw_pat,
            blocked_nt_verses=blocked_verses,
            seen_greek=set(),
            unaccented=False,
            blind_policy=blind_policy,
            strict_v6=True,
        )
        for g_txt in pat_selected:
            n_w = len(g_txt.split())
            if not (5 <= n_w <= 36) or not _is_clean_greek_sentence(
                g_txt, strict_v6=True
            ):
                continue
            bare_s = strip_greek_to_bare(g_txt)
            if bare_s and bare_s not in seen_bare:
                seen_bare.add(bare_s)
                unacc_grc_pairs.append((bare_s, g_txt.lower()))

        sw_data = swete_dir / "data" if (swete_dir / "data").is_dir() else swete_dir
        if sw_data.is_dir():
            for p in sorted(sw_data.glob("*.txt")):
                if blind_policy is not None and blind_policy.is_excluded_swete_file(
                    p.name
                ):
                    continue
                parsed = parse_swete_file(
                    p, swete_filename=p.name, v6_hygiene=True, blind_policy=blind_policy
                )
                for (ch, vs), words in parsed.items():
                    raw_j = strip_swete_superscripts(" ".join(words))
                    g_txt = normalize_greek_for_model(raw_j, unaccented=False)
                    n_w = len(g_txt.split())
                    if not (5 <= n_w <= 36) or not _is_clean_greek_sentence(
                        g_txt, strict_v6=True
                    ):
                        continue
                    if (
                        blind_policy is not None
                        and blind_policy.should_exclude_greek_text(
                            g_txt, swete_ref=(p.name, ch, vs)
                        )
                    ):
                        continue
                    bare_s = strip_greek_to_bare(g_txt)
                    if bare_s and bare_s not in seen_bare:
                        seen_bare.add(bare_s)
                        unacc_grc_pairs.append((bare_s, g_txt.lower()))

    # 7. Clean train-derived bare Greek word set (for unified tokenizer hygiene:
    #    ensures Greek words in Coptic reuse pretrained Greek base tokens while
    #    native Egyptian words like μουι get dedicated Coptic tokens).
    greek_bare_vocab: set[str] = set()
    for rec in (*nt_train, *ot_train, *boh_nt_train, *boh_ot_train):
        for w in rec.greek_natural.split():
            b = strip_greek_to_bare(w)
            if b:
                greek_bare_vocab.add(b)
    for bare_s, _poly_s in unacc_grc_pairs:
        for w in bare_s.split():
            if w:
                greek_bare_vocab.add(w)
    for _en, g_u_lem in strongs_eng_grc:
        b = strip_greek_to_bare(g_u_lem)
        if b:
            greek_bare_vocab.add(b)
    if analyzer_inflector is not None:
        for bk in analyzer_inflector._known_lemmas:
            if bk:
                greek_bare_vocab.add(bk)
                if len(bk) > 1 and bk.endswith("σ"):
                    greek_bare_vocab.add(bk[:-1] + "ς")

    # 8. Optional zero-Thomas Sahidic canonicalizer + rare native CCL x Strong's bridge
    sahidic_canon: SahidicCanonicalizer | None = None
    ccl_bridged_cop_grc: list[tuple[str, str]] = []
    ccl_native_lemmas: list[str] = []
    ccl_native_words: frozenset[str] = frozenset()
    skip_extra_deriv_words: frozenset[str] = frozenset()
    boh_false_friends: dict[str, list[str]] = {}
    ot_cop_eng_pairs: list[tuple[str, str]] = [
        (r.coptic_clean, ot_brenton[r.unit_id].lower())
        for r in ot_train
        if r.unit_id in ot_brenton
    ]
    norm_to_dominant_lemma: dict[str, str] = {}
    if use_sahidic_canon and unified_script:
        sahidic_canon = SahidicCanonicalizer.build(
            train_records=[*nt_train, *ot_train],
            ccl_xml=ccl_xml,
            greek_bare_vocab=greek_bare_vocab,
        )

        def _reformat_records(records: list[BitextRecord]) -> list[BitextRecord]:
            out_recs: list[BitextRecord] = []
            for r in records:
                c_new = format_coptic_for_philta(
                    r.morphemes,
                    ccl_lexicon=None,
                    unified_script=True,
                    greek_lv_stems=lv_stems,
                    canonicalizer=sahidic_canon,
                    split_oov_derivational=split_oov_derivational,
                )
                out_recs.append(
                    BitextRecord(
                        unit_id=r.unit_id,
                        domain=r.domain,
                        morphemes=r.morphemes,
                        coptic_clean=c_new or r.coptic_clean,
                        greek_natural=r.greek_natural,
                        greek_ref_acute=r.greek_ref_acute,
                        content_lemmas=r.content_lemmas,
                    )
                )
            return out_recs

        nt_train = _reformat_records(nt_train)
        nt_dev = _reformat_records(nt_dev)
        ot_train = _reformat_records(ot_train)
        ot_dev = _reformat_records(ot_dev)
        clause_aug = _reformat_records(clause_aug)
        window_aug = _reformat_records(window_aug)

        # Reload literary & Apophthegmata pairs with identical canonicalization
        lit_pairs, lit_coptic = load_open_scriptorium_literary_pairs(
            downloads / "scriptorium-sahidic-lit",
            blind_policy=blind_policy,
            use_gram_sentinels=False,
            unified_script=True,
            greek_lv_stems=lv_stems,
            canonicalizer=sahidic_canon,
            split_oov_derivational=split_oov_derivational,
        )
        lit_cop_eng_pairs = list(lit_pairs)
        apop_coptic: list[str] = []
        apop_eng_count = 0
        if ap_root.is_dir():
            for ap_u in load_apophthegmata_corpus(ap_root, blind_policy=blind_policy):
                c_ap = format_coptic_for_philta(
                    ap_u.coptic.morphemes,
                    ccl_lexicon=None,
                    unified_script=True,
                    greek_lv_stems=lv_stems,
                    canonicalizer=sahidic_canon,
                    split_oov_derivational=split_oov_derivational,
                )
                if c_ap:
                    apop_coptic.append(c_ap)
                    if ap_u.english:
                        eng = _clean_english(ap_u.english)
                        if eng:
                            lit_cop_eng_pairs.append((c_ap, eng.lower()))
                            apop_eng_count += 1

        # Apply systemic lexicon hygiene across all 3 lexicon tables so obscure
        # homographs, grammar meta-descriptions, and function-word collisions
        # never poison high-frequency Coptic words or embeddings!
        ccl_lex_clean: list[tuple[str, str]] = []
        seen_clean_loan: set[tuple[str, str]] = set()
        ccl_loan_raw_clean: set[str] = set()
        for c_key, entries in sorted(ccl_lexicon._loanwords.items()):
            if not entries:
                continue
            raw_c = _clean_coptic_norm(c_key, unified_script=False)
            g_lem = entries[0].greek_lemma.strip().lower()
            if not raw_c or not g_lem:
                continue
            if not is_clean_ccl_loanword_pair(
                raw_c,
                g_lem,
                corpus_freq=sahidic_canon.corpus_freq,
                corpus_pos=sahidic_canon.corpus_pos,
                lexical_model=lexical_model,
            ):
                continue
            ccl_loan_raw_clean.add(raw_c)
            c_u_str = greekify_coptic(raw_c)
            if c_u_str and (c_u_str, g_lem) not in seen_clean_loan:
                seen_clean_loan.add((c_u_str, g_lem))
                ccl_lex_clean.append((c_u_str, g_lem))
        ccl_lex_cop_grc = ccl_lex_clean

        native_lex_clean: list[tuple[str, str]] = []
        if lexical_model is not None:
            seen_clean_nat: set[tuple[str, str]] = set(seen_clean_loan)
            for c_lem, cands in sorted(lexical_model._by_lemma.items()):
                raw_c = _clean_coptic_norm(c_lem, unified_script=False)
                if len(raw_c) < 2 or not cands:
                    continue
                top = cands[0]
                if not is_clean_native_lex_pair(
                    raw_c,
                    top,
                    corpus_freq=sahidic_canon.corpus_freq,
                    corpus_pos=sahidic_canon.corpus_pos,
                ):
                    continue
                g_l = top.greek_lemma.strip().lower()
                c_u_str = greekify_coptic(raw_c)
                if c_u_str and g_l and (c_u_str, g_l) not in seen_clean_nat:
                    seen_clean_nat.add((c_u_str, g_l))
                    native_lex_clean.append((c_u_str, g_l))
        native_lex_cop_grc = native_lex_clean

        # Canonicalize and filter CCL Coptic -> English strictly to clean rare words
        ccl_cop_eng_canon: list[tuple[str, str]] = []
        seen_ccl_ce_keys: set[str] = set()
        for c_l, en in ccl_cop_eng_raw:
            raw_c = _clean_coptic_norm(c_l, unified_script=False)
            if not raw_c:
                continue
            canon_c = sahidic_canon.ccl_var_to_head.get(raw_c, raw_c)
            if not is_clean_ccl_english_gloss(
                canon_c, en, corpus_freq=sahidic_canon.corpus_freq
            ):
                continue
            c_u_str = greekify_coptic(canon_c)
            if c_u_str and c_u_str not in seen_ccl_ce_keys:
                seen_ccl_ce_keys.add(c_u_str)
                ccl_cop_eng_canon.append((c_u_str, en))
        ccl_cop_eng = ccl_cop_eng_canon

        # Rebuild unified cop_eng_pairs with canonicalized OT Brenton + lit + clean CCL
        ot_cop_eng_pairs = [
            (r.coptic_clean, ot_brenton[r.unit_id].lower())
            for r in ot_train
            if r.unit_id in ot_brenton
        ]
        cop_eng_pairs = list(ot_cop_eng_pairs)
        cop_eng_pairs.extend(lit_cop_eng_pairs)
        cop_eng_pairs.extend(ccl_cop_eng)

        # Build clean train-only norm -> dominant lemma map so statives (VSTAT),
        # irregular plurals, construct verbs, and nomina sacra recover lemma-indexed
        # Greek alignments during semantic embedding initialization.
        norm_lem_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for rec in (*nt_train, *ot_train):
            for m in rec.morphemes:
                if m.pos == "PUNCT":
                    continue
                rn = _clean_coptic_norm(m.norm, unified_script=False)
                rl = _clean_coptic_norm(m.lemma, unified_script=False)
                if rn and rl:
                    norm_lem_counts[rn][rl] += 1
        for rn, cnts in norm_lem_counts.items():
            top_l, top_c = cnts.most_common(1)[0]
            tot_c = sum(cnts.values())
            if top_l != rn and top_c >= 2 and (top_c / float(tot_c)) >= 0.70:
                norm_to_dominant_lemma[rn] = top_l

        coptic_vocab_texts = [
            *[r.coptic_clean for r in nt_train],
            *[r.coptic_clean for r in ot_train],
            *lit_coptic,
            *apop_coptic,
        ]
        existing_nat_raw = {
            _clean_coptic_norm(degreekify_coptic(c_l), unified_script=False)
            for c_l, _ in native_lex_cop_grc
        }
        # Train-only bare Greek frequency for homograph disambiguation in CCL x Strong's
        greek_lemma_freq: Counter[str] = Counter()
        for rec in (*nt_train, *ot_train):
            for tok in rec.greek_natural.split():
                b = strip_greek_to_bare(tok)
                if b:
                    greek_lemma_freq[b] += 1
                    if analyzer_inflector is not None:
                        lem_g, _, _ = analyzer_inflector.analyze_surface(tok)[0]
                        bl = strip_greek_to_bare(lem_g)
                        if bl and bl != b:
                            greek_lemma_freq[bl] += 1
        ccl_bridged_cop_grc, ccl_native_lemmas = load_ccl_native_greek_bridge(
            ccl_xml=ccl_xml,
            strongs_pairs=strongs_eng_grc,
            analyzer_inflector=analyzer_inflector,
            ccl_loan_cops=ccl_loan_raw_clean,
            existing_native_cops=existing_nat_raw,
            corpus_freq=sahidic_canon.corpus_freq,
            greek_bare_vocab=greek_bare_vocab,
            greek_lemma_freq=greek_lemma_freq,
            unified_script=True,
        )
        ccl_native_words = load_ccl_native_words(
            ccl_xml, ccl_loan_cops=ccl_loan_raw_clean, unified_script=True
        )
        if split_oov_derivational:
            skip_deriv: set[str] = set()
            for w_u in ccl_native_lemmas:
                raw_c = _clean_coptic_norm(degreekify_coptic(w_u), unified_script=False)
                if (
                    raw_c
                    and sahidic_canon.corpus_freq.get(raw_c, 0) <= 2
                    and len(split_oov_derivational_prefix(raw_c, "N", sahidic_canon))
                    >= 2
                ):
                    skip_deriv.add(w_u)
            skip_extra_deriv_words = frozenset(skip_deriv)

    if isolate_bohairic_false_friends and (boh_nt_train or boh_ot_train):
        boh_false_friends = detect_bohairic_false_friends(
            sahidic_records=[*nt_train, *ot_train],
            bohairic_records=[*boh_nt_train, *boh_ot_train],
            greek_bare_vocab=greek_bare_vocab,
            analyzer_inflector=analyzer_inflector,
        )
        if boh_false_friends:
            ff_set = set(boh_false_friends)

            def _isolate_boh(records: list[BitextRecord]) -> list[BitextRecord]:
                out_b: list[BitextRecord] = []
                for r in records:
                    toks = [
                        f"{BOH_FALSE_FRIEND_PREFIX}{w}" if w in ff_set else w
                        for w in r.coptic_clean.split()
                    ]
                    out_b.append(
                        BitextRecord(
                            unit_id=r.unit_id,
                            domain=r.domain,
                            morphemes=r.morphemes,
                            coptic_clean=" ".join(toks),
                            greek_natural=r.greek_natural,
                            greek_ref_acute=r.greek_ref_acute,
                            content_lemmas=r.content_lemmas,
                        )
                    )
                return out_b

            boh_nt_train = _isolate_boh(boh_nt_train)
            boh_ot_train = _isolate_boh(boh_ot_train)

    stats = {
        "nt_train": len(nt_train),
        "nt_dev": len(nt_dev),
        "ot_train": len(ot_train),
        "ot_dev": len(ot_dev),
        "boh_nt_train": len(boh_nt_train),
        "boh_ot_train": len(boh_ot_train),
        "boh_false_friends_isolated": len(boh_false_friends),
        "skip_extra_deriv_words": len(skip_extra_deriv_words),
        "clause_aug": len(clause_aug),
        "window_aug": len(window_aug),
        "ccl_lex_cop_grc": len(ccl_lex_cop_grc),
        "native_lex_cop_grc": len(native_lex_cop_grc),
        "ccl_bridged_cop_grc": len(ccl_bridged_cop_grc),
        "ccl_native_lemmas": len(ccl_native_lemmas),
        "ot_brenton_eng": len(ot_brenton),
        "scriptorium_lit_cop_eng": len(lit_pairs),
        "apop_cop_eng": apop_eng_count,
        "ccl_cop_eng": len(ccl_cop_eng),
        "strongs_eng_grc": len(strongs_eng_grc),
        "total_cop_eng": len(cop_eng_pairs),
        "total_eng_grc": len(eng_grc_pairs),
        "unacc_grc_pairs": len(unacc_grc_pairs),
        "greek_bare_vocab": len(greek_bare_vocab),
        "coptic_vocab_texts": len(coptic_vocab_texts),
    }

    return TrilingualPhilTaDataset(
        nt_train=nt_train,
        nt_dev=nt_dev,
        nt_dev_units=nt_dev_units,
        ot_train=ot_train,
        ot_dev=ot_dev,
        ot_dev_units=ot_dev_units,
        clause_aug=clause_aug,
        window_aug=window_aug,
        ccl_lex_cop_grc=ccl_lex_cop_grc,
        native_lex_cop_grc=native_lex_cop_grc,
        lit_cop_eng_pairs=lit_cop_eng_pairs,
        cop_eng_pairs=cop_eng_pairs,
        eng_grc_pairs=eng_grc_pairs,
        unacc_grc_pairs=unacc_grc_pairs,
        greek_bare_vocab=greek_bare_vocab,
        coptic_vocab_texts=coptic_vocab_texts,
        proper_bare_lemmas=proper_bare,
        greek_lv_stems=lv_stems or frozenset(),
        ccl_cop_eng_pairs=ccl_cop_eng,
        ot_cop_eng_pairs=ot_cop_eng_pairs,
        ccl_bridged_cop_grc=ccl_bridged_cop_grc,
        ccl_native_lemmas=ccl_native_lemmas,
        ccl_native_words=ccl_native_words,
        norm_to_dominant_lemma=norm_to_dominant_lemma,
        sahidic_canonicalizer=sahidic_canon,
        boh_nt_train=boh_nt_train,
        boh_ot_train=boh_ot_train,
        boh_false_friends=boh_false_friends,
        skip_extra_deriv_words=skip_extra_deriv_words,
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
    ccl_bridged_cop_grc: Sequence[tuple[str, str]] = (),
    ccl_lex_cop_grc: Sequence[tuple[str, str]] | None = None,
    corpus_pos: Mapping[str, Mapping[str, int]] | None = None,
    norm_to_dominant_lemma: Mapping[str, str] | None = None,
    boh_false_friend_lemmas: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[int, Tensor], int]:
    """Semantically initialize newly added Coptic token embeddings from PhilTa/GreTa.

    Maps each Coptic subword (stripping leading ``▁``) to the weighted mean of
    its pretrained Greek & English embeddings via:
      1. Cleaned CCL Greek loanword lemma (highest weight)
      2. Empirical NT+OT ``LexicalTranslationModel`` top-3 Greek lemmas
         (``prob >= 0.12`` with content-dominant guard when ``corpus_pos`` is
         supplied, plus train-only surface->dominant-lemma fallback for VSTAT /
         irregular plurals / construct stems)
      3. POS-verified CCL x Strong's rare native Greek bridge (works for GreTa too!)
      4. Cleaned rare-word CCL Coptic -> English dictionary gloss words
    """
    emb_cpu = base_embeddings.detach().float().cpu()
    ccl_eng_map: dict[str, str] = {}
    for c_lem, en_gloss in ccl_cop_eng:
        ccl_eng_map.setdefault(c_lem, en_gloss)
    bridged_grc_map: dict[str, str] = {}
    for c_lem, g_lem in ccl_bridged_cop_grc:
        bridged_grc_map.setdefault(c_lem, g_lem)
        c_deg = normalize_coptic(degreekify_coptic(c_lem)).strip()
        if c_deg:
            bridged_grc_map.setdefault(c_deg, g_lem)
    cleaned_loan_map: dict[str, str] | None = None
    if ccl_lex_cop_grc is not None:
        cleaned_loan_map = {}
        for c_lem, g_lem in ccl_lex_cop_grc:
            cleaned_loan_map.setdefault(c_lem, g_lem)
            c_deg = normalize_coptic(degreekify_coptic(c_lem)).strip()
            if c_deg:
                cleaned_loan_map.setdefault(c_deg, g_lem)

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
        raw_bare = normalize_coptic(piece.lstrip("\u2581")).strip()
        if len(raw_bare) < 2:
            continue
        # Isolated Bohairic false friends (ⳉ<word>) must NEVER inherit Sahidic
        # lexical embeddings; initialize strictly from their Bohairic Greek lemmas.
        if raw_bare.startswith(BOH_FALSE_FRIEND_PREFIX):
            boh_word = raw_bare[len(BOH_FALSE_FRIEND_PREFIX) :]
            boh_lems = (
                boh_false_friend_lemmas.get(boh_word, ())
                if boh_false_friend_lemmas is not None
                else ()
            )
            b_vecs = [
                v for g in boh_lems[:2] if g and (v := _mean_philta_vec(g)) is not None
            ]
            if b_vecs:
                acc_b = sum(b_vecs) / float(len(b_vecs))
                assert isinstance(acc_b, Tensor)
                inits[new_id] = acc_b
            continue
        # Support native Coptic, unified Greekified, and Bohairic ϧ->ϩ cognate lookup
        lookup_key = normalize_coptic(degreekify_coptic(raw_bare)).strip()
        key_list: list[str] = [raw_bare]
        if lookup_key != raw_bare:
            key_list.append(lookup_key)
        if "ϧ" in raw_bare:
            for alt in (raw_bare.replace("ϧ", "ϩ"), lookup_key.replace("ϧ", "ϩ")):
                if alt and alt not in key_list:
                    key_list.append(alt)
        keys = tuple(key_list)
        vecs: list[tuple[Tensor, float]] = []

        # 1. CCL Greek loanword (prefer cleaned loanword map when provided)
        loan_g: str | None = None
        if cleaned_loan_map is not None:
            for k in keys:
                loan_g = cleaned_loan_map.get(k)
                if loan_g:
                    break
        else:
            for k in keys:
                entries = ccl_lexicon._loanwords.get(k)
                if entries:
                    loan_g = entries[0].greek_lemma
                    break
        if loan_g:
            v = _mean_philta_vec(loan_g)
            if v is not None:
                vecs.append((v, 3.0))

        # 2. LexicalTranslationModel top aligned Greek lemmas (with bidirectional
        #    alignment guard, lexicalized PREP/PTC support, and train-only
        #    surface -> dominant lemma fallback for VSTAT/plurals/variants)
        if lexical_model is not None:
            cands = None
            for k in keys:
                cands = lexical_model._by_lemma.get(k)
                if cands:
                    break
            if norm_to_dominant_lemma is not None:
                dom_l = norm_to_dominant_lemma.get(lookup_key)
                if dom_l and (
                    not cands or (cands[0].count_nt + cands[0].count_ot) < 2.0
                ):
                    lem_cands = lexical_model._by_lemma.get(dom_l)
                    if lem_cands:
                        cands = lem_cands
            if cands:
                is_lex_pos = corpus_pos is None or is_content_dominant_coptic(
                    lookup_key, corpus_pos
                )
                top0 = cands[0]
                allow_lex_prep = (
                    not is_lex_pos
                    and len(lookup_key) >= 4
                    and top0.prob_g_given_c >= 0.45
                    and top0.prob_c_given_g >= 0.08
                    and (top0.count_nt + top0.count_ot) >= 5.0
                )
                if is_lex_pos or allow_lex_prep:
                    for cand in cands[:3]:
                        min_cg = 0.05 if corpus_pos is not None else 0.0
                        if (
                            cand.prob_g_given_c >= 0.08
                            and cand.prob_c_given_g >= min_cg
                            and cand.greek_lemma
                        ):
                            v = _mean_philta_vec(cand.greek_lemma)
                            if v is not None:
                                vecs.append((v, float(cand.prob_g_given_c) * 2.5))

        # 3. POS-verified rare native CCL x Strong's Greek lemma (grounds GreTa too!)
        bg = None
        for k in keys:
            bg = bridged_grc_map.get(k)
            if bg:
                break
        if bg:
            v = _mean_philta_vec(bg)
            if v is not None:
                vecs.append((v, 2.0))

        # 4. CCL English gloss
        en = None
        for k in keys:
            en = ccl_eng_map.get(k)
            if en:
                break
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
    "TASK_UNACC_TO_GRC",
    "BitextRecord",
    "CopticLemmaRetriever",
    "SahidicCanonicalizer",
    "TrilingualPhilTaDataset",
    "build_proper_bare_lemmas",
    "build_semantic_coptic_inits",
    "build_trilingual_philta_dataset",
    "detect_bohairic_false_friends",
    "format_coptic_for_philta",
    "format_greek_natural_lower",
    "format_rag_source",
    "is_clean_ccl_english_gloss",
    "is_clean_ccl_loanword_pair",
    "is_clean_native_lex_pair",
    "is_content_dominant_coptic",
    "load_ccl_native_greek_bridge",
    "load_ccl_native_words",
    "make_task_pair",
    "restore_greek_casing_and_acute",
    "split_oov_derivational_prefix",
    "split_oov_ji_light_verb",
]
