# SPDX-License-Identifier: Apache-2.0
"""Bridge native Egyptian Coptic CCL glosses to Strong's Greek lemmas via English.

Strictly uses only pinned, open-licensed lexicons:
- ``Comprehensive_Coptic_Lexicon-v1.2-2020.xml`` (CC-BY-SA-4.0)
- ``morphgnt/strongs-dictionary-xml/strongsgreek.xml`` (CC0-1.0)

Produces high-precision ``native_lex_pairs`` (for rare native Sahidic vocabulary
reinforcement in ``model-v3``) and ``grc_eng_pairs`` (to anchor the shared English
pivot space alongside Sahidic Apophthegmata ``cop -> eng`` pairs).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from zetodos_thomas.ingest.normalize import normalize_coptic
from zetodos_thomas.lexicon.ccl_lexicon import (
    _GRAMGRP_POS_MAP,
    _TEI_NS,
    _bare_greek_key,
    _clean_greek_lemma,
)

_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
_WORD_RE = re.compile(r"[a-z]{3,}")
_CLEAN_GREEK_RE = re.compile(r"[()\[\]<>·.,;;:!?\"'«»]+")
_PAREN_OPT_RE = re.compile(r"\(([^()]+)\)")
_INFLECTED_GRAM_LABELS: frozenset[str] = frozenset(
    {"Status nominalis", "Status pronominalis", "pl.", "Qualitativ", "Imperativ"}
)
# Lexicographic meta-glosses expressing uncertainty, editorial status, or generic
# taxonomic placeholders ("unknown", "meaning uncertain", "a certain ...", "month")
# that would otherwise collide with Strong's lemmas like ἄγνωστος / δεῖνα / τετράμηνον.
_META_GLOSS_RE = re.compile(
    r"\b("
    r"unknown|uncertain|unidentified|unclear|obscure|doubtful|unexplained|"
    r"fragmentary|corrupt|untranslated|dubious|"
    r"meaning\s+(?:unknown|uncertain|obscure|doubtful|unclear)|"
    r"a\s+certain|some\s+kind\s+of|kind\s+of|sort\s+of|type\s+of|species\s+of|"
    r"name\s+of|designation\s+of|epithet\s+of|title\s+of|"
    r"measure\s+of|weight\s+of|coin\s+of|vessel\s+for|"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth)\s+month|month\s+of"
    r")\b",
    re.IGNORECASE,
)

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "that",
        "this",
        "these",
        "those",
        "one",
        "ones",
        "who",
        "whom",
        "which",
        "what",
        "when",
        "where",
        "while",
        "also",
        "only",
        "very",
        "more",
        "most",
        "much",
        "many",
        "some",
        "any",
        "all",
        "not",
        "nor",
        "but",
        "out",
        "off",
        "about",
        "after",
        "before",
        "between",
        "through",
        "during",
        "without",
        "within",
        "being",
        "been",
        "have",
        "has",
        "had",
        "make",
        "made",
        "give",
        "take",
        "come",
        "used",
        "properly",
        "figuratively",
        "literally",
        "especially",
        "generally",
        "usually",
        "often",
        "sometimes",
        "i.e",
        "etc",
        "something",
        "someone",
        "person",
        "man",
        "men",
        "thing",
        "things",
        "state",
        "act",
        "action",
        "manner",
        "kind",
        "sort",
        "form",
        "part",
        "place",
        "time",
        "way",
        "sense",
        "word",
        "name",
        "greek",
        "hebrew",
        "coptic",
        "egyptian",
        "compare",
        "contraction",
        "derivative",
        "diminutive",
        "feminine",
        "masculine",
        "neuter",
        "plural",
        "singular",
        "passive",
        "active",
        "middle",
        "reflexive",
        "intransitive",
        "transitive",
        "causative",
        "perhaps",
        "probably",
        "hence",
        "thus",
        "like",
        "same",
        "other",
        "another",
        "such",
        "self",
        "own",
        "him",
        "her",
        "his",
        "its",
        "their",
        "them",
        "they",
        "you",
        "your",
        "our",
        "unknown",
        "uncertain",
        "unidentified",
        "unclear",
        "certain",
        "meaning",
        "obscure",
        "doubtful",
        "unexplained",
        "dubious",
        "fragmentary",
        "corrupt",
        "variant",
        "designation",
        "epithet",
        "species",
        "month",
        "months",
        "measure",
        "vessel",
        "bear",
        "bears",
        "bearer",
        "bearing",
    }
)


def _is_meta_gloss(text: str) -> bool:
    """Return True if an English dictionary gloss is a lexicographic placeholder."""
    return bool(_META_GLOSS_RE.search(text))


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


_EN_LEXICON_SYNONYMS: dict[str, tuple[str, ...]] = {
    "dragnet": ("seine",),
    "seine": ("dragnet",),
    "suckle": ("suck",),
    "suckling": ("suck",),
    "copper": ("brass",),
    "brass": ("copper",),
    "flattery": ("flatter",),
    "flattering": ("flatter",),
    "cajole": ("flatter",),
    "carpenter": ("craftsman",),
}


def _extract_en_content_words(text: str) -> set[str]:
    """Extract normalized lowercase English content stems from a dictionary gloss."""
    out: set[str] = set()
    low = text.lower()
    # Strip broken leading etymology fragments ending in an unmatched ')'
    # (common in Strong's XML when a nested Greek derivation tag precedes strongs_def)
    close_idx = low.find(")")
    open_idx = low.find("(")
    if 0 <= close_idx <= 180 and (open_idx < 0 or close_idx < open_idx):
        low = low[close_idx + 1 :]
    # Strip KJV optional suffixes like "suck(-ling)" or "sow(-er)" before parens
    low = re.sub(r"\(-[a-z]+\)", " ", low)
    # Strip parenthetical notes like "(lit. ...)" before tokenizing
    cleaned = re.sub(r"\([^)]*\)", " ", low)
    for tok in _WORD_RE.findall(cleaned):
        if tok in _EN_STOPWORDS:
            continue
        # Light inflectional folding for English dictionary glosses
        if len(tok) > 5 and tok.endswith("ing"):
            out.add(tok[:-3])
        if len(tok) > 5 and tok.endswith("ed"):
            out.add(tok[:-2])
        if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "ies")):
            out.add(tok[:-2])
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            out.add(tok[:-1])
        out.add(tok)
        for syn in _EN_LEXICON_SYNONYMS.get(tok, ()):
            out.add(syn)
    return out


def _infer_strongs_pos(greek_lemma: str, def_text: str) -> str:
    """Heuristically infer coarse Greek POS (N-/V-/A-/D-) for a Strong's entry."""
    low_def = def_text.strip().lower()
    if low_def.startswith("to ") or " to " in low_def[:30]:
        return "V-"
    if greek_lemma.endswith(("ω", "ῶ", "ομαι", "μαι", "νυμι", "μι")):
        return "V-"
    if greek_lemma.endswith("ως") or low_def.startswith(("adverb", "in a ")):
        return "D-"
    if low_def.startswith(("a ", "an ", "the ")):
        return "N-"
    if greek_lemma.endswith(("ος", "ός", "ής", "ης", "ων", "ών", "υς", "ύς")):
        return (
            "A-" if any(k in low_def[:24] for k in ("full of", "pertaining")) else "N-"
        )
    return "N-"


@dataclass(frozen=True)
class NativeGlossMatch:
    """One bridged native Sahidic Coptic -> Koine Greek lexical candidate."""

    coptic_lemma: str
    coptic_pos: str
    greek_lemma: str
    greek_pos: str
    score: float
    shared_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class GlossBridgeResult:
    """Output of CCL native gloss x Strong's Greek dictionary bridging."""

    native_pairs: list[NativeGlossMatch]
    grc_eng_pairs: list[tuple[str, str]]
    native_coptic_count: int
    strongs_entry_count: int
    homograph_keys: frozenset[tuple[str, str]] = frozenset()
    inflected_to_lemma: dict[tuple[str, str], str] = field(default_factory=dict)

    def to_hint_map(
        self,
        *,
        min_score: float = 0.40,
        max_per_lemma: int = 1,
    ) -> dict[str, list[tuple[str, str, float]]]:
        """Return ``coptic_lemma -> [(greek_lemma, greek_pos, score), ...]``."""
        out: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for m in self.native_pairs:
            if m.score < min_score:
                continue
            bucket = out[m.coptic_lemma]
            if len(bucket) < max_per_lemma:
                bucket.append((m.greek_lemma, m.greek_pos, round(m.score, 4)))
        return dict(out)

    def save_json(self, path: Path) -> None:
        payload = {
            "native_coptic_count": self.native_coptic_count,
            "strongs_entry_count": self.strongs_entry_count,
            "hints": self.to_hint_map(min_score=0.35, max_per_lemma=2),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


def _expand_ccl_subform_orth(raw_orth: str) -> list[str]:
    """Strip trailing ``-``/``⸗`` and expand optional ``(…)`` letters in CCL forms."""
    raw = raw_orth.strip()
    if not raw or raw.startswith("*") or " " in raw:
        return []
    if "(" in raw or ")" in raw:
        with_opt = _PAREN_OPT_RE.sub(r"\1", raw)
        without_opt = _PAREN_OPT_RE.sub("", raw)
        if any(ch in cand for cand in (with_opt, without_opt) for ch in ("(", ")")):
            return []
        cands = [with_opt, without_opt]
    else:
        cands = [raw]
    out: list[str] = []
    for cand in cands:
        stripped = cand.rstrip("-⸗")
        if not stripped or "-" in stripped or "⸗" in stripped:
            continue
        norm = normalize_coptic(stripped).replace("\u2cff", "")
        if len(norm) >= 3 and not norm.startswith("*") and norm not in out:
            out.append(norm)
    return out


def _infinitive_to_lemma_keys(bare: str) -> list[str]:
    """Map Greek infinitive citation forms in CCL refs to Strong's bare lemma keys."""
    out = [bare]
    if bare.endswith("ειν") and len(bare) > 4:
        out.extend((bare[:-3] + "ω", bare[:-3] + "εω"))
    elif bare.endswith("αν") and len(bare) > 3:
        out.append(bare[:-2] + "αω")
    elif bare.endswith("ουν") and len(bare) > 4:
        out.append(bare[:-3] + "οω")
    elif bare.endswith("εσθαι") and len(bare) > 6:
        out.extend((bare[:-5] + "ομαι", bare[:-5] + "εομαι", bare[:-5] + "ω"))
    elif bare.endswith("ασθαι") and len(bare) > 6:
        out.extend((bare[:-5] + "αομαι", bare[:-5] + "ομαι"))
    return out


@dataclass
class _ParsedCclNative:
    entries: list[tuple[str, str, set[str]]]
    homograph_keys: frozenset[tuple[str, str]]
    inflected_to_lemma: dict[tuple[str, str], str]
    greek_refs: list[tuple[str, str, str]]


def _parse_ccl_native_rich(
    ccl_xml: Path,
    *,
    preserve_homographs: bool = False,
) -> _ParsedCclNative:
    """Extract native Egyptian entries, homographs, inflections, and Greek refs."""
    entries: list[tuple[str, str, set[str]]] = []
    seen_legacy: set[tuple[str, str]] = set()
    seen_preserved: set[tuple[str, str, str, frozenset[str]]] = set()
    entry_glosses_by_key: dict[tuple[str, str], set[frozenset[str]]] = defaultdict(set)
    multi_sense_homographs: set[tuple[str, str]] = set()
    all_lemma_keys: set[tuple[str, str]] = set()
    raw_inflected: dict[tuple[str, str], str] = {}
    greek_refs: list[tuple[str, str, str]] = []
    entry_counter = 0

    for _ev, elem in ET.iterparse(ccl_xml, events=("end",)):
        if elem.tag != f"{_TEI_NS}entry":
            continue
        entry_counter += 1
        entry_id = elem.attrib.get(_XML_ID, f"#{entry_counter}")

        # Skip Greek loanwords (handled directly by CclLexicon), while keeping
        # native Egyptian entries that cite Egyptian/Demotic etymologies (WCNae/cf).
        is_greek_loan = False
        for ref in elem.findall(f".//{_TEI_NS}etym//{_TEI_NS}ref"):
            rtype = ref.attrib.get("type", "")
            if (
                rtype.startswith("greek_lemma")
                or rtype.lower() == "greek"
                or ref.attrib.get(_XML_LANG) == "grc"
            ):
                is_greek_loan = True
                break
        if is_greek_loan:
            elem.clear()
            continue

        # Require Sahidic dialect ("S") lemma form; preserve up to 3 distinct
        # orthographic variants and fall back to bound/construct forms (trailing -/⸗)
        # when no unbound Sahidic spelling exists.
        sah_lemmas: list[str] = []
        bound_lemmas: list[str] = []
        inflected_surfs: list[str] = []
        for form in elem.findall(f"{_TEI_NS}form"):
            if "deprecated" in form.attrib.get("change", ""):
                continue
            ftype = form.attrib.get("type", "")
            if ftype in {"abbreviated", "abbreviation"}:
                continue
            geos = {
                (u.text or "").strip()
                for u in form.findall(f"{_TEI_NS}usg")
                if u.attrib.get("type") == "geo"
            }
            if geos and "S" not in geos:
                continue
            if ftype == "lemma":
                for orth in form.findall(f"{_TEI_NS}orth"):
                    raw_o = (orth.text or "").strip()
                    if not raw_o or raw_o.startswith("*") or " " in raw_o:
                        continue
                    if "-" in raw_o or "⸗" in raw_o:
                        stripped_b = raw_o.rstrip("-⸗")
                        if (
                            stripped_b
                            and "-" not in stripped_b
                            and "⸗" not in stripped_b
                            and not stripped_b.startswith("*")
                        ):
                            norm_b = normalize_coptic(stripped_b).replace("\u2cff", "")
                            if len(norm_b) >= 3 and norm_b not in bound_lemmas:
                                bound_lemmas.append(norm_b)
                        continue
                    norm_o = normalize_coptic(raw_o).replace("\u2cff", "")
                    if (
                        len(norm_o) >= 2
                        and not norm_o.startswith("*")
                        and norm_o not in sah_lemmas
                    ):
                        sah_lemmas.append(norm_o)
            elif preserve_homographs:
                gram_vals = {
                    (g.text or "").strip()
                    for g in form.findall(f".//{_TEI_NS}gramGrp/*")
                    if g.text
                }
                if ftype == "inflected" or bool(gram_vals & _INFLECTED_GRAM_LABELS):
                    for orth in form.findall(f"{_TEI_NS}orth"):
                        if orth.text:
                            for surf in _expand_ccl_subform_orth(orth.text):
                                if surf not in inflected_surfs:
                                    inflected_surfs.append(surf)
        chosen_lemmas = sah_lemmas[:3] if sah_lemmas else bound_lemmas[:2]
        if not chosen_lemmas:
            elem.clear()
            continue

        # Coarse POS from <gramGrp><pos>
        c_pos = "N"
        pos_el = elem.find(f".//{_TEI_NS}gramGrp/{_TEI_NS}pos")
        if pos_el is not None and pos_el.text:
            mapped = _GRAMGRP_POS_MAP.get(pos_el.text.strip(), "")
            if mapped == "V-":
                c_pos = "V"
            elif mapped == "D-":
                c_pos = "ADV"
            elif mapped == "A-":
                c_pos = "A"
            elif mapped in {"N-", "NPROP"}:
                c_pos = "N"
            elif mapped:
                # Skip closed-class function words (PREP, CONJ, etc.)
                elem.clear()
                continue

        for lem in chosen_lemmas:
            all_lemma_keys.add((lem, c_pos))

        if preserve_homographs and inflected_surfs:
            primary_lem = chosen_lemmas[0]
            for surf in inflected_surfs:
                if surf != primary_lem and (surf, c_pos) not in raw_inflected:
                    raw_inflected[(surf, c_pos)] = primary_lem

        sense_word_sets: list[frozenset[str]] = []
        for sense in elem.findall(f"{_TEI_NS}sense"):
            sw: set[str] = set()
            for quote in sense.findall(f".//{_TEI_NS}quote"):
                if quote.attrib.get(_XML_LANG) == "en" and quote.text:
                    if _is_meta_gloss(quote.text):
                        continue
                    sw.update(_extract_en_content_words(quote.text))
            if sw:
                sense_word_sets.append(frozenset(sw))
            if preserve_homographs:
                for gref in sense.findall(f".//{_TEI_NS}ref"):
                    if gref.attrib.get("type") == "Greek" and gref.text:
                        for lem in chosen_lemmas:
                            greek_refs.append((lem, c_pos, gref.text))

        has_disjoint_senses = False
        for s_i in range(len(sense_word_sets)):
            for s_j in range(s_i + 1, len(sense_word_sets)):
                if not (sense_word_sets[s_i] & sense_word_sets[s_j]):
                    has_disjoint_senses = True
                    break
            if has_disjoint_senses:
                break

        en_words: set[str] = set()
        for quote in elem.findall(f".//{_TEI_NS}quote"):
            if quote.attrib.get(_XML_LANG) == "en" and quote.text:
                if _is_meta_gloss(quote.text):
                    continue
                en_words.update(_extract_en_content_words(quote.text))
        if en_words:
            en_frozen = frozenset(en_words)
            for lem in chosen_lemmas:
                key = (lem, c_pos)
                entry_glosses_by_key[key].add(en_frozen)
                if has_disjoint_senses:
                    multi_sense_homographs.add(key)
                if preserve_homographs:
                    pkey = (entry_id, lem, c_pos, en_frozen)
                    if pkey not in seen_preserved:
                        seen_preserved.add(pkey)
                        entries.append((lem, c_pos, en_words))
                else:
                    if key not in seen_legacy:
                        seen_legacy.add(key)
                        entries.append((lem, c_pos, en_words))
        elem.clear()

    homograph_keys = frozenset(
        {k for k, gs in entry_glosses_by_key.items() if len(gs) >= 2}
        | multi_sense_homographs
    )
    inflected_to_lemma = (
        {k: v for k, v in raw_inflected.items() if k not in all_lemma_keys}
        if preserve_homographs
        else {}
    )
    return _ParsedCclNative(
        entries=entries,
        homograph_keys=homograph_keys,
        inflected_to_lemma=inflected_to_lemma,
        greek_refs=greek_refs,
    )


def _parse_ccl_native_entries(
    ccl_xml: Path,
    *,
    preserve_homographs: bool = False,
) -> list[tuple[str, str, set[str]]]:
    """Extract Sahidic native Egyptian ``(coptic_lemma, coarse_pos, en_words)``."""
    return _parse_ccl_native_rich(
        ccl_xml, preserve_homographs=preserve_homographs
    ).entries


def _parse_strongs_entries(
    strongs_xml: Path,
) -> tuple[list[tuple[str, str, set[str]]], list[tuple[str, str]]]:
    """Parse Strong's Greek XML into ``(greek_lemma, pos, en_words)`` + pivot pairs."""
    tree = ET.parse(strongs_xml)
    root = tree.getroot()
    entries: list[tuple[str, str, set[str]]] = []
    grc_eng_pairs: list[tuple[str, str]] = []
    seen_lemmas: set[str] = set()

    for entry in root.iter("entry"):
        grk_el = entry.find("greek")
        if grk_el is None:
            continue
        raw_g = (grk_el.attrib.get("unicode") or "").strip()
        raw_g = _CLEAN_GREEK_RE.sub("", _nfc(raw_g)).strip()
        if not raw_g or " " in raw_g or len(raw_g) < 2:
            continue
        if raw_g in seen_lemmas:
            continue

        def_parts: list[str] = []
        sdef = entry.find("strongs_def")
        if sdef is not None:
            def_parts.append("".join(sdef.itertext()).strip())
        kdef = entry.find("kjv_def")
        if kdef is not None:
            def_parts.append("".join(kdef.itertext()).strip())
        full_def = " ".join(p for p in def_parts if p).strip()
        if not full_def:
            continue
        # Clean concise English gloss for pivot training
        short_en = re.sub(
            r"\s+", " ", ("".join(sdef.itertext()) if sdef is not None else full_def)
        ).strip()
        short_en = re.sub(r"^[:;\-\s]+|[:;\-\s]+$", "", short_en)
        en_words = _extract_en_content_words(full_def)
        if not en_words:
            continue

        g_pos = _infer_strongs_pos(raw_g, full_def)
        seen_lemmas.add(raw_g)
        entries.append((raw_g, g_pos, en_words))
        if 3 <= len(short_en) <= 120:
            grc_eng_pairs.append((raw_g, short_en))
    return entries, grc_eng_pairs


def _pos_compatible(c_pos: str, g_pos: str) -> bool:
    if c_pos == "V":
        return g_pos == "V-"
    if c_pos == "ADV":
        return g_pos in {"D-", "A-"}
    if c_pos == "A":
        return g_pos in {"A-", "N-"}
    return g_pos in {"N-", "A-"}


def build_ccl_strongs_bridge(
    *,
    ccl_xml: Path,
    strongs_xml: Path,
    min_score: float = 0.38,
    max_matches_per_coptic: int = 2,
    max_coptic_per_greek: int = 4,
    preserve_homographs: bool = False,
) -> GlossBridgeResult:
    """Bridge native Sahidic CCL lemmas to Strong's Greek via IDF gloss overlap."""
    parsed_ccl = _parse_ccl_native_rich(
        ccl_xml, preserve_homographs=preserve_homographs
    )
    c_entries = parsed_ccl.entries
    g_entries, grc_eng_pairs = _parse_strongs_entries(strongs_xml)

    # Compute document frequency across both lexicons so rare specific terms dominate
    df: Counter[str] = Counter()
    for _, _, ws in c_entries:
        df.update(ws)
    for _, _, ws in g_entries:
        df.update(ws)
    total_docs = max(len(c_entries) + len(g_entries), 1)
    idf: dict[str, float] = {
        w: math.log((total_docs + 1.0) / (cnt + 1.0)) + 1.0 for w, cnt in df.items()
    }

    # Inverted index from English content stem -> Strong's entry indices
    g_by_term: dict[str, list[int]] = defaultdict(list)
    g_norms: list[float] = []
    for idx, (_gl, _gp, ws) in enumerate(g_entries):
        g_norms.append(math.sqrt(sum(idf[w] * idf[w] for w in ws)) or 1.0)
        for w in ws:
            # Skip ultra-generic words appearing in > 200 Strong's entries
            if df[w] <= 250:
                g_by_term[w].append(idx)

    # First pass: best Greek candidates for each Coptic entry (IDF cosine similarity)
    c_to_best: dict[int, list[tuple[int, float, tuple[str, ...]]]] = {}
    g_top_c: dict[int, float] = defaultdict(float)

    for c_idx, (_cl, c_pos, c_ws) in enumerate(c_entries):
        c_norm = math.sqrt(sum(idf[w] * idf[w] for w in c_ws)) or 1.0
        cand_scores: dict[int, float] = defaultdict(float)
        cand_terms: dict[int, list[str]] = defaultdict(list)
        for w in c_ws:
            wt = idf[w] * idf[w]
            for g_idx in g_by_term.get(w, ()):
                cand_scores[g_idx] += wt
                cand_terms[g_idx].append(w)

        scored: list[tuple[int, float, tuple[str, ...]]] = []
        for g_idx, dot in cand_scores.items():
            _, g_pos, _ = g_entries[g_idx]
            if not _pos_compatible(c_pos, g_pos):
                continue
            cos = dot / (c_norm * g_norms[g_idx])
            if cos >= min_score:
                terms_sorted = tuple(sorted(set(cand_terms[g_idx])))
                scored.append((g_idx, cos, terms_sorted))
                if cos > g_top_c[g_idx]:
                    g_top_c[g_idx] = cos
        if scored:
            scored.sort(key=lambda x: (-x[1], g_entries[x[0]][0]))
            c_to_best[c_idx] = scored[: max_matches_per_coptic + 2]

    # Second pass: reciprocal affinity check (>= 85% of Greek lemma's best match)
    matches: list[NativeGlossMatch] = []
    for c_idx, cands in sorted(c_to_best.items()):
        c_lem, c_pos, _ = c_entries[c_idx]
        kept = 0
        for g_idx, cos, terms in cands:
            if cos < 0.85 * g_top_c[g_idx]:
                continue
            g_lem, g_pos, _ = g_entries[g_idx]
            matches.append(
                NativeGlossMatch(
                    coptic_lemma=c_lem,
                    coptic_pos=c_pos,
                    greek_lemma=g_lem,
                    greek_pos=g_pos,
                    score=round(cos, 4),
                    shared_terms=terms,
                )
            )
            kept += 1
            if kept >= max_matches_per_coptic:
                break

    # Third pass: cap many-to-one fan-in per Greek target so generic/noisy Greek
    # lemmas cannot accumulate dozens of unrelated Sahidic lemmas.
    if max_coptic_per_greek > 0:
        by_greek: dict[str, list[NativeGlossMatch]] = defaultdict(list)
        for m in matches:
            by_greek[m.greek_lemma].append(m)
        filtered: list[NativeGlossMatch] = []
        for g_lem in sorted(by_greek):
            bucket = by_greek[g_lem]
            bucket.sort(key=lambda m: (-m.score, m.coptic_lemma, m.coptic_pos))
            filtered.extend(bucket[:max_coptic_per_greek])
        filtered.sort(key=lambda m: (m.coptic_lemma, -m.score, m.greek_lemma))
        matches = filtered

    if preserve_homographs:
        deduped: dict[tuple[str, str, str, str], NativeGlossMatch] = {}
        for m in matches:
            mkey = (m.coptic_lemma, m.coptic_pos, m.greek_lemma, m.greek_pos)
            prev = deduped.get(mkey)
            if prev is None or m.score > prev.score:
                deduped[mkey] = m

        strongs_by_bare: dict[str, tuple[str, str]] = {}
        for gl, gp, _ in g_entries:
            bk = _bare_greek_key(gl)
            if bk and bk not in strongs_by_bare:
                strongs_by_bare[bk] = (gl, gp)

        for c_lem, c_pos, raw_ref in parsed_ccl.greek_refs:
            for part in re.split(r"[,;]", raw_ref):
                raw_part = part.strip()
                if not raw_part:
                    continue
                cand_strs: list[str] = []
                if "(" in raw_part and ")" in raw_part:
                    cand_strs.append(_PAREN_OPT_RE.sub(r"\1", raw_part))
                    cand_strs.append(_PAREN_OPT_RE.sub("", raw_part))
                else:
                    cand_strs.append(raw_part)
                matched_ref = False
                for cs in cand_strs:
                    tok = _clean_greek_lemma(cs)
                    if not tok or " " in tok or len(tok) < 2:
                        continue
                    bare = _bare_greek_key(tok)
                    bare_cands = (
                        _infinitive_to_lemma_keys(bare) if c_pos == "V" else [bare]
                    )
                    for cb in bare_cands:
                        hit = strongs_by_bare.get(cb)
                        if hit is not None and _pos_compatible(c_pos, hit[1]):
                            g_lem, g_pos = hit
                            mkey = (c_lem, c_pos, g_lem, g_pos)
                            ref_match = NativeGlossMatch(
                                coptic_lemma=c_lem,
                                coptic_pos=c_pos,
                                greek_lemma=g_lem,
                                greek_pos=g_pos,
                                score=0.92,
                                shared_terms=("ccl_greek_ref",),
                            )
                            prev = deduped.get(mkey)
                            if prev is None or ref_match.score > prev.score:
                                deduped[mkey] = ref_match
                            matched_ref = True
                            break
                    if matched_ref:
                        break

        matches = sorted(
            deduped.values(),
            key=lambda m: (m.coptic_lemma, -m.score, m.greek_lemma),
        )

    return GlossBridgeResult(
        native_pairs=matches,
        grc_eng_pairs=grc_eng_pairs,
        native_coptic_count=len(c_entries),
        strongs_entry_count=len(g_entries),
        homograph_keys=parsed_ccl.homograph_keys,
        inflected_to_lemma=parsed_ccl.inflected_to_lemma,
    )
