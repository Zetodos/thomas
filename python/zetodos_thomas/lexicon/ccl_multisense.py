# SPDX-License-Identifier: Apache-2.0
"""Multi-sense CCL TEI XML loader & stemmed Strong's Greek bridge.

Fixes the legacy ``corpus_builder.py`` homograph truncation bug that dropped
Entry #2+ for every polysemous Coptic word (killing ``ⲥⲓⲣ``='leaven',
``ⲥⲟⲓ``='beam', ``ϫⲏ``='speck', ``ϣⲱⲧⲉ``='dough', ``ⲙⲏⲥⲉ``='interest',
``ⲧⲟⲟⲩ``='buy', ``ϣⲱϥ``='lay waste', ``ϣⲱϣ``='make equal').

Design:
- Preserves ALL distinct ``<entry>`` senses keyed by ``(coptic_orth, coarse_pos)``.
- Separates strictly monosemous ``(orth, pos)`` entries from polysemous ones so
  direct 1-to-1 ``cop -> grc`` training anchors NEVER overwrite secondary senses.
- Bridges CCL English glosses to Strong's Greek XML using stemmed + multi-word
  overlap (recovering ``ⲁⲃⲱ -> σαγήνη``, ``ⲕⲱⲕ -> ἐκδύω``, ``ⲧⲁⲣ -> κλάδος``).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from zetodos_thomas.coptic.representation import clean_coptic_token
from zetodos_thomas.greek.text import strip_greek_to_bare

_TEI_NS = "{http://www.tei-c.org/ns/1.0}"
_EN_WORD_RE = re.compile(r"[a-z]{3,}")
_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "out",
        "off",
        "one",
        "any",
        "not",
        "all",
        "man",
        "person",
        "thing",
        "something",
        "make",
        "made",
        "become",
        "being",
        "have",
        "has",
        "are",
        "was",
        "were",
        "also",
        "etc",
        "esp",
        "fig",
        "lit",
        "trans",
        "intrans",
        "qual",
        "meaning",
        "unknown",
        "used",
        "often",
        "properly",
        "figuratively",
        "literally",
        "specially",
        "generally",
        "perhaps",
        "same",
        "like",
    }
)

_CCL_POS_TO_COARSE: dict[str, str] = {
    "Subst.": "N",
    "Eigenn.": "N",
    "Adj.": "N",
    "Vb.": "V",
    "trans. Vb.": "V",
    "intrans. Vb.": "V",
    "Adv.": "ADV",
    "Num.": "NUM",
    "Konj.": "CONJ",
    "Präp.": "PREP",
    "Part.": "PTC",
    "Interj.": "PTC",
}


@dataclass(frozen=True, slots=True)
class CclSenseRecord:
    """One distinct dictionary sense from a CCL TEI ``<entry>``."""

    entry_id: str
    coptic_orth: str
    coarse_pos: str
    english_glosses: tuple[str, ...]
    greek_etym: str | None = None


@dataclass(frozen=True, slots=True)
class StrongsBridgeRecord:
    """Multi-sense CCL -> Strong's Greek bridge output for one ``(orth, pos)``."""

    coptic_orth: str
    coarse_pos: str
    senses_en: tuple[str, ...]
    greek_lemmas: tuple[str, ...]
    is_monosemous: bool
    is_cross_pos_monosemous: bool = True
    is_greek_loan: bool = False


def _stem_en(word: str) -> str:
    w = word.lower()
    for suf in ("ings", "ing", "ies", "ied", "ness", "ment", "tion", "es", "ed", "s"):
        min_root = 3 if suf in {"ing", "es", "ed", "s"} else 4
        if len(w) >= len(suf) + min_root and w.endswith(suf):
            if suf in {"ies", "ied"}:
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


_EN_COMPOUND_HEADS: tuple[str, ...] = (
    "net",
    "house",
    "birth",
    "thorn",
    "stone",
    "milk",
    "bread",
    "wine",
    "skin",
    "tree",
    "seed",
    "room",
    "work",
)


def _extract_en_keywords(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _EN_WORD_RE.findall(text.lower()):
        if raw in _EN_STOPWORDS:
            continue
        out.add(raw)
        out.add(_stem_en(raw))
        for head in _EN_COMPOUND_HEADS:
            if len(raw) >= len(head) + 3 and raw.endswith(head):
                out.add(head)
    return out


def _coarse_pos_from_entry(entry: ET.Element) -> str:
    pos_el = entry.find(f".//{_TEI_NS}gramGrp/{_TEI_NS}pos")
    if pos_el is not None and pos_el.text:
        raw = pos_el.text.strip()
        if raw in _CCL_POS_TO_COARSE:
            return _CCL_POS_TO_COARSE[raw]
        low = raw.lower()
        if "vb" in low or "verb" in low:
            return "V"
        if "subst" in low or "noun" in low or "adj" in low:
            return "N"
        if "adv" in low:
            return "ADV"
        if "num" in low:
            return "NUM"
    return "OTHER"


def _extract_greek_etym(entry: ET.Element) -> str | None:
    """Extract DDGLC/CCL Greek etymon from ``<etym><ref>`` or ``<mentioned>``."""
    etym = entry.find(f"{_TEI_NS}etym")
    if etym is None:
        etym = entry.find(f".//{_TEI_NS}etym")
    if etym is None:
        return None
    raw_gr = ""
    for ref in etym.findall(f".//{_TEI_NS}ref"):
        rtype = ref.attrib.get("type", "")
        lang = (
            ref.attrib.get("{http://www.w3.org/XML/1998/namespace}lang") or ""
        ).lower()
        if rtype == "greek_lemma::grl_lemma" and ref.text and ref.text.strip():
            raw_gr = ref.text.strip()
            break
        if lang.startswith("grc") and ref.text and ref.text.strip() and not raw_gr:
            raw_gr = ref.text.strip()
    if not raw_gr:
        for ref in etym.findall(f".//{_TEI_NS}mentioned"):
            lang = (
                ref.attrib.get("{http://www.w3.org/XML/1998/namespace}lang") or ""
            ).lower()
            if lang.startswith("grc") and ref.text and ref.text.strip():
                raw_gr = ref.text.strip()
                break
    if not raw_gr:
        return None
    txt = unicodedata.normalize("NFC", raw_gr)
    txt = txt.split("/")[0].split(",")[0].strip("()[]<>.,;· ")
    txt = re.sub(r"[()\[\]<>·.,;;:!?\"'«»]+", "", txt).strip()
    if not txt or " " in txt:
        return None
    return txt.replace("ῤῥ", "ρρ").replace("ῤ", "ρ")


class MultiSenseCclLexicon:
    """Multi-sense CCL lexicon preserving ALL entries keyed by ``(orth, pos)``."""

    def __init__(
        self,
        senses_by_key: dict[tuple[str, str], list[CclSenseRecord]],
        source_sha256: str = "",
    ) -> None:
        self.senses_by_key = senses_by_key
        self.source_sha256 = source_sha256

    @classmethod
    def from_tei_xml(
        cls, xml_path: Path, *, expected_sha256: str | None = None
    ) -> MultiSenseCclLexicon:
        raw_bytes = xml_path.read_bytes()
        digest = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            msg = f"CCL XML digest mismatch: {digest} != {expected_sha256}"
            raise ValueError(msg)

        root = ET.fromstring(raw_bytes)
        by_key: dict[tuple[str, str], list[CclSenseRecord]] = defaultdict(list)

        for entry in root.iter(f"{_TEI_NS}entry"):
            entry_id = entry.attrib.get("{http://www.w3.org/XML/1998/namespace}id", "")
            cpos = _coarse_pos_from_entry(entry)
            grk_etym = _extract_greek_etym(entry)

            # Collect distinct English sense glosses for this entry
            en_glosses: list[str] = []
            seen_g: set[str] = set()
            for q in entry.findall(f".//{_TEI_NS}sense//{_TEI_NS}cit/{_TEI_NS}quote"):
                lang = (
                    q.attrib.get("{http://www.w3.org/XML/1998/namespace}lang") or ""
                ).lower()
                if lang == "en" and q.text:
                    g = " ".join(q.text.split()).strip()
                    if g and g.lower() != "meaning unknown" and g.lower() not in seen_g:
                        seen_g.add(g.lower())
                        en_glosses.append(g)
            if not en_glosses and grk_etym is None:
                continue

            # Collect Sahidic orthographic forms (`geo="S"` or unmarked),
            # skipping deprecated & abbreviated stubs so native words stay clean.
            orths: list[str] = []
            seen_o: set[str] = set()
            for form_el in entry.findall(f"./{_TEI_NS}form"):
                if "deprecated" in form_el.attrib.get("change", ""):
                    continue
                if form_el.attrib.get("type", "") in {"abbreviated", "abbreviation"}:
                    continue
                usg = form_el.find(f"./{_TEI_NS}usg[@type='geo']")
                geo = (usg.text or "").strip() if usg is not None else ""
                if geo and "S" not in geo.split():
                    continue
                for orth_el in form_el.findall(f"./{_TEI_NS}orth"):
                    if not orth_el.text:
                        continue
                    # Expand parenthetical optional letters like `ϭ(ⲉ)ⲗⲙⲁⲓ`
                    raw_o = orth_el.text.strip()
                    variants = [raw_o]
                    if "(" in raw_o and ")" in raw_o:
                        variants.append(re.sub(r"\([^)]*\)", "", raw_o))
                        variants.append(raw_o.replace("(", "").replace(")", ""))
                    for v in variants:
                        cleaned = clean_coptic_token(v)
                        if not cleaned or cleaned in seen_o:
                            continue
                        # Skip short scribal abbreviations of long Greek loans
                        if (
                            grk_etym is not None
                            and len(cleaned) <= 3
                            and len(strip_greek_to_bare(grk_etym)) >= 6
                        ):
                            continue
                        seen_o.add(cleaned)
                        orths.append(cleaned)

            for orth in orths:
                rec = CclSenseRecord(
                    entry_id=entry_id,
                    coptic_orth=orth,
                    coarse_pos=cpos,
                    english_glosses=tuple(en_glosses),
                    greek_etym=grk_etym,
                )
                # Deduplicate identical gloss lists within same (orth, pos)
                existing_gloss_sets = {r.english_glosses for r in by_key[(orth, cpos)]}
                if rec.english_glosses not in existing_gloss_sets:
                    by_key[(orth, cpos)].append(rec)

        return cls(senses_by_key=dict(by_key), source_sha256=digest)

    def lookup(
        self, coptic_orth: str, coarse_pos: str | None = None
    ) -> list[CclSenseRecord]:
        """Return all distinct senses for ``coptic_orth`` (optional POS filter)."""
        key = clean_coptic_token(coptic_orth)
        if coarse_pos is not None:
            return list(self.senses_by_key.get((key, coarse_pos), ()))
        out: list[CclSenseRecord] = []
        for (o, _p), recs in self.senses_by_key.items():
            if o == key:
                out.extend(recs)
        return out

    def is_monosemous(self, coptic_orth: str, coarse_pos: str) -> bool:
        """True iff ``(coptic_orth, coarse_pos)`` has exactly 1 distinct sense entry."""
        recs = self.lookup(coptic_orth, coarse_pos)
        return len(recs) == 1

    def all_english_senses(self, coptic_orth: str, coarse_pos: str) -> list[str]:
        """Return flattened list of all English sense strings for ``(orth, pos)``."""
        out: list[str] = []
        seen: set[str] = set()
        for r in self.lookup(coptic_orth, coarse_pos):
            for g in r.english_glosses:
                gl = g.lower()
                if gl not in seen:
                    seen.add(gl)
                    out.append(g)
        return out


def _load_strongs_entries(
    strongs_xml_path: Path,
) -> list[tuple[str, str, set[str], str]]:
    """Parse Strong's Greek XML into ``(lemma, coarse_pos, keywords, raw_def)``."""
    tree = ET.parse(strongs_xml_path)
    root = tree.getroot()
    out: list[tuple[str, str, set[str], str]] = []
    for entry in root.iter("entry"):
        grk_el = entry.find("greek")
        if grk_el is None:
            continue
        lemma = unicodedata.normalize("NFC", grk_el.attrib.get("unicode", "").strip())
        if not lemma:
            continue
        # Convert archaic oxytones/graves to MorphGNT acute-only NFC
        lemma = unicodedata.normalize(
            "NFC", unicodedata.normalize("NFD", lemma).replace("\u0300", "\u0301")
        )
        sdef_el = entry.find("strongs_def")
        kdef_el = entry.find("kjv_def")
        sdef = "".join(sdef_el.itertext()) if sdef_el is not None else ""
        kdef = "".join(kdef_el.itertext()) if kdef_el is not None else ""
        combined = f"{sdef} {kdef}".strip()
        if not combined:
            continue
        # Infer coarse POS from Greek lemma ending / English infinitive cue
        bare = strip_greek_to_bare(lemma)
        if bare.endswith(
            ("ω", "ομαι", "αμαι", "εμαι", "υμαι", "μι")
        ) or sdef.strip().lower().startswith("to "):
            cpos = "V"
        else:
            cpos = "N"
        kw = _extract_en_keywords(combined)
        if kw:
            out.append((lemma, cpos, kw, combined.lower()))
    return out


def load_strongs_english_greek_pairs(strongs_xml_path: Path) -> list[tuple[str, str]]:
    """Extract clean direct English -> polytonic Greek lemma pairs from Strong's."""
    if not strongs_xml_path.is_file():
        return []
    tree = ET.parse(strongs_xml_path)
    root = tree.getroot()
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in root.iter("entry"):
        grk_el = entry.find("greek")
        if grk_el is None:
            continue
        lemma = unicodedata.normalize("NFC", grk_el.attrib.get("unicode", "").strip())
        if not lemma or " " in lemma:
            continue
        lemma = unicodedata.normalize(
            "NFC", unicodedata.normalize("NFD", lemma).replace("\u0300", "\u0301")
        )
        kdef_el = entry.find("kjv_def")
        sdef_el = entry.find("strongs_def")
        raw_en = "".join(kdef_el.itertext()) if kdef_el is not None else ""
        if not raw_en.strip():
            raw_en = "".join(sdef_el.itertext()) if sdef_el is not None else ""
        en_clean = (
            " ".join(re.sub(r"[^A-Za-z,;'\- ]+", " ", raw_en).split())
            .strip(" ,;")
            .lower()
        )
        if not en_clean or len(en_clean) < 3:
            continue
        parts = [p.strip() for p in re.split(r"[,;]", en_clean) if len(p.strip()) >= 3]
        if not parts:
            continue
        en_short = " ; ".join(parts[:4])[:120]
        key = (en_short, lemma.lower())
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def build_strongs_multisense_bridge(
    ccl: MultiSenseCclLexicon,
    strongs_xml_path: Path,
    *,
    allowed_greek_lemmas: set[str] | None = None,
    max_greek_per_sense: int = 3,
) -> list[StrongsBridgeRecord]:
    """Build multi-sense CCL -> Strong's Greek bridge using stemmed + phrase overlap."""
    strongs = _load_strongs_entries(strongs_xml_path)
    # Build inverted index: (en_keyword, coarse_pos) -> list of strongs indices
    inv: dict[tuple[str, str], list[int]] = defaultdict(list)
    kw_df: dict[str, int] = defaultdict(int)
    for idx, (_lem, spos, kw_set, _raw) in enumerate(strongs):
        for w in kw_set:
            inv[(w, spos)].append(idx)
            kw_df[w] += 1

    # Count total distinct senses across ALL POS classes per orthography so
    # tag-free training knows whether `orth` is cross-POS homographic
    # (e.g., `ⲟⲩⲟⲉⲓ` Interj "woe!" vs N "rush"; `ⲧⲟⲟⲩ` N "mountain" vs V "buy").
    total_senses_by_orth: dict[str, int] = defaultdict(int)
    for (orth_k, _pos_k), s_list in ccl.senses_by_key.items():
        total_senses_by_orth[orth_k] += len(s_list)

    allowed_bare: set[str] | None = (
        {strip_greek_to_bare(g) for g in allowed_greek_lemmas}
        if allowed_greek_lemmas is not None
        else None
    )

    records: list[StrongsBridgeRecord] = []
    for (orth, cpos), sense_recs in sorted(ccl.senses_by_key.items()):
        if cpos not in {"N", "V"}:
            continue
        all_en: list[str] = []
        matched_greek: list[str] = []
        seen_grk: set[str] = set()
        has_greek_etym = any(sr.greek_etym is not None for sr in sense_recs)

        for srec in sense_recs:
            for g in srec.english_glosses:
                if g not in all_en:
                    all_en.append(g)
            # If CCL entry has a direct Greek loanword etymon, keep it directly
            if srec.greek_etym:
                bg = strip_greek_to_bare(srec.greek_etym)
                if bg not in seen_grk:
                    seen_grk.add(bg)
                    matched_greek.append(srec.greek_etym)
                continue
            # Score Strong's candidates for THIS individual sense (never mixing senses!)
            sense_text = " ; ".join(srec.english_glosses)
            sense_kw = _extract_en_keywords(sense_text)
            if not sense_kw:
                continue
            # Extract clean English headphrases (`"dragnet"`, `"beam"`) + compound heads
            head_phrases: list[str] = []
            for g in srec.english_glosses:
                for p in re.split(r"[,;]", re.sub(r"\([^)]*\)", "", g)):
                    ps = p.strip().lower()
                    if len(ps) >= 3:
                        head_phrases.append(ps)
                        for head in _EN_COMPOUND_HEADS:
                            if len(ps) >= len(head) + 3 and ps.endswith(head):
                                head_phrases.append(head)
            cand_scores: dict[int, float] = defaultdict(float)
            cand_hits: dict[int, int] = defaultdict(int)
            for w in sense_kw:
                # IDF weight favors specific terms (dragnet, leaven, speck, beam)
                idf = 1.0 / (1.0 + 0.08 * kw_df.get(w, 1))
                for s_idx in inv.get((w, cpos), ()):
                    cand_scores[s_idx] += idf
                    cand_hits[s_idx] += 1

            ranked: list[tuple[float, str]] = []
            for s_idx, base_sc in cand_scores.items():
                g_lem, _sp, _skw, s_raw = strongs[s_idx]
                # Never bridge common native Coptic nouns to Strong's capitalized
                # proper names / Greek islands (e.g. `ⲙⲟⲩⲓ` "island/lion" -> `Κώς`)!
                if g_lem and g_lem[0].isupper():
                    continue
                if (
                    allowed_bare is not None
                    and strip_greek_to_bare(g_lem) not in allowed_bare
                ):
                    continue
                bonus = 0.0
                for hp in head_phrases:
                    if re.search(rf"\b{re.escape(hp)}\b", s_raw):
                        bonus += 1.5
                total = base_sc + bonus
                if total >= 1.2 or (cand_hits[s_idx] >= 2 and total >= 0.75):
                    ranked.append((total, g_lem))
            ranked.sort(key=lambda x: (-x[0], len(x[1])))
            added = 0
            for _sc, g_lem in ranked:
                bg = strip_greek_to_bare(g_lem)
                if bg not in seen_grk:
                    seen_grk.add(bg)
                    matched_greek.append(g_lem)
                    added += 1
                    if added >= max_greek_per_sense:
                        break

        if all_en or matched_greek:
            records.append(
                StrongsBridgeRecord(
                    coptic_orth=orth,
                    coarse_pos=cpos,
                    senses_en=tuple(all_en),
                    greek_lemmas=tuple(matched_greek),
                    is_monosemous=len(sense_recs) == 1,
                    is_cross_pos_monosemous=total_senses_by_orth.get(orth, 1) == 1,
                    is_greek_loan=has_greek_etym,
                )
            )
    return records
